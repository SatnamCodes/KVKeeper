"""Iteration-level scheduler (Role B), week-1 skeleton.

``step()`` runs once per model iteration, not once per request: each call admits
what fits, reserves one decode slot per running request, runs the batch, and
retires finished requests. Week 1 does whole-prompt prefill in the admitting
step; continuous batching with a token budget and chunked prefill is week 2.

Memory pressure is resolved in this order:
  1. ask the eviction policy which *paused* sessions to drop,
  2. drop any remaining paused sessions (oldest first),
  3. preempt a running request (recompute later).
"""
from __future__ import annotations

import time
from collections import deque
from typing import Callable, Sequence

from kvkeeper.interfaces import KVBlockManagerAPI, StepOutput, ToolCallFinished, ToolCallStarted
from kvkeeper.policy.base import EvictionPolicy, Session
from kvkeeper.scheduler.mock_runner import ModelRunner
from kvkeeper.scheduler.types import Request, RequestState, SchedulerStats


class Scheduler:
    def __init__(
        self,
        kv: KVBlockManagerAPI,
        policy: EvictionPolicy,
        runner: ModelRunner,
        max_running: int = 32,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.kv = kv
        self.policy = policy
        self.runner = runner
        self.max_running = max_running
        self.clock = clock
        self.stats = SchedulerStats()
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.paused: dict[str, Request] = {}   # session_id -> request awaiting a tool result
        self.finished: dict[str, Request] = {}

    # ---- public API --------------------------------------------------------
    def add_request(self, req: Request) -> None:
        bs = self.kv.stats().block_size
        worst_case = -(-(req.prompt_len + req.max_new_tokens) // bs)
        if worst_case > self.kv.stats().total_blocks:
            raise ValueError(f"request {req.id} can never fit in the KV cache")
        req.state = RequestState.WAITING
        self.waiting.append(req)

    def on_tool_call_started(self, ev: ToolCallStarted) -> None:
        """C reports that a running request issued a tool call: park it, keep its KV."""
        req = next((r for r in self.running if r.session_id == ev.session_id), None)
        if req is None:
            return  # not running (e.g. just preempted); nothing to pause
        self.running.remove(req)
        req.state = RequestState.PAUSED
        req.pause_tool = ev.tool
        req.paused_at = ev.t
        self.paused[ev.session_id] = req

    def on_tool_call_finished(self, ev: ToolCallFinished) -> None:
        """C reports the tool result is back: re-queue the request, at the front."""
        req = self.paused.pop(ev.session_id, None)
        if req is None:
            return
        if req.resident:
            self.stats.hits += 1
        else:
            self.stats.misses += 1
        req.state = RequestState.WAITING
        req.pause_tool = None
        self.waiting.appendleft(req)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running or self.paused)

    def step(self) -> StepOutput:
        now = self.clock()
        preempted: list[str] = []
        self._admit(now)
        self._reserve_decode_slots(now, preempted)

        batch = list(self.running)
        tokens = self.runner.run(batch) if batch else {}
        done: list[str] = []
        for req in batch:
            req.num_generated += 1
            req.last_active = now
            if req.is_done:
                self.kv.free(req.id)
                req.resident = False
                req.state = RequestState.FINISHED
                self.running.remove(req)
                self.finished[req.id] = req
                self.stats.finished += 1
                done.append(req.id)
        return StepOutput(
            ran=[r.id for r in batch], new_tokens=tokens, finished=done, preempted=preempted
        )

    # ---- internals ---------------------------------------------------------
    def _blocks_for(self, tokens: int) -> int:
        bs = self.kv.stats().block_size
        return -(-tokens // bs)

    def _admit(self, now: float) -> None:
        while self.waiting and len(self.running) < self.max_running:
            req = self.waiting[0]
            if not req.resident:
                need = req.total_tokens
                if not self.kv.can_allocate(req.id, need):
                    self._make_room(self._blocks_for(need), now, allow_preempt=False)
                    if not self.kv.can_allocate(req.id, need):
                        break   # head-of-line blocking is fine for the skeleton
                self.kv.allocate(req.id, need)
                req.resident = True
                if req.needs_recompute:
                    self.stats.recomputed_tokens += need
                    req.needs_recompute = False
            self.waiting.popleft()
            req.state = RequestState.RUNNING
            req.last_active = now
            self.running.append(req)
            self.stats.admitted += 1

    def _reserve_decode_slots(self, now: float, preempted: list[str]) -> None:
        for req in list(self.running):
            if req.state is not RequestState.RUNNING:
                continue   # preempted earlier in this loop
            if not self.kv.can_allocate(req.id, 1):
                self._make_room(1, now, allow_preempt=True, protect=req, preempted=preempted)
            if not self.kv.can_allocate(req.id, 1):
                self._preempt(req, preempted)   # nothing else to give up
                continue
            self.kv.allocate(req.id, 1)

    def _make_room(
        self,
        blocks_needed: int,
        now: float,
        allow_preempt: bool,
        protect: Request | None = None,
        preempted: list[str] | None = None,
    ) -> None:
        def free_blocks() -> int:
            return self.kv.stats().free_blocks

        resident_paused = [r for r in self.paused.values() if r.resident]
        sessions = [self._session_view(r) for r in resident_paused]
        by_session = {r.session_id: r for r in resident_paused}

        # 1. policy's choice
        for s in self.policy.select_victims(sessions, blocks_needed - free_blocks(), now):
            if free_blocks() >= blocks_needed:
                return
            self._evict(by_session[s.session_id])
        # 2. any remaining paused sessions, oldest first
        for r in sorted((r for r in self.paused.values() if r.resident),
                        key=lambda r: (r.last_active, r.session_id)):
            if free_blocks() >= blocks_needed:
                return
            self._evict(r)
        # 3. preempt running requests, newest first
        if allow_preempt:
            for r in reversed(list(self.running)):
                if free_blocks() >= blocks_needed:
                    return
                if r is not protect:
                    self._preempt(r, preempted if preempted is not None else [])

    def _session_view(self, req: Request) -> Session:
        return Session(
            session_id=req.session_id,
            seq_id=req.id,
            num_blocks=self._blocks_for(self.kv.num_tokens(req.id)),
            last_active=req.last_active,
            paused_at=req.paused_at,
            tool=req.pause_tool,
        )

    def _evict(self, req: Request) -> None:
        """Drop a paused request's KV; it stays paused and recomputes on resume."""
        self.kv.free(req.id)
        req.resident = False
        req.needs_recompute = True
        self.stats.evictions += 1

    def _preempt(self, req: Request, preempted: list[str]) -> None:
        """Kick a running request back to the front of the queue; KV is recomputed."""
        self.kv.free(req.id)
        req.resident = False
        req.needs_recompute = True
        req.state = RequestState.WAITING
        self.running.remove(req)
        self.waiting.appendleft(req)
        self.stats.preemptions += 1
        preempted.append(req.id)

    # convenience for tests and C's replayer
    def running_ids(self) -> Sequence[str]:
        return [r.id for r in self.running]
