"""Week-1 property test: under random workloads the scheduler never exceeds
capacity, never leaks blocks, and every request eventually finishes.

Runs a fixed set of seeds (no extra dependencies) so failures reproduce.
"""
import random

import pytest

from kvkeeper.interfaces import ToolCallFinished, ToolCallStarted
from kvkeeper.policy.lru import LRUPolicy
from kvkeeper.scheduler.mock_kv import MockBlockManager
from kvkeeper.scheduler.mock_runner import MockRunner
from kvkeeper.scheduler.scheduler import Scheduler
from kvkeeper.scheduler.types import Request, RequestState


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def run_random_workload(seed: int, total_blocks: int = 24, block_size: int = 4):
    rng = random.Random(seed)
    clock = Clock()
    kv = MockBlockManager(total_blocks, block_size)
    sched = Scheduler(kv, LRUPolicy(), MockRunner(), max_running=6, clock=clock)

    n_requests = rng.randint(5, 25)
    max_new = 20
    max_prompt = min(40, total_blocks * block_size - max_new)  # every request must be able to fit
    pending = [
        Request(
            id=f"r{i}",
            prompt_len=rng.randint(1, max_prompt),
            max_new_tokens=rng.randint(1, max_new),
            arrival_time=rng.randint(0, 30),
        )
        for i in range(n_requests)
    ]
    pending.sort(key=lambda r: r.arrival_time)
    resume_at: dict[str, float] = {}

    for _ in range(5000):
        clock.t += 1.0
        while pending and pending[0].arrival_time <= clock.t:
            sched.add_request(pending.pop(0))

        # randomly send some running requests off to a tool call
        for req in list(sched.running):
            if rng.random() < 0.15 and req.num_generated < req.max_new_tokens:
                sched.on_tool_call_started(
                    ToolCallStarted(req.session_id, "bash", {}, clock.t))
                resume_at[req.session_id] = clock.t + rng.randint(1, 8)
        # and bring finished tool calls back
        for sid, t in list(resume_at.items()):
            if t <= clock.t and sid in sched.paused:
                sched.on_tool_call_finished(
                    ToolCallFinished(sid, "bash", t - 1, clock.t))
                del resume_at[sid]

        out = sched.step()

        # --- invariants after every step ---
        kv.check_invariants()
        assert kv.stats().free_blocks >= 0
        assert len(sched.running) <= sched.max_running
        resident_ids = {r.id for r in sched.running} | {
            r.id for r in sched.paused.values() if r.resident}
        resident_ids |= {r.id for r in sched.waiting if r.resident}
        assert kv.seqs() == resident_ids, "KV holders disagree with scheduler state"
        assert set(out.ran) <= {r.id for r in sched.running} | set(out.finished)
        assert not (set(out.preempted) & set(out.finished))

        if not pending and not sched.has_unfinished():
            break
    else:
        pytest.fail(f"seed {seed}: workload did not finish")

    # --- end-of-run invariants ---
    assert kv.stats().free_blocks == total_blocks, "blocks leaked"
    assert kv.seqs() == set()
    assert len(sched.finished) == n_requests
    for r in sched.finished.values():
        assert r.state is RequestState.FINISHED
        assert r.num_generated == r.max_new_tokens
    return sched.stats


@pytest.mark.parametrize("seed", range(300))
def test_random_workloads_never_break_memory_accounting(seed):
    run_random_workload(seed)


def test_pressure_actually_triggers_evictions_and_preemptions():
    """Guard against a vacuous property test: the workloads must stress memory."""
    totals = [run_random_workload(s, total_blocks=12) for s in range(100)]
    assert sum(s.evictions for s in totals) > 0
    assert sum(s.preemptions for s in totals) > 0
    assert sum(s.misses for s in totals) > 0


def test_request_that_can_never_fit_is_rejected():
    kv = MockBlockManager(total_blocks=2, block_size=4)
    sched = Scheduler(kv, LRUPolicy(), MockRunner())
    with pytest.raises(ValueError):
        sched.add_request(Request(id="big", prompt_len=20, max_new_tokens=5))
