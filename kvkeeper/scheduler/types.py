"""Scheduler-side data types (Role B).

A ``Request`` is one generation the scheduler drives through its lifecycle.
In an agent workload a request is paused while its tool call runs, so the
lifecycle has a PAUSED state that ordinary chat servers do not need.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class RequestState(str, Enum):
    WAITING = "waiting"    # queued, needs KV blocks (fresh, preempted, or evicted-then-resumed)
    RUNNING = "running"    # holds KV blocks, decodes one token per step
    PAUSED = "paused"      # waiting for a tool result; KV may or may not still be resident
    FINISHED = "finished"


@dataclass
class Request:
    id: str                      # also used as the KV seq_id
    prompt_len: int              # tokens
    max_new_tokens: int
    session_id: str | None = None  # agent session; defaults to the request id
    arrival_time: float = 0.0

    # --- mutable scheduler bookkeeping ---
    state: RequestState = RequestState.WAITING
    num_generated: int = 0
    resident: bool = False         # True while this request's KV blocks are held
    needs_recompute: bool = False  # True if its KV was dropped and must be rebuilt
    pause_tool: str | None = None
    paused_at: float = 0.0
    last_active: float = 0.0

    def __post_init__(self) -> None:
        if self.session_id is None:
            self.session_id = self.id
        if self.prompt_len <= 0 or self.max_new_tokens <= 0:
            raise ValueError("prompt_len and max_new_tokens must be positive")

    @property
    def total_tokens(self) -> int:
        """Tokens whose KV must exist for this request to decode its next token."""
        return self.prompt_len + self.num_generated

    @property
    def is_done(self) -> bool:
        return self.num_generated >= self.max_new_tokens


@dataclass
class SchedulerStats:
    """Counters every later result is compared on (hit rate, recomputed tokens)."""
    admitted: int = 0
    finished: int = 0
    preemptions: int = 0       # running request kicked out under memory pressure
    evictions: int = 0         # paused request's KV dropped by the eviction policy
    hits: int = 0              # tool call returned and KV was still resident
    misses: int = 0            # tool call returned and KV had been dropped
    recomputed_tokens: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
