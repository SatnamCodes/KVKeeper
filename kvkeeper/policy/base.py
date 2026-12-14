"""The eviction-policy contract (Role B).

Every policy implements one method, so the scheduler, the trace replayer and
the benchmarks can swap policies without changes. Week 6 extends this to return
an action per session (keep / offload to CPU / offload to NVMe / drop); until
then a victim means "drop its KV and recompute later".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence


@dataclass
class Session:
    """What a policy is allowed to know about a paused session."""
    session_id: str
    seq_id: str
    num_blocks: int                 # HBM blocks it holds (the memory eviction frees)
    last_active: float              # last time it ran
    paused_at: float
    tool: str | None = None         # tool it is waiting on
    predicted_return_s: float | None = None  # filled by the pause predictor (week 5)


class EvictionPolicy(Protocol):
    name: str

    def select_victims(
        self, paused: Sequence[Session], blocks_needed: int, now: float
    ) -> list[Session]:
        """Pick sessions to evict, freeing at least ``blocks_needed`` blocks if possible.

        ``paused`` holds only sessions whose KV is resident. Return fewer victims
        than needed if the paused set cannot cover it; the scheduler handles the rest.
        """
        ...
