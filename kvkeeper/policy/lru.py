"""LRU baseline: evict the least recently active paused sessions first."""
from __future__ import annotations

from typing import Sequence

from kvkeeper.policy.base import Session


class LRUPolicy:
    name = "lru"

    def select_victims(
        self, paused: Sequence[Session], blocks_needed: int, now: float
    ) -> list[Session]:
        victims: list[Session] = []
        freed = 0
        # Tie-break on session_id so results are deterministic.
        for s in sorted(paused, key=lambda s: (s.last_active, s.session_id)):
            if freed >= blocks_needed:
                break
            victims.append(s)
            freed += s.num_blocks
        return victims
