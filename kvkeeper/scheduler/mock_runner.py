"""Model-runner contract used by the scheduler, plus a fake for tests.

A's real ``engine/model_runner.py`` will satisfy ``ModelRunner``; until then the
scheduler runs against ``MockRunner``.
"""
from __future__ import annotations

from typing import Protocol, Sequence

from kvkeeper.scheduler.types import Request


class ModelRunner(Protocol):
    def run(self, batch: Sequence[Request]) -> dict[str, int]:
        """Run one decode step for ``batch``; return the sampled token id per request id."""
        ...


class MockRunner:
    """Emits a fixed token id; requests finish by hitting ``max_new_tokens``."""

    def __init__(self, token_id: int = 1) -> None:
        self.token_id = token_id

    def run(self, batch: Sequence[Request]) -> dict[str, int]:
        return {r.id: self.token_id for r in batch}
