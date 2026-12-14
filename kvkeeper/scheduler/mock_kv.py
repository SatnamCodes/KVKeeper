"""A counting-only KV block manager that implements ``KVBlockManagerAPI``.

It holds no tensors, so the scheduler can be built and tested before A's real
paged KV cache exists. It models the parts the scheduler depends on: fixed-size
blocks, per-sequence block tables, ref-counted sharing via ``fork``, and
copy-on-write when appending into a shared partial block.

``n`` in ``can_allocate``/``allocate`` is a number of *tokens* to add to the
sequence (see docs/decisions/0001-scheduler-interfaces.md).
"""
from __future__ import annotations

from kvkeeper.interfaces import KVStats, Tier


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


class MockBlockManager:
    def __init__(self, total_blocks: int, block_size: int = 16) -> None:
        if total_blocks <= 0 or block_size <= 0:
            raise ValueError("total_blocks and block_size must be positive")
        self.total_blocks = total_blocks
        self.block_size = block_size
        self._free: list[int] = list(range(total_blocks - 1, -1, -1))
        self._tables: dict[str, list[int]] = {}
        self._tokens: dict[str, int] = {}
        self._ref: dict[int, int] = {}

    # ---- KVBlockManagerAPI -------------------------------------------------
    def _blocks_needed(self, seq_id: str, n: int) -> int:
        cur = self._tokens.get(seq_id, 0)
        table = self._tables.get(seq_id, [])
        extra = max(_ceil_div(cur + n, self.block_size) - len(table), 0)
        cow = 1 if (n > 0 and table and cur % self.block_size != 0
                    and self._ref[table[-1]] > 1) else 0
        return extra + cow

    def can_allocate(self, seq_id: str, n: int) -> bool:
        return self._blocks_needed(seq_id, n) <= len(self._free)

    def allocate(self, seq_id: str, n: int) -> list[tuple[int, int]]:
        if n < 0:
            raise ValueError("n must be non-negative")
        if not self.can_allocate(seq_id, n):
            raise MemoryError(f"out of KV blocks allocating {n} tokens for {seq_id}")
        table = self._tables.setdefault(seq_id, [])
        cur = self._tokens.get(seq_id, 0)
        copies: list[tuple[int, int]] = []
        if n > 0 and table and cur % self.block_size != 0 and self._ref[table[-1]] > 1:
            old, new = table[-1], self._free.pop()
            self._ref[old] -= 1
            self._ref[new] = 1
            table[-1] = new
            copies.append((old, new))
        while len(table) < _ceil_div(cur + n, self.block_size):
            b = self._free.pop()
            self._ref[b] = 1
            table.append(b)
        self._tokens[seq_id] = cur + n
        return copies

    def free(self, seq_id: str) -> None:
        for b in self._tables.pop(seq_id, []):
            self._ref[b] -= 1
            if self._ref[b] == 0:
                del self._ref[b]
                self._free.append(b)
        self._tokens.pop(seq_id, None)

    def fork(self, parent: str, child: str) -> None:
        if parent not in self._tables:
            raise KeyError(parent)
        if child in self._tables:
            raise ValueError(f"{child} already exists")
        self._tables[child] = list(self._tables[parent])
        self._tokens[child] = self._tokens[parent]
        for b in self._tables[child]:
            self._ref[b] += 1

    def slots(self, seq_id: str, start: int, end: int) -> list[int]:
        if not 0 <= start <= end <= self._tokens.get(seq_id, 0):
            raise IndexError(f"slots [{start}, {end}) out of range for {seq_id}")
        table = self._tables[seq_id] if end > start else []
        return [table[i // self.block_size] * self.block_size + i % self.block_size
                for i in range(start, end)]

    def num_tokens(self, seq_id: str) -> int:
        return self._tokens.get(seq_id, 0)

    def move(self, seq_id: str, tier: Tier) -> None:
        raise NotImplementedError("the mock is HBM-only; tiering arrives in week 5")

    def prefetch(self, seq_id: str, deadline_s: float) -> None:
        raise NotImplementedError("the mock is HBM-only; prefetch arrives in week 6")

    def stats(self) -> KVStats:
        return KVStats(self.total_blocks, len(self._free), self.block_size)

    # ---- test helpers ------------------------------------------------------
    def seqs(self) -> set[str]:
        return set(self._tables)

    def check_invariants(self) -> None:
        """Raise AssertionError if accounting is inconsistent (leaks, double-frees)."""
        counted: dict[int, int] = {}
        for seq, table in self._tables.items():
            assert len(table) == _ceil_div(self._tokens[seq], self.block_size), seq
            for b in table:
                counted[b] = counted.get(b, 0) + 1
        assert counted == self._ref, "refcounts disagree with block tables"
        assert len(set(self._free)) == len(self._free), "block freed twice"
        assert not (set(self._free) & set(self._ref)), "block both free and in use"
        assert len(self._free) + len(self._ref) == self.total_blocks, "block leaked"
