import pytest

from kvkeeper.scheduler.mock_kv import MockBlockManager


def test_allocate_and_free_roundtrip():
    kv = MockBlockManager(total_blocks=8, block_size=4)
    kv.allocate("a", 10)                      # ceil(10/4) = 3 blocks
    assert kv.num_tokens("a") == 10
    assert kv.stats().free_blocks == 5
    kv.free("a")
    assert kv.stats().free_blocks == 8
    kv.check_invariants()


def test_append_within_block_needs_no_new_block():
    kv = MockBlockManager(total_blocks=4, block_size=4)
    kv.allocate("a", 5)                       # 2 blocks, second has 3 free slots
    kv.allocate("a", 3)
    assert kv.stats().free_blocks == 2
    kv.check_invariants()


def test_allocate_past_capacity_raises_and_changes_nothing():
    kv = MockBlockManager(total_blocks=2, block_size=4)
    assert not kv.can_allocate("a", 9)
    with pytest.raises(MemoryError):
        kv.allocate("a", 9)
    assert kv.stats().free_blocks == 2
    kv.check_invariants()


def test_fork_shares_blocks_then_copies_on_write():
    kv = MockBlockManager(total_blocks=8, block_size=4)
    kv.allocate("p", 6)                       # blocks: full + partial
    kv.fork("p", "c")
    assert kv.stats().free_blocks == 6        # nothing duplicated yet
    copies = kv.allocate("c", 1)              # appends into the shared partial block
    assert len(copies) == 1
    assert kv.stats().free_blocks == 5
    kv.free("p")
    kv.free("c")
    assert kv.stats().free_blocks == 8
    kv.check_invariants()


def test_slots_are_distinct_and_in_range():
    kv = MockBlockManager(total_blocks=8, block_size=4)
    kv.allocate("a", 7)
    s = kv.slots("a", 0, 7)
    assert len(set(s)) == 7
    assert all(0 <= x < 8 * 4 for x in s)
    with pytest.raises(IndexError):
        kv.slots("a", 0, 8)


def test_free_unknown_sequence_is_a_noop():
    kv = MockBlockManager(total_blocks=2)
    kv.free("ghost")
    kv.check_invariants()
