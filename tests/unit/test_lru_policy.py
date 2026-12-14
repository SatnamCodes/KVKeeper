from kvkeeper.policy.base import Session
from kvkeeper.policy.lru import LRUPolicy


def sess(sid, last_active, blocks):
    return Session(session_id=sid, seq_id=sid, num_blocks=blocks,
                   last_active=last_active, paused_at=last_active)


def test_evicts_oldest_first_until_enough_blocks():
    paused = [sess("new", 9.0, 4), sess("old", 1.0, 3), sess("mid", 5.0, 3)]
    victims = LRUPolicy().select_victims(paused, blocks_needed=5, now=10.0)
    assert [v.session_id for v in victims] == ["old", "mid"]


def test_returns_everything_if_paused_set_cannot_cover_the_need():
    paused = [sess("a", 1.0, 2)]
    victims = LRUPolicy().select_victims(paused, blocks_needed=10, now=2.0)
    assert [v.session_id for v in victims] == ["a"]


def test_no_victims_when_nothing_needed():
    assert LRUPolicy().select_victims([sess("a", 1.0, 2)], 0, 2.0) == []
