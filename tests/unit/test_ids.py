import re

from gpu_run.ids import new_id

CROCKFORD = re.compile(r"^[0-9A-HJKMNP-TV-Z]{26}$")


def test_ids_are_26_crockford_characters():
    for _ in range(100):
        assert CROCKFORD.match(new_id())


def test_ids_sort_by_creation_time():
    earlier = new_id(now_ms=1_700_000_000_000)
    later = new_id(now_ms=1_700_000_000_001)
    assert earlier < later


def test_ids_do_not_collide():
    assert len({new_id() for _ in range(10_000)}) == 10_000
