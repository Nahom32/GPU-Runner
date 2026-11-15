"""Pure scheduling decisions (spec section 5.6)."""

import random

import pytest

from gpu_run.broker.scheduler import GpuSlot, Infeasible, Pending, check_feasible, schedule

GPUS = [GpuSlot(uuid=f"G{i}", index=i) for i in range(4)]
HOUR = 3600.0


def _req(lease_id, gpus=1, *, at=0.0, uuids=None, connected=True):
    return Pending(lease_id=lease_id, gpus=gpus, gpu_uuids=uuids, requested_at=at, connected=connected)


def _run(queue, busy=(), gpus=GPUS, now=10.0, reserve_after=6 * HOUR):
    return schedule(queue, gpus, set(busy), now=now, reserve_after=reserve_after)


def test_grants_in_arrival_order_on_the_lowest_free_gpus():
    result = _run([_req("b", 2, at=2), _req("a", 1, at=1)])
    assert [(g.lease_id, g.gpu_uuids) for g in result.grants] == [("a", ("G0",)), ("b", ("G1", "G2"))]
    assert result.waiting == {}


def test_first_fit_lets_a_smaller_request_past_a_blocked_one():
    result = _run([_req("big", 3, at=1), _req("small", 1, at=2)], busy={"G0", "G1"})
    assert [g.lease_id for g in result.grants] == ["small"]
    assert "3 GPU" in result.waiting["big"]


def test_drained_and_missing_gpus_are_never_granted():
    gpus = [GpuSlot("G0", 0, drained=True), GpuSlot("G1", 1, present=False), GpuSlot("G2", 2)]
    result = _run([_req("a", 1), _req("b", 1, at=1)], gpus=gpus)
    assert [(g.lease_id, g.gpu_uuids) for g in result.grants] == [("a", ("G2",))]
    assert "b" in result.waiting


def test_specific_gpus_are_honoured():
    result = _run([_req("a", 1, uuids=("G2",)), _req("b", 1, at=1, uuids=("G2",))])
    assert [(g.lease_id, g.gpu_uuids) for g in result.grants] == [("a", ("G2",))]
    assert "G2" in result.waiting["b"]


def test_requests_from_disconnected_supervisors_keep_their_place_but_wait():
    result = _run([_req("away", 1, at=1, connected=False), _req("here", 1, at=2)])
    assert [g.lease_id for g in result.grants] == ["here"]
    assert "disconnected" in result.waiting["away"]


def test_starvation_guard_reserves_gpus_for_the_oldest_waiting_request():
    queue = [_req("big", 4, at=0), _req("small", 1, at=HOUR)]
    early = _run(queue, busy={"G0"}, now=HOUR + 1, reserve_after=6 * HOUR)
    assert [g.lease_id for g in early.grants] == ["small"]

    late = _run(queue, busy={"G0"}, now=7 * HOUR, reserve_after=6 * HOUR)
    assert late.grants == []
    assert "reserved" in late.waiting["small"]

    freed = _run(queue, busy=set(), now=7 * HOUR, reserve_after=6 * HOUR)
    assert [g.lease_id for g in freed.grants] == ["big"]


def test_starvation_guard_only_reserves_the_gpus_the_old_request_can_use():
    queue = [_req("pinned", 2, at=0, uuids=("G0", "G1")), _req("other", 1, at=HOUR)]
    result = _run(queue, busy={"G0"}, now=7 * HOUR)
    assert [(g.lease_id, g.gpu_uuids) for g in result.grants] == [("other", ("G2",))]


def test_feasibility():
    check_feasible(4, None, GPUS)
    with pytest.raises(Infeasible, match="4"):
        check_feasible(5, None, GPUS)
    with pytest.raises(Infeasible, match="G9"):
        check_feasible(1, ("G9",), GPUS)
    with pytest.raises(Infeasible, match="--gpus 0"):
        check_feasible(1, None, [])
    # Drained GPUs may come back, so they still count toward feasibility.
    check_feasible(1, None, [GpuSlot("G0", 0, drained=True)])
    with pytest.raises(Infeasible):
        check_feasible(1, None, [GpuSlot("G0", 0, present=False)])


def test_property_no_double_booking_and_no_lost_requests():
    rng = random.Random(20261115)
    for _ in range(200):
        held: dict[str, tuple[str, ...]] = {}
        queue: list[Pending] = []
        now = 0.0
        for step in range(40):
            now += rng.uniform(0, 3 * HOUR)
            if rng.random() < 0.6:
                count = rng.randint(1, 4)
                uuids = None
                if rng.random() < 0.2:
                    uuids = tuple(sorted(rng.sample([g.uuid for g in GPUS], count)))
                queue.append(_req(f"r{step}", count, at=now, uuids=uuids, connected=rng.random() < 0.9))
            elif held:
                held.pop(rng.choice(sorted(held)))
            busy = {u for uuids in held.values() for u in uuids}
            result = _run(queue, busy=busy, now=now)
            granted = [u for g in result.grants for u in g.gpu_uuids]
            assert len(granted) == len(set(granted)), "a GPU was granted twice in one pass"
            assert not busy & set(granted), "a held GPU was granted"
            for grant in result.grants:
                held[grant.lease_id] = grant.gpu_uuids
            queue = [r for r in queue if r.lease_id not in held]
            assert set(result.waiting) == {r.lease_id for r in queue}
        # Once everything is released and everyone reconnects, the queue drains.
        held.clear()
        queue = [Pending(r.lease_id, r.gpus, r.gpu_uuids, r.requested_at, True) for r in queue]
        while queue:
            result = _run(queue, now=now)
            assert result.grants, "requests were stranded with every GPU free"
            granted = {g.lease_id for g in result.grants}
            queue = [r for r in queue if r.lease_id not in granted]


# ---- policy inputs: caps, allowed GPUs, reservations (milestone 3) ----

from gpu_run.broker.scheduler import Cap  # noqa: E402


def _capped(lease_id, gpus=1, *, at=0.0, caps=(), allowed=None, restricted=None):
    return Pending(lease_id, gpus, None, at, True, caps=tuple(caps), allowed=allowed, restricted=restricted)


def test_personal_cap_holds_a_request_back():
    cap = Cap("user:1", 1, "alice already holds {used} of {limit} GPU(s) (defaults)")
    result = schedule([_capped("a", caps=[cap])], GPUS, set(), now=0, reserve_after=HOUR, usage={"user:1": 1})
    assert result.grants == []
    assert result.waiting["a"] == "waiting: alice already holds 1 of 1 GPU(s) (defaults)"


def test_caps_count_grants_made_in_the_same_pass():
    cap = Cap("group:nlp", 2, "group nlp already holds {used} of {limit} GPU(s)")
    queue = [_capped("a", at=1, caps=[cap]), _capped("b", at=2, caps=[cap]), _capped("c", at=3, caps=[cap])]
    result = schedule(queue, GPUS, set(), now=10, reserve_after=HOUR, usage={})
    assert [g.lease_id for g in result.grants] == ["a", "b"]
    assert "2 of 2" in result.waiting["c"]


def test_only_allowed_gpus_are_granted():
    result = schedule([_capped("a", allowed=frozenset({"G2", "G3"}))], GPUS, {"G2"}, now=0, reserve_after=HOUR)
    assert [g.gpu_uuids for g in result.grants] == [("G3",)]
    waiting = schedule([_capped("b", 2, allowed=frozenset({"G2", "G3"}))], GPUS, {"G2"}, now=0, reserve_after=HOUR)
    assert waiting.grants == [] and "2 GPUs" in waiting.waiting["b"]


def test_restriction_note_explains_the_wait():
    request = _capped("a", 4, allowed=frozenset({"G1", "G2", "G3"}), restricted="GPU 0 reserved for vision-lab")
    result = schedule([request], GPUS, set(), now=0, reserve_after=HOUR)
    assert result.waiting["a"] == "waiting for 4 GPUs; GPU 0 reserved for vision-lab"


def test_a_capped_request_does_not_reserve_gpus_it_cannot_use():
    cap = Cap("user:1", 1, "alice already holds {used} of {limit} GPU(s)")
    queue = [_capped("old", caps=[cap], at=0), _capped("new", at=7 * HOUR)]
    result = schedule(queue, GPUS, set(), now=8 * HOUR, reserve_after=6 * HOUR, usage={"user:1": 1})
    assert [g.lease_id for g in result.grants] == ["new"]
