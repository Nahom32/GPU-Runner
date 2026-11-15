"""Heartbeats, expiry, and orphaned leases (spec section 5.7)."""

from __future__ import annotations

import time

from support import wait_until

ALICE, BOB = 50001, 50002
FAST = {"heartbeat_interval": "0.1s", "lease_ttl": "0.4s"}


def _request(conn, job_id, gpus=1):
    return conn.call("lease.request", {"job_id": job_id, "job_name": job_id, "gpus": gpus})


def _state(broker, lease_id):
    return broker.call_soon_and_wait(lambda: broker.store.get_lease(lease_id)["state"])


def _events(broker, lease_id):
    return [e["event_type"] for e in broker.call_soon_and_wait(lambda: broker.store.audit_events(lease_id=lease_id))]


def test_silent_lease_without_processes_expires_and_frees_its_gpus(start_broker, link):
    broker = start_broker(**FAST)
    alice, bob = link("alice"), link("bob")
    held = _request(alice, "a1", gpus=2).payload.lease_id
    waiting = _request(bob, "b1").payload.lease_id

    wait_until(lambda: _state(broker, held) == "EXPIRED", timeout=5)
    bob.wait_for("lease.granted", job_id="b1")
    assert _state(broker, waiting) == "ACTIVE"
    assert "LEASE_EXPIRED" in _events(broker, held)


def test_heartbeats_keep_a_lease_alive(start_broker, link):
    broker = start_broker(**FAST)
    alice = link("alice")
    lease = _request(alice, "a1").payload.lease_id
    deadline = time.monotonic() + 1.2
    while time.monotonic() < deadline:
        alice.send("lease.heartbeat", {"lease_ids": [lease]}, ref=None)
        time.sleep(0.1)
    assert _state(broker, lease) == "ACTIVE"


def test_silent_lease_with_live_processes_is_orphaned_not_freed(start_broker, link, fake_gpus):
    broker = start_broker(pid_owner={4242: ALICE}.get, **FAST)
    alice, bob = link("alice"), link("bob")
    granted = _request(alice, "a1", gpus=2).payload
    fake_gpus.set_processes(granted.gpu_uuids[0], [(4242, 2**30)])
    _request(bob, "b1")

    wait_until(lambda: _state(broker, granted.lease_id) == "ORPHANED", timeout=5)
    assert bob.nothing_for("lease.granted", seconds=0.6), "an orphan's GPUs must not be re-granted"
    assert "LEASE_ORPHANED" in _events(broker, granted.lease_id)
    view = link("carol", hello=False).call("gpus").payload
    assert {gpu.state for gpu in view.gpus} == {"orphaned"}

    fake_gpus.set_processes(granted.gpu_uuids[0], [])
    wait_until(lambda: _state(broker, granted.lease_id) == "RELEASED", timeout=5)
    bob.wait_for("lease.granted", job_id="b1")


def test_a_reconnecting_supervisor_reclaims_its_orphaned_lease(start_broker, link, fake_gpus):
    broker = start_broker(pid_owner={4242: ALICE}.get, **FAST)
    alice = link("alice")
    granted = _request(alice, "a1").payload
    fake_gpus.set_processes(granted.gpu_uuids[0], [(4242, 1)])
    alice.close()
    wait_until(lambda: _state(broker, granted.lease_id) == "ORPHANED", timeout=5)

    again = link("alice")
    reply = again.call(
        "lease.reclaim",
        {"job_id": "a1", "lease_id": granted.lease_id, "gpu_uuids": granted.gpu_uuids},
    )
    assert (reply.type, reply.payload.lease_id) == ("lease.reclaimed", granted.lease_id)
    assert _state(broker, granted.lease_id) == "ACTIVE"
    assert "LEASE_RECLAIMED" in _events(broker, granted.lease_id)


def test_heartbeat_on_an_orphaned_lease_revives_it(start_broker, link, fake_gpus):
    broker = start_broker(pid_owner={4242: ALICE}.get, **FAST)
    alice = link("alice")
    granted = _request(alice, "a1").payload
    fake_gpus.set_processes(granted.gpu_uuids[0], [(4242, 1)])
    wait_until(lambda: _state(broker, granted.lease_id) == "ORPHANED", timeout=5)
    alice.call("lease.heartbeat", {"lease_ids": [granted.lease_id]})
    assert _state(broker, granted.lease_id) == "ACTIVE"


def test_other_users_processes_do_not_keep_a_lease(start_broker, link, fake_gpus):
    broker = start_broker(pid_owner={4242: BOB}.get, **FAST)
    alice = link("alice")
    granted = _request(alice, "a1").payload
    fake_gpus.set_processes(granted.gpu_uuids[0], [(4242, 1)])
    wait_until(lambda: _state(broker, granted.lease_id) == "EXPIRED", timeout=5)


def test_without_nvml_a_silent_lease_is_kept_as_orphaned(start_broker, link, fake_gpus):
    broker = start_broker(**FAST)
    alice = link("alice")
    granted = _request(alice, "a1").payload
    fake_gpus.available = False
    try:
        wait_until(lambda: _state(broker, granted.lease_id) == "ORPHANED", timeout=5)
    finally:
        fake_gpus.available = True


def test_reclaiming_an_expired_lease_regrants_free_gpus(start_broker, link):
    broker = start_broker(**FAST)
    alice = link("alice")
    granted = _request(alice, "a1").payload
    wait_until(lambda: _state(broker, granted.lease_id) == "EXPIRED", timeout=5)
    reply = alice.call(
        "lease.reclaim", {"job_id": "a1", "lease_id": granted.lease_id, "gpu_uuids": granted.gpu_uuids}
    )
    assert reply.type == "lease.reclaimed"
    assert reply.payload.lease_id != granted.lease_id
    assert reply.payload.gpu_uuids == granted.gpu_uuids


def test_reclaiming_gpus_someone_else_now_holds_is_refused(start_broker, link):
    broker = start_broker(**FAST)
    alice, bob = link("alice"), link("bob")
    granted = _request(alice, "a1", gpus=2).payload
    _request(bob, "b1", gpus=2)
    wait_until(lambda: _state(broker, granted.lease_id) == "EXPIRED", timeout=5)
    bob.wait_for("lease.granted", job_id="b1")
    # Keep bob's lease alive while alice tries to take the GPUs back.
    bob_lease = broker.call_soon_and_wait(lambda: broker.store.find_live(BOB, "b1")["id"])
    bob.call("lease.heartbeat", {"lease_ids": [bob_lease]})
    reply = alice.call(
        "lease.reclaim", {"job_id": "a1", "lease_id": granted.lease_id, "gpu_uuids": granted.gpu_uuids}
    )
    assert reply.type == "lease.lost"
    events = [e["event_type"] for e in broker.call_soon_and_wait(broker.store.audit_events)]
    assert "LEASE_CONFLICT" in events
