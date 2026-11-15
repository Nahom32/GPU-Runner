"""Broker restart reconciliation (spec section 8)."""

from __future__ import annotations

import sqlite3
import time

import pytest

from gpu_run.broker.server import BrokerStartupError
from support import wait_until

FAST = {"heartbeat_interval": "0.1s", "lease_ttl": "0.5s"}


def _request(conn, job_id, gpus=1):
    return conn.call("lease.request", {"job_id": job_id, "job_name": job_id, "gpus": gpus})


def _state(broker, lease_id):
    return broker.call_soon_and_wait(lambda: broker.store.get_lease(lease_id)["state"])


def test_restart_restores_leases_and_the_queue_order(start_broker, link):
    first = start_broker()
    alice, bob, carol = link("alice"), link("bob"), link("carol")
    held = _request(alice, "a1", gpus=2).payload
    b1 = _request(bob, "b1").payload
    c1 = _request(carol, "c1").payload
    first.test_runner.stop()
    for conn in (alice, bob, carol):
        conn.close()

    second = start_broker()
    assert _state(second, held.lease_id) == "ACTIVE"
    carol2, bob2 = link("carol"), link("bob")
    assert _request(carol2, "c1").payload.position == 2
    reply = _request(bob2, "b1")
    assert (reply.type, reply.payload.lease_id, reply.payload.position) == ("lease.queued", b1.lease_id, 1)

    alice2 = link("alice")
    reclaimed = alice2.call(
        "lease.reclaim", {"job_id": "a1", "lease_id": held.lease_id, "gpu_uuids": held.gpu_uuids}
    )
    assert (reclaimed.type, reclaimed.payload.lease_id) == ("lease.reclaimed", held.lease_id)
    alice2.call("lease.release", {"lease_id": held.lease_id})
    bob2.wait_for("lease.granted", job_id="b1")
    carol2.wait_for("lease.granted", job_id="c1")
    assert c1.lease_id


def test_restored_leases_get_a_fresh_ttl_to_be_reclaimed(start_broker, link):
    first = start_broker(**FAST)
    alice = link("alice")
    lease = _request(alice, "a1").payload.lease_id
    alice.close()
    first.test_runner.stop()
    time.sleep(0.8)  # longer than the TTL while the broker is down

    second = start_broker(**FAST)
    assert _state(second, lease) == "ACTIVE", "a lease must not expire the moment the broker restarts"
    wait_until(lambda: _state(second, lease) == "EXPIRED", timeout=5)


def test_leases_from_a_previous_boot_expire_at_once(start_broker, link, broker_dir):
    first = start_broker()
    alice = link("alice")
    lease = _request(alice, "a1").payload.lease_id
    alice.close()
    first.test_runner.stop()

    conn = sqlite3.connect(broker_dir / "broker.db")
    with conn:
        conn.execute("UPDATE leases SET boot_id = 'a-previous-boot' WHERE id = ?", (lease,))
    conn.close()

    second = start_broker()
    assert _state(second, lease) == "EXPIRED"
    events = [e["event_type"] for e in second.call_soon_and_wait(lambda: second.store.audit_events(lease_id=lease))]
    assert "LEASE_EXPIRED" in events


def test_second_broker_on_the_same_socket_refuses(start_broker):
    start_broker()
    with pytest.raises(BrokerStartupError):
        start_broker()
