"""The system broker over real sockets (spec sections 5.4, 5.6, 6.1)."""

from __future__ import annotations

import os
import pwd
import stat

import pytest

from support import wait_until


def _request(conn, job_id, gpus=1, **extra):
    return conn.call("lease.request", {"job_id": job_id, "job_name": job_id, "gpus": gpus, **extra})


def test_socket_is_group_accessible_only(start_broker, broker_dir):
    start_broker()
    mode = stat.S_IMODE((broker_dir / "broker.sock").stat().st_mode)
    assert mode == 0o660


def test_hello_identifies_the_caller_from_the_kernel(start_broker, link):
    start_broker()
    conn = link(None, hello=False)
    welcome = conn.call("hello")
    assert welcome.type == "welcome"
    assert welcome.payload.uid == os.getuid()
    assert welcome.payload.username == pwd.getpwuid(os.getuid()).pw_name
    assert welcome.payload.heartbeat_interval == 10
    assert welcome.payload.lease_ttl == 120


def test_one_supervisor_connection_per_user(start_broker, link):
    start_broker()
    first = link("alice")
    second = link("alice", hello=False)
    reply = second.call("hello")
    assert (reply.type, reply.payload.code) == ("error", "already_connected")
    first.close()
    wait_until(lambda: second.call("hello").type == "welcome")


def test_lease_requests_need_a_hello_first(start_broker, link):
    start_broker()
    conn = link("alice", hello=False)
    reply = _request(conn, "j1")
    assert (reply.type, reply.payload.code) == ("error", "hello_required")
    assert conn.call("gpus").type == "gpus.view"  # views need no hello


def test_a_request_that_fits_is_granted_in_the_reply(start_broker, link):
    start_broker()
    alice = link("alice")
    reply = _request(alice, "j1")
    assert reply.type == "lease.granted"
    assert reply.payload.gpu_uuids == ["GPU-fake-0"]
    assert reply.payload.job_id == "j1"


def test_requests_queue_across_users_and_start_when_gpus_free_up(start_broker, link):
    start_broker()
    alice, bob = link("alice"), link("bob")
    held = _request(alice, "a1", gpus=2)
    assert held.type == "lease.granted"

    queued = _request(bob, "b1")
    assert queued.type == "lease.queued"
    assert queued.payload.position == 1

    assert alice.call("lease.release", {"lease_id": held.payload.lease_id}).type == "ok"
    granted = bob.wait_for("lease.granted", job_id="b1")
    assert granted.ref is None
    assert granted.payload.lease_id == queued.payload.lease_id
    assert granted.payload.gpu_uuids == ["GPU-fake-0"]


def test_repeating_a_request_returns_the_same_lease(start_broker, link):
    start_broker()
    alice = link("alice")
    first = _request(alice, "j1")
    again = _request(alice, "j1")
    assert (again.type, again.payload.lease_id) == ("lease.granted", first.payload.lease_id)

    bob = link("bob")
    _request(bob, "b-hold", gpus=1)
    q1 = _request(bob, "b-wait", gpus=2)
    q2 = _request(bob, "b-wait", gpus=2)
    assert (q2.type, q2.payload.lease_id) == ("lease.queued", q1.payload.lease_id)


def test_specific_gpu_indices_resolve_to_uuids(start_broker, link):
    start_broker()
    alice = link("alice")
    assert _request(alice, "j1", gpu_ids=[1]).payload.gpu_uuids == ["GPU-fake-1"]


def test_impossible_requests_are_denied_and_audited(start_broker, link):
    broker = start_broker()
    alice = link("alice")
    reply = _request(alice, "j1", gpus=3)
    assert (reply.type, reply.payload.code) == ("error", "request_denied")
    assert "this host has 2" in reply.payload.message
    reply = _request(alice, "j2", gpu_ids=[7])
    assert "GPU 7" in reply.payload.message
    check = alice.call("lease.check", {"gpus": 3})
    assert check.payload.code == "request_denied"
    assert alice.call("lease.check", {"gpus": 2}).type == "ok"
    events = [e["event_type"] for e in broker.call_soon_and_wait(broker.store.audit_events)]
    assert events.count("REQUEST_DENIED") == 2


def test_cancelled_request_is_never_granted(start_broker, link):
    start_broker()
    alice, bob = link("alice"), link("bob")
    held = _request(alice, "a1", gpus=2)
    _request(bob, "b1")
    assert bob.call("lease.cancel", {"job_id": "b1"}).type == "ok"
    alice.call("lease.release", {"lease_id": held.payload.lease_id})
    assert bob.nothing_for("lease.granted")


def test_per_user_queue_limit(start_broker, link):
    start_broker(max_queued=1)
    alice, bob = link("alice"), link("bob")
    _request(alice, "a1", gpus=2)
    assert _request(bob, "b1").type == "lease.queued"
    reply = _request(bob, "b2")
    assert (reply.type, reply.payload.code) == ("error", "queue_limit")


def test_users_cannot_release_each_others_leases(start_broker, link):
    start_broker()
    alice, bob = link("alice"), link("bob")
    held = _request(alice, "a1")
    reply = bob.call("lease.release", {"lease_id": held.payload.lease_id})
    assert (reply.type, reply.payload.code) == ("error", "forbidden")


def test_release_is_idempotent(start_broker, link):
    start_broker()
    alice = link("alice")
    held = _request(alice, "a1")
    assert alice.call("lease.release", {"lease_id": held.payload.lease_id}).type == "ok"
    assert alice.call("lease.release", {"lease_id": held.payload.lease_id}).type == "ok"
    assert alice.call("lease.release", {"lease_id": "unknown"}).type == "ok"


def test_disconnected_requesters_are_skipped_until_they_return(start_broker, link):
    broker = start_broker()
    alice, bob, carol = link("alice"), link("bob"), link("carol")
    held = _request(alice, "a1", gpus=2)
    _request(bob, "b1", gpus=2)
    bob.close()
    wait_until(lambda: 50002 not in broker.call_soon_and_wait(broker.connected_users))

    alice.call("lease.release", {"lease_id": held.payload.lease_id})
    assert _request(carol, "c1").type == "lease.granted"  # bob is away; carol goes first

    bob_again = link("bob")
    # Bob re-requests after reconnecting (as his supervisor would) and keeps his place.
    reply = _request(bob_again, "b1", gpus=2)
    assert reply.type == "lease.queued"
    assert reply.payload.position == 1


def test_queue_positions_are_pushed_when_they_change(start_broker, link):
    start_broker()
    alice, bob, carol = link("alice"), link("bob"), link("carol")
    held = _request(alice, "a1", gpus=2)
    _request(bob, "b1", gpus=2)
    assert _request(carol, "c1", gpus=2).payload.position == 2
    bob.call("lease.cancel", {"job_id": "b1"})
    carol.wait_for("queue.positions", positions={"c1": 1})
    assert held.type == "lease.granted"


def test_gpus_and_queue_views(start_broker, link):
    start_broker()
    alice, bob = link("alice"), link("bob")
    _request(alice, "train", gpus=1)
    _request(bob, "eval", gpus=2)

    view = link("carol", hello=False).call("gpus").payload
    by_index = {gpu.index: gpu for gpu in view.gpus}
    assert (by_index[0].state, by_index[0].holder, by_index[0].job_name) == ("leased", "alice", "train")
    assert by_index[1].state == "free"
    assert [(q.username, q.job_name, q.position) for q in view.queue] == [("bob", "eval", 1)]
    assert "2 GPUs" in view.queue[0].reason

    queue = link("carol", hello=False).call("queue").payload.requests
    assert [q.job_id for q in queue] == ["eval"]


def test_broker_pushes_job_stop_to_the_owner(start_broker, link):
    broker = start_broker()
    alice = link("alice")
    _request(alice, "a1")
    assert broker.call_soon_and_wait(lambda: broker.send_stop(50001, "a1", "admin_kill")) is True
    stop = alice.wait_for("job.stop")
    assert (stop.payload.job_id, stop.payload.reason) == ("a1", "admin_kill")
    assert broker.call_soon_and_wait(lambda: broker.send_stop(50002, "x", "admin_kill")) is False


def test_supervisor_frames_are_rejected_on_the_broker_socket(start_broker, broker_dir):
    import json
    import socket

    from gpu_run.protocol import PROTOCOL_VERSION

    start_broker()
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(5)
    sock.connect(str(broker_dir / "alice.sock"))
    try:
        sock.sendall(json.dumps({"version": PROTOCOL_VERSION, "type": "submit", "payload": {}}).encode() + b"\n")
        reply = json.loads(sock.makefile("rb").readline())
    finally:
        sock.close()
    assert reply["payload"]["code"] == "protocol"
    assert "broker requests" in reply["payload"]["message"]


@pytest.mark.parametrize("user", ["alice", "bob"])
def test_grants_are_audited_with_the_holder(start_broker, link, user):
    broker = start_broker()
    conn = link(user)
    lease_id = _request(conn, "j1").payload.lease_id
    events = broker.call_soon_and_wait(lambda: broker.store.audit_events(lease_id=lease_id))
    assert [e["event_type"] for e in events] == ["LEASE_GRANTED"]
    assert events[0]["actor_username"] == user
