"""Access control and admin commands (spec sections 4.2 and 6.1)."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from gpu_run.cli import app
from support import PYTHON, submit, wait_for_state, wait_until

try:
    runner = CliRunner(mix_stderr=False)
except TypeError:
    runner = CliRunner()

POLICY = 'version = 1\n[access]\nusers_group = "gpu-users"\nadmins_group = "gpu-admins"\n'
SLEEP = "import time; time.sleep(60)"
ADMIN_MESSAGES = [
    ("admin.status", {}),
    ("admin.reload", {}),
    ("admin.drain", {"gpu": "0"}),
    ("admin.undrain", {"gpu": "0"}),
    ("admin.kill", {"job_id": "x"}),
    ("admin.preempt", {"job_id": "x"}),
    ("admin.audit", {}),
]


def _connected(broker, *uids):
    return set(uids) <= broker.call_soon_and_wait(broker.connected_users)


@pytest.fixture
def admin_cli(broker_dir, tmp_path):
    def _run(*args, user="root-admin"):
        config = tmp_path / f"{user}.toml"
        config.write_text(f'[server]\nstate_dir = "/tmp"\nbroker_socket = "{broker_dir / (user + ".sock")}"\n')
        return runner.invoke(app, ["--config", str(config), *args])

    return _run


def test_people_outside_the_users_group_are_refused(start_broker, link):
    start_broker(policy=POLICY)
    reply = link("mallory", hello=False).recv()  # refused as soon as the connection opens
    assert (reply.type, reply.payload.code) == ("error", "not_authorized")
    assert "gpu-users" in reply.payload.message


def test_losing_group_membership_applies_immediately(start_broker, link):
    from conftest import USERS
    from gpu_run.broker.identity import Identity

    start_broker(policy=POLICY)
    carol = link("carol")
    original = USERS["carol"]
    USERS["carol"] = Identity(original.uid, original.username, frozenset())
    try:
        reply = carol.call("lease.request", {"job_id": "c1", "gpus": 1})
        assert reply.payload.code == "not_authorized"
    finally:
        USERS["carol"] = original


@pytest.mark.parametrize("msg_type,payload", ADMIN_MESSAGES)
def test_non_admins_cannot_run_admin_commands(start_broker, link, msg_type, payload):
    start_broker(policy=POLICY)
    reply = link("alice", hello=False).call(msg_type, payload)
    assert (reply.type, reply.payload.code) == ("error", "forbidden")
    assert "gpu-admins" in reply.payload.message


def test_admin_status_shows_leases_queue_and_policy(start_broker, link):
    broker = start_broker(policy=POLICY)
    alice, bob = link("alice"), link("bob")
    alice.call("lease.request", {"job_id": "a1", "job_name": "train", "gpus": 2})
    bob.call("lease.request", {"job_id": "b1", "job_name": "eval", "gpus": 1})
    status = link("root-admin", hello=False).call("admin.status").payload
    assert status.policy_hash == broker.policy_hash
    assert sorted(status.connected_users) == ["alice", "bob"]
    assert [(l.username, l.job_name, l.state) for l in status.leases] == [("alice", "train", "ACTIVE")]
    assert [q.username for q in status.queue] == ["bob"]


def test_drain_stops_new_grants_and_undrain_restores_them(start_broker, link):
    start_broker(policy=POLICY)
    admin, alice = link("root-admin", hello=False), link("alice")
    assert "drained" in admin.call("admin.drain", {"gpu": "0"}).payload.message
    assert alice.call("lease.request", {"job_id": "a1", "gpus": 1}).payload.gpu_uuids == ["GPU-fake-1"]
    assert alice.call("lease.request", {"job_id": "a2", "gpus": 1}).type == "lease.queued"
    gpus = {g.index: g.state for g in admin.call("gpus").payload.gpus}
    assert gpus[0] == "drained"
    admin.call("admin.undrain", {"gpu": "GPU-fake-0"})
    alice.wait_for("lease.granted", job_id="a2")


def test_draining_a_leased_gpu_lets_the_lease_finish(start_broker, link):
    start_broker(policy=POLICY)
    admin, alice, bob = link("root-admin", hello=False), link("alice"), link("bob")
    held = alice.call("lease.request", {"job_id": "a1", "gpus": 1}).payload
    reply = admin.call("admin.drain", {"gpu": "0"})
    assert "keeps running" in reply.payload.message
    alice.call("lease.release", {"lease_id": held.lease_id})
    bob.call("lease.request", {"job_id": "b1", "gpus": 2})
    assert bob.nothing_for("lease.granted"), "a drained GPU is never granted again"


def test_unknown_gpu_or_job(start_broker, link):
    start_broker(policy=POLICY)
    admin = link("root-admin", hello=False)
    assert admin.call("admin.drain", {"gpu": "9"}).payload.code == "not_found"
    reply = admin.call("admin.kill", {"job_id": "nope"})
    assert reply.payload.code == "not_found" and "CPU-only" in reply.payload.message


def test_admin_kill_of_a_running_job(start_broker, user_supervisor, link):
    broker = start_broker(policy=POLICY)
    alice = user_supervisor("alice")
    wait_until(lambda: _connected(broker, 50001))
    job = submit(alice.client, SLEEP, gpus=1)
    wait_for_state(alice.client, job.id, "RUNNING")
    reply = link("root-admin", hello=False).call("admin.kill", {"job_id": job.id})
    assert reply.type == "admin.ok"
    done = wait_for_state(alice.client, job.id, "CANCELLED", timeout=15)
    assert done.end_reason == "admin_kill"
    wait_until(lambda: broker.call_soon_and_wait(lambda: broker.store.get_lease(done.lease_id))["end_reason"] == "admin_kill")
    actions = [e for e in broker.call_soon_and_wait(broker.store.audit_events) if e["event_type"] == "ADMIN_ACTION"]
    assert actions[-1]["actor_username"] == "root-admin" and actions[-1]["payload"]["action"] == "kill"


def test_admin_kill_of_a_queued_job(start_broker, user_supervisor, link):
    broker = start_broker(policy=POLICY)
    alice, bob = user_supervisor("alice"), user_supervisor("bob")
    wait_until(lambda: _connected(broker, 50001, 50002))
    submit(alice.client, SLEEP, gpus=2)
    queued = submit(bob.client, "pass", gpus=1)
    link("root-admin", hello=False).call("admin.kill", {"job_id": queued.id})
    assert wait_for_state(bob.client, queued.id, "CANCELLED").end_reason == "admin_kill"


def test_admin_kill_of_a_queued_job_whose_owner_is_offline_sticks(start_broker, user_supervisor, link):
    broker = start_broker(policy=POLICY)
    alice, bob = user_supervisor("alice"), user_supervisor("bob")
    wait_until(lambda: _connected(broker, 50001, 50002))
    submit(alice.client, SLEEP, gpus=2)
    queued = submit(bob.client, "pass", gpus=1)
    bob.stop()
    wait_until(lambda: not _connected(broker, 50002))
    assert link("root-admin", hello=False).call("admin.kill", {"job_id": queued.id}).type == "admin.ok"
    bob = user_supervisor.restart(bob)
    assert wait_for_state(bob.client, queued.id, "CANCELLED").end_reason == "admin_kill"


def test_admin_is_told_when_the_owners_supervisor_is_unreachable(start_broker, user_supervisor, link):
    broker = start_broker(policy=POLICY)
    alice = user_supervisor("alice")
    wait_until(lambda: _connected(broker, 50001))
    job = submit(alice.client, SLEEP, gpus=1)
    wait_for_state(alice.client, job.id, "RUNNING")
    alice.stop()
    wait_until(lambda: not _connected(broker, 50001))
    reply = link("root-admin", hello=False).call("admin.kill", {"job_id": job.id})
    assert reply.payload.code == "supervisor_unreachable"
    assert "alice's supervisor is not connected" in reply.payload.message


def test_preempt_stops_the_job_and_queues_a_linked_copy(start_broker, user_supervisor, link):
    broker = start_broker(policy=POLICY)
    alice, bob, carol = user_supervisor("alice"), user_supervisor("bob"), user_supervisor("carol")
    wait_until(lambda: _connected(broker, 50001, 50002, 50003))
    hog = submit(alice.client, SLEEP, gpus=2)
    wait_for_state(alice.client, hog.id, "RUNNING")
    waiting = submit(bob.client, "import time; time.sleep(1)", gpus=2)

    reply = link("root-admin", hello=False).call("admin.preempt", {"job_id": hog.id})
    assert reply.type == "admin.ok"
    assert wait_for_state(alice.client, hog.id, "CANCELLED", timeout=15).end_reason == "preempted"
    wait_for_state(bob.client, waiting.id, "RUNNING", timeout=10)  # bob, already waiting, goes first

    def copy():
        jobs = alice.client.request("list").payload.jobs
        return next((j for j in jobs if j.parent_job_id == hog.id), None)

    wait_until(lambda: copy() is not None and copy().state == "QUEUED")
    later = submit(carol.client, "pass", gpus=2)  # submitted after the preemption
    queue = link("carol", hello=False).call("queue").payload.requests
    assert [q.username for q in queue] == ["alice", "carol"], "the copy is ahead of later requests"
    wait_for_state(alice.client, copy().id, "RUNNING", timeout=15)
    assert later.state == "QUEUED"


def test_preempting_a_queued_job_is_refused(start_broker, link):
    start_broker(policy=POLICY)
    alice, bob = link("alice"), link("bob")
    alice.call("lease.request", {"job_id": "a1", "gpus": 2})
    bob.call("lease.request", {"job_id": "b1", "gpus": 1})
    assert link("root-admin", hello=False).call("admin.preempt", {"job_id": "b1"}).payload.code == "invalid_state"


def test_admin_cli(start_broker, link, admin_cli, broker_dir, tmp_path):
    start_broker(policy=POLICY)
    link("alice").call("lease.request", {"job_id": "a1", "job_name": "train", "gpus": 1})

    status = admin_cli("admin", "status")
    assert status.exit_code == 0, status.stderr
    assert "Policy:" in status.stdout and "alice" in status.stdout and "train" in status.stdout

    assert "drained" in admin_cli("admin", "drain", "1").stdout
    assert "available again" in admin_cli("admin", "undrain", "1").stdout

    (broker_dir / "policy.toml").write_text(POLICY + "[defaults]\nmax_gpus = 2\n")
    reload = admin_cli("admin", "reload")
    assert reload.exit_code == 0 and "applied" in reload.stdout

    (broker_dir / "policy.toml").write_text("version = 1\n[nope]\n")
    rejected = admin_cli("admin", "reload")
    assert rejected.exit_code == 1 and "kept the previous policy" in rejected.stderr

    audit = admin_cli("admin", "audit", "--since", "1h")
    assert audit.exit_code == 0
    assert "ADMIN_ACTION" in audit.stdout and "root-admin" in audit.stdout and "POLICY_REJECTED" in audit.stdout

    forbidden = admin_cli("admin", "status", user="alice")
    assert forbidden.exit_code == 1 and "gpu-admins" in forbidden.stderr


def test_policy_check_runs_offline(admin_cli, tmp_path):
    good = tmp_path / "good.toml"
    good.write_text('version = 1\n[groups.nlp-lab]\nmax_gpus = 2\n[users.alice]\nmax_gpus = 4\n')
    result = admin_cli("admin", "policy", "check", str(good))
    assert result.exit_code == 0
    assert "valid" in result.stdout and "1 group" in result.stdout and "1 user" in result.stdout

    bad = tmp_path / "bad.toml"
    bad.write_text("version = 1\n[defaults]\nmax_gpus = -3\n")
    result = admin_cli("admin", "policy", "check", str(bad))
    assert result.exit_code == 1 and "defaults.max_gpus" in result.stderr
