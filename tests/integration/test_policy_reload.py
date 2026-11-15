"""Policy reload safety (spec section 6.4)."""

from __future__ import annotations

import os
import signal
import sqlite3
import subprocess

import pytest

from gpu_run.broker.server import BrokerStartupError
from gpu_run.client import BrokerViewClient, SupervisorUnavailable
from support import PYTHON, submit, wait_for_state, wait_until

ONE = "version = 1\n[defaults]\nmax_gpus = 1\n"
TWO = "version = 1\n[defaults]\nmax_gpus = 2\n"


def _request(conn, job_id, gpus=1):
    return conn.call("lease.request", {"job_id": job_id, "job_name": job_id, "gpus": gpus})


def _reload(broker, broker_dir, text, actor=None):
    (broker_dir / "policy.toml").write_text(text)
    return broker.call_soon_and_wait(lambda: broker.reload_policy(actor))


def _events(broker):
    return broker.call_soon_and_wait(broker.store.audit_events)


def test_a_valid_reload_takes_effect_and_is_recorded(start_broker, link, broker_dir):
    from conftest import USERS

    broker = start_broker(policy=ONE)
    alice = link("alice")
    assert _request(alice, "a1", gpus=2).payload.code == "request_denied"

    result = _reload(broker, broker_dir, TWO, actor=USERS["root-admin"])
    assert result.accepted and len(result.hash) == 64
    assert _request(alice, "a2", gpus=2).type == "lease.granted"

    versions = broker.call_soon_and_wait(broker.store.policy_versions)
    assert [(v["accepted"], v["loaded_by"]) for v in versions] == [(True, "startup"), (True, "root-admin")]
    reloaded = [e for e in _events(broker) if e["event_type"] == "POLICY_RELOADED"]
    assert reloaded[-1]["actor_username"] == "root-admin"
    assert reloaded[-1]["payload"]["hash"] == result.hash


def test_an_invalid_reload_is_rejected_and_the_old_policy_stays(start_broker, link, broker_dir):
    broker = start_broker(policy=ONE)
    result = _reload(broker, broker_dir, "version = 1\n[defaults]\nmax_gpus = \"many\"\n")
    assert not result.accepted
    assert "max_gpus" in result.error
    assert _request(link("alice"), "a1", gpus=2).payload.code == "request_denied"  # still limited to 1
    assert "POLICY_REJECTED" in [e["event_type"] for e in _events(broker)]
    assert broker.call_soon_and_wait(broker.store.policy_versions)[-1]["accepted"] is False


def test_a_reload_naming_unknown_gpus_is_rejected(start_broker, broker_dir):
    broker = start_broker(policy=ONE)
    result = _reload(broker, broker_dir, "version = 1\n[groups.nlp-lab]\ngpus = [0, 7]\n")
    assert not result.accepted
    assert "GPU 7" in result.error and "groups.nlp-lab" in result.error


def test_a_missing_file_on_reload_is_rejected(start_broker, broker_dir):
    broker = start_broker(policy=ONE)
    (broker_dir / "policy.toml").unlink()
    result = broker.call_soon_and_wait(lambda: broker.reload_policy(None))
    assert not result.accepted and "cannot read" in result.error


def test_queued_requests_the_new_policy_forbids_are_denied(start_broker, link, broker_dir):
    broker = start_broker(policy=TWO)
    alice, bob = link("alice"), link("bob")
    held = _request(alice, "a1", gpus=2)
    _request(bob, "b1", gpus=2)

    _reload(broker, broker_dir, ONE)
    denied = bob.wait_for("lease.denied", job_id="b1")
    assert "may hold at most 1" in denied.payload.reason
    lease = broker.call_soon_and_wait(lambda: broker.store.find_live(50002, "b1"))
    assert lease is None
    assert "REQUEST_DENIED" in [e["event_type"] for e in _events(broker)]

    state = broker.call_soon_and_wait(lambda: broker.store.get_lease(held.payload.lease_id)["state"])
    assert state == "ACTIVE", "a reload never takes GPUs away from a running job"


def test_a_supervisor_fails_its_queued_job_when_the_policy_forbids_it(start_broker, user_supervisor, broker_dir):
    broker = start_broker(policy=TWO)
    alice, bob = user_supervisor("alice"), user_supervisor("bob")
    wait_until(lambda: {50001, 50002} <= broker.call_soon_and_wait(broker.connected_users))
    submit(alice.client, "import time; time.sleep(60)", gpus=2)
    queued = submit(bob.client, "pass", gpus=2)
    _reload(broker, broker_dir, ONE)
    failed = wait_for_state(bob.client, queued.id, "FAILED")
    assert failed.end_reason == "request_denied"


def test_an_offline_supervisor_learns_of_the_denial_when_it_reconnects(start_broker, user_supervisor, broker_dir):
    broker = start_broker(policy=TWO)
    alice, bob = user_supervisor("alice"), user_supervisor("bob")
    wait_until(lambda: {50001, 50002} <= broker.call_soon_and_wait(broker.connected_users))
    submit(alice.client, "import time; time.sleep(60)", gpus=2)
    queued = submit(bob.client, "pass", gpus=2)
    bob.stop()
    wait_until(lambda: 50002 not in broker.call_soon_and_wait(broker.connected_users))
    _reload(broker, broker_dir, ONE)
    bob = user_supervisor.restart(bob)
    assert wait_for_state(bob.client, queued.id, "FAILED").end_reason == "request_denied"


def test_the_broker_refuses_to_start_with_an_invalid_policy(start_broker):
    with pytest.raises(BrokerStartupError) as exc_info:
        start_broker(policy="version = 1\n[defaults]\nbogus = 1\n")
    assert "bogus" in str(exc_info.value)


def test_sighup_reloads_the_policy(broker_dir):
    # The real test user is not in gpu-users, so open access for this broker.
    open_access = '[access]\nusers_group = ""\n'
    (broker_dir / "policy.toml").write_text(ONE + open_access)
    config = broker_dir / "broker.toml"
    config.write_text(
        f'[broker]\nsocket_path = "{broker_dir}/broker.sock"\nstate_dir = "{broker_dir}"\n'
        f'socket_group = ""\npolicy_path = "{broker_dir}/policy.toml"\n'
    )
    proc = subprocess.Popen(
        [PYTHON, "-m", "gpu_run.broker.server"],
        env={**os.environ, "GPU_BROKER_CONFIG": str(config), "GPU_BROKER_FAKE_GPUS": "1"},
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
    )
    try:
        views = BrokerViewClient(broker_dir / "broker.sock", timeout=5)

        def up():
            try:
                return views.request("gpus").type == "gpus.view"
            except (SupervisorUnavailable, OSError):
                return False

        wait_until(up, timeout=15)
        (broker_dir / "policy.toml").write_text(TWO + open_access)
        os.kill(proc.pid, signal.SIGHUP)

        def reloaded():
            conn = sqlite3.connect(broker_dir / "broker.db")
            try:
                return conn.execute("SELECT COUNT(*) FROM policy_versions WHERE accepted = 1").fetchone()[0] == 2
            finally:
                conn.close()

        wait_until(reloaded, timeout=10)
        assert proc.poll() is None, "SIGHUP must reload, not stop, the broker"
    finally:
        proc.terminate()
        proc.wait(10)
