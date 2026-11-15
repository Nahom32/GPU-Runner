"""The broker's policing pass (spec section 5.8)."""

from __future__ import annotations

import time

from support import submit, wait_for_state, wait_until

ALICE, BOB = 50001, 50002
OPEN = 'version = 1\n[access]\nusers_group = ""\n'


def _events(broker, kind):
    return [e for e in broker.call_soon_and_wait(broker.store.audit_events) if e["event_type"] == kind]


def test_unleased_gpu_use_is_reported_once_and_shown(start_broker, link, fake_gpus):
    owners = {4242: BOB}
    broker = start_broker(policy=OPEN, pid_owner=owners.get, monitoring_interval="0.1s")
    fake_gpus.set_processes("GPU-fake-1", [(4242, 3 * 2**30)])
    wait_until(lambda: _events(broker, "UNLEASED_GPU_USE"), timeout=5)
    time.sleep(0.5)  # several more passes
    (event,) = _events(broker, "UNLEASED_GPU_USE")
    assert event["actor_username"] == "bob"
    assert event["payload"]["gpu_index"] == 1 and event["payload"]["pid"] == 4242

    view = {g.index: g for g in link("carol", hello=False).call("gpus").payload.gpus}
    assert view[1].unleased == ["bob (pid 4242)"]
    fake_gpus.set_processes("GPU-fake-1", [])
    wait_until(lambda: not {g.index: g for g in link("carol", hello=False).call("gpus").payload.gpus}[1].unleased)


def test_detection_happens_within_two_intervals(start_broker, fake_gpus):
    broker = start_broker(policy=OPEN, pid_owner={7: BOB}.get, monitoring_interval="0.3s")
    time.sleep(0.4)
    fake_gpus.set_processes("GPU-fake-0", [(7, 1)])
    started = time.monotonic()
    wait_until(lambda: _events(broker, "UNLEASED_GPU_USE"), timeout=5, interval=0.02)
    assert time.monotonic() - started <= 0.6 + 0.2


def test_over_the_memory_limit_with_warn_records_a_violation(start_broker, link, fake_gpus):
    owners = {10: ALICE}
    broker = start_broker(
        policy=OPEN + '[defaults]\nmax_gpu_memory = "1G"\ngpu_memory_action = "warn"\n',
        pid_owner=owners.get, monitoring_interval="0.1s",
    )
    alice = link("alice")
    granted = alice.call("lease.request", {"job_id": "a1", "gpus": 1}).payload
    fake_gpus.set_processes(granted.gpu_uuids[0], [(10, 2 * 2**30)])
    wait_until(lambda: _events(broker, "POLICY_VIOLATION"), timeout=5)
    time.sleep(0.4)
    (violation,) = _events(broker, "POLICY_VIOLATION")
    assert violation["payload"]["action"] == "warn" and violation["lease_id"] == granted.lease_id
    assert alice.nothing_for("job.stop")
    state = broker.call_soon_and_wait(lambda: broker.store.get_lease(granted.lease_id)["state"])
    assert state == "ACTIVE"


def test_over_the_memory_limit_with_kill_stops_the_job(start_broker, user_supervisor, fake_gpus):
    owners: dict[int, int] = {}
    broker = start_broker(
        policy=OPEN + '[defaults]\nmax_gpu_memory = "1G"\ngpu_memory_action = "kill"\n',
        pid_owner=owners.get, monitoring_interval="0.1s",
    )
    alice = user_supervisor("alice")
    wait_until(lambda: ALICE in broker.call_soon_and_wait(broker.connected_users))
    job = submit(alice.client, "import time; time.sleep(60)", gpus=1)
    running = wait_for_state(alice.client, job.id, "RUNNING")
    owners[running.pid] = ALICE
    fake_gpus.set_processes(running.gpu_uuids[0], [(running.pid, 3 * 2**30)])
    done = wait_for_state(alice.client, job.id, "FAILED", timeout=15)
    assert done.end_reason == "policy_violation"
    assert _events(broker, "POLICY_VIOLATION")[0]["payload"]["action"] == "kill"


def test_policing_survives_nvml_failures(start_broker, link, fake_gpus):
    broker = start_broker(policy=OPEN, monitoring_interval="0.1s")
    alice = link("alice")
    granted = alice.call("lease.request", {"job_id": "a1", "gpus": 1}).payload
    fake_gpus.available = False
    time.sleep(0.4)
    fake_gpus.available = True
    state = broker.call_soon_and_wait(lambda: broker.store.get_lease(granted.lease_id)["state"])
    assert state == "ACTIVE"
