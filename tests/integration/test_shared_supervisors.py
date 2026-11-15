"""Several users' supervisors sharing GPUs through the system broker (spec section 5)."""

from __future__ import annotations

import pytest

from gpu_run.client import SupervisorError
from support import submit, wait_for_state, wait_until

SLEEP = "import time; time.sleep(60)"
FAST = {"heartbeat_interval": "0.1s", "lease_ttl": "0.5s"}
ALICE = 50001


def _broker_lease(broker, uid, job_id):
    return broker.call_soon_and_wait(lambda: broker.store.find_live(uid, job_id))


def _connected(broker, uid):
    return uid in broker.call_soon_and_wait(broker.connected_users)


def test_a_gpu_job_runs_on_gpus_granted_by_the_broker(start_broker, user_supervisor):
    broker = start_broker()
    alice = user_supervisor("alice")
    wait_until(lambda: _connected(broker, ALICE))
    code = "import os; print(os.environ['CUDA_VISIBLE_DEVICES'])"
    job = submit(alice.client, code, gpus=1)
    done = wait_for_state(alice.client, job.id, "SUCCEEDED")
    assert done.gpu_uuids == ["GPU-fake-0"]
    assert open(done.stdout_path).read().strip() == "GPU-fake-0"
    lease = broker.call_soon_and_wait(lambda: broker.store.get_lease(done.lease_id))
    assert (lease["username"], lease["state"]) == ("alice", "RELEASED")


def test_another_users_job_waits_and_then_starts_by_itself(start_broker, user_supervisor):
    broker = start_broker()
    alice, bob = user_supervisor("alice"), user_supervisor("bob")
    wait_until(lambda: _connected(broker, ALICE) and _connected(broker, 50002))

    hog = submit(alice.client, "import time; time.sleep(1.0)", gpus=2)
    wait_for_state(alice.client, hog.id, "RUNNING")
    waiting = submit(bob.client, "print('my turn')", gpus=1)
    assert waiting.state == "QUEUED"
    wait_until(lambda: bob.client.request("status", {"job_id": waiting.id}).payload.job.queue_position == 1)

    wait_for_state(alice.client, hog.id, "SUCCEEDED")
    done = wait_for_state(bob.client, waiting.id, "SUCCEEDED")
    assert done.gpu_uuids == ["GPU-fake-0"]


def test_stopping_a_queued_job_cancels_its_broker_request(start_broker, user_supervisor):
    broker = start_broker()
    alice, bob = user_supervisor("alice"), user_supervisor("bob")
    wait_until(lambda: _connected(broker, ALICE) and _connected(broker, 50002))
    submit(alice.client, SLEEP, gpus=2)
    queued = submit(bob.client, "pass", gpus=1)
    wait_until(lambda: _broker_lease(broker, 50002, queued.id) is not None)
    bob.client.request("stop", {"job_id": queued.id})
    wait_until(lambda: _broker_lease(broker, 50002, queued.id) is None)


def test_impossible_and_over_limit_requests_are_refused_at_submit(start_broker, user_supervisor):
    broker = start_broker(max_queued=1)
    alice, bob = user_supervisor("alice"), user_supervisor("bob")
    wait_until(lambda: _connected(broker, ALICE) and _connected(broker, 50002))
    with pytest.raises(SupervisorError) as exc_info:
        submit(alice.client, "pass", gpus=3)
    assert exc_info.value.code == "request_denied"

    submit(alice.client, SLEEP, gpus=2)
    submit(bob.client, "pass", gpus=1)
    with pytest.raises(SupervisorError) as exc_info:
        submit(bob.client, "pass", gpus=1)
    assert "limit is 1" in exc_info.value.message
    assert len(bob.client.request("list").payload.jobs) == 1


def test_jobs_queue_while_the_broker_is_unreachable(broker_dir, start_broker, user_supervisor):
    alice = user_supervisor("alice")
    job = submit(alice.client, "print('started late')", gpus=1)
    assert job.state == "QUEUED"
    assert job.waiting_reason and "broker" in job.waiting_reason

    start_broker()
    done = wait_for_state(alice.client, job.id, "SUCCEEDED", timeout=15)
    assert open(done.stdout_path).read().strip() == "started late"


def test_cpu_jobs_need_no_broker(user_supervisor):
    alice = user_supervisor("alice")
    job = submit(alice.client, "print('cpu')", gpus=0)
    assert wait_for_state(alice.client, job.id, "SUCCEEDED").exit_code == 0


def test_supervisor_restart_reclaims_the_running_jobs_lease(start_broker, user_supervisor):
    broker = start_broker()
    alice = user_supervisor("alice")
    wait_until(lambda: _connected(broker, ALICE))
    job = submit(alice.client, SLEEP, gpus=1)
    running = wait_for_state(alice.client, job.id, "RUNNING")

    alice = user_supervisor.restart(alice)
    wait_until(lambda: _connected(broker, ALICE))
    assert alice.client.request("status", {"job_id": job.id}).payload.job.state == "RUNNING"
    lease = _broker_lease(broker, ALICE, job.id)
    assert (lease["id"], lease["state"]) == (running.lease_id, "ACTIVE")


def test_broker_restart_keeps_running_jobs_leases(start_broker, user_supervisor):
    first = start_broker()
    alice, bob = user_supervisor("alice"), user_supervisor("bob")
    wait_until(lambda: _connected(first, ALICE) and _connected(first, 50002))
    holder = submit(alice.client, "import time; time.sleep(2.5)", gpus=1)
    running = wait_for_state(alice.client, holder.id, "RUNNING")

    first.test_runner.stop()
    second = start_broker()
    wait_until(lambda: _connected(second, ALICE) and _connected(second, 50002), timeout=10)
    assert _broker_lease(second, ALICE, holder.id)["id"] == running.lease_id

    both = submit(bob.client, "print('after alice')", gpus=2)
    assert both.state == "QUEUED", "alice's GPU must still count as busy after the restart"
    wait_for_state(alice.client, holder.id, "SUCCEEDED", timeout=10)
    assert wait_for_state(bob.client, both.id, "SUCCEEDED", timeout=10).gpu_uuids == ["GPU-fake-0", "GPU-fake-1"]


def test_release_while_the_broker_is_down_is_sent_on_reconnect(start_broker, user_supervisor):
    first = start_broker()
    alice = user_supervisor("alice")
    wait_until(lambda: _connected(first, ALICE))
    job = submit(alice.client, "import time; time.sleep(0.5)", gpus=1)
    lease_id = wait_for_state(alice.client, job.id, "RUNNING").lease_id
    first.test_runner.stop()
    wait_for_state(alice.client, job.id, "SUCCEEDED")

    second = start_broker()
    wait_until(lambda: second.call_soon_and_wait(lambda: second.store.get_lease(lease_id)["state"]) == "RELEASED", timeout=10)


def test_crashed_supervisors_gpus_stay_held_while_its_job_runs(start_broker, user_supervisor, fake_gpus):
    holders: dict[int, int] = {}
    broker = start_broker(pid_owner=holders.get, **FAST)
    alice, bob = user_supervisor("alice"), user_supervisor("bob")
    wait_until(lambda: _connected(broker, ALICE) and _connected(broker, 50002))
    job = submit(alice.client, SLEEP, gpus=2)
    running = wait_for_state(alice.client, job.id, "RUNNING")
    for uuid in running.gpu_uuids:  # what NVML would report for the real job
        fake_gpus.set_processes(uuid, [(running.pid, 2**30)])
    holders[running.pid] = ALICE

    alice.stop()  # the supervisor goes away; the job keeps running
    wait_until(lambda: _broker_lease(broker, ALICE, job.id)["state"] == "ORPHANED", timeout=5)
    waiting = submit(bob.client, "pass", gpus=1)
    assert bob.client.request("status", {"job_id": waiting.id}).payload.job.state == "QUEUED"

    alice = user_supervisor.restart(alice)
    wait_until(lambda: _broker_lease(broker, ALICE, job.id)["state"] == "ACTIVE", timeout=5)
    alice.client.request("kill", {"job_id": job.id})
    wait_for_state(alice.client, job.id, "CANCELLED")
    for uuid in running.gpu_uuids:
        fake_gpus.set_processes(uuid, [])
    wait_for_state(bob.client, waiting.id, "SUCCEEDED", timeout=10)


def test_broker_can_ask_a_supervisor_to_stop_a_job(start_broker, user_supervisor):
    broker = start_broker()
    alice = user_supervisor("alice")
    wait_until(lambda: _connected(broker, ALICE))
    job = submit(alice.client, SLEEP, gpus=1)
    wait_for_state(alice.client, job.id, "RUNNING")
    assert broker.call_soon_and_wait(lambda: broker.send_stop(ALICE, job.id, "admin_kill"))
    done = wait_for_state(alice.client, job.id, "CANCELLED", timeout=15)
    assert done.end_reason == "admin_kill"
