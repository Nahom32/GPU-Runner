"""Wall-clock limits (spec section 5.8)."""

from __future__ import annotations

import sqlite3
import time

from support import submit, wait_for_state, wait_until

SLEEP = "import time; time.sleep(60)"


def _events(state_dir, job_id):
    conn = sqlite3.connect(state_dir / "gpu-run.db")
    try:
        return [r[0] for r in conn.execute("SELECT event_type FROM events WHERE job_id = ? ORDER BY id", (job_id,))]
    finally:
        conn.close()


def test_a_job_past_its_time_limit_is_stopped_and_fails(start_supervisor, client, state_dir):
    start_supervisor()
    job = submit(client, SLEEP, walltime_seconds=0.5)
    done = wait_for_state(client, job.id, "FAILED", timeout=10)
    assert done.end_reason == "timeout"
    assert _events(state_dir, job.id) == ["JOB_STARTED", "JOB_TIMED_OUT"]


def test_a_job_that_ignores_sigterm_is_killed_after_the_grace_period(start_supervisor, make_config, client):
    start_supervisor(make_config(stop_grace_seconds=0.3))
    code = "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\ntime.sleep(60)\n"
    job = submit(client, code, walltime_seconds=0.5)
    assert wait_for_state(client, job.id, "FAILED", timeout=10).end_reason == "timeout"


def test_a_job_that_finishes_in_time_is_unaffected(start_supervisor, client):
    start_supervisor()
    job = submit(client, "pass", walltime_seconds=30)
    assert wait_for_state(client, job.id, "SUCCEEDED").end_reason == "exit"


def test_a_user_stop_is_not_reported_as_a_timeout(start_supervisor, client):
    start_supervisor()
    code = "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\ntime.sleep(60)\n"
    job = submit(client, code, walltime_seconds=1.0)
    wait_for_state(client, job.id, "RUNNING")
    client.request("stop", {"job_id": job.id, "grace_period": 5})
    done = wait_for_state(client, job.id, ("CANCELLED", "FAILED"), timeout=15)
    assert (done.state, done.end_reason) == ("CANCELLED", "user_stop")


def test_the_deadline_survives_a_supervisor_restart(start_supervisor, client):
    first = start_supervisor()
    job = submit(client, SLEEP, walltime_seconds=1.5)
    started = time.monotonic()
    wait_for_state(client, job.id, "RUNNING")
    first.stop()
    time.sleep(0.5)
    start_supervisor()
    done = wait_for_state(client, job.id, "FAILED", timeout=10)
    elapsed = time.monotonic() - started
    assert done.end_reason == "timeout"
    assert elapsed < 3.5, "the limit counts from the job's start, not from the restart"


def test_a_job_already_past_its_deadline_at_restart_is_stopped(start_supervisor, client):
    first = start_supervisor()
    job = submit(client, SLEEP, walltime_seconds=0.5)
    wait_for_state(client, job.id, "RUNNING")
    first.stop()
    time.sleep(0.8)
    start_supervisor()
    assert wait_for_state(client, job.id, "FAILED", timeout=10).end_reason == "timeout"


def test_the_lease_time_limit_from_the_policy_is_enforced(start_broker, user_supervisor):
    broker = start_broker(policy='version = 1\n[access]\nusers_group = ""\n[defaults]\ndefault_walltime = "1s"\n')
    alice = user_supervisor("alice")
    wait_until(lambda: 50001 in broker.call_soon_and_wait(broker.connected_users))
    job = submit(alice.client, SLEEP, gpus=1)
    done = wait_for_state(alice.client, job.id, "FAILED", timeout=10)
    assert done.end_reason == "timeout"
    assert done.limits["walltime_seconds"] == 1
