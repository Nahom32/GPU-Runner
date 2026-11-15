"""Supervisor restart and reconciliation (spec section 8)."""

from __future__ import annotations

import sqlite3
import subprocess
import time

from gpu_run.processes import process_start_time, read_boot_id, spawn_job
from gpu_run.storage.repositories import Repository
from gpu_run.wrapper import RESULT_FILENAME, wrapper_command
from support import PYTHON, process_alive, submit, wait_for_state, wait_until

SLEEP = "import time; time.sleep(60)"


def _events(state_dir, job_id):
    conn = sqlite3.connect(state_dir / "gpu-run.db")
    try:
        return [
            row[0]
            for row in conn.execute(
                "SELECT event_type FROM events WHERE job_id = ? ORDER BY id", (job_id,)
            )
        ]
    finally:
        conn.close()


def _states(state_dir, job_id):
    conn = sqlite3.connect(state_dir / "gpu-run.db")
    try:
        return [
            row[0]
            for row in conn.execute(
                "SELECT to_state FROM job_state_transitions WHERE job_id = ? ORDER BY id",
                (job_id,),
            )
        ]
    finally:
        conn.close()


def _insert_job(state_dir, job_id, state, **fields):
    """Create a job record directly, as a crashed supervisor would have left it."""
    job_dir = state_dir / "jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    with Repository.open(state_dir / "gpu-run.db") as repo:
        repo.create_job(
            {
                "id": job_id,
                "name": "crashed",
                "argv": [PYTHON, "-c", "pass"],
                "state": state,
                "cwd": "/tmp",
                "stdout_path": str(job_dir / "stdout.log"),
                "stderr_path": str(job_dir / "stderr.log"),
                "gpus_requested": fields.pop("gpus_requested", 0),
            }
        )
        if fields:
            repo.update_job(job_id, **fields)
    return job_dir


def test_restart_resumes_a_job_that_is_still_running(start_supervisor, client, state_dir):
    first = start_supervisor()
    job = submit(client, "import time; time.sleep(1.5)")
    pid = wait_for_state(client, job.id, "RUNNING").pid
    first.stop()
    assert process_alive(pid)

    start_supervisor()
    resumed = client.request("status", {"job_id": job.id}).payload.job
    assert resumed.state == "RUNNING"
    assert resumed.pid == pid

    done = wait_for_state(client, job.id, "SUCCEEDED")
    assert done.exit_code == 0
    assert _states(state_dir, job.id) == ["STARTING", "RUNNING", "SUCCEEDED"]
    assert _events(state_dir, job.id) == ["JOB_STARTED", "JOB_SUCCEEDED"]


def test_result_recorded_while_the_supervisor_was_down_is_applied(start_supervisor, client, state_dir):
    first = start_supervisor()
    job = submit(client, "import sys, time; time.sleep(0.3); sys.exit(4)")
    pid = wait_for_state(client, job.id, "RUNNING").pid
    first.stop()
    wait_until(lambda: not process_alive(pid))

    start_supervisor()
    done = wait_for_state(client, job.id, "FAILED")
    assert done.exit_code == 4
    assert done.end_reason == "exit"


def test_vanished_process_without_a_result_becomes_lost_once(start_supervisor, client, state_dir):
    gone = subprocess.Popen([PYTHON, "-c", "pass"])
    gone.wait()
    _insert_job(
        state_dir,
        "01CRASHED",
        "RUNNING",
        pid=gone.pid,
        process_started_at="2026-11-15T00:00:00+00:00",
        boot_id=read_boot_id(),
    )

    first = start_supervisor()
    lost = wait_for_state(client, "01CRASHED", "LOST")
    assert lost.end_reason == "lost"
    first.stop()

    start_supervisor()
    assert client.request("status", {"job_id": "01CRASHED"}).payload.job.state == "LOST"
    assert _events(state_dir, "01CRASHED") == ["JOB_LOST"]


def test_reused_pid_is_not_mistaken_for_the_job(start_supervisor, client, state_dir):
    stranger = subprocess.Popen([PYTHON, "-c", "import time; time.sleep(60)"])
    try:
        _insert_job(
            state_dir,
            "01REUSED",
            "RUNNING",
            pid=stranger.pid,
            process_started_at="2001-01-01T00:00:00+00:00",  # not when this process started
            boot_id=read_boot_id(),
        )
        start_supervisor()
        assert wait_for_state(client, "01REUSED", "LOST").pid == stranger.pid
        assert stranger.poll() is None, "recovery must never signal a process that is not the job"
    finally:
        stranger.kill()
        stranger.wait()


def test_changed_boot_id_marks_running_jobs_lost(start_supervisor, client, state_dir):
    survivor = subprocess.Popen([PYTHON, "-c", "import time; time.sleep(60)"])
    try:
        _insert_job(
            state_dir,
            "01REBOOT",
            "RUNNING",
            pid=survivor.pid,
            process_started_at=process_start_time(survivor.pid),
            boot_id="a-previous-boot",
        )
        start_supervisor()
        lost = wait_for_state(client, "01REBOOT", "LOST")
        assert lost.end_reason == "lost"
        assert survivor.poll() is None
    finally:
        survivor.kill()
        survivor.wait()


def test_queued_jobs_keep_their_order_and_wait_for_reclaimed_gpus(start_supervisor, client, state_dir):
    first = start_supervisor()
    blocker = submit(client, SLEEP, gpus=2)
    wait_for_state(client, blocker.id, "RUNNING")
    queued_a = submit(client, "print('a')", gpus=2, name="a")
    queued_b = submit(client, "print('b')", gpus=1, name="b")
    first.stop()

    start_supervisor()
    a = client.request("status", {"job_id": queued_a.id}).payload.job
    b = client.request("status", {"job_id": queued_b.id}).payload.job
    assert (a.state, a.queue_position) == ("QUEUED", 1)
    assert (b.state, b.queue_position) == ("QUEUED", 2)
    assert client.request("status", {"job_id": blocker.id}).payload.job.state == "RUNNING"

    client.request("kill", {"job_id": blocker.id})
    assert wait_for_state(client, queued_a.id, "SUCCEEDED").gpu_uuids == ["GPU-test-0", "GPU-test-1"]
    wait_for_state(client, queued_b.id, "SUCCEEDED")
    assert _events(state_dir, queued_a.id).count("JOB_QUEUED") == 1


def test_stop_requested_before_a_restart_is_carried_out(start_supervisor, make_config, client):
    config = make_config(stop_grace_seconds=0.3)
    first = start_supervisor(config)
    code = (
        "import signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print('ready', flush=True)\n"
        "time.sleep(60)\n"
    )
    job = submit(client, code)
    wait_until(lambda: "ready" in open(job.stdout_path).read())
    client.request("stop", {"job_id": job.id, "grace_period": 30})
    first.stop()

    start_supervisor(config)
    done = wait_for_state(client, job.id, "CANCELLED", timeout=10)
    assert done.end_reason == "user_stop"


def test_job_spawned_but_not_recorded_is_adopted(start_supervisor, client, state_dir):
    job_dir = _insert_job(state_dir, "01ORPHAN", "STARTING")
    argv = wrapper_command(
        [PYTHON, "-c", "import time; time.sleep(1); print('adopted')"],
        result_path=job_dir / RESULT_FILENAME,
    )
    orphan = spawn_job(
        argv, stdout_path=job_dir / "stdout.log", stderr_path=job_dir / "stderr.log"
    )

    start_supervisor()
    running = client.request("status", {"job_id": "01ORPHAN"}).payload.job
    assert running.state == "RUNNING"
    assert running.pid == orphan.pid
    done = wait_for_state(client, "01ORPHAN", "SUCCEEDED")
    assert open(done.stdout_path).read().strip() == "adopted"


def test_starting_job_with_no_trace_is_lost(start_supervisor, client, state_dir):
    _insert_job(state_dir, "01NOTRACE", "STARTING")
    start_supervisor()
    assert wait_for_state(client, "01NOTRACE", "LOST").end_reason == "lost"


def test_submitted_cpu_job_is_started_after_a_restart(start_supervisor, client, state_dir):
    job_dir = _insert_job(state_dir, "01PENDING", "SUBMITTED")
    (job_dir / "env.json").write_text("{}")
    start_supervisor()
    done = wait_for_state(client, "01PENDING", "SUCCEEDED")
    assert _states(state_dir, "01PENDING") == ["STARTING", "RUNNING", "SUCCEEDED"]
    assert done.exit_code == 0
