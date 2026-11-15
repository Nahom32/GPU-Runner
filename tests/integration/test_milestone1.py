"""Milestone 1 exit criteria, end to end with real processes (spec section 15).

- A submitted job survives the terminal (SSH session) going away.
- Restarting the supervisor neither duplicates nor silently forgets a job,
  even when the supervisor is killed without warning.
- Every job reaches exactly one terminal state.
- Storage failures (a locked database, a full disk) fail the request, never
  the supervisor, and never leave half-recorded state.
"""

from __future__ import annotations

import os
import signal
import sqlite3
import subprocess
import time

import pytest

from gpu_run.client import SupervisorClient, SupervisorError, SupervisorUnavailable
from support import PYTHON, TERMINAL, process_alive, submit, wait_for_state, wait_until


class SupervisorProcess:
    """``python -m gpu_run.supervisor`` as a real process in its own session."""

    def __init__(self, state_dir):
        self.state_dir = state_dir
        self.config = state_dir / "config.toml"
        self.config.write_text(f'[server]\nstate_dir = "{state_dir}"\n')
        self.client = SupervisorClient(state_dir / "supervisor.sock", timeout=10)
        self.proc: subprocess.Popen | None = None

    def start(self):
        self.proc = subprocess.Popen(
            [PYTHON, "-m", "gpu_run.supervisor"],
            env={**os.environ, "GPU_RUN_CONFIG": str(self.config)},
            stdout=subprocess.DEVNULL,
            stderr=open(self.state_dir / "supervisor.log", "ab"),
            start_new_session=True,
        )

        def answers():
            try:
                return self.client.request("ping").payload.pid == self.proc.pid
            except (SupervisorUnavailable, OSError):
                return False

        wait_until(answers, timeout=15)
        return self

    def hang_up(self):
        """What a dropped SSH session does: SIGHUP to the session's process group."""
        os.killpg(self.proc.pid, signal.SIGHUP)
        self.proc.wait(10)

    def kill_hard(self):
        os.kill(self.proc.pid, signal.SIGKILL)
        self.proc.wait(10)

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(10)


@pytest.fixture
def supervisor_process(state_dir):
    procs = []

    def _make():
        sp = SupervisorProcess(state_dir)
        procs.append(sp)
        return sp

    yield _make
    for sp in procs:
        sp.stop()


def _rows(state_dir, sql, *args):
    conn = sqlite3.connect(state_dir / "gpu-run.db")
    try:
        return conn.execute(sql, args).fetchall()
    finally:
        conn.close()


def test_job_survives_the_session_hanging_up(supervisor_process, state_dir):
    first = supervisor_process().start()
    job = submit(first.client, "import time; time.sleep(1.5); print('still here')")
    pid = wait_for_state(first.client, job.id, "RUNNING").pid

    first.hang_up()
    assert process_alive(pid), "the job must not share the supervisor's session"

    second = supervisor_process().start()
    done = wait_for_state(second.client, job.id, "SUCCEEDED")
    assert open(done.stdout_path).read().strip() == "still here"


def test_hard_kill_during_work_neither_duplicates_nor_forgets(supervisor_process, state_dir):
    first = supervisor_process().start()
    plan = {
        "quick-ok": ("import time; time.sleep(0.1)", "SUCCEEDED", 0),
        "quick-fail": ("import sys; sys.exit(5)", "FAILED", 5),
        "mid-ok": ("import time; time.sleep(0.8)", "SUCCEEDED", 0),
        "mid-fail": ("import sys, time; time.sleep(0.8); sys.exit(2)", "FAILED", 2),
        "long-ok": ("import time; time.sleep(2.5)", "SUCCEEDED", 0),
    }
    ids = {name: submit(first.client, code, name=name).id for name, (code, _, _) in plan.items()}
    time.sleep(0.4)
    first.kill_hard()
    time.sleep(1.0)  # the mid jobs finish while nothing is watching

    second = supervisor_process().start()
    for name, job_id in ids.items():
        _, state, exit_code = plan[name]
        done = wait_for_state(second.client, job_id, TERMINAL, timeout=20)
        assert (name, done.state, done.exit_code) == (name, state, exit_code)

    for job_id in ids.values():
        terminal = _rows(
            state_dir,
            "SELECT to_state FROM job_state_transitions WHERE job_id = ? AND to_state IN "
            "('SUCCEEDED', 'FAILED', 'CANCELLED', 'LOST')",
            job_id,
        )
        assert len(terminal) == 1
        events = [row[0] for row in _rows(state_dir, "SELECT event_type FROM events WHERE job_id = ?", job_id)]
        assert len(events) == len(set(events))


def test_locked_database_fails_the_request_not_the_supervisor(start_supervisor, client, state_dir):
    start_supervisor(db_busy_timeout_ms=200)
    blocker = sqlite3.connect(state_dir / "gpu-run.db", isolation_level=None)
    blocker.execute("BEGIN IMMEDIATE")  # hold the write lock
    try:
        with pytest.raises(SupervisorError) as exc_info:
            submit(client, "pass")
        assert exc_info.value.code == "storage"
        assert "locked" in exc_info.value.message
        assert client.request("ping").payload.pid == os.getpid()
    finally:
        blocker.execute("ROLLBACK")
        blocker.close()

    assert client.request("list").payload.jobs == []
    assert list((state_dir / "jobs").iterdir()) == [], "a failed submit must not leave a job directory"
    assert wait_for_state(client, submit(client, "pass").id, "SUCCEEDED")


def test_job_that_ends_while_the_database_is_locked_is_recorded_later(start_supervisor, client, state_dir):
    start_supervisor(db_busy_timeout_ms=100)
    job = submit(client, "import time; time.sleep(0.5)")
    wait_for_state(client, job.id, "RUNNING")

    blocker = sqlite3.connect(state_dir / "gpu-run.db", isolation_level=None)
    blocker.execute("BEGIN IMMEDIATE")
    time.sleep(1.0)  # the job exits while the poller cannot write
    blocker.execute("ROLLBACK")
    blocker.close()

    assert wait_for_state(client, job.id, "SUCCEEDED").exit_code == 0
    assert [row[0] for row in _rows(state_dir, "SELECT event_type FROM events WHERE job_id = ?", job.id)] == [
        "JOB_STARTED",
        "JOB_SUCCEEDED",
    ]


def test_disk_full_fails_the_request_and_leaves_state_unchanged(start_supervisor, client, state_dir):
    runner = start_supervisor()
    repo = runner.supervisor.repo
    real_create = repo.create_job

    def full_disk(record, **kwargs):
        raise sqlite3.OperationalError("database or disk is full")

    repo.create_job = full_disk
    try:
        with pytest.raises(SupervisorError) as exc_info:
            submit(client, "pass")
        assert exc_info.value.code == "storage"
        assert "disk is full" in exc_info.value.message
    finally:
        repo.create_job = real_create

    assert client.request("list").payload.jobs == []
    assert wait_for_state(client, submit(client, "pass").id, "SUCCEEDED")


def test_failure_mid_transition_records_nothing(start_supervisor, client, state_dir):
    """A crash between the state change and its event must not leave either behind."""
    runner = start_supervisor()
    repo = runner.supervisor.repo
    real_insert = repo._insert_event_row
    calls = {"n": 0}

    def fail_once(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise sqlite3.OperationalError("disk I/O error")
        return real_insert(*args, **kwargs)

    repo._insert_event_row = fail_once
    try:
        with pytest.raises(SupervisorError):
            submit(client, "pass", gpus=1)  # SUBMITTED -> QUEUED fails at its event
    finally:
        repo._insert_event_row = real_insert

    # The user was told the submit failed, so no half-made job may remain.
    assert _rows(state_dir, "SELECT id FROM jobs") == []
    assert _rows(state_dir, "SELECT * FROM job_state_transitions") == []
    assert _rows(state_dir, "SELECT * FROM events") == []
    assert list((state_dir / "jobs").iterdir()) == []


def test_queued_job_is_not_stranded_when_its_start_fails(start_supervisor, client, state_dir):
    """A storage error right after a grant must not leave the job queued forever."""
    runner = start_supervisor()
    blocker = submit(client, "import time; time.sleep(60)", gpus=2)
    wait_for_state(client, blocker.id, "RUNNING")
    queued = submit(client, "print('eventually')", gpus=1)

    repo = runner.supervisor.repo
    real_transition = repo.transition
    calls = {"n": 0}

    def fail_first_start(job_id, to_state, **kwargs):
        if job_id == queued.id and to_state == "STARTING" and calls["n"] == 0:
            calls["n"] += 1
            raise sqlite3.OperationalError("database is locked")
        return real_transition(job_id, to_state, **kwargs)

    repo.transition = fail_first_start
    try:
        client.request("kill", {"job_id": blocker.id})
        done = wait_for_state(client, queued.id, "SUCCEEDED", timeout=15)
    finally:
        repo.transition = real_transition
    assert calls["n"] == 1
    assert open(done.stdout_path).read().strip() == "eventually"
