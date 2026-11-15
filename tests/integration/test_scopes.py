"""Jobs in systemd scopes, and the fallback when scopes are unavailable (spec section 5.5).

The plumbing is tested everywhere with fake systemd-run and systemctl
scripts. Tests that need the real kernel (MemoryMax, setsid escapees) run
only on hosts with a usable systemd user manager.
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat

import pytest

from gpu_run.processes import ScopeSupport, detect_scope_support, read_boot_id
from gpu_run.storage.repositories import Repository
from gpu_run.wrapper import RESULT_FILENAME
from support import PYTHON, submit, wait_for_state, wait_until

SLEEP = "import time; time.sleep(60)"
REAL = detect_scope_support()


def _events(state_dir, job_id):
    conn = sqlite3.connect(state_dir / "gpu-run.db")
    try:
        return [r[0] for r in conn.execute("SELECT event_type FROM events WHERE job_id = ? ORDER BY id", (job_id,))]
    finally:
        conn.close()


@pytest.fixture
def fake_systemd(state_dir):
    log = state_dir / "systemd.log"
    run = state_dir / "systemd-run"
    run.write_text(
        "#!/bin/sh\n"
        f'echo "run $*" >> "{log}"\n'
        'while [ "$1" != "--" ]; do shift; done\nshift\nexec "$@"\n'
    )
    ctl = state_dir / "systemctl"
    ctl.write_text(f'#!/bin/sh\necho "ctl $*" >> "{log}"\n')
    for path in (run, ctl):
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return ScopeSupport(True, "fake", systemd_run=str(run), systemctl=str(ctl)), log


def test_jobs_run_in_their_own_scope_with_the_lease_limits(start_supervisor, client, fake_systemd):
    support, log = fake_systemd
    start_supervisor(scope_support=support)
    job = submit(client, "print('in scope')")
    done = wait_for_state(client, job.id, "SUCCEEDED")
    assert done.scope_unit == f"gpu-run-{job.id}.scope"
    assert open(done.stdout_path).read().strip() == "in scope"
    calls = log.read_text()
    assert f"--unit=gpu-run-{job.id}.scope" in calls
    assert f"ctl --user kill --signal=SIGKILL --kill-whom=all gpu-run-{job.id}.scope" in calls


def test_lease_memory_and_cpu_limits_reach_systemd(start_broker, broker_dir, tmp_path, fake_systemd):
    from gpu_run.broker.backend import RemoteBackend
    from gpu_run.client import SupervisorClient
    from gpu_run.config import Config, ServerConfig
    from gpu_run.supervisor import Supervisor
    from support import SupervisorThread, kill_recorded_jobs

    support, log = fake_systemd
    broker = start_broker(policy='version = 1\n[access]\nusers_group = ""\n[defaults]\nmax_memory = "2G"\nmax_cpus = 1.5\n')
    state = log.parent
    config = Config(server=ServerConfig(state_dir=str(state), broker_socket=str(broker_dir / "alice.sock")))
    backend = RemoteBackend(config.server.broker_socket, retry_min=0.05)
    runner = SupervisorThread(Supervisor(config, broker=backend, poll_interval=0.05, scope_support=support)).start()
    try:
        client = SupervisorClient(state / "supervisor.sock")
        wait_until(lambda: 50001 in broker.call_soon_and_wait(broker.connected_users))
        job = submit(client, "pass", gpus=1)
        wait_for_state(client, job.id, "SUCCEEDED")
        calls = log.read_text()
        assert f"MemoryMax={2 * 2**30}" in calls and "CPUQuota=150%" in calls
    finally:
        runner.stop()
        kill_recorded_jobs(state / "gpu-run.db")


def test_kill_also_kills_through_the_scope(start_supervisor, client, fake_systemd):
    support, log = fake_systemd
    start_supervisor(scope_support=support)
    job = submit(client, SLEEP)
    wait_for_state(client, job.id, "RUNNING")
    client.request("kill", {"job_id": job.id})
    wait_for_state(client, job.id, "CANCELLED")
    assert log.read_text().count(f"kill --signal=SIGKILL --kill-whom=all gpu-run-{job.id}.scope") >= 1


def test_without_scopes_jobs_fall_back_and_unenforced_limits_are_recorded(start_broker, user_supervisor):
    broker = start_broker(policy='version = 1\n[access]\nusers_group = ""\n[defaults]\nmax_memory = "2G"\n')
    alice = user_supervisor("alice")  # no scope support on this test host
    wait_until(lambda: 50001 in broker.call_soon_and_wait(broker.connected_users))
    job = submit(alice.client, "pass", gpus=1)
    done = wait_for_state(alice.client, job.id, "SUCCEEDED")
    assert done.scope_unit is None
    assert "LIMITS_NOT_ENFORCED" in _events(alice.state_dir, job.id)


def test_jobs_without_cpu_or_memory_limits_record_no_warning(start_supervisor, client, state_dir):
    start_supervisor(scope_support=ScopeSupport(False, "no systemd here"))
    job = wait_for_state(client, submit(client, "pass").id, "SUCCEEDED")
    assert "LIMITS_NOT_ENFORCED" not in _events(state_dir, job.id)


def test_an_oom_kill_ends_the_job_as_a_policy_violation(start_supervisor, client, state_dir):
    job_dir = state_dir / "jobs" / "01OOM"
    job_dir.mkdir(parents=True)
    (job_dir / RESULT_FILENAME).write_text(json.dumps({"exit_code": None, "term_signal": 9, "oom_kill": True}))
    with Repository.open(state_dir / "gpu-run.db") as repo:
        repo.create_job({"id": "01OOM", "name": "big", "argv": ["x"], "state": "RUNNING",
                         "stdout_path": str(job_dir / "o"), "stderr_path": str(job_dir / "e")})
        repo.update_job("01OOM", pid=999_999, process_started_at="2001-01-01T00:00:00+00:00", boot_id=read_boot_id())
    start_supervisor()
    done = wait_for_state(client, "01OOM", "FAILED")
    assert done.end_reason == "policy_violation"


@pytest.mark.skipif(not REAL.available, reason=f"needs a systemd user manager with delegation: {REAL.reason}")
def test_real_memory_limit_is_enforced_by_the_kernel(start_broker, user_supervisor):
    broker = start_broker(policy='version = 1\n[access]\nusers_group = ""\n[defaults]\nmax_memory = "256M"\n')
    alice = user_supervisor("alice")
    wait_until(lambda: 50001 in broker.call_soon_and_wait(broker.connected_users))
    job = submit(alice.client, "x = bytearray(1024 * 2**20); import time; time.sleep(5)", gpus=0)
    done = wait_for_state(alice.client, job.id, "FAILED", timeout=30)
    assert done.scope_unit and done.end_reason == "policy_violation"


@pytest.mark.skipif(not REAL.available, reason=f"needs a systemd user manager with delegation: {REAL.reason}")
def test_real_stop_kills_a_child_that_escaped_with_setsid(start_supervisor, client):
    start_supervisor()
    code = (
        "import os, subprocess, sys, time\n"
        f"p = subprocess.Popen([{PYTHON!r}, '-c', 'import os, time; os.setsid(); time.sleep(60)'])\n"
        "print(p.pid, flush=True); time.sleep(60)\n"
    )
    job = submit(client, code)
    wait_until(lambda: open(job.stdout_path).read().strip())
    escapee = int(open(job.stdout_path).read().split()[0])
    client.request("stop", {"job_id": job.id, "grace_period": 1})
    wait_for_state(client, job.id, "CANCELLED")
    from support import process_alive

    wait_until(lambda: not process_alive(escapee), timeout=10)


def test_cpu_only_jobs_get_the_users_limits_from_the_broker(start_broker, user_supervisor):
    broker = start_broker(policy='version = 1\n[access]\nusers_group = ""\n[defaults]\nmax_memory = "2G"\nmax_walltime = "1h"\n')
    alice = user_supervisor("alice")
    wait_until(lambda: 50001 in broker.call_soon_and_wait(broker.connected_users))
    job = submit(alice.client, "pass", gpus=0)
    done = wait_for_state(alice.client, job.id, "SUCCEEDED")
    assert done.limits["max_memory_bytes"] == 2 * 2**30
    assert done.limits["walltime_seconds"] == 3600

    from gpu_run.client import SupervisorError

    with pytest.raises(SupervisorError) as exc_info:
        submit(alice.client, "pass", gpus=0, walltime_seconds=7200)
    assert "exceeds" in exc_info.value.message


def test_cpu_only_jobs_run_without_limits_when_the_broker_is_unreachable(user_supervisor):
    alice = user_supervisor("alice")
    job = wait_for_state(alice.client, submit(alice.client, "pass", gpus=0).id, "SUCCEEDED")
    assert "max_memory_bytes" not in job.limits
