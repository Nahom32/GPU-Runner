"""Unit tests for the process model (spawn, groups, signal escalation).

These use real short-lived children via ``sys.executable``; they are "unit"
because they exercise only :mod:`gpu_run.processes`, not the supervisor.
"""

import os
import signal
import sys
import time
from pathlib import Path

import psutil
import pytest

from gpu_run.processes import (
    RunningProcess,
    spawn_job,
    stop_job_process,
)

PYTHON = sys.executable


def _spawn(tmp_path, code, argv=(), **kwargs):
    return spawn_job(
        [PYTHON, "-c", code, *argv],
        stdout_path=tmp_path / "stdout.log",
        stderr_path=tmp_path / "stderr.log",
        **kwargs,
    )


def _wait_done(rp, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            pid, _ = os.waitpid(rp.pid, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == rp.pid:
            return
        time.sleep(0.02)
    raise TimeoutError(f"process {rp.pid} did not exit within {timeout}s")


def test_spawn_returns_running_process_handle(tmp_path):
    rp = _spawn(tmp_path, "import time; time.sleep(0.5)")
    try:
        assert isinstance(rp, RunningProcess)
        assert isinstance(rp.pid, int) and rp.pid > 0
        assert rp.stdout_path == tmp_path / "stdout.log"
        assert rp.stderr_path == tmp_path / "stderr.log"
        assert rp.uses_shell is False
    finally:
        stop_job_process(rp.pid, grace_seconds=1.0)


def test_spawn_runs_argv_without_shell(tmp_path):
    marker = tmp_path / "pwned.txt"
    token = f"; touch {marker}"
    code = "import sys; print(sys.argv[1])"
    rp = _spawn(tmp_path, code, argv=[token])

    _wait_done(rp)
    assert not marker.exists()
    assert token in (tmp_path / "stdout.log").read_text()


def test_spawn_uses_explicit_argument_vector(tmp_path):
    code = "import sys; print(repr(sys.argv[1:]))"
    argv = ["--epochs", "10", "</dev/null", "*"]
    rp = _spawn(tmp_path, code, argv=argv)

    _wait_done(rp)
    out = (tmp_path / "stdout.log").read_text()
    for token in argv:
        assert repr(token) in out


def test_spawn_separates_stdout_and_stderr(tmp_path):
    code = (
        "import sys\n"
        "print('out-line-1')\n"
        "print('out-line-2')\n"
        "print('err-line-1', file=sys.stderr)\n"
    )
    rp = _spawn(tmp_path, code)

    _wait_done(rp)
    out = (tmp_path / "stdout.log").read_text()
    err = (tmp_path / "stderr.log").read_text()
    assert "out-line-1" in out and "out-line-2" in out
    assert "err-line-1" in err
    assert "out-line-1" not in err
    assert "err-line-1" not in out


def test_spawn_assigns_new_process_group(tmp_path):
    code = "import os; print(os.getpgrp())"
    rp = _spawn(tmp_path, code)

    _wait_done(rp)
    printed_group = int((tmp_path / "stdout.log").read_text().strip())
    assert printed_group == rp.pid


def test_spawn_shell_mode_allowed_explicitly(tmp_path):
    marker = tmp_path / "shell-made.txt"
    cmd = f"touch {marker}"
    rp = spawn_job(
        [cmd],
        stdout_path=tmp_path / "stdout.log",
        stderr_path=tmp_path / "stderr.log",
        uses_shell=True,
    )
    assert rp.uses_shell is True

    _wait_done(rp)
    assert marker.exists()


def test_spawn_sets_reconciliation_identity(tmp_path):
    code = "import time; time.sleep(0.3)"
    rp = _spawn(tmp_path, code)
    try:
        assert rp.process_started_at
        assert rp.boot_id
    finally:
        stop_job_process(rp.pid, grace_seconds=1.0)


def test_stop_sends_sigterm_then_sigkill_after_grace(tmp_path):
    marker = tmp_path / "got-term.txt"
    code = (
        "import signal, sys, time\n"
        f"_h = lambda *_: (open({str(marker)!r}, 'w').close(), sys.exit(0))\n"
        "signal.signal(signal.SIGTERM, _h)\n"
        "time.sleep(30)\n"
    )
    rp = _spawn(tmp_path, code)
    time.sleep(0.2)  # give the child time to install its handler

    stopped = stop_job_process(rp.pid, grace_seconds=2.0)
    assert stopped is True
    assert marker.exists()


def test_stop_escalates_to_sigkill_when_sigterm_ignored(tmp_path):
    code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"
    rp = _spawn(tmp_path, code)
    time.sleep(0.2)

    start = time.monotonic()
    stopped = stop_job_process(rp.pid, grace_seconds=0.5)
    elapsed = time.monotonic() - start

    assert stopped is True
    assert elapsed >= 0.5


def test_stop_on_missing_group_returns_true(tmp_path):
    code = "pass"
    rp = _spawn(tmp_path, code)
    _wait_done(rp)
    assert stop_job_process(rp.pid, grace_seconds=0.1) is True


def test_stop_kills_descendant_processes(tmp_path):
    grandchild_code = (
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"
    )
    code = (
        "import subprocess, sys, time\n"
        "import signal\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"_gc = subprocess.Popen([sys.executable, '-c', {grandchild_code!r}])\n"
        "print(_gc.pid, flush=True)\n"
        "time.sleep(30)\n"
    )
    rp = _spawn(tmp_path, code)
    deadline = time.monotonic() + 5.0
    grandchild_pid = None
    while time.monotonic() < deadline:
        text = Path(rp.stdout_path).read_text()
        if text.strip():
            grandchild_pid = int(text.strip())
            break
        time.sleep(0.05)
    assert grandchild_pid is not None
    assert psutil.pid_exists(grandchild_pid)

    stopped = stop_job_process(rp.pid, grace_seconds=0.5)
    assert stopped is True

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and psutil.pid_exists(grandchild_pid):
        time.sleep(0.05)
    assert not psutil.pid_exists(grandchild_pid)

# ---- environment overlay (multi-user design) ----

from gpu_run.processes import filter_environment, job_environment  # noqa: E402


def test_filter_environment_keeps_only_allowlisted_names():
    env = {"PATH": "/bin", "HOME": "/h", "AWS_SECRET_ACCESS_KEY": "x", "HF_HOME": "/hf"}
    assert filter_environment(env, ["PATH", "HF_HOME", "MISSING"]) == {
        "PATH": "/bin",
        "HF_HOME": "/hf",
    }


def test_job_environment_sets_leased_gpu_uuids():
    env = job_environment(
        {"PATH": "/bin"},
        job_id="01JOB",
        gpu_uuids=["GPU-aaa", "GPU-bbb"],
        lease_id="L1",
    )
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-aaa,GPU-bbb"
    assert env["GPU_RUN_JOB_ID"] == "01JOB"
    assert env["GPU_RUN_LEASE_ID"] == "L1"
    assert env["PATH"] == "/bin"


def test_job_environment_overwrites_inherited_cuda_visible_devices():
    env = job_environment(
        {"CUDA_VISIBLE_DEVICES": "0,1,2,3"}, job_id="01JOB", gpu_uuids=["GPU-aaa"]
    )
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-aaa"


def test_job_environment_hides_gpus_from_cpu_only_jobs():
    for gpu_uuids in (None, []):
        env = job_environment(
            {"CUDA_VISIBLE_DEVICES": "0", "GPU_RUN_LEASE_ID": "stale"},
            job_id="01JOB",
            gpu_uuids=gpu_uuids,
        )
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        assert "GPU_RUN_LEASE_ID" not in env


def test_job_environment_does_not_mutate_its_input():
    base = {"PATH": "/bin"}
    job_environment(base, job_id="01JOB", gpu_uuids=["GPU-a"])
    assert base == {"PATH": "/bin"}


def test_spawned_job_sees_the_overlay(tmp_path):
    env = job_environment(
        {"PATH": os.environ["PATH"]}, job_id="01JOB", gpu_uuids=["GPU-aaa"]
    )
    rp = _spawn(
        tmp_path,
        "import os; print(os.environ['CUDA_VISIBLE_DEVICES'], os.environ['GPU_RUN_JOB_ID'])",
        env=env,
    )
    _wait_done(rp)
    assert (tmp_path / "stdout.log").read_text().strip() == "GPU-aaa 01JOB"
