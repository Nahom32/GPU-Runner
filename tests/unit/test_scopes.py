"""systemd scope commands and detection (spec section 5.5)."""

import signal
import subprocess

from gpu_run.processes import ScopeSupport, detect_scope_support, kill_scope, scope_command, scope_unit_name

SUPPORT = ScopeSupport(True, "ok", systemd_run="/usr/bin/systemd-run", systemctl="/usr/bin/systemctl")


def test_scope_command_applies_the_lease_limits():
    argv = scope_command(
        SUPPORT, "01JOB", ["python", "-m", "gpu_run.wrapper", "--", "train"],
        {"max_memory_bytes": 32 * 2**30, "max_cpus": 8, "walltime_seconds": 60},
    )
    assert argv[:6] == ["/usr/bin/systemd-run", "--user", "--scope", "--quiet", "--collect", "--unit=gpu-run-01JOB.scope"]
    assert ["-p", f"MemoryMax={32 * 2**30}"] == argv[argv.index("-p"):argv.index("-p") + 2]
    assert "MemorySwapMax=0" in argv
    assert "CPUQuota=800%" in argv
    assert argv[argv.index("--") + 1:] == ["python", "-m", "gpu_run.wrapper", "--", "train"]


def test_scope_command_without_limits_still_isolates_the_job():
    argv = scope_command(SUPPORT, "01JOB", ["x"], {})
    assert "-p" not in argv
    assert argv[-2:] == ["--", "x"]
    assert scope_unit_name("01JOB") == "gpu-run-01JOB.scope"


def _detect(**overrides):
    files = overrides.pop("files", {})
    options = dict(
        platform="linux",
        which=lambda name: f"/usr/bin/{name}",
        uid=1000,
        env={"XDG_RUNTIME_DIR": "/run/user/1000"},
        exists=lambda path: path in files or path == "/run/user/1000/systemd",
        read=lambda path: files[path],
    )
    options.update(overrides)
    return detect_scope_support(**options)


CONTROLLERS = "/sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/cgroup.controllers"


def test_detects_a_usable_systemd_user_manager():
    support = _detect(files={CONTROLLERS: "cpuset cpu io memory pids\n"})
    assert support.available
    assert support.systemd_run == "/usr/bin/systemd-run"


def test_not_linux():
    support = _detect(platform="darwin")
    assert not support.available and "Linux" in support.reason


def test_systemd_run_missing():
    support = _detect(which=lambda name: None, files={CONTROLLERS: "cpu memory"})
    assert not support.available and "systemd-run" in support.reason


def test_no_user_manager():
    support = _detect(env={}, files={CONTROLLERS: "cpu memory"})
    assert not support.available and "user manager" in support.reason


def test_controllers_not_delegated():
    support = _detect(files={CONTROLLERS: "pids\n"})
    assert not support.available
    assert "cpu" in support.reason and "memory" in support.reason


def test_kill_scope_calls_systemctl(monkeypatch):
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: calls.append(argv))
    kill_scope(SUPPORT, "gpu-run-01JOB.scope", signal.SIGKILL)
    assert calls == [["/usr/bin/systemctl", "--user", "kill", "--signal=SIGKILL", "--kill-whom=all", "gpu-run-01JOB.scope"]]


def test_kill_scope_is_a_no_op_without_support(monkeypatch):
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: calls.append(argv))
    kill_scope(ScopeSupport(False, "no"), "gpu-run-01JOB.scope", signal.SIGKILL)
    assert calls == []
