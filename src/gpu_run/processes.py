"""Process spawning, process-group control, and signal escalation.

The supervisor spawns each job in its own process group so that stopping the
job reliably reaches the whole process tree. No shell is invoked by default:
the exact argument vector is executed directly. An explicit ``uses_shell``
flag opts into ``/bin/sh`` interpretation (spec ``§5.2``/``§5.3``).

A spawned process carries the identity needed by restart reconciliation:
its PID, its start time, and the host boot ID (spec ``§7``).
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import psutil

POLL_INTERVAL_SECONDS = 0.05

_GPU_RUN_ENV_PREFIX = "GPU_RUN_"


class ProcessError(Exception):
    """Raised when a job process cannot be started or controlled."""


@dataclass(frozen=True)
class RunningProcess:
    """Identity and output locations of a spawned job process."""

    pid: int
    process_started_at: str
    boot_id: str
    stdout_path: Path
    stderr_path: Path
    uses_shell: bool = False


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_boot_id() -> str:
    """Return the host boot identity used for reconciliation.

    Linux exposes a random boot ID under ``/proc``; on other platforms the
    host boot time, which is stable for the lifetime of a boot, is used.
    """
    boot_file = Path("/proc/sys/kernel/random/boot_id")
    if boot_file.exists():
        return boot_file.read_text().strip()
    return f"boottime-{psutil.boot_time():.0f}"


def process_start_time(pid: int) -> str:
    """UTC ISO-8601 creation time of *pid*, used to detect PID reuse."""
    created = psutil.Process(pid).create_time()
    return datetime.fromtimestamp(created, tz=timezone.utc).isoformat()


def filter_environment(env: Mapping[str, str], allowlist: Iterable[str]) -> dict[str, str]:
    """Return only the variables of *env* whose names are in *allowlist*."""
    allowed = set(allowlist)
    return {name: value for name, value in env.items() if name in allowed}


def job_environment(
    base: Mapping[str, str],
    *,
    job_id: str,
    gpu_uuids: Sequence[str] | None,
    lease_id: str | None = None,
) -> dict[str, str]:
    """Overlay the runner-controlled variables onto a job's environment.

    ``CUDA_VISIBLE_DEVICES`` always comes from the lease, as GPU UUIDs, so
    CUDA and NVML can never disagree about device order. An inherited value
    is overwritten, and a CPU-only job (no GPUs) gets an empty value, which
    hides every GPU. Stale ``GPU_RUN_*`` variables are dropped. *base* is
    not modified.
    """
    env = {
        name: value
        for name, value in base.items()
        if not name.startswith(_GPU_RUN_ENV_PREFIX)
    }
    env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_uuids or ())
    env["GPU_RUN_JOB_ID"] = job_id
    if lease_id:
        env["GPU_RUN_LEASE_ID"] = lease_id
    return env


def spawn_job(
    argv: Sequence[str],
    *,
    stdout_path: str | Path,
    stderr_path: str | Path,
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    uses_shell: bool = False,
) -> RunningProcess:
    """Spawn *argv* in its own process group with separated log files.

    The child becomes the leader of a new session and process group, which
    detaches it from the controlling terminal and lets the supervisor signal
    the whole tree at once. Raises :class:`ProcessError` when the executable
    cannot be started.
    """
    if not argv:
        raise ProcessError("cannot spawn an empty argument vector")
    if uses_shell and len(argv) != 1:
        raise ProcessError("shell mode requires a single command string")

    command: str | list[str] = argv[0] if uses_shell else list(argv)

    out_path = Path(stdout_path)
    err_path = Path(stderr_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    err_path.parent.mkdir(parents=True, exist_ok=True)

    stdout_fh = out_path.open("ab")
    stderr_fh = err_path.open("ab")
    try:
        proc = subprocess.Popen(
            command,
            shell=uses_shell,
            cwd=str(cwd) if cwd is not None else None,
            env=dict(env) if env is not None else None,
            stdin=subprocess.DEVNULL,
            stdout=stdout_fh,
            stderr=stderr_fh,
            start_new_session=True,
        )
    except OSError as exc:
        raise ProcessError(f"failed to start {list(argv)!r}: {exc}") from exc
    finally:
        stdout_fh.close()
        stderr_fh.close()

    return RunningProcess(
        pid=proc.pid,
        process_started_at=process_start_time(proc.pid),
        boot_id=read_boot_id(),
        stdout_path=out_path,
        stderr_path=err_path,
        uses_shell=uses_shell,
    )


def _leader_is_running(pid: int) -> bool:
    """True if *pid* still exists and is not a zombie."""
    try:
        status = psutil.Process(pid).status()
    except psutil.NoSuchProcess:
        return False
    return status not in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD)


def process_group_exists(pid: int) -> bool:
    """True while the process group led by *pid* still contains runnable members."""
    return _leader_is_running(pid) and _killpg(pid, 0)


def _killpg(pgid: int, sig: signal.Signals | int) -> bool:
    """Send *sig* to the process group; True if a group was present."""
    try:
        os.killpg(pgid, sig)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


def signal_process_group(pid: int, sig: signal.Signals | int) -> None:
    """Send *sig* to the process group led by *pid* (best effort)."""
    _killpg(pid, sig)


def stop_job_process(
    pid: int,
    grace_seconds: float,
    *,
    poll_interval: float = POLL_INTERVAL_SECONDS,
) -> bool:
    """Stop a job's process group: ``SIGTERM``, then ``SIGKILL`` after the grace.

    Returns True once the group no longer exists. Escalation happens exactly
    after *grace_seconds* have passed with the group still alive.
    """
    if grace_seconds < 0:
        raise ProcessError("grace_seconds must not be negative")
    if not process_group_exists(pid):
        return True

    signal_process_group(pid, signal.SIGTERM)
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline and process_group_exists(pid):
        time.sleep(poll_interval)

    if process_group_exists(pid):
        signal_process_group(pid, signal.SIGKILL)
        kill_deadline = time.monotonic() + 5.0
        while time.monotonic() < kill_deadline and process_group_exists(pid):
            time.sleep(poll_interval)

    return not process_group_exists(pid)

# ---------------------------------------------------------------------------
# systemd scopes (spec section 5.5)


@dataclass(frozen=True)
class ScopeSupport:
    """Whether jobs can run in transient systemd user scopes, and why not if they cannot."""

    available: bool
    reason: str
    systemd_run: str | None = None
    systemctl: str | None = None


def detect_scope_support(
    *,
    platform: str = sys.platform,
    which: Callable[[str], str | None] = shutil.which,
    uid: int | None = None,
    env: Mapping[str, str] | None = None,
    exists: Callable[[str], bool] = os.path.exists,
    read: Callable[[str], str] = lambda path: Path(path).read_text(),
) -> ScopeSupport:
    """Check for systemd, a running user manager, and delegated cpu/memory controllers."""
    if not platform.startswith("linux"):
        return ScopeSupport(False, "systemd scopes need Linux")
    systemd_run, systemctl = which("systemd-run"), which("systemctl")
    if not systemd_run or not systemctl:
        return ScopeSupport(False, "systemd-run is not installed")
    environment = os.environ if env is None else env
    runtime = environment.get("XDG_RUNTIME_DIR")
    if not runtime or not exists(f"{runtime}/systemd"):
        return ScopeSupport(False, "no systemd user manager is running for this user (enable lingering?)")
    user = os.getuid() if uid is None else uid
    controllers_file = f"/sys/fs/cgroup/user.slice/user-{user}.slice/user@{user}.service/cgroup.controllers"
    try:
        controllers = set(read(controllers_file).split())
    except OSError:
        return ScopeSupport(False, "cgroup v2 is not available for user services")
    missing = sorted({"cpu", "memory"} - controllers)
    if missing:
        return ScopeSupport(
            False,
            f"the {' and '.join(missing)} cgroup controller(s) are not delegated to user services",
        )
    return ScopeSupport(True, "systemd user scopes with cpu and memory delegation", systemd_run, systemctl)


def scope_unit_name(job_id: str) -> str:
    return f"gpu-run-{job_id}.scope"


def scope_command(support: ScopeSupport, job_id: str, argv: Sequence[str], limits: Mapping[str, Any]) -> list[str]:
    """Wrap *argv* so it runs in its own transient scope carrying the lease's limits.

    ``systemd-run --scope`` registers the scope and then execs the command, so
    the job keeps its PID and its process group. The cgroup also catches
    children that leave the process group with ``setsid``.
    """
    command = [
        str(support.systemd_run),
        "--user",
        "--scope",
        "--quiet",
        "--collect",
        f"--unit={scope_unit_name(job_id)}",
    ]
    memory = limits.get("max_memory_bytes")
    if memory:
        command += ["-p", f"MemoryMax={int(memory)}", "-p", "MemorySwapMax=0"]
    cpus = limits.get("max_cpus")
    if cpus:
        command += ["-p", f"CPUQuota={round(float(cpus) * 100):d}%"]
    return [*command, "--", *argv]


def kill_scope(support: ScopeSupport, unit: str, sig: signal.Signals) -> None:
    """Signal every process in a scope (best effort)."""
    if not support.available or not support.systemctl:
        return
    try:
        subprocess.run(
            [support.systemctl, "--user", "kill", f"--signal={sig.name}", "--kill-whom=all", unit],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        pass
