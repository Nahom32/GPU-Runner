"""Test helpers: a supervisor running in a background thread, plus polling utilities."""

from __future__ import annotations

import asyncio
import os
import signal
import sqlite3
import sys
import threading
import time
from pathlib import Path

import psutil

from gpu_run.client import SupervisorClient
from gpu_run.monitoring.gpu import GpuInfo
from gpu_run.supervisor import Supervisor

PYTHON = sys.executable
TEST_GPUS = [GpuInfo(index=i, uuid=f"GPU-test-{i}", name="Test GPU") for i in range(2)]
TERMINAL = {"SUCCEEDED", "FAILED", "CANCELLED", "LOST"}


class SupervisorThread:
    """Run a :class:`Supervisor` on its own event loop in a daemon thread."""

    def __init__(self, supervisor: Supervisor) -> None:
        self.supervisor = supervisor
        self.ready = threading.Event()
        self.error: BaseException | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.thread: threading.Thread | None = None

    def start(self) -> "SupervisorThread":
        def target() -> None:
            try:
                asyncio.run(self._main())
            except BaseException as exc:  # surfaced to the test thread
                self.error = exc
                self.ready.set()

        self.thread = threading.Thread(target=target, daemon=True)
        self.thread.start()
        if not self.ready.wait(10):
            raise TimeoutError("supervisor did not start")
        if self.error is not None:
            raise self.error
        return self

    async def _main(self) -> None:
        self.loop = asyncio.get_running_loop()
        await self.supervisor.run(ready=self.ready.set)

    def stop(self) -> None:
        if self.thread is None or not self.thread.is_alive():
            return
        assert self.loop is not None
        self.loop.call_soon_threadsafe(self.supervisor.request_shutdown)
        self.thread.join(10)
        assert not self.thread.is_alive(), "supervisor did not shut down"


def kill_recorded_jobs(db_path: Path) -> None:
    """Kill every process group recorded in a supervisor database (test cleanup)."""
    if not db_path.exists():
        return
    conn = sqlite3.connect(db_path)
    try:
        pids = [row[0] for row in conn.execute("SELECT pid FROM jobs WHERE pid IS NOT NULL")]
    except sqlite3.Error:
        pids = []
    finally:
        conn.close()
    for pid in pids:
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
        try:
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            pass


def submit(client: SupervisorClient, code: str, *, gpus: int = 0, **payload):
    """Submit ``python -c <code>`` and return the job view."""
    body = {
        "name": payload.pop("name", "test"),
        "argv": [PYTHON, "-c", code],
        "gpus": gpus,
        "env": payload.pop("env", {"PATH": os.environ["PATH"]}),
        "cwd": payload.pop("cwd", "/tmp"),
        **payload,
    }
    return client.request("submit", body).payload.job


def wait_for_state(client: SupervisorClient, job_id: str, states, timeout: float = 15.0):
    wanted = {states} if isinstance(states, str) else set(states)
    deadline = time.monotonic() + timeout
    job = None
    while time.monotonic() < deadline:
        job = client.request("status", {"job_id": job_id}).payload.job
        if job.state in wanted:
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} never reached {wanted}; last state {job and job.state}")


def wait_until(predicate, timeout: float = 10.0, interval: float = 0.05) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval)
    raise AssertionError("condition was not met in time")


def process_alive(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() not in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD)
    except psutil.NoSuchProcess:
        return False
