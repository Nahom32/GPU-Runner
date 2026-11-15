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


ServiceThread = SupervisorThread  # runs anything with run(ready=) and request_shutdown()


class BrokerLink:
    """A blocking, persistent test connection to a broker socket."""

    def __init__(self, path) -> None:
        import socket as _socket

        self.sock = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
        self.sock.connect(str(path))
        # A raw buffer rather than makefile(): a file object is unusable after
        # a read times out, and these tests wait with timeouts on purpose.
        self._buffer = bytearray()
        self._refs = 0
        self.inbox: list = []

    def send(self, msg_type: str, payload: dict | None = None, *, ref: str | None = "auto") -> str | None:
        from gpu_run.protocol import BROKER_REQUESTS, encode

        if ref == "auto":
            self._refs += 1
            ref = str(self._refs)
        self.sock.sendall(encode(msg_type, payload or {}, registry=BROKER_REQUESTS, ref=ref))
        return ref

    def recv(self, timeout: float = 5.0):
        from gpu_run.protocol import MAX_FRAME_BYTES, BROKER_RESPONSES, decode

        if self.inbox:
            return self.inbox.pop(0)
        deadline = time.monotonic() + timeout
        while b"\n" not in self._buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("no frame from the broker")
            self.sock.settimeout(remaining)
            try:
                data = self.sock.recv(MAX_FRAME_BYTES)
            except (TimeoutError, OSError) as exc:
                if isinstance(exc, TimeoutError) or "timed out" in str(exc):
                    raise TimeoutError("no frame from the broker") from None
                raise
            if not data:
                raise ConnectionError("broker closed the connection")
            self._buffer.extend(data)
        end = self._buffer.index(b"\n") + 1
        line = bytes(self._buffer[:end])
        del self._buffer[:end]
        return decode(line, registry=BROKER_RESPONSES)

    def call(self, msg_type: str, payload: dict | None = None, timeout: float = 5.0):
        """Send a request and return its reply, keeping unrelated pushes in the inbox."""
        ref = self.send(msg_type, payload)
        held = []
        while True:
            message = self.recv(timeout)
            if message.ref == ref:
                self.inbox = held + self.inbox
                return message
            held.append(message)

    def wait_for(self, msg_type: str, timeout: float = 5.0, **match):
        deadline = time.monotonic() + timeout
        held = []
        try:
            while time.monotonic() < deadline:
                try:
                    message = self.recv(max(deadline - time.monotonic(), 0.01))
                except TimeoutError:
                    break
                if message.type == msg_type and all(
                    getattr(message.payload, key) == value for key, value in match.items()
                ):
                    return message
                held.append(message)
        finally:
            self.inbox = held + self.inbox
        raise AssertionError(f"no {msg_type} {match} within {timeout}s; got {[m.type for m in held]}")

    def nothing_for(self, msg_type: str, seconds: float = 0.5) -> bool:
        try:
            self.wait_for(msg_type, timeout=seconds)
        except AssertionError:
            return True
        return False

    def close(self) -> None:
        import socket as _socket

        # Shut down explicitly so the peer sees EOF even if a reference lingers.
        for action in (lambda: self.sock.shutdown(_socket.SHUT_RDWR), self.sock.close):
            try:
                action()
            except OSError:
                pass
