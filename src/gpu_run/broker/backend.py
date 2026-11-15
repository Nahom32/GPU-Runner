"""How a supervisor obtains GPU leases: in-process, or from the system broker.

The supervisor talks to one backend through a small interface:

- ``await check(gpus, gpu_ids)`` raises :class:`LeaseDenied` for a request
  that could never be granted (before a job record is created);
- ``await request(job_id, ...)`` queues a lease request; a grant arrives
  through the grant callback (possibly before ``request`` returns);
- ``cancel``, ``release``, and ``reclaim`` are fire-and-forget;
- ``queue_position(job_id)`` and ``connected`` feed the views.

:class:`LocalBackend` wraps the in-process :class:`LocalBroker` (single-user
mode). :class:`RemoteBackend` talks to the system broker over a persistent
connection and survives the broker going away: queued jobs stay queued,
releases are held until it is reachable, and on every (re)connect it
reclaims the leases its running jobs hold and re-requests its queued jobs.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from gpu_run.broker.local import Lease, LeaseDenied, LocalBroker
from gpu_run.protocol import (
    BROKER_REQUESTS,
    BROKER_RESPONSES,
    MAX_FRAME_BYTES,
    Message,
    ProtocolError,
    decode,
    encode,
)

log = logging.getLogger("gpu_run.broker.backend")

GrantCallback = Callable[[Lease], None]
StopCallback = Callable[[str, str], None]
LostCallback = Callable[[str, str], None]
SyncSource = Callable[[], Iterable[Mapping[str, Any]]]

__all__ = ["BrokerUnavailable", "Lease", "LeaseDenied", "LocalBackend", "RemoteBackend"]


class BrokerUnavailable(Exception):
    """Raised internally when the system broker cannot be reached."""


class _BrokerError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class _Callbacks:
    def __init__(self) -> None:
        self._on_grant: GrantCallback | None = None
        self._on_stop: StopCallback | None = None
        self._on_replaced: GrantCallback | None = None
        self._on_lost: LostCallback | None = None
        self._on_denied: LostCallback | None = None
        self._sync_source: SyncSource | None = None

    def set_denied_callback(self, callback: LostCallback) -> None:
        """Called with (job_id, reason) when the broker refuses a queued job."""
        self._on_denied = callback

    def set_grant_callback(self, callback: GrantCallback) -> None:
        self._on_grant = callback

    def set_stop_callback(self, callback: StopCallback) -> None:
        self._on_stop = callback

    def set_replaced_callback(self, callback: GrantCallback) -> None:
        self._on_replaced = callback

    def set_lost_callback(self, callback: LostCallback) -> None:
        self._on_lost = callback

    def set_sync_source(self, source: SyncSource) -> None:
        self._sync_source = source


class LocalBackend(_Callbacks):
    """The in-process allocator, for single-user machines (``server.broker = "local"``)."""

    connected = True

    def __init__(self, broker: LocalBroker) -> None:
        super().__init__()
        self.local = broker

    def set_grant_callback(self, callback: GrantCallback) -> None:
        super().set_grant_callback(callback)
        self.local.set_grant_callback(callback)

    async def start(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def check(self, gpus: int, gpu_ids: list[int] | None) -> None:
        self.local.check(gpus=gpus, gpu_ids=gpu_ids)

    async def request(self, job_id: str, *, job_name: str = "", gpus: int,
                      gpu_ids: list[int] | None = None, walltime_seconds: float | None = None,
                      preempted_from: str | None = None) -> None:
        self.local.request(job_id, gpus=gpus, gpu_ids=gpu_ids, walltime_seconds=walltime_seconds)

    async def job_limits(self, walltime_seconds: float | None) -> dict[str, Any] | None:
        """Single-user mode has no policy: only the requested walltime applies."""
        return {"walltime_seconds": walltime_seconds} if walltime_seconds else {}

    def cancel(self, job_id: str) -> None:
        self.local.cancel(job_id)

    def release(self, lease_id: str) -> None:
        self.local.release(lease_id)

    def reclaim(self, job_id: str, *, lease_id: str, gpu_uuids: Iterable[str]) -> None:
        self.local.reclaim(job_id, lease_id=lease_id, gpu_uuids=gpu_uuids)

    def queue_position(self, job_id: str) -> int | None:
        return self.local.queue_position(job_id)


class RemoteBackend(_Callbacks):
    """A persistent, self-healing connection to the system broker."""

    def __init__(
        self,
        socket_path: str | Path,
        *,
        request_timeout: float = 10.0,
        retry_min: float = 0.5,
        retry_max: float = 10.0,
    ) -> None:
        super().__init__()
        self.socket_path = Path(socket_path)
        self.request_timeout = request_timeout
        self.retry_min = retry_min
        self.retry_max = retry_max
        self.username: str | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._ready = False
        self._task: asyncio.Task | None = None
        self._heartbeat_task: asyncio.Task | None = None
        self._futures: dict[str, asyncio.Future] = {}
        self._refs = 0
        self._held: dict[str, tuple[str, tuple[str, ...]]] = {}  # lease_id -> (job_id, uuids)
        self._pending_releases: set[str] = set()
        self._positions: dict[str, int] = {}
        self._heartbeat_interval = 10.0
        self._last_error: str | None = None

    # ---- lifecycle ----

    @property
    def connected(self) -> bool:
        return self._ready

    async def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name="gpu-run-broker-link")

    async def close(self) -> None:
        for task in (self._task, self._heartbeat_task):
            if task is not None:
                task.cancel()
        for task in (self._task, self._heartbeat_task):
            if task is not None:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._disconnect()

    async def _run(self) -> None:
        delay = self.retry_min
        while True:
            try:
                reader, writer = await asyncio.open_unix_connection(str(self.socket_path), limit=MAX_FRAME_BYTES + 1)
            except OSError as exc:
                self._note_error(f"cannot reach the GPU broker at {self.socket_path}: {exc}")
            else:
                self._writer = writer
                reader_task = asyncio.create_task(self._read(reader))
                try:
                    welcome = await self._call("hello", {})
                    self.username = welcome.payload.username
                    self._heartbeat_interval = welcome.payload.heartbeat_interval
                    self._ready = True
                    self._last_error = None
                    delay = self.retry_min
                    log.info("connected to the GPU broker as %s", self.username)
                    await self._resync()
                    self._heartbeat_task = asyncio.create_task(self._heartbeats())
                    await reader_task
                except (BrokerUnavailable, _BrokerError, OSError) as exc:
                    self._note_error(f"GPU broker connection failed: {exc}")
                finally:
                    reader_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await reader_task
                    if self._ready:
                        log.warning("lost the connection to the GPU broker; reconnecting")
                    self._disconnect()
            await asyncio.sleep(delay)
            delay = min(delay * 2, self.retry_max)

    def _note_error(self, message: str) -> None:
        if message != self._last_error:
            log.warning("%s", message)
            self._last_error = message

    def _disconnect(self) -> None:
        self._ready = False
        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            self._heartbeat_task = None
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        for future in self._futures.values():
            if not future.done():
                future.set_exception(BrokerUnavailable("the connection to the GPU broker closed"))
        self._futures.clear()
        self._positions.clear()

    # ---- wire ----

    def _send(self, msg_type: str, payload: Mapping[str, Any], ref: str | None = None) -> None:
        if self._writer is None:
            raise BrokerUnavailable("not connected to the GPU broker")
        self._writer.write(encode(msg_type, payload, registry=BROKER_REQUESTS, ref=ref))

    async def _call(self, msg_type: str, payload: Mapping[str, Any]) -> Message:
        self._refs += 1
        ref = str(self._refs)
        future = asyncio.get_running_loop().create_future()
        self._futures[ref] = future
        try:
            self._send(msg_type, payload, ref)
            await self._writer.drain()
            reply = await asyncio.wait_for(future, self.request_timeout)
        except (asyncio.TimeoutError, ConnectionError, AttributeError) as exc:
            raise BrokerUnavailable(f"no answer from the GPU broker: {exc}") from exc
        finally:
            self._futures.pop(ref, None)
        if reply.type == "error":
            raise _BrokerError(reply.payload.code, reply.payload.message)
        return reply

    async def _read(self, reader: asyncio.StreamReader) -> None:
        while True:
            line = await reader.readline()
            if not line:
                return
            try:
                message = decode(line, registry=BROKER_RESPONSES)
            except ProtocolError as exc:
                log.error("unreadable frame from the GPU broker: %s", exc)
                return
            future = self._futures.get(message.ref) if message.ref else None
            if future is not None and not future.done():
                future.set_result(message)
                continue
            try:
                self._handle_push(message)
            except Exception:
                log.exception("error handling %s from the GPU broker", message.type)

    def _handle_push(self, message: Message) -> None:
        p = message.payload
        if message.type == "lease.granted":
            self._granted(p)
        elif message.type == "queue.positions":
            self._positions = dict(p.positions)
        elif message.type == "job.stop":
            if self._on_stop is not None:
                self._on_stop(p.job_id, p.reason)
        elif message.type == "lease.denied":
            self._positions.pop(p.job_id, None)
            if self._on_denied is not None:
                self._on_denied(p.job_id, p.reason)
        elif message.type == "error":
            log.warning("GPU broker reported: %s", p.message)

    def _granted(self, p: Any) -> None:
        self._held[p.lease_id] = (p.job_id, tuple(p.gpu_uuids))
        self._positions.pop(p.job_id, None)
        if self._on_grant is not None:
            self._on_grant(Lease(p.lease_id, p.job_id, tuple(p.gpu_uuids), dict(p.limits)))

    async def _heartbeats(self) -> None:
        while True:
            await asyncio.sleep(self._heartbeat_interval)
            if self._held and self._ready:
                with contextlib.suppress(BrokerUnavailable, ConnectionError):
                    self._send("lease.heartbeat", {"lease_ids": sorted(self._held)})

    async def _resync(self) -> None:
        """After (re)connecting: flush releases, reclaim held leases, re-request queued jobs."""
        for lease_id in sorted(self._pending_releases):
            self._send("lease.release", {"lease_id": lease_id})
        self._pending_releases.clear()
        for lease_id, (job_id, uuids) in list(self._held.items()):
            await self._reclaim_one(job_id, lease_id, uuids)
        for spec in list(self._sync_source() if self._sync_source else []):
            try:
                await self.request(**spec)
            except LeaseDenied as exc:
                log.warning("broker denied queued job %s: %s", spec.get("job_id"), exc)
                if self._on_denied is not None:
                    self._on_denied(spec["job_id"], str(exc))

    async def _reclaim_one(self, job_id: str, lease_id: str, uuids: tuple[str, ...]) -> None:
        reply = await self._call("lease.reclaim", {"job_id": job_id, "lease_id": lease_id, "gpu_uuids": list(uuids)})
        if reply.type == "lease.reclaimed":
            p = reply.payload
            if p.lease_id != lease_id:
                self._held.pop(lease_id, None)
                self._held[p.lease_id] = (job_id, tuple(p.gpu_uuids))
                if self._on_replaced is not None:
                    self._on_replaced(Lease(p.lease_id, job_id, tuple(p.gpu_uuids), dict(p.limits)))
        else:
            self._held.pop(lease_id, None)
            log.error("lease %s for job %s was lost: %s", lease_id, job_id, reply.payload.reason)
            if self._on_lost is not None:
                self._on_lost(job_id, reply.payload.reason)

    # ---- the backend interface ----

    async def check(self, gpus: int, gpu_ids: list[int] | None) -> None:
        if not self._ready:
            return  # the broker will judge the request when it is reachable
        try:
            await self._call("lease.check", {"gpus": gpus, "gpu_ids": gpu_ids})
        except _BrokerError as exc:
            if exc.code in ("request_denied", "queue_limit"):
                raise LeaseDenied(exc.message) from exc
            log.warning("GPU broker could not check a request: %s", exc.message)
        except BrokerUnavailable:
            return

    async def request(self, job_id: str, *, job_name: str = "", gpus: int,
                      gpu_ids: list[int] | None = None, walltime_seconds: float | None = None,
                      preempted_from: str | None = None) -> None:
        if not self._ready:
            return  # requested again by _resync once connected
        payload = {"job_id": job_id, "job_name": job_name, "gpus": gpus, "gpu_ids": gpu_ids,
                   "walltime_seconds": walltime_seconds, "preempted_from": preempted_from}
        try:
            reply = await self._call("lease.request", payload)
        except BrokerUnavailable:
            return
        except _BrokerError as exc:
            if exc.code in ("request_denied", "queue_limit"):
                raise LeaseDenied(exc.message) from exc
            if exc.code == "admin_kill":
                # An admin cancelled this job while we were away.
                if self._on_stop is not None:
                    self._on_stop(job_id, "admin_kill")
                return
            log.warning("GPU broker refused job %s: %s", job_id, exc.message)
            return
        if reply.type == "lease.granted":
            self._granted(reply.payload)
        elif reply.type == "lease.queued" and reply.payload.position is not None:
            self._positions[job_id] = reply.payload.position

    async def job_limits(self, walltime_seconds: float | None) -> dict[str, Any] | None:
        """The policy's limits for a CPU-only job, or None if the broker cannot be asked."""
        if not self._ready:
            return None
        try:
            reply = await self._call("job.limits", {"walltime_seconds": walltime_seconds})
        except BrokerUnavailable:
            return None
        except _BrokerError as exc:
            if exc.code == "request_denied":
                raise LeaseDenied(exc.message) from exc
            return None
        return dict(reply.payload.limits)

    def cancel(self, job_id: str) -> None:
        self._positions.pop(job_id, None)
        if self._ready:
            with contextlib.suppress(BrokerUnavailable, ConnectionError):
                self._send("lease.cancel", {"job_id": job_id})

    def release(self, lease_id: str) -> None:
        self._held.pop(lease_id, None)
        if self._ready:
            try:
                self._send("lease.release", {"lease_id": lease_id})
                return
            except (BrokerUnavailable, ConnectionError):
                pass
        self._pending_releases.add(lease_id)

    def reclaim(self, job_id: str, *, lease_id: str, gpu_uuids: Iterable[str]) -> None:
        uuids = tuple(gpu_uuids)
        self._held[lease_id] = (job_id, uuids)
        if self._ready:
            asyncio.get_running_loop().create_task(self._reclaim_quietly(job_id, lease_id, uuids))

    async def _reclaim_quietly(self, job_id: str, lease_id: str, uuids: tuple[str, ...]) -> None:
        with contextlib.suppress(BrokerUnavailable, _BrokerError):
            await self._reclaim_one(job_id, lease_id, uuids)

    def queue_position(self, job_id: str) -> int | None:
        return self._positions.get(job_id)
