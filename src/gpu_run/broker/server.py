"""System-wide GPU broker daemon (spec section 5.4).

The broker owns the machine's GPU ledger. It never runs user code: it
identifies callers from kernel peer credentials, queues lease requests,
grants exclusive whole-GPU leases, and pushes grants and queue positions to
each user's supervisor over one persistent connection.

Like the supervisor, it runs on a single asyncio loop that owns all state
(the database, the connection registry, and the GPU backend), so no locks
are needed.
"""

from __future__ import annotations

import asyncio
import contextlib
import grp
import logging
import os
import signal
import socket
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from gpu_run.broker import identity as identity_module
from gpu_run.broker import enforcement, policing
from gpu_run.events import models as events
from gpu_run.notifications.base import Provider
from gpu_run.notifications.outbox import Backoff, Outbox
from gpu_run.broker.config import BrokerConfig, BrokerConfigError, load_broker_config
from gpu_run.broker.policy import DEFAULT_POLICY, Policy, PolicyError, load_policy
from gpu_run.broker.resolution import EffectiveLimits, resolve
from gpu_run.broker.identity import Identity, IdentityError
from gpu_run.broker.scheduler import GpuSlot, Infeasible, Pending, check_feasible, schedule
from gpu_run.broker.storage import BrokerStore, DoubleBooking
from gpu_run.ids import new_id
from gpu_run.monitoring.gpu import GpuBackend, GpuUnavailable, NvmlGpus
from gpu_run.processes import read_boot_id
from gpu_run.protocol import (
    BROKER_REQUESTS,
    BROKER_RESPONSES,
    MAX_FRAME_BYTES,
    Message,
    ProtocolError,
    decode,
    encode,
)

log = logging.getLogger("gpu_run.broker")

DEFAULT_TICK_SECONDS = 1.0
DEFAULT_INVENTORY_SECONDS = 30.0


class BrokerStartupError(Exception):
    """Raised when the broker cannot start."""


class RequestError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ReloadResult:
    accepted: bool
    hash: str | None = None
    error: str | None = None


@dataclass
class _Connection:
    identity: Identity
    writer: asyncio.StreamWriter
    supervisor: bool = False


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _epoch(timestamp: str) -> float:
    return datetime.fromisoformat(timestamp).timestamp()


class Broker:
    def __init__(
        self,
        config: BrokerConfig,
        *,
        gpus: GpuBackend,
        tick_interval: float = DEFAULT_TICK_SECONDS,
        inventory_interval: float = DEFAULT_INVENTORY_SECONDS,
        extra_listeners: Iterable[tuple[Path, Identity]] = (),
        resolve_identity: Callable[[Any], Identity] = identity_module.identify,
        lookup_identity: Callable[[int], Identity] = identity_module.resolve,
        pid_owner: Callable[[int], int | None] | None = None,
        notification_providers: dict[str, Provider] | None = None,
        outbox_interval: float = 1.0,
        secrets: Iterable[str] = (),
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.config = config
        self.gpus = gpus
        self.tick_interval = tick_interval
        self.inventory_interval = inventory_interval
        self._extra_listeners = list(extra_listeners)
        self._resolve_identity = resolve_identity
        self._lookup_identity = lookup_identity
        self._secrets: set[str] = {secret for secret in secrets if secret}
        self._providers: dict[str, Provider] = dict(notification_providers or {})
        self.outbox_interval = outbox_interval
        self._outbox: Outbox | None = None
        self._outbox_task: asyncio.Task | None = None
        self.policy: Policy = DEFAULT_POLICY
        self.policy_hash: str | None = None
        self._pid_owner = pid_owner or _pid_owner
        self.clock = clock
        self.boot_id = read_boot_id()
        self._stack = contextlib.ExitStack()
        self._store: BrokerStore | None = None
        self._servers: list[asyncio.base_events.Server] = []
        self._socket_paths: list[Path] = []
        self._supervisors: dict[int, _Connection] = {}
        self._client_tasks: set[asyncio.Task] = set()
        self._tick_task: asyncio.Task | None = None
        self._shutdown = asyncio.Event()
        self._waiting: dict[str, str] = {}
        self._pushed_positions: dict[int, dict[str, int]] = {}
        self._next_inventory = 0.0
        self._next_policing = 0.0
        self._next_prune = 0.0
        self._unleased: dict[str, list[str]] = {}
        self._stops_sent: set[str] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    # ------------------------------------------------------------------
    # lifecycle

    async def run(self, ready: Callable[[], None] | None = None) -> None:
        try:
            await self.start()
            if ready is not None:
                ready()
            await self._shutdown.wait()
        finally:
            await self.close()

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        state_dir = self.config.database_path().parent
        state_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(state_dir, 0o700)
        self._claim_socket(self.config.socket_path())
        for path, _ in self._extra_listeners:
            self._claim_socket(Path(path))
        self._store = self._stack.enter_context(BrokerStore.open(self.config.database_path()))
        self._store.event_hook = self._on_event
        self._outbox = Outbox(
            self._store.connection,
            events_table="audit_events",
            providers=self._providers,
            max_attempts=self.config.notifications.max_attempts,
            secrets=self._secrets,
            backoff=Backoff(base=self.config.notifications.retry_base_seconds),
            on_dead=self._notification_dead,
        )
        self._outbox.recover()
        self._load_initial_policy()
        self._sync_inventory()
        self._recover()
        await self._listen(self.config.socket_path(), None, group=self.config.broker.socket_group)
        for path, fixed in self._extra_listeners:
            await self._listen(Path(path), fixed, group="")
        self._tick_task = asyncio.create_task(self._tick_loop(), name="gpu-broker-tick")
        if self._providers:
            self._outbox_task = asyncio.create_task(self._outbox_loop(), name="gpu-broker-outbox")
        log.info("broker listening on %s", self.config.socket_path())

    def request_shutdown(self) -> None:
        self._shutdown.set()

    async def close(self) -> None:
        for server in self._servers:
            server.close()
        self._servers.clear()
        for path in self._socket_paths:
            with contextlib.suppress(OSError):
                path.unlink()
        self._socket_paths.clear()
        tasks = [t for t in (self._tick_task, self._outbox_task, *self._client_tasks) if t is not None]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tick_task = None
        self._stack.close()
        self._store = None

    @property
    def store(self) -> BrokerStore:
        if self._store is None:
            raise RuntimeError("the broker is not running")
        return self._store

    def call_soon_and_wait(self, fn: Callable[[], Any], timeout: float = 5.0) -> Any:
        """Run *fn* on the broker's loop from another thread and return its result."""
        assert self._loop is not None

        async def _call() -> Any:
            return fn()

        return asyncio.run_coroutine_threadsafe(_call(), self._loop).result(timeout)

    def _claim_socket(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not (path.exists() or path.is_symlink()):
            return
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        probe.settimeout(1.0)
        try:
            probe.connect(str(path))
        except OSError:
            path.unlink()
            return
        finally:
            probe.close()
        raise BrokerStartupError(f"another gpu-broker is already listening on {path}")

    async def _listen(self, path: Path, fixed: Identity | None, *, group: str) -> None:
        previous = os.umask(0o007)
        try:
            server = await asyncio.start_unix_server(
                lambda r, w: self._handle_client(r, w, fixed),
                path=str(path),
                limit=MAX_FRAME_BYTES + 1,
            )
        finally:
            os.umask(previous)
        os.chmod(path, 0o660)
        if group:
            try:
                os.chown(path, -1, grp.getgrnam(group).gr_gid)
            except (KeyError, PermissionError, OSError) as exc:
                log.warning("could not give group %r access to %s: %s", group, path, exc)
        self._servers.append(server)
        self._socket_paths.append(path)

    # ------------------------------------------------------------------
    # connections

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        fixed: Identity | None,
    ) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._client_tasks.add(task)
        conn: _Connection | None = None
        try:
            try:
                who = fixed or self._resolve_identity(writer.get_extra_info("socket"))
            except IdentityError as exc:
                await self._send(writer, "error", {"code": "identity", "message": str(exc)})
                return
            conn = _Connection(identity=self._lookup_identity(who.uid), writer=writer)
            refusal = self._refusal(conn.identity)
            if refusal is not None:
                await self._send(writer, "error", {"code": "not_authorized", "message": refusal})
                return
            while True:
                try:
                    line = await reader.readline()
                except ValueError:
                    await self._send(writer, "error", {"code": "frame_too_large", "message": f"request exceeds {MAX_FRAME_BYTES} bytes"})
                    return
                if not line:
                    return
                try:
                    message = decode(line, registry=BROKER_REQUESTS)
                except ProtocolError as exc:
                    await self._send(writer, "error", {"code": "protocol", "message": str(exc)})
                    return
                await self._answer(conn, message)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            if task is not None:
                self._client_tasks.discard(task)
            if conn is not None and conn.supervisor and self._supervisors.get(conn.identity.uid) is conn:
                del self._supervisors[conn.identity.uid]
                self._pushed_positions.pop(conn.identity.uid, None)
                log.info("supervisor for %s disconnected", conn.identity.username)
                with contextlib.suppress(Exception):
                    self._kick()
            writer.close()

    async def _answer(self, conn: _Connection, message: Message) -> None:
        try:
            reply = self._dispatch(conn, message)
        except RequestError as exc:
            reply = ("error", {"code": exc.code, "message": exc.message})
        except Exception as exc:
            log.exception("error handling %s from %s", message.type, conn.identity.username)
            reply = ("error", {"code": "internal", "message": f"internal error: {exc}"})
        if reply is not None and (message.ref is not None or reply[0] == "error"):
            await self._send(conn.writer, reply[0], reply[1], ref=message.ref)
        await self._flush_pushes()

    async def _send(self, writer: asyncio.StreamWriter, msg_type: str, payload: dict[str, Any], *, ref: str | None = None) -> None:
        writer.write(encode(msg_type, payload, registry=BROKER_RESPONSES, ref=ref))
        with contextlib.suppress(ConnectionError):
            await writer.drain()

    def _push(self, uid: int, msg_type: str, payload: dict[str, Any]) -> bool:
        """Queue a message to a user's supervisor; False if it is not connected."""
        conn = self._supervisors.get(uid)
        if conn is None:
            return False
        try:
            conn.writer.write(encode(msg_type, payload, registry=BROKER_RESPONSES))
        except (ConnectionError, RuntimeError):
            return False
        return True

    async def _flush_pushes(self) -> None:
        for conn in list(self._supervisors.values()):
            with contextlib.suppress(ConnectionError):
                await conn.writer.drain()

    def connected_users(self) -> set[int]:
        """Uids whose supervisor is currently connected."""
        return set(self._supervisors)

    def send_stop(self, uid: int, job_id: str, reason: str) -> bool:
        """Ask a user's supervisor to stop one of its jobs (admin kill, preemption, policing)."""
        return self._push(uid, "job.stop", {"job_id": job_id, "reason": reason})

    # ------------------------------------------------------------------
    # requests

    def _dispatch(self, conn: _Connection, message: Message) -> tuple[str, dict[str, Any]] | None:
        p = message.payload
        kind = message.type
        # Group membership is looked up on every request, so a usermod applies at once.
        conn.identity = self._lookup_identity(conn.identity.uid)
        refusal = self._refusal(conn.identity)
        if refusal is not None:
            raise RequestError("not_authorized", refusal)
        if kind.startswith("admin."):
            if not self._is_admin(conn.identity):
                group = self.policy.access.admins_group or "an admin group"
                raise RequestError("forbidden", f"admin commands need membership in {group}")
            return self._admin(conn.identity, kind, p)
        if kind == "gpus":
            return "gpus.view", {"gpus": self._gpu_views(), "queue": self._queue_views()}
        if kind == "queue":
            return "queue.view", {"requests": self._queue_views()}
        if kind == "limits":
            return "limits.view", self._limits_view(conn.identity)
        if kind == "metrics":
            return self._job_metrics(conn.identity, p.job_id, p.limit)
        if kind == "hello":
            return self._hello(conn)
        if not conn.supervisor:
            raise RequestError("hello_required", "send hello before making lease requests")
        if kind == "lease.check":
            self._admit(conn.identity, p.gpus, self._resolve_ids(p.gpu_ids), None)
            self._check_queue_limit(conn.identity)
            return "ok", {}
        if kind == "lease.request":
            return self._request(conn, p, answering=message.ref is not None)
        if kind == "lease.cancel":
            self._cancel(conn, p.job_id)
            return "ok", {}
        if kind == "lease.release":
            self._release(conn, p.lease_id)
            return "ok", {}
        if kind == "lease.reclaim":
            return self._reclaim(conn, p)
        if kind == "lease.heartbeat":
            self._heartbeat(conn, p.lease_ids)
            return "ok", {}
        if kind == "job.limits":
            # Limits for a CPU-only job, which needs no lease but is still capped.
            limits = self._limits(conn.identity)
            try:
                walltime = enforcement.check_request(
                    conn.identity, limits, gpus=0, gpu_uuids=None,
                    walltime_seconds=p.walltime_seconds, slots=self._slots(),
                )
            except enforcement.Denied as exc:
                raise RequestError("request_denied", str(exc)) from exc
            return "job.limits", {"limits": enforcement.lease_limits(limits, walltime)}
        raise RequestError("protocol", f"unhandled message {kind!r}")

    def _limits_view(self, who: Identity) -> dict[str, Any]:
        """The caller's effective limits, each with the rule it came from (spec section 6.3)."""
        from gpu_run.durations import format_duration

        limits = self._limits(who)
        src = limits.sources

        def size(value: int | None) -> str:
            return "unlimited" if value is None else f"{value / 2**30:.1f} GiB"

        def duration(value: float | None) -> str:
            return "none" if value is None else format_duration(value)

        gpus = "all" if limits.gpus == "all" else ", ".join(str(ref) for ref in limits.gpus)
        rows = [
            ("GPUs you may use", gpus, src["gpus"]),
            ("GPUs at once", "unlimited" if limits.max_gpus is None else str(limits.max_gpus), src["max_gpus"]),
            ("Queued requests", str(limits.max_queued), src["max_queued"]),
            ("Longest job", duration(limits.max_walltime_seconds), src["max_walltime"]),
            ("Default time limit", duration(limits.default_walltime_seconds), src["default_walltime"]),
            ("Memory per job", size(limits.max_memory_bytes), src["max_memory"]),
            ("CPUs per job", "unlimited" if limits.max_cpus is None else f"{limits.max_cpus:g}", src["max_cpus"]),
            ("GPU memory per GPU", size(limits.max_gpu_memory_bytes), src["max_gpu_memory"]),
            ("Over GPU memory", limits.gpu_memory_action, src["gpu_memory_action"]),
        ]
        live = [lease for lease in self.store.live_leases() if lease["uid"] == who.uid]
        return {
            "username": who.username,
            "groups": sorted(who.groups),
            "is_admin": self._is_admin(who),
            "limits": [{"name": n, "value": v, "source": s_} for n, v, s_ in rows],
            "group_caps": [
                {"name": cap.group, "value": f"{cap.limit} GPU{'' if cap.limit == 1 else 's'} at once, combined",
                 "source": f"groups.{cap.group}.group_max_gpus"}
                for cap in limits.group_caps
            ],
            "held_gpus": sum(len(lease["gpu_uuids"]) for lease in live if lease["state"] != "QUEUED"),
            "queued_requests": sum(1 for lease in live if lease["state"] == "QUEUED"),
        }

    def _on_event(self, event_type: str, payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """Validate and redact each audit event as it is written; return the providers to notify."""
        events.check(event_type, payload)
        return events.redact_payload(payload, self._secrets), self._providers_for(event_type, payload)

    def _providers_for(self, event_type: str, payload: dict[str, Any]) -> list[str]:
        """Admin alerts: the event types the broker config asks to be told about."""
        if not self._providers or event_type == "NOTIFICATION_FAILED":
            return []
        if event_type not in self.config.notifications.enabled_events:
            return []
        return sorted(self._providers)

    async def _outbox_loop(self) -> None:
        while True:
            try:
                await self._outbox.drain_once()
            except Exception:
                log.exception("error while sending admin alerts")
            await asyncio.sleep(self.outbox_interval)

    def _notification_dead(self, delivery: dict[str, Any], error: str) -> None:
        self.store.record_event(
            {
                "type": "NOTIFICATION_FAILED",
                "dedupe_key": events.dedupe_key("NOTIFICATION_FAILED", delivery["id"]),
                "payload": {"provider": delivery["provider"], "event_type": delivery["event_type"], "error": error},
            }
        )

    # ------------------------------------------------------------------
    # access control (spec section 6.1)

    def _is_admin(self, who: Identity) -> bool:
        group = self.policy.access.admins_group
        return who.uid == 0 or bool(group and who.in_group(group))

    def _refusal(self, who: Identity) -> str | None:
        """Why *who* may not use the broker at all, or None if they may."""
        group = self.policy.access.users_group
        if not group or who.in_group(group) or self._is_admin(who):
            return None
        return f"{who.username} is not in the {group} group, which may use the GPU broker; ask your admin"

    # ------------------------------------------------------------------
    # admin commands (spec section 4.2)

    def _admin_event(self, actor: Identity, action: str, lease: dict[str, Any] | None = None, **details: Any) -> dict[str, Any]:
        return {
            "type": "ADMIN_ACTION",
            "dedupe_key": new_id(),
            "actor_uid": actor.uid,
            "actor_username": actor.username,
            "lease_id": lease["id"] if lease else None,
            "payload": {"action": action, **details},
        }

    def _admin(self, actor: Identity, kind: str, p: Any) -> tuple[str, dict[str, Any]]:
        if kind == "admin.status":
            return "admin.status.view", self._admin_status()
        if kind == "admin.reload":
            result = self.reload_policy(actor)
            return "admin.reload.result", {"accepted": result.accepted, "hash": result.hash, "error": result.error}
        if kind in ("admin.drain", "admin.undrain"):
            return self._admin_drain(actor, p.gpu, drain=kind == "admin.drain")
        if kind == "admin.kill":
            return self._admin_kill(actor, p.job_id)
        if kind == "admin.preempt":
            return self._admin_preempt(actor, p.job_id)
        if kind == "admin.audit":
            since = None
            if p.since_seconds is not None:
                since = datetime.fromtimestamp(self.clock() - p.since_seconds, tz=timezone.utc).isoformat()
            events = self.store.audit_events(since=since, limit=p.limit)
            return "admin.audit.view", {
                "events": [
                    {
                        "occurred_at": e["occurred_at"],
                        "event_type": e["event_type"],
                        "actor": e["actor_username"],
                        "lease_id": e["lease_id"],
                        "payload": e["payload"],
                    }
                    for e in events
                ]
            }
        raise RequestError("protocol", f"unhandled admin command {kind!r}")

    def _admin_status(self) -> dict[str, Any]:
        leases = [
            {
                "lease_id": lease["id"],
                "username": lease["username"],
                "job_id": lease["job_ref"],
                "job_name": lease["job_name"],
                "state": lease["state"],
                "gpu_uuids": lease["gpu_uuids"],
                "granted_at": lease["granted_at"],
                "pending_reason": lease["pending_reason"],
            }
            for lease in self.store.live_leases()
            if lease["state"] != "QUEUED"
        ]
        return {
            "policy_hash": self.policy_hash,
            "policy_path": self.config.broker.policy_path,
            "connected_users": sorted(self._lookup_identity(uid).username for uid in self._supervisors),
            "leases": leases,
            "queue": self._queue_views(),
            "gpus": self._gpu_views(),
        }

    def _find_gpu(self, ref: str) -> dict[str, Any]:
        for gpu in self.store.gpus():
            if gpu["uuid"] == ref or (ref.isdigit() and gpu["present"] and gpu["gpu_index"] == int(ref)):
                return gpu
        raise RequestError("not_found", f"no GPU {ref!r} on this host")

    def _admin_drain(self, actor: Identity, ref: str, *, drain: bool) -> tuple[str, dict[str, Any]]:
        gpu = self._find_gpu(ref)
        action = "drain" if drain else "undrain"
        self.store.set_drained(
            gpu["uuid"], drain, by=actor.username,
            event=self._admin_event(actor, action, gpu_uuid=gpu["uuid"], gpu_index=gpu["gpu_index"]),
        )
        self._kick()
        if drain:
            busy = gpu["uuid"] in self.store.busy_gpus()
            note = "; its current lease keeps running until it ends" if busy else ""
            return "admin.ok", {"message": f"GPU {gpu['gpu_index']} is drained: no new grants{note}"}
        return "admin.ok", {"message": f"GPU {gpu['gpu_index']} is available again"}

    def _admin_lease(self, job_id: str) -> dict[str, Any]:
        lease = self.store.find_live_job(job_id)
        if lease is None:
            raise RequestError(
                "not_found",
                f"the broker knows no waiting or running GPU job {job_id!r} "
                "(CPU-only jobs never reach the broker; their owner manages them)",
            )
        return lease

    def _admin_kill(self, actor: Identity, job_id: str) -> tuple[str, dict[str, Any]]:
        lease = self._admin_lease(job_id)
        owner = lease["username"]
        if lease["state"] == "QUEUED":
            self.store.end_lease(
                lease["id"], "CANCELLED", reason="admin_kill",
                event=self._admin_event(actor, "kill", lease, job_id=job_id, holder=owner, state="QUEUED"),
            )
            self._push(lease["uid"], "job.stop", {"job_id": job_id, "reason": "admin_kill"})
            self._kick()
            return "admin.ok", {"message": f"cancelled {owner}'s queued job {job_id}"}
        if lease["uid"] not in self._supervisors:
            raise RequestError(
                "supervisor_unreachable",
                f"{owner}'s supervisor is not connected, so job {job_id} could not be stopped; "
                "it keeps its GPUs until it exits",
            )
        self.store.set_pending(
            lease["id"], "admin_kill",
            event=self._admin_event(actor, "kill", lease, job_id=job_id, holder=owner, state=lease["state"]),
        )
        self.send_stop(lease["uid"], job_id, "admin_kill")
        return "admin.ok", {"message": f"asked {owner}'s supervisor to stop job {job_id}"}

    def _admin_preempt(self, actor: Identity, job_id: str) -> tuple[str, dict[str, Any]]:
        lease = self._admin_lease(job_id)
        owner = lease["username"]
        if lease["state"] == "QUEUED":
            raise RequestError("invalid_state", f"job {job_id} is not running; there is nothing to preempt")
        if lease["uid"] not in self._supervisors:
            raise RequestError(
                "supervisor_unreachable",
                f"{owner}'s supervisor is not connected, so job {job_id} could not be preempted",
            )
        self.store.set_pending(
            lease["id"], "preempted",
            event=self._admin_event(actor, "preempt", lease, job_id=job_id, holder=owner),
        )
        self.send_stop(lease["uid"], job_id, "preempted")
        return "admin.ok", {
            "message": f"asked {owner}'s supervisor to stop job {job_id}; "
            "a copy will queue behind the requests already waiting"
        }

    def _hello(self, conn: _Connection) -> tuple[str, dict[str, Any]]:
        uid = conn.identity.uid
        existing = self._supervisors.get(uid)
        if existing is not None and existing is not conn and not existing.writer.is_closing():
            raise RequestError(
                "already_connected",
                f"a supervisor for {conn.identity.username} is already connected",
            )
        conn.supervisor = True
        self._supervisors[uid] = conn
        self._pushed_positions.pop(uid, None)
        log.info("supervisor for %s connected", conn.identity.username)
        scheduling = self.config.scheduling
        self._kick()
        return "welcome", {
            "uid": uid,
            "username": conn.identity.username,
            "heartbeat_interval": scheduling.heartbeat_seconds,
            "lease_ttl": scheduling.lease_ttl_seconds,
        }

    def _request(self, conn: _Connection, p: Any, *, answering: bool) -> tuple[str, dict[str, Any]]:
        who = conn.identity
        existing = self.store.find_live(who.uid, p.job_id)
        if existing is not None:
            if existing["state"] == "ORPHANED":
                self.store.set_state(existing["id"], "ACTIVE")
                existing = self.store.get_lease(existing["id"])
            return self._lease_reply(existing)

        latest = self.store.latest_lease(who.uid, p.job_id)
        if latest is not None and latest["end_reason"] == "admin_kill":
            raise RequestError("admin_kill", f"job {p.job_id} was cancelled by an admin")

        requested_at = _utc_now()
        if p.preempted_from:
            # The copy of a preempted job queues behind the requests that were
            # already waiting when it was preempted, ahead of any made later.
            original = self.store.latest_lease(who.uid, p.preempted_from)
            if original is not None and original["end_reason"] == "preempted" and original["pending_at"]:
                requested_at = original["pending_at"]

        try:
            uuids = self._resolve_ids(p.gpu_ids)
            walltime = self._admit(who, p.gpus, uuids, p.walltime_seconds)
        except RequestError as exc:
            self.store.record_event(
                {
                    "type": "REQUEST_DENIED",
                    "dedupe_key": new_id(),
                    "actor_uid": who.uid,
                    "actor_username": who.username,
                    "payload": {"job_id": p.job_id, "gpus": p.gpus, "reason": exc.message},
                }
            )
            raise

        self._check_queue_limit(who)
        lease_id = new_id()
        self.store.add_queued(
            {
                "id": lease_id,
                "uid": who.uid,
                "username": who.username,
                "job_ref": p.job_id,
                "job_name": p.job_name,
                "gpus_requested": p.gpus,
                "gpu_uuids_requested": uuids,
                "limits": enforcement.lease_limits(self._limits(who), walltime),
                "requested_at": requested_at,
                "boot_id": self.boot_id,
            }
        )
        self._kick(answering=lease_id if answering else None)
        return self._lease_reply(self.store.get_lease(lease_id))

    def _check_queue_limit(self, who: Identity) -> None:
        queued = sum(1 for lease in self.store.live_leases() if lease["uid"] == who.uid and lease["state"] == "QUEUED")
        limit = self._limits(who).max_queued
        if queued >= limit:
            raise RequestError(
                "queue_limit",
                f"{who.username} already has {queued} queued GPU request(s); the limit is {limit}",
            )

    def _lease_reply(self, lease: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        if lease["state"] == "QUEUED":
            return "lease.queued", {
                "job_id": lease["job_ref"],
                "lease_id": lease["id"],
                "position": self._position(lease["id"]),
            }
        return "lease.granted", self._granted_payload(lease)

    def _granted_payload(self, lease: dict[str, Any]) -> dict[str, Any]:
        return {
            "job_id": lease["job_ref"],
            "lease_id": lease["id"],
            "gpu_uuids": lease["gpu_uuids"],
            "limits": lease["limits"],
        }

    def _cancel(self, conn: _Connection, job_id: str) -> None:
        lease = self.store.find_live(conn.identity.uid, job_id)
        if lease is None:
            return
        if lease["state"] == "QUEUED":
            self.store.end_lease(lease["id"], "CANCELLED", reason="cancelled")
        else:
            self._end(lease, "RELEASED", reason=lease["pending_reason"] or "released", actor=conn.identity)
        self._kick()

    def _release(self, conn: _Connection, lease_id: str) -> None:
        lease = self.store.get_lease(lease_id)
        if lease is None or lease["state"] not in ("ACTIVE", "ORPHANED", "QUEUED"):
            return
        if lease["uid"] != conn.identity.uid:
            raise RequestError("forbidden", f"lease {lease_id} belongs to another user")
        if lease["state"] == "QUEUED":
            self.store.end_lease(lease_id, "CANCELLED", reason="cancelled")
        else:
            self._end(lease, "RELEASED", reason=lease["pending_reason"] or "released", actor=conn.identity)
        self._kick()

    def _reclaim(self, conn: _Connection, p: Any) -> tuple[str, dict[str, Any]]:
        """A restarted supervisor re-registers a lease its running job still holds."""
        who = conn.identity
        lease = self.store.get_lease(p.lease_id)
        if lease is not None and lease["uid"] == who.uid and lease["state"] in ("ACTIVE", "ORPHANED"):
            if lease["state"] == "ORPHANED":
                self.store.set_state(lease["id"], "ACTIVE", event=self._event("LEASE_RECLAIMED", lease, who))
            self.store.heartbeat(who.uid, [lease["id"]])
            return "lease.reclaimed", self._granted_payload(self.store.get_lease(lease["id"]))

        # The lease ended while its supervisor was away (expired, or the broker
        # lost it). If the GPUs are still free, re-grant them to the job.
        busy = self.store.busy_gpus()
        present = {g["uuid"] for g in self.store.gpus() if g["present"]}
        wanted = list(p.gpu_uuids)
        if wanted and set(wanted) <= present and not busy & set(wanted):
            lease_id = new_id()
            self.store.add_queued(
                {
                    "id": lease_id,
                    "uid": who.uid,
                    "username": who.username,
                    "job_ref": p.job_id,
                    "job_name": lease["job_name"] if lease else "",
                    "gpus_requested": len(wanted),
                    "gpu_uuids_requested": wanted,
                    "limits": lease["limits"] if lease else {},
                    "requested_at": _utc_now(),
                    "boot_id": self.boot_id,
                }
            )
            new = self.store.get_lease(lease_id)
            self.store.activate(lease_id, wanted, event=self._event("LEASE_RECLAIMED", new, who))
            return "lease.reclaimed", self._granted_payload(self.store.get_lease(lease_id))
        self.store.record_event(
            {
                "type": "LEASE_CONFLICT",
                "dedupe_key": new_id(),
                "actor_uid": who.uid,
                "actor_username": who.username,
                "lease_id": p.lease_id,
                "payload": {"job_id": p.job_id, "gpu_uuids": wanted},
            }
        )
        return "lease.lost", {
            "job_id": p.job_id,
            "lease_id": p.lease_id,
            "reason": "the lease ended and its GPUs were granted to another job",
        }

    def _heartbeat(self, conn: _Connection, lease_ids: list[str]) -> None:
        self.store.heartbeat(conn.identity.uid, lease_ids)
        for lease_id in lease_ids:
            lease = self.store.get_lease(lease_id)
            if lease is not None and lease["uid"] == conn.identity.uid and lease["state"] == "ORPHANED":
                # Its supervisor is back: the lease is held normally again.
                self.store.set_state(lease_id, "ACTIVE", event=self._event("LEASE_RECLAIMED", lease, conn.identity))

    def _end(self, lease: dict[str, Any], state: str, *, reason: str, actor: Identity | None) -> None:
        event_type = {"RELEASED": "LEASE_RELEASED", "EXPIRED": "LEASE_EXPIRED"}.get(state)
        event = self._event(event_type, lease, actor) if event_type else None
        self.store.end_lease(lease["id"], state, reason=reason, event=event)

    def _event(self, event_type: str, lease: dict[str, Any], actor: Identity | None) -> dict[str, Any]:
        return {
            "type": event_type,
            "dedupe_key": f"{lease['id']}:{event_type}:{new_id()}" if event_type == "LEASE_RECLAIMED" else f"{lease['id']}:{event_type}",
            "actor_uid": actor.uid if actor else lease["uid"],
            "actor_username": actor.username if actor else lease["username"],
            "lease_id": lease["id"],
            "payload": {
                "job_id": lease["job_ref"],
                "job_name": lease["job_name"],
                "holder": lease["username"],
                "gpu_uuids": lease.get("gpu_uuids") or [],
            },
        }

    # ------------------------------------------------------------------
    # scheduling

    def _slots(self) -> list[GpuSlot]:
        return [
            GpuSlot(uuid=g["uuid"], index=g["gpu_index"], present=g["present"], drained=g["drained"])
            for g in self.store.gpus()
        ]

    def _resolve_ids(self, gpu_ids: list[int] | None) -> list[str] | None:
        if gpu_ids is None:
            return None
        by_index = {g["gpu_index"]: g["uuid"] for g in self.store.gpus() if g["present"]}
        missing = [str(i) for i in gpu_ids if i not in by_index]
        if missing:
            raise RequestError(
                "request_denied",
                f"GPU {', '.join(missing)} does not exist on this host "
                f"(valid indices: {sorted(by_index) or 'none'})",
            )
        return [by_index[i] for i in gpu_ids]

    def _feasible(self, gpus: int, uuids: list[str] | None) -> None:
        try:
            check_feasible(gpus, uuids, self._slots())
        except Infeasible as exc:
            raise RequestError("request_denied", str(exc)) from exc

    # ------------------------------------------------------------------
    # policy

    def _limits(self, who: Identity) -> EffectiveLimits:
        return resolve(self.policy, who.username, who.groups)

    def _admit(self, who: Identity, gpus: int, uuids: list[str] | None, walltime: float | None) -> float | None:
        """Refuse what the host or the policy can never allow; return the effective walltime."""
        self._feasible(gpus, uuids)
        try:
            return enforcement.check_request(
                who, self._limits(who), gpus=gpus, gpu_uuids=uuids, walltime_seconds=walltime, slots=self._slots()
            )
        except enforcement.Denied as exc:
            raise RequestError("request_denied", str(exc)) from exc

    def reload_policy(self, actor: Identity | None) -> ReloadResult:
        """Re-read the policy file and apply it atomically, or keep the old one.

        A rejected file never changes anything but the audit trail. An
        accepted one applies at once: running leases are untouched, and queued
        requests it now forbids are denied with the rule, and their owners told.
        """
        path = Path(self.config.broker.policy_path)
        loaded_by = actor.username if actor else "SIGHUP"
        actor_fields = {"actor_uid": actor.uid if actor else None, "actor_username": loaded_by}
        text_hash: str | None = None
        try:
            policy, text_hash = load_policy(path)
            self._check_gpu_refs(policy)
        except PolicyError as exc:
            message = str(exc)
            self.store.record_policy_version(
                hash=text_hash or "-",
                path=str(path),
                accepted=False,
                loaded_by=loaded_by,
                error=message,
                event={
                    "type": "POLICY_REJECTED",
                    "dedupe_key": new_id(),
                    **actor_fields,
                    "payload": {"path": str(path), "error": message},
                },
            )
            log.error("rejected the new policy; keeping the previous one: %s", message)
            return ReloadResult(False, text_hash, message)

        self.policy, self.policy_hash = policy, text_hash
        self.store.record_policy_version(
            hash=text_hash,
            path=str(path),
            accepted=True,
            loaded_by=loaded_by,
            event={
                "type": "POLICY_RELOADED",
                "dedupe_key": f"{text_hash}:{new_id()}",
                **actor_fields,
                "payload": {"hash": text_hash, "path": str(path), "gpus": self._gpu_ref_map(policy)},
            },
        )
        log.info("applied policy %s (%s), loaded by %s", path, text_hash[:12], loaded_by)
        self._deny_forbidden_requests()
        self._kick()
        return ReloadResult(True, text_hash)

    def _policy_refs(self, policy: Policy) -> list[tuple[str, Any]]:
        refs: list[tuple[str, Any]] = []
        sections = [("defaults", policy.defaults)]
        sections += [(f"groups.{name}", rules) for name, rules in policy.groups.items()]
        sections += [(f"users.{name}", rules) for name, rules in policy.users.items()]
        for where, rules in sections:
            if isinstance(rules.gpus, list):
                refs += [(where, ref) for ref in rules.gpus]
        for number, reservation in enumerate(policy.reservations, start=1):
            refs += [(f"reservations[{number}]", ref) for ref in reservation.gpus]
        return refs

    def _check_gpu_refs(self, policy: Policy) -> None:
        """Reject a policy naming GPUs this host has never had."""
        known = self.store.gpus()
        if not known:
            return  # nothing to check against (NVML unavailable)
        indices = {g["gpu_index"] for g in known if g["present"]}
        uuids = {g["uuid"] for g in known}
        unknown = [
            f"GPU {ref} in {where}"
            for where, ref in self._policy_refs(policy)
            if not (ref in uuids or (isinstance(ref, int) and ref in indices))
        ]
        if unknown:
            raise PolicyError(
                "the policy names GPUs this host does not have: " + ", ".join(unknown)
                + f" (indices: {sorted(indices)})"
            )

    def _gpu_ref_map(self, policy: Policy) -> dict[str, str]:
        by_index = {g["gpu_index"]: g["uuid"] for g in self.store.gpus() if g["present"]}
        return {str(ref): by_index.get(ref, ref) for _, ref in self._policy_refs(policy)}

    def _deny_forbidden_requests(self) -> None:
        for lease in self.store.live_leases():
            if lease["state"] != "QUEUED":
                continue
            owner = self._lookup_identity(lease["uid"])
            try:
                self._admit(owner, lease["gpus_requested"], lease["gpu_uuids_requested"],
                            lease["limits"].get("walltime_seconds"))
            except RequestError as exc:
                self.store.end_lease(
                    lease["id"],
                    "CANCELLED",
                    reason=f"request_denied: {exc.message}",
                    event={
                        "type": "REQUEST_DENIED",
                        "dedupe_key": f"{lease['id']}:REQUEST_DENIED",
                        "actor_uid": owner.uid,
                        "actor_username": owner.username,
                        "lease_id": lease["id"],
                        "payload": {"job_id": lease["job_ref"], "reason": exc.message, "after": "policy reload"},
                    },
                )
                self._push(lease["uid"], "lease.denied", {"job_id": lease["job_ref"], "reason": exc.message})
                log.info("denied queued job %s of %s after the reload: %s", lease["job_ref"], owner.username, exc.message)

    def _load_initial_policy(self) -> None:
        path = Path(self.config.broker.policy_path)
        if not path.exists():
            defaults = DEFAULT_POLICY.defaults.model_copy(update={"max_queued": self.config.scheduling.max_queued})
            self.policy = DEFAULT_POLICY.model_copy(update={"defaults": defaults})
            self.policy_hash = None
            log.warning(
                "no policy file at %s: every user who can reach the socket may use any GPU, without limits",
                path,
            )
            return
        try:
            self.policy, self.policy_hash = load_policy(path)
        except PolicyError as exc:
            raise BrokerStartupError(f"refusing to start with an invalid policy: {exc}") from exc
        self.store.record_policy_version(
            hash=self.policy_hash,
            path=str(path),
            accepted=True,
            loaded_by="startup",
            event={
                "type": "POLICY_RELOADED",
                "dedupe_key": f"{self.policy_hash}:{new_id()}",
                "actor_username": "startup",
                "payload": {"hash": self.policy_hash, "path": str(path)},
            },
        )
        log.info("loaded policy %s (%s)", path, self.policy_hash[:12])

    def _kick(self, *, answering: str | None = None) -> None:
        """Run a scheduling pass, push grants, and push changed queue positions."""
        live = self.store.live_leases()
        queued = [lease for lease in live if lease["state"] == "QUEUED"]
        slots = self._slots()
        now = self.clock()
        identities: dict[int, Identity] = {}

        def who(uid: int) -> Identity:
            if uid not in identities:
                identities[uid] = self._lookup_identity(uid)
            return identities[uid]

        pending = []
        effective: dict[str, EffectiveLimits] = {}
        for lease in queued:
            owner = who(lease["uid"])
            limits = effective[lease["id"]] = self._limits(owner)
            allowed = enforcement.allowed_gpus(
                owner,
                limits,
                self.policy.reservations,
                slots,
                now=now,
                walltime_seconds=lease["limits"].get("walltime_seconds"),
            )
            pending.append(
                Pending(
                    lease_id=lease["id"],
                    gpus=lease["gpus_requested"],
                    gpu_uuids=tuple(lease["gpu_uuids_requested"]) if lease["gpu_uuids_requested"] else None,
                    requested_at=_epoch(lease["requested_at"]),
                    connected=lease["uid"] in self._supervisors,
                    caps=enforcement.caps_for(owner, limits),
                    allowed=allowed.uuids,
                    restricted=allowed.note,
                )
            )
        holdings = [(who(lease["uid"]), len(lease["gpu_uuids"])) for lease in live if lease["state"] != "QUEUED"]
        capped_groups = {name for name, rules in self.policy.groups.items() if rules.group_max_gpus is not None}
        result = schedule(
            pending,
            slots,
            self.store.busy_gpus(),
            now=now,
            reserve_after=self.config.scheduling.reserve_after_seconds,
            usage=enforcement.usage(holdings, capped_groups),
        )
        by_id = {lease["id"]: lease for lease in queued}
        for grant in result.grants:
            lease = by_id[grant.lease_id]
            try:
                limits = enforcement.lease_limits(effective[grant.lease_id], lease["limits"].get("walltime_seconds"))
                self.store.activate(
                    grant.lease_id,
                    grant.gpu_uuids,
                    boot_id=self.boot_id,
                    limits=limits,
                    event=self._event("LEASE_GRANTED", {**lease, "gpu_uuids": list(grant.gpu_uuids)}, None),
                )
            except DoubleBooking:
                log.error("refused a grant that would double-book %s", grant.gpu_uuids)
                continue
            if grant.lease_id != answering:
                self._push(lease["uid"], "lease.granted", self._granted_payload(self.store.get_lease(grant.lease_id)))
        self._waiting = result.waiting
        self._push_positions()

    def _queue_order(self) -> list[dict[str, Any]]:
        return [lease for lease in self.store.live_leases() if lease["state"] == "QUEUED"]

    def _position(self, lease_id: str) -> int | None:
        for position, lease in enumerate(self._queue_order(), start=1):
            if lease["id"] == lease_id:
                return position
        return None

    def _push_positions(self) -> None:
        per_user: dict[int, dict[str, int]] = {}
        for position, lease in enumerate(self._queue_order(), start=1):
            per_user.setdefault(lease["uid"], {})[lease["job_ref"]] = position
        for uid in list(self._supervisors):
            positions = per_user.get(uid, {})
            if self._pushed_positions.get(uid) != positions:
                if self._push(uid, "queue.positions", {"positions": positions}):
                    self._pushed_positions[uid] = positions

    # ------------------------------------------------------------------
    # views

    def _queue_views(self) -> list[dict[str, Any]]:
        return [
            {
                "position": position,
                "username": lease["username"],
                "job_name": lease["job_name"],
                "job_id": lease["job_ref"],
                "gpus": lease["gpus_requested"],
                "gpu_uuids": lease["gpu_uuids_requested"],
                "requested_at": lease["requested_at"],
                "reason": self._waiting.get(lease["id"], "waiting"),
            }
            for position, lease in enumerate(self._queue_order(), start=1)
        ]

    def _gpu_views(self) -> list[dict[str, Any]]:
        holders: dict[str, dict[str, Any]] = {}
        for lease in self.store.live_leases():
            if lease["state"] in ("ACTIVE", "ORPHANED"):
                for uuid in lease["gpu_uuids"]:
                    holders[uuid] = lease
        views = []
        for gpu in self.store.gpus():
            lease = holders.get(gpu["uuid"])
            if not gpu["present"]:
                state = "missing"
            elif lease is not None:
                state = "orphaned" if lease["state"] == "ORPHANED" else "leased"
            elif gpu["drained"]:
                state = "drained"
            else:
                state = "free"
            view: dict[str, Any] = {
                "index": gpu["gpu_index"],
                "uuid": gpu["uuid"],
                "model": gpu["model"],
                "state": state,
                "drained": gpu["drained"],
                "memory_total": gpu["memory_bytes"] or None,
            }
            view["unleased"] = self._unleased.get(gpu["uuid"], [])
            if lease is not None:
                view.update(
                    holder=lease["username"],
                    job_name=lease["job_name"],
                    job_id=lease["job_ref"],
                    lease_id=lease["id"],
                    held_since=lease["granted_at"],
                )
            if gpu["present"]:
                try:
                    sample = self.gpus.sample(gpu["uuid"])
                    view.update(
                        utilization_percent=sample.utilization_percent,
                        memory_used=sample.memory_used,
                        memory_total=sample.memory_total or view["memory_total"],
                    )
                except GpuUnavailable:
                    pass
            views.append(view)
        return views

    # ------------------------------------------------------------------
    # periodic work

    async def _tick_loop(self) -> None:
        while True:
            try:
                self._tick()
                await self._flush_pushes()
            except Exception:
                log.exception("error in the broker's periodic work")
            await asyncio.sleep(self.tick_interval)

    def _tick(self) -> None:
        if time.monotonic() >= self._next_inventory:
            self._next_inventory = time.monotonic() + self.inventory_interval
            self._sync_inventory()
        self._check_leases()
        if time.monotonic() >= self._next_policing:
            self._next_policing = time.monotonic() + self.config.monitoring.interval_seconds
            self._police()
            self._sample_gpus()
        if time.monotonic() >= self._next_prune:
            self._next_prune = time.monotonic() + 3600
            cutoff = self.clock() - self.config.monitoring.retention_seconds
            self.store.prune_gpu_samples(datetime.fromtimestamp(cutoff, tz=timezone.utc).isoformat())
        self._kick()

    def _sync_inventory(self) -> None:
        try:
            devices = self.gpus.devices()
        except GpuUnavailable as exc:
            log.warning("cannot list GPUs: %s", exc)
            return
        change = self.store.sync_inventory(devices)
        for uuid in change.added:
            log.info("found GPU %s", uuid)
        for uuid in change.vanished:
            log.warning("GPU %s is no longer reported by NVML", uuid)
            self.store.record_event(
                {
                    "type": "GPU_HEALTH_WARNING",
                    "dedupe_key": f"{uuid}:vanished:{new_id()}",
                    "payload": {"gpu_uuid": uuid, "problem": "no longer reported by NVML"},
                }
            )

    def _check_leases(self) -> None:
        """Expire or orphan silent leases; release orphans whose processes are gone.

        A lease whose heartbeats have stopped for ``lease_ttl`` is freed only
        when its holder has no processes left on its GPUs. Otherwise it is
        ORPHANED and keeps the GPUs, so a crashed supervisor can never cause a
        double booking. If NVML cannot answer, the lease is kept (orphaned):
        freeing GPUs that might be in use is the worse mistake.
        """
        now = self.clock()
        ttl = self.config.scheduling.lease_ttl_seconds
        changed = False
        for lease in self.store.live_leases():
            state = lease["state"]
            if state == "ACTIVE":
                heartbeat = lease["last_heartbeat_at"] or lease["granted_at"]
                if heartbeat and now - _epoch(heartbeat) <= ttl:
                    continue
                holders = self._holder_processes(lease)
                if holders == []:
                    log.info("lease %s of %s expired; its GPUs are free", lease["id"], lease["username"])
                    self._end(lease, "EXPIRED", reason="heartbeats stopped and no processes remained", actor=None)
                else:
                    log.warning(
                        "lease %s of %s stopped heartbeating but its GPUs are still in use; keeping it as orphaned",
                        lease["id"],
                        lease["username"],
                    )
                    self.store.set_state(lease["id"], "ORPHANED", event=self._event("LEASE_ORPHANED", lease, None))
                changed = True
            elif state == "ORPHANED" and self._holder_processes(lease) == []:
                log.info("orphaned lease %s has no processes left; releasing it", lease["id"])
                self._end(lease, "RELEASED", reason="the orphaned job's processes exited", actor=None)
                changed = True
        if changed:
            self._kick()

    def _police(self) -> None:
        """Report unleased GPU use and enforce per-GPU memory limits (spec section 5.8)."""
        processes: dict[str, list] = {}
        for gpu in self.store.gpus():
            if not gpu["present"]:
                continue
            try:
                processes[gpu["uuid"]] = self.gpus.processes(gpu["uuid"])
            except GpuUnavailable:
                continue  # never let a sampling failure affect a job or a lease
        holders = {
            uuid: lease
            for lease in self.store.live_leases()
            if lease["state"] in ("ACTIVE", "ORPHANED")
            for uuid in lease["gpu_uuids"]
        }
        indices = {g["uuid"]: g["gpu_index"] for g in self.store.gpus()}
        violations = policing.find_violations(
            processes, holders, pid_owner=self._pid_owner,
            username=lambda uid: self._lookup_identity(uid).username,
        )
        unleased: dict[str, list[str]] = {}
        for v in violations:
            if v.kind == "unleased":
                unleased.setdefault(v.gpu_uuid, []).append(f"{v.username} (pid {v.pid})")
                self._record_once(
                    {
                        "type": "UNLEASED_GPU_USE",
                        "dedupe_key": f"{v.gpu_uuid}:{v.pid}",
                        "actor_uid": v.uid,
                        "actor_username": v.username,
                        "payload": {"gpu_uuid": v.gpu_uuid, "gpu_index": indices.get(v.gpu_uuid),
                                    "pid": v.pid, "gpu_memory_used": v.used_memory},
                    }
                )
            else:
                self._memory_violation(v, holders[v.gpu_uuid], indices.get(v.gpu_uuid))
        self._unleased = unleased

    def _sample_gpus(self) -> None:
        """Record every present GPU's state, attributed to the lease holding it (if any)."""
        holders = {
            uuid: lease["id"]
            for lease in self.store.live_leases()
            if lease["state"] in ("ACTIVE", "ORPHANED")
            for uuid in lease["gpu_uuids"]
        }
        now = _utc_now()
        rows = []
        for gpu in self.store.gpus():
            if not gpu["present"]:
                continue
            try:
                sample = self.gpus.sample(gpu["uuid"])
            except GpuUnavailable:
                continue
            rows.append(
                {
                    "gpu_uuid": gpu["uuid"],
                    "sampled_at": now,
                    "lease_id": holders.get(gpu["uuid"]),
                    "utilization_percent": sample.utilization_percent,
                    "memory_used": sample.memory_used,
                    "memory_total": sample.memory_total,
                    "temperature_c": sample.temperature_c,
                    "power_watts": sample.power_watts,
                }
            )
        if rows:
            self.store.add_gpu_samples(rows)

    def _job_metrics(self, who: Identity, job_id: str, limit: int) -> tuple[str, dict[str, Any]]:
        leases = self.store.leases_for_job(job_id)
        if not leases:
            raise RequestError("not_found", f"the broker has no GPU record of job {job_id!r}")
        if any(lease["uid"] != who.uid for lease in leases) and not self._is_admin(who):
            raise RequestError("forbidden", f"job {job_id} belongs to another user")
        samples = self.store.gpu_samples_for_job(job_id, limit=limit)
        fields = ("gpu_uuid", "gpu_index", "sampled_at", "utilization_percent", "memory_used",
                  "memory_total", "temperature_c", "power_watts")
        return "gpu.metrics", {"samples": [{key: sample[key] for key in fields} for sample in samples]}

    def _memory_violation(self, v: policing.Violation, lease: dict[str, Any], index: int | None) -> None:
        self._record_once(
            {
                "type": "POLICY_VIOLATION",
                "dedupe_key": f"{lease['id']}:{v.gpu_uuid}:gpu_memory",
                "actor_uid": v.uid,
                "actor_username": v.username,
                "lease_id": lease["id"],
                "payload": {"rule": "max_gpu_memory", "action": v.action, "job_id": lease["job_ref"],
                            "gpu_index": index, "used": v.used_memory, "limit": v.limit},
            }
        )
        if v.action == "kill" and lease["id"] not in self._stops_sent:
            if self.send_stop(lease["uid"], lease["job_ref"], "policy_violation"):
                self._stops_sent.add(lease["id"])
                self.store.set_pending(lease["id"], "policy_violation")
                log.warning("stopping job %s of %s: GPU memory %d over its limit %d",
                            lease["job_ref"], lease["username"], v.used_memory, v.limit)
            else:
                log.warning("job %s of %s is over its GPU memory limit, but its supervisor is not connected",
                            lease["job_ref"], lease["username"])

    def _record_once(self, event: dict[str, Any]) -> None:
        """Record an audit event unless one with the same dedupe key exists."""
        try:
            self.store.record_event(event)
        except sqlite3.IntegrityError:
            pass

    def _holder_processes(self, lease: dict[str, Any]) -> list[int] | None:
        """PIDs owned by the lease holder on its GPUs, or None if NVML cannot tell."""
        pids: list[int] = []
        try:
            for uuid in lease["gpu_uuids"]:
                for process in self.gpus.processes(uuid):
                    if self._pid_owner(process.pid) == lease["uid"]:
                        pids.append(process.pid)
        except GpuUnavailable:
            return None
        return pids

    def _recover(self) -> None:
        """Reconcile leases left by a previous broker (spec section 8).

        Leases from a previous boot cannot have live processes, so they expire
        at once. Every other held lease gets a fresh heartbeat: its supervisor
        has one ``lease_ttl`` to reconnect and reclaim before the usual expiry
        and orphan rules apply. The held GPUs stay held throughout, so queued
        requests can still be granted the free ones safely. Queued requests
        keep their place and wait for their supervisors to reconnect.
        """
        stale = 0
        for lease in self.store.live_leases():
            if lease["state"] in ("ACTIVE", "ORPHANED") and lease["boot_id"] != self.boot_id:
                self._end(lease, "EXPIRED", reason="the host restarted", actor=None)
                stale += 1
        self.store.refresh_heartbeats()
        live = self.store.live_leases()
        if live or stale:
            log.info(
                "recovered %d held and %d queued lease(s); expired %d from a previous boot",
                sum(1 for lease in live if lease["state"] != "QUEUED"),
                sum(1 for lease in live if lease["state"] == "QUEUED"),
                stale,
            )


def _gpu_backend() -> GpuBackend:
    """NVML, or N fake GPUs when GPU_BROKER_FAKE_GPUS=N (development and tests only)."""
    fake = os.environ.get("GPU_BROKER_FAKE_GPUS")
    if fake:
        from gpu_run.monitoring.fake import FakeGpus

        log.warning("GPU_BROKER_FAKE_GPUS=%s: serving FAKE GPUs; never use this on a real server", fake)
        return FakeGpus(int(fake))
    return NvmlGpus()


def _pid_owner(pid: int) -> int | None:
    """The real uid that owns *pid*, or None if it is gone or unreadable."""
    import psutil

    try:
        return psutil.Process(pid).uids().real
    except (psutil.Error, AttributeError):
        return None


def main(argv: list[str] | None = None) -> int:
    """Run the GPU broker in the foreground."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        config = load_broker_config()
    except BrokerConfigError as exc:
        log.error("%s", exc)
        return 2
    from gpu_run.notifications.telegram import telegram_from_env

    from gpu_run.logsafety import protect_logs

    telegram = config.notifications.telegram
    protect_logs([os.environ.get(telegram.token_env, ""), os.environ.get(telegram.chat_id_env, "")])
    provider, problem = telegram_from_env(
        telegram.enabled, telegram.token_env, telegram.chat_id_env, os.environ, api_url=telegram.api_url
    )
    if problem:
        log.warning("%s", problem)
    broker = Broker(
        config,
        gpus=_gpu_backend(),
        notification_providers={"telegram": provider} if provider else None,
        secrets=[os.environ.get(telegram.token_env, ""), os.environ.get(telegram.chat_id_env, "")],
    )

    async def _serve() -> None:
        loop = asyncio.get_running_loop()
        for signum in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(signum, broker.request_shutdown)
        loop.add_signal_handler(signal.SIGHUP, lambda: broker.reload_policy(None))
        await broker.run()

    try:
        asyncio.run(_serve())
    except BrokerStartupError as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
