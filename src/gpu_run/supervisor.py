"""Per-user supervisor (spec section 5.3).

The supervisor runs as the user and owns that user's jobs. A single asyncio
event loop owns all mutable state (the database connection, the watched
processes, and the lease broker), so no locks are needed: socket requests,
lease grants, and the process poller all run on that loop.

Job processes are started through the per-job wrapper in their own process
group and session, so they survive the CLI, the SSH session, and the
supervisor itself. The supervisor never sits in a job's output path: stdout
and stderr go straight from the job to its log files.
"""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import inspect
import json
import logging
import os
import re
import shutil
import signal
import socket
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

import psutil

from gpu_run.broker.backend import LocalBackend, RemoteBackend
from gpu_run.broker.local import Lease, LeaseDenied, LocalBroker
from gpu_run.config import Config, ConfigError, collect_secrets, load_config, redact
from gpu_run.ids import new_id
from gpu_run.logrotate import rotate_if_needed
from gpu_run.lifecycle import (
    CANCELLATION_REASONS,
    FAILURE_REASONS,
    TERMINAL_STATES,
    EndReason,
    JobState,
    is_terminal,
    terminal_state_for,
    validate_transition,
)
from gpu_run.monitoring.gpu import discover_gpus
from gpu_run.monitoring.system import ProcessTreeSampler
from gpu_run.processes import (
    ProcessError,
    ScopeSupport,
    detect_scope_support,
    filter_environment,
    job_environment,
    kill_scope,
    read_boot_id,
    scope_command,
    scope_unit_name,
    signal_process_group,
    spawn_job,
)
from gpu_run.protocol import (
    MAX_FRAME_BYTES,
    SUPERVISOR_RESPONSES,
    JobView,
    Message,
    ProtocolError,
    decode,
    encode,
)
from gpu_run import recovery
from gpu_run.events import models as events
from gpu_run.notifications.base import Provider
from gpu_run.notifications.outbox import Backoff, Outbox
from gpu_run.storage.repositories import Repository
from gpu_run.wrapper import RESULT_FILENAME, read_exit_result, wrapper_command

log = logging.getLogger("gpu_run.supervisor")

DEFAULT_POLL_INTERVAL_SECONDS = 0.2
DEFAULT_ROTATE_INTERVAL_SECONDS = 5.0
GRANT_RETRY_SECONDS = 1.0
FOLLOW_INTERVAL_SECONDS = 0.2
# Raw bytes per log frame. JSON escaping can grow text up to 6x (control
# characters become \u00XX), so 8 KiB stays well inside MAX_FRAME_BYTES.
LOG_CHUNK_BYTES = 8192
ENV_FILENAME = "env.json"

_SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL", re.IGNORECASE)

_EVENT_FOR_STATE = {
    JobState.QUEUED: "JOB_QUEUED",
    JobState.RUNNING: "JOB_STARTED",
    JobState.SUCCEEDED: "JOB_SUCCEEDED",
    JobState.FAILED: "JOB_FAILED",
    JobState.CANCELLED: "JOB_CANCELLED",
    JobState.LOST: "JOB_LOST",
}
_EVENT_FOR_REASON = {
    EndReason.TIMEOUT: "JOB_TIMED_OUT",
    EndReason.PREEMPTED: "JOB_PREEMPTED",
}
_ACTIVE_STATES = [state.value for state in JobState if state not in TERMINAL_STATES]


class SupervisorStartupError(Exception):
    """Raised when the supervisor cannot start."""


class AlreadyRunning(SupervisorStartupError):
    """Raised when another supervisor already serves the socket."""


class RequestError(Exception):
    """A request the supervisor refuses, reported to the client as an ``error`` frame."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class _Watch:
    """A running job process the poller observes."""

    job_id: str
    pid: int
    process_started_at: str
    kill_at: float | None = None  # monotonic deadline for SIGKILL escalation
    deadline: float | None = None  # epoch seconds when the job's time limit runs out
    timed_out: bool = False
    scope_unit: str | None = None


def _deadline(job: dict[str, Any]) -> float | None:
    """When a running job's wall-clock limit expires, counted from its start."""
    walltime = (job.get("limits") or {}).get("walltime_seconds")
    if not walltime or not job.get("started_at"):
        return None
    return datetime.fromisoformat(job["started_at"]).timestamp() + float(walltime)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _seconds_since(timestamp: str) -> float:
    return max((datetime.now(timezone.utc) - datetime.fromisoformat(timestamp)).total_seconds(), 0.0)


class Supervisor:
    """Owns one user's jobs and serves the CLI over a Unix-domain socket."""

    def __init__(
        self,
        config: Config,
        *,
        broker: LocalBroker | LocalBackend | RemoteBackend,
        poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS,
        rotate_interval: float = DEFAULT_ROTATE_INTERVAL_SECONDS,
        db_busy_timeout_ms: int | None = None,
        scope_support: ScopeSupport | None = None,
        notification_providers: dict[str, Provider] | None = None,
        outbox_interval: float = 1.0,
        environ: dict[str, str] | None = None,
    ) -> None:
        self.config = config
        self.broker = LocalBackend(broker) if isinstance(broker, LocalBroker) else broker
        if scope_support is None:
            scope_support = (
                ScopeSupport(False, "disabled in the configuration (jobs.systemd_scopes = \"never\")")
                if config.jobs.systemd_scopes == "never"
                else detect_scope_support()
            )
        self.scopes = scope_support
        self.poll_interval = poll_interval
        self.rotate_interval = rotate_interval
        self._sampler = ProcessTreeSampler()
        self._granting_now: str | None = None
        self._providers: dict[str, Provider] = dict(notification_providers or {})
        self.outbox_interval = outbox_interval
        self._outbox: Outbox | None = None
        self._outbox_task: asyncio.Task | None = None
        self._next_sample = 0.0
        self._next_prune = 0.0
        self._db_options = {} if db_busy_timeout_ms is None else {"busy_timeout_ms": db_busy_timeout_ms}
        self._next_rotation = 0.0
        self._secrets = collect_secrets(config, environ)
        self._repo: Repository | None = None
        self._stack = contextlib.ExitStack()
        self._watches: dict[str, _Watch] = {}
        self._server: asyncio.base_events.Server | None = None
        self._poll_task: asyncio.Task | None = None
        self._client_tasks: set[asyncio.Task] = set()
        self._shutdown = asyncio.Event()
        self.broker.set_grant_callback(self._on_grant)
        self.broker.set_stop_callback(self._on_broker_stop)
        self.broker.set_replaced_callback(self._on_lease_replaced)
        self.broker.set_lost_callback(self._on_lease_lost)
        self.broker.set_sync_source(self._queued_requests)
        self.broker.set_denied_callback(self._on_lease_denied)

    # ------------------------------------------------------------------
    # lifecycle of the supervisor itself

    async def run(self, ready: Callable[[], None] | None = None) -> None:
        """Start, signal *ready*, serve until :meth:`request_shutdown`, then close."""
        try:
            await self.start()
            if ready is not None:
                ready()
            await self._shutdown.wait()
        finally:
            await self.close()

    async def start(self) -> None:
        self._prepare_state_dir()
        socket_path = self.config.socket_path()
        self._claim_socket(socket_path)
        self._repo = self._stack.enter_context(
            Repository.open(self.config.database_path(), **self._db_options)
        )
        self._repo.event_hook = self._on_event
        self._outbox = Outbox(
            self._repo.connection,
            events_table="events",
            providers=self._providers,
            max_attempts=self.config.notifications.max_attempts,
            secrets=self._secrets,
            backoff=Backoff(base=self.config.notifications.retry_base_seconds),
            on_dead=self._notification_dead,
        )
        self._outbox.recover()
        await self._recover()
        await self._listen(socket_path)
        await self.broker.start()
        if not self.scopes.available:
            log.warning("jobs will run without CPU and memory limits: %s", self.scopes.reason)
        self._poll_task = asyncio.create_task(self._poll_loop(), name="gpu-run-poller")
        if self._providers:
            self._outbox_task = asyncio.create_task(self._outbox_loop(), name="gpu-run-outbox")
        log.info("supervisor listening on %s", socket_path)

    def request_shutdown(self) -> None:
        self._shutdown.set()

    async def close(self) -> None:
        """Stop serving. Running jobs are left running (they are not our responsibility to kill)."""
        if self._server is not None:
            self._server.close()
            self._server = None
            with contextlib.suppress(OSError):
                self.config.socket_path().unlink()
        tasks = [task for task in (self._poll_task, self._outbox_task, *self._client_tasks) if task is not None]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._poll_task = None
        await self.broker.close()
        self._stack.close()
        self._repo = None

    @property
    def repo(self) -> Repository:
        if self._repo is None:
            raise RuntimeError("the supervisor is not running")
        return self._repo

    def _prepare_state_dir(self) -> None:
        state_dir = self.config.state_dir()
        state_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(state_dir, 0o700)
        self.config.jobs_dir().mkdir(mode=0o700, exist_ok=True)

    def _claim_socket(self, path: Path) -> None:
        """Refuse to start next to a live supervisor; remove a stale socket file."""
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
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
        raise AlreadyRunning(f"another gpu-run supervisor is already listening on {path}")

    async def _listen(self, path: Path) -> None:
        # Bind under a restrictive umask so the socket is never briefly
        # accessible to other users, then make the mode explicit.
        previous = os.umask(0o077)
        try:
            self._server = await asyncio.start_unix_server(
                self._handle_client, path=str(path), limit=MAX_FRAME_BYTES + 1
            )
        finally:
            os.umask(previous)
        os.chmod(path, 0o600)

    # ------------------------------------------------------------------
    # socket handling

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._client_tasks.add(task)
        try:
            while True:
                try:
                    line = await reader.readline()
                except ValueError:
                    await self._send_error(
                        writer, "frame_too_large", f"request exceeds {MAX_FRAME_BYTES} bytes"
                    )
                    return
                if not line:
                    return
                try:
                    message = decode(line)
                except ProtocolError as exc:
                    await self._send_error(writer, "protocol", str(exc))
                    return
                await self._answer(message, writer)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            if task is not None:
                self._client_tasks.discard(task)
            writer.close()

    async def _answer(self, message: Message, writer: asyncio.StreamWriter) -> None:
        try:
            if message.type == "logs":
                await self._stream_logs(message.payload, writer)
                return
            handler = self._handlers()[message.type]
            result = handler(message.payload)
            if inspect.isawaitable(result):
                result = await result
            msg_type, payload = result
        except RequestError as exc:
            await self._send_error(writer, exc.code, exc.message)
            return
        except sqlite3.Error as exc:
            log.error("storage error while handling %s: %s", message.type, exc)
            await self._send_error(writer, "storage", self._redact(f"storage error: {exc}"))
            return
        except Exception as exc:  # never let one request take the supervisor down
            log.exception("unexpected error while handling %s", message.type)
            await self._send_error(writer, "internal", self._redact(f"internal error: {exc}"))
            return
        await self._send(writer, msg_type, payload)

    def _handlers(self) -> dict[str, Callable[[Any], tuple[str, dict[str, Any]]]]:
        return {
            "ping": lambda _p: ("pong", {"pid": os.getpid()}),
            "submit": self._submit,
            "list": self._list,
            "status": self._status,
            "stop": lambda p: self._stop(p, kill=False),
            "kill": lambda p: self._stop(p, kill=True),
            "retry": self._retry,
            "metrics": self._metrics,
        }

    async def _send(self, writer: asyncio.StreamWriter, msg_type: str, payload: dict[str, Any]) -> None:
        writer.write(encode(msg_type, payload, registry=SUPERVISOR_RESPONSES))
        await writer.drain()

    async def _send_error(self, writer: asyncio.StreamWriter, code: str, message: str) -> None:
        with contextlib.suppress(ConnectionError):
            await self._send(writer, "error", {"code": code, "message": message})

    def _redact(self, text: str) -> str:
        return redact(text, self._secrets)

    def _on_event(self, event_type: str, payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """Validate and redact an event as it is written; return the providers to notify."""
        events.check(event_type, payload)
        return events.redact_payload(payload, self._secrets), self._providers_for(event_type, payload)

    def _providers_for(self, event_type: str, payload: dict[str, Any]) -> list[str]:
        if not self._providers or event_type == "NOTIFICATION_FAILED":
            return []
        if event_type not in self.config.notifications.enabled_events:
            return []
        if event_type == "JOB_STARTED" and not payload.get("waited"):
            return []  # only news when the job had to wait for its GPUs
        return sorted(self._providers)

    async def _outbox_loop(self) -> None:
        while True:
            try:
                await self._outbox.drain_once()
            except Exception:
                log.exception("error while sending notifications")
            await asyncio.sleep(self.outbox_interval)

    def _notification_dead(self, delivery: dict[str, Any], error: str) -> None:
        row = self.repo.connection.execute("SELECT job_id FROM events WHERE id = ?", (delivery["event_id"],)).fetchone()
        self.repo.insert_event(
            row[0] if row else None,
            "NOTIFICATION_FAILED",
            dedupe_key=events.dedupe_key("NOTIFICATION_FAILED", delivery["id"]),
            payload={"provider": delivery["provider"], "event_type": delivery["event_type"], "error": error},
        )

    # ------------------------------------------------------------------
    # request handlers

    async def _cpu_job_limits(self, walltime: float | None) -> dict[str, Any]:
        """The policy's limits for a CPU-only job (just the walltime if the broker is unreachable)."""
        try:
            limits = await self.broker.job_limits(walltime)
        except LeaseDenied as exc:
            raise RequestError("request_denied", str(exc)) from exc
        if limits is None:
            return {"walltime_seconds": walltime} if walltime else {}
        return limits

    async def _submit(self, p: Any) -> tuple[str, dict[str, Any]]:
        self._validate_command(p.argv, p.uses_shell)
        if p.gpus > 0:
            await self._check_gpus(p.gpus, p.gpu_ids)
            limits = {"walltime_seconds": p.walltime_seconds} if p.walltime_seconds else {}
        else:
            limits = await self._cpu_job_limits(p.walltime_seconds)
        allowlist = [*self.config.jobs.env_allowlist, *p.env_allowlist]
        job_id = self._create_job(
            name=p.name,
            argv=p.argv,
            uses_shell=p.uses_shell,
            cwd=p.cwd,
            gpus=p.gpus,
            gpu_ids=p.gpu_ids,
            limits=limits,
            env_allowlist=p.env_allowlist,
            env=filter_environment(p.env, allowlist),
            parent_job_id=None,
        )
        await self._enqueue_new(job_id)
        return "job", {"job": self._view(self.repo.get_job(job_id))}

    async def _retry(self, p: Any) -> tuple[str, dict[str, Any]]:
        original = self._resolve(p.job_id)
        if not is_terminal(original["state"]):
            raise RequestError(
                "invalid_state",
                f"job {original['id']} is still {original['state']}; "
                "stop it or wait for it to finish before retrying",
            )
        gpus = original["gpus_requested"]
        if gpus > 0:
            await self._check_gpus(gpus, original["gpu_ids_requested"])
        env_allowlist = original["env_allowlist"] or []
        allowlist = [*self.config.jobs.env_allowlist, *env_allowlist]
        requested = original["limits"] or {}
        walltime = requested.get("walltime_seconds")
        if gpus > 0:
            limits = {"walltime_seconds": walltime} if walltime else {}
        else:
            limits = await self._cpu_job_limits(walltime)
        job_id = self._create_job(
            name=original["name"],
            argv=original["argv"],
            uses_shell=original["uses_shell"],
            cwd=original["cwd"],
            gpus=gpus,
            gpu_ids=original["gpu_ids_requested"],
            limits=limits,
            env_allowlist=env_allowlist,
            env=filter_environment(p.env, allowlist),
            parent_job_id=original["id"],
        )
        await self._enqueue_new(job_id)
        return "job", {"job": self._view(self.repo.get_job(job_id))}

    def _list(self, p: Any) -> tuple[str, dict[str, Any]]:
        jobs = self.repo.list_jobs(states=_ACTIVE_STATES if p.active_only else None)
        return "jobs", {"jobs": [self._view(job) for job in jobs]}

    def _status(self, p: Any) -> tuple[str, dict[str, Any]]:
        return "job", {"job": self._view(self._resolve(p.job_id))}

    def _stop(self, p: Any, *, kill: bool) -> tuple[str, dict[str, Any]]:
        job = self._resolve(p.job_id)
        state = JobState(job["state"])
        if state in TERMINAL_STATES:
            raise RequestError("invalid_state", f"job {job['id']} already finished ({state.value})")
        requested = getattr(p, "grace_period", None)  # kill requests carry no grace period
        grace = requested if requested is not None else self.config.jobs.stop_grace_seconds
        reason = EndReason.USER_KILL if kill else EndReason.USER_STOP
        self._stop_job(job, reason, grace=grace, kill=kill)
        return "job", {"job": self._view(self.repo.get_job(job["id"]))}

    def _stop_job(self, job: dict[str, Any], reason: EndReason, *, grace: float, kill: bool) -> None:
        """Cancel a waiting job, or signal a running one (SIGTERM, then SIGKILL after *grace*)."""
        job_id = job["id"]
        state = JobState(job["state"])
        if state in (JobState.SUBMITTED, JobState.QUEUED):
            self.broker.cancel(job_id)
            self._end(job_id, reason=reason, exit_code=None, term_signal=None)
            return
        watch = self._watches.get(job_id)
        if watch is None:
            raise RequestError("internal", f"job {job_id} is {state.value} but not being observed")
        # A kill upgrades an earlier stop; a repeated stop keeps the first reason.
        if kill or job["end_reason"] is None:
            self.repo.update_job(job_id, end_reason=reason.value)
        if kill:
            self._kill_now(watch)
            watch.kill_at = None
        else:
            signal_process_group(watch.pid, signal.SIGTERM)
            deadline = time.monotonic() + grace
            watch.kill_at = deadline if watch.kill_at is None else min(watch.kill_at, deadline)

    # ------------------------------------------------------------------
    # job creation and start

    def _validate_command(self, argv: list[str], uses_shell: bool) -> None:
        if not argv:
            raise RequestError("invalid_request", "nothing to run: the command is empty")
        if uses_shell and len(argv) != 1:
            raise RequestError(
                "invalid_request", "--shell takes the whole command as one quoted string"
            )

    async def _check_gpus(self, gpus: int, gpu_ids: list[int] | None) -> None:
        try:
            await self.broker.check(gpus, gpu_ids)
        except LeaseDenied as exc:
            raise RequestError("request_denied", str(exc)) from exc

    def _create_job(
        self,
        *,
        name: str,
        argv: list[str],
        uses_shell: bool,
        cwd: str | None,
        gpus: int,
        gpu_ids: list[int] | None,
        limits: dict[str, Any],
        env_allowlist: list[str],
        env: dict[str, str],
        parent_job_id: str | None,
    ) -> str:
        job_id = new_id()
        job_dir = self.config.jobs_dir() / job_id
        job_dir.mkdir(mode=0o700, parents=True)
        try:
            _write_private_json(job_dir / ENV_FILENAME, env)
            self._create_job_record(
                job_id,
                job_dir,
                name=name,
                argv=argv,
                uses_shell=uses_shell,
                cwd=cwd,
                gpus=gpus,
                gpu_ids=gpu_ids,
                limits=limits,
                env_allowlist=env_allowlist,
                env=env,
                parent_job_id=parent_job_id,
            )
        except BaseException:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        return job_id

    def _create_job_record(
        self,
        job_id: str,
        job_dir: Path,
        *,
        name: str,
        argv: list[str],
        uses_shell: bool,
        cwd: str | None,
        gpus: int,
        gpu_ids: list[int] | None,
        limits: dict[str, Any],
        env_allowlist: list[str],
        env: dict[str, str],
        parent_job_id: str | None,
    ) -> None:
        self.repo.create_job(
            {
                "id": job_id,
                "name": name,
                "argv": list(argv),
                "uses_shell": uses_shell,
                "state": JobState.SUBMITTED.value,
                "cwd": cwd,
                "env_redacted": self._redacted_env(env),
                "stdout_path": str(job_dir / "stdout.log"),
                "stderr_path": str(job_dir / "stderr.log"),
                "parent_job_id": parent_job_id,
                "gpus_requested": gpus,
                "gpu_ids_requested": gpu_ids,
                "limits": limits,
                "env_allowlist": list(env_allowlist),
            }
        )

    async def _enqueue_new(self, job_id: str) -> None:
        """Enqueue a just-created job; if that fails before any state change, undo the submit.

        The client is told the request failed, so a job that never left
        SUBMITTED must not linger (it would otherwise start on the next
        restart). Once a transition has committed the job is real and stays.
        """
        try:
            await self._enqueue(job_id)
        except Exception:
            try:
                if self.repo.delete_unstarted_job(job_id):
                    shutil.rmtree(self.config.jobs_dir() / job_id, ignore_errors=True)
            except sqlite3.Error:
                log.warning("could not undo failed submit of job %s; recovery will pick it up", job_id)
            raise

    def _redacted_env(self, env: dict[str, str]) -> dict[str, str]:
        """Environment metadata safe to store: secret-looking names and known secrets masked."""
        return {
            name: "[redacted]" if _SECRET_NAME.search(name) else self._redact(value)
            for name, value in env.items()
        }

    async def _enqueue(self, job_id: str) -> None:
        """Start a CPU-only job now, or queue a GPU job for a lease."""
        job = self.repo.get_job(job_id)
        if job["gpus_requested"] == 0:
            self._start(job_id, lease=None)
            return
        self._transition(
            job_id,
            JobState.QUEUED,
            updates={"queued_at": _utc_now()},
            reason={"gpus": job["gpus_requested"]},
        )
        try:
            # A grant that fits right away arrives through _on_grant before this returns.
            self._granting_now = job_id
            try:
                await self.broker.request(job_id, **self._request_spec(job))
            finally:
                self._granting_now = None
        except LeaseDenied as exc:
            self._end(
                job_id,
                reason=EndReason.REQUEST_DENIED,
                exit_code=None,
                term_signal=None,
                message=str(exc),
            )

    def _on_grant(self, lease: Lease) -> None:
        try:
            self._start(lease.job_id, lease=lease)
        except Exception:
            log.exception("failed to start job %s after its lease was granted", lease.job_id)
            job = self._safe_get(lease.job_id)
            if job is not None and job["state"] in (JobState.STARTING, JobState.RUNNING):
                return  # it did start; the poller or recovery owns it from here
            self.broker.release(lease.lease_id)
            if job is None or job["state"] == JobState.QUEUED:
                # Still queued, but its request was consumed by the grant: ask again
                # shortly rather than leaving it queued forever.
                self._retry_request_later(lease.job_id)

    def _safe_get(self, job_id: str) -> dict[str, Any] | None:
        try:
            return self.repo.get_job(job_id)
        except sqlite3.Error:
            return None

    def _retry_request_later(self, job_id: str) -> None:
        loop = asyncio.get_running_loop()
        loop.call_later(GRANT_RETRY_SECONDS, lambda: loop.create_task(self._retry_request(job_id)))

    async def _retry_request(self, job_id: str) -> None:
        if self._repo is None:
            return
        try:
            job = self.repo.get_job(job_id)
            if job is not None and job["state"] == JobState.QUEUED and self.broker.queue_position(job_id) is None:
                await self._requeue(job)
        except Exception:
            log.exception("could not re-request a lease for job %s", job_id)
            self._retry_request_later(job_id)

    def _request_spec(self, job: dict[str, Any]) -> dict[str, Any]:
        limits = job["limits"] or {}
        spec = {
            "job_name": job["name"],
            "gpus": job["gpus_requested"],
            "gpu_ids": job["gpu_ids_requested"],
            "walltime_seconds": limits.get("walltime_seconds"),
        }
        parent = self.repo.get_job(job["parent_job_id"]) if job["parent_job_id"] else None
        if parent is not None and parent["end_reason"] == EndReason.PREEMPTED:
            spec["preempted_from"] = parent["id"]
        return spec

    async def _requeue_preempted(self, original: dict[str, Any], env: dict[str, str]) -> None:
        """Queue a linked copy of a preempted job, with the environment it had."""
        try:
            requested = original["limits"] or {}
            job_id = self._create_job(
                name=original["name"],
                argv=original["argv"],
                uses_shell=original["uses_shell"],
                cwd=original["cwd"],
                gpus=original["gpus_requested"],
                gpu_ids=original["gpu_ids_requested"],
                limits={key: requested[key] for key in ("walltime_seconds",) if key in requested},
                env_allowlist=original["env_allowlist"] or [],
                env=env,
                parent_job_id=original["id"],
            )
            await self._enqueue_new(job_id)
            log.info("queued job %s as the copy of preempted job %s", job_id, original["id"])
        except Exception:
            log.exception("could not queue a copy of preempted job %s", original["id"])

    def _queued_requests(self) -> list[dict[str, Any]]:
        """Lease requests for every queued job, in queue order (re-sent after a broker reconnect)."""
        if self._repo is None:
            return []
        queued = self.repo.list_jobs(states=[JobState.QUEUED.value])
        queued.sort(key=lambda job: (job["queued_at"] or job["submitted_at"], job["id"]))
        return [{"job_id": job["id"], **self._request_spec(job)} for job in queued]

    def _on_broker_stop(self, job_id: str, reason: str) -> None:
        """The broker asked us to stop a job (admin kill, preemption, or a policy violation)."""
        try:
            job = self.repo.get_job(job_id)
            if job is None or is_terminal(job["state"]):
                return
            self._stop_job(job, EndReason(reason), grace=self.config.jobs.stop_grace_seconds, kill=False)
            log.info("stopping job %s at the broker's request (%s)", job_id, reason)
        except Exception:
            log.exception("could not stop job %s for the broker", job_id)

    def _on_lease_replaced(self, lease: Lease) -> None:
        """The broker re-granted a running job's GPUs under a new lease id."""
        with contextlib.suppress(Exception):
            self.repo.update_job(lease.job_id, lease_id=lease.lease_id, gpu_uuids=list(lease.gpu_uuids))

    def _on_lease_denied(self, job_id: str, reason: str) -> None:
        """The broker refused a queued job (for example, after a policy change)."""
        try:
            job = self.repo.get_job(job_id)
            if job is not None and job["state"] == JobState.QUEUED:
                self._end(job_id, reason=EndReason.REQUEST_DENIED, exit_code=None, term_signal=None, message=reason)
                log.info("job %s was denied by the broker: %s", job_id, reason)
        except Exception:
            log.exception("could not record the denial of job %s", job_id)

    def _on_lease_lost(self, job_id: str, reason: str) -> None:
        log.error("job %s keeps running, but its GPU lease was lost: %s", job_id, reason)
        with contextlib.suppress(Exception):
            self.repo.update_job(job_id, lease_id=None)

    def _start(self, job_id: str, *, lease: Lease | None) -> None:
        job = self.repo.get_job(job_id)
        if job is None or job["state"] not in (JobState.SUBMITTED, JobState.QUEUED):
            # Cancelled (or gone) while the grant was in flight. Never release
            # the lease a running job already holds: a repeated grant for it
            # must not free GPUs that are in use.
            if lease is not None and (job is None or job["lease_id"] != lease.lease_id):
                self.broker.release(lease.lease_id)
            return

        updates: dict[str, Any] = {}
        if lease is not None:
            updates = {
                "lease_id": lease.lease_id,
                "gpu_uuids": list(lease.gpu_uuids),
                "limits": {**(job["limits"] or {}), **lease.limits},
            }
        self._transition(job_id, JobState.STARTING, updates=updates)

        job_dir = self.config.jobs_dir() / job_id
        env = job_environment(
            self._load_env(job_id),
            job_id=job_id,
            gpu_uuids=lease.gpu_uuids if lease is not None else None,
            lease_id=lease.lease_id if lease is not None else None,
        )
        argv = wrapper_command(
            job["argv"], result_path=job_dir / RESULT_FILENAME, uses_shell=job["uses_shell"]
        )
        limits = self.repo.get_job(job_id)["limits"] or {}
        scope_unit = None
        if self.scopes.available:
            scope_unit = scope_unit_name(job_id)
            argv = scope_command(self.scopes, job_id, argv, limits)
        try:
            process = spawn_job(
                argv,
                stdout_path=job["stdout_path"],
                stderr_path=job["stderr_path"],
                cwd=job["cwd"],
                env=env,
            )
        except ProcessError as exc:
            self._end(
                job_id,
                reason=EndReason.SPAWN_ERROR,
                exit_code=None,
                term_signal=None,
                message=str(exc),
            )
            return

        self._transition(
            job_id,
            JobState.RUNNING,
            updates={
                "pid": process.pid,
                "process_started_at": process.process_started_at,
                "boot_id": process.boot_id,
                "started_at": _utc_now(),
                "scope_unit": scope_unit,
            },
            event_payload={
                # A job "waited" if its lease was not granted during its own submit.
                "waited": job_id != self._granting_now and job["queued_at"] is not None,
                **({"waited_seconds": _seconds_since(job["queued_at"])} if job["queued_at"] else {}),
            },
        )
        self._watches[job_id] = _Watch(
            job_id,
            process.pid,
            process.process_started_at,
            deadline=_deadline(self.repo.get_job(job_id)),
            scope_unit=scope_unit,
        )
        unenforced = [key for key in ("max_memory_bytes", "max_cpus") if limits.get(key)]
        if scope_unit is None and unenforced:
            with contextlib.suppress(Exception):
                self.repo.insert_event(
                    job_id,
                    "LIMITS_NOT_ENFORCED",
                    dedupe_key=events.dedupe_key("LIMITS_NOT_ENFORCED", job_id),
                    payload={"job_id": job_id, "name": job["name"], "limits": unenforced,
                             "reason": self.scopes.reason},
                )

    def _load_env(self, job_id: str) -> dict[str, str]:
        path = self.config.jobs_dir() / job_id / ENV_FILENAME
        try:
            with path.open(encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError):
            log.warning("job %s has no readable environment file; starting with an empty environment", job_id)
            return {}
        return {str(k): str(v) for k, v in data.items()}

    # ------------------------------------------------------------------
    # recovery after a restart (spec section 8)

    async def _recover(self) -> None:
        """Reconcile every non-terminal job left by a previous supervisor."""
        boot_id = read_boot_id()
        requeue: list[dict[str, Any]] = []
        for job in self.repo.list_jobs(states=_ACTIVE_STATES):
            job_id = job["id"]
            result_path = self.config.jobs_dir() / job_id / RESULT_FILENAME
            decision = recovery.plan(
                job,
                boot_id=boot_id,
                result_exists=result_path.exists(),
                process_matches=_process_matches,
                find_wrapper=lambda path=result_path: recovery.find_wrapper(path),
            )
            log.info("recovering job %s (%s): %s", job_id, job["state"], decision.action.value)
            try:
                self._apply_recovery(job, decision, requeue)
            except Exception:
                log.exception("could not recover job %s", job_id)

        # Re-request leases in the original queue order, after every resumed
        # job has reclaimed its GPUs, so nothing is granted twice.
        requeue.sort(key=lambda job: (job["queued_at"] or job["submitted_at"], job["id"]))
        for job in requeue:
            try:
                await self._requeue(job)
            except Exception:
                log.exception("could not requeue job %s", job["id"])

    def _apply_recovery(
        self,
        job: dict[str, Any],
        decision: recovery.Decision,
        requeue: list[dict[str, Any]],
    ) -> None:
        job_id = job["id"]
        action = decision.action
        if action is recovery.Action.START:
            self._start(job_id, lease=None)
        elif action is recovery.Action.REQUEUE:
            requeue.append(job)
        elif action is recovery.Action.ADOPT:
            self._transition(
                job_id,
                JobState.RUNNING,
                updates={
                    "pid": decision.pid,
                    "process_started_at": decision.process_started_at,
                    "boot_id": read_boot_id(),
                    "started_at": decision.process_started_at,
                },
                reason={"recovered": "adopted a job process that was started but not recorded"},
            )
            self._resume(self.repo.get_job(job_id))
        elif action is recovery.Action.RESUME:
            self._resume(job)
        elif action is recovery.Action.FINALIZE:
            if job["state"] == JobState.STARTING:
                # It did run: record that before its outcome.
                self._transition(
                    job_id,
                    JobState.RUNNING,
                    reason={"recovered": "found an exit result for a job that was starting"},
                )
            self._finalize(job_id, lost_message=decision.message)
        elif action is recovery.Action.LOST:
            self._end(
                job_id,
                reason=EndReason.LOST,
                exit_code=None,
                term_signal=None,
                message=decision.message,
            )

    def _resume(self, job: dict[str, Any]) -> None:
        """Observe a job that survived the restart, reclaiming its GPUs."""
        job_id = job["id"]
        if job["lease_id"]:
            self.broker.reclaim(
                job_id, lease_id=job["lease_id"], gpu_uuids=job["gpu_uuids"] or []
            )
        watch = _Watch(
            job_id, job["pid"], job["process_started_at"], deadline=_deadline(job), scope_unit=job["scope_unit"]
        )
        self._watches[job_id] = watch
        reason = EndReason(job["end_reason"]) if job["end_reason"] else None
        if reason in CANCELLATION_REASONS:
            # A stop was requested before the restart; its escalation timer was
            # lost with the old supervisor, so carry the stop out again.
            if reason is EndReason.USER_KILL:
                signal_process_group(watch.pid, signal.SIGKILL)
            else:
                signal_process_group(watch.pid, signal.SIGTERM)
                watch.kill_at = time.monotonic() + self.config.jobs.stop_grace_seconds

    async def _requeue(self, job: dict[str, Any]) -> None:
        job_id = job["id"]
        if job["state"] == JobState.SUBMITTED:
            await self._enqueue(job_id)
            return
        try:
            await self.broker.request(job_id, **self._request_spec(job))
        except LeaseDenied as exc:
            self._end(
                job_id,
                reason=EndReason.REQUEST_DENIED,
                exit_code=None,
                term_signal=None,
                message=str(exc),
            )

    # ------------------------------------------------------------------
    # observing and ending jobs

    async def _poll_loop(self) -> None:
        while True:
            try:
                self._check_watches()
            except Exception:
                log.exception("error while checking job processes")
            if time.monotonic() >= self._next_sample:
                self._next_sample = time.monotonic() + self.config.monitor.interval_seconds
                self._sample_jobs()
            if time.monotonic() >= self._next_prune:
                self._next_prune = time.monotonic() + 3600
                self._prune_metrics()
            if time.monotonic() >= self._next_rotation:
                self._next_rotation = time.monotonic() + self.rotate_interval
                try:
                    self._rotate_logs()
                except Exception:
                    log.exception("error while rotating job logs")
            await asyncio.sleep(self.poll_interval)

    def _sample_jobs(self) -> None:
        """Record each running job's process-tree CPU and memory. Failures never touch the job."""
        now = _utc_now()
        for watch in list(self._watches.values()):
            try:
                sample = self._sampler.sample(watch.pid)
                if sample is not None:
                    self.repo.add_metric_sample(
                        watch.job_id,
                        sampled_at=now,
                        cpu_percent=sample.cpu_percent,
                        rss_bytes=sample.rss_bytes,
                        processes=sample.processes,
                    )
            except Exception as exc:
                log.warning("could not sample job %s: %s", watch.job_id, exc)

    def _prune_metrics(self) -> None:
        cutoff = datetime.fromtimestamp(time.time() - self.config.monitor.retention_days * 86400, tz=timezone.utc)
        try:
            removed = self.repo.prune_metric_samples(cutoff.isoformat())
            if removed:
                log.info("pruned %d metric sample(s) older than %d days", removed, self.config.monitor.retention_days)
        except sqlite3.Error as exc:
            log.warning("could not prune metric samples: %s", exc)

    def _metrics(self, p: Any) -> tuple[str, dict[str, Any]]:
        job = self._resolve(p.job_id)
        return "metrics", {"job": self._view(job), "samples": self.repo.metric_samples(job["id"], limit=p.limit)}

    def _rotate_logs(self) -> None:
        """Rotate the logs of running jobs that grew past the configured size."""
        limits = self.config.logs
        for job_id in list(self._watches):
            job_dir = self.config.jobs_dir() / job_id
            for name in ("stdout.log", "stderr.log"):
                try:
                    rotate_if_needed(
                        job_dir / name,
                        max_bytes=limits.max_bytes,
                        backup_count=limits.backup_count,
                    )
                except OSError as exc:
                    log.warning("could not rotate %s for job %s: %s", name, job_id, exc)

    def _check_watches(self) -> None:
        now = time.monotonic()
        for watch in list(self._watches.values()):
            if _process_matches(watch.pid, watch.process_started_at):
                if watch.deadline is not None and not watch.timed_out and time.time() >= watch.deadline:
                    self._time_out(watch)
                if watch.kill_at is not None and now >= watch.kill_at:
                    self._kill_now(watch)
                    watch.kill_at = None
                continue
            # The wrapper (the group leader) has exited. Anything left in its
            # process group would keep holding the job's GPUs after the lease
            # is released, so remove it. Do this before reaping: an unreaped
            # leader keeps the group id from being reused.
            self._kill_now(watch)
            _reap(watch.pid)
            self._finalize(watch.job_id)

    def _kill_now(self, watch: _Watch) -> None:
        """SIGKILL the job's process group and, if it has one, everything in its scope.

        The scope also reaches children that left the process group with setsid.
        """
        signal_process_group(watch.pid, signal.SIGKILL)
        if watch.scope_unit:
            kill_scope(self.scopes, watch.scope_unit, signal.SIGKILL)

    def _time_out(self, watch: _Watch) -> None:
        """Stop a job whose wall-clock limit ran out: SIGTERM now, SIGKILL after the grace period."""
        watch.timed_out = True
        job = self.repo.get_job(watch.job_id)
        if job["end_reason"] is None:  # an earlier stop request keeps its own reason
            self.repo.update_job(watch.job_id, end_reason=EndReason.TIMEOUT.value)
        log.info("job %s reached its time limit; stopping it", watch.job_id)
        signal_process_group(watch.pid, signal.SIGTERM)
        deadline = time.monotonic() + self.config.jobs.stop_grace_seconds
        watch.kill_at = deadline if watch.kill_at is None else min(watch.kill_at, deadline)

    def _finalize(self, job_id: str, *, lost_message: str | None = None) -> None:
        """Resolve a job whose process has exited, from its durable exit result."""
        job = self.repo.get_job(job_id)
        result = _read_result(self.config.jobs_dir() / job_id / RESULT_FILENAME)
        stored = EndReason(job["end_reason"]) if job["end_reason"] else None
        message = None
        if result is not None and result.get("spawn_error"):
            reason = EndReason.SPAWN_ERROR
            message = result["spawn_error"]
        elif result is not None and result.get("oom_kill") and stored not in CANCELLATION_REASONS:
            reason = EndReason.POLICY_VIOLATION
            limit = (job["limits"] or {}).get("max_memory_bytes")
            message = "the job exceeded its memory limit" + (f" of {limit / 2**30:.1f} GiB" if limit else "") + \
                " and the kernel killed it"
        elif stored is not None:
            reason = stored
        else:
            reason = EndReason.EXIT
        exit_code = result.get("exit_code") if result else None
        term_signal = result.get("term_signal") if result else None

        if result is None and reason not in CANCELLATION_REASONS | FAILURE_REASONS:
            reason = EndReason.LOST
            message = lost_message or "the job's wrapper exited without recording an exit result"
        self._end(
            job_id,
            reason=reason,
            exit_code=exit_code,
            term_signal=term_signal,
            message=message,
        )

    def _end(
        self,
        job_id: str,
        *,
        reason: EndReason,
        exit_code: int | None,
        term_signal: int | None,
        message: str | None = None,
    ) -> None:
        """Record a job's terminal state, then free its lease (which may start the next job)."""
        job = self.repo.get_job(job_id)
        state = terminal_state_for(reason, exit_code=exit_code, term_signal=term_signal)
        self._transition(
            job_id,
            state,
            updates={
                "finished_at": _utc_now(),
                "exit_code": exit_code,
                "term_signal": term_signal,
                "end_reason": reason.value,
            },
            reason={"end_reason": reason.value, **({"message": message} if message else {})},
            event=_EVENT_FOR_REASON.get(reason),
            event_payload={
                **({"message": message} if message else {}),
                **({"runtime_seconds": _seconds_since(job["started_at"])} if job["started_at"] else {}),
            },
        )
        watch = self._watches.pop(job_id, None)
        if watch is not None:
            self._sampler.forget(watch.pid)
        if reason is EndReason.PREEMPTED and job["gpus_requested"] > 0:
            env = self._load_env(job_id)
            asyncio.get_running_loop().create_task(self._requeue_preempted(self.repo.get_job(job_id), env))
        with contextlib.suppress(OSError):
            (self.config.jobs_dir() / job_id / ENV_FILENAME).unlink()
        if job["lease_id"]:
            self.broker.release(job["lease_id"])

    def _transition(
        self,
        job_id: str,
        to_state: JobState,
        *,
        updates: dict[str, Any] | None = None,
        reason: dict[str, Any] | None = None,
        event: str | None = None,
        event_payload: dict[str, Any] | None = None,
    ) -> None:
        """Validate and record one transition with its event, atomically."""
        job = self.repo.get_job(job_id)
        validate_transition(job["state"], to_state)
        event_type = event or _EVENT_FOR_STATE.get(to_state)
        event_record = None
        if event_type is not None:
            payload: dict[str, Any] = {
                "job_id": job_id,
                "name": job["name"],
                "state": to_state.value,
                "server": self.config.server.name,
                "gpus": job["gpus_requested"],
            }
            for key in ("exit_code", "term_signal", "end_reason", "gpu_uuids"):
                if updates and updates.get(key) is not None:
                    payload[key] = updates[key]
            payload.update(event_payload or {})
            event_record = {
                "type": event_type,
                "dedupe_key": events.dedupe_key(event_type, job_id),
                "payload": payload,
            }
        self.repo.transition(
            job_id,
            to_state.value,
            reason=reason,
            updates=updates,
            event=event_record,
        )

    # ------------------------------------------------------------------
    # views and lookup

    def _resolve(self, ref: str) -> dict[str, Any]:
        job = self.repo.get_job(ref)
        if job is not None:
            return job
        matches = self.repo.find_jobs_by_prefix(ref)
        if not matches:
            raise RequestError("not_found", f"no job matches {ref!r}")
        if len(matches) > 1:
            shown = ", ".join(match["id"] for match in matches[:5])
            raise RequestError(
                "ambiguous",
                f"{ref!r} matches {len(matches)} jobs ({shown}); type more of the id",
            )
        return matches[0]

    def _view(self, job: dict[str, Any]) -> dict[str, Any]:
        fields = {key: job.get(key) for key in JobView.model_fields if key in job}
        fields["limits"] = job.get("limits") or {}
        if job["state"] == JobState.QUEUED:
            fields["queue_position"] = self.broker.queue_position(job["id"])
            if fields["queue_position"] is None and not self.broker.connected:
                fields["waiting_reason"] = "waiting for the GPU broker to become reachable"
        return JobView(**fields).model_dump(mode="json")

    # ------------------------------------------------------------------
    # logs

    async def _stream_logs(self, p: Any, writer: asyncio.StreamWriter) -> None:
        job = self._resolve(p.job_id)
        job_id = job["id"]
        names = ["stdout", "stderr"] if p.stream == "both" else [p.stream]
        readers = {name: _LogReader(Path(job[f"{name}_path"]), p.tail_lines) for name in names}

        for name, reader in readers.items():
            for chunk in reader.read_new():
                await self._send(writer, "log_chunk", {"stream": name, "data": chunk})

        if p.follow:
            while True:
                # Read the state before the files: once the job is terminal,
                # its output is complete, so one more empty pass means done.
                finished = is_terminal(self.repo.get_job(job_id)["state"])
                sent = False
                for name, reader in readers.items():
                    for chunk in reader.read_new():
                        await self._send(writer, "log_chunk", {"stream": name, "data": chunk})
                        sent = True
                if finished and not sent:
                    break
                await asyncio.sleep(FOLLOW_INTERVAL_SECONDS)

        await self._send(writer, "log_end", {"state": self.repo.get_job(job_id)["state"]})


class _LogReader:
    """Incrementally reads one log file, surviving copy-and-truncate rotation."""

    def __init__(self, path: Path, tail_lines: int | None) -> None:
        self.path = path
        self.offset = _tail_offset(path, tail_lines) if tail_lines is not None else 0
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def read_new(self) -> Iterator[str]:
        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            return
        if size < self.offset:
            # The file was truncated by rotation; continue from its new start.
            self.offset = 0
            self._decoder.reset()
        with self.path.open("rb") as fh:
            fh.seek(self.offset)
            while True:
                data = fh.read(LOG_CHUNK_BYTES)
                if not data:
                    return
                self.offset += len(data)
                text = self._decoder.decode(data)
                if text:
                    yield text


def _tail_offset(path: Path, lines: int) -> int:
    """Byte offset where the last *lines* lines of *path* begin."""
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return 0
    if lines == 0:
        return size
    with path.open("rb") as fh:
        # A trailing newline ends the last line; it does not start a new one.
        fh.seek(max(size - 1, 0))
        needed = lines + 1 if fh.read(1) == b"\n" else lines
        position = size
        found = 0
        while position > 0:
            step = min(LOG_CHUNK_BYTES, position)
            position -= step
            fh.seek(position)
            block = fh.read(step)
            for index in range(len(block) - 1, -1, -1):
                if block[index] == 0x0A:
                    found += 1
                    if found == needed:
                        return position + index + 1
    return 0


def _write_private_json(path: Path, data: dict[str, Any]) -> None:
    """Write JSON readable only by the owner."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh, sort_keys=True)


def _read_result(path: Path) -> dict[str, Any] | None:
    try:
        return read_exit_result(path)
    except (OSError, json.JSONDecodeError):
        return None


def _process_matches(pid: int, process_started_at: str | None) -> bool:
    """True if *pid* is alive, not a zombie, and is the process we started.

    Comparing the start time guards against PID reuse: a recycled PID belongs
    to a process with a different creation time.
    """
    try:
        process = psutil.Process(pid)
        if process.status() in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD):
            return False
        created = process.create_time()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False
    if process_started_at is None:
        return True
    try:
        expected = datetime.fromisoformat(process_started_at).timestamp()
    except ValueError:
        return False
    return abs(created - expected) < 1.0


def _reap(pid: int) -> None:
    """Collect a child's exit status so it does not linger as a zombie."""
    with contextlib.suppress(ChildProcessError, OSError):
        os.waitpid(pid, os.WNOHANG)


def main(argv: list[str] | None = None) -> int:
    """Run the GPU job runner supervisor in the foreground."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    try:
        config = load_config(os.environ.get("GPU_RUN_CONFIG"))
    except ConfigError as exc:
        log.error("%s", exc)
        return 2
    return run_foreground(config)


def run_foreground(config: Config) -> int:
    """Serve until SIGTERM or SIGINT."""
    if config.server.broker == "local":
        gpus = discover_gpus()
        log.info("local mode: allocating %d NVIDIA GPU(s) in-process, for this user only", len(gpus))
        backend: LocalBackend | RemoteBackend = LocalBackend(LocalBroker(gpus))
    else:
        log.info("using the system GPU broker at %s", config.server.broker_socket)
        backend = RemoteBackend(config.server.broker_socket)
    from gpu_run.notifications.telegram import telegram_from_env

    from gpu_run.logsafety import protect_logs

    protect_logs(collect_secrets(config))
    telegram = config.notifications.telegram
    provider, problem = telegram_from_env(
        telegram.enabled, telegram.token_env, telegram.chat_id_env, os.environ, api_url=telegram.api_url
    )
    if problem:
        log.warning("%s", problem)
    supervisor = Supervisor(
        config, broker=backend, notification_providers={"telegram": provider} if provider else None
    )

    async def _serve() -> None:
        loop = asyncio.get_running_loop()
        for signum in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(signum, supervisor.request_shutdown)
        await supervisor.run()

    try:
        asyncio.run(_serve())
    except SupervisorStartupError as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
