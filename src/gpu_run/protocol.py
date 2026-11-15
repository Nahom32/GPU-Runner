"""Versioned JSON messages over the gpu-run Unix-domain sockets.

Framing (spec section 11): each message is exactly one UTF-8 encoded JSON
object on a single line, terminated by ``\\n``. ``json.dumps`` never emits a
raw newline, so a frame can be recovered by reading up to and including the
first newline. Frames are bounded by :data:`MAX_FRAME_BYTES`; the size is
checked before any parsing so an oversized or non-JSON frame is rejected
cheaply.

Envelope::

    {"version": 1, "type": "submit", "payload": {...}}

Handshake (spec section 9): every message carries the protocol version and
both peers validate it on decode. Peers that disagree either interoperate
identically or fail fast with :class:`UnsupportedVersion` telling the user
to restart the other side — never a silent misinterpretation.

Message payloads are validated with Pydantic against a :class:`Registry`.
Each direction of each socket has its own registry: requests to the
supervisor (:data:`SUPERVISOR_REQUESTS`, the default) and the supervisor's
responses (:data:`SUPERVISOR_RESPONSES`). A message type that is not in the
registry for the channel it arrived on is rejected, so a frame sent to the
wrong peer fails loudly. The broker's registries arrive in milestone 2.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal, Mapping

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    ValidationError,
    model_validator,
)

PROTOCOL_VERSION = 1

MAX_FRAME_BYTES = 65536


class ProtocolError(Exception):
    """Base class for every protocol violation (never leaks parser errors)."""


class FrameTooLarge(ProtocolError):
    """Raised when a frame exceeds :data:`MAX_FRAME_BYTES`."""


class MalformedFrame(ProtocolError):
    """Raised when a frame is not one well-formed protocol envelope."""


class UnsupportedVersion(ProtocolError):
    """Raised when a peer speaks a different protocol version (restart required)."""


class UnknownMessageType(ProtocolError):
    """Raised when a message type is not in the registry."""


class InvalidPayload(ProtocolError):
    """Raised when a payload fails Pydantic schema validation."""


@dataclass(frozen=True)
class Registry:
    """The message types accepted on one direction of one socket."""

    name: str
    models: dict[str, type[BaseModel]]


# ---- requests to the supervisor ----


class PingPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SubmitPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    argv: list[str]
    uses_shell: bool = False
    cwd: str | None = None
    env: dict[str, str] = {}
    env_allowlist: list[str] = []
    gpus: int = Field(default=1, ge=0)
    gpu_ids: list[int] | None = None
    walltime_seconds: float | None = Field(default=None, gt=0)
    disable_oom_detection: bool = False
    disable_stall_detection: bool = False

    @model_validator(mode="after")
    def _check_gpu_ids(self) -> "SubmitPayload":
        if self.gpu_ids is None:
            return self
        if any(index < 0 for index in self.gpu_ids):
            raise ValueError("gpu_ids must be non-negative")
        if len(set(self.gpu_ids)) != len(self.gpu_ids):
            raise ValueError("gpu_ids must not repeat")
        if len(self.gpu_ids) != self.gpus:
            raise ValueError("gpus must equal the number of gpu_ids")
        return self


class ListPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    active_only: bool = False


class StatusPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str


class LogsPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    follow: bool = False
    stream: Literal["both", "stdout", "stderr"] = "both"
    tail_lines: int | None = Field(default=None, ge=0)


class StopPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    grace_period: float | None = Field(default=None, ge=0)


class KillPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str


class RetryPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    env: dict[str, str] = {}


class MetricsRequestPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    limit: int = Field(default=500, ge=1, le=10000)


SUPERVISOR_REQUESTS = Registry(
    "supervisor requests",
    {
        "ping": PingPayload,
        "submit": SubmitPayload,
        "list": ListPayload,
        "status": StatusPayload,
        "logs": LogsPayload,
        "stop": StopPayload,
        "kill": KillPayload,
        "retry": RetryPayload,
        "metrics": MetricsRequestPayload,
    },
)

PAYLOAD_MODELS: dict[str, type[BaseModel]] = SUPERVISOR_REQUESTS.models
"""Backward-compatible name for the supervisor request models."""


# ---- responses from the supervisor ----


class JobView(BaseModel):
    """A job as the CLI sees it (timestamps are UTC ISO-8601 strings)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    state: str
    argv: list[str]
    uses_shell: bool = False
    cwd: str | None = None
    env_allowlist: list[str] = []
    gpus_requested: int = 0
    gpu_ids_requested: list[int] | None = None
    gpu_uuids: list[str] | None = None
    lease_id: str | None = None
    limits: dict[str, Any] = {}
    pid: int | None = None
    submitted_at: str
    queued_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    exit_code: int | None = None
    term_signal: int | None = None
    end_reason: str | None = None
    parent_job_id: str | None = None
    queue_position: int | None = None
    waiting_reason: str | None = None
    scope_unit: str | None = None
    stdout_path: str
    stderr_path: str


class PongPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pid: int


class ErrorPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    message: str


class JobPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job: JobView


class JobsPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    jobs: list[JobView]


class LogChunkPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stream: Literal["stdout", "stderr"]
    data: str


class LogEndPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: str


class ProcessSampleView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sampled_at: str
    cpu_percent: float
    rss_bytes: int
    processes: int


class MetricsPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job: JobView
    samples: list[ProcessSampleView]


SUPERVISOR_RESPONSES = Registry(
    "supervisor responses",
    {
        "pong": PongPayload,
        "error": ErrorPayload,
        "job": JobPayload,
        "jobs": JobsPayload,
        "log_chunk": LogChunkPayload,
        "log_end": LogEndPayload,
        "metrics": MetricsPayload,
    },
)


class _Envelope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: StrictInt
    type: str
    payload: dict[str, Any] = {}
    ref: str | None = None


@dataclass(frozen=True)
class Message:
    """One decoded protocol message with its schema-validated payload.

    ``ref`` correlates a reply with its request on a persistent connection
    (the broker socket). Pushed messages and the supervisor socket's strict
    request/response exchanges leave it unset.
    """

    type: str
    payload: BaseModel
    version: int = PROTOCOL_VERSION
    ref: str | None = None


def check_version(version: int) -> None:
    """Validate a peer's protocol version (the handshake).

    Raises :class:`UnsupportedVersion` with an actionable restart hint when
    the versions differ.
    """
    if version != PROTOCOL_VERSION:
        raise UnsupportedVersion(
            f"protocol version mismatch: peer speaks {version}, "
            f"this build speaks {PROTOCOL_VERSION}; "
            "restart the gpu-run supervisor and CLI so both run the same version"
        )


def encode(
    msg_type: str,
    payload: Mapping[str, Any] | None = None,
    *,
    version: int = PROTOCOL_VERSION,
    registry: Registry = SUPERVISOR_REQUESTS,
    ref: str | None = None,
) -> bytes:
    """Serialize one message to a newline-terminated frame.

    The payload is validated against the registry, so an unknown type or an
    invalid payload fails at the sender rather than on the wire. Frames that
    would exceed :data:`MAX_FRAME_BYTES` are rejected before sending.
    """
    model = _payload_model(registry, msg_type, dict(payload or {}))
    body = {
        "version": version,
        "type": msg_type,
        "payload": model.model_dump(mode="json"),
    }
    if ref is not None:
        body["ref"] = ref
    frame = json.dumps(body, sort_keys=True).encode("utf-8") + b"\n"
    if len(frame) > MAX_FRAME_BYTES:
        raise FrameTooLarge(
            f"encoded frame is {len(frame)} bytes, limit is {MAX_FRAME_BYTES}"
        )
    return frame


def decode(frame: bytes | str, *, registry: Registry = SUPERVISOR_REQUESTS) -> Message:
    """Parse, version-check, and validate exactly one frame.

    Checks run cheapest-first: size, UTF-8, JSON, envelope, version, type,
    then payload schema. Every failure is a :class:`ProtocolError`
    subclass; raw parser exceptions never escape.
    """
    text = _read_text(frame)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise MalformedFrame(f"frame is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise MalformedFrame(f"frame must be a JSON object, got {type(data).__name__}")
    try:
        envelope = _Envelope.model_validate(data)
    except ValidationError as exc:
        raise MalformedFrame(f"invalid envelope: {exc}") from exc
    check_version(envelope.version)
    model = _payload_model(registry, envelope.type, envelope.payload)
    return Message(type=envelope.type, payload=model, version=envelope.version, ref=envelope.ref)


def _read_text(frame: bytes | str) -> str:
    if isinstance(frame, str):
        if len(frame) > MAX_FRAME_BYTES:
            raise _too_large(len(frame))
        return frame
    if isinstance(frame, bytes):
        if len(frame) > MAX_FRAME_BYTES:
            raise _too_large(len(frame))
        try:
            return frame.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise MalformedFrame(f"frame is not valid UTF-8: {exc}") from exc
    raise MalformedFrame(f"frame must be bytes or str, got {type(frame).__name__}")


def _too_large(size: int) -> FrameTooLarge:
    return FrameTooLarge(f"frame is {size} bytes, limit is {MAX_FRAME_BYTES}")


def _payload_model(
    registry: Registry, msg_type: str, payload: Mapping[str, Any]
) -> BaseModel:
    model_cls = registry.models.get(msg_type)
    if model_cls is None:
        known = ", ".join(sorted(registry.models))
        raise UnknownMessageType(
            f"unknown message type for {registry.name}: {msg_type!r} "
            f"(known types: {known})"
        )
    try:
        return model_cls.model_validate(dict(payload))
    except ValidationError as exc:
        raise InvalidPayload(f"invalid payload for {msg_type!r}: {exc}") from exc


# ---- the broker socket (spec section 12) ----


class HelloPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LeaseCheckPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gpus: int = Field(ge=1)
    gpu_ids: list[int] | None = None


class LeaseRequestPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    job_name: str = ""
    gpus: int = Field(ge=1)
    gpu_ids: list[int] | None = None
    walltime_seconds: float | None = Field(default=None, gt=0)
    preempted_from: str | None = None  # the preempted job this request replaces


class JobRefPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str


class LeaseIdPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lease_id: str


class LeaseReclaimPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    lease_id: str
    gpu_uuids: list[str]


class LeaseHeartbeatPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lease_ids: list[str]


class EmptyPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class JobLimitsRequestPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    walltime_seconds: float | None = Field(default=None, gt=0)


class JobLimitsPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limits: dict[str, Any]


class GpuRefPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gpu: str  # an index ("0") or a UUID


class AuditRequestPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    since_seconds: float | None = Field(default=None, gt=0)
    limit: int = Field(default=200, ge=1, le=5000)


BROKER_REQUESTS = Registry(
    "broker requests",
    {
        "hello": HelloPayload,
        "lease.check": LeaseCheckPayload,
        "lease.request": LeaseRequestPayload,
        "lease.cancel": JobRefPayload,
        "lease.release": LeaseIdPayload,
        "lease.reclaim": LeaseReclaimPayload,
        "lease.heartbeat": LeaseHeartbeatPayload,
        "job.limits": JobLimitsRequestPayload,
        "metrics": MetricsRequestPayload,
        "gpus": EmptyPayload,
        "queue": EmptyPayload,
        "limits": EmptyPayload,
        "admin.status": EmptyPayload,
        "admin.reload": EmptyPayload,
        "admin.drain": GpuRefPayload,
        "admin.undrain": GpuRefPayload,
        "admin.kill": JobRefPayload,
        "admin.preempt": JobRefPayload,
        "admin.audit": AuditRequestPayload,
    },
)


class WelcomePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    uid: int
    username: str
    heartbeat_interval: float
    lease_ttl: float


class LeaseQueuedPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    lease_id: str
    position: int | None


class LeaseGrantedPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    lease_id: str
    gpu_uuids: list[str]
    limits: dict[str, Any] = {}


class LeaseLostPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    lease_id: str
    reason: str


class LeaseDeniedPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    reason: str


class QueuePositionsPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    positions: dict[str, int]


class JobStopPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    reason: Literal["admin_kill", "preempted", "policy_violation"]


class GpuView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int
    uuid: str
    model: str
    state: Literal["free", "leased", "orphaned", "drained", "missing"]
    drained: bool = False
    holder: str | None = None
    job_name: str | None = None
    job_id: str | None = None
    lease_id: str | None = None
    held_since: str | None = None
    utilization_percent: float | None = None
    memory_used: int | None = None
    memory_total: int | None = None
    unleased: list[str] = []  # "bob (pid 81234)": processes on this GPU without a lease for it


class QueueView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    position: int
    username: str
    job_name: str
    job_id: str
    gpus: int
    gpu_uuids: list[str] | None = None
    requested_at: str
    reason: str


class GpusViewPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gpus: list[GpuView]
    queue: list[QueueView]


class QueueViewPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requests: list[QueueView]


class AdminOkPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str


class ReloadResultPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    accepted: bool
    hash: str | None = None
    error: str | None = None


class LeaseView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lease_id: str
    username: str
    job_id: str
    job_name: str
    state: str
    gpu_uuids: list[str]
    granted_at: str | None = None
    pending_reason: str | None = None


class AdminStatusPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy_hash: str | None
    policy_path: str
    connected_users: list[str]
    leases: list[LeaseView]
    queue: list[QueueView]
    gpus: list[GpuView]


class AuditView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    occurred_at: str
    event_type: str
    actor: str | None = None
    lease_id: str | None = None
    payload: dict[str, Any] = {}


class AuditViewPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    events: list[AuditView]


class LimitView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    value: str
    source: str


class LimitsViewPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str
    groups: list[str]
    is_admin: bool
    limits: list[LimitView]
    group_caps: list[LimitView]
    held_gpus: int
    queued_requests: int


class GpuSampleView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gpu_uuid: str
    gpu_index: int | None = None
    sampled_at: str
    utilization_percent: float | None = None
    memory_used: int | None = None
    memory_total: int | None = None
    temperature_c: float | None = None
    power_watts: float | None = None


class GpuMetricsPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    samples: list[GpuSampleView]


BROKER_RESPONSES = Registry(
    "broker responses",
    {
        "welcome": WelcomePayload,
        "ok": EmptyPayload,
        "error": ErrorPayload,
        "lease.queued": LeaseQueuedPayload,
        "lease.granted": LeaseGrantedPayload,
        "lease.reclaimed": LeaseGrantedPayload,
        "lease.lost": LeaseLostPayload,
        "lease.denied": LeaseDeniedPayload,
        "queue.positions": QueuePositionsPayload,
        "job.stop": JobStopPayload,
        "gpus.view": GpusViewPayload,
        "queue.view": QueueViewPayload,
        "limits.view": LimitsViewPayload,
        "job.limits": JobLimitsPayload,
        "gpu.metrics": GpuMetricsPayload,
        "admin.ok": AdminOkPayload,
        "admin.reload.result": ReloadResultPayload,
        "admin.status.view": AdminStatusPayload,
        "admin.audit.view": AuditViewPayload,
    },
)
