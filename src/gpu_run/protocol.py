"""Versioned JSON messages over the CLI↔supervisor Unix-domain socket.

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

Message payloads are validated with Pydantic against the registry in
:data:`PAYLOAD_MODELS`; unknown message types are rejected rather than
passed through. The registry is extended as the supervisor and CLI gain
commands.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping

from pydantic import BaseModel, ConfigDict, StrictInt, ValidationError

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


class SubmitPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    argv: list[str]
    uses_shell: bool = False
    cwd: str | None = None
    env_allowlist: list[str] = []
    disable_oom_detection: bool = False
    disable_stall_detection: bool = False


class ListPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StatusPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str


class LogsPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    follow: bool = False


class StopPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    grace_period: float | None = None


class KillPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str


class RetryPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str


PAYLOAD_MODELS: dict[str, type[BaseModel]] = {
    "submit": SubmitPayload,
    "list": ListPayload,
    "status": StatusPayload,
    "logs": LogsPayload,
    "stop": StopPayload,
    "kill": KillPayload,
    "retry": RetryPayload,
}


class _Envelope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: StrictInt
    type: str
    payload: dict[str, Any] = {}


@dataclass(frozen=True)
class Message:
    """One decoded protocol message with its schema-validated payload."""

    type: str
    payload: BaseModel
    version: int = PROTOCOL_VERSION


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
) -> bytes:
    """Serialize one message to a newline-terminated frame.

    The payload is validated against the registry, so an unknown type or an
    invalid payload fails at the sender rather than on the wire. Frames that
    would exceed :data:`MAX_FRAME_BYTES` are rejected before sending.
    """
    model = _payload_model(msg_type, dict(payload or {}))
    body = {
        "version": version,
        "type": msg_type,
        "payload": model.model_dump(mode="json"),
    }
    frame = json.dumps(body, sort_keys=True).encode("utf-8") + b"\n"
    if len(frame) > MAX_FRAME_BYTES:
        raise FrameTooLarge(
            f"encoded frame is {len(frame)} bytes, limit is {MAX_FRAME_BYTES}"
        )
    return frame


def decode(frame: bytes | str) -> Message:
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
    model = _payload_model(envelope.type, envelope.payload)
    return Message(type=envelope.type, payload=model, version=envelope.version)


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


def _payload_model(msg_type: str, payload: Mapping[str, Any]) -> BaseModel:
    model_cls = PAYLOAD_MODELS.get(msg_type)
    if model_cls is None:
        known = ", ".join(sorted(PAYLOAD_MODELS))
        raise UnknownMessageType(
            f"unknown message type: {msg_type!r} (known types: {known})"
        )
    try:
        return model_cls.model_validate(dict(payload))
    except ValidationError as exc:
        raise InvalidPayload(f"invalid payload for {msg_type!r}: {exc}") from exc
