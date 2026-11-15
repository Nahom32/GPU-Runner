"""The event catalog (spec section 5.10).

Events are immutable facts. Every type is declared here with the daemon
that emits it and the payload fields it must carry, so notification
messages and the audit trail can rely on them. Both daemons validate each
event as it is written (through their store's event hook).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Iterable, Mapping

from gpu_run.config import redact


class Source(StrEnum):
    SUPERVISOR = "supervisor"
    BROKER = "broker"


class UnknownEventType(ValueError):
    pass


class MissingPayloadField(ValueError):
    pass


@dataclass(frozen=True)
class EventSpec:
    sources: frozenset[Source]
    required: tuple[str, ...]
    summary: str


_JOB = ("job_id", "name", "state")
_LEASE = ("job_id", "holder", "gpu_uuids")
_S, _B = frozenset({Source.SUPERVISOR}), frozenset({Source.BROKER})

EVENTS: dict[str, EventSpec] = {
    # supervisor: one user's jobs
    "JOB_QUEUED": EventSpec(_S, _JOB, "a GPU job is waiting for a lease"),
    "JOB_STARTED": EventSpec(_S, _JOB, "a job's process started"),
    "JOB_SUCCEEDED": EventSpec(_S, _JOB, "a job exited 0"),
    "JOB_FAILED": EventSpec(_S, _JOB, "a job failed"),
    "JOB_CANCELLED": EventSpec(_S, _JOB, "a job was stopped or cancelled"),
    "JOB_LOST": EventSpec(_S, _JOB, "a job's outcome could not be proven"),
    "JOB_TIMED_OUT": EventSpec(_S, _JOB, "a job reached its time limit"),
    "JOB_PREEMPTED": EventSpec(_S, _JOB, "an admin preempted a job"),
    "LIMITS_NOT_ENFORCED": EventSpec(_S, ("job_id", "name", "limits", "reason"), "CPU/RAM limits could not be applied"),
    # broker: the shared GPU ledger
    "LEASE_GRANTED": EventSpec(_B, _LEASE, "GPUs were granted"),
    "LEASE_RELEASED": EventSpec(_B, _LEASE, "GPUs were released"),
    "LEASE_EXPIRED": EventSpec(_B, _LEASE, "a silent lease expired"),
    "LEASE_ORPHANED": EventSpec(_B, _LEASE, "a silent lease still has processes on its GPUs"),
    "LEASE_RECLAIMED": EventSpec(_B, _LEASE, "a supervisor took back its lease"),
    "LEASE_CONFLICT": EventSpec(_B, ("job_id",), "a lease could not be reclaimed: its GPUs were re-granted"),
    "REQUEST_DENIED": EventSpec(_B, ("job_id", "reason"), "a GPU request was refused by the policy"),
    "UNLEASED_GPU_USE": EventSpec(_B, ("gpu_uuid", "pid"), "a process is using a GPU without a lease"),
    "POLICY_VIOLATION": EventSpec(_B, ("rule", "action"), "a job broke a policy limit"),
    "GPU_HEALTH_WARNING": EventSpec(_B, ("gpu_uuid", "problem"), "a GPU needs attention"),
    "ADMIN_ACTION": EventSpec(_B, ("action",), "an admin changed something"),
    "POLICY_RELOADED": EventSpec(_B, ("hash",), "a policy was applied"),
    "POLICY_REJECTED": EventSpec(_B, ("error",), "a policy file was rejected"),
    # both
    "NOTIFICATION_FAILED": EventSpec(_S | _B, ("provider", "event_type"), "a notification could not be delivered"),
}


def check(event_type: str, payload: Mapping[str, Any] | None) -> None:
    """Raise if *event_type* is unknown or *payload* lacks a required field."""
    spec = EVENTS.get(event_type)
    if spec is None:
        raise UnknownEventType(f"unknown event type {event_type!r}")
    missing = [field for field in spec.required if field not in (payload or {})]
    if missing:
        raise MissingPayloadField(f"{event_type} payload is missing {', '.join(missing)}")


def dedupe_key(event_type: str, *parts: Any) -> str:
    """The stable key that makes an event happen at most once (for example, once per job)."""
    return ":".join([*(str(part) for part in parts), event_type])


def redact_payload(value: Any, secrets: Iterable[str]) -> Any:
    """A copy of *value* with every secret masked in every string, however deeply nested."""
    secrets = [secret for secret in secrets if secret]
    if isinstance(value, str):
        return redact(value, secrets)
    if isinstance(value, Mapping):
        return {key: redact_payload(item, secrets) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_payload(item, secrets) for item in value]
    return value
