"""Lease state machine (spec section 5.7). Pure validation, no I/O.

::

    QUEUED ──► ACTIVE ──► RELEASED
      │          ├──────► EXPIRED
      │          └──────► ORPHANED ──► ACTIVE    (reclaimed by its supervisor)
      │                       └──────► RELEASED  (its processes are gone)
      └──────────────────────────────► CANCELLED

A lease whose heartbeats stop becomes ``EXPIRED`` only when its holder has
no processes left on the GPUs; otherwise it becomes ``ORPHANED`` and keeps
the GPUs, so a crashed supervisor can never cause a double booking.
"""

from __future__ import annotations

from enum import StrEnum


class LeaseState(StrEnum):
    QUEUED = "QUEUED"
    ACTIVE = "ACTIVE"
    ORPHANED = "ORPHANED"
    RELEASED = "RELEASED"
    EXPIRED = "EXPIRED"
    CANCELLED = "CANCELLED"


LIVE = frozenset({LeaseState.QUEUED, LeaseState.ACTIVE, LeaseState.ORPHANED})
HOLDING = frozenset({LeaseState.ACTIVE, LeaseState.ORPHANED})
TERMINAL = frozenset({LeaseState.RELEASED, LeaseState.EXPIRED, LeaseState.CANCELLED})

_ALLOWED = {
    LeaseState.QUEUED: frozenset({LeaseState.ACTIVE, LeaseState.CANCELLED}),
    LeaseState.ACTIVE: frozenset({LeaseState.RELEASED, LeaseState.EXPIRED, LeaseState.ORPHANED}),
    LeaseState.ORPHANED: frozenset({LeaseState.ACTIVE, LeaseState.RELEASED}),
    LeaseState.RELEASED: frozenset(),
    LeaseState.EXPIRED: frozenset(),
    LeaseState.CANCELLED: frozenset(),
}


class InvalidLeaseTransition(Exception):
    """Raised for an unknown state or a disallowed edge."""


def _coerce(value: str | LeaseState) -> LeaseState:
    try:
        return LeaseState(value)
    except ValueError as exc:
        raise InvalidLeaseTransition(f"unknown lease state {value!r}") from exc


def can_transition(source: str | LeaseState, target: str | LeaseState) -> bool:
    return _coerce(target) in _ALLOWED[_coerce(source)]


def validate_transition(source: str | LeaseState, target: str | LeaseState) -> LeaseState:
    src, dst = _coerce(source), _coerce(target)
    if dst not in _ALLOWED[src]:
        raise InvalidLeaseTransition(f"lease cannot go from {src.value} to {dst.value}")
    return dst
