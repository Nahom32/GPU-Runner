"""Pure validation of the job lifecycle state machine (spec section 6).

State diagram::

    SUBMITTED ──► STARTING ──► RUNNING ──► SUCCEEDED
        │             │           ├──────► FAILED
        │             │           ├──────► CANCELLED
        │             │           └──────► LOST
        │             ├──────────► FAILED
        │             ├──────────► CANCELLED
        │             └──────────► LOST
        ├────────────────────────► CANCELLED
        └────────────────────────► LOST

The ``LOST`` edges out of ``SUBMITTED``/``STARTING`` and the ``CANCELLED``
edge out of ``STARTING`` are not drawn in the specification diagram but are
required by section 7: reconciliation may mark *any* non-terminal job
``LOST`` when the process outcome cannot be proven, and a stop request may
arrive before the process has started.

This module performs no I/O. The supervisor validates a transition here
before the repository records it, so an invalid edge can never reach the
database.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any


class JobState(StrEnum):
    """Lifecycle states of a job, in canonical order."""

    SUBMITTED = "SUBMITTED"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    LOST = "LOST"


TERMINAL_STATES: frozenset[JobState] = frozenset(
    {
        JobState.SUCCEEDED,
        JobState.FAILED,
        JobState.CANCELLED,
        JobState.LOST,
    }
)

_ALLOWED: dict[JobState, frozenset[JobState]] = {
    JobState.SUBMITTED: frozenset(
        {JobState.STARTING, JobState.CANCELLED, JobState.LOST}
    ),
    JobState.STARTING: frozenset(
        {JobState.RUNNING, JobState.FAILED, JobState.CANCELLED, JobState.LOST}
    ),
    JobState.RUNNING: frozenset(
        {JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED, JobState.LOST}
    ),
    JobState.SUCCEEDED: frozenset(),
    JobState.FAILED: frozenset(),
    JobState.CANCELLED: frozenset(),
    JobState.LOST: frozenset(),
}


class LifecycleError(Exception):
    """Raised when a lifecycle state, transition, or history is invalid."""


class UnknownState(LifecycleError):
    """Raised when a value does not name a known job state."""


class InvalidTransition(LifecycleError):
    """Raised when a transition is not allowed by the state machine."""


def coerce_state(value: str | JobState) -> JobState:
    """Return the :class:`JobState` named by *value*.

    Accepts plain strings as stored in the database; raises
    :class:`UnknownState` for anything that is not a known state.
    """
    if isinstance(value, JobState):
        return value
    try:
        return JobState(value)
    except (ValueError, TypeError) as exc:
        raise UnknownState(f"unknown job state: {value!r}") from exc


def is_terminal(state: str | JobState) -> bool:
    """Whether *state* is one of the four terminal states."""
    return coerce_state(state) in TERMINAL_STATES


def allowed_transitions(state: str | JobState) -> frozenset[JobState]:
    """The states that *state* may transition to (empty for terminal states)."""
    return _ALLOWED[coerce_state(state)]


def can_transition(from_state: str | JobState, to_state: str | JobState) -> bool:
    """Whether the edge ``from_state -> to_state`` is allowed."""
    source = coerce_state(from_state)
    target = coerce_state(to_state)
    return target in _ALLOWED[source]


def validate_transition(from_state: str | JobState, to_state: str | JobState) -> JobState:
    """Return *to_state* as a :class:`JobState`, rejecting invalid edges.

    Raises :class:`UnknownState` for unrecognized states and
    :class:`InvalidTransition` for disallowed edges (including every edge
    leaving a terminal state).
    """
    source = coerce_state(from_state)
    target = coerce_state(to_state)
    if target not in _ALLOWED[source]:
        raise InvalidTransition(f"{source.value} cannot transition to {target.value}")
    return target


def resolve_terminal_state(
    exit_code: int | None, *, cancelled: bool = False
) -> JobState:
    """Map a process exit result to its terminal state (spec section 6).

    A stop or kill request produces ``CANCELLED`` regardless of the exit
    code (a graceful SIGTERM handler may still exit ``0``). Otherwise
    ``exit_code == 0`` produces ``SUCCEEDED`` and any other code produces
    ``FAILED``. ``LOST`` is never derived from an exit code: it is reserved
    for reconciliation when no exit result exists.
    """
    if cancelled:
        return JobState.CANCELLED
    if exit_code is None:
        raise LifecycleError("cannot resolve a terminal state without an exit code")
    return JobState.SUCCEEDED if exit_code == 0 else JobState.FAILED


def validate_history(
    transitions: Sequence[Any],
) -> JobState:
    """Validate a linear transition history and return its final state.

    Each entry is a ``(from_state, to_state)`` pair or a mapping with
    ``from_state``/``to_state`` keys (the shape returned by
    ``Repository.transitions``). The history must be contiguous — every
    entry picks up where the previous one left off, so recorded state
    history cannot branch — every edge must be allowed, and a terminal
    state may appear at most once, only as the final entry. The history
    need not end in a terminal state; a job may still be running.
    """
    history = list(transitions)
    if not history:
        raise LifecycleError("state history is empty")

    current: JobState | None = None
    for index, entry in enumerate(history):
        from_raw, to_raw = _unpack_entry(entry, index)
        source = coerce_state(from_raw)
        target = coerce_state(to_raw)
        if current is not None and source != current:
            raise LifecycleError(
                f"state history branches at entry {index}: expected "
                f"{current.value}, got {source.value}"
            )
        validate_transition(source, target)
        if target in TERMINAL_STATES and index != len(history) - 1:
            raise LifecycleError(
                f"state history continues after terminal state {target.value}"
            )
        current = target
    return current


def _unpack_entry(entry: Any, index: int) -> tuple[Any, Any]:
    if isinstance(entry, Mapping):
        try:
            return entry["from_state"], entry["to_state"]
        except KeyError as exc:
            raise LifecycleError(
                f"malformed transition at index {index}: {entry!r}"
            ) from exc
    if (
        isinstance(entry, Sequence)
        and not isinstance(entry, (str, bytes))
        and len(entry) == 2
    ):
        return entry[0], entry[1]
    raise LifecycleError(f"malformed transition at index {index}: {entry!r}")
