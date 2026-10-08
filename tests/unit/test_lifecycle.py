"""Unit tests for the job lifecycle state machine (spec section 6).

Pure validation: no I/O, no database, no processes. The transition table is
duplicated here deliberately so the test, not the implementation, states the
specification.
"""

from __future__ import annotations

import random

import pytest

from gpu_run.lifecycle import (
    TERMINAL_STATES,
    InvalidTransition,
    JobState,
    LifecycleError,
    UnknownState,
    allowed_transitions,
    can_transition,
    coerce_state,
    is_terminal,
    resolve_terminal_state,
    validate_history,
    validate_transition,
)

SUBMITTED = JobState.SUBMITTED
STARTING = JobState.STARTING
RUNNING = JobState.RUNNING
SUCCEEDED = JobState.SUCCEEDED
FAILED = JobState.FAILED
CANCELLED = JobState.CANCELLED
LOST = JobState.LOST

# Spec section 6 diagram plus the section 7 recovery edges: reconciliation may
# mark any non-terminal job LOST, and a stop request may arrive before or
# while the process is starting.
EXPECTED_EDGES = {
    SUBMITTED: {STARTING, CANCELLED, LOST},
    STARTING: {RUNNING, FAILED, CANCELLED, LOST},
    RUNNING: {SUCCEEDED, FAILED, CANCELLED, LOST},
    SUCCEEDED: set(),
    FAILED: set(),
    CANCELLED: set(),
    LOST: set(),
}


def test_states_declared_in_spec_order():
    assert [state.value for state in JobState] == [
        "SUBMITTED",
        "STARTING",
        "RUNNING",
        "SUCCEEDED",
        "FAILED",
        "CANCELLED",
        "LOST",
    ]


def test_terminal_states_match_spec():
    assert TERMINAL_STATES == frozenset({SUCCEEDED, FAILED, CANCELLED, LOST})
    for state in TERMINAL_STATES:
        assert is_terminal(state)
    for state in (SUBMITTED, STARTING, RUNNING):
        assert not is_terminal(state)


def test_valid_transitions_accepted():
    for source, targets in EXPECTED_EDGES.items():
        assert allowed_transitions(source) == frozenset(targets)
        for target in targets:
            assert can_transition(source, target)
            assert validate_transition(source, target) == target


def test_invalid_transitions_rejected():
    for source in JobState:
        for target in JobState:
            if target in EXPECTED_EDGES[source]:
                continue
            assert not can_transition(source, target)
            with pytest.raises(InvalidTransition):
                validate_transition(source, target)


def test_terminal_states_never_transition():
    for source in TERMINAL_STATES:
        assert allowed_transitions(source) == frozenset()
        for target in JobState:
            with pytest.raises(InvalidTransition):
                validate_transition(source, target)


def test_unknown_state_rejected():
    with pytest.raises(UnknownState):
        coerce_state("BOGUS")
    with pytest.raises(UnknownState):
        validate_transition("BOGUS", "RUNNING")
    with pytest.raises(UnknownState):
        validate_transition(SUBMITTED, "BOGUS")
    with pytest.raises(UnknownState):
        is_terminal("BOGUS")


def test_plain_strings_interop_with_stored_states():
    assert validate_transition("SUBMITTED", "STARTING") == JobState.STARTING
    assert JobState.RUNNING == "RUNNING"
    assert coerce_state(JobState.RUNNING) is JobState.RUNNING


def test_zero_exit_code_is_succeeded():
    assert resolve_terminal_state(0) == SUCCEEDED


def test_nonzero_exit_code_is_failed():
    for exit_code in (1, 2, 127, -9):
        assert resolve_terminal_state(exit_code) == FAILED


def test_cancelled_wins_over_exit_code():
    for exit_code in (0, 1, -9, None):
        assert resolve_terminal_state(exit_code, cancelled=True) == CANCELLED


def test_missing_exit_code_rejected():
    with pytest.raises(LifecycleError):
        resolve_terminal_state(None)


def _all_paths(state):
    targets = allowed_transitions(state)
    if not targets:
        return [[state]]
    return [[state, *path] for target in targets for path in _all_paths(target)]


def test_every_state_reaches_exactly_one_terminal_state():
    for state in JobState:
        paths = _all_paths(state)
        assert paths
        for path in paths:
            assert is_terminal(path[-1])
            assert sum(1 for step in path if is_terminal(step)) == 1


def test_linear_history_accepted():
    history = [(SUBMITTED, STARTING), (STARTING, RUNNING), (RUNNING, SUCCEEDED)]
    assert validate_history(history) == SUCCEEDED
    assert validate_history([("SUBMITTED", "STARTING")]) == STARTING
    assert validate_history(
        [
            {"from_state": "SUBMITTED", "to_state": "STARTING"},
            {"from_state": "STARTING", "to_state": "RUNNING"},
        ]
    ) == RUNNING


def test_branching_history_rejected():
    branched = [(SUBMITTED, STARTING), (SUBMITTED, CANCELLED)]
    with pytest.raises(LifecycleError):
        validate_history(branched)


def test_invalid_edge_in_history_rejected():
    with pytest.raises(InvalidTransition):
        validate_history([(SUBMITTED, RUNNING)])


def test_history_continuing_after_terminal_rejected():
    history = [(SUBMITTED, STARTING), (STARTING, RUNNING), (RUNNING, SUCCEEDED), (SUCCEEDED, FAILED)]
    with pytest.raises(LifecycleError):
        validate_history(history)


def test_empty_history_rejected():
    with pytest.raises(LifecycleError):
        validate_history([])


def test_malformed_history_entry_rejected():
    with pytest.raises(LifecycleError):
        validate_history([(SUBMITTED,)])


def _random_history(rng: random.Random) -> list[tuple[str, str]]:
    """A random walk over the state machine, starting at ``SUBMITTED``.

    The walk stops at a terminal state or, occasionally, mid-flight to model
    a job that is still running.
    """
    history: list[tuple[str, str]] = []
    current = SUBMITTED
    while True:
        targets = sorted(allowed_transitions(current))
        if not targets:
            break
        if history and rng.random() < 0.4:
            break
        nxt = rng.choice(targets)
        history.append((current.value, nxt.value))
        current = nxt
    return history


def test_property_random_histories_never_branch():
    rng = random.Random(20260920)
    for _ in range(300):
        history = _random_history(rng)
        final = validate_history(history)
        assert final == history[-1][1]

        # Forking an extra transition off the original source state must
        # always be detected as a branch (the walk never revisits a state,
        # so the final state can never equal the source again).
        source, first = history[0]
        forks = [
            target
            for target in sorted(allowed_transitions(source))
            if target.value != first
        ]
        assert forks
        with pytest.raises(LifecycleError):
            validate_history([*history, (source, forks[0])])

        # Reordering a contiguous history must be detected as a branch or an
        # invalid edge, never silently accepted as a different valid chain.
        if len(history) >= 2:
            shuffled = history[:]
            rng.shuffle(shuffled)
            if shuffled != history:
                with pytest.raises(LifecycleError):
                    validate_history(shuffled)
