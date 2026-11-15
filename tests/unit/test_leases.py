"""Lease state machine (spec section 5.7)."""

import pytest

from gpu_run.broker.leases import (
    HOLDING,
    LIVE,
    TERMINAL,
    InvalidLeaseTransition,
    LeaseState,
    can_transition,
    validate_transition,
)

Q, A, O = LeaseState.QUEUED, LeaseState.ACTIVE, LeaseState.ORPHANED
R, E, C = LeaseState.RELEASED, LeaseState.EXPIRED, LeaseState.CANCELLED

EXPECTED = {
    Q: {A, C},
    A: {R, E, O},
    O: {A, R},
    R: set(),
    E: set(),
    C: set(),
}


def test_allowed_edges_match_the_spec():
    for source in LeaseState:
        for target in LeaseState:
            assert can_transition(source, target) == (target in EXPECTED[source])


def test_invalid_edges_raise():
    with pytest.raises(InvalidLeaseTransition):
        validate_transition(Q, R)
    with pytest.raises(InvalidLeaseTransition):
        validate_transition("EXPIRED", "ACTIVE")
    assert validate_transition("ORPHANED", "ACTIVE") is A


def test_state_groups():
    assert LIVE == {Q, A, O}
    assert HOLDING == {A, O}
    assert TERMINAL == {R, E, C}


def test_unknown_state_raises():
    with pytest.raises(InvalidLeaseTransition):
        validate_transition("BOGUS", "ACTIVE")
