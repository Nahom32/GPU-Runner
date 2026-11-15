"""Finding GPU use that breaks the rules (spec section 5.8)."""

from gpu_run.broker.policing import Violation, find_violations
from gpu_run.monitoring.gpu import GpuProcess

ALICE, BOB = 1001, 1002
LEASE = {"id": "L1", "uid": ALICE, "username": "alice", "job_ref": "j1", "gpu_uuids": ["G0"],
         "limits": {"max_gpu_memory_bytes": 10 * 2**30, "gpu_memory_action": "kill"}}
OWNERS = {10: ALICE, 11: ALICE, 20: BOB}
NAMES = {ALICE: "alice", BOB: "bob"}


def _find(processes, holders=None):
    return find_violations(
        processes, holders or {}, pid_owner=OWNERS.get, username=lambda uid: NAMES.get(uid, str(uid))
    )


def test_a_process_on_an_unleased_gpu_is_reported():
    (violation,) = _find({"G1": [GpuProcess(20, 2**30)]})
    assert violation == Violation("unleased", "G1", 20, BOB, "bob", None, 2**30, None, None)


def test_the_holders_own_processes_are_fine():
    assert _find({"G0": [GpuProcess(10, 2**30), GpuProcess(11, 2**30)]}, {"G0": LEASE}) == []


def test_someone_elses_process_on_a_leased_gpu_is_reported():
    (violation,) = _find({"G0": [GpuProcess(20, 1)]}, {"G0": LEASE})
    assert (violation.kind, violation.username) == ("unleased", "bob")


def test_processes_whose_owner_cannot_be_found_are_skipped():
    assert _find({"G1": [GpuProcess(99, 1)]}) == []


def test_gpu_memory_over_the_lease_limit_is_reported_per_gpu():
    over = _find({"G0": [GpuProcess(10, 6 * 2**30), GpuProcess(11, 5 * 2**30)]}, {"G0": LEASE})
    (violation,) = over
    assert (violation.kind, violation.lease_id, violation.used_memory, violation.limit, violation.action) == (
        "gpu_memory", "L1", 11 * 2**30, 10 * 2**30, "kill",
    )
    assert _find({"G0": [GpuProcess(10, 9 * 2**30)]}, {"G0": LEASE}) == []


def test_no_memory_limit_means_no_memory_violation():
    unlimited = {**LEASE, "limits": {}}
    assert _find({"G0": [GpuProcess(10, 40 * 2**30)]}, {"G0": unlimited}) == []
