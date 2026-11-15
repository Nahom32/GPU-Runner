"""The in-process lease broker used until the system broker exists."""

import pytest

from gpu_run.broker.local import LeaseDenied, LocalBroker
from gpu_run.monitoring.gpu import GpuInfo

GPUS = [GpuInfo(index=i, uuid=f"GPU-{i}", name="test") for i in range(4)]


@pytest.fixture
def granted():
    return []


@pytest.fixture
def broker(granted):
    b = LocalBroker(GPUS)
    b.set_grant_callback(granted.append)
    return b


def test_request_that_fits_is_granted_immediately(broker, granted):
    assert broker.request("j1", gpus=2) is None
    assert [lease.job_id for lease in granted] == ["j1"]
    assert granted[0].gpu_uuids == ("GPU-0", "GPU-1")
    assert granted[0].lease_id


def test_request_that_does_not_fit_waits_in_order(broker, granted):
    broker.request("j1", gpus=3)
    assert broker.request("j2", gpus=2) == 1
    assert broker.request("j3", gpus=2) == 2
    assert broker.queue_position("j2") == 1
    assert [lease.job_id for lease in granted] == ["j1"]


def test_first_fit_lets_a_smaller_request_through(broker, granted):
    broker.request("j1", gpus=3)
    broker.request("j2", gpus=2)
    broker.request("j3", gpus=1)
    assert [lease.job_id for lease in granted] == ["j1", "j3"]
    assert broker.queue_position("j2") == 1


def test_release_grants_the_next_request(broker, granted):
    broker.request("j1", gpus=4)
    broker.request("j2", gpus=2)
    broker.release(granted[0].lease_id)
    assert [lease.job_id for lease in granted] == ["j1", "j2"]
    assert broker.queue_position("j2") is None


def test_specific_gpu_ids_are_honoured(broker, granted):
    broker.request("j1", gpus=1, gpu_ids=[2])
    assert granted[0].gpu_uuids == ("GPU-2",)
    broker.request("j2", gpus=1, gpu_ids=[2])
    assert broker.queue_position("j2") == 1
    broker.request("j3", gpus=1)
    assert granted[-1].gpu_uuids == ("GPU-0",)


def test_no_gpu_is_ever_leased_twice(broker, granted):
    for n in range(8):
        broker.request(f"j{n}", gpus=1)
    for lease in list(granted):
        broker.release(lease.lease_id)
    active = broker.active_leases()
    held = [uuid for lease in active for uuid in lease.gpu_uuids]
    assert len(held) == len(set(held))


def test_cancel_removes_a_queued_request(broker, granted):
    broker.request("j1", gpus=4)
    broker.request("j2", gpus=1)
    assert broker.cancel("j2") is True
    assert broker.cancel("j2") is False
    broker.release(granted[0].lease_id)
    assert [lease.job_id for lease in granted] == ["j1"]


def test_impossible_requests_are_denied(broker):
    with pytest.raises(LeaseDenied, match="4"):
        broker.check(gpus=5)
    with pytest.raises(LeaseDenied, match="7"):
        broker.check(gpus=1, gpu_ids=[7])
    broker.check(gpus=4)


def test_host_without_gpus_points_at_cpu_only_jobs():
    with pytest.raises(LeaseDenied, match="--gpus 0"):
        LocalBroker([]).check(gpus=1)


def test_reclaim_marks_gpus_busy(broker, granted):
    lease = broker.reclaim("old", lease_id="L-old", gpu_uuids=["GPU-0", "GPU-1"])
    assert lease.gpu_uuids == ("GPU-0", "GPU-1")
    broker.request("j1", gpus=3)
    assert broker.queue_position("j1") == 1
    broker.release("L-old")
    assert [lease.job_id for lease in granted] == ["j1"]


def test_reclaim_skips_gpus_that_no_longer_exist(broker):
    lease = broker.reclaim("old", lease_id="L-old", gpu_uuids=["GPU-0", "GPU-gone"])
    assert lease.gpu_uuids == ("GPU-0",)


def test_release_of_unknown_lease_is_harmless(broker):
    broker.release("nope")


def test_limits_are_copied_onto_the_lease(broker, granted):
    broker.request("j1", gpus=1, walltime_seconds=3600)
    assert granted[0].limits == {"walltime_seconds": 3600}
