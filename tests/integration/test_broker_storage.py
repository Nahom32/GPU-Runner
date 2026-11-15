"""Broker database: schema, double-booking guard, inventory, audit (spec section 9.2)."""

import sqlite3

import pytest

from gpu_run.broker.storage import BrokerStore, DoubleBooking
from gpu_run.monitoring.gpu import GpuInfo

NOW = "2026-11-15T10:00:00+00:00"
LATER = "2026-11-15T11:00:00+00:00"
GPUS = [GpuInfo(i, f"GPU-{i}", "A6000", 48 * 2**30) for i in range(3)]


@pytest.fixture
def store(tmp_path):
    with BrokerStore.open(tmp_path / "broker.db") as s:
        s.sync_inventory(GPUS, now=NOW)
        yield s


def _queue(store, lease_id, job_ref, uid=1000, username="alice", gpus=1):
    store.add_queued(
        {
            "id": lease_id,
            "uid": uid,
            "username": username,
            "job_ref": job_ref,
            "job_name": job_ref,
            "gpus_requested": gpus,
            "gpu_uuids_requested": None,
            "limits": {},
            "requested_at": NOW,
            "boot_id": "boot-1",
        }
    )


def test_all_broker_tables_exist(store):
    names = {
        row[0]
        for row in store.connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    assert {
        "gpus",
        "leases",
        "lease_gpus",
        "audit_events",
        "policy_versions",
        "gpu_samples",
        "notification_deliveries",
    } <= names


def test_a_gpu_can_never_have_two_active_leases(store):
    _queue(store, "L1", "job-a")
    _queue(store, "L2", "job-b", uid=1001, username="bob")
    store.activate("L1", ["GPU-0"], now=NOW)
    with pytest.raises(DoubleBooking):
        store.activate("L2", ["GPU-1", "GPU-0"], now=NOW)
    # The failed grant left nothing behind.
    assert store.get_lease("L2")["state"] == "QUEUED"
    assert store.busy_gpus() == {"GPU-0"}


def test_ended_lease_frees_its_gpus(store):
    _queue(store, "L1", "job-a")
    store.activate("L1", ["GPU-0"], now=NOW)
    store.end_lease("L1", "RELEASED", reason="released", now=LATER)
    assert store.busy_gpus() == set()
    _queue(store, "L2", "job-b")
    store.activate("L2", ["GPU-0"], now=LATER)
    assert store.get_lease("L2")["gpu_uuids"] == ["GPU-0"]
    assert store.get_lease("L1")["state"] == "RELEASED"
    assert store.get_lease("L1")["ended_at"] == LATER


def test_one_live_lease_per_job(store):
    _queue(store, "L1", "job-a")
    with pytest.raises(sqlite3.IntegrityError):
        _queue(store, "L2", "job-a")
    assert store.find_live(1000, "job-a")["id"] == "L1"
    store.end_lease("L1", "CANCELLED", reason="cancelled", now=LATER)
    _queue(store, "L3", "job-a")  # a finished lease does not block a new one
    assert store.find_live(1000, "job-a")["id"] == "L3"


def test_live_leases_lists_queued_active_and_orphaned_in_order(store):
    _queue(store, "L1", "job-a")
    _queue(store, "L2", "job-b")
    _queue(store, "L3", "job-c")
    store.activate("L2", ["GPU-1"], now=NOW)
    store.set_state("L2", "ORPHANED", now=NOW)
    store.end_lease("L3", "CANCELLED", reason="cancelled", now=NOW)
    assert [(l["id"], l["state"]) for l in store.live_leases()] == [("L1", "QUEUED"), ("L2", "ORPHANED")]
    assert store.busy_gpus() == {"GPU-1"}


def test_heartbeat_touches_only_the_callers_leases(store):
    _queue(store, "L1", "job-a")
    _queue(store, "L2", "job-b", uid=1001, username="bob")
    store.activate("L1", ["GPU-0"], now=NOW)
    store.activate("L2", ["GPU-1"], now=NOW)
    store.heartbeat(1000, ["L1", "L2"], now=LATER)
    assert store.get_lease("L1")["last_heartbeat_at"] == LATER
    assert store.get_lease("L2")["last_heartbeat_at"] == NOW


def test_inventory_sync_adds_and_flags_but_never_deletes(store):
    _queue(store, "L1", "job-a")
    store.activate("L1", ["GPU-2"], now=NOW)
    change = store.sync_inventory(
        [GpuInfo(0, "GPU-0", "A6000"), GpuInfo(1, "GPU-1", "A6000"), GpuInfo(2, "GPU-new", "H100")],
        now=LATER,
    )
    assert change.added == ["GPU-new"]
    assert change.vanished == ["GPU-2"]
    by_uuid = {g["uuid"]: g for g in store.gpus()}
    assert by_uuid["GPU-2"]["present"] is False
    assert by_uuid["GPU-new"]["present"] is True
    assert store.get_lease("L1")["gpu_uuids"] == ["GPU-2"]  # still recorded


def test_drained_flag(store):
    store.set_drained("GPU-1", True, by="admin")
    gpu = {g["uuid"]: g for g in store.gpus()}["GPU-1"]
    assert gpu["drained"] is True
    assert gpu["drained_by"] == "admin"


def test_audit_event_commits_with_its_change_or_not_at_all(store):
    _queue(store, "L1", "job-a")
    store.activate("L1", ["GPU-0"], now=NOW, event={"type": "LEASE_GRANTED", "dedupe_key": "L1", "actor_uid": 1000})
    assert [e["event_type"] for e in store.audit_events()] == ["LEASE_GRANTED"]

    _queue(store, "L2", "job-b")
    with pytest.raises(sqlite3.IntegrityError):
        store.activate("L2", ["GPU-1"], now=NOW, event={"type": "LEASE_GRANTED", "dedupe_key": "L1"})
    assert store.get_lease("L2")["state"] == "QUEUED"
    assert store.busy_gpus() == {"GPU-0"}
