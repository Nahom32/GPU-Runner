import sqlite3

import pytest

from gpu_run.storage import database, migrations
from gpu_run.storage.repositories import DuplicateEvent, Repository

NOW = "2026-01-01T00:00:00+00:00"


def _job(job_id="job-1", state="SUBMITTED", **overrides):
    record = {
        "id": job_id,
        "name": "test job",
        "argv": ["/bin/true"],
        "uses_shell": False,
        "state": state,
        "cwd": None,
        "env_redacted": {"PATH": "/usr/bin"},
        "stdout_path": "/tmp/out.log",
        "stderr_path": "/tmp/err.log",
    }
    record.update(overrides)
    return record


def test_create_job_roundtrips(tmp_path):
    with Repository.open(tmp_path / "repo.db") as repo:
        job_id = repo.create_job(_job())
        stored = repo.get_job(job_id)
    assert stored["id"] == job_id
    assert stored["name"] == "test job"
    assert stored["argv"] == ["/bin/true"]
    assert stored["uses_shell"] is False
    assert stored["state"] == "SUBMITTED"
    assert stored["cwd"] is None
    assert stored["env_redacted"] == {"PATH": "/usr/bin"}


def test_get_job_missing_returns_none(tmp_path):
    with Repository.open(tmp_path / "repo.db") as repo:
        assert repo.get_job("nope") is None


def test_transition_records_and_updates_state(tmp_path):
    with Repository.open(tmp_path / "repo.db") as repo:
        job_id = repo.create_job(_job(state="SUBMITTED"))
        repo.transition(job_id, "STARTING", reason={"msg": "spawned"}, occurred_at=NOW)
        repo.transition(job_id, "RUNNING", reason={"msg": "heartbeat"}, occurred_at=NOW)
        assert repo.get_job(job_id)["state"] == "RUNNING"
        trans = repo.transitions(job_id)
        assert [t["to_state"] for t in trans] == ["STARTING", "RUNNING"]
        assert trans[0]["from_state"] == "SUBMITTED"
        assert trans[0]["reason"] == {"msg": "spawned"}
        assert trans[1]["from_state"] == "STARTING"


def test_unknown_job_transition_violates_foreign_key(tmp_path):
    with Repository.open(tmp_path / "repo.db") as repo:
        with pytest.raises(sqlite3.IntegrityError):
            repo.transition("missing-job", "RUNNING", reason={}, occurred_at=NOW)


def test_rollback_on_constraint_violation(tmp_path):
    with Repository.open(tmp_path / "repo.db") as repo:
        job_id = repo.create_job(_job())
        with pytest.raises(sqlite3.IntegrityError):
            repo.transition("missing-job", "RUNNING", reason={}, occurred_at=NOW)
        assert repo.get_job(job_id)["state"] == "SUBMITTED"
        assert repo.transitions("missing-job") == []
        repo.transition(job_id, "RUNNING", reason={}, occurred_at=NOW)
        assert repo.get_job(job_id)["state"] == "RUNNING"


def test_event_dedupe_raises_on_duplicate(tmp_path):
    with Repository.open(tmp_path / "repo.db") as repo:
        job_id = repo.create_job(_job())
        repo.insert_event(job_id, "JOB_STARTED", dedupe_key="k", occurred_at=NOW)
        with pytest.raises(DuplicateEvent):
            repo.insert_event(job_id, "JOB_STARTED", dedupe_key="k", occurred_at=NOW)
        assert repo.events(job_id) == ["JOB_STARTED"]


def test_event_dedupe_is_db_level(tmp_path):
    pair = ("JOB_STARTED", "k")
    with database.connect(tmp_path / "repo.db") as conn:
        migrations.apply(conn)
        conn.execute(
            "INSERT INTO events (event_type, occurred_at, payload_json, dedupe_key) "
            "VALUES (?, ?, ?, ?)",
            (pair[0], NOW, "{}", pair[1]),
        )
    with pytest.raises(sqlite3.IntegrityError):
        with database.connect(tmp_path / "repo.db") as conn:
            conn.execute(
                "INSERT INTO events (event_type, occurred_at, payload_json, dedupe_key) "
                "VALUES (?, ?, ?, ?)",
                (pair[0], NOW, "{}", pair[1]),
            )


def test_outbox_insert(tmp_path):
    with Repository.open(tmp_path / "repo.db") as repo:
        job_id = repo.create_job(_job())
        event_id = repo.insert_event(job_id, "JOB_SUCCEEDED", dedupe_key="k2", occurred_at=NOW)
        delivery_id = repo.insert_delivery(
            event_id, provider="telegram", state="PENDING", occurred_at=None
        )
        deliveries = repo.deliveries(event_id)
        assert [d["id"] for d in deliveries] == [delivery_id]
        assert deliveries[0]["provider"] == "telegram"
        assert deliveries[0]["state"] == "PENDING"

def test_create_job_stores_multi_user_fields(tmp_path):
    with Repository.open(tmp_path / "repo.db") as repo:
        repo.create_job(_job(job_id="parent"))
        job_id = repo.create_job(
            _job(
                job_id="child",
                gpus_requested=2,
                gpu_ids_requested=[0, 1],
                limits={"walltime_seconds": 3600},
                env_allowlist=["HF_HOME"],
                parent_job_id="parent",
            )
        )
        stored = repo.get_job(job_id)
    assert stored["gpus_requested"] == 2
    assert stored["gpu_ids_requested"] == [0, 1]
    assert stored["limits"] == {"walltime_seconds": 3600}
    assert stored["env_allowlist"] == ["HF_HOME"]
    assert stored["parent_job_id"] == "parent"
    assert stored["gpu_uuids"] is None
    assert stored["lease_id"] is None


def test_update_job_sets_columns(tmp_path):
    with Repository.open(tmp_path / "repo.db") as repo:
        job_id = repo.create_job(_job())
        repo.update_job(job_id, lease_id="L1", gpu_uuids=["GPU-a"], end_reason="user_stop")
        stored = repo.get_job(job_id)
    assert stored["lease_id"] == "L1"
    assert stored["gpu_uuids"] == ["GPU-a"]
    assert stored["end_reason"] == "user_stop"


def test_update_job_rejects_unknown_columns(tmp_path):
    with Repository.open(tmp_path / "repo.db") as repo:
        job_id = repo.create_job(_job())
        with pytest.raises(ValueError):
            repo.update_job(job_id, state="RUNNING")
        with pytest.raises(ValueError):
            repo.update_job(job_id, **{"name; DROP TABLE jobs": "x"})


def test_transition_applies_updates_and_event_atomically(tmp_path):
    with Repository.open(tmp_path / "repo.db") as repo:
        job_id = repo.create_job(_job())
        repo.transition(
            job_id,
            "STARTING",
            updates={"pid": 42, "started_at": NOW},
            event={"type": "JOB_STARTED", "dedupe_key": f"{job_id}:JOB_STARTED"},
            occurred_at=NOW,
        )
        stored = repo.get_job(job_id)
        assert stored["state"] == "STARTING"
        assert stored["pid"] == 42
        assert repo.events(job_id) == ["JOB_STARTED"]


def test_duplicate_event_rolls_back_the_whole_transition(tmp_path):
    with Repository.open(tmp_path / "repo.db") as repo:
        job_id = repo.create_job(_job())
        repo.insert_event(job_id, "JOB_STARTED", dedupe_key="dup", occurred_at=NOW)
        with pytest.raises(DuplicateEvent):
            repo.transition(
                job_id,
                "STARTING",
                updates={"pid": 42},
                event={"type": "JOB_STARTED", "dedupe_key": "dup"},
                occurred_at=NOW,
            )
        stored = repo.get_job(job_id)
        assert stored["state"] == "SUBMITTED"
        assert stored["pid"] is None
        assert repo.transitions(job_id) == []


def test_find_jobs_by_prefix(tmp_path):
    with Repository.open(tmp_path / "repo.db") as repo:
        repo.create_job(_job(job_id="01AAA"))
        repo.create_job(_job(job_id="01AAB"))
        repo.create_job(_job(job_id="01BBB"))
        assert [j["id"] for j in repo.find_jobs_by_prefix("01AA")] == ["01AAA", "01AAB"]
        assert [j["id"] for j in repo.find_jobs_by_prefix("01B")] == ["01BBB"]
        assert repo.find_jobs_by_prefix("02") == []
        # LIKE wildcards in user input are literal.
        assert repo.find_jobs_by_prefix("%") == []


def test_list_jobs_filters_by_state(tmp_path):
    with Repository.open(tmp_path / "repo.db") as repo:
        repo.create_job(_job(job_id="a", state="RUNNING"))
        repo.create_job(_job(job_id="b", state="SUCCEEDED"))
        assert [j["id"] for j in repo.list_jobs(states=["RUNNING", "QUEUED"])] == ["a"]
        assert [j["id"] for j in repo.list_jobs()] == ["a", "b"]
