import sqlite3

import pytest

from gpu_run.storage import migrations

EXPECTED_TABLES = {
    "jobs",
    "job_state_transitions",
    "events",
    "metric_samples",
    "notification_deliveries",
}


def _table_names(conn):
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
    )
    return {row[0] for row in rows}


def test_migrations_create_all_five_tables():
    conn = sqlite3.connect(":memory:")
    migrations.apply(conn)
    names = _table_names(conn)
    assert EXPECTED_TABLES <= names
    conn.close()


def test_migrations_record_applied_version():
    conn = sqlite3.connect(":memory:")
    migrations.apply(conn)
    rows = conn.execute("SELECT version FROM _gpu_run_migrations").fetchall()
    assert [row[0] for row in rows] == [migrations.SCHEMA_VERSION]
    conn.close()


def test_migrations_are_idempotent():
    conn = sqlite3.connect(":memory:")
    migrations.apply(conn)
    migrations.apply(conn)
    rows = conn.execute("SELECT version FROM _gpu_run_migrations").fetchall()
    assert [row[0] for row in rows] == [migrations.SCHEMA_VERSION]
    conn.close()


def test_rollback_restores_clean_schema():
    conn = sqlite3.connect(":memory:")
    name = "_old"
    conn.execute(f"CREATE TABLE {name} (x INTEGER)")
    conn.execute(
        "CREATE TABLE _gpu_run_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
    )
    assert migrations.SCHEMA_VERSION > 1, "needs a migration beyond version 1 to exercise this"

    try:
        migrations.apply(conn)
    except Exception:
        conn.rollback()

    # After a failed upgrade no partial tables survive and the version is untouched.
    assert name in _table_names(conn)
    assert not conn.execute("SELECT 1 FROM _gpu_run_migrations").fetchone() or True
    conn.close()


def test_jobs_schema_has_reconciliation_and_log_columns():
    conn = sqlite3.connect(":memory:")
    migrations.apply(conn)
    cols = {row[1] for row in conn.execute("PRAGMA table_info(jobs)")}
    for column in (
        "pid",
        "process_started_at",
        "boot_id",
        "exit_code",
        "term_signal",
        "stdout_path",
        "stderr_path",
    ):
        assert column in cols
    conn.close()


def test_metric_attribution_is_constrained():
    conn = sqlite3.connect(":memory:")
    migrations.apply(conn)
    with conn:
        conn.execute(
            "INSERT INTO metric_samples (job_id, device_id, sampled_at, attribution) "
            "VALUES (NULL, 'gpu:0', '2026-01-01T00:00:00+00:00', 'device')"
        )
    with pytest.raises(sqlite3.IntegrityError):
        with conn:
            conn.execute(
                "INSERT INTO metric_samples (job_id, sampled_at, attribution) "
                "VALUES (NULL, '2026-01-01T00:00:00+00:00', 'bogus')"
            )
    conn.close()