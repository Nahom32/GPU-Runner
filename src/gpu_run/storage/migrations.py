"""Versioned, transactional SQLite schema migrations.

:func:`apply` upgrades a connection to :data:`SCHEMA_VERSION` atomically and
idempotently. Each pending schema step executes inside a single savepoint; if
any statement fails the whole step is rolled back and the recorded version is
unchanged, so a partially-migrated database can never be observed.

Version bookkeeping lives in a single-row ``_gpu_run_migrations`` table
(``version``, ``applied_at``). The bookkeeping row is (re)written only after a
fully successful upgrade, which keeps re-runs and crash-mid-upgrade states
consistent.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Sequence

_TRACKING_TABLE = "_gpu_run_migrations"

_SCHEMA_STEPS: tuple[tuple[int, Sequence[str]], ...] = (
    (
        1,
        (
            """
            CREATE TABLE jobs (
                id                TEXT PRIMARY KEY,
                name              TEXT NOT NULL,
                argv_json         TEXT NOT NULL,
                uses_shell        INTEGER NOT NULL,
                state             TEXT NOT NULL,
                cwd               TEXT,
                env_redacted_json TEXT NOT NULL,
                pid               INTEGER,
                process_started_at TEXT,
                boot_id           TEXT,
                submitted_at      TEXT NOT NULL,
                started_at        TEXT,
                finished_at       TEXT,
                exit_code         INTEGER,
                term_signal       INTEGER,
                parent_job_id     TEXT REFERENCES jobs (id),
                stdout_path       TEXT NOT NULL,
                stderr_path       TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE job_state_transitions (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id       TEXT NOT NULL REFERENCES jobs (id),
                from_state   TEXT,
                to_state     TEXT NOT NULL,
                occurred_at  TEXT NOT NULL,
                reason_json  TEXT NOT NULL
            )
            """,
        ),
    ),
    (
        2,
        (
            """
            CREATE TABLE events (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id       TEXT REFERENCES jobs (id),
                event_type   TEXT NOT NULL,
                occurred_at  TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                dedupe_key   TEXT NOT NULL,
                UNIQUE (event_type, dedupe_key)
            )
            """,
            """
            CREATE TABLE metric_samples (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id       TEXT REFERENCES jobs (id),
                device_id    TEXT,
                sampled_at   TEXT NOT NULL,
                attribution  TEXT NOT NULL
                    CHECK (attribution IN ('job', 'device', 'unknown'))
            )
            """,
            """
            CREATE TABLE notification_deliveries (
                id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id           INTEGER NOT NULL REFERENCES events (id),
                provider           TEXT NOT NULL,
                state              TEXT NOT NULL,
                attempt_count      INTEGER NOT NULL DEFAULT 0,
                next_attempt_at    TEXT,
                last_error_redacted TEXT,
                sent_at            TEXT
            )
            """,
        ),
    ),
)

SCHEMA_VERSION = len(_SCHEMA_STEPS)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_tracking_table(conn: sqlite3.Connection) -> None:
    """Create (or leave in place) the single-row version bookkeeping table."""
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS {_TRACKING_TABLE} "
        "(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
    )


def _tracking_table_exists(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (_TRACKING_TABLE,),
    ).fetchone()
    return row is not None


def _latest_version(conn: sqlite3.Connection) -> int:
    if not _tracking_table_exists(conn):
        return 0
    row = conn.execute(f"SELECT MAX(version) FROM {_TRACKING_TABLE}").fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def apply(conn: sqlite3.Connection, *, savepoint: str = "_gpu_run_migration") -> None:
    """Upgrade *conn* to :data:`SCHEMA_VERSION` atomically and idempotently.

    Already-current databases are left untouched. A failed upgrade rolls back to
    the savepoint and re-raises, leaving the schema and recorded version exactly
    as they were before the call.
    """
    applied = _latest_version(conn)
    if applied >= SCHEMA_VERSION:
        return

    conn.execute(f"SAVEPOINT {savepoint}")
    try:
        _ensure_tracking_table(conn)
        for version, statements in _SCHEMA_STEPS:
            if version <= applied:
                continue
            for statement in statements:
                conn.execute(statement)
        conn.execute(f"DELETE FROM {_TRACKING_TABLE}")
        conn.execute(
            f"INSERT INTO {_TRACKING_TABLE} (version, applied_at) VALUES (?, ?)",
            (SCHEMA_VERSION, _utc_now()),
        )
        conn.execute(f"RELEASE {savepoint}")
    except BaseException:
        conn.execute(f"ROLLBACK TO {savepoint}")
        conn.execute(f"RELEASE {savepoint}")
        raise