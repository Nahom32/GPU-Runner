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
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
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
    (
        3,
        (
            # Multi-user design (spec section 9.1): GPU requests, broker
            # leases, effective limits, and the reason a job ended.
            "ALTER TABLE jobs ADD COLUMN gpus_requested INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE jobs ADD COLUMN gpu_ids_requested_json TEXT",
            "ALTER TABLE jobs ADD COLUMN lease_id TEXT",
            "ALTER TABLE jobs ADD COLUMN gpu_uuids_json TEXT",
            "ALTER TABLE jobs ADD COLUMN limits_json TEXT NOT NULL DEFAULT '{}'",
            "ALTER TABLE jobs ADD COLUMN scope_unit TEXT",
            "ALTER TABLE jobs ADD COLUMN queued_at TEXT",
            "ALTER TABLE jobs ADD COLUMN end_reason TEXT",
            "ALTER TABLE jobs ADD COLUMN env_allowlist_json TEXT NOT NULL DEFAULT '[]'",
            "CREATE INDEX jobs_state ON jobs (state)",
        ),
    ),
    (
        4,
        (
            # Process-tree metrics (spec section 5.9).
            "ALTER TABLE metric_samples ADD COLUMN cpu_percent REAL",
            "ALTER TABLE metric_samples ADD COLUMN rss_bytes INTEGER",
            "ALTER TABLE metric_samples ADD COLUMN processes INTEGER",
            "CREATE INDEX metric_samples_job_time ON metric_samples (job_id, sampled_at)",
        ),
    ),
    (
        5,
        (
            # One delivery per event and provider; and the outbox's work queue.
            "CREATE UNIQUE INDEX notification_deliveries_once ON notification_deliveries (event_id, provider)",
            "CREATE INDEX notification_deliveries_due ON notification_deliveries (state, next_attempt_at)",
        ),
    ),
)

SCHEMA_VERSION = len(_SCHEMA_STEPS)


@dataclass(frozen=True)
class Schema:
    """A versioned schema: ordered steps plus the table that records the version."""

    tracking_table: str
    steps: tuple[tuple[int, Sequence[str]], ...]

    @property
    def version(self) -> int:
        return len(self.steps)


SUPERVISOR_SCHEMA = Schema(_TRACKING_TABLE, _SCHEMA_STEPS)


class MigrationError(Exception):
    """Raised when a migration cannot run safely (for example, the backup failed)."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_tracking_table(conn: sqlite3.Connection, table: str) -> None:
    """Create (or leave in place) the single-row version bookkeeping table."""
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS {table} "
        "(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
    )


def _tracking_table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table,),
    ).fetchone()
    return row is not None


def current_version(conn: sqlite3.Connection, *, schema: Schema = SUPERVISOR_SCHEMA) -> int:
    """The schema version recorded in *conn* (0 for an empty database)."""
    if not _tracking_table_exists(conn, schema.tracking_table):
        return 0
    row = conn.execute(f"SELECT MAX(version) FROM {schema.tracking_table}").fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def apply(
    conn: sqlite3.Connection,
    *,
    target_version: int | None = None,
    schema: Schema = SUPERVISOR_SCHEMA,
    savepoint: str = "_gpu_run_migration",
) -> None:
    """Upgrade *conn* to *target_version* atomically and idempotently.

    Already-current databases are left untouched. A failed upgrade rolls back to
    the savepoint and re-raises, leaving the schema and recorded version exactly
    as they were before the call.
    """
    if target_version is None:
        target_version = schema.version
    if not 0 < target_version <= schema.version:
        raise MigrationError(f"unknown schema version {target_version}")
    applied = current_version(conn, schema=schema)
    if applied >= target_version:
        return

    table = schema.tracking_table
    conn.execute(f"SAVEPOINT {savepoint}")
    try:
        _ensure_tracking_table(conn, table)
        for version, statements in schema.steps:
            if version <= applied or version > target_version:
                continue
            for statement in statements:
                conn.execute(statement)
        conn.execute(f"DELETE FROM {table}")
        conn.execute(
            f"INSERT INTO {table} (version, applied_at) VALUES (?, ?)",
            (target_version, _utc_now()),
        )
        conn.execute(f"RELEASE {savepoint}")
    except BaseException:
        conn.execute(f"ROLLBACK TO {savepoint}")
        conn.execute(f"RELEASE {savepoint}")
        raise

def backup(conn: sqlite3.Connection, destination: str | Path) -> Path:
    """Copy *conn* to *destination* with SQLite's online backup API.

    Never copy a live WAL database file directly: the backup API produces a
    consistent snapshot. Raises :class:`MigrationError` on failure and removes
    any partial file.
    """
    target = Path(destination)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        dest = sqlite3.connect(str(target))
        try:
            conn.backup(dest)
        finally:
            dest.close()
    except (OSError, sqlite3.Error) as exc:
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        raise MigrationError(f"database backup to {target} failed: {exc}") from exc
    return target


def upgrade(
    conn: sqlite3.Connection,
    *,
    backup_dir: str | Path,
    db_name: str,
    schema: Schema = SUPERVISOR_SCHEMA,
) -> Path | None:
    """Back up an existing database, then migrate it to :data:`SCHEMA_VERSION`.

    A fresh (version 0) or already-current database is migrated without a
    backup. Returns the backup path, or None when no backup was needed. If the
    backup fails, the migration does not run.
    """
    applied = current_version(conn, schema=schema)
    backup_path: Path | None = None
    if 0 < applied < schema.version:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup_path = backup(conn, Path(backup_dir) / f"{db_name}.v{applied}-{stamp}.bak")
    apply(conn, schema=schema)
    return backup_path
