"""Transactional CRUD over the storage schema.

All access goes through a :class:`Repository` bound to a single connection
(the supervisor's). Every mutating method runs its statements inside one
transaction: ``jobs`` state and ``job_state_transitions`` are written together,
and a constraint violation rolls back the whole operation.

``event_type``/``dedupe_key`` duplication is enforced by the ``events`` table's
``UNIQUE`` constraint; the database violation is surfaced as the typed
:class:`DuplicateEvent`.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from gpu_run.storage import database, migrations

# Columns stored as JSON, keyed by the field name callers use.
_JSON_FIELDS: dict[str, str] = {
    "gpu_ids_requested": "gpu_ids_requested_json",
    "gpu_uuids": "gpu_uuids_json",
    "limits": "limits_json",
    "env_allowlist": "env_allowlist_json",
}

# Columns that :meth:`Repository.update_job` may set. ``state`` is excluded:
# it changes only through :meth:`Repository.transition`, which records history.
_UPDATABLE_COLUMNS = frozenset(
    {
        "pid",
        "process_started_at",
        "boot_id",
        "started_at",
        "finished_at",
        "exit_code",
        "term_signal",
        "lease_id",
        "scope_unit",
        "queued_at",
        "end_reason",
        *_JSON_FIELDS,
    }
)


class DuplicateEvent(Exception):
    """Raised when an ``(event_type, dedupe_key)`` pair is inserted twice."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dumps(value: object) -> str:
    return json.dumps(value, sort_keys=True)


class Repository:
    """Supervisor-only CRUD against a single SQLite connection."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        # Set by the supervisor: validates and redacts each event as it is
        # written and returns it with the providers to notify, so the
        # notification is queued in the same transaction as the event.
        self.event_hook: Callable[[str, dict[str, Any]], tuple[dict[str, Any], list[str]]] | None = None

    @classmethod
    @contextlib.contextmanager
    def open(cls, path: str | Path, **connect_kwargs: Any):
        """Open the database at *path*, back it up if needed, migrate it, and yield a repository."""
        db_path = Path(path)
        with database.connect(db_path, **connect_kwargs) as conn:
            migrations.upgrade(conn, backup_dir=db_path.parent, db_name=db_path.name)
            yield cls(conn)

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    # ---- jobs ----

    def create_job(
        self,
        record: Mapping[str, Any],
        *,
        occurred_at: str | None = None,
    ) -> str:
        """Insert a job and return its id.

        ``argv`` and ``env_redacted`` are serialized to JSON columns; a job is
        submitted in the ``state`` given by the record.
        """
        job_id = str(record["id"])
        gpu_ids = record.get("gpu_ids_requested")
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO jobs (
                    id, name, argv_json, uses_shell, state, cwd, env_redacted_json,
                    submitted_at, stdout_path, stderr_path, parent_job_id,
                    gpus_requested, gpu_ids_requested_json, limits_json,
                    env_allowlist_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    record["name"],
                    _dumps(record["argv"]),
                    int(bool(record.get("uses_shell", False))),
                    record["state"],
                    record.get("cwd"),
                    _dumps(record.get("env_redacted") or {}),
                    occurred_at or _utc_now(),
                    record["stdout_path"],
                    record["stderr_path"],
                    record.get("parent_job_id"),
                    int(record.get("gpus_requested", 0)),
                    _dumps(list(gpu_ids)) if gpu_ids is not None else None,
                    _dumps(dict(record.get("limits") or {})),
                    _dumps(list(record.get("env_allowlist") or [])),
                ),
            )
        return job_id

    def update_job(self, job_id: str, **fields: Any) -> None:
        """Set non-state columns on a job in one transaction."""
        assignments, values = _assignments(fields)
        if not assignments:
            return
        with self._conn:
            self._conn.execute(
                f"UPDATE jobs SET {assignments} WHERE id = ?", (*values, job_id)
            )

    def delete_unstarted_job(self, job_id: str) -> bool:
        """Delete a job that never left SUBMITTED and has no history (a failed submit)."""
        with self._conn:
            cursor = self._conn.execute(
                """
                DELETE FROM jobs WHERE id = ? AND state = 'SUBMITTED'
                AND NOT EXISTS (SELECT 1 FROM job_state_transitions WHERE job_id = ?)
                AND NOT EXISTS (SELECT 1 FROM events WHERE job_id = ?)
                """,
                (job_id, job_id, job_id),
            )
        return cursor.rowcount == 1

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        cursor = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,))
        row = cursor.fetchone()
        return row_to_job(row, cursor.description) if row else None

    def list_jobs(self, states: Iterable[str] | None = None) -> list[dict[str, Any]]:
        """All jobs in submission order, optionally limited to *states*."""
        if states is None:
            cursor = self._conn.execute("SELECT * FROM jobs ORDER BY submitted_at, id")
        else:
            wanted = [str(state) for state in states]
            if not wanted:
                return []
            marks = ", ".join("?" for _ in wanted)
            cursor = self._conn.execute(
                f"SELECT * FROM jobs WHERE state IN ({marks}) ORDER BY submitted_at, id",
                wanted,
            )
        return [row_to_job(row, cursor.description) for row in cursor.fetchall()]

    def find_jobs_by_prefix(self, prefix: str) -> list[dict[str, Any]]:
        """Jobs whose id starts with *prefix* (compared literally, not as a pattern)."""
        if not prefix:
            return []
        cursor = self._conn.execute(
            "SELECT * FROM jobs WHERE substr(id, 1, ?) = ? ORDER BY id",
            (len(prefix), prefix),
        )
        return [row_to_job(row, cursor.description) for row in cursor.fetchall()]

    def transitions(self, job_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT from_state, to_state, occurred_at, reason_json "
            "FROM job_state_transitions WHERE job_id = ? ORDER BY id",
            (job_id,),
        ).fetchall()
        return [
            {
                "from_state": row[0],
                "to_state": row[1],
                "occurred_at": row[2],
                "reason": json.loads(row[3]),
            }
            for row in rows
        ]

    def transition(
        self,
        job_id: str,
        to_state: str,
        *,
        reason: Mapping[str, Any] | None = None,
        occurred_at: str | None = None,
        updates: Mapping[str, Any] | None = None,
        event: Mapping[str, Any] | None = None,
    ) -> int | None:
        """Record one transition atomically, with optional column updates and an event.

        The transition row, the job's state, any *updates*, and the optional
        *event* (``type``, ``dedupe_key``, optional ``payload``) commit together
        or not at all. Lifecycle validation is the caller's job (the
        supervisor validates through :mod:`gpu_run.lifecycle`). Returns the
        event id when an event was recorded.
        """
        job = self.get_job(job_id)
        from_state = job["state"] if job else None
        when = occurred_at or _utc_now()
        assignments, values = _assignments(dict(updates or {}))
        event_id: int | None = None
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO job_state_transitions
                    (job_id, from_state, to_state, occurred_at, reason_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (job_id, from_state, to_state, when, _dumps(dict(reason or {}))),
            )
            set_clause = "state = ?" + (f", {assignments}" if assignments else "")
            self._conn.execute(
                f"UPDATE jobs SET {set_clause} WHERE id = ?",
                (to_state, *values, job_id),
            )
            if event is not None:
                event_id = self._insert_event_row(
                    job_id,
                    str(event["type"]),
                    dedupe_key=str(event["dedupe_key"]),
                    payload=event.get("payload"),
                    occurred_at=when,
                )
        return event_id

    # ---- events ----

    def insert_event(
        self,
        job_id: str | None,
        event_type: str,
        *,
        dedupe_key: str,
        payload: Mapping[str, Any] | None = None,
        occurred_at: str | None = None,
    ) -> int:
        """Insert an event and return its id, raising :class:`DuplicateEvent` on a duplicate key."""
        with self._conn:
            return self._insert_event_row(
                job_id,
                event_type,
                dedupe_key=dedupe_key,
                payload=payload,
                occurred_at=occurred_at,
            )

    def _insert_event_row(
        self,
        job_id: str | None,
        event_type: str,
        *,
        dedupe_key: str,
        payload: Mapping[str, Any] | None,
        occurred_at: str | None,
    ) -> int:
        """Insert one event (and its queued notifications) inside the caller's transaction."""
        providers: list[str] = []
        body = dict(payload or {})
        if self.event_hook is not None:
            body, providers = self.event_hook(event_type, body)
        payload = body
        try:
            cursor = self._conn.execute(
                """
                INSERT INTO events (job_id, event_type, occurred_at, payload_json, dedupe_key)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    event_type,
                    occurred_at or _utc_now(),
                    _dumps(dict(payload or {})),
                    dedupe_key,
                ),
            )
        except sqlite3.IntegrityError as exc:
            if "UNIQUE" not in str(exc):
                raise
            raise DuplicateEvent(
                f"event {event_type!r} with dedupe_key {dedupe_key!r} already exists"
            ) from exc
        event_id = int(cursor.lastrowid)
        for provider in providers:
            self._conn.execute(
                "INSERT INTO notification_deliveries (event_id, provider, state) VALUES (?, ?, 'PENDING')",
                (event_id, provider),
            )
        return event_id

    def events(self, job_id: str | None) -> list[str]:
        rows = self._conn.execute(
            "SELECT event_type FROM events WHERE job_id IS ? ORDER BY id", (job_id,)
        ).fetchall()
        return [row[0] for row in rows]

    # ---- metrics ----

    def add_metric_sample(self, job_id: str | None, *, sampled_at: str, cpu_percent: float,
                          rss_bytes: int, processes: int) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO metric_samples (job_id, sampled_at, attribution, cpu_percent, rss_bytes, processes) "
                "VALUES (?, ?, 'job', ?, ?, ?)",
                (job_id, sampled_at, cpu_percent, rss_bytes, processes),
            )

    def metric_samples(self, job_id: str, *, limit: int = 500) -> list[dict[str, Any]]:
        """The most recent *limit* samples of a job, oldest first."""
        rows = self._conn.execute(
            "SELECT sampled_at, cpu_percent, rss_bytes, processes FROM ("
            "  SELECT * FROM metric_samples WHERE job_id = ? ORDER BY sampled_at DESC, id DESC LIMIT ?"
            ") ORDER BY sampled_at, id",
            (job_id, limit),
        ).fetchall()
        return [
            {"sampled_at": r[0], "cpu_percent": r[1] or 0.0, "rss_bytes": r[2] or 0, "processes": r[3] or 0}
            for r in rows
        ]

    def prune_metric_samples(self, before: str) -> int:
        with self._conn:
            return self._conn.execute("DELETE FROM metric_samples WHERE sampled_at < ?", (before,)).rowcount

    # ---- notification outbox ----

    def insert_delivery(
        self,
        event_id: int,
        *,
        provider: str,
        state: str,
        occurred_at: str | None = None,
    ) -> int:
        """Enqueue a notification delivery for an event."""
        with self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO notification_deliveries (event_id, provider, state, next_attempt_at)
                VALUES (?, ?, ?, ?)
                """,
                (event_id, provider, state, occurred_at),
            )
        return int(cursor.lastrowid)

    def deliveries(self, event_id: int) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT id, provider, state, attempt_count, next_attempt_at "
            "FROM notification_deliveries WHERE event_id = ? ORDER BY id",
            (event_id,),
        ).fetchall()
        return [
            {
                "id": row[0],
                "provider": row[1],
                "state": row[2],
                "attempt_count": row[3],
                "next_attempt_at": row[4],
            }
            for row in rows
        ]


def row_to_job(
    row: Sequence[Any], description: Sequence[Any] | None
) -> dict[str, Any]:
    """Convert a ``jobs`` row into a dict, deserializing JSON and booleans."""
    columns = [col[0] for col in (description or ())]
    values = list(row)
    record = dict(zip(columns, values))
    record["argv"] = json.loads(record.pop("argv_json"))
    record["env_redacted"] = json.loads(record.pop("env_redacted_json"))
    record["uses_shell"] = bool(record["uses_shell"])
    for field, column in _JSON_FIELDS.items():
        raw = record.pop(column, None)
        record[field] = json.loads(raw) if raw is not None else None
    return record


def _assignments(fields: Mapping[str, Any]) -> tuple[str, list[Any]]:
    """Build a safe ``SET`` clause from allow-listed field names."""
    unknown = set(fields) - _UPDATABLE_COLUMNS
    if unknown:
        raise ValueError(f"cannot update job columns: {sorted(unknown)}")
    parts: list[str] = []
    values: list[Any] = []
    for field, value in fields.items():
        if field in _JSON_FIELDS:
            parts.append(f"{_JSON_FIELDS[field]} = ?")
            values.append(_dumps(value) if value is not None else None)
        else:
            parts.append(f"{field} = ?")
            values.append(value)
    return ", ".join(parts), values