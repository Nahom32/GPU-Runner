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
from typing import Any, Mapping, Sequence

from gpu_run.storage import database, migrations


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

    @classmethod
    @contextlib.contextmanager
    def open(cls, path: str | Path):
        """Open the database at *path*, migrate it, and yield a repository."""
        with database.connect(path) as conn:
            migrations.apply(conn)
            yield cls(conn)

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
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO jobs (
                    id, name, argv_json, uses_shell, state, cwd, env_redacted_json,
                    submitted_at, stdout_path, stderr_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                ),
            )
        return job_id

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        cursor = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,))
        row = cursor.fetchone()
        return row_to_job(row, cursor.description) if row else None

    def list_jobs(self) -> list[dict[str, Any]]:
        cursor = self._conn.execute("SELECT * FROM jobs ORDER BY submitted_at")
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
    ) -> None:
        """Record one validated transition and update the job's stored state atomically."""
        from_state = self.get_job(job_id)["state"] if self.get_job(job_id) else None
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO job_state_transitions
                    (job_id, from_state, to_state, occurred_at, reason_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    from_state,
                    to_state,
                    occurred_at or _utc_now(),
                    _dumps(dict(reason or {})),
                ),
            )
            self._conn.execute("UPDATE jobs SET state = ? WHERE id = ?", (to_state, job_id))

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
        try:
            with self._conn:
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
            raise DuplicateEvent(
                f"event {event_type!r} with dedupe_key {dedupe_key!r} already exists"
            ) from exc
        return int(cursor.lastrowid)

    def events(self, job_id: str | None) -> list[str]:
        rows = self._conn.execute(
            "SELECT event_type FROM events WHERE job_id IS ? ORDER BY id", (job_id,)
        ).fetchall()
        return [row[0] for row in rows]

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
    return record