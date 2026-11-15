"""Broker database: GPU inventory, leases, and the audit trail (spec section 9.2).

Only the broker writes this database. Every change runs in one transaction
together with its optional audit event, so the audit trail never disagrees
with the state it describes. Double booking is impossible at the database
level: ``lease_gpus`` has a partial unique index allowing each GPU at most
one active holder.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from gpu_run.monitoring.gpu import GpuInfo
from gpu_run.storage import database, migrations

LIVE_STATES = ("QUEUED", "ACTIVE", "ORPHANED")
HOLDING_STATES = ("ACTIVE", "ORPHANED")

_STEPS: tuple[tuple[int, Sequence[str]], ...] = (
    (
        1,
        (
            """
            CREATE TABLE gpus (
                uuid          TEXT PRIMARY KEY,
                gpu_index     INTEGER NOT NULL,
                model         TEXT NOT NULL,
                memory_bytes  INTEGER NOT NULL DEFAULT 0,
                present       INTEGER NOT NULL DEFAULT 1,
                drained       INTEGER NOT NULL DEFAULT 0,
                drained_by    TEXT,
                drained_at    TEXT,
                first_seen_at TEXT NOT NULL,
                last_seen_at  TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE leases (
                id                       TEXT PRIMARY KEY,
                uid                      INTEGER NOT NULL,
                username                 TEXT NOT NULL,
                job_ref                  TEXT NOT NULL,
                job_name                 TEXT NOT NULL DEFAULT '',
                gpus_requested           INTEGER NOT NULL,
                gpu_uuids_requested_json TEXT,
                state                    TEXT NOT NULL,
                limits_json              TEXT NOT NULL DEFAULT '{}',
                policy_hash              TEXT,
                requested_at             TEXT NOT NULL,
                granted_at               TEXT,
                ended_at                 TEXT,
                walltime_deadline        TEXT,
                last_heartbeat_at        TEXT,
                boot_id                  TEXT NOT NULL,
                end_reason               TEXT
            )
            """,
            "CREATE INDEX leases_state ON leases (state, requested_at)",
            # One live lease per job: re-requests after a reconnect find it.
            """
            CREATE UNIQUE INDEX leases_live_job ON leases (uid, job_ref)
            WHERE state IN ('QUEUED', 'ACTIVE', 'ORPHANED')
            """,
            """
            CREATE TABLE lease_gpus (
                lease_id TEXT NOT NULL REFERENCES leases (id),
                gpu_uuid TEXT NOT NULL REFERENCES gpus (uuid),
                active   INTEGER NOT NULL DEFAULT 1,
                PRIMARY KEY (lease_id, gpu_uuid)
            )
            """,
            # The double-booking guard (spec section 9.2).
            "CREATE UNIQUE INDEX lease_gpus_one_holder ON lease_gpus (gpu_uuid) WHERE active = 1",
            """
            CREATE TABLE audit_events (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                occurred_at    TEXT NOT NULL,
                event_type     TEXT NOT NULL,
                actor_uid      INTEGER,
                actor_username TEXT,
                lease_id       TEXT,
                payload_json   TEXT NOT NULL,
                dedupe_key     TEXT NOT NULL,
                UNIQUE (event_type, dedupe_key)
            )
            """,
            """
            CREATE TABLE policy_versions (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                hash           TEXT NOT NULL,
                loaded_at      TEXT NOT NULL,
                loaded_by      TEXT,
                path           TEXT NOT NULL,
                accepted       INTEGER NOT NULL,
                error_redacted TEXT
            )
            """,
            """
            CREATE TABLE gpu_samples (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                gpu_uuid            TEXT NOT NULL,
                sampled_at          TEXT NOT NULL,
                lease_id            TEXT,
                utilization_percent REAL,
                memory_used         INTEGER,
                memory_total        INTEGER,
                temperature_c       REAL,
                power_watts         REAL
            )
            """,
            """
            CREATE TABLE notification_deliveries (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id            INTEGER NOT NULL REFERENCES audit_events (id),
                provider            TEXT NOT NULL,
                state               TEXT NOT NULL,
                attempt_count       INTEGER NOT NULL DEFAULT 0,
                next_attempt_at     TEXT,
                last_error_redacted TEXT,
                sent_at             TEXT
            )
            """,
        ),
    ),
)

_STEPS = _STEPS + (
    (
        2,
        (
            # Why a running lease is being stopped (admin_kill, preempted), so its
            # release is recorded with that reason; and when it was preempted, which
            # places the job's copy in the queue.
            "ALTER TABLE leases ADD COLUMN pending_reason TEXT",
            "ALTER TABLE leases ADD COLUMN pending_at TEXT",
            "CREATE INDEX audit_events_time ON audit_events (occurred_at)",
        ),
    ),
    (
        3,
        (
            "CREATE UNIQUE INDEX notification_deliveries_once ON notification_deliveries (event_id, provider)",
            "CREATE INDEX notification_deliveries_due ON notification_deliveries (state, next_attempt_at)",
        ),
    ),
)

BROKER_SCHEMA = migrations.Schema("_gpu_broker_migrations", _STEPS)


class DoubleBooking(Exception):
    """Raised when a grant would give a GPU a second active holder."""


@dataclass(frozen=True)
class InventoryChange:
    added: list[str]
    vanished: list[str]
    returned: list[str]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True)


class BrokerStore:
    """Broker-only access to its SQLite database."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        # Set by the broker: validates and redacts each event and returns the
        # providers to notify, queued in the same transaction as the event.
        self.event_hook: Callable[[str, dict[str, Any]], tuple[dict[str, Any], list[str]]] | None = None

    @classmethod
    @contextlib.contextmanager
    def open(cls, path: str | Path, **connect_kwargs: Any) -> Iterator["BrokerStore"]:
        db_path = Path(path)
        with database.connect(db_path, **connect_kwargs) as conn:
            migrations.upgrade(conn, backup_dir=db_path.parent, db_name=db_path.name, schema=BROKER_SCHEMA)
            yield cls(conn)

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    # ---- inventory ----

    def sync_inventory(self, devices: Iterable[GpuInfo], *, now: str | None = None) -> InventoryChange:
        """Record the devices NVML reports. Missing GPUs are flagged, never deleted."""
        when = now or _utc_now()
        seen = {device.uuid: device for device in devices}
        known = {row["uuid"]: row for row in self.gpus()}
        added = sorted(uuid for uuid in seen if uuid not in known)
        vanished = sorted(uuid for uuid, row in known.items() if row["present"] and uuid not in seen)
        returned = sorted(uuid for uuid, row in known.items() if not row["present"] and uuid in seen)
        with self._conn:
            for device in seen.values():
                self._conn.execute(
                    """
                    INSERT INTO gpus (uuid, gpu_index, model, memory_bytes, present, first_seen_at, last_seen_at)
                    VALUES (?, ?, ?, ?, 1, ?, ?)
                    ON CONFLICT (uuid) DO UPDATE SET
                        gpu_index = excluded.gpu_index, model = excluded.model,
                        memory_bytes = excluded.memory_bytes, present = 1,
                        last_seen_at = excluded.last_seen_at
                    """,
                    (device.uuid, device.index, device.name, device.memory_total, when, when),
                )
            for uuid in vanished:
                self._conn.execute("UPDATE gpus SET present = 0 WHERE uuid = ?", (uuid,))
        return InventoryChange(added=added, vanished=vanished, returned=returned)

    def gpus(self) -> list[dict[str, Any]]:
        cursor = self._conn.execute("SELECT * FROM gpus ORDER BY present DESC, gpu_index, uuid")
        rows = [_row(cursor, row) for row in cursor.fetchall()]
        for row in rows:
            row["present"] = bool(row["present"])
            row["drained"] = bool(row["drained"])
        return rows

    def set_drained(self, uuid: str, drained: bool, *, by: str | None, now: str | None = None,
                    event: Mapping[str, Any] | None = None) -> None:
        with self._conn:
            self._conn.execute(
                "UPDATE gpus SET drained = ?, drained_by = ?, drained_at = ? WHERE uuid = ?",
                (int(drained), by if drained else None, (now or _utc_now()) if drained else None, uuid),
            )
            self._event(event, now)

    # ---- leases ----

    def add_queued(self, record: Mapping[str, Any], *, event: Mapping[str, Any] | None = None) -> None:
        requested = record.get("gpu_uuids_requested")
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO leases (id, uid, username, job_ref, job_name, gpus_requested,
                    gpu_uuids_requested_json, state, limits_json, requested_at, boot_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'QUEUED', ?, ?, ?)
                """,
                (
                    record["id"],
                    record["uid"],
                    record["username"],
                    record["job_ref"],
                    record.get("job_name", ""),
                    record["gpus_requested"],
                    _dumps(list(requested)) if requested is not None else None,
                    _dumps(dict(record.get("limits") or {})),
                    record["requested_at"],
                    record["boot_id"],
                ),
            )
            self._event(event, record["requested_at"])

    def activate(self, lease_id: str, gpu_uuids: Sequence[str], *, now: str | None = None,
                 boot_id: str | None = None, limits: Mapping[str, Any] | None = None,
                 event: Mapping[str, Any] | None = None) -> None:
        """Grant *gpu_uuids* to a lease. Raises :class:`DoubleBooking` if any is held."""
        when = now or _utc_now()
        try:
            with self._conn:
                for uuid in gpu_uuids:
                    self._conn.execute(
                        "INSERT INTO lease_gpus (lease_id, gpu_uuid, active) VALUES (?, ?, 1) "
                        "ON CONFLICT (lease_id, gpu_uuid) DO UPDATE SET active = 1",
                        (lease_id, uuid),
                    )
                self._conn.execute(
                    "UPDATE leases SET state = 'ACTIVE', granted_at = COALESCE(granted_at, ?), "
                    "last_heartbeat_at = ?, boot_id = COALESCE(?, boot_id), "
                    "ended_at = NULL, end_reason = NULL WHERE id = ?",
                    (when, when, boot_id, lease_id),
                )
                if limits is not None:
                    self._conn.execute(
                        "UPDATE leases SET limits_json = ? WHERE id = ?", (_dumps(dict(limits)), lease_id)
                    )
                self._event(event, when)
        except sqlite3.IntegrityError as exc:
            if "lease_gpus" in str(exc):
                raise DoubleBooking(f"a GPU in {list(gpu_uuids)} already has an active lease") from exc
            raise

    def end_lease(self, lease_id: str, state: str, *, reason: str, now: str | None = None,
                  event: Mapping[str, Any] | None = None) -> None:
        """Move a lease to a terminal state and free its GPUs."""
        when = now or _utc_now()
        with self._conn:
            self._conn.execute(
                "UPDATE leases SET state = ?, ended_at = ?, end_reason = ? WHERE id = ?",
                (state, when, reason, lease_id),
            )
            self._conn.execute("UPDATE lease_gpus SET active = 0 WHERE lease_id = ?", (lease_id,))
            self._event(event, when)

    def set_state(self, lease_id: str, state: str, *, now: str | None = None,
                  event: Mapping[str, Any] | None = None) -> None:
        """Change a non-terminal state (ACTIVE <-> ORPHANED) without touching its GPUs."""
        when = now or _utc_now()
        with self._conn:
            self._conn.execute("UPDATE leases SET state = ? WHERE id = ?", (state, lease_id))
            if state == "ACTIVE":
                self._conn.execute("UPDATE leases SET last_heartbeat_at = ? WHERE id = ?", (when, lease_id))
            self._event(event, when)

    def heartbeat(self, uid: int, lease_ids: Iterable[str], *, now: str | None = None) -> None:
        ids = list(lease_ids)
        if not ids:
            return
        marks = ", ".join("?" for _ in ids)
        with self._conn:
            self._conn.execute(
                f"UPDATE leases SET last_heartbeat_at = ? WHERE uid = ? AND id IN ({marks}) "
                "AND state IN ('ACTIVE', 'ORPHANED')",
                (now or _utc_now(), uid, *ids),
            )

    def refresh_heartbeats(self, *, now: str | None = None) -> None:
        """Give every holding lease a fresh heartbeat (used after a broker restart)."""
        with self._conn:
            self._conn.execute(
                "UPDATE leases SET last_heartbeat_at = ? WHERE state IN ('ACTIVE', 'ORPHANED')",
                (now or _utc_now(),),
            )

    def get_lease(self, lease_id: str) -> dict[str, Any] | None:
        cursor = self._conn.execute("SELECT * FROM leases WHERE id = ?", (lease_id,))
        row = cursor.fetchone()
        return self._lease(cursor, row) if row else None

    def set_pending(self, lease_id: str, reason: str, *, now: str | None = None,
                    event: Mapping[str, Any] | None = None) -> None:
        when = now or _utc_now()
        with self._conn:
            self._conn.execute(
                "UPDATE leases SET pending_reason = ?, pending_at = ? WHERE id = ?", (reason, when, lease_id)
            )
            self._event(event, when)

    def find_live_job(self, job_ref: str) -> dict[str, Any] | None:
        """The live lease for a job id, whoever owns it (job ids are unique)."""
        cursor = self._conn.execute(
            "SELECT * FROM leases WHERE job_ref = ? AND state IN ('QUEUED', 'ACTIVE', 'ORPHANED')", (job_ref,)
        )
        row = cursor.fetchone()
        return self._lease(cursor, row) if row else None

    def latest_lease(self, uid: int, job_ref: str) -> dict[str, Any] | None:
        cursor = self._conn.execute(
            "SELECT * FROM leases WHERE uid = ? AND job_ref = ? ORDER BY requested_at DESC, rowid DESC LIMIT 1",
            (uid, job_ref),
        )
        row = cursor.fetchone()
        return self._lease(cursor, row) if row else None

    def find_live(self, uid: int, job_ref: str) -> dict[str, Any] | None:
        cursor = self._conn.execute(
            "SELECT * FROM leases WHERE uid = ? AND job_ref = ? AND state IN ('QUEUED', 'ACTIVE', 'ORPHANED')",
            (uid, job_ref),
        )
        row = cursor.fetchone()
        return self._lease(cursor, row) if row else None

    def live_leases(self) -> list[dict[str, Any]]:
        cursor = self._conn.execute(
            "SELECT * FROM leases WHERE state IN ('QUEUED', 'ACTIVE', 'ORPHANED') ORDER BY requested_at, id"
        )
        return [self._lease(cursor, row) for row in cursor.fetchall()]

    def busy_gpus(self) -> set[str]:
        return {row[0] for row in self._conn.execute("SELECT gpu_uuid FROM lease_gpus WHERE active = 1")}

    def _lease(self, cursor: sqlite3.Cursor, row: Sequence[Any]) -> dict[str, Any]:
        lease = _row(cursor, row)
        raw = lease.pop("gpu_uuids_requested_json")
        lease["gpu_uuids_requested"] = json.loads(raw) if raw is not None else None
        lease["limits"] = json.loads(lease.pop("limits_json"))
        lease["gpu_uuids"] = [
            r[0]
            for r in self._conn.execute(
                "SELECT gpu_uuid FROM lease_gpus WHERE lease_id = ? ORDER BY rowid", (lease["id"],)
            )
        ]
        return lease

    # ---- GPU samples ----

    def add_gpu_samples(self, rows: Iterable[Mapping[str, Any]]) -> None:
        with self._conn:
            self._conn.executemany(
                "INSERT INTO gpu_samples (gpu_uuid, sampled_at, lease_id, utilization_percent, memory_used, "
                "memory_total, temperature_c, power_watts) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (r["gpu_uuid"], r["sampled_at"], r.get("lease_id"), r.get("utilization_percent"),
                     r.get("memory_used"), r.get("memory_total"), r.get("temperature_c"), r.get("power_watts"))
                    for r in rows
                ],
            )

    def gpu_samples_for_job(self, job_ref: str, *, limit: int = 2000) -> list[dict[str, Any]]:
        """Samples taken while any of the job's leases held the GPU, oldest first."""
        cursor = self._conn.execute(
            "SELECT * FROM ("
            "  SELECT s.*, g.gpu_index FROM gpu_samples s"
            "  JOIN leases l ON l.id = s.lease_id"
            "  LEFT JOIN gpus g ON g.uuid = s.gpu_uuid"
            "  WHERE l.job_ref = ? ORDER BY s.sampled_at DESC, s.id DESC LIMIT ?"
            ") ORDER BY sampled_at, id",
            (job_ref, limit),
        )
        return [_row(cursor, row) for row in cursor.fetchall()]

    def leases_for_job(self, job_ref: str) -> list[dict[str, Any]]:
        cursor = self._conn.execute("SELECT * FROM leases WHERE job_ref = ? ORDER BY requested_at", (job_ref,))
        return [self._lease(cursor, row) for row in cursor.fetchall()]

    def prune_gpu_samples(self, before: str) -> int:
        with self._conn:
            return self._conn.execute("DELETE FROM gpu_samples WHERE sampled_at < ?", (before,)).rowcount

    # ---- policy versions ----

    def record_policy_version(self, *, hash: str, path: str, accepted: bool, loaded_by: str | None,
                              error: str | None = None, event: Mapping[str, Any] | None = None,
                              now: str | None = None) -> None:
        when = now or _utc_now()
        with self._conn:
            self._conn.execute(
                "INSERT INTO policy_versions (hash, loaded_at, loaded_by, path, accepted, error_redacted) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (hash, when, loaded_by, path, int(accepted), error),
            )
            self._event(event, when)

    def policy_versions(self) -> list[dict[str, Any]]:
        cursor = self._conn.execute("SELECT * FROM policy_versions ORDER BY id")
        rows = [_row(cursor, row) for row in cursor.fetchall()]
        for row in rows:
            row["accepted"] = bool(row["accepted"])
        return rows

    # ---- audit ----

    def record_event(self, event: Mapping[str, Any], *, now: str | None = None) -> None:
        with self._conn:
            self._event(event, now)

    def audit_events(self, *, lease_id: str | None = None, since: str | None = None,
                     limit: int | None = None) -> list[dict[str, Any]]:
        clauses, args = [], []
        if lease_id is not None:
            clauses.append("lease_id = ?")
            args.append(lease_id)
        if since is not None:
            clauses.append("occurred_at >= ?")
            args.append(since)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        if limit is not None:
            # The most recent *limit* events, still in chronological order.
            cursor = self._conn.execute(
                f"SELECT * FROM (SELECT * FROM audit_events{where} ORDER BY id DESC LIMIT ?) ORDER BY id",
                (*args, limit),
            )
        else:
            cursor = self._conn.execute(f"SELECT * FROM audit_events{where} ORDER BY id", args)
        events = [_row(cursor, row) for row in cursor.fetchall()]
        for event in events:
            event["payload"] = json.loads(event.pop("payload_json"))
        return events

    def _event(self, event: Mapping[str, Any] | None, now: str | None) -> None:
        """Insert an audit event inside the caller's transaction."""
        if event is None:
            return
        payload = dict(event.get("payload") or {})
        providers: list[str] = []
        if self.event_hook is not None:
            payload, providers = self.event_hook(event["type"], payload)
        cursor = self._conn.execute(
            """
            INSERT INTO audit_events (occurred_at, event_type, actor_uid, actor_username,
                lease_id, payload_json, dedupe_key)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now or _utc_now(),
                event["type"],
                event.get("actor_uid"),
                event.get("actor_username"),
                event.get("lease_id"),
                _dumps(payload),
                event["dedupe_key"],
            ),
        )
        for provider in providers:
            self._conn.execute(
                "INSERT INTO notification_deliveries (event_id, provider, state) VALUES (?, ?, 'PENDING')",
                (cursor.lastrowid, provider),
            )


def _row(cursor: sqlite3.Cursor, row: Sequence[Any]) -> dict[str, Any]:
    return dict(zip([col[0] for col in cursor.description], row))
