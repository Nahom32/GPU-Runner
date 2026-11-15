"""The transactional notification outbox (spec section 5.10).

Deliveries are queued by the store's event hook in the same transaction
as their event, so a state change and its notification commit together.
:class:`Outbox` then delivers them, works against either daemon's
database (the supervisor's ``events`` or the broker's ``audit_events``),
and never touches job or lease state:

- due ``PENDING`` deliveries are marked ``SENDING`` and sent;
- success marks them ``SENT`` (a unique index allows one delivery per
  event and provider);
- a retryable failure schedules the next attempt with exponential backoff
  and jitter (or the provider's ``retry_after``, if longer);
- a permanent failure, or the last allowed attempt, marks them ``DEAD``
  and calls ``on_dead`` once;
- a delivery left ``SENDING`` by a crash is retried after a restart
  (:meth:`recover`). That one message may be sent twice, never more.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Mapping

from gpu_run.config import redact
from gpu_run.notifications.base import DeliveryError, Provider
from gpu_run.notifications.messages import render

log = logging.getLogger("gpu_run.notifications")

SEND_TIMEOUT_SECONDS = 20.0


@dataclass(frozen=True)
class Backoff:
    base: float = 5.0
    cap: float = 3600.0
    jitter: float = 0.5  # +/- this fraction

    def delay(self, attempt: int, rng: random.Random) -> float:
        raw = min(self.base * 2 ** max(attempt - 1, 0), self.cap)
        return raw * rng.uniform(1 - self.jitter, 1 + self.jitter)


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


class Outbox:
    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        events_table: str,
        providers: Mapping[str, Provider],
        max_attempts: int,
        secrets: Iterable[str],
        backoff: Backoff = Backoff(),
        rng: random.Random | None = None,
        clock: Callable[[], float] = time.time,
        on_dead: Callable[[dict[str, Any], str], None] | None = None,
        send_timeout: float = SEND_TIMEOUT_SECONDS,
    ) -> None:
        if events_table not in ("events", "audit_events"):
            raise ValueError(f"unknown events table {events_table!r}")
        self._conn = conn
        self._events = events_table
        self.providers = dict(providers)
        self.max_attempts = max_attempts
        self._secrets = [s for s in secrets if s]
        self.backoff = backoff
        self._rng = rng or random.Random()
        self._clock = clock
        self._on_dead = on_dead
        self._send_timeout = send_timeout

    def recover(self) -> int:
        """Return deliveries interrupted mid-send to the queue."""
        with self._conn:
            return self._conn.execute(
                "UPDATE notification_deliveries SET state = 'PENDING' WHERE state = 'SENDING'"
            ).rowcount

    def _due(self, limit: int) -> list[dict[str, Any]]:
        cursor = self._conn.execute(
            f"SELECT d.id, d.event_id, d.provider, d.attempt_count, e.event_type, e.payload_json "
            f"FROM notification_deliveries d JOIN {self._events} e ON e.id = d.event_id "
            "WHERE d.state = 'PENDING' AND (d.next_attempt_at IS NULL OR d.next_attempt_at <= ?) "
            "ORDER BY d.id LIMIT ?",
            (_iso(self._clock()), limit),
        )
        columns = [c[0] for c in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]

    def _set(self, delivery_id: int, **fields: Any) -> None:
        assignments = ", ".join(f"{key} = ?" for key in fields)
        with self._conn:
            self._conn.execute(
                f"UPDATE notification_deliveries SET {assignments} WHERE id = ?", (*fields.values(), delivery_id)
            )

    async def drain_once(self, limit: int = 20) -> int:
        """Attempt every due delivery once; return how many were sent."""
        sent = 0
        for delivery in self._due(limit):
            if await self._attempt(delivery):
                sent += 1
        return sent

    async def _attempt(self, delivery: dict[str, Any]) -> bool:
        provider = self.providers.get(delivery["provider"])
        attempts = delivery["attempt_count"] + 1
        if provider is None:
            self._dead(delivery, attempts, f"provider {delivery['provider']!r} is not configured")
            return False
        self._set(delivery["id"], state="SENDING")
        text = render(delivery["event_type"], json.loads(delivery["payload_json"]))
        try:
            await asyncio.wait_for(provider.send(text), self._send_timeout)
        except asyncio.TimeoutError:
            return self._failed(delivery, attempts, DeliveryError("the provider did not answer in time"))
        except DeliveryError as exc:
            return self._failed(delivery, attempts, exc)
        except Exception as exc:  # a provider bug must not stop the outbox
            return self._failed(delivery, attempts, DeliveryError(f"unexpected error: {exc}"))
        self._set(delivery["id"], state="SENT", attempt_count=attempts, sent_at=_iso(self._clock()),
                  last_error_redacted=None)
        return True

    def _failed(self, delivery: dict[str, Any], attempts: int, exc: DeliveryError) -> bool:
        message = redact(str(exc), self._secrets)
        if not exc.retryable or attempts >= self.max_attempts:
            self._dead(delivery, attempts, message)
            return False
        delay = self.backoff.delay(attempts, self._rng)
        if exc.retry_after is not None:
            delay = max(delay, exc.retry_after)
        self._set(delivery["id"], state="PENDING", attempt_count=attempts,
                  next_attempt_at=_iso(self._clock() + delay), last_error_redacted=message)
        log.warning("notification %s via %s failed (attempt %d); retrying in %.0fs: %s",
                    delivery["id"], delivery["provider"], attempts, delay, message)
        return False

    def _dead(self, delivery: dict[str, Any], attempts: int, message: str) -> None:
        self._set(delivery["id"], state="DEAD", attempt_count=attempts, last_error_redacted=message)
        log.error("notification %s via %s failed for good: %s", delivery["id"], delivery["provider"], message)
        if self._on_dead is not None:
            try:
                self._on_dead(delivery, message)
            except Exception:
                log.exception("could not record the failed notification %s", delivery["id"])
