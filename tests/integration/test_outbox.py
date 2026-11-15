"""The notification outbox (spec section 5.10)."""

from __future__ import annotations

import asyncio
import random
import sqlite3
from datetime import datetime, timezone

import pytest

from gpu_run.notifications.base import DeliveryError
from gpu_run.notifications.outbox import Backoff, Outbox
from gpu_run.storage.repositories import Repository
from support import submit, wait_for_state, wait_until


class FakeProvider:
    name = "fake"

    def __init__(self, failures=0, error=None):
        self.sent: list[str] = []
        self.failures = failures
        self.error = error or DeliveryError("temporarily unavailable")

    async def send(self, text: str) -> None:
        if self.failures:
            self.failures -= 1
            raise self.error
        self.sent.append(text)


JOB = {"id": "01JOB", "name": "train", "argv": ["x"], "state": "RUNNING", "stdout_path": "/o", "stderr_path": "/e"}


@pytest.fixture
def repo(tmp_path):
    with Repository.open(tmp_path / "db.sqlite") as r:
        r.event_hook = lambda event_type, payload: (payload, ["fake"])
        r.create_job(JOB)
        yield r


def _finish(repo, dedupe="k"):
    repo.transition(
        "01JOB", "SUCCEEDED",
        event={"type": "JOB_SUCCEEDED", "dedupe_key": dedupe,
               "payload": {"job_id": "01JOB", "name": "train", "state": "SUCCEEDED", "server": "box", "runtime_seconds": 65}},
    )


def _deliveries(repo):
    cursor = repo.connection.execute("SELECT * FROM notification_deliveries ORDER BY id")
    return [dict(zip([c[0] for c in cursor.description], row)) for row in cursor.fetchall()]


class Clock:
    def __init__(self):
        self.now = 1_800_000_000.0

    def __call__(self):
        return self.now


def _outbox(repo, provider, clock, **kw):
    kw.setdefault("max_attempts", 3)
    return Outbox(repo.connection, events_table="events", providers={"fake": provider}, secrets={"s3cret"},
                  backoff=Backoff(base=10, cap=1000, jitter=0.5), rng=random.Random(1), clock=clock, **kw)


def test_a_delivery_is_queued_in_the_same_transaction_as_its_event(repo):
    _finish(repo)
    assert [(d["provider"], d["state"]) for d in _deliveries(repo)] == [("fake", "PENDING")]


def test_a_failed_transition_queues_nothing(repo):
    repo.insert_event("01JOB", "JOB_SUCCEEDED", dedupe_key="dup", payload={"job_id": "j", "name": "n", "state": "s"})
    before = len(_deliveries(repo))
    from gpu_run.storage.repositories import DuplicateEvent

    with pytest.raises(DuplicateEvent):
        _finish(repo, dedupe="dup")
    assert len(_deliveries(repo)) == before
    assert repo.get_job("01JOB")["state"] == "RUNNING"


def test_the_same_event_is_never_queued_twice_for_one_provider(repo):
    _finish(repo)
    event_id = _deliveries(repo)[0]["event_id"]
    with pytest.raises(sqlite3.IntegrityError):
        with repo.connection:
            repo.connection.execute(
                "INSERT INTO notification_deliveries (event_id, provider, state) VALUES (?, 'fake', 'PENDING')", (event_id,)
            )


def test_the_worker_sends_and_marks_sent(repo):
    _finish(repo)
    provider, clock = FakeProvider(), Clock()
    assert asyncio.run(_outbox(repo, provider, clock).drain_once()) == 1
    assert provider.sent == ["✅ train succeeded on box after 1m 5s (job 01JOB)"]
    (delivery,) = _deliveries(repo)
    assert delivery["state"] == "SENT" and delivery["sent_at"]
    assert asyncio.run(_outbox(repo, provider, clock).drain_once()) == 0, "a sent delivery is never sent again"


def test_failures_back_off_exponentially_with_jitter(repo):
    _finish(repo)
    provider, clock = FakeProvider(failures=2), Clock()
    outbox = _outbox(repo, provider, clock, max_attempts=5)
    asyncio.run(outbox.drain_once())
    first = _deliveries(repo)[0]
    delay = datetime.fromisoformat(first["next_attempt_at"]).timestamp() - clock.now
    assert (first["state"], first["attempt_count"]) == ("PENDING", 1)
    assert 5 <= delay <= 15

    assert asyncio.run(outbox.drain_once()) == 0, "not due yet"
    clock.now += delay + 0.1
    asyncio.run(outbox.drain_once())
    second = _deliveries(repo)[0]
    delay2 = datetime.fromisoformat(second["next_attempt_at"]).timestamp() - clock.now
    assert second["attempt_count"] == 2 and 10 <= delay2 <= 30

    clock.now += delay2 + 0.1
    asyncio.run(outbox.drain_once())
    assert _deliveries(repo)[0]["state"] == "SENT"


def test_a_retry_after_hint_is_respected(repo):
    _finish(repo)
    provider, clock = FakeProvider(failures=1, error=DeliveryError("slow down", retry_after=300)), Clock()
    asyncio.run(_outbox(repo, provider, clock).drain_once())
    delay = datetime.fromisoformat(_deliveries(repo)[0]["next_attempt_at"]).timestamp() - clock.now
    assert delay >= 300


def test_after_the_last_attempt_the_delivery_is_dead(repo):
    _finish(repo)
    dead = []
    provider, clock = FakeProvider(failures=99), Clock()
    outbox = _outbox(repo, provider, clock, on_dead=lambda delivery, error: dead.append((delivery["id"], error)))
    for _ in range(3):
        asyncio.run(outbox.drain_once())
        clock.now += 10_000
    (delivery,) = _deliveries(repo)
    assert (delivery["state"], delivery["attempt_count"]) == ("DEAD", 3)
    assert len(dead) == 1
    asyncio.run(outbox.drain_once())
    assert len(dead) == 1


def test_a_permanent_error_is_dead_at_once(repo):
    _finish(repo)
    provider = FakeProvider(failures=1, error=DeliveryError("chat not found", retryable=False))
    asyncio.run(_outbox(repo, provider, Clock()).drain_once())
    assert _deliveries(repo)[0]["state"] == "DEAD"


def test_errors_are_stored_redacted(repo):
    _finish(repo)
    provider = FakeProvider(failures=1, error=DeliveryError("bad token s3cret in https://x/bots3cret/"))
    asyncio.run(_outbox(repo, provider, Clock()).drain_once())
    stored = _deliveries(repo)[0]["last_error_redacted"]
    assert "s3cret" not in stored and "[redacted]" in stored


def test_an_unexpected_provider_crash_is_retried(repo):
    _finish(repo)

    class Crashy(FakeProvider):
        async def send(self, text):
            raise RuntimeError("boom")

    asyncio.run(_outbox(repo, Crashy(), Clock()).drain_once())
    delivery = _deliveries(repo)[0]
    assert (delivery["state"], delivery["attempt_count"]) == ("PENDING", 1)


def test_a_delivery_interrupted_mid_send_is_retried_after_a_restart(repo):
    _finish(repo)
    with repo.connection:
        repo.connection.execute("UPDATE notification_deliveries SET state = 'SENDING'")
    outbox = _outbox(repo, FakeProvider(), Clock())
    outbox.recover()
    assert _deliveries(repo)[0]["state"] == "PENDING"


def test_a_delivery_for_an_unconfigured_provider_is_dead(repo):
    _finish(repo)
    outbox = Outbox(repo.connection, events_table="events", providers={}, secrets=set(), max_attempts=3)
    asyncio.run(outbox.drain_once())
    assert _deliveries(repo)[0]["state"] == "DEAD"


# ---- through the daemons ----


def test_a_finished_job_is_notified_and_its_state_never_depends_on_it(start_supervisor, client, state_dir):
    good = FakeProvider()
    start_supervisor(notification_providers={"fake": good}, outbox_interval=0.05)
    job = submit(client, "pass")
    wait_for_state(client, job.id, "SUCCEEDED")
    wait_until(lambda: any("succeeded" in text for text in good.sent))
    assert not any("started" in text for text in good.sent), "a job that never waited is not announced"


def test_an_undeliverable_notification_is_recorded_and_leaves_the_job_alone(start_supervisor, client, state_dir):
    bad = FakeProvider(failures=999, error=DeliveryError("chat not found", retryable=False))
    start_supervisor(notification_providers={"fake": bad}, outbox_interval=0.05)
    job = submit(client, "import sys; sys.exit(3)")
    done = wait_for_state(client, job.id, "FAILED")

    def events():
        conn = sqlite3.connect(state_dir / "gpu-run.db")
        try:
            return [r[0] for r in conn.execute("SELECT event_type FROM events WHERE job_id = ?", (job.id,))]
        finally:
            conn.close()

    wait_until(lambda: "NOTIFICATION_FAILED" in events())
    assert client.request("status", {"job_id": job.id}).payload.job.state == "FAILED"
    assert done.exit_code == 3
