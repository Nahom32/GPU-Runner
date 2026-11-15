"""The Telegram provider (spec section 5.10), against a mocked Bot API."""

from __future__ import annotations

import asyncio
import json
import random

import httpx
import pytest

from gpu_run.notifications.base import DeliveryError
from gpu_run.notifications.outbox import Backoff, Outbox
from gpu_run.notifications.telegram import TelegramProvider, telegram_from_env
from gpu_run.storage.repositories import Repository
from support import PYTHON, submit, wait_for_state, wait_until

TOKEN = "123456:SECRET-TOKEN"


def _provider(handler):
    return TelegramProvider(TOKEN, "-1001", transport=httpx.MockTransport(handler))


def _send(provider, text="hello"):
    return asyncio.run(provider.send(text))


def test_request_shape():
    seen = {}

    def handler(request):
        seen["method"], seen["path"] = request.method, request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"ok": True, "result": {}})

    _send(_provider(handler), "job done")
    assert seen["method"] == "POST"
    assert seen["path"] == f"/bot{TOKEN}/sendMessage"
    assert seen["body"] == {"chat_id": "-1001", "text": "job done", "disable_web_page_preview": True}


def test_long_messages_are_truncated_to_telegrams_limit():
    seen = {}

    def handler(request):
        seen["text"] = json.loads(request.content)["text"]
        return httpx.Response(200, json={"ok": True})

    _send(_provider(handler), "x" * 5000)
    assert len(seen["text"]) == 4096 and seen["text"].endswith("…")


@pytest.mark.parametrize(
    "response,retryable,retry_after,fragment",
    [
        (httpx.Response(500, json={"ok": False, "description": "Internal Server Error"}), True, None, "500"),
        (httpx.Response(429, json={"ok": False, "description": "Too Many Requests", "parameters": {"retry_after": 17}}), True, 17, "429"),
        (httpx.Response(401, json={"ok": False, "description": "Unauthorized"}), False, None, "Unauthorized"),
        (httpx.Response(400, json={"ok": False, "description": "Bad Request: chat not found"}), False, None, "chat not found"),
        (httpx.Response(502, text="<html>bad gateway</html>"), True, None, "502"),
        (httpx.Response(200, json={"ok": False, "description": "weird"}), True, None, "weird"),
    ],
)
def test_api_errors_are_classified(response, retryable, retry_after, fragment):
    with pytest.raises(DeliveryError) as exc_info:
        _send(_provider(lambda request: response))
    assert exc_info.value.retryable is retryable
    assert exc_info.value.retry_after == retry_after
    assert fragment in str(exc_info.value)
    assert TOKEN not in str(exc_info.value)


@pytest.mark.parametrize(
    "error", [httpx.ReadTimeout("timed out"), httpx.ConnectError(f"cannot connect to https://api.telegram.org/bot{TOKEN}/")]
)
def test_network_failures_are_retryable_and_never_leak_the_token(error):
    def handler(request):
        raise error

    with pytest.raises(DeliveryError) as exc_info:
        _send(_provider(handler))
    assert exc_info.value.retryable
    assert TOKEN not in str(exc_info.value)
    assert "SECRET" not in repr(exc_info.value.args)


def _queued(tmp_path):
    repo_cm = Repository.open(tmp_path / "db.sqlite")
    repo = repo_cm.__enter__()
    repo.event_hook = lambda event_type, payload: (payload, ["telegram"])
    repo.create_job({"id": "01JOB", "name": "train", "argv": ["x"], "state": "RUNNING", "stdout_path": "/o", "stderr_path": "/e"})
    repo.transition("01JOB", "FAILED", event={"type": "JOB_FAILED", "dedupe_key": "k",
                    "payload": {"job_id": "01JOB", "name": "train", "state": "FAILED", "exit_code": 2}})
    return repo_cm, repo


def test_retry_then_success_through_the_outbox(tmp_path):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, json={"ok": False, "description": "busy"})
        return httpx.Response(200, json={"ok": True})

    repo_cm, repo = _queued(tmp_path)
    try:
        now = {"t": 1_800_000_000.0}
        outbox = Outbox(repo.connection, events_table="events", providers={"telegram": _provider(handler)},
                        max_attempts=5, secrets={TOKEN}, backoff=Backoff(base=1, jitter=0), rng=random.Random(0),
                        clock=lambda: now["t"])
        for _ in range(3):
            asyncio.run(outbox.drain_once())
            now["t"] += 100
        state, error = repo.connection.execute(
            "SELECT state, last_error_redacted FROM notification_deliveries").fetchone()
        assert (state, calls["n"]) == ("SENT", 3)
    finally:
        repo_cm.__exit__(None, None, None)


def test_dead_lettering_after_repeated_failures(tmp_path):
    repo_cm, repo = _queued(tmp_path)
    try:
        now = {"t": 1_800_000_000.0}
        provider = _provider(lambda request: httpx.Response(500, json={"ok": False, "description": "down"}))
        outbox = Outbox(repo.connection, events_table="events", providers={"telegram": provider}, max_attempts=2,
                        secrets={TOKEN}, backoff=Backoff(base=1, jitter=0), clock=lambda: now["t"])
        for _ in range(3):
            asyncio.run(outbox.drain_once())
            now["t"] += 100
        state, error = repo.connection.execute("SELECT state, last_error_redacted FROM notification_deliveries").fetchone()
        assert state == "DEAD" and TOKEN not in error
    finally:
        repo_cm.__exit__(None, None, None)


def test_building_from_the_environment():
    provider, problem = telegram_from_env(True, "TOK", "CHAT", {"TOK": TOKEN, "CHAT": "42"})
    assert isinstance(provider, TelegramProvider) and problem is None
    provider, problem = telegram_from_env(True, "TOK", "CHAT", {"TOK": TOKEN})
    assert provider is None and "CHAT" in problem
    assert telegram_from_env(False, "TOK", "CHAT", {}) == (None, None)


# ---- what gets sent where ----


class Recorder:
    name = "telegram"

    def __init__(self):
        self.sent: list[str] = []

    async def send(self, text):
        self.sent.append(text)


def test_job_started_is_sent_only_for_jobs_that_waited(start_supervisor, client):
    recorder = Recorder()
    start_supervisor(notification_providers={"telegram": recorder}, outbox_interval=0.05)
    immediate = submit(client, "import time; time.sleep(0.6)", gpus=2, name="first")
    wait_for_state(client, immediate.id, "RUNNING")
    waiting = submit(client, "pass", gpus=1, name="second")
    assert waiting.state == "QUEUED"
    wait_for_state(client, waiting.id, "SUCCEEDED", timeout=10)
    wait_until(lambda: sum("succeeded" in text for text in recorder.sent) == 2, timeout=10)
    started = [text for text in recorder.sent if "started" in text]
    assert len(started) == 1 and "second" in started[0] and "after waiting" in started[0]


def test_admin_alerts_go_to_the_brokers_chat(start_broker, link, fake_gpus):
    admin_chat = Recorder()
    start_broker(policy='version = 1\n[access]\nusers_group = ""\n', pid_owner={4242: 50002}.get,
                 monitoring_interval="0.1s", notification_providers={"telegram": admin_chat}, outbox_interval=0.05)
    link("alice").call("lease.request", {"job_id": "a1", "gpus": 1})
    fake_gpus.set_processes("GPU-fake-1", [(4242, 1)])
    wait_until(lambda: any("without a lease" in text for text in admin_chat.sent), timeout=5)
    assert not any("a1" in text for text in admin_chat.sent), "routine lease changes are not admin alerts"
