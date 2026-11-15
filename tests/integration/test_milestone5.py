"""Milestone 5 exit criteria with a real supervisor process (spec section 15).

- A terminal transition produces one event and at most one successful
  delivery.
- A temporary network failure is retried without changing job state.

The Bot API is a local HTTP server that fails twice and then accepts.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from gpu_run.client import SupervisorClient
from support import PYTHON, submit, wait_for_state, wait_until

TOKEN = "987654:EXIT-TEST-TOKEN"


class FlakyBotApi(BaseHTTPRequestHandler):
    failures_left = 2
    accepted: list[dict] = []
    attempts = 0

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        cls = type(self)
        cls.attempts += 1
        if self.path != f"/bot{TOKEN}/sendMessage":
            self._reply(404, {"ok": False, "description": "Not Found"})
        elif cls.failures_left > 0:
            cls.failures_left -= 1
            self._reply(502, {"ok": False, "description": "Bad Gateway"})
        else:
            cls.accepted.append(body)
            self._reply(200, {"ok": True, "result": {}})

    def _reply(self, status, data):
        payload = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture
def bot_api():
    FlakyBotApi.failures_left, FlakyBotApi.accepted, FlakyBotApi.attempts = 2, [], 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), FlakyBotApi)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_a_finished_job_is_delivered_exactly_once_despite_network_failures(bot_api, state_dir):
    config = state_dir / "config.toml"
    config.write_text(
        f'[server]\nname = "test-box"\nstate_dir = "{state_dir}"\nbroker = "local"\n'
        "[notifications]\nretry_base_seconds = 0.2\n"
        f'[notifications.telegram]\nenabled = true\napi_url = "{bot_api}"\n'
    )
    log = state_dir / "supervisor.log"
    proc = subprocess.Popen(
        [PYTHON, "-m", "gpu_run.supervisor"],
        env={**os.environ, "GPU_RUN_CONFIG": str(config),
             "GPU_RUN_TELEGRAM_BOT_TOKEN": TOKEN, "GPU_RUN_TELEGRAM_CHAT_ID": "4242"},
        stdout=subprocess.DEVNULL, stderr=open(log, "ab"), start_new_session=True,
    )
    try:
        wait_until(lambda: (state_dir / "supervisor.sock").exists(), timeout=15)
        client = SupervisorClient(state_dir / "supervisor.sock", timeout=10)
        job = submit(client, "print('done')", gpus=0, name="exit-test")
        assert wait_for_state(client, job.id, "SUCCEEDED").exit_code == 0

        wait_until(lambda: FlakyBotApi.accepted, timeout=20)
        (message,) = FlakyBotApi.accepted
        assert message["chat_id"] == "4242"
        assert message["text"].startswith("✅ exit-test succeeded on test-box")
        assert FlakyBotApi.attempts == 3, "two failures, then one success"

        conn = sqlite3.connect(state_dir / "gpu-run.db")
        try:
            events = conn.execute(
                "SELECT event_type FROM events WHERE job_id = ? AND event_type = 'JOB_SUCCEEDED'", (job.id,)
            ).fetchall()
            delivery = conn.execute(
                "SELECT state, attempt_count FROM notification_deliveries d JOIN events e ON e.id = d.event_id "
                "WHERE e.job_id = ? AND e.event_type = 'JOB_SUCCEEDED'", (job.id,)
            ).fetchall()
        finally:
            conn.close()
        assert len(events) == 1
        assert delivery == [("SENT", 3)]
        assert client.request("status", {"job_id": job.id}).payload.job.state == "SUCCEEDED"
    finally:
        proc.terminate()
        proc.wait(10)
    assert TOKEN not in log.read_text(), "the bot token must never reach the log"
