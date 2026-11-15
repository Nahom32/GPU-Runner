"""gpu-run gpus / queue against a real broker (spec section 4.1)."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from gpu_run.cli import app
from support import PYTHON, submit, wait_for_state, wait_until

try:
    runner = CliRunner(mix_stderr=False)
except TypeError:
    runner = CliRunner()

SLEEP = "import time; time.sleep(60)"


@pytest.fixture
def cli_as(broker_dir, tmp_path):
    def _cli(user, state_dir, *args, mode="system"):
        config = tmp_path / f"{user}.toml"
        config.write_text(
            f'[server]\nstate_dir = "{state_dir}"\nbroker = "{mode}"\n'
            f'broker_socket = "{broker_dir / (user + ".sock")}"\n'
        )
        return runner.invoke(app, ["--config", str(config), *args])

    return _cli


def test_gpus_shows_every_gpu_with_its_holder_and_the_queue(start_broker, user_supervisor, cli_as, fake_gpus):
    broker = start_broker()
    alice, bob = user_supervisor("alice"), user_supervisor("bob")
    wait_until(lambda: {50001, 50002} <= broker.call_soon_and_wait(broker.connected_users))
    fake_gpus.set_utilization("GPU-fake-0", 97, memory_used=41 * 2**30)
    job = submit(alice.client, SLEEP, gpus=1, name="wiki-train")
    wait_for_state(alice.client, job.id, "RUNNING")
    submit(bob.client, SLEEP, gpus=2, name="eval")

    result = cli_as("carol", "/tmp", "gpus")
    assert result.exit_code == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0].split() == ["GPU", "MODEL", "HOLDER", "JOB", "UTIL", "MEMORY", "STATE"]
    row0 = next(line for line in lines if line.startswith("0 "))
    assert "alice" in row0 and "wiki-train" in row0 and "97%" in row0 and "41.0/48.0 GiB" in row0 and "leased" in row0
    row1 = next(line for line in lines if line.startswith("1 "))
    assert "free" in row1
    assert any("bob" in line and "eval" in line and "2 GPUs" in line for line in lines)


def test_queue_lists_waiting_requests_with_reasons(start_broker, user_supervisor, cli_as):
    broker = start_broker()
    alice, bob = user_supervisor("alice"), user_supervisor("bob")
    wait_until(lambda: {50001, 50002} <= broker.call_soon_and_wait(broker.connected_users))
    hog = submit(alice.client, SLEEP, gpus=2)
    wait_for_state(alice.client, hog.id, "RUNNING")
    submit(bob.client, SLEEP, gpus=1, name="waiting-job")

    result = cli_as("bob", bob.state_dir, "queue")
    assert result.exit_code == 0, result.stderr
    header, row = result.stdout.splitlines()[:2]
    assert header.split() == ["#", "USER", "JOB", "GPUS", "WAITING", "REASON"]
    assert row.split()[:4] == ["1", "bob", "waiting-job", "1"]
    assert "waiting for 1 GPU" in row


def test_empty_queue(start_broker, cli_as):
    start_broker()
    assert cli_as("carol", "/tmp", "queue").stdout.strip() == "No GPU requests are waiting."


def test_unreachable_broker_is_explained(cli_as):
    result = cli_as("carol", "/tmp", "gpus")
    assert result.exit_code == 3
    assert "cannot reach the GPU broker" in result.stderr
    assert "systemctl status gpu-broker" in result.stderr


def test_local_mode_has_no_shared_view(cli_as):
    result = cli_as("carol", "/tmp", "gpus", mode="local")
    assert result.exit_code == 1
    assert "local mode" in result.stderr


def test_status_explains_why_a_job_waits(user_supervisor, cli_as):
    alice = user_supervisor("alice")
    job = submit(alice.client, "pass", gpus=1)
    result = cli_as("alice", alice.state_dir, "status", job.id)
    assert "QUEUED (waiting for the GPU broker to become reachable)" in result.stdout
