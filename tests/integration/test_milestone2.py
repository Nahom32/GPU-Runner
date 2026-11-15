"""Milestone 2 exit criteria (spec section 15).

- No GPU ever has two active leases, across many users and jobs.
- A crashed supervisor's GPUs are never double-booked (see
  test_shared_supervisors.py::test_crashed_supervisors_gpus_stay_held_while_its_job_runs).
- Queued jobs start automatically when GPUs free up, across users.
- The real daemons work together with real kernel peer credentials and
  survive the broker being killed.
"""

from __future__ import annotations

import json
import os
import random
import signal
import subprocess
import time

import pytest
from typer.testing import CliRunner

from gpu_run.cli import app
from gpu_run.client import BrokerViewClient, SupervisorClient, SupervisorUnavailable
from support import PYTHON, TERMINAL, submit, wait_for_state, wait_until

try:
    runner = CliRunner(mix_stderr=False)
except TypeError:
    runner = CliRunner()


def _cli(tmp_path, user, supervisor, broker_dir, *args):
    config = tmp_path / f"{user}.toml"
    config.write_text(
        f'[server]\nstate_dir = "{supervisor.state_dir}"\nbroker_socket = "{broker_dir / (user + ".sock")}"\n'
    )
    return runner.invoke(app, ["--config", str(config), *args])


def test_alice_holds_everything_bob_waits_then_starts_automatically(
    start_broker, user_supervisor, broker_dir, tmp_path
):
    broker = start_broker()
    alice, bob = user_supervisor("alice"), user_supervisor("bob")
    wait_until(lambda: {50001, 50002} <= broker.call_soon_and_wait(broker.connected_users))

    held = _cli(tmp_path, "alice", alice, broker_dir, "submit", "--gpus", "2", "--name", "big-train", "--",
                PYTHON, "-c", "import time; time.sleep(1.5)")
    assert held.exit_code == 0, held.stderr
    alice_job = held.stdout.split()[2]
    wait_for_state(alice.client, alice_job, "RUNNING")

    waiting = _cli(tmp_path, "bob", bob, broker_dir, "submit", "--gpus", "1", "--name", "eval", "--",
                   PYTHON, "-c", "import os; print(os.environ['CUDA_VISIBLE_DEVICES'])")
    assert "State: QUEUED (position 1 in the queue)" in waiting.stdout
    bob_job = waiting.stdout.split()[2]

    shared = _cli(tmp_path, "bob", bob, broker_dir, "gpus").stdout
    assert shared.count("alice") == 2 and "big-train" in shared and "eval" in shared

    wait_for_state(alice.client, alice_job, "SUCCEEDED", timeout=10)
    done = wait_for_state(bob.client, bob_job, "SUCCEEDED", timeout=10)
    assert open(done.stdout_path).read().strip() == "GPU-fake-0"


RECORD = (
    "import json, os, sys, time\n"
    "start = time.time()\n"
    "time.sleep(float(sys.argv[1]))\n"
    "print(json.dumps({'gpus': os.environ['CUDA_VISIBLE_DEVICES'].split(','), 'start': start, 'end': time.time()}))\n"
)


def test_many_users_and_jobs_never_share_a_gpu(start_broker, user_supervisor, fake_gpus):
    fake_gpus.add("GPU-fake-2")
    fake_gpus.add("GPU-fake-3")
    broker = start_broker(gpus=fake_gpus, max_queued=10)
    users = {name: user_supervisor(name) for name in ("alice", "bob", "carol")}
    wait_until(lambda: {50001, 50002, 50003} <= broker.call_soon_and_wait(broker.connected_users))

    rng = random.Random(20261115)
    jobs = []
    for _ in range(6):
        for name, sup in users.items():
            count = rng.choice([1, 1, 2, 3])
            duration = rng.uniform(0.1, 0.4)
            job = sup.client.request(
                "submit",
                {
                    "name": f"{name}-job",
                    "argv": [PYTHON, "-c", RECORD, str(duration)],
                    "gpus": count,
                    "env": {"PATH": os.environ["PATH"]},
                    "cwd": "/tmp",
                },
            ).payload.job
            jobs.append((sup, job.id, count))

    windows = []
    for sup, job_id, count in jobs:
        done = wait_for_state(sup.client, job_id, TERMINAL, timeout=60)
        assert done.state == "SUCCEEDED", (done.state, done.end_reason)
        record = json.loads(open(done.stdout_path).read())
        assert len(record["gpus"]) == count
        windows.append(record)

    for i, a in enumerate(windows):
        for b in windows[i + 1:]:
            shared = set(a["gpus"]) & set(b["gpus"])
            overlap = min(a["end"], b["end"]) - max(a["start"], b["start"])
            assert not (shared and overlap > 0), f"GPU {shared} was used by two jobs at once"


# ---- real daemons ----


class Daemon:
    def __init__(self, argv, env, log_path):
        self.argv, self.env, self.log_path = argv, env, log_path
        self.proc = None

    def start(self):
        self.proc = subprocess.Popen(
            self.argv, env={**os.environ, **self.env}, stdout=subprocess.DEVNULL,
            stderr=open(self.log_path, "ab"), start_new_session=True,
        )
        return self

    def kill_hard(self):
        os.kill(self.proc.pid, signal.SIGKILL)
        self.proc.wait(10)

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(10)


@pytest.fixture
def daemons():
    started = []

    def _start(*args):
        daemon = Daemon(*args).start()
        started.append(daemon)
        return daemon

    yield _start
    for daemon in started:
        daemon.stop()


def test_real_broker_and_supervisor_survive_a_broker_crash(daemons, broker_dir, state_dir):
    broker_toml = broker_dir / "broker.toml"
    broker_toml.write_text(
        f'[broker]\nsocket_path = "{broker_dir}/broker.sock"\nstate_dir = "{broker_dir}"\nsocket_group = ""\n'
        '[scheduling]\nheartbeat_interval = "0.2s"\nlease_ttl = "3s"\n'
    )
    broker_env = {"GPU_BROKER_CONFIG": str(broker_toml), "GPU_BROKER_FAKE_GPUS": "1"}
    broker_argv = [PYTHON, "-m", "gpu_run.broker.server"]
    supervisor_toml = state_dir / "config.toml"
    supervisor_toml.write_text(
        f'[server]\nstate_dir = "{state_dir}"\nbroker_socket = "{broker_dir}/broker.sock"\n'
    )
    views = BrokerViewClient(broker_dir / "broker.sock", timeout=5)

    def broker_up():
        try:
            return views.request("gpus").type == "gpus.view"
        except (SupervisorUnavailable, OSError):
            return False

    broker = daemons(broker_argv, broker_env, broker_dir / "broker.log")
    wait_until(broker_up, timeout=15)
    daemons([PYTHON, "-m", "gpu_run.supervisor"], {"GPU_RUN_CONFIG": str(supervisor_toml)}, state_dir / "sup.log")
    client = SupervisorClient(state_dir / "supervisor.sock", timeout=10)
    wait_until(lambda: os.path.exists(state_dir / "supervisor.sock"), timeout=15)

    def holder():
        gpus = views.request("gpus").payload.gpus
        return gpus[0].holder if gpus else None

    first = submit(client, "import time; time.sleep(3)", gpus=1)
    wait_until(lambda: holder() is not None, timeout=10)
    import pwd

    assert holder() == pwd.getpwuid(os.getuid()).pw_name  # from real kernel peer credentials
    second = submit(client, "print('second')", gpus=1)
    assert second.state == "QUEUED"

    broker.kill_hard()
    broker = daemons(broker_argv, broker_env, broker_dir / "broker.log")
    wait_until(broker_up, timeout=15)

    first_done = wait_for_state(client, first.id, "SUCCEEDED", timeout=20)
    second_done = wait_for_state(client, second.id, "SUCCEEDED", timeout=20)
    assert first_done.finished_at <= second_done.started_at, "the second job must wait for the first"
    assert open(second_done.stdout_path).read().strip() == "second"
