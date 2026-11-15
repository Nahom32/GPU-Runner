"""Milestone 4 exit criteria with real processes (spec section 15).

- A job past its wall-clock limit ends FAILED with timeout.
- Metrics are recorded and gpu-run metrics shows them.
- A job over its RAM limit is killed by the kernel: covered by
  test_scopes.py::test_real_memory_limit_is_enforced_by_the_kernel, which
  needs a Linux host with a systemd user manager and is skipped elsewhere.
- Unleased GPU use is reported within two monitoring intervals: covered by
  test_broker_policing.py::test_detection_happens_within_two_intervals
  (fake GPU processes cannot be injected into a separate broker process).
"""

from __future__ import annotations

import os
import subprocess

import pytest
from typer.testing import CliRunner

from gpu_run.cli import app
from gpu_run.client import BrokerViewClient, SupervisorClient, SupervisorError, SupervisorUnavailable
from support import PYTHON, submit, wait_for_state, wait_until

try:
    runner = CliRunner(mix_stderr=False)
except TypeError:
    runner = CliRunner()


@pytest.fixture
def daemons(broker_dir, state_dir):
    (broker_dir / "policy.toml").write_text(
        'version = 1\n[access]\nusers_group = ""\n[defaults]\ndefault_walltime = "2s"\nmax_walltime = "1h"\n'
    )
    (broker_dir / "broker.toml").write_text(
        f'[broker]\nsocket_path = "{broker_dir}/broker.sock"\nstate_dir = "{broker_dir}"\nsocket_group = ""\n'
        f'policy_path = "{broker_dir}/policy.toml"\n[monitoring]\ninterval = "0.2s"\n'
    )
    (state_dir / "config.toml").write_text(
        f'[server]\nstate_dir = "{state_dir}"\nbroker_socket = "{broker_dir}/broker.sock"\n'
        '[monitor]\ninterval_seconds = 0.2\n'
    )
    procs = [
        subprocess.Popen(
            [PYTHON, "-m", "gpu_run.broker.server"],
            env={**os.environ, "GPU_BROKER_CONFIG": str(broker_dir / "broker.toml"), "GPU_BROKER_FAKE_GPUS": "1"},
            stdout=subprocess.DEVNULL, stderr=open(broker_dir / "broker.log", "ab"), start_new_session=True,
        )
    ]

    def broker_up():
        try:
            BrokerViewClient(broker_dir / "broker.sock", timeout=5).request("queue")
            return True
        except SupervisorError:
            return True
        except (SupervisorUnavailable, OSError):
            return False

    wait_until(broker_up, timeout=15)
    procs.append(
        subprocess.Popen(
            [PYTHON, "-m", "gpu_run.supervisor"],
            env={**os.environ, "GPU_RUN_CONFIG": str(state_dir / "config.toml")},
            stdout=subprocess.DEVNULL, stderr=open(state_dir / "sup.log", "ab"), start_new_session=True,
        )
    )
    wait_until(lambda: (state_dir / "supervisor.sock").exists(), timeout=15)
    yield SupervisorClient(state_dir / "supervisor.sock", timeout=10)
    for proc in reversed(procs):
        if proc.poll() is None:
            proc.terminate()
            proc.wait(10)


def test_real_time_limit_and_metrics(daemons, state_dir):
    client = daemons
    busy = "import time\nx = bytearray(16 * 2**20)\nwhile True: pass\n"
    job = submit(client, busy, gpus=1, name="spinner")
    done = wait_for_state(client, job.id, "FAILED", timeout=20)
    assert done.end_reason == "timeout"
    assert done.limits["walltime_seconds"] == 2

    result = runner.invoke(app, ["--config", str(state_dir / "config.toml"), "metrics", job.id])
    assert result.exit_code == 0, result.stderr
    assert "spinner" in result.stdout and "FAILED (time limit reached)" in result.stdout
    assert "sample(s)" in result.stdout
    assert "GPU 0:" in result.stdout
