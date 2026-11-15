"""Milestone 3 exit criteria with real processes and real peer credentials (spec section 15).

- A non-member cannot connect; a non-admin cannot run admin commands
  (test_admin.py covers both with test identities).
- An invalid policy never replaces a valid one.
- Every admin action is audited with its actor.
"""

from __future__ import annotations

import grp
import os
import pwd
import subprocess

import pytest
from typer.testing import CliRunner

from gpu_run.cli import app
from gpu_run.client import BrokerViewClient, SupervisorError, SupervisorUnavailable
from support import PYTHON, wait_until

try:
    runner = CliRunner(mix_stderr=False)
except TypeError:
    runner = CliRunner()

ME = pwd.getpwuid(os.getuid()).pw_name
MY_GROUP = grp.getgrgid(os.getgid()).gr_name


@pytest.fixture
def real_broker(broker_dir):
    policy = broker_dir / "policy.toml"
    config = broker_dir / "broker.toml"
    config.write_text(
        f'[broker]\nsocket_path = "{broker_dir}/broker.sock"\nstate_dir = "{broker_dir}"\n'
        f'socket_group = ""\npolicy_path = "{policy}"\n'
    )
    procs = []

    def _start(policy_text: str):
        policy.write_text(policy_text)
        proc = subprocess.Popen(
            [PYTHON, "-m", "gpu_run.broker.server"],
            env={**os.environ, "GPU_BROKER_CONFIG": str(config), "GPU_BROKER_FAKE_GPUS": "2"},
            stdout=subprocess.DEVNULL, stderr=open(broker_dir / "broker.log", "ab"), start_new_session=True,
        )
        procs.append(proc)
        return proc

    yield _start
    for proc in procs:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(10)


def _cli(broker_dir, tmp_path, *args):
    config = tmp_path / "me.toml"
    config.write_text(f'[server]\nstate_dir = "/tmp"\nbroker_socket = "{broker_dir}/broker.sock"\n')
    return runner.invoke(app, ["--config", str(config), *args])


def _up(broker_dir):
    """The broker is answering (a refusal counts: it means the broker is up)."""
    try:
        BrokerViewClient(broker_dir / "broker.sock", timeout=5).request("queue")
    except SupervisorError:
        return True
    except (SupervisorUnavailable, OSError):
        return False
    return True


def test_real_admin_session_end_to_end(real_broker, broker_dir, tmp_path):
    good = f'version = 1\n[access]\nusers_group = ""\nadmins_group = "{MY_GROUP}"\n[defaults]\nmax_gpus = 1\n'
    real_broker(good)
    wait_until(lambda: _up(broker_dir), timeout=15)

    limits = _cli(broker_dir, tmp_path, "limits")
    assert limits.exit_code == 0, limits.stderr
    assert f"Limits for {ME}" in limits.stdout and "[admin]" in limits.stdout

    assert "drained" in _cli(broker_dir, tmp_path, "admin", "drain", "0").stdout

    policy = broker_dir / "policy.toml"
    policy.write_text("version = 1\n[defaults]\nmax_gpus = \"lots\"\n")
    rejected = _cli(broker_dir, tmp_path, "admin", "reload")
    assert rejected.exit_code == 1 and "kept the previous policy" in rejected.stderr
    still = _cli(broker_dir, tmp_path, "limits")
    assert still.exit_code == 0 and "[admin]" in still.stdout, "the valid policy must stay in force"

    audit = _cli(broker_dir, tmp_path, "admin", "audit")
    assert audit.exit_code == 0
    rows = [line for line in audit.stdout.splitlines() if "ADMIN_ACTION" in line or "POLICY_REJECTED" in line]
    assert any("ADMIN_ACTION" in r and ME in r and "action=drain" in r for r in rows)
    assert any("POLICY_REJECTED" in r and ME in r for r in rows)


def test_real_non_admin_is_refused_admin_commands(real_broker, broker_dir, tmp_path):
    real_broker('version = 1\n[access]\nusers_group = ""\nadmins_group = "no-such-group-xyz"\n')
    wait_until(lambda: _up(broker_dir), timeout=15)
    result = _cli(broker_dir, tmp_path, "admin", "status")
    assert result.exit_code == 1 and "no-such-group-xyz" in result.stderr


def test_real_non_member_is_refused(real_broker, broker_dir, tmp_path):
    real_broker('version = 1\n[access]\nusers_group = "no-such-group-xyz"\nadmins_group = ""\n')
    wait_until(lambda: _up(broker_dir), timeout=15)
    result = _cli(broker_dir, tmp_path, "gpus")
    assert result.exit_code == 1 and "not in the no-such-group-xyz group" in result.stderr


def test_real_broker_refuses_to_start_on_an_invalid_policy(real_broker, broker_dir):
    proc = real_broker("version = 1\n[nope]\n")
    assert proc.wait(15) == 1
    assert "invalid policy" in (broker_dir / "broker.log").read_text()
