"""gpu-run limits and the audit trail (spec sections 4.1, 6.3, 5.10)."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from gpu_run.cli import app

try:
    runner = CliRunner(mix_stderr=False)
except TypeError:
    runner = CliRunner()

POLICY = """version = 1
[access]
users_group = "gpu-users"
[defaults]
max_gpus = 1
max_walltime = "24h"
default_walltime = "12h"
max_memory = "32G"
[groups.nlp-lab]
gpus = [0, 1]
max_gpus = 2
group_max_gpus = 3
max_walltime = "72h"
[users.alice]
max_cpus = 16
"""


@pytest.fixture
def cli(broker_dir, tmp_path):
    def _run(user, *args):
        config = tmp_path / f"{user}.toml"
        config.write_text(f'[server]\nstate_dir = "/tmp"\nbroker_socket = "{broker_dir / (user + ".sock")}"\n')
        return runner.invoke(app, ["--config", str(config), *args])

    return _run


def test_limits_view_reports_effective_values_and_their_sources(start_broker, link):
    start_broker(policy=POLICY)
    alice = link("alice")
    alice.call("lease.request", {"job_id": "a1", "gpus": 1})
    view = link("alice", hello=False).call("limits").payload
    assert view.username == "alice"
    assert "nlp-lab" in view.groups and not view.is_admin
    limits = {item.name: (item.value, item.source) for item in view.limits}
    assert limits["GPUs you may use"] == ("0, 1", "groups.nlp-lab")
    assert limits["GPUs at once"] == ("2", "groups.nlp-lab")
    assert limits["Longest job"] == ("3d 0h", "groups.nlp-lab")
    assert limits["Default time limit"] == ("12h 00m", "defaults")
    assert limits["Memory per job"] == ("32.0 GiB", "defaults")
    assert limits["CPUs per job"] == ("16", "users.alice")
    assert limits["GPU memory per job"] == ("unlimited", "defaults")
    assert [(c.name, c.value) for c in view.group_caps] == [("nlp-lab", "3 GPUs at once, combined")]
    assert (view.held_gpus, view.queued_requests) == (1, 0)


def test_gpu_run_limits_prints_a_table(start_broker, cli):
    start_broker(policy=POLICY)
    result = cli("carol", "limits")
    assert result.exit_code == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == "Limits for carol (groups: gpu-users)"
    assert lines[1].split() == ["LIMIT", "VALUE", "SOURCE"]
    assert any(line.startswith("GPUs at once") and "1" in line and "defaults" in line for line in lines)
    assert "Using now: 0 GPUs held, 0 queued requests" in result.stdout


def test_every_kind_of_change_is_audited_with_its_actor(start_broker, link, broker_dir):
    broker = start_broker(policy=POLICY)
    admin, alice = link("root-admin", hello=False), link("alice")
    held = alice.call("lease.request", {"job_id": "a1", "gpus": 1}).payload
    alice.call("lease.release", {"lease_id": held.lease_id})
    alice.call("lease.request", {"job_id": "a2", "gpus": 5})  # denied
    admin.call("admin.drain", {"gpu": "1"})
    (broker_dir / "policy.toml").write_text(POLICY + "\n")
    admin.call("admin.reload")

    by_type = {}
    for event in broker.call_soon_and_wait(broker.store.audit_events):
        by_type.setdefault(event["event_type"], []).append(event["actor_username"])
    assert by_type["LEASE_GRANTED"] == ["alice"]
    assert by_type["LEASE_RELEASED"] == ["alice"]
    assert by_type["REQUEST_DENIED"] == ["alice"]
    assert by_type["ADMIN_ACTION"] == ["root-admin"]
    assert by_type["POLICY_RELOADED"] == ["startup", "root-admin"]


def test_audit_since_and_limit(start_broker, link):
    broker = start_broker(policy=POLICY)
    broker.call_soon_and_wait(
        lambda: broker.store.record_event(
            {"type": "ADMIN_ACTION", "dedupe_key": "old", "actor_username": "someone", "payload": {"action": "ancient"}},
            now="2020-01-01T00:00:00+00:00",
        )
    )
    admin = link("root-admin", hello=False)
    admin.call("admin.drain", {"gpu": "0"})
    admin.call("admin.undrain", {"gpu": "0"})

    everything = admin.call("admin.audit").payload.events
    assert "ancient" in [e.payload.get("action") for e in everything]
    recent = admin.call("admin.audit", {"since_seconds": 3600}).payload.events
    assert "ancient" not in [e.payload.get("action") for e in recent]
    last_two = admin.call("admin.audit", {"limit": 2}).payload.events
    assert [e.payload["action"] for e in last_two] == ["drain", "undrain"]


def test_limits_in_local_mode_are_explained(tmp_path):
    config = tmp_path / "local.toml"
    config.write_text('[server]\nstate_dir = "/tmp"\nbroker = "local"\n')
    result = runner.invoke(app, ["--config", str(config), "limits"])
    assert result.exit_code == 1 and "local mode" in result.stderr
