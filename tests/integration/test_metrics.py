"""Job and GPU metrics (spec section 5.9)."""

from __future__ import annotations

import sqlite3
import time

import pytest
from typer.testing import CliRunner

from gpu_run.cli import app
from gpu_run.config import Config, MonitorConfig, ServerConfig
from support import submit, wait_for_state, wait_until

try:
    runner = CliRunner(mix_stderr=False)
except TypeError:
    runner = CliRunner()

BUSY = "import time\nx = bytearray(32 * 2**20)\nend = time.time() + 60\nwhile time.time() < end: pass\n"
OPEN = 'version = 1\n[access]\nusers_group = ""\n'


@pytest.fixture
def fast_config(state_dir):
    return Config(server=ServerConfig(state_dir=str(state_dir)), monitor=MonitorConfig(interval_seconds=0.1))


def test_running_jobs_are_sampled(start_supervisor, fast_config, client):
    start_supervisor(fast_config)
    job = submit(client, BUSY)
    wait_until(lambda: len(client.request("metrics", {"job_id": job.id}).payload.samples) >= 3, timeout=10)
    samples = client.request("metrics", {"job_id": job.id}).payload.samples
    assert samples[-1].rss_bytes > 32 * 2**20
    assert max(s.cpu_percent for s in samples) > 10
    assert samples[-1].processes >= 1

    client.request("kill", {"job_id": job.id})
    wait_for_state(client, job.id, "CANCELLED")
    count = len(client.request("metrics", {"job_id": job.id}).payload.samples)
    time.sleep(0.4)
    assert len(client.request("metrics", {"job_id": job.id}).payload.samples) == count, "sampling stops with the job"


def test_old_samples_are_pruned(start_supervisor, fast_config, state_dir):
    from gpu_run.storage.repositories import Repository

    with Repository.open(state_dir / "gpu-run.db") as repo:
        repo.add_metric_sample(None, sampled_at="2020-01-01T00:00:00+00:00", cpu_percent=1, rss_bytes=1, processes=1)
    start_supervisor(fast_config)

    def old_rows():
        conn = sqlite3.connect(state_dir / "gpu-run.db")
        try:
            return conn.execute("SELECT COUNT(*) FROM metric_samples WHERE sampled_at < '2021'").fetchone()[0]
        finally:
            conn.close()

    wait_until(lambda: old_rows() == 0, timeout=5)


def test_sampling_failures_never_affect_the_job(start_supervisor, fast_config, client):
    runner_ = start_supervisor(fast_config)

    def broken(pid):
        raise RuntimeError("sampler exploded")

    runner_.supervisor._sampler.sample = broken
    job = submit(client, "import time; time.sleep(0.5)")
    assert wait_for_state(client, job.id, "SUCCEEDED").exit_code == 0


def test_the_broker_samples_gpus_and_attributes_them_to_the_lease(start_broker, link, fake_gpus):
    broker = start_broker(policy=OPEN, monitoring_interval="0.1s")
    alice = link("alice")
    granted = alice.call("lease.request", {"job_id": "a1", "gpus": 1}).payload
    fake_gpus.set_utilization(granted.gpu_uuids[0], 88, memory_used=5 * 2**30)

    def samples(conn, job):
        return conn.call("metrics", {"job_id": job}).payload.samples

    view = link("alice", hello=False)
    wait_until(lambda: len(samples(view, "a1")) >= 2, timeout=5)
    latest = samples(view, "a1")[-1]
    assert (latest.gpu_index, latest.utilization_percent, latest.memory_used) == (0, 88, 5 * 2**30)
    assert {s.gpu_uuid for s in samples(view, "a1")} == {"GPU-fake-0"}, "the free GPU is not part of the job"

    assert link("bob", hello=False).call("metrics", {"job_id": "a1"}).payload.code == "forbidden"
    assert samples(link("root-admin", hello=False), "a1")


def test_the_broker_prunes_old_gpu_samples(start_broker, broker_dir, fake_gpus):
    first = start_broker(policy=OPEN, monitoring_interval="0.1s")
    first.call_soon_and_wait(
        lambda: first.store.add_gpu_samples([{"gpu_uuid": "GPU-fake-0", "sampled_at": "2020-01-01T00:00:00+00:00"}])
    )
    first.test_runner.stop()
    start_broker(policy=OPEN, monitoring_interval="0.1s")  # pruning runs at startup, then hourly

    def old():
        conn = sqlite3.connect(broker_dir / "broker.db")
        try:
            return conn.execute("SELECT COUNT(*) FROM gpu_samples WHERE sampled_at < '2021'").fetchone()[0]
        finally:
            conn.close()

    wait_until(lambda: old() == 0, timeout=5)


def test_gpu_run_metrics_combines_both_sources(start_broker, user_supervisor, broker_dir, tmp_path, fake_gpus):
    broker = start_broker(policy=OPEN, monitoring_interval="0.1s")
    alice = user_supervisor("alice")
    alice.supervisor.config.monitor = MonitorConfig(interval_seconds=0.1)
    wait_until(lambda: 50001 in broker.call_soon_and_wait(broker.connected_users))
    fake_gpus.set_utilization("GPU-fake-0", 97, memory_used=41 * 2**30)
    job = submit(alice.client, BUSY, gpus=1, name="train")
    wait_until(lambda: len(alice.client.request("metrics", {"job_id": job.id}).payload.samples) >= 2, timeout=10)

    config = tmp_path / "alice.toml"
    config.write_text(f'[server]\nstate_dir = "{alice.state_dir}"\nbroker_socket = "{broker_dir}/alice.sock"\n')
    result = runner.invoke(app, ["--config", str(config), "metrics", job.id])
    assert result.exit_code == 0, result.stderr
    out = result.stdout
    assert "train" in out and "RUNNING" in out
    assert "CPU" in out and "RAM" in out
    assert "GPU 0" in out and "97%" in out and "41.0/48.0 GiB" in out
