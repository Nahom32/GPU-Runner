"""Shared fixtures: a real supervisor running in a background thread.

Socket paths on macOS must stay under ~104 bytes, and pytest's tmp_path
lives deep under /var/folders, so supervisor state goes in a short
directory under /tmp instead.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pytest

from gpu_run.broker.local import LocalBroker
from gpu_run.client import SupervisorClient
from gpu_run.config import Config, JobsConfig, ServerConfig
from gpu_run.supervisor import Supervisor
from support import TEST_GPUS, SupervisorThread, kill_recorded_jobs


@pytest.fixture
def state_dir():
    path = Path(tempfile.mkdtemp(prefix="gr-", dir="/tmp"))
    yield path
    kill_recorded_jobs(path / "gpu-run.db")
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def make_config(state_dir):
    def _make(**jobs_overrides) -> Config:
        return Config(
            server=ServerConfig(state_dir=str(state_dir)),
            jobs=JobsConfig(**jobs_overrides),
        )

    return _make


@pytest.fixture
def start_supervisor(make_config):
    running: list[SupervisorThread] = []

    def _start(config: Config | None = None, gpus=TEST_GPUS, **kwargs) -> SupervisorThread:
        supervisor = Supervisor(
            config or make_config(),
            broker=LocalBroker(gpus),
            poll_interval=0.05,
            **kwargs,
        )
        runner = SupervisorThread(supervisor).start()
        running.append(runner)
        return runner

    yield _start
    for runner in running:
        runner.stop()


@pytest.fixture
def client(state_dir):
    return SupervisorClient(state_dir / "supervisor.sock")

