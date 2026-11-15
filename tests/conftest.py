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
from gpu_run.broker.config import BrokerConfig, BrokerSection, MonitoringSection, SchedulingSection
from gpu_run.broker.identity import Identity
from gpu_run.broker.server import Broker
from gpu_run.monitoring.fake import FakeGpus
from support import TEST_GPUS, BrokerLink, ServiceThread, SupervisorThread, kill_recorded_jobs

from gpu_run.broker import identity as identity_module


def lookup_test_identity(uid: int) -> Identity:
    """Test users by uid (groups can be changed by editing USERS); real users otherwise."""
    for ident in USERS.values():
        if ident.uid == uid:
            return ident
    return identity_module.resolve(uid)


USERS = {
    "alice": Identity(uid=50001, username="alice", groups=frozenset({"gpu-users", "nlp-lab"})),
    "bob": Identity(uid=50002, username="bob", groups=frozenset({"gpu-users", "vision-lab"})),
    "carol": Identity(uid=50003, username="carol", groups=frozenset({"gpu-users"})),
    "dave": Identity(uid=50004, username="dave", groups=frozenset({"gpu-users", "nlp-lab"})),
    "mallory": Identity(uid=50005, username="mallory", groups=frozenset()),
    "root-admin": Identity(uid=50006, username="root-admin", groups=frozenset({"gpu-users", "gpu-admins"})),
}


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



@pytest.fixture
def broker_dir():
    path = Path(tempfile.mkdtemp(prefix="gb-", dir="/tmp"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def fake_gpus():
    return FakeGpus(2)


@pytest.fixture
def start_broker(broker_dir, fake_gpus):
    """Start a broker with one extra listener per test user (alice.sock, bob.sock, ...)."""
    running: list[ServiceThread] = []

    def _start(gpus=None, pid_owner=None, policy=None, monitoring_interval=None,
               notification_providers=None, outbox_interval=1.0, **scheduling) -> Broker:
        if policy is not None:
            (broker_dir / "policy.toml").write_text(policy)
        config = BrokerConfig(
            broker=BrokerSection(
                socket_path=str(broker_dir / "broker.sock"),
                state_dir=str(broker_dir),
                socket_group="",
                policy_path=str(broker_dir / "policy.toml"),
            ),
            scheduling=SchedulingSection(**scheduling),
            monitoring=MonitoringSection(interval=monitoring_interval or "10s"),
        )
        broker = Broker(
            config,
            gpus=gpus or fake_gpus,
            tick_interval=0.05,
            pid_owner=pid_owner or (lambda pid: None),
            lookup_identity=lookup_test_identity,
            notification_providers=notification_providers,
            outbox_interval=outbox_interval,
            extra_listeners=[(broker_dir / f"{name}.sock", ident) for name, ident in USERS.items()],
        )
        runner = ServiceThread(broker).start()
        broker.test_runner = runner  # lets a test stop and restart the broker
        running.append(runner)
        return broker

    yield _start
    for runner in running:
        runner.stop()


@pytest.fixture
def link(broker_dir):
    """Open a persistent connection as a test user: link("alice")."""
    links: list[BrokerLink] = []

    def _open(user: str | None = None, hello: bool = True) -> BrokerLink:
        path = broker_dir / (f"{user}.sock" if user else "broker.sock")
        connection = BrokerLink(path)
        links.append(connection)
        if hello:
            reply = connection.call("hello")
            assert reply.type == "welcome", reply
        return connection

    yield _open
    for connection in links:
        connection.close()


@pytest.fixture
def user_supervisor(broker_dir):
    """Start a supervisor for a test user, connected to the broker: user_supervisor("alice")."""
    from gpu_run.broker.backend import RemoteBackend

    started: list[tuple[SupervisorThread, Path]] = []

    def _start(user: str, **jobs_overrides):
        state = Path(tempfile.mkdtemp(prefix=f"gr-{user[:3]}-", dir="/tmp"))
        config = Config(
            server=ServerConfig(state_dir=str(state), broker="system", broker_socket=str(broker_dir / f"{user}.sock")),
            jobs=JobsConfig(**jobs_overrides),
        )
        backend = RemoteBackend(config.server.broker_socket, retry_min=0.05, retry_max=0.2, request_timeout=5)
        runner = SupervisorThread(Supervisor(config, broker=backend, poll_interval=0.05)).start()
        runner.state_dir = state
        runner.client = SupervisorClient(state / "supervisor.sock")
        runner.config = config
        started.append((runner, state))
        return runner

    def _restart(runner):
        runner.stop()
        backend = RemoteBackend(runner.config.server.broker_socket, retry_min=0.05, retry_max=0.2, request_timeout=5)
        again = SupervisorThread(Supervisor(runner.config, broker=backend, poll_interval=0.05)).start()
        again.state_dir, again.client, again.config = runner.state_dir, runner.client, runner.config
        started.append((again, runner.state_dir))
        return again

    _start.restart = _restart
    yield _start
    for runner, _ in started:
        runner.stop()
    for _, state in started:
        kill_recorded_jobs(state / "gpu-run.db")
        shutil.rmtree(state, ignore_errors=True)
