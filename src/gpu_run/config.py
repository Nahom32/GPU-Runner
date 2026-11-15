"""Configuration loading, env-backed secrets, and redaction.

The parsed configuration stores environment variable *names* for secret
values, never the values themselves. Secret values must be resolved from the
environment at use time via :func:`collect_secrets` and masked with
:func:`redact` before persistence, logging, or diagnostics.
"""

import os
import tomllib
from pathlib import Path
from typing import Iterable, Literal, Mapping

from pydantic import BaseModel, ConfigDict, ValidationError

REDACTED = "[redacted]"

DEFAULT_CONFIG_PATH = "~/.config/gpu-run/config.toml"


class ConfigError(Exception):
    """Raised when configuration cannot be read, parsed, or validated."""


DEFAULT_ENV_ALLOWLIST: tuple[str, ...] = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "LC_ALL",
    "TZ",
    "TMPDIR",
    "LD_LIBRARY_PATH",
    "PYTHONPATH",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    "CONDA_DEFAULT_ENV",
    "CUDA_HOME",
    "HF_HOME",
)
"""Variables copied from the submitting shell into a job's environment.

``CUDA_VISIBLE_DEVICES`` is deliberately absent: it is always set from the
GPU lease, never inherited.
"""


class ServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "local"
    state_dir: str = "~/.local/state/gpu-run"
    socket_path: str | None = None
    broker: Literal["system", "local"] = "system"
    broker_socket: str = "/run/gpu-run/broker.sock"


class MonitorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    interval_seconds: float = 10
    retention_days: int = 14


class JobsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stop_grace_seconds: float = 10
    env_allowlist: list[str] = list(DEFAULT_ENV_ALLOWLIST)
    systemd_scopes: Literal["auto", "never"] = "auto"  # run each job in its own systemd user scope


class LogConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_bytes: int = 104857600
    backup_count: int = 3


class TelegramConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    token_env: str = "GPU_RUN_TELEGRAM_BOT_TOKEN"
    chat_id_env: str = "GPU_RUN_TELEGRAM_CHAT_ID"
    api_url: str = "https://api.telegram.org"  # or a self-hosted Bot API server


class NotificationsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled_events: list[str] = [
        "JOB_STARTED",
        "JOB_SUCCEEDED",
        "JOB_FAILED",
        "JOB_LOST",
        "JOB_TIMED_OUT",
        "JOB_PREEMPTED",
    ]
    max_attempts: int = 8
    retry_base_seconds: float = 5.0  # first retry delay; doubles each attempt, with jitter
    telegram: TelegramConfig = TelegramConfig()


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    server: ServerConfig = ServerConfig()
    monitor: MonitorConfig = MonitorConfig()
    jobs: JobsConfig = JobsConfig()
    logs: LogConfig = LogConfig()
    notifications: NotificationsConfig = NotificationsConfig()

    def state_dir(self) -> Path:
        """The per-user state directory, with ``~`` expanded."""
        return Path(self.server.state_dir).expanduser()

    def database_path(self) -> Path:
        return self.state_dir() / "gpu-run.db"

    def jobs_dir(self) -> Path:
        return self.state_dir() / "jobs"

    def socket_path(self) -> Path:
        """The supervisor socket: explicit ``socket_path`` or ``<state_dir>/supervisor.sock``."""
        if self.server.socket_path:
            return Path(self.server.socket_path).expanduser()
        return self.state_dir() / "supervisor.sock"


class _JobOverridesModel(BaseModel):
    """Strict internal model behind :class:`JobOverrides` (rejects unknown keys)."""

    model_config = ConfigDict(extra="forbid")

    cwd: str | None = None
    env_allowlist: list[str] = []
    disable_oom_detection: bool = False
    disable_stall_detection: bool = False

    def to_overrides(self) -> "JobOverrides":
        return JobOverrides(
            cwd=self.cwd,
            env_allowlist=list(self.env_allowlist),
            disable_oom_detection=self.disable_oom_detection,
            disable_stall_detection=self.disable_stall_detection,
        )


class JobOverrides:
    """Per-submit job overrides validated transactionally at submit time.

    Keep this a plain class rather than a Pydantic model: validation happens
    at the submission boundary where an invalid override must surface as a
    :class:`ConfigError`, not leak Pydantic's own exception type.
    """

    __slots__ = ("cwd", "env_allowlist", "disable_oom_detection", "disable_stall_detection")

    def __init__(
        self,
        cwd: str | None = None,
        env_allowlist: Iterable[str] | None = None,
        disable_oom_detection: bool = False,
        disable_stall_detection: bool = False,
    ) -> None:
        self.cwd = cwd
        self.env_allowlist = list(env_allowlist or ())
        self.disable_oom_detection = disable_oom_detection
        self.disable_stall_detection = disable_stall_detection

    @classmethod
    def model_validate(cls, data: Mapping[str, object]) -> "JobOverrides":
        try:
            return _JobOverridesModel.model_validate(dict(data)).to_overrides()
        except ValidationError as exc:
            raise ConfigError(f"invalid job overrides: {exc}") from exc


def load_config(path: str | Path | None = None) -> Config:
    """Load configuration from a TOML file.

    A missing file yields the built-in defaults. Unknown keys, wrong types,
    and malformed TOML raise :class:`ConfigError`.
    """
    config_path = Path(path).expanduser() if path else Path(DEFAULT_CONFIG_PATH).expanduser()
    if not config_path.exists():
        return Config()
    try:
        with config_path.open("rb") as handle:
            data = tomllib.load(handle)
        return Config.model_validate(data)
    except (OSError, tomllib.TOMLDecodeError, ValidationError) as exc:
        raise ConfigError(f"invalid config at {config_path}: {exc}") from exc


def secret_env_names(config: Config) -> set[str]:
    """Environment variable names that carry secret values."""
    names = {
        config.notifications.telegram.token_env,
        config.notifications.telegram.chat_id_env,
    }
    return {name for name in names if name}


def collect_secrets(config: Config, environ: Mapping[str, str] | None = None) -> set[str]:
    """Resolve currently-visible secret values from the environment."""
    environment = os.environ if environ is None else environ
    return {value for name in secret_env_names(config) if (value := environment.get(name))}


def redact(text: str, secrets: Iterable[str]) -> str:
    """Replace every occurrence of a non-empty secret with ``[redacted]``."""
    for secret in secrets:
        if secret:
            text = text.replace(secret, REDACTED)
    return text