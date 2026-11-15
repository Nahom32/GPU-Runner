"""Broker configuration: ``/etc/gpu-run/broker.toml`` (spec section 10).

Who may use which GPUs belongs in the policy file (milestone 3). This file
holds where the broker lives and the timing of leases and the queue.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from gpu_run.durations import DurationError, parse_duration

DEFAULT_PATH = "/etc/gpu-run/broker.toml"


class BrokerConfigError(Exception):
    """Raised when the broker configuration cannot be read or validated."""


class BrokerSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    socket_path: str = "/run/gpu-run/broker.sock"
    state_dir: str = "/var/lib/gpu-run"
    socket_group: str = "gpu-users"
    policy_path: str = "/etc/gpu-run/policy.toml"


class SchedulingSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    heartbeat_interval: str = "10s"
    lease_ttl: str = "120s"
    reserve_after: str = "6h"
    max_queued: int = Field(default=4, ge=1)

    @field_validator("heartbeat_interval", "lease_ttl", "reserve_after")
    @classmethod
    def _duration(cls, value: str) -> str:
        try:
            parse_duration(value)
        except DurationError as exc:
            raise ValueError(str(exc)) from exc
        return value

    @property
    def heartbeat_seconds(self) -> float:
        return parse_duration(self.heartbeat_interval)

    @property
    def lease_ttl_seconds(self) -> float:
        return parse_duration(self.lease_ttl)

    @property
    def reserve_after_seconds(self) -> float:
        return parse_duration(self.reserve_after)


class MonitoringSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    interval: str = "10s"  # how often GPUs are sampled and policed
    retention: str = "14d"  # how long GPU samples are kept

    @field_validator("interval", "retention")
    @classmethod
    def _duration(cls, value: str) -> str:
        try:
            parse_duration(value)
        except DurationError as exc:
            raise ValueError(str(exc)) from exc
        return value

    @property
    def interval_seconds(self) -> float:
        return parse_duration(self.interval)

    @property
    def retention_seconds(self) -> float:
        return parse_duration(self.retention)


class TelegramSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    token_env: str = "GPU_BROKER_TELEGRAM_BOT_TOKEN"
    chat_id_env: str = "GPU_BROKER_TELEGRAM_CHAT_ID"
    api_url: str = "https://api.telegram.org"


class NotificationsSection(BaseModel):
    """Admin alerts, sent to the admin's chat (users configure their own)."""

    model_config = ConfigDict(extra="forbid")

    enabled_events: list[str] = [
        "UNLEASED_GPU_USE",
        "LEASE_ORPHANED",
        "LEASE_CONFLICT",
        "POLICY_VIOLATION",
        "POLICY_REJECTED",
        "GPU_HEALTH_WARNING",
    ]
    max_attempts: int = Field(default=8, ge=1)
    retry_base_seconds: float = Field(default=5.0, gt=0)
    telegram: TelegramSection = TelegramSection()


class BrokerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    broker: BrokerSection = BrokerSection()
    scheduling: SchedulingSection = SchedulingSection()
    monitoring: MonitoringSection = MonitoringSection()
    notifications: NotificationsSection = NotificationsSection()

    def socket_path(self) -> Path:
        return Path(self.broker.socket_path)

    def database_path(self) -> Path:
        return Path(self.broker.state_dir) / "broker.db"


def load_broker_config(path: str | Path | None = None) -> BrokerConfig:
    """Load the broker config; a missing file means the defaults."""
    target = Path(path or os.environ.get("GPU_BROKER_CONFIG") or DEFAULT_PATH)
    if not target.exists():
        return BrokerConfig()
    try:
        with target.open("rb") as fh:
            return BrokerConfig.model_validate(tomllib.load(fh))
    except (OSError, tomllib.TOMLDecodeError, ValidationError) as exc:
        raise BrokerConfigError(f"invalid broker config at {target}: {exc}") from exc
