"""The admin-owned policy file, ``/etc/gpu-run/policy.toml`` (spec section 6).

The policy says who may use the broker, which GPUs each user or group may
lease, and the limits that apply to their jobs. It contains no secrets.
Parsing never touches the inventory: GPU references (indices or UUIDs) are
matched against the live inventory when they are used.
"""

from __future__ import annotations

import hashlib
import tomllib
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from gpu_run.durations import DurationError, parse_duration, parse_size

DEFAULT_POLICY_PATH = "/etc/gpu-run/policy.toml"

GpuRef = Union[int, str]


class PolicyError(Exception):
    """Raised for a policy that cannot be read or is invalid."""


def _check_duration(value: str | None) -> str | None:
    if value is not None:
        try:
            parse_duration(value)
        except DurationError as exc:
            raise ValueError(str(exc)) from exc
    return value


def _check_size(value: str | None) -> str | None:
    if value is not None:
        try:
            parse_size(value)
        except DurationError as exc:
            raise ValueError(str(exc)) from exc
    return value


class LimitFields(BaseModel):
    """Fields shared by [defaults], [groups.<name>], and [users.<name>]. None means unset."""

    model_config = ConfigDict(extra="forbid")

    gpus: Literal["all"] | list[GpuRef] | None = None
    max_gpus: int | None = Field(default=None, ge=0)
    max_queued: int | None = Field(default=None, ge=1)
    max_walltime: str | None = None
    default_walltime: str | None = None
    max_memory: str | None = None
    max_cpus: float | None = Field(default=None, gt=0)
    max_gpu_memory: str | None = None
    gpu_memory_action: Literal["warn", "kill"] | None = None

    _durations = field_validator("max_walltime", "default_walltime")(classmethod(lambda cls, v: _check_duration(v)))
    _sizes = field_validator("max_memory", "max_gpu_memory")(classmethod(lambda cls, v: _check_size(v)))

    @field_validator("gpus")
    @classmethod
    def _check_gpus(cls, value: Any) -> Any:
        if isinstance(value, list):
            for ref in value:
                if isinstance(ref, bool) or (isinstance(ref, int) and ref < 0):
                    raise ValueError("gpus must list GPU indices (0, 1, ...) or UUIDs")
            if len(set(map(str, value))) != len(value):
                raise ValueError("gpus must not repeat a GPU")
        return value

    @model_validator(mode="after")
    def _default_within_max(self) -> "LimitFields":
        if self.default_walltime and self.max_walltime:
            if parse_duration(self.default_walltime) > parse_duration(self.max_walltime):
                raise ValueError("default_walltime must not exceed max_walltime")
        return self

    # Parsed values (seconds / bytes); None means no limit.
    @property
    def max_walltime_seconds(self) -> float | None:
        return parse_duration(self.max_walltime) if self.max_walltime else None

    @property
    def default_walltime_seconds(self) -> float | None:
        return parse_duration(self.default_walltime) if self.default_walltime else None

    @property
    def max_memory_bytes(self) -> int | None:
        return parse_size(self.max_memory) if self.max_memory else None

    @property
    def max_gpu_memory_bytes(self) -> int | None:
        return parse_size(self.max_gpu_memory) if self.max_gpu_memory else None


class Defaults(LimitFields):
    gpus: Literal["all"] | list[GpuRef] = "all"
    max_queued: int = Field(default=4, ge=1)
    gpu_memory_action: Literal["warn", "kill"] = "warn"


class GroupRules(LimitFields):
    group_max_gpus: int | None = Field(default=None, ge=0)


class UserRules(LimitFields):
    pass


class Reservation(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    group: str
    gpus: list[GpuRef] = Field(min_length=1)
    starts: datetime = Field(alias="from")
    ends: datetime = Field(alias="until")
    note: str = ""

    @field_validator("starts", "ends")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("include a UTC offset, like 2026-11-20T00:00:00Z")
        return value

    @model_validator(mode="after")
    def _ordered(self) -> "Reservation":
        if self.ends <= self.starts:
            raise ValueError("until must be later than from")
        return self


class Access(BaseModel):
    model_config = ConfigDict(extra="forbid")

    users_group: str = "gpu-users"
    admins_group: str = "gpu-admins"


class Policy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1]
    access: Access = Access()
    defaults: Defaults = Defaults()
    groups: dict[str, GroupRules] = {}
    users: dict[str, UserRules] = {}
    reservations: list[Reservation] = []


def policy_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_policy(text: str) -> Policy:
    """Parse and validate policy TOML; every failure is a :class:`PolicyError`."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise PolicyError(f"the policy is not valid TOML: {exc}") from exc
    try:
        return Policy.model_validate(data)
    except ValidationError as exc:
        problems = []
        for error in exc.errors():
            where = ".".join(str(part) for part in error["loc"]) or "policy"
            problems.append(f"{where}: {error['msg']}")
        raise PolicyError("invalid policy:\n  " + "\n  ".join(problems)) from exc


def load_policy(path: str | Path) -> tuple[Policy, str]:
    """Read and parse a policy file, returning it with the SHA-256 of its text."""
    target = Path(path)
    try:
        text = target.read_text(encoding="utf-8")
    except OSError as exc:
        raise PolicyError(f"cannot read the policy at {target}: {exc}") from exc
    return parse_policy(text), policy_hash(text)


# With no policy file, anyone who can reach the socket may use any GPU (the
# socket's group permissions are the only gate) and nothing is capped.
DEFAULT_POLICY = Policy(version=1, access=Access(users_group="", admins_group="gpu-admins"))
