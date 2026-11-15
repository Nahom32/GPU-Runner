"""Effective limits for one user (spec section 6.3).

For each field, the first of these that sets it wins:

1. ``[users.<name>]``;
2. the user's groups that appear in the policy, combining several with the
   *most permissive* value (``gpus`` lists are unioned, and ``"all"`` beats
   any list);
3. ``[defaults]``.

``group_max_gpus`` is not a personal limit: every group cap the user is
subject to applies in addition, to the group's combined usage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Literal

from gpu_run.broker.policy import GpuRef, LimitFields, Policy
from gpu_run.durations import parse_duration, parse_size

FIELDS = (
    "gpus",
    "max_gpus",
    "max_queued",
    "max_walltime",
    "default_walltime",
    "max_memory",
    "max_cpus",
    "max_gpu_memory",
    "gpu_memory_action",
)


@dataclass(frozen=True)
class GroupCap:
    group: str
    limit: int


@dataclass(frozen=True)
class EffectiveLimits:
    gpus: Literal["all"] | tuple[GpuRef, ...]
    max_gpus: int | None
    max_queued: int
    max_walltime_seconds: float | None
    default_walltime_seconds: float | None
    max_memory_bytes: int | None
    max_cpus: float | None
    max_gpu_memory_bytes: int | None
    gpu_memory_action: str
    group_caps: tuple[GroupCap, ...] = ()
    sources: dict[str, str] = field(default_factory=dict)

    def allows_gpu(self, index: int, uuid: str) -> bool:
        return self.gpus == "all" or index in self.gpus or uuid in self.gpus


def _more_permissive(name: str, a: Any, b: Any) -> bool:
    """True if value *a* is more permissive than *b* for field *name*."""
    if name == "gpus":
        return False  # combined by union instead
    if name == "gpu_memory_action":
        return a == "warn" and b == "kill"
    if name in ("max_memory", "max_gpu_memory"):
        size_a, size_b = parse_size(a), parse_size(b)
        if size_a is None or size_b is None:
            return size_a is None and size_b is not None
        return size_a > size_b
    if name in ("max_walltime", "default_walltime"):
        return parse_duration(a) > parse_duration(b)
    return a > b


def _combine_groups(name: str, rules: list[tuple[str, LimitFields]]) -> tuple[Any, str] | None:
    setting = [(group, getattr(r, name)) for group, r in rules if getattr(r, name) is not None]
    if not setting:
        return None
    if name == "gpus":
        if any(value == "all" for _, value in setting):
            return "all", " + ".join(f"groups.{g}" for g, v in setting if v == "all")
        union: list[GpuRef] = []
        for _, value in setting:
            for ref in value:
                if ref not in union:
                    union.append(ref)
        union.sort(key=lambda ref: (isinstance(ref, str), ref))
        return tuple(union), " + ".join(f"groups.{g}" for g, _ in setting)
    best_group, best = setting[0]
    for group, value in setting[1:]:
        if _more_permissive(name, value, best):
            best_group, best = group, value
    return best, f"groups.{best_group}"


def resolve(policy: Policy, username: str, groups: Iterable[str]) -> EffectiveLimits:
    """Compute *username*'s effective limits from the policy and their Unix groups."""
    member_of = sorted(g for g in set(groups) if g in policy.groups)
    group_rules = [(g, policy.groups[g]) for g in member_of]
    user_rules = policy.users.get(username)

    raw: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for name in FIELDS:
        if user_rules is not None and getattr(user_rules, name) is not None:
            raw[name], sources[name] = getattr(user_rules, name), f"users.{username}"
            continue
        combined = _combine_groups(name, group_rules)
        if combined is not None:
            raw[name], sources[name] = combined
            continue
        raw[name], sources[name] = getattr(policy.defaults, name), "defaults"

    gpus = raw["gpus"] if raw["gpus"] == "all" else tuple(raw["gpus"])
    caps = tuple(
        GroupCap(g, rules.group_max_gpus) for g, rules in group_rules if rules.group_max_gpus is not None
    )
    return EffectiveLimits(
        gpus=gpus,
        max_gpus=raw["max_gpus"],
        max_queued=raw["max_queued"],
        max_walltime_seconds=parse_duration(raw["max_walltime"]) if raw["max_walltime"] else None,
        default_walltime_seconds=parse_duration(raw["default_walltime"]) if raw["default_walltime"] else None,
        max_memory_bytes=parse_size(raw["max_memory"]) if raw["max_memory"] else None,
        max_cpus=raw["max_cpus"],
        max_gpu_memory_bytes=parse_size(raw["max_gpu_memory"]) if raw["max_gpu_memory"] else None,
        gpu_memory_action=raw["gpu_memory_action"],
        group_caps=caps,
        sources=sources,
    )
