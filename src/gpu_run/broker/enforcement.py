"""Applying the policy to one request (spec sections 5.6 and 6).

Pure functions the broker calls at submit time and on every scheduling
pass. Every denial names the rule that caused it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

from gpu_run.broker.identity import Identity
from gpu_run.broker.policy import GpuRef, Reservation
from gpu_run.broker.resolution import EffectiveLimits
from gpu_run.broker.scheduler import Cap, GpuSlot
from gpu_run.durations import format_duration


class Denied(Exception):
    """A request the policy can never allow."""


def _plural(n: int) -> str:
    return f"{n} GPU" + ("" if n == 1 else "s")


def _matches(ref: GpuRef, slot: GpuSlot) -> bool:
    return ref == slot.index or ref == slot.uuid


def check_request(
    who: Identity,
    limits: EffectiveLimits,
    *,
    gpus: int,
    gpu_uuids: Sequence[str] | None,
    walltime_seconds: float | None,
    slots: Sequence[GpuSlot],
) -> float | None:
    """Raise :class:`Denied` for a request the policy forbids; return its effective walltime."""
    src = limits.sources
    present = [slot for slot in slots if slot.present]
    allowed = [slot for slot in present if limits.allows_gpu(slot.index, slot.uuid)]

    if gpu_uuids is not None:
        allowed_uuids = {slot.uuid for slot in allowed}
        by_uuid = {slot.uuid: slot for slot in present}
        for uuid in gpu_uuids:
            if uuid not in allowed_uuids:
                label = by_uuid[uuid].index if uuid in by_uuid else uuid
                raise Denied(f"GPU {label} is not available to {who.username} (gpus from {src['gpus']})")

    if limits.max_gpus is not None and gpus > limits.max_gpus:
        raise Denied(
            f"requested {_plural(gpus)} but {who.username} may hold at most "
            f"{limits.max_gpus} ({src['max_gpus']}.max_gpus)"
        )
    for cap in limits.group_caps:
        if gpus > cap.limit:
            raise Denied(
                f"requested {_plural(gpus)} but group {cap.group} may hold at most "
                f"{cap.limit} in total (groups.{cap.group}.group_max_gpus)"
            )
    if gpus > len(allowed):
        if len(allowed) == len(present):
            hint = " Use --gpus 0 for a CPU-only job." if not present else ""
            raise Denied(f"requested {_plural(gpus)} but this host has {len(present)}.{hint}")
        raise Denied(
            f"requested {_plural(gpus)} but only {len(allowed)} are available to "
            f"{who.username} (gpus from {src['gpus']})"
        )

    maximum = limits.max_walltime_seconds
    if walltime_seconds is not None and maximum is not None and walltime_seconds > maximum:
        raise Denied(
            f"a time limit of {format_duration(walltime_seconds)} exceeds {who.username}'s maximum "
            f"of {format_duration(maximum)} ({src['max_walltime']}.max_walltime)"
        )
    effective = walltime_seconds if walltime_seconds is not None else limits.default_walltime_seconds
    if maximum is not None:
        effective = maximum if effective is None else min(effective, maximum)
    return effective


def lease_limits(limits: EffectiveLimits, walltime_seconds: float | None) -> dict[str, Any]:
    """The limits recorded on a lease and applied by the holder's supervisor."""
    recorded: dict[str, Any] = {"gpu_memory_action": limits.gpu_memory_action}
    for key, value in (
        ("walltime_seconds", walltime_seconds),
        ("max_memory_bytes", limits.max_memory_bytes),
        ("max_cpus", limits.max_cpus),
        ("max_gpu_memory_bytes", limits.max_gpu_memory_bytes),
    ):
        if value is not None:
            recorded[key] = value
    return recorded


def caps_for(who: Identity, limits: EffectiveLimits) -> tuple[Cap, ...]:
    caps = []
    if limits.max_gpus is not None:
        caps.append(
            Cap(
                f"user:{who.uid}",
                limits.max_gpus,
                f"{who.username} already holds {{used}} of {{limit}} GPU(s) ({limits.sources['max_gpus']}.max_gpus)",
            )
        )
    for cap in limits.group_caps:
        caps.append(
            Cap(
                f"group:{cap.group}",
                cap.limit,
                f"group {cap.group} already holds {{used}} of {{limit}} GPU(s) "
                f"(groups.{cap.group}.group_max_gpus)",
            )
        )
    return tuple(caps)


def usage(holdings: Iterable[tuple[Identity, int]], group_names: Iterable[str]) -> dict[str, int]:
    """GPUs currently held per user and per capped group."""
    capped = set(group_names)
    totals: dict[str, int] = {}
    for owner, count in holdings:
        key = f"user:{owner.uid}"
        totals[key] = totals.get(key, 0) + count
        for group in owner.groups & capped:
            totals[f"group:{group}"] = totals.get(f"group:{group}", 0) + count
    return totals


@dataclass(frozen=True)
class Allowed:
    uuids: frozenset[str] | None  # None: any usable GPU
    note: str | None


def allowed_gpus(
    who: Identity,
    limits: EffectiveLimits,
    reservations: Sequence[Reservation],
    slots: Sequence[GpuSlot],
    *,
    now: float,
    walltime_seconds: float | None,
) -> Allowed:
    """GPUs this request may be granted right now, after the policy and reservations.

    A reservation keeps its GPUs for its group during the window. Before the
    window opens, a non-member is kept off those GPUs if their job could
    still be running when it starts (an unlimited walltime always could).
    """
    permitted = {slot.uuid for slot in slots if limits.allows_gpu(slot.index, slot.uuid)}
    notes = []
    for reservation in reservations:
        if who.in_group(reservation.group):
            continue
        starts, ends = reservation.starts.timestamp(), reservation.ends.timestamp()
        if now >= ends:
            continue
        overlaps = now >= starts or walltime_seconds is None or now + walltime_seconds > starts
        if not overlaps:
            continue
        reserved = {slot.uuid for slot in slots if any(_matches(ref, slot) for ref in reservation.gpus)}
        if reserved & permitted:
            permitted -= reserved
            labels = ", ".join(str(slot.index) for slot in slots if slot.uuid in reserved)
            until = datetime.fromtimestamp(ends, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            note = f"GPU {labels} reserved for {reservation.group} until {until}"
            if reservation.note:
                note += f" ({reservation.note})"
            notes.append(note)
    everything = {slot.uuid for slot in slots}
    if permitted == everything and not notes:
        return Allowed(None, None)
    return Allowed(frozenset(permitted), "; ".join(notes) or None)
