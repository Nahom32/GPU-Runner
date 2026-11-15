"""Pure scheduling decisions for the broker (spec section 5.6).

:func:`schedule` scans the queue in arrival order and grants every request
that fits on free GPUs (first fit), returning a reason for each request
that still waits. Rules:

- Drained and missing GPUs are never granted.
- A request for specific GPUs waits until exactly those are free.
- A request whose supervisor is disconnected keeps its place but is
  skipped: granting it would hold GPUs nobody is ready to use.
- Starvation guard: once the oldest waiting request has waited longer than
  ``reserve_after``, the GPUs it could use are reserved for it, so smaller
  requests stop overtaking it. GPUs it cannot use stay available, and a
  request held back by a cap reserves nothing.
- Policy (milestone 3): a request may only use its ``allowed`` GPUs, and it
  waits while granting it would exceed any of its ``caps`` (a user's
  max_gpus, or a group's combined group_max_gpus). Caps count current
  holdings (``usage``) plus grants made earlier in the same pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence


@dataclass(frozen=True)
class GpuSlot:
    uuid: str
    index: int
    present: bool = True
    drained: bool = False


@dataclass(frozen=True)
class Cap:
    """A limit on GPUs held under *key*; *label* may use {used} and {limit}."""

    key: str
    limit: int
    label: str


@dataclass(frozen=True)
class Pending:
    lease_id: str
    gpus: int
    gpu_uuids: tuple[str, ...] | None
    requested_at: float  # epoch seconds
    connected: bool = True
    caps: tuple[Cap, ...] = ()
    allowed: frozenset[str] | None = None  # None: any usable GPU
    restricted: str | None = None  # why some GPUs are off-limits right now


@dataclass(frozen=True)
class Grant:
    lease_id: str
    gpu_uuids: tuple[str, ...]


@dataclass
class Schedule:
    grants: list[Grant] = field(default_factory=list)
    waiting: dict[str, str] = field(default_factory=dict)


class Infeasible(Exception):
    """A request that can never be granted on this host."""


def check_feasible(gpus: int, gpu_uuids: Sequence[str] | None, inventory: Iterable[GpuSlot]) -> None:
    """Raise :class:`Infeasible` if no future state could satisfy the request.

    Drained GPUs count, because an admin can undrain them; missing ones do not.
    """
    present = [slot for slot in inventory if slot.present]
    if gpu_uuids is not None:
        known = {slot.uuid for slot in present}
        missing = [uuid for uuid in gpu_uuids if uuid not in known]
        if missing:
            raise Infeasible(f"GPU {', '.join(missing)} does not exist on this host")
        return
    if gpus > len(present):
        hint = " Use --gpus 0 for a CPU-only job." if not present else ""
        raise Infeasible(f"requested {gpus} GPU(s) but this host has {len(present)}.{hint}")


def _plural(n: int) -> str:
    return f"{n} GPU" + ("" if n == 1 else "s")


def schedule(
    queue: Iterable[Pending],
    gpus: Sequence[GpuSlot],
    busy: set[str],
    *,
    now: float,
    reserve_after: float,
    usage: dict[str, int] | None = None,
) -> Schedule:
    held = dict(usage or {})
    usable = [slot.uuid for slot in sorted(gpus, key=lambda s: s.index) if slot.present and not slot.drained]
    usable_set = set(usable)
    free = [uuid for uuid in usable if uuid not in busy]
    reserved: set[str] = set()
    reserver: str | None = None
    result = Schedule()

    for request in sorted(queue, key=lambda r: (r.requested_at, r.lease_id)):
        if not request.connected:
            result.waiting[request.lease_id] = "waiting: the owner's supervisor is disconnected"
            continue

        over = next((cap for cap in request.caps if held.get(cap.key, 0) + request.gpus > cap.limit), None)
        if over is not None:
            used = held.get(over.key, 0)
            result.waiting[request.lease_id] = "waiting: " + over.label.format(used=used, limit=over.limit)
            continue

        candidates = list(request.gpu_uuids) if request.gpu_uuids is not None else usable
        if request.allowed is not None:
            if request.gpu_uuids is None:
                candidates = [uuid for uuid in candidates if uuid in request.allowed]
            elif not set(candidates) <= request.allowed:
                reason = f"waiting for GPU {', '.join(request.gpu_uuids)}"
                if request.restricted:
                    reason += f"; {request.restricted}"
                result.waiting[request.lease_id] = reason
                continue
        blocked = reserved if request.lease_id != reserver else set()
        available = [uuid for uuid in candidates if uuid in free and uuid not in blocked]

        chosen: tuple[str, ...] | None = None
        if request.gpu_uuids is not None:
            if len(available) == len(candidates) and set(candidates) <= usable_set:
                chosen = tuple(candidates)
        elif len(available) >= request.gpus:
            chosen = tuple(available[: request.gpus])

        if chosen is not None:
            result.grants.append(Grant(request.lease_id, chosen))
            free = [uuid for uuid in free if uuid not in chosen]
            for cap in request.caps:
                held[cap.key] = held.get(cap.key, 0) + request.gpus
            continue

        would_fit = [uuid for uuid in candidates if uuid in free]
        if blocked and (
            (request.gpu_uuids is not None and len(would_fit) == len(candidates))
            or (request.gpu_uuids is None and len(would_fit) >= request.gpus)
        ):
            reason = "waiting: GPUs are reserved for an older request that has waited too long"
        elif request.gpu_uuids is not None:
            reason = f"waiting for GPU {', '.join(request.gpu_uuids)}"
        else:
            reason = f"waiting for {_plural(request.gpus)}"
        if request.restricted:
            reason += f"; {request.restricted}"
        result.waiting[request.lease_id] = reason

        if reserver is None and now - request.requested_at >= reserve_after:
            reserver = request.lease_id
            reserved = set(candidates)
    return result
