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
  requests stop overtaking it. GPUs it cannot use stay available.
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
class Pending:
    lease_id: str
    gpus: int
    gpu_uuids: tuple[str, ...] | None
    requested_at: float  # epoch seconds
    connected: bool = True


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
) -> Schedule:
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

        candidates = list(request.gpu_uuids) if request.gpu_uuids is not None else usable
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
        result.waiting[request.lease_id] = reason

        if reserver is None and now - request.requested_at >= reserve_after:
            reserver = request.lease_id
            reserved = set(candidates)
    return result
