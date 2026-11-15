"""Finding GPU use that breaks the rules (spec section 5.8).

A pure function over what NVML reports: the compute processes on each
GPU, who holds each GPU, and who owns each process.

- A process on a GPU its owner does not hold is *unleased* use, whether
  the GPU is free or leased to someone else.
- The holder's processes on one GPU together above the lease's
  ``max_gpu_memory_bytes`` are a *gpu_memory* violation, with the lease's
  ``gpu_memory_action`` (warn or kill).

Processes whose owner cannot be found (for example, they already exited)
are skipped rather than blamed on anyone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping, Sequence

from gpu_run.monitoring.gpu import GpuProcess


@dataclass(frozen=True)
class Violation:
    kind: Literal["unleased", "gpu_memory"]
    gpu_uuid: str
    pid: int | None
    uid: int | None
    username: str | None
    lease_id: str | None
    used_memory: int | None
    limit: int | None
    action: str | None


def find_violations(
    processes: Mapping[str, Sequence[GpuProcess]],
    holders: Mapping[str, Mapping[str, Any]],
    *,
    pid_owner: Callable[[int], int | None],
    username: Callable[[int], str],
) -> list[Violation]:
    found: list[Violation] = []
    for uuid, procs in processes.items():
        lease = holders.get(uuid)
        holder_memory = 0
        for proc in procs:
            owner = pid_owner(proc.pid)
            if owner is None:
                continue
            if lease is not None and owner == lease["uid"]:
                holder_memory += proc.used_memory or 0
                continue
            found.append(
                Violation("unleased", uuid, proc.pid, owner, username(owner), None, proc.used_memory, None, None)
            )
        if lease is None:
            continue
        limit = (lease.get("limits") or {}).get("max_gpu_memory_bytes")
        if limit and holder_memory > limit:
            found.append(
                Violation(
                    "gpu_memory", uuid, None, lease["uid"], lease["username"], lease["id"], holder_memory, limit,
                    (lease.get("limits") or {}).get("gpu_memory_action", "warn"),
                )
            )
    return found
