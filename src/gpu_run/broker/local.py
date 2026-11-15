"""In-process lease broker used by the supervisor until milestone 2.

It has the same shape as the client for the system-wide broker: requests
go in, and grants come back through a callback. It hands out exclusive
whole-GPU leases on the devices NVML reports and queues requests that do
not fit, granting the first queued request that fits whenever GPUs free up
(spec section 5.6). Because it runs inside one user's supervisor, it only
coordinates that user's jobs; coordinating users is the system broker's
job.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from gpu_run.ids import new_id
from gpu_run.monitoring.gpu import GpuInfo


class LeaseDenied(Exception):
    """Raised when a request can never be satisfied on this host."""


@dataclass(frozen=True)
class Lease:
    """An exclusive grant of specific GPUs to one job."""

    lease_id: str
    job_id: str
    gpu_uuids: tuple[str, ...]
    limits: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Request:
    job_id: str
    gpus: int
    gpu_ids: tuple[int, ...] | None
    limits: dict[str, Any]


GrantCallback = Callable[[Lease], None]


class LocalBroker:
    """Exclusive GPU leases with a first-fit queue, for a single supervisor."""

    def __init__(self, gpus: Sequence[GpuInfo]) -> None:
        self._gpus = list(gpus)
        self._by_index = {gpu.index: gpu for gpu in self._gpus}
        self._queue: list[_Request] = []
        self._leases: dict[str, Lease] = {}
        self._on_grant: GrantCallback | None = None

    # ---- inspection ----

    @property
    def inventory(self) -> list[GpuInfo]:
        return list(self._gpus)

    def active_leases(self) -> list[Lease]:
        return list(self._leases.values())

    def queue_position(self, job_id: str) -> int | None:
        """1-based position of *job_id* in the queue, or None if not queued."""
        for position, request in enumerate(self._queue, start=1):
            if request.job_id == job_id:
                return position
        return None

    # ---- requests ----

    def set_grant_callback(self, callback: GrantCallback) -> None:
        self._on_grant = callback

    def check(self, *, gpus: int, gpu_ids: Iterable[int] | None = None) -> None:
        """Raise :class:`LeaseDenied` if the request could never be granted here."""
        total = len(self._gpus)
        if gpus > total:
            hint = " Use --gpus 0 for a CPU-only job." if total == 0 else ""
            raise LeaseDenied(
                f"requested {gpus} GPU(s) but this host has {total}.{hint}"
            )
        for index in gpu_ids or ():
            if index not in self._by_index:
                raise LeaseDenied(
                    f"GPU {index} does not exist on this host "
                    f"(valid indices: {sorted(self._by_index) or 'none'})"
                )

    def request(
        self,
        job_id: str,
        *,
        gpus: int,
        gpu_ids: Iterable[int] | None = None,
        walltime_seconds: float | None = None,
    ) -> int | None:
        """Queue a request and grant whatever now fits.

        Returns the request's queue position if it is still waiting, or None
        if it was granted (the grant is delivered through the callback before
        this returns).
        """
        self.check(gpus=gpus, gpu_ids=gpu_ids)
        limits: dict[str, Any] = {}
        if walltime_seconds is not None:
            limits["walltime_seconds"] = walltime_seconds
        self._queue.append(
            _Request(
                job_id=job_id,
                gpus=gpus,
                gpu_ids=tuple(gpu_ids) if gpu_ids is not None else None,
                limits=limits,
            )
        )
        self._schedule()
        return self.queue_position(job_id)

    def cancel(self, job_id: str) -> bool:
        """Drop a queued request; True if one was queued."""
        for request in self._queue:
            if request.job_id == job_id:
                self._queue.remove(request)
                self._schedule()
                return True
        return False

    def release(self, lease_id: str) -> None:
        """Free a lease's GPUs and grant whatever now fits."""
        if self._leases.pop(lease_id, None) is not None:
            self._schedule()

    def reclaim(
        self, job_id: str, *, lease_id: str, gpu_uuids: Iterable[str]
    ) -> Lease:
        """Re-register a lease held by a job that survived a supervisor restart."""
        known = {gpu.uuid for gpu in self._gpus}
        lease = Lease(
            lease_id=lease_id,
            job_id=job_id,
            gpu_uuids=tuple(uuid for uuid in gpu_uuids if uuid in known),
        )
        self._leases[lease_id] = lease
        return lease

    # ---- scheduling ----

    def _busy(self) -> set[str]:
        return {uuid for lease in self._leases.values() for uuid in lease.gpu_uuids}

    def _schedule(self) -> None:
        """Grant queued requests in arrival order, skipping ones that do not fit."""
        granted: list[Lease] = []
        for request in list(self._queue):
            busy = self._busy()
            chosen = self._fit(request, busy)
            if chosen is None:
                continue
            self._queue.remove(request)
            lease = Lease(
                lease_id=new_id(),
                job_id=request.job_id,
                gpu_uuids=chosen,
                limits=dict(request.limits),
            )
            self._leases[lease.lease_id] = lease
            granted.append(lease)
        if self._on_grant is not None:
            for lease in granted:
                self._on_grant(lease)

    def _fit(self, request: _Request, busy: set[str]) -> tuple[str, ...] | None:
        if request.gpu_ids is not None:
            wanted = [self._by_index[index].uuid for index in request.gpu_ids]
            return tuple(wanted) if not busy.intersection(wanted) else None
        free = [gpu.uuid for gpu in self._gpus if gpu.uuid not in busy]
        if len(free) < request.gpus:
            return None
        return tuple(free[: request.gpus])
