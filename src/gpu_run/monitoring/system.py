"""Host and process-tree sampling with psutil (spec section 5.9).

:class:`ProcessTreeSampler` measures a job's whole process tree: its
process count, combined CPU percent, and combined resident memory. CPU
percent is measured between consecutive samples, so the sampler keeps one
``psutil.Process`` per PID and the first sample of a new process reads 0.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import psutil


@dataclass(frozen=True)
class ProcessTreeSample:
    processes: int
    cpu_percent: float
    rss_bytes: int


@dataclass(frozen=True)
class HostSample:
    memory_total: int
    memory_available: int
    disk_total: int
    disk_free: int
    load_1m: float | None


class ProcessTreeSampler:
    def __init__(self) -> None:
        self._known: dict[int, dict[int, psutil.Process]] = {}  # root pid -> {pid: Process}

    def tracked(self) -> int:
        return len(self._known)

    def forget(self, root_pid: int) -> None:
        self._known.pop(root_pid, None)

    def sample(self, root_pid: int) -> ProcessTreeSample | None:
        """Sample the tree rooted at *root_pid*, or None if the root is gone."""
        try:
            root = psutil.Process(root_pid)
            members = [root, *root.children(recursive=True)]
        except psutil.Error:
            self.forget(root_pid)
            return None
        previous = self._known.get(root_pid, {})
        current: dict[int, psutil.Process] = {}
        cpu = 0.0
        rss = 0
        for proc in members:
            tracked = previous.get(proc.pid)
            try:
                if tracked is not None and tracked.create_time() == proc.create_time():
                    proc = tracked
                    cpu += proc.cpu_percent(None)
                else:
                    proc.cpu_percent(None)  # first reading starts the measurement
                rss += proc.memory_info().rss
                current[proc.pid] = proc
            except psutil.Error:
                continue
        self._known[root_pid] = current
        if not current:
            return None
        return ProcessTreeSample(processes=len(current), cpu_percent=cpu, rss_bytes=rss)


def sample_host(path: str | Path = "/") -> HostSample:
    """Host memory, the disk holding *path*, and the 1-minute load average."""
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage(str(path))
    try:
        load = os.getloadavg()[0]
    except (AttributeError, OSError):
        load = None
    return HostSample(
        memory_total=memory.total,
        memory_available=memory.available,
        disk_total=disk.total,
        disk_free=disk.free,
        load_1m=load,
    )
