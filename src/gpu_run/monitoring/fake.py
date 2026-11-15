"""An in-memory :class:`~gpu_run.monitoring.gpu.GpuBackend` for tests and development."""

from __future__ import annotations

from gpu_run.monitoring.gpu import GpuInfo, GpuProcess, GpuSample, GpuUnavailable


class FakeGpus:
    """Fake devices whose processes and utilization tests can set."""

    def __init__(self, count: int = 0, *, prefix: str = "GPU-fake", memory_total: int = 48 * 2**30) -> None:
        self._devices: list[GpuInfo] = []
        self._processes: dict[str, list[GpuProcess]] = {}
        self._samples: dict[str, GpuSample] = {}
        self.available = True
        for i in range(count):
            self.add(f"{prefix}-{i}", memory_total=memory_total)

    def add(self, uuid: str, *, name: str = "Fake GPU", memory_total: int = 48 * 2**30) -> None:
        self._devices.append(GpuInfo(index=len(self._devices), uuid=uuid, name=name, memory_total=memory_total))

    def remove(self, uuid: str) -> None:
        remaining = [d for d in self._devices if d.uuid != uuid]
        self._devices = [GpuInfo(i, d.uuid, d.name, d.memory_total) for i, d in enumerate(remaining)]

    def set_processes(self, uuid: str, processes: list[tuple[int, int | None]]) -> None:
        self._processes[uuid] = [GpuProcess(pid=pid, used_memory=mem) for pid, mem in processes]

    def set_utilization(self, uuid: str, percent: float, *, memory_used: int = 0) -> None:
        total = self._device(uuid).memory_total
        self._samples[uuid] = GpuSample(percent, memory_used, total)

    def _device(self, uuid: str) -> GpuInfo:
        if not self.available:
            raise GpuUnavailable("fake NVML is switched off")
        for device in self._devices:
            if device.uuid == uuid:
                return device
        raise GpuUnavailable(f"no GPU with UUID {uuid}")

    def devices(self) -> list[GpuInfo]:
        if not self.available:
            raise GpuUnavailable("fake NVML is switched off")
        return list(self._devices)

    def sample(self, uuid: str) -> GpuSample:
        device = self._device(uuid)
        return self._samples.get(uuid, GpuSample(0.0, 0, device.memory_total))

    def processes(self, uuid: str) -> list[GpuProcess]:
        self._device(uuid)
        return list(self._processes.get(uuid, []))
