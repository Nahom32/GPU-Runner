"""NVIDIA GPU access through NVML, behind a small adapter.

:class:`NvmlGpus` wraps ``nvidia-ml-py``; :class:`gpu_run.monitoring.fake.FakeGpus`
implements the same three methods for tests and for development on hosts
without NVIDIA GPUs. Callers depend only on :class:`GpuBackend`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


class GpuUnavailable(Exception):
    """Raised when NVML (or a device) cannot be queried."""


@dataclass(frozen=True)
class GpuInfo:
    """One device as NVML reports it."""

    index: int
    uuid: str
    name: str
    memory_total: int = 0


@dataclass(frozen=True)
class GpuSample:
    utilization_percent: float | None
    memory_used: int | None
    memory_total: int | None
    temperature_c: float | None = None
    power_watts: float | None = None


@dataclass(frozen=True)
class GpuProcess:
    pid: int
    used_memory: int | None


class GpuBackend(Protocol):
    def devices(self) -> list[GpuInfo]: ...

    def sample(self, uuid: str) -> GpuSample: ...

    def processes(self, uuid: str) -> list[GpuProcess]: ...


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


class NvmlGpus:
    """:class:`GpuBackend` over a live NVML library (``pynvml`` by default)."""

    def __init__(self, nvml: Any | None = None) -> None:
        self._nvml = nvml
        self._initialized = False

    def _lib(self) -> Any:
        if self._nvml is None:
            try:
                import pynvml  # provided by nvidia-ml-py
            except ImportError as exc:
                raise GpuUnavailable("nvidia-ml-py is not installed") from exc
            self._nvml = pynvml
        if not self._initialized:
            try:
                self._nvml.nvmlInit()
            except Exception as exc:  # NVMLError, OSError: no driver or library
                raise GpuUnavailable(f"NVML is unavailable: {exc}") from exc
            self._initialized = True
        return self._nvml

    def close(self) -> None:
        if self._initialized:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._initialized = False

    def devices(self) -> list[GpuInfo]:
        nvml = self._lib()
        try:
            found = []
            for index in range(nvml.nvmlDeviceGetCount()):
                handle = nvml.nvmlDeviceGetHandleByIndex(index)
                total = 0
                if hasattr(nvml, "nvmlDeviceGetMemoryInfo"):
                    total = int(nvml.nvmlDeviceGetMemoryInfo(handle).total)
                found.append(
                    GpuInfo(
                        index=index,
                        uuid=_text(nvml.nvmlDeviceGetUUID(handle)),
                        name=_text(nvml.nvmlDeviceGetName(handle)),
                        memory_total=total,
                    )
                )
            return found
        except Exception as exc:
            raise GpuUnavailable(f"cannot list GPUs: {exc}") from exc

    def _handle(self, uuid: str) -> Any:
        nvml = self._lib()
        for index in range(nvml.nvmlDeviceGetCount()):
            handle = nvml.nvmlDeviceGetHandleByIndex(index)
            if _text(nvml.nvmlDeviceGetUUID(handle)) == uuid:
                return handle
        raise GpuUnavailable(f"no GPU with UUID {uuid}")

    def sample(self, uuid: str) -> GpuSample:
        nvml = self._lib()
        handle = self._handle(uuid)
        util = mem_used = mem_total = temp = power = None
        try:
            util = float(nvml.nvmlDeviceGetUtilizationRates(handle).gpu)
        except Exception:
            pass
        try:
            memory = nvml.nvmlDeviceGetMemoryInfo(handle)
            mem_used, mem_total = int(memory.used), int(memory.total)
        except Exception:
            pass
        try:
            temp = float(nvml.nvmlDeviceGetTemperature(handle, getattr(nvml, "NVML_TEMPERATURE_GPU", 0)))
        except Exception:
            pass
        try:
            power = nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
        except Exception:
            pass
        return GpuSample(util, mem_used, mem_total, temp, power)

    def processes(self, uuid: str) -> list[GpuProcess]:
        nvml = self._lib()
        handle = self._handle(uuid)
        try:
            running = nvml.nvmlDeviceGetComputeRunningProcesses(handle)
        except Exception as exc:
            raise GpuUnavailable(f"cannot list processes on {uuid}: {exc}") from exc
        result = []
        for proc in running:
            used = getattr(proc, "usedGpuMemory", None)
            result.append(GpuProcess(pid=int(proc.pid), used_memory=int(used) if used is not None else None))
        return result


def discover_gpus(nvml: Any | None = None) -> list[GpuInfo]:
    """List NVIDIA GPUs in index order; empty when NVML is unavailable."""
    backend = NvmlGpus(nvml)
    try:
        return backend.devices()
    except GpuUnavailable:
        return []
    finally:
        backend.close()
