"""NVIDIA GPU discovery through NVML.

Milestone 1 needs only the inventory (index, UUID, model name). Sampling and
the full adapter with a test fake arrive in milestone 2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GpuInfo:
    """One NVIDIA device as NVML reports it."""

    index: int
    uuid: str
    name: str


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def discover_gpus(nvml: Any | None = None) -> list[GpuInfo]:
    """List NVIDIA GPUs in NVML index order.

    Returns an empty list when NVML is unavailable (no driver, or a host such
    as macOS without NVIDIA GPUs); CPU-only jobs remain valid there.
    """
    if nvml is None:
        try:
            import pynvml as nvml  # provided by nvidia-ml-py
        except ImportError:
            return []
    error = getattr(nvml, "NVMLError", Exception)
    try:
        nvml.nvmlInit()
    except (error, OSError):
        return []
    try:
        gpus = []
        for index in range(nvml.nvmlDeviceGetCount()):
            handle = nvml.nvmlDeviceGetHandleByIndex(index)
            gpus.append(
                GpuInfo(
                    index=index,
                    uuid=_text(nvml.nvmlDeviceGetUUID(handle)),
                    name=_text(nvml.nvmlDeviceGetName(handle)),
                )
            )
        return gpus
    except (error, OSError):
        return []
    finally:
        try:
            nvml.nvmlShutdown()
        except (error, OSError):
            pass
