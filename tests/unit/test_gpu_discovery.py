from gpu_run.monitoring.gpu import GpuInfo, discover_gpus


class FakeNvml:
    class NVMLError(Exception):
        pass

    def __init__(self, devices, fail_init=False):
        self.devices = devices
        self.fail_init = fail_init
        self.shutdown_called = False

    def nvmlInit(self):
        if self.fail_init:
            raise self.NVMLError("NVML Shared Library Not Found")

    def nvmlShutdown(self):
        self.shutdown_called = True

    def nvmlDeviceGetCount(self):
        return len(self.devices)

    def nvmlDeviceGetHandleByIndex(self, index):
        return index

    def nvmlDeviceGetUUID(self, handle):
        return self.devices[handle][0]

    def nvmlDeviceGetName(self, handle):
        return self.devices[handle][1]


def test_discover_lists_devices_in_index_order():
    nvml = FakeNvml([("GPU-aaa", "NVIDIA A6000"), (b"GPU-bbb", b"NVIDIA A6000")])
    assert discover_gpus(nvml) == [
        GpuInfo(index=0, uuid="GPU-aaa", name="NVIDIA A6000"),
        GpuInfo(index=1, uuid="GPU-bbb", name="NVIDIA A6000"),
    ]
    assert nvml.shutdown_called


def test_missing_nvml_means_no_gpus():
    assert discover_gpus(FakeNvml([], fail_init=True)) == []


# ---- adapter and fake (milestone 2) ----

import pytest  # noqa: E402

from gpu_run.monitoring.fake import FakeGpus  # noqa: E402
from gpu_run.monitoring.gpu import GpuProcess, GpuUnavailable, NvmlGpus  # noqa: E402


class FullNvml(FakeNvml):
    def nvmlDeviceGetMemoryInfo(self, handle):
        return type("Mem", (), {"total": 48 * 2**30, "used": 2**30})()

    def nvmlDeviceGetUtilizationRates(self, handle):
        return type("Util", (), {"gpu": 87})()

    def nvmlDeviceGetTemperature(self, handle, sensor):
        return 61

    def nvmlDeviceGetPowerUsage(self, handle):
        return 250_000

    def nvmlDeviceGetComputeRunningProcesses(self, handle):
        return [type("P", (), {"pid": 4242, "usedGpuMemory": 2**30})()]


def test_nvml_adapter_reports_devices_samples_and_processes():
    gpus = NvmlGpus(FullNvml([("GPU-aaa", "A6000")]))
    (device,) = gpus.devices()
    assert (device.uuid, device.memory_total) == ("GPU-aaa", 48 * 2**30)
    sample = gpus.sample("GPU-aaa")
    assert (sample.utilization_percent, sample.memory_used, sample.temperature_c, sample.power_watts) == (
        87,
        2**30,
        61,
        250.0,
    )
    assert gpus.processes("GPU-aaa") == [GpuProcess(pid=4242, used_memory=2**30)]


def test_nvml_adapter_raises_a_typed_error_when_nvml_is_missing():
    with pytest.raises(GpuUnavailable):
        NvmlGpus(FakeNvml([], fail_init=True)).devices()


def test_unknown_uuid_is_a_typed_error():
    with pytest.raises(GpuUnavailable):
        NvmlGpus(FullNvml([("GPU-aaa", "A6000")])).sample("GPU-nope")


def test_fake_gpus_are_configurable():
    fake = FakeGpus(2)
    assert [d.uuid for d in fake.devices()] == ["GPU-fake-0", "GPU-fake-1"]
    fake.set_processes("GPU-fake-1", [(10, 100)])
    assert fake.processes("GPU-fake-1") == [GpuProcess(pid=10, used_memory=100)]
    assert fake.processes("GPU-fake-0") == []
    fake.set_utilization("GPU-fake-0", 50, memory_used=7)
    assert fake.sample("GPU-fake-0").utilization_percent == 50
    fake.remove("GPU-fake-1")
    assert [d.uuid for d in fake.devices()] == ["GPU-fake-0"]
    fake.add("GPU-new", name="H100")
    assert fake.devices()[-1].index == 1
