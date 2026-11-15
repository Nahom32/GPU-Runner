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
