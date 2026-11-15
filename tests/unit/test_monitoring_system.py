"""Process-tree and host sampling with psutil (spec section 5.9)."""

import subprocess
import sys
import time

import pytest

from gpu_run.monitoring.system import ProcessTreeSampler, sample_host

PARENT = (
    "import subprocess, sys, time\n"
    "child = subprocess.Popen([sys.executable, '-c', 'x = bytearray(64 * 2**20); [0 for _ in iter(int, 1)]'])\n"
    "time.sleep(30)\n"
)


@pytest.fixture
def tree():
    proc = subprocess.Popen([sys.executable, "-c", PARENT])
    yield proc
    import psutil

    for child in psutil.Process(proc.pid).children(recursive=True):
        child.kill()
    proc.kill()
    proc.wait()


def test_process_tree_counts_children_cpu_and_memory(tree):
    sampler = ProcessTreeSampler()
    deadline = time.monotonic() + 10
    sample = None
    while time.monotonic() < deadline:
        sample = sampler.sample(tree.pid)
        if sample and sample.processes == 2 and sample.rss_bytes > 64 * 2**20 and sample.cpu_percent > 10:
            break
        time.sleep(0.3)
    assert sample.processes == 2
    assert sample.rss_bytes > 64 * 2**20
    assert sample.cpu_percent > 10  # the child spins


def test_a_vanished_process_has_no_sample():
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    assert ProcessTreeSampler().sample(proc.pid) is None


def test_forget_drops_tracking_state(tree):
    sampler = ProcessTreeSampler()
    sampler.sample(tree.pid)
    sampler.forget(tree.pid)
    assert sampler.tracked() == 0


def test_host_sample(tmp_path):
    host = sample_host(tmp_path)
    assert host.memory_total > 0
    assert 0 < host.memory_available <= host.memory_total
    assert host.disk_total > 0 and 0 <= host.disk_free <= host.disk_total
    assert host.load_1m is None or host.load_1m >= 0
