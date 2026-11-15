"""The policy applied by the broker at submit time and in the queue (spec sections 5.6, 6)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest


@pytest.fixture
def four_gpus(fake_gpus):
    fake_gpus.add("GPU-fake-2")
    fake_gpus.add("GPU-fake-3")
    return fake_gpus


def _request(conn, job_id, gpus=1, **extra):
    return conn.call("lease.request", {"job_id": job_id, "job_name": job_id, "gpus": gpus, **extra})


def _iso(delta: timedelta) -> str:
    return (datetime.now(timezone.utc) + delta).strftime("%Y-%m-%dT%H:%M:%SZ")


def test_a_personal_cap_queues_extra_requests_with_the_rule(start_broker, link, four_gpus):
    start_broker(policy="version = 1\n[defaults]\nmax_gpus = 1\n")
    alice = link("alice")
    first = _request(alice, "a1")
    assert first.type == "lease.granted"
    second = _request(alice, "a2")
    assert second.type == "lease.queued"
    queue = link("carol", hello=False).call("queue").payload.requests
    assert queue[0].reason == "waiting: alice already holds 1 of 1 GPU(s) (defaults.max_gpus)"
    alice.call("lease.release", {"lease_id": first.payload.lease_id})
    alice.wait_for("lease.granted", job_id="a2")


def test_requests_over_a_personal_limit_are_denied_with_the_rule(start_broker, link, four_gpus):
    start_broker(policy='version = 1\n[defaults]\nmax_gpus = 1\n[users.alice]\nmax_gpus = 3\n')
    reply = _request(link("bob"), "b1", gpus=2)
    assert reply.payload.code == "request_denied"
    assert reply.payload.message == "requested 2 GPUs but bob may hold at most 1 (defaults.max_gpus)"
    assert _request(link("alice"), "a1", gpus=3).type == "lease.granted"


def test_a_group_cap_limits_the_groups_combined_usage(start_broker, link, four_gpus):
    start_broker(policy="version = 1\n[defaults]\nmax_gpus = 2\n[groups.nlp-lab]\ngroup_max_gpus = 2\n")
    alice, dave, carol = link("alice"), link("dave"), link("carol")
    assert _request(alice, "a1", gpus=2).type == "lease.granted"
    assert _request(dave, "d1").type == "lease.queued"
    assert _request(carol, "c1").type == "lease.granted"  # carol is not in nlp-lab
    reason = link("carol", hello=False).call("queue").payload.requests[0].reason
    assert "group nlp-lab already holds 2 of 2 GPU(s)" in reason


def test_gpus_outside_a_users_list_are_never_granted(start_broker, link, four_gpus):
    start_broker(policy="version = 1\n[groups.nlp-lab]\ngpus = [0, 1]\n")
    alice, bob = link("alice"), link("bob")
    assert _request(bob, "b1", gpu_ids=[0, 1], gpus=2).type == "lease.granted"
    waiting = _request(alice, "a1")
    assert waiting.type == "lease.queued", "GPUs 2 and 3 are free but not alice's to use"
    denied = _request(alice, "a2", gpu_ids=[3])
    assert denied.payload.message == "GPU 3 is not available to alice (gpus from groups.nlp-lab)"
    too_many = _request(alice, "a3", gpus=3)
    assert "only 2 are available to alice" in too_many.payload.message


def test_walltime_defaults_and_maximums(start_broker, link):
    start_broker(policy='version = 1\n[defaults]\nmax_walltime = "2h"\ndefault_walltime = "1h"\n')
    alice = link("alice")
    assert _request(alice, "a1").payload.limits["walltime_seconds"] == 3600
    assert _request(alice, "a2", walltime_seconds=1800).payload.limits["walltime_seconds"] == 1800
    denied = _request(alice, "a3", walltime_seconds=3 * 3600)
    assert denied.payload.message == "a time limit of 3h 00m exceeds alice's maximum of 2h 00m (defaults.max_walltime)"


def test_other_limits_are_recorded_on_the_lease(start_broker, link):
    start_broker(policy='version = 1\n[defaults]\nmax_memory = "32G"\nmax_cpus = 8\nmax_gpu_memory = "20G"\ngpu_memory_action = "kill"\n')
    limits = _request(link("alice"), "a1").payload.limits
    assert limits == {
        "max_memory_bytes": 32 * 2**30,
        "max_cpus": 8,
        "max_gpu_memory_bytes": 20 * 2**30,
        "gpu_memory_action": "kill",
    }


def test_an_active_reservation_keeps_its_gpus_for_the_group(start_broker, link):
    start_broker(
        policy=f"""version = 1
[[reservations]]
group = "vision-lab"
gpus = [0]
from = "{_iso(-timedelta(hours=1))}"
until = "{_iso(timedelta(hours=5))}"
note = "CVPR deadline"
"""
    )
    carol, bob = link("carol"), link("bob")
    assert _request(carol, "c1").payload.gpu_uuids == ["GPU-fake-1"]
    assert _request(carol, "c2").type == "lease.queued"
    reason = link("carol", hello=False).call("queue").payload.requests[0].reason
    assert "GPU 0 reserved for vision-lab until" in reason and "CVPR deadline" in reason
    assert _request(bob, "b1").payload.gpu_uuids == ["GPU-fake-0"]  # bob is in vision-lab


def test_an_upcoming_reservation_turns_away_jobs_that_would_overlap_it(start_broker, link):
    start_broker(
        policy=f"""version = 1
[defaults]
max_walltime = "48h"
[[reservations]]
group = "vision-lab"
gpus = [0]
from = "{_iso(timedelta(hours=1))}"
until = "{_iso(timedelta(hours=5))}"
"""
    )
    carol = link("carol")
    long_job = _request(carol, "long", walltime_seconds=2 * 3600)
    assert long_job.payload.gpu_uuids == ["GPU-fake-1"]
    short_job = _request(carol, "short", walltime_seconds=30 * 60)
    assert short_job.payload.gpu_uuids == ["GPU-fake-0"], "a job that ends before the window may use it"


def test_policy_gpu_lists_accept_uuids(start_broker, link):
    start_broker(policy='version = 1\n[defaults]\ngpus = ["GPU-fake-1"]\n')
    assert _request(link("carol"), "c1").payload.gpu_uuids == ["GPU-fake-1"]
