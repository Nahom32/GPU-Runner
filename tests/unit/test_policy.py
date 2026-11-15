"""The admin-owned policy file (spec section 6.2)."""

from datetime import datetime, timezone

import pytest

from gpu_run.broker.policy import DEFAULT_POLICY, PolicyError, parse_policy, policy_hash
from gpu_run.durations import DurationError, parse_size

EXAMPLE = """
version = 1

[access]
users_group = "gpu-users"
admins_group = "gpu-admins"

[defaults]
gpus = "all"
max_gpus = 1
max_queued = 4
max_walltime = "24h"
default_walltime = "12h"
max_memory = "32G"
max_cpus = 8
max_gpu_memory = "none"
gpu_memory_action = "warn"

[groups.nlp-lab]
gpus = [0, 1, 2, 3]
max_gpus = 2
group_max_gpus = 4
max_walltime = "72h"

[groups.vision-lab]
gpus = [4, 5, 6, 7]
max_gpus = 4

[users.alice]
max_gpus = 4

[[reservations]]
group = "vision-lab"
gpus = [4, 5]
from = 2026-11-20T00:00:00Z
until = "2026-11-27T00:00:00Z"
note = "CVPR deadline"
"""


def test_the_spec_example_parses():
    policy = parse_policy(EXAMPLE)
    assert policy.access.admins_group == "gpu-admins"
    assert policy.defaults.max_gpus == 1
    assert policy.defaults.max_walltime_seconds == 86400
    assert policy.defaults.max_memory_bytes == 32 * 2**30
    assert policy.defaults.max_gpu_memory_bytes is None
    assert policy.groups["nlp-lab"].gpus == [0, 1, 2, 3]
    assert policy.groups["nlp-lab"].group_max_gpus == 4
    assert policy.users["alice"].max_gpus == 4
    (reservation,) = policy.reservations
    assert reservation.starts == datetime(2026, 11, 20, tzinfo=timezone.utc)
    assert reservation.ends == datetime(2026, 11, 27, tzinfo=timezone.utc)
    assert reservation.note == "CVPR deadline"


def test_gpus_may_be_named_by_uuid():
    policy = parse_policy('version = 1\n[groups.a]\ngpus = [0, "GPU-1234"]\n')
    assert policy.groups["a"].gpus == [0, "GPU-1234"]


def test_an_empty_policy_means_no_limits():
    policy = parse_policy("version = 1\n")
    assert policy.defaults.gpus == "all"
    assert policy.defaults.max_gpus is None
    assert policy.defaults.max_walltime_seconds is None
    assert policy.defaults.max_queued == 4


def test_the_built_in_default_admits_anyone_who_can_reach_the_socket():
    assert DEFAULT_POLICY.access.users_group == ""
    assert DEFAULT_POLICY.defaults.max_gpus is None


@pytest.mark.parametrize(
    "text,fragment",
    [
        ("version = 2\n", "version"),
        ("version = 1\n[bogus]\nx = 1\n", "bogus"),
        ("version = 1\n[defaults]\nmax_gpu = 1\n", "max_gpu"),
        ("version = 1\n[groups.a]\nmax_gpus = -1\n", "max_gpus"),
        ("version = 1\n[defaults]\nmax_walltime = \"forever\"\n", "forever"),
        ("version = 1\n[defaults]\nmax_memory = \"lots\"\n", "lots"),
        ("version = 1\n[defaults]\ngpus = \"some\"\n", "gpus"),
        ("version = 1\n[defaults]\ngroup_max_gpus = 3\n", "group_max_gpus"),
        ("version = 1\n[users.bob]\ngroup_max_gpus = 3\n", "group_max_gpus"),
        ("version = 1\n[defaults]\ngpu_memory_action = \"explode\"\n", "gpu_memory_action"),
        ("version = 1\n[defaults]\ndefault_walltime = \"48h\"\nmax_walltime = \"24h\"\n", "default_walltime"),
        ("version = 1\n[[reservations]]\ngroup = \"g\"\ngpus = [0]\nfrom = 2026-11-27T00:00:00Z\nuntil = 2026-11-20T00:00:00Z\n", "until"),
        ("version = 1\n[[reservations]]\ngroup = \"g\"\ngpus = [0]\nfrom = 2026-11-20T00:00:00\nuntil = 2026-11-27T00:00:00Z\n", "offset"),
        ("version = 1\n[[reservations]]\ngroup = \"g\"\ngpus = []\nfrom = 2026-11-20T00:00:00Z\nuntil = 2026-11-27T00:00:00Z\n", "gpus"),
        ("version = 1\n[groups.a\n", "TOML"),
    ],
)
def test_invalid_policies_are_rejected_with_a_useful_message(text, fragment):
    with pytest.raises(PolicyError) as exc_info:
        parse_policy(text)
    assert fragment in str(exc_info.value)


def test_hash_identifies_the_exact_text():
    assert policy_hash("version = 1\n") == policy_hash("version = 1\n")
    assert policy_hash("version = 1\n") != policy_hash("version = 1\n\n")
    assert len(policy_hash("x")) == 64


@pytest.mark.parametrize(
    "text,expected",
    [("32G", 32 * 2**30), ("512M", 512 * 2**20), ("1.5T", int(1.5 * 2**40)), ("64GiB", 64 * 2**30),
     ("100K", 100 * 1024), ("2048", 2048), ("none", None)],
)
def test_parse_size(text, expected):
    assert parse_size(text) == expected


@pytest.mark.parametrize("text", ["", "lots", "-1G", "0G", "1X"])
def test_invalid_sizes(text):
    with pytest.raises(DurationError):
        parse_size(text)
