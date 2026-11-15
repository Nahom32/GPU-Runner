"""Effective limits: user > groups (most permissive) > defaults (spec section 6.3)."""

from gpu_run.broker.policy import parse_policy
from gpu_run.broker.resolution import GroupCap, resolve

POLICY = parse_policy(
    """
version = 1
[defaults]
max_gpus = 1
max_walltime = "24h"
default_walltime = "12h"
max_memory = "32G"
gpu_memory_action = "kill"

[groups.nlp-lab]
gpus = [0, 1, 2, 3]
max_gpus = 2
group_max_gpus = 4
max_walltime = "72h"

[groups.vision-lab]
gpus = [3, 4, 5]
max_gpus = 3
max_memory = "none"
gpu_memory_action = "warn"

[groups.tiny]
max_gpus = 1
group_max_gpus = 1

[users.alice]
max_gpus = 4
"""
)


def test_defaults_apply_to_a_user_in_no_policy_group():
    limits = resolve(POLICY, "carol", {"gpu-users"})
    assert limits.gpus == "all"
    assert limits.max_gpus == 1
    assert limits.max_walltime_seconds == 86400
    assert limits.default_walltime_seconds == 43200
    assert limits.max_memory_bytes == 32 * 2**30
    assert limits.group_caps == ()
    assert limits.sources["max_gpus"] == "defaults"


def test_group_rules_beat_defaults():
    limits = resolve(POLICY, "dave", {"nlp-lab"})
    assert limits.gpus == (0, 1, 2, 3)
    assert limits.max_gpus == 2
    assert limits.max_walltime_seconds == 72 * 3600
    assert limits.sources["gpus"] == "groups.nlp-lab"
    assert limits.sources["max_walltime"] == "groups.nlp-lab"
    assert limits.sources["default_walltime"] == "defaults"


def test_most_permissive_value_wins_across_groups_and_gpu_lists_are_unioned():
    limits = resolve(POLICY, "erin", {"nlp-lab", "vision-lab", "tiny"})
    assert limits.gpus == (0, 1, 2, 3, 4, 5)
    assert limits.sources["gpus"] == "groups.nlp-lab + groups.vision-lab"
    assert limits.max_gpus == 3
    assert limits.sources["max_gpus"] == "groups.vision-lab"
    assert limits.max_memory_bytes is None  # "none" is the most permissive size
    assert limits.gpu_memory_action == "warn"


def test_user_rules_beat_everything_for_the_fields_they_set():
    limits = resolve(POLICY, "alice", {"nlp-lab"})
    assert limits.max_gpus == 4
    assert limits.sources["max_gpus"] == "users.alice"
    assert limits.gpus == (0, 1, 2, 3)  # not set for alice, so it comes from her group


def test_group_caps_apply_on_top_of_personal_limits():
    limits = resolve(POLICY, "alice", {"nlp-lab", "tiny"})
    assert set(limits.group_caps) == {GroupCap("nlp-lab", 4), GroupCap("tiny", 1)}


def test_groups_not_mentioned_in_the_policy_are_ignored():
    assert resolve(POLICY, "frank", {"unrelated"}).sources["gpus"] == "defaults"
