"""The event catalog (spec section 5.10)."""

import pytest

from gpu_run.events.models import (
    EVENTS,
    MissingPayloadField,
    Source,
    UnknownEventType,
    check,
    dedupe_key,
    redact_payload,
)

SUPERVISOR = {
    "JOB_QUEUED", "JOB_STARTED", "JOB_SUCCEEDED", "JOB_FAILED", "JOB_CANCELLED", "JOB_LOST",
    "JOB_TIMED_OUT", "JOB_PREEMPTED", "LIMITS_NOT_ENFORCED", "NOTIFICATION_FAILED",
}
BROKER = {
    "LEASE_GRANTED", "LEASE_RELEASED", "LEASE_EXPIRED", "LEASE_ORPHANED", "LEASE_RECLAIMED",
    "LEASE_CONFLICT", "REQUEST_DENIED", "UNLEASED_GPU_USE", "POLICY_VIOLATION", "GPU_HEALTH_WARNING",
    "ADMIN_ACTION", "POLICY_RELOADED", "POLICY_REJECTED", "NOTIFICATION_FAILED",
}


def test_every_event_in_the_spec_is_declared_with_its_source():
    assert {t for t, spec in EVENTS.items() if Source.SUPERVISOR in spec.sources} == SUPERVISOR
    assert {t for t, spec in EVENTS.items() if Source.BROKER in spec.sources} == BROKER


def test_job_events_require_the_job_identity():
    check("JOB_SUCCEEDED", {"job_id": "j", "name": "train", "state": "SUCCEEDED"})
    with pytest.raises(MissingPayloadField, match="name"):
        check("JOB_SUCCEEDED", {"job_id": "j", "state": "SUCCEEDED"})


@pytest.mark.parametrize(
    "event_type,payload",
    [
        ("UNLEASED_GPU_USE", {"gpu_uuid": "G", "pid": 1}),
        ("POLICY_VIOLATION", {"rule": "max_gpu_memory", "action": "warn"}),
        ("REQUEST_DENIED", {"job_id": "j", "reason": "r"}),
        ("LEASE_GRANTED", {"job_id": "j", "holder": "alice", "gpu_uuids": []}),
        ("POLICY_REJECTED", {"error": "bad"}),
        ("NOTIFICATION_FAILED", {"provider": "telegram", "event_type": "JOB_FAILED"}),
    ],
)
def test_broker_events_validate(event_type, payload):
    check(event_type, payload)
    with pytest.raises(MissingPayloadField):
        check(event_type, {})


def test_unknown_types_are_rejected():
    with pytest.raises(UnknownEventType):
        check("JOB_EXPLODED", {})


def test_dedupe_keys_are_stable():
    assert dedupe_key("JOB_FAILED", "01JOB") == "01JOB:JOB_FAILED"
    assert dedupe_key("JOB_FAILED", "01JOB") == dedupe_key("JOB_FAILED", "01JOB")
    assert dedupe_key("UNLEASED_GPU_USE", "GPU-1", 42) == "GPU-1:42:UNLEASED_GPU_USE"


def test_redaction_reaches_nested_values_and_leaves_the_rest():
    payload = {"name": "train", "message": "token=s3cret failed", "nested": {"list": ["s3cret", 3]}, "n": 5}
    clean = redact_payload(payload, {"s3cret"})
    assert "s3cret" not in repr(clean)
    assert clean["name"] == "train" and clean["n"] == 5 and clean["nested"]["list"][1] == 3
    assert payload["message"] == "token=s3cret failed", "the input is not modified"
