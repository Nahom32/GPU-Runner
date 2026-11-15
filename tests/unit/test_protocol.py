"""Unit tests for the versioned JSON socket protocol (spec sections 9 and 11).

Framing contract: one JSON object per line, UTF-8 encoded, newline
terminated, bounded in size. Every message carries the protocol version so
an upgraded CLI and an old supervisor either interoperate or fail with a
clear restart-required error.
"""

from __future__ import annotations

import json

import pytest

from gpu_run.protocol import (
    MAX_FRAME_BYTES,
    PAYLOAD_MODELS,
    PROTOCOL_VERSION,
    FrameTooLarge,
    InvalidPayload,
    MalformedFrame,
    Message,
    ProtocolError,
    UnknownMessageType,
    UnsupportedVersion,
    check_version,
    decode,
    encode,
)

VALID_TYPES = [
    ("list", {}),
    ("status", {"job_id": "01J9Q7A6Q6K4M7YFM2P0CXH1TP"}),
    ("logs", {"job_id": "01J9", "follow": True}),
    ("logs", {"job_id": "01J9"}),
    ("stop", {"job_id": "01J9", "grace_period": 30}),
    ("kill", {"job_id": "01J9"}),
    ("retry", {"job_id": "01J9"}),
    (
        "submit",
        {
            "name": "wiki-train",
            "argv": ["python", "train.py", "--epochs", "100"],
        },
    ),
    (
        "submit",
        {
            "name": "wiki-train",
            "argv": ["train.sh"],
            "uses_shell": True,
            "cwd": "/home/user/exp",
            "env_allowlist": ["PATH", "HOME"],
            "disable_oom_detection": True,
            "disable_stall_detection": True,
        },
    ),
]


def _frame(msg_type, payload=None, version=PROTOCOL_VERSION) -> bytes:
    body = {"version": version, "type": msg_type, "payload": payload or {}}
    return json.dumps(body).encode("utf-8") + b"\n"


def test_encode_produces_single_newline_terminated_line():
    frame = encode("list")
    assert frame.endswith(b"\n")
    assert frame.count(b"\n") == 1
    assert b"\n" not in frame[:-1]


@pytest.mark.parametrize("msg_type,payload", VALID_TYPES)
def test_round_trip(msg_type, payload):
    message = decode(encode(msg_type, payload))
    assert message.type == msg_type
    assert message.version == PROTOCOL_VERSION
    assert message.payload == PAYLOAD_MODELS[msg_type](**payload)
    assert isinstance(message, Message)


def test_round_trip_includes_model_defaults():
    message = decode(encode("submit", {"name": "job", "argv": ["true"]}))
    assert message.payload.uses_shell is False
    assert message.payload.cwd is None
    assert message.payload.env_allowlist == []


def test_missing_payload_defaults_to_empty_object():
    frame = json.dumps({"version": PROTOCOL_VERSION, "type": "list"}).encode() + b"\n"
    assert decode(frame).payload == PAYLOAD_MODELS["list"]()


def test_oversized_frame_rejected_before_parsing():
    oversized = b"x" * (MAX_FRAME_BYTES + 1)
    with pytest.raises(FrameTooLarge):
        decode(oversized)
    valid_but_huge = _frame("list") + b" " * MAX_FRAME_BYTES
    with pytest.raises(FrameTooLarge):
        decode(valid_but_huge)


def test_oversized_encoding_rejected():
    huge_argv = ["x" * (MAX_FRAME_BYTES + 1)]
    with pytest.raises(FrameTooLarge):
        encode("submit", {"name": "big", "argv": huge_argv})


def test_unknown_message_type_rejected_on_decode():
    with pytest.raises(UnknownMessageType):
        decode(_frame("warp_drive"))
    with pytest.raises(ProtocolError):
        decode(_frame("warp_drive"))


def test_unknown_message_type_rejected_on_encode():
    with pytest.raises(UnknownMessageType):
        encode("warp_drive", {})


def test_current_version_passes_check():
    check_version(PROTOCOL_VERSION)


def test_version_mismatch_is_restart_required_error():
    with pytest.raises(UnsupportedVersion) as exc_info:
        check_version(PROTOCOL_VERSION + 1)
    assert "restart" in str(exc_info.value).lower()


def test_decode_rejects_peer_with_different_version():
    with pytest.raises(UnsupportedVersion):
        decode(_frame("list", version=PROTOCOL_VERSION + 99))
    with pytest.raises(UnsupportedVersion):
        decode(encode("list", version=0))


def test_payload_missing_required_field_rejected():
    with pytest.raises(InvalidPayload):
        decode(_frame("status", {}))
    with pytest.raises(InvalidPayload):
        decode(_frame("submit", {"name": "no-argv"}))


def test_payload_extra_field_rejected():
    with pytest.raises(InvalidPayload):
        decode(_frame("kill", {"job_id": "01J9", "surprise": True}))


def test_payload_wrong_types_rejected():
    with pytest.raises(InvalidPayload):
        decode(_frame("submit", {"name": 42, "argv": ["true"]}))
    with pytest.raises(InvalidPayload):
        decode(_frame("submit", {"name": "n", "argv": "not-a-list"}))
    with pytest.raises(InvalidPayload):
        decode(_frame("status", {"job_id": 123}))


@pytest.mark.parametrize(
    "body",
    [
        {"type": "list", "payload": {}},  # missing version
        {"version": PROTOCOL_VERSION, "payload": {}},  # missing type
        {"version": PROTOCOL_VERSION, "type": "list", "payload": {}, "junk": 1},
        {"version": True, "type": "list", "payload": {}},
        {"version": str(PROTOCOL_VERSION), "type": "list", "payload": {}},
        {"version": PROTOCOL_VERSION, "type": 5, "payload": {}},
        {"version": PROTOCOL_VERSION, "type": "status", "payload": [1, 2]},
        {"version": PROTOCOL_VERSION, "type": "status", "payload": "nope"},
    ],
)
def test_envelope_schema_enforced(body):
    frame = json.dumps(body).encode("utf-8") + b"\n"
    with pytest.raises(MalformedFrame):
        decode(frame)


def test_registry_covers_the_cli_command_surface():
    assert set(PAYLOAD_MODELS) == {
        "ping",
        "submit",
        "list",
        "status",
        "logs",
        "stop",
        "kill",
        "retry",
        "metrics",
    }


# ---- malformed-frame tolerance (REF) ----

MALFORMED_FRAMES = [
    b"",
    b"\n",
    b"not json at all",
    b"{",
    b'{"version": 1,',
    b"\xff\xfe not utf-8 \x9c",
    b"[]",
    b'"just a string"',
    b"123",
    b"null",
    b'{"version": 1, "type": "list", "payload": {}}\n{"version": 1, "type": "kill", "payload": {}}',
    b'{"version": 1, "type": "list", "payload": {}} trailing garbage',
    {"not": "bytes or str"},
    None,
    42,
]


@pytest.mark.parametrize("frame", MALFORMED_FRAMES)
def test_malformed_frame_raises_protocol_error(frame):
    with pytest.raises(ProtocolError):
        decode(frame)


def test_malformed_frame_does_not_leak_raw_parser_errors():
    import json as _json

    from pydantic import ValidationError as _ValidationError

    for frame in MALFORMED_FRAMES:
        with pytest.raises(ProtocolError) as exc_info:
            decode(frame)
        assert not isinstance(exc_info.value, (_json.JSONDecodeError, _ValidationError))


# ---- multi-user fields, responses, and separate registries ----

from gpu_run.protocol import (  # noqa: E402
    SUPERVISOR_REQUESTS,
    SUPERVISOR_RESPONSES,
    JobView,
)

JOB_VIEW = {
    "id": "01J9Q7A6Q6K4M7YFM2P0CXH1TP",
    "name": "wiki-train",
    "state": "QUEUED",
    "argv": ["python", "train.py"],
    "submitted_at": "2026-11-15T10:00:00+00:00",
    "stdout_path": "/s/jobs/01J9/stdout.log",
    "stderr_path": "/s/jobs/01J9/stderr.log",
}


def test_submit_carries_gpu_request_walltime_and_environment():
    message = decode(
        encode(
            "submit",
            {
                "name": "wiki-train",
                "argv": ["python", "train.py"],
                "gpus": 2,
                "gpu_ids": [0, 1],
                "walltime_seconds": 172800,
                "env": {"PATH": "/usr/bin"},
            },
        )
    )
    assert message.payload.gpus == 2
    assert message.payload.gpu_ids == [0, 1]
    assert message.payload.walltime_seconds == 172800
    assert message.payload.env == {"PATH": "/usr/bin"}


def test_submit_defaults_to_one_gpu_and_no_walltime():
    payload = decode(encode("submit", {"name": "j", "argv": ["true"]})).payload
    assert payload.gpus == 1
    assert payload.gpu_ids is None
    assert payload.walltime_seconds is None
    assert payload.env == {}


@pytest.mark.parametrize(
    "extra",
    [
        {"gpus": -1},
        {"gpus": 1, "gpu_ids": [0, 1]},  # count disagrees with the ids
        {"gpus": 2, "gpu_ids": [0, 0]},  # duplicate ids
        {"gpus": 1, "gpu_ids": [-1]},
        {"walltime_seconds": 0},
        {"walltime_seconds": -5},
        {"env": {"PATH": 1}},
    ],
)
def test_invalid_gpu_requests_rejected(extra):
    with pytest.raises(InvalidPayload):
        decode(_frame("submit", {"name": "j", "argv": ["true"], **extra}))


def test_stop_grace_period_cannot_be_negative():
    with pytest.raises(InvalidPayload):
        decode(_frame("stop", {"job_id": "01J9", "grace_period": -1}))


def test_logs_stream_and_tail_options():
    payload = decode(encode("logs", {"job_id": "01J9", "stream": "stderr", "tail_lines": 20})).payload
    assert payload.stream == "stderr"
    assert payload.tail_lines == 20
    assert decode(encode("logs", {"job_id": "01J9"})).payload.stream == "both"
    with pytest.raises(InvalidPayload):
        decode(_frame("logs", {"job_id": "01J9", "stream": "stdin"}))


def test_retry_carries_the_callers_environment():
    payload = decode(encode("retry", {"job_id": "01J9", "env": {"PATH": "/bin"}})).payload
    assert payload.env == {"PATH": "/bin"}


@pytest.mark.parametrize(
    "msg_type,payload",
    [
        ("pong", {"pid": 123}),
        ("error", {"code": "not_found", "message": "no job 01J9"}),
        ("job", {"job": JOB_VIEW}),
        ("jobs", {"jobs": [JOB_VIEW, {**JOB_VIEW, "id": "01J9B", "state": "RUNNING"}]}),
        ("log_chunk", {"stream": "stdout", "data": "epoch 1\n"}),
        ("log_end", {"state": "SUCCEEDED"}),
    ],
)
def test_responses_round_trip(msg_type, payload):
    message = decode(encode(msg_type, payload, registry=SUPERVISOR_RESPONSES), registry=SUPERVISOR_RESPONSES)
    assert message.type == msg_type


def test_job_view_defaults():
    view = JobView(**JOB_VIEW)
    assert view.gpus_requested == 0
    assert view.gpu_uuids is None
    assert view.queue_position is None
    assert view.limits == {}


def test_requests_and_responses_cannot_be_confused():
    with pytest.raises(UnknownMessageType):
        decode(encode("submit", {"name": "j", "argv": ["true"]}), registry=SUPERVISOR_RESPONSES)
    with pytest.raises(UnknownMessageType):
        decode(encode("pong", {"pid": 1}, registry=SUPERVISOR_RESPONSES))
    with pytest.raises(UnknownMessageType):
        encode("pong", {"pid": 1})


def test_unknown_type_error_names_the_channel():
    with pytest.raises(UnknownMessageType) as exc_info:
        decode(_frame("pong", {"pid": 1}))
    assert SUPERVISOR_REQUESTS.name in str(exc_info.value)


def test_payload_models_alias_is_the_request_registry():
    assert PAYLOAD_MODELS is SUPERVISOR_REQUESTS.models


# ---- broker channel and request refs ----

from gpu_run.protocol import BROKER_REQUESTS, BROKER_RESPONSES  # noqa: E402


def test_ref_round_trips_and_is_omitted_when_unset():
    frame = encode("lease.release", {"lease_id": "L1"}, registry=BROKER_REQUESTS, ref="7")
    assert decode(frame, registry=BROKER_REQUESTS).ref == "7"
    assert b"ref" not in encode("ping")
    assert decode(encode("ping")).ref is None


def test_broker_and_supervisor_channels_are_separate():
    with pytest.raises(UnknownMessageType):
        decode(encode("hello", {}, registry=BROKER_REQUESTS))
    with pytest.raises(UnknownMessageType):
        decode(encode("submit", {"name": "j", "argv": ["x"]}), registry=BROKER_REQUESTS)
    granted = {"job_id": "j", "lease_id": "L", "gpu_uuids": ["GPU-a"]}
    assert decode(encode("lease.granted", granted, registry=BROKER_RESPONSES), registry=BROKER_RESPONSES).payload.gpu_uuids == ["GPU-a"]


def test_lease_requests_need_at_least_one_gpu():
    with pytest.raises(InvalidPayload):
        decode(_frame("lease.request", {"job_id": "j", "gpus": 0}), registry=BROKER_REQUESTS)
