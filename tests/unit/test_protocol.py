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
        "submit",
        "list",
        "status",
        "logs",
        "stop",
        "kill",
        "retry",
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
