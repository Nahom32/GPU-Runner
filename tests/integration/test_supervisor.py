"""The per-user supervisor over its real Unix socket (spec section 5.3).

Jobs are real ``python -c`` processes started through the real wrapper.
GPUs come from the in-process LocalBroker with two fake devices, so the
GPU paths run on machines without NVIDIA hardware.
"""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import stat

import pytest

from gpu_run.client import SupervisorClient, SupervisorError, SupervisorUnavailable
from gpu_run.protocol import MAX_FRAME_BYTES, PROTOCOL_VERSION
from gpu_run.supervisor import AlreadyRunning
from support import PYTHON, process_alive, submit, wait_for_state, wait_until

SLEEP = "import time; time.sleep(60)"


def _transitions(state_dir, job_id):
    conn = sqlite3.connect(state_dir / "gpu-run.db")
    try:
        rows = conn.execute(
            "SELECT from_state, to_state FROM job_state_transitions WHERE job_id = ? ORDER BY id",
            (job_id,),
        ).fetchall()
    finally:
        conn.close()
    return rows


def _events(state_dir, job_id):
    conn = sqlite3.connect(state_dir / "gpu-run.db")
    try:
        rows = conn.execute(
            "SELECT event_type FROM events WHERE job_id = ? ORDER BY id", (job_id,)
        ).fetchall()
    finally:
        conn.close()
    return [row[0] for row in rows]


def _stdout(job):
    with open(job.stdout_path) as fh:
        return fh.read()


# ---- socket and startup ----


def test_ping_reports_the_supervisor_pid(start_supervisor, client):
    start_supervisor()
    assert client.request("ping").payload.pid == os.getpid()


def test_socket_and_state_dir_deny_other_users(start_supervisor, state_dir):
    start_supervisor()
    sock = state_dir / "supervisor.sock"
    assert stat.S_ISSOCK(sock.stat().st_mode)
    assert stat.S_IMODE(sock.stat().st_mode) == 0o600
    assert stat.S_IMODE(state_dir.stat().st_mode) == 0o700


def test_second_supervisor_on_the_same_socket_refuses(start_supervisor):
    start_supervisor()
    with pytest.raises(AlreadyRunning):
        start_supervisor()


def test_stale_socket_file_is_replaced(start_supervisor, state_dir, client):
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale.bind(str(state_dir / "supervisor.sock"))
    stale.close()  # leaves the socket file behind with nobody listening
    start_supervisor()
    assert client.request("ping").payload.pid == os.getpid()


def test_unreachable_supervisor_is_a_typed_error(state_dir):
    with pytest.raises(SupervisorUnavailable):
        SupervisorClient(state_dir / "supervisor.sock").request("ping")


# ---- CPU-only jobs ----


def test_cpu_job_runs_to_success(start_supervisor, client, state_dir):
    start_supervisor()
    job = submit(client, "import os; print('hello', repr(os.environ['CUDA_VISIBLE_DEVICES']))")
    assert job.state in {"RUNNING", "SUCCEEDED"}
    assert job.gpus_requested == 0

    done = wait_for_state(client, job.id, "SUCCEEDED")
    assert done.exit_code == 0
    assert done.end_reason == "exit"
    assert done.finished_at is not None
    assert _stdout(done).strip() == "hello ''"
    assert _transitions(state_dir, job.id) == [
        ("SUBMITTED", "STARTING"),
        ("STARTING", "RUNNING"),
        ("RUNNING", "SUCCEEDED"),
    ]
    assert _events(state_dir, job.id) == ["JOB_STARTED", "JOB_SUCCEEDED"]


def test_failing_job_records_its_exit_code(start_supervisor, client, state_dir):
    start_supervisor()
    job = submit(client, "import sys; print('boom', file=sys.stderr); sys.exit(3)")
    done = wait_for_state(client, job.id, "FAILED")
    assert done.exit_code == 3
    assert done.end_reason == "exit"
    with open(done.stderr_path) as fh:
        assert "boom" in fh.read()
    assert _events(state_dir, job.id)[-1] == "JOB_FAILED"


def test_job_killed_by_a_signal_fails(start_supervisor, client):
    start_supervisor()
    job = submit(client, "import os, signal; os.kill(os.getpid(), signal.SIGKILL)")
    done = wait_for_state(client, job.id, "FAILED")
    assert done.term_signal == 9
    assert done.exit_code is None


def test_missing_executable_fails_with_spawn_error(start_supervisor, client):
    start_supervisor()
    job = client.request(
        "submit",
        {"name": "nope", "argv": ["/no/such/program"], "gpus": 0, "cwd": "/tmp"},
    ).payload.job
    done = wait_for_state(client, job.id, "FAILED")
    assert done.end_reason == "spawn_error"
    assert done.exit_code == 127


def test_missing_working_directory_fails_with_spawn_error(start_supervisor, client):
    start_supervisor()
    job = submit(client, "pass", cwd="/no/such/directory")
    done = wait_for_state(client, job.id, "FAILED")
    assert done.end_reason == "spawn_error"


def test_shell_mode_interprets_the_command(start_supervisor, client):
    start_supervisor()
    job = client.request(
        "submit",
        {
            "name": "sh",
            "argv": ["echo one && echo two"],
            "uses_shell": True,
            "gpus": 0,
            "cwd": "/tmp",
            "env": {"PATH": os.environ["PATH"]},
        },
    ).payload.job
    done = wait_for_state(client, job.id, "SUCCEEDED")
    assert _stdout(done).split() == ["one", "two"]
    assert done.uses_shell is True


@pytest.mark.parametrize(
    "payload,code",
    [
        ({"name": "empty", "argv": [], "gpus": 0}, "invalid_request"),
        ({"name": "sh", "argv": ["echo", "x"], "uses_shell": True, "gpus": 0}, "invalid_request"),
    ],
)
def test_invalid_submissions_are_rejected(start_supervisor, client, payload, code):
    start_supervisor()
    with pytest.raises(SupervisorError) as exc_info:
        client.request("submit", payload)
    assert exc_info.value.code == code
    assert client.request("list").payload.jobs == []


# ---- environment ----


def test_only_allowlisted_variables_reach_the_job(start_supervisor, client, state_dir):
    start_supervisor()
    code = "import os; print(os.environ.get('MY_TOKEN'), os.environ.get('HF_HOME'))"
    env = {"PATH": os.environ["PATH"], "MY_TOKEN": "s3cret", "HF_HOME": "/hf"}

    plain = wait_for_state(client, submit(client, code, env=env).id, "SUCCEEDED")
    assert _stdout(plain).split() == ["None", "/hf"]

    opted_in = submit(client, code, env=env, env_allowlist=["MY_TOKEN"])
    opted_in = wait_for_state(client, opted_in.id, "SUCCEEDED")
    assert _stdout(opted_in).split() == ["s3cret", "/hf"]

    conn = sqlite3.connect(state_dir / "gpu-run.db")
    try:
        stored = conn.execute(
            "SELECT env_redacted_json FROM jobs WHERE id = ?", (opted_in.id,)
        ).fetchone()[0]
    finally:
        conn.close()
    assert "s3cret" not in stored
    assert json.loads(stored)["HF_HOME"] == "/hf"


def test_job_environment_file_is_private_and_removed_when_done(start_supervisor, client, state_dir):
    start_supervisor()
    job = submit(client, SLEEP)
    env_file = state_dir / "jobs" / job.id / "env.json"
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    client.request("kill", {"job_id": job.id})
    wait_for_state(client, job.id, "CANCELLED")
    assert not env_file.exists()


# ---- GPU jobs and the queue ----


def test_gpu_job_gets_leased_uuids(start_supervisor, client, state_dir):
    start_supervisor()
    code = (
        "import os; print(os.environ['CUDA_VISIBLE_DEVICES'], "
        "os.environ['GPU_RUN_JOB_ID'], bool(os.environ.get('GPU_RUN_LEASE_ID')))"
    )
    job = submit(client, code, gpus=1)
    done = wait_for_state(client, job.id, "SUCCEEDED")
    assert done.gpu_uuids == ["GPU-test-0"]
    assert done.lease_id
    assert _stdout(done).split() == ["GPU-test-0", job.id, "True"]
    assert _transitions(state_dir, job.id) == [
        ("SUBMITTED", "QUEUED"),
        ("QUEUED", "STARTING"),
        ("STARTING", "RUNNING"),
        ("RUNNING", "SUCCEEDED"),
    ]
    assert _events(state_dir, job.id) == ["JOB_QUEUED", "JOB_STARTED", "JOB_SUCCEEDED"]


def test_specific_gpu_ids_are_honoured(start_supervisor, client):
    start_supervisor()
    job = submit(client, "pass", gpus=1, gpu_ids=[1])
    assert wait_for_state(client, job.id, "SUCCEEDED").gpu_uuids == ["GPU-test-1"]


def test_busy_gpus_queue_the_job_until_they_free_up(start_supervisor, client):
    start_supervisor()
    first = submit(client, SLEEP, gpus=2)
    wait_for_state(client, first.id, "RUNNING")

    second = submit(client, "print('my turn')", gpus=1)
    assert second.state == "QUEUED"
    assert second.queue_position == 1
    listed = {job.id: job for job in client.request("list").payload.jobs}
    assert listed[second.id].queue_position == 1

    client.request("stop", {"job_id": first.id, "grace_period": 0})
    wait_for_state(client, first.id, "CANCELLED")
    done = wait_for_state(client, second.id, "SUCCEEDED")
    assert done.queue_position is None
    assert done.gpu_uuids == ["GPU-test-0"]


def test_impossible_gpu_request_is_denied_without_a_job(start_supervisor, client):
    start_supervisor()
    with pytest.raises(SupervisorError) as exc_info:
        submit(client, "pass", gpus=3)
    assert exc_info.value.code == "request_denied"
    assert "2" in exc_info.value.message
    assert client.request("list").payload.jobs == []


def test_host_without_gpus_suggests_cpu_only(start_supervisor, client):
    start_supervisor(gpus=[])
    with pytest.raises(SupervisorError) as exc_info:
        submit(client, "pass", gpus=1)
    assert "--gpus 0" in exc_info.value.message


# ---- stop and kill ----


def test_stop_terminates_the_whole_process_tree(start_supervisor, client):
    start_supervisor()
    code = (
        "import subprocess, sys, time\n"
        f"child = subprocess.Popen([{PYTHON!r}, '-c', 'import time; time.sleep(60)'])\n"
        "print(child.pid, flush=True)\n"
        "time.sleep(60)\n"
    )
    job = submit(client, code)
    wait_until(lambda: open(job.stdout_path).read().strip() != "")
    grandchild = int(open(job.stdout_path).read().split()[0])
    assert process_alive(grandchild)

    stopping = client.request("stop", {"job_id": job.id, "grace_period": 5}).payload.job
    assert stopping.state == "RUNNING"
    done = wait_for_state(client, job.id, "CANCELLED")
    assert done.end_reason == "user_stop"
    wait_until(lambda: not process_alive(grandchild))


def test_stop_escalates_to_sigkill_after_the_grace_period(start_supervisor, client):
    start_supervisor()
    code = (
        "import signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print('ready', flush=True)\n"
        "time.sleep(60)\n"
    )
    job = submit(client, code)
    wait_until(lambda: "ready" in open(job.stdout_path).read())
    client.request("stop", {"job_id": job.id, "grace_period": 0.3})
    done = wait_for_state(client, job.id, "CANCELLED", timeout=10)
    assert done.end_reason == "user_stop"


def test_kill_cancels_immediately(start_supervisor, client, state_dir):
    start_supervisor()
    job = submit(client, SLEEP)
    client.request("kill", {"job_id": job.id})
    done = wait_for_state(client, job.id, "CANCELLED")
    assert done.end_reason == "user_kill"
    assert _events(state_dir, job.id)[-1] == "JOB_CANCELLED"


def test_stopping_a_queued_job_cancels_it_without_starting(start_supervisor, client, state_dir):
    start_supervisor()
    blocker = submit(client, SLEEP, gpus=2)
    wait_for_state(client, blocker.id, "RUNNING")
    queued = submit(client, "print('should never run')", gpus=1)

    done = client.request("stop", {"job_id": queued.id}).payload.job
    assert done.state == "CANCELLED"
    assert done.pid is None
    assert _transitions(state_dir, queued.id) == [
        ("SUBMITTED", "QUEUED"),
        ("QUEUED", "CANCELLED"),
    ]

    client.request("kill", {"job_id": blocker.id})
    wait_for_state(client, blocker.id, "CANCELLED")
    assert client.request("status", {"job_id": queued.id}).payload.job.state == "CANCELLED"


def test_stopping_a_finished_job_is_an_error(start_supervisor, client):
    start_supervisor()
    job = wait_for_state(client, submit(client, "pass").id, "SUCCEEDED")
    with pytest.raises(SupervisorError) as exc_info:
        client.request("stop", {"job_id": job.id})
    assert exc_info.value.code == "invalid_state"


# ---- lookup, list, retry ----


def test_unknown_and_ambiguous_job_ids(start_supervisor, client):
    start_supervisor()
    first = wait_for_state(client, submit(client, "pass").id, "SUCCEEDED")
    second = wait_for_state(client, submit(client, "pass").id, "SUCCEEDED")

    with pytest.raises(SupervisorError) as exc_info:
        client.request("status", {"job_id": "ZZZZ"})
    assert exc_info.value.code == "not_found"

    common = os.path.commonprefix([first.id, second.id])
    if common:
        with pytest.raises(SupervisorError) as exc_info:
            client.request("status", {"job_id": common})
        assert exc_info.value.code == "ambiguous"

    unique = first.id[: len(common) + 1]
    assert client.request("status", {"job_id": unique}).payload.job.id == first.id


def test_list_returns_jobs_in_submission_order(start_supervisor, client):
    start_supervisor()
    done = wait_for_state(client, submit(client, "pass", name="a").id, "SUCCEEDED")
    running = submit(client, SLEEP, name="b")
    jobs = client.request("list").payload.jobs
    assert [job.name for job in jobs] == ["a", "b"]
    active = client.request("list", {"active_only": True}).payload.jobs
    assert [job.id for job in active] == [running.id]
    assert done.id not in [job.id for job in active]


def test_retry_creates_a_linked_job(start_supervisor, client):
    start_supervisor()
    original = wait_for_state(client, submit(client, "import sys; sys.exit(1)", gpus=1).id, "FAILED")
    retried = client.request(
        "retry", {"job_id": original.id, "env": {"PATH": os.environ["PATH"]}}
    ).payload.job
    assert retried.id != original.id
    assert retried.parent_job_id == original.id
    assert retried.argv == original.argv
    assert retried.gpus_requested == 1
    assert wait_for_state(client, retried.id, "FAILED").exit_code == 1


def test_retry_of_an_active_job_is_an_error(start_supervisor, client):
    start_supervisor()
    job = submit(client, SLEEP)
    with pytest.raises(SupervisorError) as exc_info:
        client.request("retry", {"job_id": job.id})
    assert exc_info.value.code == "invalid_state"


# ---- logs ----


def _collect(client, payload):
    out = {"stdout": "", "stderr": ""}
    end = None
    for message in client.stream("logs", payload):
        if message.type == "log_chunk":
            out[message.payload.stream] += message.payload.data
        elif message.type == "log_end":
            end = message.payload.state
    return out, end


def test_logs_return_both_streams(start_supervisor, client):
    start_supervisor()
    code = "import sys; print('out1'); print('err1', file=sys.stderr); print('out2')"
    job = wait_for_state(client, submit(client, code).id, "SUCCEEDED")
    out, end = _collect(client, {"job_id": job.id})
    assert out == {"stdout": "out1\nout2\n", "stderr": "err1\n"}
    assert end == "SUCCEEDED"

    only_err, _ = _collect(client, {"job_id": job.id, "stream": "stderr"})
    assert only_err == {"stdout": "", "stderr": "err1\n"}


def test_logs_tail_returns_the_last_lines(start_supervisor, client):
    start_supervisor()
    code = "for i in range(100): print(f'line {i}')"
    job = wait_for_state(client, submit(client, code).id, "SUCCEEDED")
    out, _ = _collect(client, {"job_id": job.id, "stream": "stdout", "tail_lines": 3})
    assert out["stdout"] == "line 97\nline 98\nline 99\n"


def test_large_logs_are_split_into_frames(start_supervisor, client):
    start_supervisor()
    code = "import sys; sys.stdout.write('\\x01' * 200000)"
    job = wait_for_state(client, submit(client, code).id, "SUCCEEDED")
    out, _ = _collect(client, {"job_id": job.id, "stream": "stdout"})
    assert out["stdout"] == "\x01" * 200000


def test_logs_follow_streams_until_the_job_ends(start_supervisor, client):
    start_supervisor()
    code = (
        "import time\n"
        "for i in range(5):\n"
        "    print(f'tick {i}', flush=True)\n"
        "    time.sleep(0.2)\n"
    )
    job = submit(client, code)
    out, end = _collect(client, {"job_id": job.id, "follow": True})
    assert out["stdout"] == "".join(f"tick {i}\n" for i in range(5))
    assert end == "SUCCEEDED"


def test_logs_follow_on_a_queued_job_waits_for_output(start_supervisor, client):
    start_supervisor()
    blocker = submit(client, SLEEP, gpus=2)
    wait_for_state(client, blocker.id, "RUNNING")
    queued = submit(client, "print('finally')", gpus=1)

    import threading

    result = {}

    def follow():
        result["out"], result["end"] = _collect(client, {"job_id": queued.id, "follow": True})

    thread = threading.Thread(target=follow)
    thread.start()
    client.request("kill", {"job_id": blocker.id})
    thread.join(15)
    assert result["out"]["stdout"] == "finally\n"
    assert result["end"] == "SUCCEEDED"


# ---- protocol robustness ----


def _raw_exchange(state_dir, data: bytes) -> bytes:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(5)
    sock.connect(str(state_dir / "supervisor.sock"))
    try:
        sock.sendall(data)
        return sock.makefile("rb").readline()
    finally:
        sock.close()


def test_malformed_frames_get_an_error_and_the_supervisor_survives(start_supervisor, client, state_dir):
    start_supervisor()
    reply = json.loads(_raw_exchange(state_dir, b"this is not json\n"))
    assert reply["type"] == "error"
    assert reply["payload"]["code"] == "protocol"

    wrong_version = json.dumps({"version": PROTOCOL_VERSION + 1, "type": "ping", "payload": {}})
    reply = json.loads(_raw_exchange(state_dir, wrong_version.encode() + b"\n"))
    assert "restart" in reply["payload"]["message"]

    assert client.request("ping").payload.pid == os.getpid()


def test_oversized_frames_are_rejected(start_supervisor, client, state_dir):
    start_supervisor()
    reply = json.loads(_raw_exchange(state_dir, b"x" * (MAX_FRAME_BYTES + 10) + b"\n"))
    assert reply["payload"]["code"] == "frame_too_large"
    assert client.request("ping").payload.pid == os.getpid()


def test_several_requests_share_one_connection(start_supervisor, state_dir):
    start_supervisor()
    frames = b"".join(
        json.dumps({"version": PROTOCOL_VERSION, "type": "ping", "payload": {}}).encode() + b"\n"
        for _ in range(3)
    )
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(5)
    sock.connect(str(state_dir / "supervisor.sock"))
    try:
        sock.sendall(frames)
        reader = sock.makefile("rb")
        replies = [json.loads(reader.readline())["type"] for _ in range(3)]
    finally:
        sock.close()
    assert replies == ["pong", "pong", "pong"]


# ---- shutdown ----


def test_shutdown_leaves_running_jobs_alone(start_supervisor, client, state_dir):
    runner = start_supervisor()
    job = submit(client, SLEEP)
    pid = wait_for_state(client, job.id, "RUNNING").pid
    runner.stop()
    assert process_alive(pid)
    assert not (state_dir / "supervisor.sock").exists()


# ---- log rotation ----


def test_running_job_logs_are_rotated(start_supervisor, make_config, client, state_dir):
    from gpu_run.config import LogConfig

    config = make_config()
    config.logs = LogConfig(max_bytes=2000, backup_count=2)
    start_supervisor(config, rotate_interval=0.05)
    code = (
        "import time\n"
        "for i in range(60):\n"
        "    print(f'{i:04d} ' + 'x' * 95, flush=True)\n"
        "    time.sleep(0.02)\n"
    )
    job = wait_for_state(client, submit(client, code).id, "SUCCEEDED", timeout=30)

    job_dir = state_dir / "jobs" / job.id
    backups = sorted(job_dir.glob("stdout.log.*"))
    assert 1 <= len(backups) <= 2
    assert not (job_dir / "stdout.log.3").exists()
    for path in [job_dir / "stdout.log", *backups]:
        assert b"\x00" not in path.read_bytes()
    # Rotation may land just after the last write, leaving the live file empty.
    newest_first = [job_dir / "stdout.log", job_dir / "stdout.log.1"]
    lines = next(p.read_text().splitlines() for p in newest_first if p.read_text())
    assert lines[-1].startswith("0059 ")
