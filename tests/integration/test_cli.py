"""The gpu-run CLI against a real supervisor (spec section 4.1)."""

from __future__ import annotations

import os

import pytest
from typer.testing import CliRunner

from gpu_run.cli import app
from support import PYTHON, wait_for_state

try:
    runner = CliRunner(mix_stderr=False)
except TypeError:  # Click 8.2+ always separates stderr
    runner = CliRunner()

SLEEP = "import time; time.sleep(60)"


@pytest.fixture
def config_file(state_dir):
    path = state_dir / "config.toml"
    path.write_text(f'[server]\nstate_dir = "{state_dir}"\n')
    return path


@pytest.fixture
def gpu_run(config_file):
    def _run(*args, env=None):
        return runner.invoke(app, ["--config", str(config_file), *args], env=env)

    return _run


def _job_id(result):
    for line in result.stdout.splitlines():
        if line.startswith("Submitted job "):
            return line.split()[2]
    raise AssertionError(f"no job id in output: {result.stdout!r}")


def test_submit_runs_a_cpu_job(start_supervisor, gpu_run, client):
    start_supervisor()
    result = gpu_run("submit", "--gpus", "0", "--name", "hello", "--", PYTHON, "-c", "print('hi')")
    assert result.exit_code == 0, result.stderr
    job_id = _job_id(result)
    assert "(hello)" in result.stdout
    assert "Logs:" in result.stdout
    assert wait_for_state(client, job_id, "SUCCEEDED").argv == [PYTHON, "-c", "print('hi')"]


def test_options_after_the_program_belong_to_the_program(start_supervisor, gpu_run, client):
    start_supervisor()
    # No "--": everything from the first positional argument on is the command.
    result = gpu_run("submit", "--gpus", "0", PYTHON, "-c", "import sys; print(sys.argv[1:])", "--gpus", "7")
    assert result.exit_code == 0, result.stderr
    job = wait_for_state(client, _job_id(result), "SUCCEEDED")
    assert job.gpus_requested == 0
    assert open(job.stdout_path).read().strip() == "['--gpus', '7']"


def test_default_name_comes_from_the_script(start_supervisor, gpu_run, client, state_dir):
    start_supervisor()
    script = state_dir / "train.py"
    script.write_text("print('training')\n")
    result = gpu_run("submit", "--gpus", "0", "--", PYTHON, str(script), "--epochs", "3")
    job = wait_for_state(client, _job_id(result), "SUCCEEDED")
    assert job.name == "train.py"


def test_submit_uses_the_current_directory_and_environment(start_supervisor, gpu_run, client, state_dir):
    start_supervisor()
    code = "import os; print(os.getcwd(), os.environ.get('HF_HOME'), os.environ.get('EXTRA_VAR'))"
    cwd = os.getcwd()
    os.chdir(state_dir)
    try:
        result = gpu_run(
            "submit", "--gpus", "0", "--env", "EXTRA_VAR", "--", PYTHON, "-c", code,
            env={"HF_HOME": "/hf", "EXTRA_VAR": "extra", "UNLISTED": "x"},
        )
    finally:
        os.chdir(cwd)
    job = wait_for_state(client, _job_id(result), "SUCCEEDED")
    out_cwd, hf_home, extra = open(job.stdout_path).read().split()
    assert os.path.realpath(out_cwd) == os.path.realpath(state_dir)
    assert (hf_home, extra) == ("/hf", "extra")


def test_gpu_ids_and_time_limit(start_supervisor, gpu_run, client):
    start_supervisor()
    result = gpu_run("submit", "--gpu-ids", "1", "--time", "1h30m", "--", PYTHON, "-c", "pass")
    assert result.exit_code == 0, result.stderr
    job = wait_for_state(client, _job_id(result), "SUCCEEDED")
    assert job.gpus_requested == 1
    assert job.gpu_uuids == ["GPU-test-1"]
    assert job.limits["walltime_seconds"] == 5400


def test_gpu_count_and_ids_must_agree(start_supervisor, gpu_run):
    start_supervisor()
    result = gpu_run("submit", "--gpus", "2", "--gpu-ids", "1", "--", PYTHON, "-c", "pass")
    assert result.exit_code == 2
    assert "--gpu-ids" in result.stderr


def test_bad_time_limit_is_a_usage_error(start_supervisor, gpu_run):
    start_supervisor()
    result = gpu_run("submit", "--time", "forever", "--", PYTHON, "-c", "pass")
    assert result.exit_code == 2
    assert "forever" in result.stderr


def test_shell_mode_joins_the_command(start_supervisor, gpu_run, client):
    start_supervisor()
    result = gpu_run("submit", "--gpus", "0", "--shell", "--", "echo", "a", "&&", "echo", "b")
    job = wait_for_state(client, _job_id(result), "SUCCEEDED")
    assert job.argv == ["echo a && echo b"]
    assert open(job.stdout_path).read().split() == ["a", "b"]


def test_queued_submission_reports_its_position(start_supervisor, gpu_run, client):
    start_supervisor()
    gpu_run("submit", "--gpus", "2", "--", PYTHON, "-c", SLEEP)
    result = gpu_run("submit", "--gpus", "1", "--", PYTHON, "-c", "pass")
    assert "State: QUEUED (position 1 in the queue)" in result.stdout


def test_denied_request_explains_why(start_supervisor, gpu_run):
    start_supervisor()
    result = gpu_run("submit", "--gpus", "5", "--", PYTHON, "-c", "pass")
    assert result.exit_code == 1
    assert "this host has 2" in result.stderr


def test_list_and_status(start_supervisor, gpu_run, client):
    start_supervisor()
    job_id = _job_id(gpu_run("submit", "--gpus", "0", "--name", "listed", "--", PYTHON, "-c", "pass"))
    wait_for_state(client, job_id, "SUCCEEDED")

    listing = gpu_run("list")
    assert listing.exit_code == 0
    header, row = listing.stdout.splitlines()[:2]
    assert header.split()[:3] == ["ID", "NAME", "STATE"]
    assert job_id[:12] in row and "listed" in row and "SUCCEEDED" in row

    status = gpu_run("status", job_id[:12])
    assert status.exit_code == 0
    assert f"ID:          {job_id}" in status.stdout
    assert "State:       SUCCEEDED (exit code 0)" in status.stdout


def test_list_active_hides_finished_jobs(start_supervisor, gpu_run, client):
    start_supervisor()
    done = _job_id(gpu_run("submit", "--gpus", "0", "--", PYTHON, "-c", "pass"))
    wait_for_state(client, done, "SUCCEEDED")
    running = _job_id(gpu_run("submit", "--gpus", "0", "--", PYTHON, "-c", SLEEP))
    out = gpu_run("list", "--active").stdout
    assert running[:12] in out
    assert done[:12] not in out


def test_empty_list_says_so(start_supervisor, gpu_run):
    start_supervisor()
    assert gpu_run("list").stdout.strip() == "No jobs."


def test_logs_split_stdout_and_stderr(start_supervisor, gpu_run, client):
    start_supervisor()
    code = "import sys; print('to-out'); print('to-err', file=sys.stderr)"
    job_id = _job_id(gpu_run("submit", "--gpus", "0", "--", PYTHON, "-c", code))
    wait_for_state(client, job_id, "SUCCEEDED")

    both = gpu_run("logs", job_id)
    assert both.stdout == "to-out\n"
    assert both.stderr == "to-err\n"
    assert gpu_run("logs", "--stderr", job_id).stdout == ""
    assert gpu_run("logs", "--stdout", job_id).stderr == ""


def test_logs_follow_and_tail(start_supervisor, gpu_run):
    start_supervisor()
    code = "import time\nfor i in range(4):\n    print(i, flush=True)\n    time.sleep(0.1)\n"
    job_id = _job_id(gpu_run("submit", "--gpus", "0", "--", PYTHON, "-c", code))
    assert gpu_run("logs", "--follow", job_id).stdout == "0\n1\n2\n3\n"
    assert gpu_run("logs", "--tail", "2", job_id).stdout == "2\n3\n"


def test_stop_kill_and_retry(start_supervisor, gpu_run, client):
    start_supervisor()
    job_id = _job_id(gpu_run("submit", "--gpus", "0", "--", PYTHON, "-c", SLEEP))
    wait_for_state(client, job_id, "RUNNING")

    stop = gpu_run("stop", "--grace-period", "5", job_id)
    assert stop.exit_code == 0
    assert "SIGKILL after 5s" in stop.stdout
    wait_for_state(client, job_id, "CANCELLED")

    again = gpu_run("stop", job_id)
    assert again.exit_code == 1
    assert "already finished" in again.stderr

    retry = gpu_run("retry", job_id)
    assert retry.exit_code == 0
    new_id = retry.stdout.split()[-1]
    assert new_id != job_id
    wait_for_state(client, new_id, "RUNNING")

    kill = gpu_run("kill", new_id)
    assert kill.exit_code == 0
    assert wait_for_state(client, new_id, "CANCELLED").end_reason == "user_kill"


def test_cancelling_a_queued_job(start_supervisor, gpu_run, client):
    start_supervisor()
    gpu_run("submit", "--gpus", "2", "--", PYTHON, "-c", SLEEP)
    queued = _job_id(gpu_run("submit", "--gpus", "1", "--", PYTHON, "-c", "pass"))
    result = gpu_run("stop", queued)
    assert "Cancelled queued job" in result.stdout


def test_unknown_job_is_an_error(start_supervisor, gpu_run):
    start_supervisor()
    result = gpu_run("status", "ZZZZ")
    assert result.exit_code == 1
    assert "no job matches" in result.stderr


def test_supervisor_down_gives_actionable_advice(gpu_run):
    result = gpu_run("list")
    assert result.exit_code == 3
    assert "cannot reach the gpu-run supervisor" in result.stderr
    assert "systemctl --user start gpu-run" in result.stderr
    assert "gpu-run supervisor" in result.stderr


def test_invalid_config_is_reported(state_dir):
    bad = state_dir / "bad.toml"
    bad.write_text("[nope]\n")
    result = runner.invoke(app, ["--config", str(bad), "list"])
    assert result.exit_code == 2
    assert "invalid config" in result.stderr


def test_retry_passes_the_original_extra_variables(start_supervisor, gpu_run, client):
    start_supervisor()
    code = "import os, sys; print(os.environ.get('RUN_TAG')); sys.exit(1)"
    first = _job_id(gpu_run("submit", "--gpus", "0", "--env", "RUN_TAG", "--", PYTHON, "-c", code, env={"RUN_TAG": "one"}))
    wait_for_state(client, first, "FAILED")
    retried = gpu_run("retry", first, env={"RUN_TAG": "two"}).stdout.split()[-1]
    job = wait_for_state(client, retried, "FAILED")
    assert open(job.stdout_path).read().strip() == "two"
