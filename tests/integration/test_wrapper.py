"""Integration tests for the per-job exit-result wrapper.

The wrapper is the direct child of the supervisor: it spawns the user command
in the same process group, forwards stop signals, and atomically persists the
exit result before exiting (spec ``§7``). A wrapper that crashes before
persisting leaves no result file, so recovery can detect an unknown outcome.
"""

import json
import os
import signal
import sys
import time

import pytest

from gpu_run.processes import spawn_job, stop_job_process
from gpu_run.wrapper import (
    WrapperError,
    read_exit_result,
    wrapper_command,
    wrapper_main,
)

PYTHON = sys.executable


def _spawn_wrapper(tmp_path, command, *, uses_shell=False):
    result_path = tmp_path / "exit.json"
    argv = wrapper_command(
        command,
        result_path=result_path,
        uses_shell=uses_shell,
    )
    rp = spawn_job(
        argv,
        stdout_path=tmp_path / "stdout.log",
        stderr_path=tmp_path / "stderr.log",
    )
    return rp, result_path


def _wait_for_result(result_path, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not result_path.exists():
        time.sleep(0.02)
    assert result_path.exists()


def test_wrapper_command_builds_proper_argv(tmp_path):
    argv = wrapper_command(
        [PYTHON, "-c", "pass"],
        result_path=tmp_path / "exit.json",
        uses_shell=False,
    )
    assert "--result" in argv
    assert "--" in argv
    separator = argv.index("--")
    assert argv[separator + 1 :] == [PYTHON, "-c", "pass"]


def test_wrapper_persists_zero_exit_code(tmp_path):
    rp, result = _spawn_wrapper(tmp_path, [PYTHON, "-c", "pass"])
    _wait_for_result(result)

    payload = read_exit_result(tmp_path / "exit.json")
    assert payload["exit_code"] == 0
    assert payload["term_signal"] is None
    assert payload["finished_at"]


def test_wrapper_persists_nonzero_exit_code(tmp_path):
    rp, result = _spawn_wrapper(tmp_path, [PYTHON, "-c", "import sys; sys.exit(7)"])
    _wait_for_result(result)

    payload = read_exit_result(tmp_path / "exit.json")
    assert payload["exit_code"] == 7
    assert payload["term_signal"] is None


def test_wrapper_persists_term_signal(tmp_path):
    code = "import signal, os; os.kill(os.getpid(), signal.SIGTERM)"
    rp, result = _spawn_wrapper(tmp_path, [PYTHON, "-c", code])
    _wait_for_result(result)

    payload = read_exit_result(tmp_path / "exit.json")
    assert payload["exit_code"] is None
    assert payload["term_signal"] == signal.SIGTERM


def test_wrapper_persists_result_atomically(tmp_path):
    code = "import signal, os; os.kill(os.getpid(), signal.SIGTERM)"
    rp, result = _spawn_wrapper(tmp_path, [PYTHON, "-c", code])
    _wait_for_result(result)

    # Atomic writes leave no partial or temp sibling files.
    siblings = {p.name for p in tmp_path.iterdir()}
    assert siblings == {"exit.json", "stdout.log", "stderr.log"}

    payload = json.loads(result.read_text())
    assert payload["term_signal"] == signal.SIGTERM


def test_wrapper_crash_before_persistence_is_detectable(tmp_path):
    code = "import time; time.sleep(30)"
    rp, result = _spawn_wrapper(tmp_path, [PYTHON, "-c", code])
    time.sleep(0.5)  # give the wrapper time to spawn the command, then kill hard

    os.killpg(rp.pid, signal.SIGKILL)
    stop_job_process(rp.pid, grace_seconds=1.0)

    assert not result.exists()
    assert read_exit_result(tmp_path / "exit.json") is None


def test_wrapper_shell_mode_persists_result(tmp_path):
    marker = tmp_path / "shell-out.txt"
    rp, result = _spawn_wrapper(
        tmp_path,
        [f"echo shellran > {marker}"],
        uses_shell=True,
    )
    _wait_for_result(result)

    assert marker.exists()
    payload = read_exit_result(tmp_path / "exit.json")
    assert payload["exit_code"] == 0


def test_wrapper_rejects_missing_command(tmp_path):
    with pytest.raises(WrapperError):
        wrapper_command([], result_path=tmp_path / "exit.json")


def test_wrapper_main_usage_error_is_detectable():
    assert wrapper_main([]) in (1, 2)

def test_missing_command_records_a_spawn_error(tmp_path, capsys):
    result_path = tmp_path / "exit.json"
    code = wrapper_main(
        ["--result", str(result_path), "--", str(tmp_path / "no-such-program")]
    )
    assert code == 0
    result = read_exit_result(result_path)
    assert result["exit_code"] == 127
    assert result["term_signal"] is None
    assert "no-such-program" in result["spawn_error"]
    assert "no-such-program" in capsys.readouterr().err


def test_shell_flag_inside_the_command_is_not_a_wrapper_option(tmp_path):
    result_path = tmp_path / "exit.json"
    code = wrapper_main(
        [
            "--result",
            str(result_path),
            "--",
            PYTHON,
            "-c",
            "import sys; sys.exit(0 if sys.argv[1:] == ['--shell'] else 3)",
            "--shell",
        ]
    )
    assert code == 0
    assert read_exit_result(result_path)["exit_code"] == 0


def test_result_option_after_separator_is_not_parsed(tmp_path):
    code = wrapper_main(["--", PYTHON, "--result", str(tmp_path / "x.json")])
    assert code == 2


def test_a_kernel_oom_kill_is_recorded(tmp_path, monkeypatch):
    from gpu_run import wrapper

    monkeypatch.setattr(wrapper, "_oom_kills", lambda: 1)
    result_path = tmp_path / "exit.json"
    wrapper_main(["--result", str(result_path), "--", PYTHON, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"])
    result = read_exit_result(result_path)
    assert result["term_signal"] == 9
    assert result["oom_kill"] is True


def test_an_ordinary_sigkill_is_not_an_oom_kill(tmp_path, monkeypatch):
    from gpu_run import wrapper

    monkeypatch.setattr(wrapper, "_oom_kills", lambda: 0)
    result_path = tmp_path / "exit.json"
    wrapper_main(["--result", str(result_path), "--", PYTHON, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"])
    assert "oom_kill" not in read_exit_result(result_path)
