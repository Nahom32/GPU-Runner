"""Per-job exit-result wrapper.

The supervisor spawns this wrapper as the direct child of a job instead of
the user command itself. The wrapper runs the command in the same process
group, forwards stop signals to it, and atomically persists the exit result
(``exit_code`` / ``term_signal``) before exiting (spec ``§7``).

A wrapper that is killed before it can persist leaves no result file, so
recovery can tell an unknown outcome apart from a recorded one:

- result file present  -> terminal state is known;
- result file missing  -> the outcome is unproven (``LOST`` candidate).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

RESULT_FILENAME = "exit.json"


class WrapperError(Exception):
    """Raised when the wrapper is invoked with invalid arguments."""


@dataclass(frozen=True)
class ExitResult:
    """Structured exit outcome persisted by the wrapper."""

    exit_code: int | None = None
    term_signal: int | None = None

    @classmethod
    def from_returncode(cls, returncode: int) -> "ExitResult":
        """Map a child return code to exit_code/term_signal.

        A negative return code means the child was terminated by a signal
        (``returncode == -signum`` on POSIX).
        """
        if returncode >= 0:
            return cls(exit_code=returncode, term_signal=None)
        return cls(exit_code=None, term_signal=-returncode)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: str | Path, payload: dict) -> None:
    """Atomically write JSON to *path* via a temp file + rename in the same dir."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)


def read_exit_result(path: str | Path) -> dict | None:
    """Return the persisted exit result, or None if the wrapper never persisted."""
    target = Path(path)
    if not target.exists():
        return None
    with target.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def wrapper_command(
    command: Sequence[str],
    *,
    result_path: str | Path,
    uses_shell: bool = False,
) -> list[str]:
    """Build the argv used to spawn the wrapper for *command*.

    The result is suitable for :func:`gpu_run.processes.spawn_job`, producing
    a wrapper that runs in the job's own process group and writes its exit
    result to *result_path*.
    """
    if not command:
        raise WrapperError("cannot wrap an empty command")
    argv = [
        sys.executable,
        "-m",
        "gpu_run.wrapper",
        "--result",
        str(result_path),
    ]
    if uses_shell:
        argv.append("--shell")
    argv.append("--")
    argv.extend(command)
    return argv


def _usage_error(message: str) -> int:
    print(f"gpu-run wrapper: {message}", file=sys.stderr)
    return 2


def _parse_args(argv: list[str]) -> tuple[Path, bool, list[str]]:
    if "--result" not in argv:
        raise WrapperError("missing --result <path>")
    result_index = argv.index("--result")
    if result_index + 1 >= len(argv):
        raise WrapperError("--result requires a value")
    result_path = Path(argv[result_index + 1])

    uses_shell = "--shell" in argv
    if "--" not in argv:
        raise WrapperError("missing '--' separator before the command")
    separator = argv.index("--")
    command = argv[separator + 1 :]
    if not command:
        raise WrapperError("missing command after '--'")
    if uses_shell and len(command) != 1:
        raise WrapperError("shell mode requires a single command string")
    return result_path, uses_shell, command


def wrapper_main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m gpu_run.wrapper``.

    Usage::

        python -m gpu_run.wrapper --result <path> [--shell] -- <command...>

    Returns 0 after the command runs and its exit result is persisted. The
    wrapper's own exit code is always meaningful: 0 means a result file was
    written, while a killed wrapper leaves none behind.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        result_path, uses_shell, command = _parse_args(args)
    except WrapperError as exc:
        return _usage_error(str(exc))

    cmd: str | list[str] = command[0] if uses_shell else list(command)
    child = subprocess.Popen(
        cmd,
        shell=uses_shell,
        stdin=subprocess.DEVNULL,
    )

    def _forward(signum: int, _frame) -> None:
        try:
            os.kill(child.pid, signum)
        except ProcessLookupError:
            pass

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, _forward)

    returncode = child.wait()

    result = ExitResult.from_returncode(returncode)
    payload = {
        "exit_code": result.exit_code,
        "term_signal": result.term_signal,
        "finished_at": _utc_now(),
    }
    _atomic_write_json(result_path, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(wrapper_main())