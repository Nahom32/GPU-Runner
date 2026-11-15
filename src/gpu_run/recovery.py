"""Reconciliation of jobs found in the database when the supervisor starts.

:func:`plan` decides, without side effects, what to do with each
non-terminal job (spec section 8). The supervisor applies the decision.
Process checks are passed in as callables so the rules can be tested
without real processes.

Rules:

- ``SUBMITTED``: never reached the queue. CPU-only jobs start now; GPU jobs
  are queued.
- ``QUEUED``: request a lease again, in the original queue order.
- ``STARTING``: the supervisor stopped between spawning and recording the
  process. A live wrapper for this job (found by its unique result path) is
  adopted; an exit result means it already finished; otherwise the outcome
  is unknown and the job is ``LOST``.
- ``RUNNING``: if the host rebooted, the process is gone regardless of what
  its PID now refers to. Otherwise a process with the recorded PID *and*
  start time is still the job and is resumed; anything else is finalized
  from the durable exit result (``LOST`` if there is none).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Callable, Mapping

import psutil

from gpu_run.lifecycle import JobState, is_terminal
from gpu_run.processes import process_start_time


class Action(StrEnum):
    NONE = "none"
    START = "start"
    REQUEUE = "requeue"
    RESUME = "resume"
    ADOPT = "adopt"
    FINALIZE = "finalize"
    LOST = "lost"


@dataclass(frozen=True)
class Decision:
    action: Action
    pid: int | None = None
    process_started_at: str | None = None
    message: str | None = None


ProcessMatcher = Callable[[int, str | None], bool]
WrapperFinder = Callable[[], tuple[int, str] | None]


def plan(
    job: Mapping[str, Any],
    *,
    boot_id: str,
    result_exists: bool,
    process_matches: ProcessMatcher,
    find_wrapper: WrapperFinder,
) -> Decision:
    """Decide how to reconcile one job after a restart."""
    state = JobState(job["state"])
    if is_terminal(state):
        return Decision(Action.NONE)

    if state is JobState.SUBMITTED:
        return Decision(Action.START if job["gpus_requested"] == 0 else Action.REQUEUE)

    if state is JobState.QUEUED:
        return Decision(Action.REQUEUE)

    if state is JobState.STARTING:
        found = find_wrapper()
        if found is not None:
            pid, started_at = found
            return Decision(Action.ADOPT, pid=pid, process_started_at=started_at)
        if result_exists:
            return Decision(Action.FINALIZE)
        return Decision(
            Action.LOST,
            message="the supervisor stopped while starting the job, and no job process was found",
        )

    # RUNNING
    if job.get("boot_id") and job["boot_id"] != boot_id:
        return Decision(
            Action.FINALIZE,
            message="the host restarted while the job was running, and it left no exit result",
        )
    if job.get("pid") is not None and process_matches(job["pid"], job.get("process_started_at")):
        return Decision(Action.RESUME)
    return Decision(
        Action.FINALIZE,
        message="the job process exited while the supervisor was down and left no exit result",
    )


def find_wrapper(result_path: str | Path) -> tuple[int, str] | None:
    """Find a live wrapper process for a job by its unique ``--result`` path.

    Returns ``(pid, process_started_at)`` or None. Only the user's own
    processes are readable, which is exactly the set a supervisor can own.
    """
    target = str(result_path)
    for process in psutil.process_iter(["pid", "cmdline", "status"]):
        try:
            cmdline = process.info["cmdline"] or []
            if process.info["status"] in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD):
                continue
            if "gpu_run.wrapper" not in cmdline or target not in cmdline:
                continue
            if cmdline[cmdline.index("--result") + 1] != target:
                continue
            return process.pid, process_start_time(process.pid)
        except (psutil.Error, ValueError, IndexError):
            continue
    return None
