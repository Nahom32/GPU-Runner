"""Pure reconciliation decisions for jobs found after a restart (spec section 8)."""

import pytest

from gpu_run.recovery import Action, plan

BOOT = "boot-current"


def _job(state, **fields):
    job = {
        "id": "01JOB",
        "state": state,
        "gpus_requested": 0,
        "pid": None,
        "process_started_at": None,
        "boot_id": BOOT,
        "end_reason": None,
    }
    job.update(fields)
    return job


def _plan(job, *, result=False, alive=False, wrapper=None):
    return plan(
        job,
        boot_id=BOOT,
        result_exists=result,
        process_matches=lambda pid, started: alive,
        find_wrapper=lambda: wrapper,
    )


def test_submitted_cpu_job_is_started():
    assert _plan(_job("SUBMITTED")).action is Action.START


def test_submitted_gpu_job_is_queued():
    assert _plan(_job("SUBMITTED", gpus_requested=1)).action is Action.REQUEUE


def test_queued_job_is_requeued():
    assert _plan(_job("QUEUED", gpus_requested=2)).action is Action.REQUEUE


def test_running_job_that_is_still_alive_is_resumed():
    job = _job("RUNNING", pid=10, process_started_at="t")
    assert _plan(job, alive=True).action is Action.RESUME


def test_running_job_that_exited_is_finalized_from_its_result():
    job = _job("RUNNING", pid=10, process_started_at="t")
    decision = _plan(job, alive=False, result=True)
    assert decision.action is Action.FINALIZE


def test_running_job_without_process_or_result_is_finalized_as_unproven():
    job = _job("RUNNING", pid=10, process_started_at="t")
    decision = _plan(job, alive=False, result=False)
    assert decision.action is Action.FINALIZE
    assert "no exit result" in decision.message


def test_reboot_means_the_process_is_gone_even_if_the_pid_matches():
    job = _job("RUNNING", pid=10, process_started_at="t", boot_id="boot-previous")
    decision = _plan(job, alive=True)
    assert decision.action is Action.FINALIZE
    assert "restarted" in decision.message


def test_starting_job_with_a_live_wrapper_is_adopted():
    decision = _plan(_job("STARTING"), wrapper=(77, "2026-11-15T00:00:00+00:00"))
    assert decision.action is Action.ADOPT
    assert decision.pid == 77
    assert decision.process_started_at == "2026-11-15T00:00:00+00:00"


def test_starting_job_that_already_finished_is_finalized():
    assert _plan(_job("STARTING"), result=True).action is Action.FINALIZE


def test_starting_job_with_no_trace_is_lost():
    decision = _plan(_job("STARTING"))
    assert decision.action is Action.LOST
    assert decision.message


@pytest.mark.parametrize("state", ["SUCCEEDED", "FAILED", "CANCELLED", "LOST"])
def test_terminal_jobs_need_nothing(state):
    assert _plan(_job(state)).action is Action.NONE
