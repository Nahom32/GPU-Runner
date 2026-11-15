"""Plain-text notification messages, rendered from event payloads."""

from __future__ import annotations

from typing import Any, Mapping

from gpu_run.durations import format_duration

_REASONS = {
    "user_stop": "stopped by its owner",
    "user_kill": "killed by its owner",
    "admin_kill": "killed by an admin",
    "preempted": "preempted by an admin",
    "timeout": "it reached its time limit",
    "policy_violation": "it broke a policy limit",
    "spawn_error": "it could not start",
    "request_denied": "its GPU request was refused",
}


def _job(p: Mapping[str, Any]) -> str:
    return f"(job {str(p.get('job_id', ''))[:12]})"


def _on(p: Mapping[str, Any]) -> str:
    return f" on {p['server']}" if p.get("server") else ""


def _after(p: Mapping[str, Any]) -> str:
    runtime = p.get("runtime_seconds")
    return f" after {format_duration(runtime)}" if runtime is not None else ""


def render(event_type: str, payload: Mapping[str, Any]) -> str:
    p = payload
    name = p.get("name", "job")
    if event_type == "JOB_STARTED":
        waited = p.get("waited_seconds")
        wait = f" after waiting {format_duration(waited)}" if waited is not None else ""
        gpus = f" with {p['gpus']} GPU(s)" if p.get("gpus") else ""
        return f"▶️ {name} started{_on(p)}{gpus}{wait} {_job(p)}"
    if event_type == "JOB_SUCCEEDED":
        return f"✅ {name} succeeded{_on(p)}{_after(p)} {_job(p)}"
    if event_type == "JOB_FAILED":
        if p.get("end_reason") and p["end_reason"] != "exit":
            why = _REASONS.get(p["end_reason"], p["end_reason"])
        elif p.get("exit_code") is not None:
            why = f"exit code {p['exit_code']}"
        elif p.get("term_signal") is not None:
            why = f"killed by signal {p['term_signal']}"
        else:
            why = "unknown cause"
        detail = f": {p['message']}" if p.get("message") else ""
        return f"❌ {name} failed{_on(p)}{_after(p)} ({why}){detail} {_job(p)}"
    if event_type == "JOB_TIMED_OUT":
        return f"⏱ {name} reached its time limit{_on(p)} and was stopped{_after(p)} {_job(p)}"
    if event_type == "JOB_CANCELLED":
        why = _REASONS.get(p.get("end_reason", ""), "cancelled")
        return f"⏹ {name} was {why.removeprefix('it ')}{_on(p)}{_after(p)} {_job(p)}" if why != "cancelled" else \
            f"⏹ {name} was cancelled{_on(p)} {_job(p)}"
    if event_type == "JOB_PREEMPTED":
        return f"⏸ {name} was preempted by an admin{_on(p)}; a copy is queued {_job(p)}"
    if event_type == "JOB_LOST":
        detail = f": {p['message']}" if p.get("message") else ""
        return f"❓ {name}: its outcome is unknown{_on(p)}{detail} {_job(p)}"
    if event_type == "JOB_QUEUED":
        return f"⏳ {name} is waiting for {p.get('gpus', '?')} GPU(s){_on(p)} {_job(p)}"
    if event_type == "LIMITS_NOT_ENFORCED":
        return f"⚠️ {name}: CPU/RAM limits are not enforced on this host ({p.get('reason')}) {_job(p)}"
    if event_type == "UNLEASED_GPU_USE":
        gpu = p.get("gpu_index", p.get("gpu_uuid"))
        who = p.get("owner") or p.get("username") or "someone"
        return f"⚠️ GPU {gpu} is in use without a lease (pid {p.get('pid')}, {who})"
    if event_type == "LEASE_ORPHANED":
        return f"⚠️ {p.get('holder')}'s supervisor stopped responding, but job {p.get('job_id')} still runs on its GPUs"
    if event_type == "LEASE_CONFLICT":
        return f"⚠️ job {p.get('job_id')} lost its lease while its supervisor was away; its GPUs went to another job"
    if event_type == "POLICY_VIOLATION":
        return (f"⚠️ job {p.get('job_id')} broke {p.get('rule')} on GPU {p.get('gpu_index')} "
                f"(action: {p.get('action')})")
    if event_type == "POLICY_REJECTED":
        return f"🚫 a new policy was rejected; the previous one stays in force: {p.get('error')}"
    if event_type == "POLICY_RELOADED":
        return f"📜 policy applied (sha256 {str(p.get('hash'))[:12]})"
    if event_type == "GPU_HEALTH_WARNING":
        return f"⚠️ GPU {p.get('gpu_uuid')}: {p.get('problem')}"
    if event_type == "REQUEST_DENIED":
        return f"🚫 a GPU request for job {p.get('job_id')} was refused: {p.get('reason')}"
    if event_type == "ADMIN_ACTION":
        return f"🛠 admin action: {p.get('action')}"
    return f"{event_type}: " + ", ".join(f"{k}={v}" for k, v in sorted(p.items()))
