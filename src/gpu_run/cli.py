"""The ``gpu-run`` command line (spec section 4.1).

A thin client: it validates input, sends one request to the user's
supervisor, and formats the reply. It never touches the database.

Exit codes: 0 success, 1 the supervisor refused the request, 2 usage or
configuration error, 3 the supervisor is unreachable.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional

import typer

from gpu_run.client import (
    BrokerViewClient,
    ClientError,
    SupervisorClient,
    SupervisorError,
    SupervisorUnavailable,
)
from gpu_run.config import Config, ConfigError, load_config
from gpu_run.durations import DurationError, format_duration, parse_duration
from gpu_run.lifecycle import JobState
from gpu_run.processes import filter_environment

EXIT_REFUSED = 1
EXIT_USAGE = 2
EXIT_UNAVAILABLE = 3

app = typer.Typer(
    help="Run and manage long-running GPU jobs on a shared server.",
    no_args_is_help=True,
    add_completion=False,
)


def _opt(*names: str, **kwargs: Any) -> Any:
    """An option whose default is None, without the "[default: None]" help noise."""
    return typer.Option(None, *names, show_default=False, **kwargs)


class _State:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.client = SupervisorClient(config.socket_path())


@app.callback()
def main(
    ctx: typer.Context,
    config_path: Optional[Path] = _opt(
        "--config",
        envvar="GPU_RUN_CONFIG",
        help="Configuration file (default: ~/.config/gpu-run/config.toml).",
    ),
) -> None:
    """Run and manage long-running GPU jobs on a shared server."""
    try:
        config = load_config(config_path)
    except ConfigError as exc:
        _fail(str(exc), EXIT_USAGE)
    ctx.obj = _State(config)


# ---------------------------------------------------------------------------
# commands


@app.command(context_settings={"allow_interspersed_args": False})
def submit(
    ctx: typer.Context,
    command: List[str] = typer.Argument(..., metavar="COMMAND...", help="The program and its arguments.", show_default=False),
    name: Optional[str] = _opt("--name", "-n", help="Name shown in listings."),
    gpus: Optional[int] = _opt("--gpus", "-g", min=0, help="Number of GPUs (default 1; 0 for CPU-only)."),
    gpu_ids: Optional[str] = _opt("--gpu-ids", help="Specific GPU indices, like 0,1."),
    time_limit: Optional[str] = _opt("--time", "-t", help="Wall-clock limit, like 48h or 1h30m."),
    shell: bool = typer.Option(False, "--shell", help="Run the command through /bin/sh."),
    env_names: List[str] = typer.Option([], "--env", "-e", help="Also pass this environment variable (repeatable).", show_default=False),
    cwd: Optional[Path] = _opt("--cwd", help="Working directory (default: the current one)."),
) -> None:
    """Submit a job. Everything from the first non-option argument on is the command.

    Use -- to make the split explicit: gpu-run submit --gpus 2 -- python train.py
    """
    state: _State = ctx.obj
    ids = _parse_gpu_ids(gpu_ids)
    if ids is not None and gpus is not None and gpus != len(ids):
        _fail(f"--gpus {gpus} disagrees with --gpu-ids {gpu_ids} ({len(ids)} GPU(s))", EXIT_USAGE)
    count = len(ids) if ids is not None else (1 if gpus is None else gpus)

    walltime = None
    if time_limit is not None:
        try:
            walltime = parse_duration(time_limit)
        except DurationError as exc:
            _fail(f"--time: {exc}", EXIT_USAGE)

    argv = [" ".join(command)] if shell else list(command)
    payload = {
        "name": name or _default_name(command),
        "argv": argv,
        "uses_shell": shell,
        "cwd": str((cwd or Path.cwd()).resolve()),
        "env": _environment(state.config, env_names),
        "env_allowlist": list(env_names),
        "gpus": count,
        "gpu_ids": ids,
        "walltime_seconds": walltime,
    }
    job = _request(state, "submit", payload).payload.job
    typer.echo(f"Submitted job {job.id} ({job.name})")
    typer.echo(f"State: {_state_line(job)}")
    if job.gpu_uuids:
        typer.echo(f"GPUs: {', '.join(job.gpu_uuids)}")
    typer.echo(f"Logs: {Path(job.stdout_path).parent}/")


@app.command("list")
def list_jobs(
    ctx: typer.Context,
    active: bool = typer.Option(False, "--active", "-a", help="Only jobs that have not finished."),
) -> None:
    """List your jobs, oldest first."""
    jobs = _request(ctx.obj, "list", {"active_only": active}).payload.jobs
    if not jobs:
        typer.echo("No jobs.")
        return
    rows = [
        (
            job.id[:12],
            _truncate(job.name, 24),
            job.state + (f" #{job.queue_position}" if job.queue_position else ""),
            str(job.gpus_requested),
            _local_time(job.submitted_at),
            _runtime(job),
        )
        for job in jobs
    ]
    _print_table(("ID", "NAME", "STATE", "GPUS", "SUBMITTED", "RUNTIME"), rows)


@app.command()
def status(ctx: typer.Context, job_id: str = typer.Argument(..., help="Job id or a unique prefix.")) -> None:
    """Show one job in detail."""
    job = _request(ctx.obj, "status", {"job_id": job_id}).payload.job
    lines = [
        ("ID", job.id),
        ("Name", job.name),
        ("State", _state_line(job)),
        ("Command", _command_text(job)),
        ("Directory", job.cwd or "-"),
        ("GPUs", _gpu_text(job)),
    ]
    if job.limits.get("walltime_seconds"):
        lines.append(("Time limit", format_duration(job.limits["walltime_seconds"])))
    caps = []
    if job.limits.get("max_memory_bytes"):
        caps.append(f"{job.limits['max_memory_bytes'] / 2**30:.1f} GiB RAM")
    if job.limits.get("max_cpus"):
        caps.append(f"{job.limits['max_cpus']:g} CPUs")
    if caps:
        enforced = f"enforced by {job.scope_unit}" if job.scope_unit else "NOT enforced on this host"
        lines.append(("Limits", f"{', '.join(caps)} ({enforced})"))
    lines.append(("Submitted", _local_time(job.submitted_at)))
    if job.started_at:
        lines.append(("Started", _local_time(job.started_at)))
    if job.finished_at:
        lines.append(("Finished", _local_time(job.finished_at)))
    if job.started_at:
        lines.append(("Runtime", _runtime(job)))
    if job.pid:
        lines.append(("PID", str(job.pid)))
    if job.parent_job_id:
        lines.append(("Retry of", job.parent_job_id))
    lines.append(("Logs", str(Path(job.stdout_path).parent) + "/"))
    for label, value in lines:
        typer.echo(f"{label + ':':<12} {value}")


@app.command()
def logs(
    ctx: typer.Context,
    job_id: str = typer.Argument(..., help="Job id or a unique prefix."),
    follow: bool = typer.Option(False, "--follow", "-f", help="Keep streaming until the job ends."),
    stdout_only: bool = typer.Option(False, "--stdout", help="Only standard output."),
    stderr_only: bool = typer.Option(False, "--stderr", help="Only standard error."),
    tail: Optional[int] = _opt("--tail", min=0, help="Start with the last N lines."),
) -> None:
    """Print a job's output: stdout to stdout and stderr to stderr."""
    if stdout_only and stderr_only:
        _fail("--stdout and --stderr are mutually exclusive", EXIT_USAGE)
    stream = "stdout" if stdout_only else "stderr" if stderr_only else "both"
    payload = {"job_id": job_id, "follow": follow, "stream": stream, "tail_lines": tail}
    state: _State = ctx.obj
    try:
        for message in state.client.stream("logs", payload):
            if message.type == "log_chunk":
                typer.echo(message.payload.data, nl=False, err=message.payload.stream == "stderr")
                (sys.stderr if message.payload.stream == "stderr" else sys.stdout).flush()
    except KeyboardInterrupt:
        raise typer.Exit(0)
    except ClientError as exc:
        _client_failure(exc)


@app.command()
def stop(
    ctx: typer.Context,
    job_id: str = typer.Argument(..., help="Job id or a unique prefix."),
    grace_period: Optional[float] = _opt(
        "--grace-period", min=0, help="Seconds between SIGTERM and SIGKILL (default from config)."
    ),
) -> None:
    """Stop a job: SIGTERM to its whole process tree, then SIGKILL after the grace period."""
    state: _State = ctx.obj
    job = _request(state, "stop", {"job_id": job_id, "grace_period": grace_period}).payload.job
    if job.state == JobState.CANCELLED:
        typer.echo(f"Cancelled queued job {job.id} ({job.name})")
        return
    grace = grace_period if grace_period is not None else state.config.jobs.stop_grace_seconds
    typer.echo(f"Stopping job {job.id} ({job.name}): SIGTERM now, SIGKILL after {grace:g}s")


@app.command()
def kill(ctx: typer.Context, job_id: str = typer.Argument(..., help="Job id or a unique prefix.")) -> None:
    """Kill a job's whole process tree immediately with SIGKILL."""
    job = _request(ctx.obj, "kill", {"job_id": job_id}).payload.job
    if job.state == JobState.CANCELLED:
        typer.echo(f"Cancelled queued job {job.id} ({job.name})")
    else:
        typer.echo(f"Killed job {job.id} ({job.name})")


@app.command()
def retry(ctx: typer.Context, job_id: str = typer.Argument(..., help="Job id or a unique prefix.")) -> None:
    """Run a finished job again as a new, linked job."""
    state: _State = ctx.obj
    original = _request(state, "status", {"job_id": job_id}).payload.job
    # Re-capture the environment now, for the variables the original job could see.
    payload = {"job_id": original.id, "env": _environment(state.config, original.env_allowlist)}
    job = _request(state, "retry", payload).payload.job
    typer.echo(f"Retried job {original.id} as {job.id}")


@app.command()
def gpus(ctx: typer.Context) -> None:
    """Show every GPU on this server: who holds it, for which job, and how busy it is."""
    view = _broker_request(ctx.obj, "gpus").payload
    rows = []
    for gpu in view.gpus:
        job = "-"
        if gpu.job_name:
            held = ""
            if gpu.held_since:
                held = f" ({format_duration(_seconds_since(gpu.held_since))})"
            job = _truncate(gpu.job_name, 24) + held
        rows.append(
            (
                str(gpu.index),
                _truncate(gpu.model.removeprefix("NVIDIA "), 14),
                gpu.holder or "-",
                job,
                f"{gpu.utilization_percent:.0f}%" if gpu.utilization_percent is not None else "-",
                _memory(gpu.memory_used, gpu.memory_total),
                gpu.state
                + (" (drain pending)" if gpu.drained and gpu.state != "drained" else "")
                + (f"; UNLEASED USE: {', '.join(gpu.unleased)}" if gpu.unleased else ""),
            )
        )
    if rows:
        _print_table(("GPU", "MODEL", "HOLDER", "JOB", "UTIL", "MEMORY", "STATE"), rows)
    else:
        typer.echo("The GPU broker reports no GPUs on this server.")
    if view.queue:
        typer.echo("")
        typer.echo(f"Queue: {len(view.queue)} waiting request(s)")
        for request in view.queue:
            typer.echo(
                f"  {request.position}. {request.username}  {_truncate(request.job_name, 24)}  "
                f"{_gpu_count(request.gpus)}  waiting {format_duration(_seconds_since(request.requested_at))}"
                f"  ({request.reason})"
            )


@app.command()
def queue(ctx: typer.Context) -> None:
    """Show every waiting GPU request, in order, and why each one waits."""
    requests = _broker_request(ctx.obj, "queue").payload.requests
    if not requests:
        typer.echo("No GPU requests are waiting.")
        return
    rows = [
        (
            str(request.position),
            request.username,
            _truncate(request.job_name or request.job_id[:12], 24),
            str(request.gpus),
            format_duration(_seconds_since(request.requested_at)),
            request.reason,
        )
        for request in requests
    ]
    _print_table(("#", "USER", "JOB", "GPUS", "WAITING", "REASON"), rows)


@app.command()
def limits(ctx: typer.Context) -> None:
    """Show your effective limits on this server and the policy rule behind each one."""
    view = _broker_request(ctx.obj, "limits").payload
    groups = ", ".join(view.groups) or "none"
    typer.echo(f"Limits for {view.username} (groups: {groups})" + (" [admin]" if view.is_admin else ""))
    _print_table(("LIMIT", "VALUE", "SOURCE"), [(item.name, item.value, item.source) for item in view.limits])
    if view.group_caps:
        typer.echo("")
        typer.echo("Group caps:")
        for cap in view.group_caps:
            typer.echo(f"  {cap.name}: {cap.value} ({cap.source})")
    typer.echo("")
    held = f"{view.held_gpus} GPU" + ("" if view.held_gpus == 1 else "s")
    queued = f"{view.queued_requests} queued request" + ("" if view.queued_requests == 1 else "s")
    typer.echo(f"Using now: {held} held, {queued}")


@app.command()
def metrics(
    ctx: typer.Context,
    job_id: str = typer.Argument(..., help="Job id or a unique prefix."),
) -> None:
    """Show a job's CPU and memory use and, for GPU jobs, its GPUs' utilization and memory."""
    state: _State = ctx.obj
    reply = _request(state, "metrics", {"job_id": job_id}).payload
    job, samples = reply.job, reply.samples
    typer.echo(f"Job {job.id} ({job.name}): {_state_line(job)}")
    if samples:
        latest = samples[-1]
        peak_cpu = max(s.cpu_percent for s in samples)
        peak_rss = max(s.rss_bytes for s in samples)
        span = _seconds_between(samples[0].sampled_at, latest.sampled_at)
        typer.echo(
            f"CPU:  {latest.cpu_percent:.0f}% now, peak {peak_cpu:.0f}%   "
            f"RAM: {latest.rss_bytes / 2**30:.1f} GiB now, peak {peak_rss / 2**30:.1f} GiB   "
            f"processes: {latest.processes}"
        )
        typer.echo(f"      {len(samples)} sample(s) over {format_duration(span)}")
    else:
        typer.echo("CPU/RAM: no samples yet")

    if job.gpus_requested and state.config.server.broker == "system":
        try:
            gpu_samples = BrokerViewClient(state.config.server.broker_socket).request(
                "metrics", {"job_id": job.id}
            ).payload.samples
        except ClientError as exc:
            typer.echo(f"GPUs: unavailable ({exc})")
            return
        by_gpu: dict[str, list] = {}
        for sample in gpu_samples:
            by_gpu.setdefault(sample.gpu_uuid, []).append(sample)
        if not by_gpu:
            typer.echo("GPUs: no samples yet")
        for uuid, rows in sorted(by_gpu.items(), key=lambda item: (item[1][-1].gpu_index is None, item[1][-1].gpu_index)):
            last = rows[-1]
            utils = [r.utilization_percent for r in rows if r.utilization_percent is not None]
            label = f"GPU {last.gpu_index}" if last.gpu_index is not None else uuid
            parts = []
            if last.utilization_percent is not None:
                parts.append(f"util {last.utilization_percent:.0f}% (avg {sum(utils) / len(utils):.0f}%)")
            parts.append(f"memory {_memory(last.memory_used, last.memory_total)}")
            if last.power_watts is not None:
                parts.append(f"{last.power_watts:.0f} W")
            if last.temperature_c is not None:
                parts.append(f"{last.temperature_c:.0f} °C")
            typer.echo(f"{label}: {', '.join(parts)}  (whole-GPU readings; the lease is exclusive)")


admin_app = typer.Typer(help="Lab admin commands (need membership in the admin group).", no_args_is_help=True)
policy_app = typer.Typer(help="Work with policy files.", no_args_is_help=True)
admin_app.add_typer(policy_app, name="policy")
app.add_typer(admin_app, name="admin")


@admin_app.command("status")
def admin_status(ctx: typer.Context) -> None:
    """Everything at once: policy, connected users, GPUs, leases, and the queue."""
    status = _broker_request(ctx.obj, "admin.status").payload
    if status.policy_hash:
        typer.echo(f"Policy: {status.policy_path} (sha256 {status.policy_hash[:12]})")
    else:
        typer.echo(f"Policy: none at {status.policy_path} (no limits apply)")
    typer.echo(f"Supervisors connected: {', '.join(status.connected_users) or 'none'}")
    typer.echo("")
    rows = [
        (str(g.index), g.state + (" (drain pending)" if g.drained and g.state != "drained" else ""),
         g.holder or "-", _truncate(g.job_name or "-", 24))
        for g in status.gpus
    ]
    if rows:
        _print_table(("GPU", "STATE", "HOLDER", "JOB"), rows)
    typer.echo("")
    if status.leases:
        _print_table(
            ("LEASE", "USER", "JOB", "GPUS", "STATE", "HELD"),
            [
                (
                    lease.lease_id[:12],
                    lease.username,
                    _truncate(lease.job_name or lease.job_id[:12], 24),
                    str(len(lease.gpu_uuids)),
                    lease.state + (f" ({lease.pending_reason.replace('_', ' ')})" if lease.pending_reason else ""),
                    format_duration(_seconds_since(lease.granted_at)) if lease.granted_at else "-",
                )
                for lease in status.leases
            ],
        )
    else:
        typer.echo("No GPUs are leased.")
    typer.echo("")
    if status.queue:
        typer.echo("Queue:")
        for request in status.queue:
            typer.echo(f"  {request.position}. {request.username}  {_truncate(request.job_name, 24)}  "
                       f"{_gpu_count(request.gpus)}  ({request.reason})")
    else:
        typer.echo("Queue: empty")


@policy_app.command("check")
def policy_check(path: Path = typer.Argument(..., help="Policy file to validate.", show_default=False)) -> None:
    """Validate a policy file offline (GPU names are checked against the host on reload)."""
    from gpu_run.broker.policy import PolicyError, load_policy

    try:
        policy, digest = load_policy(path)
    except PolicyError as exc:
        _fail(str(exc), EXIT_REFUSED)
    parts = [
        f"{len(policy.groups)} group" + ("" if len(policy.groups) == 1 else "s"),
        f"{len(policy.users)} user" + ("" if len(policy.users) == 1 else "s"),
        f"{len(policy.reservations)} reservation" + ("" if len(policy.reservations) == 1 else "s"),
    ]
    typer.echo(f"{path} is valid: {', '.join(parts)} (sha256 {digest[:12]})")


@admin_app.command("reload")
def admin_reload(ctx: typer.Context) -> None:
    """Apply the policy file now. An invalid file is rejected and the old policy stays."""
    result = _broker_request(ctx.obj, "admin.reload").payload
    if not result.accepted:
        _fail(f"the new policy was rejected and the broker kept the previous policy:\n{result.error}", EXIT_REFUSED)
    typer.echo(f"Policy applied (sha256 {result.hash[:12]}).")


@admin_app.command("drain")
def admin_drain(ctx: typer.Context, gpu: str = typer.Argument(..., help="GPU index or UUID.")) -> None:
    """Stop granting a GPU (for maintenance). A lease already on it runs until it ends."""
    typer.echo(_broker_request(ctx.obj, "admin.drain", {"gpu": gpu}).payload.message)


@admin_app.command("undrain")
def admin_undrain(ctx: typer.Context, gpu: str = typer.Argument(..., help="GPU index or UUID.")) -> None:
    """Make a drained GPU available again."""
    typer.echo(_broker_request(ctx.obj, "admin.undrain", {"gpu": gpu}).payload.message)


@admin_app.command("kill")
def admin_kill(ctx: typer.Context, job_id: str = typer.Argument(..., help="The job's full id.")) -> None:
    """Stop any user's GPU job (a queued one is cancelled)."""
    typer.echo(_broker_request(ctx.obj, "admin.kill", {"job_id": job_id}).payload.message)


@admin_app.command("preempt")
def admin_preempt(ctx: typer.Context, job_id: str = typer.Argument(..., help="The job's full id.")) -> None:
    """Stop a running GPU job and queue a linked copy behind the requests already waiting."""
    typer.echo(_broker_request(ctx.obj, "admin.preempt", {"job_id": job_id}).payload.message)


@admin_app.command("audit")
def admin_audit(
    ctx: typer.Context,
    since: Optional[str] = _opt("--since", help="Only events this recent, like 7d or 12h."),
    limit: int = typer.Option(200, "--limit", min=1, max=5000, help="At most this many events (the most recent)."),
) -> None:
    """Who did what: admin actions, policy changes, denials, and lease changes."""
    payload: dict[str, Any] = {"limit": limit}
    if since is not None:
        try:
            payload["since_seconds"] = parse_duration(since)
        except DurationError as exc:
            _fail(f"--since: {exc}", EXIT_USAGE)
    events = _broker_request(ctx.obj, "admin.audit", payload).payload.events
    if not events:
        typer.echo("No events.")
        return
    _print_table(
        ("TIME", "ACTOR", "EVENT", "DETAILS"),
        [
            (
                _local_time(event.occurred_at),
                event.actor or "-",
                event.event_type,
                _truncate(" ".join(f"{k}={v}" for k, v in sorted(event.payload.items()) if v not in (None, "", [])), 80),
            )
            for event in events
        ],
    )


@app.command()
def supervisor(ctx: typer.Context) -> None:
    """Run the supervisor in the foreground (normally a systemd user service)."""
    import logging

    from gpu_run.supervisor import run_foreground

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    raise typer.Exit(run_foreground(ctx.obj.config))


# ---------------------------------------------------------------------------
# helpers


def _request(state: _State, msg_type: str, payload: dict[str, Any] | None = None):
    try:
        return state.client.request(msg_type, payload)
    except ClientError as exc:
        _client_failure(exc)


def _broker_request(state: _State, msg_type: str, payload: dict[str, Any] | None = None):
    if state.config.server.broker == "local":
        _fail(
            "this supervisor is in local mode (server.broker = \"local\"), "
            "so there is no shared GPU broker to ask",
            EXIT_REFUSED,
        )
    client = BrokerViewClient(state.config.server.broker_socket)
    try:
        return client.request(msg_type, payload or {})
    except SupervisorUnavailable as exc:
        _fail(
            f"{exc}\nAsk your admin whether the broker is running (`systemctl status gpu-broker`).",
            EXIT_UNAVAILABLE,
        )
    except ClientError as exc:
        _client_failure(exc)


def _client_failure(exc: ClientError) -> None:
    if isinstance(exc, SupervisorUnavailable):
        _fail(
            f"{exc}\n"
            "Start it with `systemctl --user start gpu-run`, "
            "or run `gpu-run supervisor` in another terminal.",
            EXIT_UNAVAILABLE,
        )
    if isinstance(exc, SupervisorError):
        _fail(exc.message, EXIT_REFUSED)
    _fail(str(exc), EXIT_REFUSED)


def _fail(message: str, code: int) -> None:
    typer.echo(f"gpu-run: {message}", err=True)
    raise typer.Exit(code)


def _environment(config: Config, extra_names: List[str]) -> dict[str, str]:
    """The caller's environment, limited to what the job may see."""
    return filter_environment(os.environ, [*config.jobs.env_allowlist, *extra_names])


def _parse_gpu_ids(text: Optional[str]) -> Optional[List[int]]:
    if text is None:
        return None
    try:
        ids = [int(part) for part in text.split(",") if part.strip()]
    except ValueError:
        _fail(f"--gpu-ids must be comma-separated GPU indices, like 0,1 (got {text!r})", EXIT_USAGE)
    if not ids or len(set(ids)) != len(ids) or min(ids) < 0:
        _fail(f"--gpu-ids must list distinct non-negative indices (got {text!r})", EXIT_USAGE)
    return ids


def _default_name(command: List[str]) -> str:
    """The script being run if there is one (train.py), else the program name."""
    for arg in command[1:]:
        if arg.startswith("-"):
            continue
        if arg.endswith((".py", ".sh", ".jl", ".R", ".lua")):
            return Path(arg).name
        break
    return Path(command[0]).name or command[0]


_END_REASONS = {
    "timeout": "time limit reached",
    "policy_violation": "policy violation",
    "spawn_error": "could not start",
    "request_denied": "request denied",
    "admin_kill": "killed by an admin",
    "user_stop": "stopped",
    "user_kill": "killed",
    "preempted": "preempted by an admin",
    "lost": "outcome unknown",
}


def _state_line(job) -> str:
    state = job.state
    if state == JobState.QUEUED and job.queue_position:
        return f"QUEUED (position {job.queue_position} in the queue)"
    if state == JobState.QUEUED and job.waiting_reason:
        return f"QUEUED ({job.waiting_reason})"
    # Why the job ended matters more than how its process died: a timed-out
    # job dies of the SIGTERM we sent it.
    if job.end_reason and job.end_reason != "exit" and state in (
        JobState.FAILED,
        JobState.CANCELLED,
        JobState.LOST,
    ):
        return f"{state} ({_END_REASONS.get(job.end_reason, job.end_reason.replace('_', ' '))})"
    if state in (JobState.SUCCEEDED, JobState.FAILED) and job.exit_code is not None:
        return f"{state} (exit code {job.exit_code})"
    if state == JobState.FAILED and job.term_signal is not None:
        return f"FAILED (killed by signal {job.term_signal})"
    return state


def _gpu_text(job) -> str:
    if job.gpus_requested == 0:
        return "none (CPU-only)"
    if job.gpu_uuids:
        return f"{job.gpus_requested}: {', '.join(job.gpu_uuids)}"
    if job.gpu_ids_requested:
        return f"{job.gpus_requested} (requested {','.join(map(str, job.gpu_ids_requested))})"
    return str(job.gpus_requested)


def _command_text(job) -> str:
    if job.uses_shell:
        return f"sh -c {job.argv[0]!r}"
    import shlex

    return shlex.join(job.argv)


def _local_time(timestamp: Optional[str]) -> str:
    if not timestamp:
        return "-"
    return datetime.fromisoformat(timestamp).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def _runtime(job) -> str:
    if not job.started_at:
        return "-"
    start = datetime.fromisoformat(job.started_at)
    end = datetime.fromisoformat(job.finished_at) if job.finished_at else datetime.now(timezone.utc)
    return format_duration(max((end - start).total_seconds(), 0))


def _seconds_between(start: str, end: str) -> float:
    return max((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds(), 0)


def _seconds_since(timestamp: str) -> float:
    return max((datetime.now(timezone.utc) - datetime.fromisoformat(timestamp)).total_seconds(), 0)


def _memory(used: Optional[int], total: Optional[int]) -> str:
    if total is None:
        return "-"
    gib = 2**30
    return f"{(used or 0) / gib:.1f}/{total / gib:.1f} GiB"


def _gpu_count(n: int) -> str:
    return f"{n} GPU" + ("" if n == 1 else "s")


def _truncate(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


def _print_table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> None:
    widths = [max(len(header[i]), *(len(row[i]) for row in rows)) for i in range(len(header))]
    for row in (header, *rows):
        typer.echo("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())
