# GPU Job Runner

## 1. Summary

GPU Job Runner is a shared GPU manager for a single multi-user Linux server, such as a research lab's GPU box. It sits between "everyone runs `nvidia-smi` and asks on Slack" and "install Slurm".

It provides:

- a command-line interface for submitting and controlling long-running jobs;
- a system-wide **GPU broker** that queues requests and grants exclusive GPU leases;
- **admin-managed access control** based on Unix users and groups;
- per-job **resource limits** (GPU count, wall-clock time, CPU, RAM, GPU memory);
- detection of GPU use that bypasses the broker;
- durable job, event, lease, and audit records in SQLite;
- captured and rotated stdout and stderr logs;
- GPU and host monitoring, plus a shared view of who is using what;
- notifications when a queued job starts and when a job finishes; and
- recovery after the CLI, a supervisor, the broker, or the host restarts.

All traffic is local, over Unix-domain sockets, except outbound notification requests. There is no TCP listener, hosted control plane, or web dashboard.

This project is a **single-host** GPU manager. It is not a cluster scheduler or an experiment-tracking platform.

## 2. Product decisions

| Area             | Decision                                                                              |
| ---------------- | ------------------------------------------------------------------------------------- |
| Runtime topology | One host, many OS users: one system broker plus one supervisor per user               |
| Control path     | CLI → own supervisor (user socket); supervisor → broker (shared system socket)        |
| Identity         | Kernel-provided peer credentials on the socket; no passwords or tokens                |
| Authorization    | Unix groups (`gpu-users`, `gpu-admins`, lab groups) plus an admin-owned policy file   |
| GPU allocation   | Exclusive whole-GPU leases, identified by GPU UUID                                    |
| Scheduling       | First-fit queue with per-user and per-group limits and a starvation guard             |
| Enforcement      | Cooperative by default with detection; optional strict mode later                     |
| Process model    | Each job runs in its own transient systemd user scope (process-group fallback)        |
| Storage          | SQLite in WAL mode; each daemon writes only its own database                          |
| Logs             | Append-only files with size-based rotation, written directly by the job process       |
| GPU support      | NVIDIA GPUs through NVML                                                               |
| Notifications    | Telegram                                                                              |
| Configuration    | Admin TOML policy file; per-user TOML config; secrets from environment variables      |
| Language         | Python 3.11+ for every component (see section 13)                                     |
| Distribution     | `pip`/`pipx` install plus systemd unit files; OS packages deferred                    |
| Supported OS     | Linux with systemd and cgroup v2; macOS for development and tests only                |

## 3. Goals and non-goals

### Goals

- Stop users from fighting over GPUs: every GPU has at most one leaseholder at a time.
- Let a lab admin decide who may use which GPUs, how many, and for how long, without writing code.
- Reliably start, observe, stop, and recover long-running jobs.
- Preserve logs and final status after an SSH session disconnects.
- Answer "who is using GPU 3, and why hasn't my job started?" from one command.
- Detect and report GPU use outside the broker.
- Deliver useful notifications with retries and visible delivery failures.
- Remain easy to install and operate on one server.

### Non-goals for version 1

- Multi-host scheduling.
- Sharing one GPU between several jobs (fractional GPUs, MPS, time slicing).
- Priority preemption, fair-share accounting, or billing.
- Containers, Kubernetes, or Slurm integration.
- A web dashboard or network API.
- Framework-specific metric tracking or checkpoint discovery.
- Signed APT repository or Homebrew distribution.
- Making bypass impossible in the default mode (see section 5, trust model).

## 4. User experience

### 4.1 Researchers

```bash
gpu-run submit --name wiki-train --gpus 2 --time 48h -- python train.py --epochs 100
```

```
Submitted job 01J9Q7A6Q6K4M7YFM2P0CXH1TP (wiki-train)
State: QUEUED (position 2; waiting for 2 GPUs in nlp-lab's pool)
Logs: ~/.local/state/gpu-run/jobs/01J9Q7A6Q6K4M7YFM2P0CXH1TP/
```

`--` separates runner options from the program and its arguments. Requesting specific GPUs (`--gpu-ids 0,1`) is allowed but discouraged, because it reduces the scheduler's options.

Common commands:

```bash
gpu-run gpus                 # every GPU: holder, job, utilization, memory, queue
gpu-run queue                # pending requests and why each one is waiting
gpu-run list                 # your jobs
gpu-run status <job-id>
gpu-run logs --follow <job-id>
gpu-run metrics <job-id>
gpu-run stop --grace-period 30 <job-id>
gpu-run kill <job-id>
gpu-run retry <job-id>
gpu-run limits               # your effective policy limits and current usage
gpu-run doctor
```

Example `gpu-run gpus` output:

```
GPU  MODEL      HOLDER  JOB                 UTIL  MEM            STATE
0    A6000      alice   wiki-train (2d 3h)  97%   41.2/48.0 GiB  leased
1    A6000      alice   wiki-train (2d 3h)  95%   40.9/48.0 GiB  leased
2    A6000      -       -                   0%    0.3/48.0 GiB   free
3    A6000      -       -                   88%   22.1/48.0 GiB  UNLEASED USE (bob, pid 81234)
4    RTX 4090   -       -                   -     -              drained (maintenance)

Queue: 1 request (carol, 2 GPUs, waiting 14m: vision-lab pool full)
```

### 4.2 Lab admins

```bash
gpu-run admin status                 # all users, leases, queue, policy version
gpu-run admin policy check FILE      # validate a policy file offline
gpu-run admin reload                 # apply /etc/gpu-run/policy.toml
gpu-run admin drain 3                # stop granting GPU 3 (existing lease runs out)
gpu-run admin undrain 3
gpu-run admin kill <job-id>          # any user's GPU job
gpu-run admin preempt <job-id>       # stop it and queue a linked copy
gpu-run admin audit --since 7d
```

`admin kill` and `admin preempt` apply to GPU jobs, the ones the broker knows about. CPU-only jobs never reach the broker; their owners manage them.

Adding a user is an ordinary group change: `usermod -aG gpu-users,nlp-lab alice`.

### 4.3 Installation

The admin installs the package system-wide and enables the broker:

```bash
sudo pipx install --global gpu-run      # or a pip install into /opt/gpu-run
sudo gpu-run admin setup                # system user, groups, directories, unit file, example policy
sudo systemctl enable --now gpu-broker
```

Each user then starts their own supervisor once:

```bash
gpu-run service install
gpu-run service start
gpu-run doctor
```

Upgrades preserve the policy file, configuration, databases, and logs. Uninstalling stops the services but never deletes user data. Data removal needs a separate explicit command.

## 5. Architecture

```
 alice's shell            bob's shell
     │ gpu-run CLI            │ gpu-run CLI
     ▼ ~/…/supervisor.sock    ▼
 alice's supervisor       bob's supervisor        (systemd user services, run as each user)
     │   │                    │   │
     │   └─► job scopes ──────┼───┼──► training processes (CUDA_VISIBLE_DEVICES = leased UUIDs)
     │                        │   │
     └──────── /run/gpu-run/broker.sock ──────┐
                                              ▼
                                         gpu-broker                (system service)
                                          ├─► policy.toml (read-only)
                                          ├─► broker.db (leases, queue, audit)
                                          ├─► NVML inventory and policing sampler
                                          └─► admin notification outbox ──► Telegram
```

### 5.1 Trust model

The default **cooperative mode** assumes a trusted lab: people use `gpu-run` because it helps them, not because they are forced to.

- Leases, quotas, and reservations bind every job that goes through `gpu-run`.
- `CUDA_VISIBLE_DEVICES` and per-user CPU/RAM scopes are applied by the user's own supervisor. A determined user can bypass them.
- The broker **detects** bypass: any process on a GPU whose owner does not hold a lease on that GPU is reported to the admin and shown in `gpu-run gpus`.

**Strict mode** (milestone 7, optional) adds kernel enforcement of GPU device access. It requires the broker to run as root. Until it ships, the documentation must say plainly that cooperative mode detects bypass but does not prevent it.

### 5.2 CLI

The CLI validates input, sends one request to the calling user's supervisor (or to the broker for `gpus`, `queue`, `limits`, and `admin` commands), and formats the response. It never writes to a database directly.

If a daemon is unavailable, the CLI returns an actionable error that points to `gpu-run doctor`.

### 5.3 Per-user supervisor

The supervisor runs as the user, as a systemd user service. It owns that user's jobs and is responsible for:

- allocating sortable, collision-resistant job IDs;
- requesting a lease from the broker for every GPU job, and holding the job in `QUEUED` until it is granted;
- heartbeating its active leases and releasing them when jobs end;
- spawning jobs without a shell by default, with the leased GPUs exposed through `CUDA_VISIBLE_DEVICES`;
- applying CPU, RAM, and wall-clock limits from the lease;
- capturing logs without sitting in the output path;
- persisting state transitions transactionally;
- reconciling jobs and leases after a restart;
- obeying broker instructions to stop a job (admin kill, preemption, policy violation); and
- draining the user's notification outbox.

CPU-only jobs (`--gpus 0`) need no lease and start immediately. CPU/RAM and time limits still apply: at submit the supervisor asks the broker for the user's limits (`job.limits`). If the broker is unreachable, the job runs with only its requested time limit.

### 5.4 GPU broker

The broker runs as a system service under a dedicated `gpu-run` system account (root only in strict mode). It never executes user code. It is responsible for:

- identifying callers from socket peer credentials and resolving their Unix groups;
- loading, validating, and hot-reloading the policy file;
- keeping the GPU inventory (UUID, index, model, memory, drained flag) from NVML;
- queueing lease requests and granting exclusive leases;
- expiring leases whose heartbeats stop, after checking that the GPUs are actually idle;
- sampling NVML to police unleased use and per-lease GPU memory limits;
- authorizing admin commands and recording an audit trail; and
- sending admin alerts through its own notification outbox.

### 5.5 Job process

The supervisor starts each job with:

- an explicit argument vector;
- the requested working directory;
- an environment derived from an allowlisted configuration;
- `CUDA_VISIBLE_DEVICES` set to the leased **GPU UUIDs**, never bare indices, so that CUDA and NVML device ordering can never disagree;
- `GPU_RUN_JOB_ID` and `GPU_RUN_LEASE_ID` for the job's own use;
- stdout and stderr opened as files and handed directly to the child, so Python is never in the output path; and
- a transient systemd user scope (`gpu-run-<job-id>.scope`) carrying `MemoryMax` (with `MemorySwapMax=0`, so the limit cannot be dodged by swapping) and `CPUQuota`. If the host has no systemd user manager, or does not delegate the `cpu` and `memory` cgroup controllers to it, the job falls back to a plain process group. The supervisor logs why, a job whose CPU or memory limits cannot be applied gets a `LIMITS_NOT_ENFORCED` event, and `gpu-run status` shows whether its limits are enforced. `jobs.systemd_scopes = "never"` turns scopes off. (A process-count limit, `TasksMax`, has no policy field yet.)
- A kernel OOM kill inside the scope is detected by the wrapper, which reads its own cgroup's `memory.events` before exiting. The scope is collected as soon as its last process exits, so nothing else could read it. The job ends `FAILED` as a `policy_violation`.

`stop` sends `SIGTERM` to every process in the scope (or the process group), waits for the grace period, then sends `SIGKILL`. A scope is the preferred kill target because a child that calls `setsid` cannot leave it.

Log rotation must not put Python in the output path. The supervisor periodically checks log sizes and rotates using copy-and-truncate.

### 5.6 Scheduling

- Every lease request names a GPU count, a wall-clock limit (defaulting from policy), and optionally specific GPU IDs.
- A request that can never be satisfied under current policy (more GPUs than the user's cap, or a disallowed GPU) is rejected at submit time with the rule that blocked it. No job record is created.
- Satisfiable requests wait in a single queue. On every change (release, expiry, reload, drain), the broker scans the queue in arrival order and grants the **first request that fits**.
- A request whose supervisor is disconnected keeps its place but is skipped until the supervisor reconnects, so GPUs are never granted to nobody.
- Each user may have at most `max_queued` waiting requests; submit is refused beyond that.
- **Starvation guard:** once the oldest request has waited longer than `policy.scheduling.reserve_after`, the broker stops granting smaller requests on the GPUs that request could use, until it starts.
- **Reservations** restrict GPUs to a group for a time window. Before the window opens, the broker stops granting those GPUs to anyone else whose wall-clock limit would overlap it, so the GPUs are free when the window starts. Version 1 never preempts automatically.
- When a lease is granted, the broker records the effective limits (wall-clock time, CPU, RAM, GPU memory) on the lease. The supervisor applies exactly those values.

### 5.7 Leases and heartbeats

```
QUEUED ──► ACTIVE ──► RELEASED
  │          ├──────► EXPIRED
  │          └──────► ORPHANED ──► ACTIVE     (reclaimed by its supervisor)
  │                       └──────► RELEASED   (its processes are gone)
  └──────────────────────────────► CANCELLED
```

Requests that can never be satisfied are refused before a lease record exists, so there is no separate "requested" state.

- Supervisors keep one persistent connection to the broker and heartbeat every `heartbeat_interval` (default 10 s).
- If heartbeats stop for `lease_ttl` (default 120 s), the broker checks NVML. If no process owned by the lease holder is on the leased GPUs, the lease becomes `EXPIRED` and the GPUs are freed. If processes remain, the lease becomes `ORPHANED`: the GPUs stay reserved and the event is audited. If NVML cannot answer, the lease is kept as `ORPHANED`. This prevents a crashed supervisor from causing a double booking. An orphan is released once its processes exit.
- A restarted supervisor reclaims its leases by lease ID during recovery. A reclaimed (or heartbeating) `ORPHANED` lease returns to `ACTIVE`. Reclaiming a lease that already expired re-grants its GPUs under a new lease ID if they are still free; otherwise the supervisor is told the lease was lost and the conflict is audited.
- While the broker is unreachable, the supervisor keeps GPU jobs `QUEUED`, holds lease releases, and still runs CPU-only jobs. On every (re)connect it sends the held releases, reclaims its leases, and re-requests its queued jobs in order. Requests are idempotent per job.
- A restarted broker restores leases and the queue from `broker.db`. Leases from a previous boot expire at once. Every other held lease gets a fresh heartbeat, giving its supervisor one `lease_ttl` to reconnect before the expiry rules apply. Held GPUs stay held throughout, so free GPUs can still be granted safely.

### 5.8 Policing

At the monitoring interval (`[monitoring] interval` in `broker.toml`), the broker lists compute processes on every GPU through NVML and maps each PID to its owning user through `/proc`. Each unleased process is recorded once, and `gpu-run gpus` shows it on its GPU. Processes whose owner cannot be found are skipped, and an NVML failure skips the pass without affecting any job or lease.

| Condition                                              | Default action                                                    |
| ------------------------------------------------------ | ----------------------------------------------------------------- |
| Process on a GPU its owner has no lease on             | `UNLEASED_GPU_USE` event, admin alert, shown in `gpu-run gpus`    |
| Holder's processes on one GPU above `max_gpu_memory`   | `POLICY_VIOLATION` event (once per lease and GPU); `warn`, or `kill` (the owner's supervisor stops the job, which ends `FAILED`) |
| Job exceeds its wall-clock limit (enforced by the supervisor) | `JOB_TIMED_OUT` event; graceful stop, job ends `FAILED`    |

In cooperative mode, the broker cannot signal other users' processes. To kill, it instructs the owning supervisor over the lease connection. If that supervisor is unreachable, the broker alerts the admin instead.

### 5.9 Monitoring

Each supervisor samples its own jobs' process trees (CPU, RSS). The broker samples per-device GPU utilization, memory, temperature, and power, plus per-process GPU memory. `gpu-run metrics` combines both.

GPU-to-job attribution goes through the lease: device metrics on leased GPUs are attributed to the leaseholder's job, and because leases are exclusive, `gpu-run metrics` presents them as whole-GPU readings. Only the job's owner or an admin may read a job's GPU metrics. Retention is bounded on both sides (`monitor.retention_days` in the user config, `[monitoring] retention` in `broker.toml`), pruned at startup and hourly. A failed sample is skipped and never affects a job or a lease.

### 5.10 Events and notifications

Events are immutable facts with a stable deduplication key. Each daemon stores its own events.

Supervisor events (sent to the job's owner):

- `JOB_QUEUED`, `JOB_STARTED`, `JOB_SUCCEEDED`, `JOB_FAILED`, `JOB_CANCELLED`, `JOB_LOST`, `JOB_TIMED_OUT`, `JOB_PREEMPTED`, `LIMITS_NOT_ENFORCED`
- `NOTIFICATION_FAILED`

Broker events (audit trail and admin alerts):

- `LEASE_GRANTED`, `LEASE_RELEASED`, `LEASE_EXPIRED`, `LEASE_ORPHANED`, `LEASE_RECLAIMED`, `LEASE_CONFLICT`
- `REQUEST_DENIED` (with the blocking rule)
- `UNLEASED_GPU_USE`, `POLICY_VIOLATION`, `GPU_HEALTH_WARNING`
- `ADMIN_ACTION` (every `admin` command, with the caller), `POLICY_RELOADED`, `POLICY_REJECTED`

Every event type is declared in one catalog (`events/models.py`) with the daemon that emits it and the payload fields it must carry. Each event is validated and redacted as it is written.

State changes and notification requests are committed in the same SQLite transaction. A worker drains the outbox with exponential backoff and jitter (or the provider's `retry_after`, if longer), a maximum attempt count, provider timeouts, at most one delivery per provider and event (a unique index), and redacted error recording. Permanent errors (a wrong token or chat) end a delivery at once. A delivery that fails for good records `NOTIFICATION_FAILED`, which is never itself notified. A delivery interrupted mid-send by a crash is retried after a restart, so that one message may arrive twice. A notification failure never changes job or lease state.

Users configure their own Telegram chat for their job events. `JOB_STARTED` is sent only when the job had to wait for its GPUs. The admin configures a chat for broker alerts in `broker.toml`'s `[notifications]` section (default events: `UNLEASED_GPU_USE`, `LEASE_ORPHANED`, `LEASE_CONFLICT`, `POLICY_VIOLATION`, `POLICY_REJECTED`, `GPU_HEALTH_WARNING`). Messages are plain text.

## 6. Access control and policy

### 6.1 Identity

- The broker socket `/run/gpu-run/broker.sock` is owned by `gpu-run:gpu-users`, mode `0660`. Only `gpu-users` members can connect. The broker also checks membership itself, at connect and on every request, using the groups named in the policy's `[access]` section (`users_group`, default `gpu-users`; `admins_group`, default `gpu-admins`).
- Without a policy file, the broker applies no limits and relies on the socket's permissions alone. It logs a warning saying so.
- The broker reads the caller's UID from the kernel (`SO_PEERCRED` on Linux; `LOCAL_PEERCRED` on macOS, for development only). The client never asserts its own identity.
- Group membership is resolved from the system group database on **every** request, so a `usermod` takes effect without a restart.
- Admin commands require membership in `gpu-admins` (or UID 0). The broker checks this. A client-side flag is never trusted.
- Each supervisor socket is owned by its user, mode `0600`.

### 6.2 Policy file

`/etc/gpu-run/policy.toml` is owned by root, mode `0644`, and contains no secrets.

```toml
version = 1

[access]
users_group = "gpu-users"     # who may use the broker ("" relies on socket permissions only)
admins_group = "gpu-admins"   # who may run gpu-run admin commands (root always may)

[defaults]
gpus = "all"                  # GPUs any gpu-users member may lease
max_gpus = 1                  # concurrent GPUs held by one user
max_queued = 4                # pending requests per user
max_walltime = "24h"
default_walltime = "12h"
max_memory = "32G"            # CPU RAM per job (systemd scope)
max_cpus = 8                  # CPUQuota = 800%
max_gpu_memory = "none"       # GPU memory cap for one job on one GPU; "none" or a size
gpu_memory_action = "warn"    # warn | kill

[groups.nlp-lab]
gpus = [0, 1, 2, 3]
max_gpus = 2
group_max_gpus = 4            # whole group combined
max_walltime = "72h"

[groups.vision-lab]
gpus = [4, 5, 6, 7]
max_gpus = 4

[users.alice]
max_gpus = 4

[[reservations]]
group = "vision-lab"
gpus = [4, 5]
from = "2026-11-20T00:00:00Z"
until = "2026-11-27T00:00:00Z"
note = "CVPR deadline"
```

GPUs may be named by index or UUID. The broker resolves indices to UUIDs at load time and records the mapping in the audit event.

### 6.3 Resolution rules

For each field, the effective value is the first match in this order:

1. `[users.<name>]`, if the field is set there.
2. The caller's groups that set the field. If several do, the **most permissive** value wins, and `gpus` lists are **unioned**.
3. `[defaults]`.

Group-wide caps (`group_max_gpus`) apply in addition to per-user caps. A request is granted only if it satisfies every applicable cap.

`gpu-run limits` shows the caller's effective values and, for each one, which rule it came from.

### 6.4 Reload safety

- `admin reload` (or `SIGHUP`) parses and validates the new file with the same Pydantic models as `admin policy check`, and also rejects a file naming GPUs the host does not have. `admin policy check` runs offline and cannot check GPU names.
- An invalid file is rejected with `POLICY_REJECTED`, and the previous policy stays in force. A typo must never lock the lab out.
- A valid file is applied atomically and recorded with its SHA-256 hash and the caller.
- A policy change never kills running jobs. Queued requests that become unsatisfiable fail with `REQUEST_DENIED` and the blocking rule. The owner's supervisor is told at once (`lease.denied`), or when it next reconnects, and fails the job with `request_denied`.

## 7. Job lifecycle

```
SUBMITTED ──► QUEUED ──► STARTING ──► RUNNING ──► SUCCEEDED
    │           │           │            ├──────► FAILED
    │           │           │            ├──────► CANCELLED
    │           │           │            └──────► LOST
    │           │           ├──────────► FAILED
    │           │           ├──────────► CANCELLED
    │           │           └──────────► LOST
    │           ├──────────────────────► FAILED     (request denied after a policy change)
    │           ├──────────────────────► CANCELLED
    │           └──────────────────────► LOST
    ├──────────────────────────────────► CANCELLED
    └──────────────────────────────────► LOST
```

CPU-only jobs go from `SUBMITTED` directly to `STARTING`.

Terminal states are `SUCCEEDED`, `FAILED`, `CANCELLED`, and `LOST`. The rules:

- Every transition is validated and recorded once.
- `exit_code = 0` produces `SUCCEEDED` unless the job was cancelled.
- A non-zero exit code, a spawn error, a wall-clock timeout, or a `kill` policy violation produces `FAILED`, with a structured reason.
- A user stop, admin kill, or preemption produces `CANCELLED` after the process exits.
- `LOST` means the supervisor cannot prove the outcome after reconciliation.
- Terminal states never transition again. `retry` and `admin preempt` create a new job linked through `parent_job_id`. A preempted copy re-enters the queue behind the requests that were already waiting when it was preempted, ahead of any submitted later. (Re-queuing at its original submit time would usually hand it the same GPUs straight back.) An admin-killed job ends `CANCELLED` with `admin_kill`. That includes a queued job whose supervisor was offline: the broker refuses its re-request.

## 8. Restart and recovery

### Supervisor restart

For every non-terminal job:

1. Read its PID, process start time, boot ID, scope name, and lease ID.
2. Verify that the PID still refers to the same process, not a reused PID.
3. If the process exists, resume observation without restarting it, and reclaim its lease from the broker.
4. If a durable exit result exists, apply the terminal state and release the lease.
5. If the job was `QUEUED`, re-attach to its pending request (or resubmit it if the broker lost it).
6. Otherwise, mark the job `LOST`, emit one `JOB_LOST` event, and release the lease.

A plain child process cannot reliably report its exit code to a restarted parent. The per-job wrapper therefore persists the exit result atomically before it exits.

### Broker restart

1. Load the policy. If it is invalid, refuse to start and log why (there is no previous policy to fall back on).
2. Restore the inventory, the queue, and every non-terminal lease from `broker.db`.
3. Start a grace window of one `lease_ttl` for supervisors to reconnect and reclaim. Make no grants until the grace window closes or every lease has been reclaimed.
4. Apply the expiry and orphan rules from section 5.7 to anything left unreclaimed.

### Host reboot

A changed boot ID means every process from the previous boot is gone. Supervisors mark running jobs `LOST` unless an exit result exists. The broker expires every `ACTIVE` lease from the previous boot without waiting for the grace window.

## 9. Storage model

SQLite runs in WAL mode with foreign keys and a busy timeout. Schema migrations are versioned, and each runs only after an online backup succeeds.

### 9.1 Supervisor database (per user)

The version 1 tables `jobs`, `job_state_transitions`, `events`, `metric_samples`, and `notification_deliveries` are kept. Migration 2 adds:

| Table  | Column                        | Purpose                                         |
| ------ | ----------------------------- | ----------------------------------------------- |
| `jobs` | `gpus_requested`              | Requested GPU count                             |
| `jobs` | `gpu_ids_requested_json`      | Specific GPUs requested, if any                 |
| `jobs` | `lease_id`                    | Broker lease reference                          |
| `jobs` | `gpu_uuids_json`              | GPUs actually leased                            |
| `jobs` | `limits_json`                 | Effective limits copied from the lease          |
| `jobs` | `scope_unit`                  | systemd scope name, or null for the fallback    |
| `jobs` | `queued_at`                   | UTC timestamp                                   |
| `jobs` | `end_reason`                  | `exit`, `timeout`, `policy_violation`, `admin_kill`, `preempted`, … |

### 9.2 Broker database (system)

`/var/lib/gpu-run/broker.db`, written only by the broker.

#### `gpus`

| Column              | Purpose                          |
| ------------------- | -------------------------------- |
| `uuid`              | Primary key (NVML UUID)          |
| `index`             | NVML index at last inventory     |
| `model` / `memory_bytes` | Device description          |
| `drained`           | Excluded from new grants         |
| `drained_by` / `drained_at` | Who drained it, and when |

#### `leases`

| Column                              | Purpose                                     |
| ----------------------------------- | ------------------------------------------- |
| `id`                                | Primary key (sortable ID)                   |
| `uid` / `username`                  | Holder identity                             |
| `job_ref`                           | Supervisor job ID                           |
| `gpus_requested` / `gpu_ids_requested_json` | Request shape                       |
| `state`                             | Lease state (section 5.7)                   |
| `limits_json`                       | Effective limits at grant time              |
| `policy_hash`                       | Policy version that granted it              |
| `requested_at` / `granted_at` / `ended_at` | UTC timestamps                       |
| `walltime_deadline`                 | Absolute end of the wall-clock limit        |
| `last_heartbeat_at`                 | Liveness                                    |
| `boot_id`                           | Host boot identity                          |

#### `lease_gpus`

| Column     | Purpose                                                            |
| ---------- | ------------------------------------------------------------------ |
| `lease_id` | Lease reference                                                    |
| `gpu_uuid` | GPU reference                                                      |
| `active`   | 1 while the lease holds the GPU; a partial unique index on (`gpu_uuid`) where `active = 1` makes double booking impossible at the database level |

#### `audit_events`

The same shape as the supervisor's `events` table, plus `actor_uid` and `actor_username`.

#### `policy_versions`

`hash`, `loaded_at`, `loaded_by`, `path`, `accepted` (boolean), `error_redacted`.

#### `gpu_samples` and `notification_deliveries`

The same shapes as the supervisor's metric and outbox tables, keyed by `gpu_uuid` and audit event.

## 10. Files and directories

System (broker):

```
/etc/gpu-run/policy.toml                  root:root        0644
/etc/gpu-run/broker.toml                  root:gpu-run     0640   (paths, lease and queue timing, notification settings; secrets from env)
/var/lib/gpu-run/broker.db                gpu-run:gpu-run  0600
/run/gpu-run/broker.sock                  gpu-run:gpu-users 0660
/etc/systemd/system/gpu-broker.service
```

Per user (supervisor), using XDG directories:

```
~/.config/gpu-run/config.toml
~/.local/state/gpu-run/gpu-run.db
~/.local/state/gpu-run/supervisor.sock
~/.local/state/gpu-run/jobs/<job-id>/stdout.log
~/.local/state/gpu-run/jobs/<job-id>/stderr.log
~/.config/systemd/user/gpu-run.service
```

Per-user state directories and secret-bearing configuration are created with permissions that deny access to other users.

## 11. Configuration

Broker `/etc/gpu-run/broker.toml` (who may use what lives in the policy file instead):

```toml
[broker]
socket_path = "/run/gpu-run/broker.sock"
state_dir = "/var/lib/gpu-run"
socket_group = "gpu-users"

[scheduling]
heartbeat_interval = "10s"
lease_ttl = "120s"
reserve_after = "6h"          # starvation guard
max_queued = 4                # per user, until the policy file overrides it

[monitoring]
interval = "10s"              # GPU sampling and policing
retention = "14d"             # how long GPU samples are kept

[notifications]               # admin alerts
enabled_events = ["UNLEASED_GPU_USE", "LEASE_ORPHANED", "LEASE_CONFLICT", "POLICY_VIOLATION", "POLICY_REJECTED", "GPU_HEALTH_WARNING"]

[notifications.telegram]
enabled = true
token_env = "GPU_BROKER_TELEGRAM_BOT_TOKEN"
chat_id_env = "GPU_BROKER_TELEGRAM_CHAT_ID"
```

`GPU_BROKER_FAKE_GPUS=N` makes the broker serve N fake GPUs. It is for development and tests on hosts without NVIDIA GPUs, and the broker logs a warning when it is set.

Per-user `~/.config/gpu-run/config.toml`:

```toml
[server]
broker = "system"             # or "local": allocate in-process, for a single-user machine
broker_socket = "/run/gpu-run/broker.sock"
socket_path = "~/.local/state/gpu-run/supervisor.sock"

[monitor]
interval_seconds = 10
retention_days = 14

[logs]
max_bytes = 104857600
backup_count = 3

[notifications]
enabled_events = ["JOB_STARTED", "JOB_SUCCEEDED", "JOB_FAILED", "JOB_LOST", "JOB_TIMED_OUT", "JOB_PREEMPTED"]
max_attempts = 8
retry_base_seconds = 5        # first retry delay; doubles each attempt, with jitter

[notifications.telegram]
enabled = true
token_env = "GPU_RUN_TELEGRAM_BOT_TOKEN"
chat_id_env = "GPU_RUN_TELEGRAM_CHAT_ID"
api_url = "https://api.telegram.org"   # or a self-hosted Bot API server
```

`JOB_STARTED` notifications are sent only for jobs that waited in the queue. Users can raise their own limits only up to what the policy allows. The per-user config cannot override the policy.

Secrets are read from named environment variables. Secret values must never appear in a database, a log, a process listing, diagnostic output, or a notification.

## 12. Protocol

Both sockets use the existing versioned, newline-delimited JSON framing: 64 KiB frame limit checked before parsing, a version check on every frame, and Pydantic validation. Each direction of each socket has its own message registry, so a frame sent to the wrong peer is rejected. Frames may carry a `ref`; a reply repeats its request's `ref`, which matches replies to requests on the broker's persistent connection.

CLI → supervisor: `ping`, `submit`, `list`, `status`, `logs`, `stop`, `kill`, `retry`, `metrics`.

Supervisor → broker: `hello` (answered by `welcome` with the caller's identity and the heartbeat timing), `lease.check`, `lease.request`, `lease.cancel`, `lease.heartbeat`, `lease.reclaim`, `lease.release`, `job.limits` (limits for a CPU-only job). One supervisor connection per user.

Broker → supervisor (replies, or pushed on the persistent connection): `lease.queued`, `lease.granted`, `lease.reclaimed`, `lease.lost`, `lease.denied`, `queue.positions`, `job.stop` (with a reason: `admin_kill`, `preempted`, `policy_violation`), `error`. A `lease.request` for a preempted job's copy names the job it replaces (`preempted_from`), which sets its place in the queue.

CLI → broker: `gpus`, `queue`, `limits`, `metrics` (a job's GPU samples), and `admin.*` (status, reload, drain, undrain, kill, preempt, audit). `admin policy check` is offline and never contacts the broker.

## 13. Technology choices

| Concern            | Choice                                                         |
| ------------------ | -------------------------------------------------------------- |
| Language           | Python 3.11+ for the CLI, supervisor, and broker               |
| CLI                | Typer                                                          |
| Local protocol     | Versioned JSON messages over Unix-domain sockets               |
| Database           | SQLite through the standard `sqlite3` module                   |
| GPU monitoring     | NVML through `nvidia-ml-py`, behind an adapter with a fake for tests |
| Host monitoring    | `psutil`                                                       |
| Resource limits    | Transient systemd user scopes (cgroup v2)                      |
| Configuration      | TOML through `tomllib`; Pydantic validation                    |
| Telegram client    | `httpx` against the Bot API                                    |
| Testing            | pytest                                                         |
| Packaging          | `pyproject.toml`; `pipx` install plus systemd unit files       |

Every component is control-plane work: allocating leases, starting and stopping processes, and sampling at intervals. No component touches a job's data path. Python's speed is therefore not a constraint. CLI startup was measured at about 100 ms warm. The language-agnostic socket protocol leaves room to rewrite the CLI or the broker separately later, if distribution or memory ever justifies it.

Avoiding an ORM keeps transactions, migrations, and the outbox visible.

## 14. Source layout

```
src/gpu_run/
├── cli.py                 # user and admin commands
├── config.py
├── protocol.py
├── lifecycle.py
├── processes.py           # spawn, systemd scope, signal escalation
├── wrapper.py
├── supervisor.py
├── recovery.py
├── broker/
│   ├── server.py          # socket server, connection registry, push messages
│   ├── identity.py        # peer credentials, group resolution
│   ├── policy.py          # policy models, resolution, reload
│   ├── scheduler.py       # queue, first-fit, starvation guard, reservations
│   ├── leases.py          # lease state machine, heartbeats, expiry
│   ├── policing.py        # unleased use, GPU memory limits
│   └── storage.py         # broker schema and repositories
├── monitoring/
│   ├── gpu.py             # NVML adapter + fake
│   └── system.py
├── events/
│   ├── models.py
│   └── rules.py
├── notifications/
│   ├── base.py
│   ├── outbox.py
│   └── telegram.py
└── storage/
    ├── database.py
    ├── migrations.py
    └── repositories.py
packaging/
├── systemd/gpu-broker.service
├── systemd/gpu-run.service       # user unit
└── policy.example.toml
```

## 15. Delivery plan

### Milestone 1: per-user durable execution

Supervisor, socket, `submit`/`list`/`status`/`logs`/`stop`/`kill`/`retry`, wrapper, recovery, log rotation, the `QUEUED` state, and schema migration 2. GPU jobs can run against a stub broker that grants immediately.

Exit criteria: jobs survive disconnection; `stop` kills the whole tree; a restart neither duplicates nor forgets jobs; every job reaches exactly one terminal state.

### Milestone 2: broker and leases

Broker daemon, peer-credential identity, GPU inventory, lease state machine, queue with first-fit and the starvation guard, heartbeats, expiry and orphan handling, broker recovery, supervisor integration, and `gpu-run gpus` / `gpu-run queue`.

Exit criteria: no GPU ever has two active leases; a crashed supervisor's GPUs are never double-booked; queued jobs start automatically when GPUs free up.

### Milestone 3: policy, access control, and admin

Policy file models and resolution, group-based limits, reservations, reload safety, `gpu-run limits`, all `admin` commands, and the audit trail.

Exit criteria: a non-member cannot connect; a non-admin cannot run admin commands; an invalid policy never replaces a valid one; every admin action is audited with its actor.

### Milestone 4: resource limits and policing

Wall-clock enforcement, systemd scopes with CPU/RAM/task limits and fallback, NVML policing of unleased use and GPU memory, and `metrics`.

Exit criteria: a job over its RAM limit is killed by the kernel; a job past its wall-clock limit ends `FAILED` with `timeout`; unleased GPU use is reported within two monitoring intervals.

### Milestone 5: notifications

Event records and deduplication, transactional outbox, Telegram for users (start-after-queue, terminal states) and for the admin (unleased use, orphaned leases, policy rejections).

Exit criteria: a terminal transition produces one event and at most one successful delivery; a temporary network failure is retried without changing job or lease state.

### Milestone 6: lab deployment

`admin setup`, unit files, `service install/start`, `doctor` for both users and admins (cgroup delegation, socket permissions, group membership, NVML, policy validity, provider connectivity), and operator documentation.

Exit criteria: a fresh Ubuntu GPU server goes from nothing to a working lab install by following the docs; upgrades keep all state; uninstall keeps user data.

### Milestone 7 (optional): strict enforcement

`enforcement = "strict"` in the policy. The broker runs as root and restricts each job's cgroup device access to its leased GPUs, and it can kill violating processes directly. Design to be finalized after milestone 6, based on real usage.

### Deferred

Email notifications, suspected-OOM and stall heuristics, fractional GPU sharing, priority preemption and fair-share, APT/Homebrew packaging, webhooks, multi-host operation, and a web dashboard.

## 16. Testing strategy

- **Unit:** lifecycle and lease state machines; policy resolution (user > group > defaults, permissive merge, unions, group caps); scheduler decisions (first-fit, starvation guard, reservation lead time, drained GPUs); event deduplication; retry scheduling; redaction; command parsing without shell interpolation.
- **Integration:** real sockets with two simulated users (peer credentials injected through a test seam); a supervisor crash mid-lease leading to orphan detection; a broker restart with live leases; heartbeat expiry; policy reload, both valid and invalid; scope limits on Linux CI; PID reuse; log rotation; mocked NVML (including an unleased process); Telegram timeout and retry.
- **Property tests:** under random sequences of request/grant/release/expire/crash operations, a GPU never has two active leases and the queue never loses a request.
- **Fault injection:** a daemon killed between a state change and notification; database locked or disk full; NVML unavailable; abrupt loss of the monitored process.

The fake NVML adapter and the injectable identity seam let the full suite run on macOS. Tests that need systemd scopes are marked and run on Linux CI.

## 17. Operational and security requirements

- Listen only on Unix-domain sockets; never open a TCP listener.
- Derive identity only from kernel peer credentials, and authorize admin commands on the server side.
- The broker never executes user-supplied code or paths.
- Enforce restrictive file and socket permissions (section 10).
- Execute argument vectors directly unless the user selects `--shell`.
- Redact secrets before persistence or logging. Both daemons silence `httpx`'s per-request logging (Telegram request URLs contain the bot token) and pass every log record, tracebacks included, through a filter that redacts their configured secrets.
- Apply request-size, log-line-size, and per-user queue-length limits, so no single user can exhaust the broker.
- Bound log, metric, and audit growth.
- Store timestamps in UTC and render them in the user's local time zone.
- Back up SQLite with its online backup mechanism, never by copying a live database file.

## 18. Definition of done for version 1

On a lab server set up by an admin following the docs:

1. Users in `gpu-users` can submit GPU jobs; users outside it cannot.
2. Jobs queue when GPUs are busy and start automatically, and the user is notified.
3. No GPU is ever leased to two jobs at once, including across supervisor and broker crashes.
4. The admin can limit GPUs, wall-clock time, CPU, and RAM per user and per group, and reserve GPUs for a group.
5. An invalid policy edit never disrupts the running system.
6. `gpu-run gpus` shows every GPU's holder, utilization, and any unleased use.
7. Jobs survive SSH disconnection; their state and logs can be inspected later; `stop` kills the whole process tree.
8. Every admin action and policy change appears in the audit trail with its actor.
9. Notifications are deduplicated and survive temporary network failure.
10. Upgrades preserve the policy, configuration, databases, and logs; uninstall leaves user data intact.
