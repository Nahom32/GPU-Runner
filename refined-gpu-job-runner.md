# GPU Job Runner

## 1. Summary

GPU Job Runner is a single-host, per-user job supervisor for long-running machine-learning workloads on a private NVIDIA GPU server.

It provides:

- a command-line interface for starting and controlling jobs;
- durable job, event, and resource records in SQLite;
- captured and rotated standard-output and standard-error logs;
- GPU and host monitoring;
- notifications for terminal states and selected failures; and
- recovery after the CLI, supervisor, or host restarts.

The server initiates all notification traffic through outbound connections. No public inbound port, hosted control plane, or web dashboard is required.

This project is intentionally a **single-server job supervisor**, not a cluster scheduler or full experiment-tracking platform.

## 2. Product decisions

The first release makes the following decisions explicit:

| Area              | Decision                                                          |
| ----------------- | ----------------------------------------------------------------- |
| Runtime topology  | One host, one OS user, one local supervisor process               |
| Control path      | CLI communicates with the supervisor through a Unix-domain socket |
| Process model     | Each job runs in its own process group                            |
| Storage           | SQLite in WAL mode, written only by the supervisor                |
| Logs              | Append-only files with size-based rotation                        |
| GPU support       | NVIDIA GPUs through NVML; CPU-only jobs remain valid              |
| Notifications     | Telegram first; SMTP email second                                 |
| Configuration     | TOML file plus environment variables for secrets                  |
| Remote access     | SSH for commands; outbound HTTPS/SMTP for notifications           |
| Distribution      | Signed APT repository and versioned Homebrew tap                  |
| Supported runtime | Debian/Ubuntu and Homebrew on Linux; macOS is CPU-only            |

The supervisor is the source of truth. The CLI is a thin client and does not need to remain open after starting a job.

## 3. Goals and non-goals

### Goals

- Reliably start, observe, stop, and recover long-running jobs.
- Preserve logs and final status after an SSH session disconnects.
- Record resource usage without requiring changes to training code.
- Emit durable, deduplicated events.
- Deliver useful notifications with retries and visible delivery failures.
- Install, upgrade, and uninstall cleanly through APT or Homebrew.
- Remain easy to operate on one private server.

### Non-goals for version 1

- Multi-host scheduling or remote command execution.
- Queueing, priorities, quotas, or automatic GPU placement.
- Containers, Kubernetes, Slurm, or cloud provisioning.
- A web dashboard or public API.
- Framework-specific metric tracking.
- Automatic checkpoint discovery.
- Perfect diagnosis of CUDA out-of-memory errors or application stalls.

## 4. User experience

Use `--` to separate runner options from the program and its arguments:

```bash
gpu-run submit --name wiki-train --gpu 0 -- python train.py --epochs 100
```

Example response:

```
Submitted job 01J9Q7A6Q6K4M7YFM2P0CXH1TP (wiki-train)
State: RUNNING
Logs: ~/.local/state/gpu-run/jobs/01J9Q7A6Q6K4M7YFM2P0CXH1TP/
```

Common commands:

```bash
gpu-run list
gpu-run status 01J9Q7A6Q6K4M7YFM2P0CXH1TP
gpu-run logs --follow 01J9Q7A6Q6K4M7YFM2P0CXH1TP
gpu-run metrics 01J9Q7A6Q6K4M7YFM2P0CXH1TP
gpu-run stop --grace-period 30 01J9Q7A6Q6K4M7YFM2P0CXH1TP
gpu-run kill 01J9Q7A6Q6K4M7YFM2P0CXH1TP
gpu-run retry 01J9Q7A6Q6K4M7YFM2P0CXH1TP
gpu-run doctor
```

`logs --follow` replaces the ambiguous idea of attaching to a job. Interactive TTY jobs are outside the version 1 scope.

### 4.1 Install with APT

The project publishes a signed APT repository. Setup documentation must instruct users to verify the repository signing-key fingerprint before trusting it.

```bash
curl -fsSLo /tmp/gpu-run-archive-keyring.gpg \
  https://packages.example.com/gpu-run-archive-keyring.gpg
sudo install -m 0644 /tmp/gpu-run-archive-keyring.gpg \
  /usr/share/keyrings/gpu-run-archive-keyring.gpg

echo "deb [signed-by=/usr/share/keyrings/gpu-run-archive-keyring.gpg] https://packages.example.com/apt stable main" \
  | sudo tee /etc/apt/sources.list.d/gpu-run.list >/dev/null

sudo apt update
sudo apt install gpu-run
```

The released project must replace `packages.example.com` with its real package host and publish the expected key fingerprint on a separately controlled HTTPS page.

### 4.2 Install with Homebrew

Version 1 ships through a project-owned tap:

```bash
brew tap OWNER/tap
brew install gpu-run
```

Admission to `homebrew-core` is a later distribution goal and is not required for version 1.

### 4.3 Start the per-user service

Package installation does not silently start a daemon for whichever user invoked `sudo`. After either installation method, each user explicitly installs and starts their service:

```bash
gpu-run service install
gpu-run service start
gpu-run doctor
```

On Linux, these commands manage a systemd user unit. On macOS, they manage a LaunchAgent. The Homebrew formula may additionally expose:

```bash
brew services start gpu-run
```

APT and Homebrew upgrades must preserve configuration, state, job logs, and the SQLite database. Uninstalling the package must stop installed service definitions but must not delete user data. Data removal requires a separate explicit command.

### 4.4 Distribution and release engineering

Every tagged release produces immutable artifacts from the same source commit:

- `.deb` packages for supported Debian and Ubuntu architectures;
- platform archives consumed by the Homebrew formula;
- SHA-256 checksum files;
- a software bill of materials;
- release notes and database-migration notes; and
- signatures or attestations for published artifacts.

The preferred package payload is a self-contained executable so the project does not depend on the host’s Python environment. The APT package also includes shell completions, documentation, and the service template. The Homebrew formula installs the same versioned executable and defines a service stanza.

Initial platform support:

| Package target               | Support level                                           |
| ---------------------------- | ------------------------------------------------------- |
| Debian/Ubuntu `amd64`        | Required; full NVIDIA GPU functionality                 |
| Debian/Ubuntu `arm64`        | Optional until CI and hardware validation exist         |
| Homebrew Linux `x86_64`      | Required; full GPU functionality when NVML is available |
| Homebrew macOS Apple silicon | Supported for CPU-only jobs and development             |
| Homebrew macOS Intel         | Best effort                                             |

Homebrew availability must not imply NVIDIA GPU support on macOS. `gpu-run doctor` reports this limitation clearly, and missing NVML remains a non-fatal capability check.

#### APT repository requirements

The APT repository must:

- publish signed `InRelease` metadata;
- use a dedicated offline-controlled signing key;
- provide a documented key-rotation procedure;
- retain at least the current and previous stable package versions;
- avoid deprecated `apt-key` instructions;
- declare supported architectures and minimum distributions; and
- validate install, upgrade, rollback, and uninstall behavior in clean containers.

Package scripts must be non-interactive and idempotent. They must never delete user state or start a per-user supervisor from a root maintainer script.

#### Homebrew tap requirements

The project-owned tap contains a versioned `Formula/gpu-run.rb` with:

- immutable release URLs;
- SHA-256 checksums;
- platform and architecture selection;
- a service stanza;
- shell completions; and
- a formula test that runs `gpu-run --version` and a temporary-state smoke test.

Release automation updates the formula only after its referenced artifacts have been published and verified. The formula must not install from a mutable branch.

#### Versioning and upgrades

The project uses semantic versioning. Database migrations run automatically on supervisor startup only after a backup succeeds. A package downgrade is refused when the installed binary cannot read the current schema; documented rollback restores the matching database backup.

The CLI and supervisor perform a protocol-version handshake. During a package upgrade, they must either communicate safely or return a clear restart-required error.

#### Release pipeline

A release is published only after the pipeline:

1. builds artifacts in clean, pinned environments;
2. runs unit, integration, packaging, and migration tests;
3. generates checksums and the software bill of materials;
4. signs or attests the artifacts;
5. publishes immutable release archives;
6. publishes and signs the APT repository metadata;
7. updates and tests the Homebrew formula; and
8. performs fresh-install and upgrade smoke tests from both channels.

Publishing uses short-lived, least-privilege CI credentials. A failed channel publication must be visible and retryable without rebuilding different bytes for the same version.

## 5. Architecture

```
CLI
 │
 │ Unix-domain socket
 ▼
Supervisor ──► Process group ──► Training process and children
 │                    │
 ├──► SQLite          ├──► stdout.log
 ├──► NVML sampler    └──► stderr.log
 ├──► Event rules
 └──► Notification outbox ──► Telegram / SMTP
```

### 5.1 CLI

The CLI validates input, sends a local request to the supervisor, and formats the response. It never writes directly to SQLite.

If the supervisor is unavailable, the CLI returns an actionable error and points to `gpu-run doctor`. Installation provides a user-service template for systemd on Linux and launchd on macOS. A foreground supervisor command remains available for development and unsupported init systems:

```bash
gpu-run supervisor
```

### 5.2 Supervisor

The supervisor owns all mutable state and is responsible for:

- allocating sortable, collision-resistant job IDs;
- spawning jobs without invoking a shell by default;
- assigning each job a process group;
- capturing logs;
- persisting state transitions transactionally;
- sampling resources;
- reconciling jobs after restart;
- applying event rules; and
- draining the notification outbox.

Only an explicit `--shell` option may invoke a shell. The stored command must record whether shell execution was used.

### 5.3 Job process

The supervisor starts the submitted executable with:

- an explicit argument vector;
- the requested working directory;
- a merged environment derived from an allowlisted configuration;
- separate standard-output and standard-error files; and
- a new process group.

`stop` sends `SIGTERM` to the process group, waits for the grace period, and then sends `SIGKILL` if needed. The resulting terminal state distinguishes user cancellation from application failure.

### 5.4 Monitoring

The sampler records host and device observations at a configurable interval. It gathers:

- process-tree CPU and resident memory;
- host memory and disk availability;
- per-device GPU utilization, memory use, temperature, and power; and
- NVML compute-process information when available.

GPU-to-job attribution is best effort. Child processes, containers, Multi-Instance GPU, and rapidly exiting processes can make attribution incomplete. Raw device metrics must not be presented as exact per-job usage unless a matching process ID is observed.

Metrics retention is bounded. Version 1 keeps high-resolution samples for a configured number of days and may downsample or delete older samples.

### 5.5 Event rules

Events are immutable facts derived from state transitions or observations. Each event has a stable deduplication key.

Initial event types:

- `JOB_STARTED`
- `JOB_SUCCEEDED`
- `JOB_FAILED`
- `JOB_CANCELLED`
- `JOB_LOST`
- `CUDA_OOM_SUSPECTED`
- `JOB_STALL_SUSPECTED`
- `GPU_HEALTH_WARNING`
- `NOTIFICATION_FAILED`

Events containing `SUSPECTED` are heuristics, not definitive diagnoses.

CUDA out-of-memory detection initially combines non-zero exit status with configurable stderr patterns. Stall detection requires both low activity and no log growth for a configured duration. Both rules support a cooldown and can be disabled per job.

### 5.6 Notification outbox

State changes and notification requests are committed in the same SQLite transaction. A worker delivers pending messages from the outbox.

Delivery behavior:

- exponential backoff with jitter;
- a configurable maximum attempt count;
- provider timeouts;
- no duplicate delivery for a single provider and event;
- redacted error recording; and
- manual retry through the CLI.

Notification failure never changes the job’s state.

## 6. Job lifecycle

```
SUBMITTED ──► STARTING ──► RUNNING ──► SUCCEEDED
    │             │           ├──────► FAILED
    │             │           ├──────► CANCELLED
    │             │           └──────► LOST
    │             └──────────► FAILED
    └────────────────────────► CANCELLED
```

Terminal states are `SUCCEEDED`, `FAILED`, `CANCELLED`, and `LOST`.

State-transition rules:

- Every transition is validated and recorded once.
- `exit_code = 0` produces `SUCCEEDED` unless the job was cancelled.
- A non-zero exit code or spawn error produces `FAILED`.
- A user stop or kill request produces `CANCELLED` after the process exits.
- `LOST` means the supervisor cannot prove the process outcome after reconciliation.
- Terminal states never transition back to running states; `retry` creates a new job linked to the original.

## 7. Restart and recovery

On startup, the supervisor reconciles every non-terminal job:

1. Read its PID, process start time, and host boot ID.
2. Verify that the PID still refers to the same process, not a reused PID.
3. If the process exists, resume observation without restarting it.
4. If a durable exit result exists, apply the corresponding terminal state.
5. Otherwise, mark the job `LOST` and emit one `JOB_LOST` event.

The implementation must document one limitation: a plain child process cannot reliably report its exit code to a restarted parent. A small per-job wrapper may therefore persist the exit result atomically before it exits.

## 8. Storage model

SQLite runs in WAL mode with foreign keys enabled and a busy timeout. Schema migrations are versioned.

### `jobs`

| Column                                        | Purpose                                  |
| --------------------------------------------- | ---------------------------------------- |
| `id`                                          | Primary key                              |
| `name`                                        | User-facing name                         |
| `argv_json`                                   | Exact argument vector                    |
| `uses_shell`                                  | Whether shell execution was requested    |
| `state`                                       | Current lifecycle state                  |
| `cwd`                                         | Working directory                        |
| `env_redacted_json`                           | Non-secret environment metadata          |
| `pid` / `process_started_at`                  | Process identity used for reconciliation |
| `boot_id`                                     | Host boot identity                       |
| `submitted_at` / `started_at` / `finished_at` | UTC timestamps                           |
| `exit_code` / `term_signal`                   | Exit result                              |
| `parent_job_id`                               | Source job when retried                  |
| `stdout_path` / `stderr_path`                 | Log locations                            |

### `job_state_transitions`

| Column                    | Purpose                     |
| ------------------------- | --------------------------- |
| `id`                      | Primary key                 |
| `job_id`                  | Job reference               |
| `from_state` / `to_state` | Validated transition        |
| `occurred_at`             | UTC timestamp               |
| `reason_json`             | Structured, redacted reason |

### `events`

| Column         | Purpose                                  |
| -------------- | ---------------------------------------- |
| `id`           | Primary key                              |
| `job_id`       | Optional job reference                   |
| `event_type`   | Stable event name                        |
| `occurred_at`  | UTC timestamp                            |
| `payload_json` | Versioned structured payload             |
| `dedupe_key`   | Unique key preventing duplicate emission |

### `metric_samples`

| Column                                  | Purpose                        |
| --------------------------------------- | ------------------------------ |
| `job_id` / `device_id`                  | Job and optional GPU reference |
| `sampled_at`                            | UTC timestamp                  |
| `cpu_percent` / `rss_bytes`             | Process-tree metrics           |
| `gpu_util_percent` / `gpu_memory_bytes` | GPU metrics                    |
| `temperature_c` / `power_watts`         | Device metrics                 |
| `attribution`                           | `job`, `device`, or `unknown`  |

### `notification_deliveries`

| Column                              | Purpose                                 |
| ----------------------------------- | --------------------------------------- |
| `id`                                | Primary key                             |
| `event_id` / `provider`             | Unique delivery target                  |
| `state`                             | `PENDING`, `SENDING`, `SENT`, or `DEAD` |
| `attempt_count` / `next_attempt_at` | Retry control                           |
| `last_error_redacted`               | Safe diagnostic message                 |
| `sent_at`                           | Successful delivery time                |

## 9. Files and directories

Use platform-appropriate XDG directories:

```
~/.config/gpu-run/config.toml
~/.local/state/gpu-run/gpu-run.db
~/.local/state/gpu-run/jobs/<job-id>/stdout.log
~/.local/state/gpu-run/jobs/<job-id>/stderr.log
~/.cache/gpu-run/
```

State directories and secret-bearing configuration must be created with permissions that deny access to other users.

## 10. Configuration

Example `~/.config/gpu-run/config.toml`:

```toml
[server]
name = "gpu-server-01"
socket_path = "~/.local/state/gpu-run/supervisor.sock"

[monitor]
interval_seconds = 10
retention_days = 14
stall_timeout_seconds = 900
stall_max_cpu_percent = 1.0
require_no_log_growth = true

[logs]
max_bytes = 104857600
backup_count = 3

[notifications]
enabled_events = ["JOB_SUCCEEDED", "JOB_FAILED", "JOB_LOST", "CUDA_OOM_SUSPECTED"]
max_attempts = 8

[notifications.telegram]
enabled = true
token_env = "GPU_RUN_TELEGRAM_BOT_TOKEN"
chat_id_env = "GPU_RUN_TELEGRAM_CHAT_ID"

[notifications.email]
enabled = false
host = "smtp.example.com"
port = 587
username_env = "GPU_RUN_SMTP_USERNAME"
password_env = "GPU_RUN_SMTP_PASSWORD"
from_address = "gpu-run@example.com"
to_addresses = ["user@example.com"]
starttls = true
```

Secrets are read from named environment variables or a future secret-provider interface. Secret values must never appear in the database, logs, process listings, diagnostic output, or notifications.

## 11. Technology choices

| Concern                     | Choice                                                    |
| --------------------------- | --------------------------------------------------------- |
| Language                    | Python 3.11+                                              |
| CLI                         | Typer                                                     |
| Local protocol              | Versioned JSON messages over a Unix-domain socket         |
| Database                    | SQLite using the standard `sqlite3` module initially      |
| GPU monitoring              | NVIDIA Management Library through `nvidia-ml-py`          |
| Host monitoring             | `psutil`                                                  |
| Configuration               | TOML through `tomllib`                                    |
| Validation                  | Pydantic at external boundaries only                      |
| Telegram client             | `httpx` against the Bot API                               |
| Email                       | Standard-library SMTP client                              |
| Testing                     | pytest                                                    |
| Application packaging       | `pyproject.toml` plus a self-contained executable builder |
| Linux distribution          | Debian package and signed APT repository                  |
| Cross-platform distribution | Project-owned Homebrew tap                                |

Avoiding an ORM in version 1 keeps transactions, migrations, and the outbox behavior visible. SQLAlchemy can be introduced later if the data model becomes complex enough to justify it.

## 12. Proposed source layout

```
gpu-run/
├── README.md
├── LICENSE
├── pyproject.toml
├── src/gpu_run/
│   ├── __init__.py
│   ├── cli.py
│   ├── config.py
│   ├── protocol.py
│   ├── supervisor.py
│   ├── processes.py
│   ├── lifecycle.py
│   ├── recovery.py
│   ├── monitoring/
│   │   ├── gpu.py
│   │   └── system.py
│   ├── events/
│   │   ├── models.py
│   │   └── rules.py
│   ├── notifications/
│   │   ├── base.py
│   │   ├── outbox.py
│   │   ├── telegram.py
│   │   └── email.py
│   └── storage/
│       ├── database.py
│       ├── migrations.py
│       └── repositories.py
├── tests/
│   ├── integration/
│   ├── packaging/
│   └── unit/
├── packaging/
│   ├── apt/
│   ├── homebrew/Formula/gpu-run.rb
│   ├── systemd/gpu-run.service
│   └── launchd/com.example.gpu-run.plist
├── release/
│   ├── checksums/
│   └── sbom/
└── docs/
    ├── operations.md
    ├── configuration.md
    └── event-payloads.md
```

Prefer grouping by a small number of actual boundaries over creating one file for every anticipated abstraction.

## 13. Delivery plan

### Milestone 1: durable execution

- Supervisor and Unix-domain socket.
- Submit, list, status, logs, stop, and kill commands.
- Process groups and signal escalation.
- SQLite jobs and transition history.
- Per-job wrapper and restart reconciliation.
- Log rotation.

Exit criteria:

- A submitted job survives CLI and SSH disconnection.
- Stopping a job terminates its child processes.
- Restarting the supervisor neither duplicates nor silently forgets a running job.
- Every job reaches exactly one terminal state.

### Milestone 2: events and Telegram

- Immutable event records and deduplication.
- Transactional notification outbox.
- Telegram provider, timeout, retry, and dead-letter behavior.
- Redaction tests.

Exit criteria:

- A terminal transition produces one event and at most one successful Telegram delivery.
- Temporary network failure is retried without changing job state.

### Milestone 3: resource monitoring

- NVML and host samplers.
- Explicit attribution labels.
- Retention cleanup.
- Metrics CLI.

Exit criteria:

- Missing NVML degrades gracefully and does not prevent CPU-only jobs.
- Sampling failure does not terminate a job.
- Stored samples remain within the configured retention bound.

### Milestone 4: diagnostics and email

- SMTP provider.
- Suspected OOM and stall rules with cooldowns.
- `doctor` checks for configuration, permissions, NVML, database health, socket access, and provider connectivity.

Exit criteria:

- Heuristic alerts are labeled as suspected conditions.
- Provider credentials are redacted from all diagnostic paths.

### Milestone 5: APT and Homebrew distribution

- Reproducible self-contained release artifacts.
- Signed APT repository and key-rotation documentation.
- Project-owned Homebrew tap and service stanza.
- Per-user systemd and launchd service installation.
- Checksums, software bill of materials, release notes, and migration notes.
- Automated fresh-install, upgrade, downgrade-guard, and uninstall tests.

Exit criteria:

- A new supported host can install with the documented APT or Homebrew commands.
- Both channels report the same version and install artifacts from the same source commit.
- An upgrade preserves configuration, database contents, and logs.
- An uninstall leaves user data intact and explains how to remove it explicitly.
- Package and repository verification fails closed when artifacts are modified.

## 14. Testing strategy

### Unit tests

- state-transition validation;
- event deduplication;
- stall and OOM rules;
- retry scheduling;
- configuration and secret redaction; and
- command parsing without shell interpolation.

### Integration tests

- successful, failing, signalled, and cancelled processes;
- descendant-process termination;
- supervisor restart during a running job;
- PID reuse protection;
- SQLite migration and concurrent CLI reads;
- log rotation;
- mocked NVML failures; and
- Telegram and SMTP timeout/retry behavior.

### Packaging tests

- fresh APT and Homebrew installation;
- version parity between both channels;
- user-service install, start, stop, and restart;
- upgrade with database migration and state preservation;
- downgrade rejection for incompatible schemas;
- non-interactive package scripts;
- uninstall without user-data deletion; and
- checksum, repository-signature, and formula validation.

### Fault-injection tests

- host or supervisor termination between a state change and notification delivery;
- database locked or disk full;
- malformed provider responses;
- unavailable DNS/network; and
- abrupt loss of the monitored process.

## 15. Operational and security requirements

- Bind only to a user-owned Unix-domain socket; do not open a TCP listener.
- Enforce restrictive file and socket permissions.
- Execute argument vectors directly unless the user explicitly selects `-shell`.
- Redact values identified as secrets before persistence or logging.
- Apply request-size and log-line-size limits.
- Rotate logs and bound metrics retention to prevent unbounded disk growth.
- Store timestamps in UTC and render them in the user’s local timezone.
- Pin supported dependency ranges and publish database migration notes.
- Back up the SQLite database with SQLite’s online backup mechanism, not by copying a live database file.
- Sign APT metadata and publish immutable Homebrew checksums.
- Protect release credentials with least privilege and short lifetimes.
- Never curl-pipe an installer into a shell in official documentation.

## 16. Deferred evolution

After the single-host supervisor is stable, possible extensions include:

- experiment labels and job tags;
- framework-provided scalar metrics;
- checkpoint events emitted through a documented hook;
- Discord, Slack, or generic webhooks;
- read-only reports; and
- optional integration with an existing scheduler.

Multi-host scheduling, a web dashboard, and automatic placement should be separate projects or major versions. They change the trust model, control plane, and reliability requirements enough that they should not shape the first release prematurely.

## 17. Definition of done for version 1

Version 1 is complete when one user can install the package from the supported APT repository or Homebrew tap and can:

1. submit a non-interactive job;
2. disconnect from SSH without affecting it;
3. inspect its state and logs later;
4. stop the entire process tree predictably;
5. recover truthful state after a supervisor restart;
6. view bounded host and NVIDIA GPU metrics;
7. receive deduplicated terminal-state notifications despite temporary network failure;
8. diagnose common installation and configuration problems without exposing secrets;
9. upgrade without losing configuration, database state, or logs; and
10. uninstall the program without silently deleting user data.
