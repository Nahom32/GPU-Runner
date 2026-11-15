# GPU-Runner

A shared GPU manager for a single multi-user Linux server, such as a research lab's GPU box. It sits between "everyone runs `nvidia-smi` and asks on Slack" and "install Slurm".

Researchers submit long-running jobs with `gpu-run`. A system-wide broker hands out GPUs as exclusive leases, queues requests when the GPUs are busy, and applies the limits a lab admin sets in one policy file. Jobs survive SSH disconnects and daemon restarts, logs are kept, and Telegram tells you when your job starts or finishes.

```console
$ gpu-run submit --gpus 2 --time 48h --name wiki-train -- python train.py --epochs 100
Submitted job 01J9Q7A6Q6K4M7YFM2P0CXH1TP (wiki-train)
State: QUEUED (position 1 in the queue)
Logs: ~/.local/state/gpu-run/jobs/01J9Q7A6Q6K4M7YFM2P0CXH1TP/

$ gpu-run gpus
GPU  MODEL  HOLDER  JOB                 UTIL  MEMORY         STATE
0    A6000  alice   big-sweep (2d 3h)   97%   41.2/48.0 GiB  leased
1    A6000  alice   big-sweep (2d 3h)   95%   40.9/48.0 GiB  leased
2    A6000  -       -                   0%    0.3/48.0 GiB   free; UNLEASED USE: bob (pid 81234)

Queue: 1 waiting request(s)
  1. carol  wiki-train  2 GPUs  waiting 14m  (waiting for 2 GPUs)
```

## Status

Version 0.1.0, under active development. Milestones 1 to 5 of the [specification](refined-gpu-job-runner.md) are implemented. There are about 600 tests, including end-to-end tests that run the real daemons.

| Milestone | What it covers | State |
|---|---|---|
| 1 | Durable per-user jobs: supervisor, wrapper, recovery, CLI | done |
| 2 | System broker: leases, queue, heartbeats, crash safety, shared views | done |
| 3 | Policy file, access control, admin commands, audit trail | done |
| 4 | Time, CPU, and memory limits; GPU policing; metrics | done |
| 5 | Telegram notifications through a transactional outbox | done |
| 6 | Lab deployment: `admin setup`, service files, `doctor`, operator docs | **not started** |
| 7 | Optional strict enforcement of GPU device access | not started |

**What has not been verified yet:**

- **Linux with real NVIDIA GPUs.** Development and testing so far happened on macOS, with fake GPUs.
- **Kernel enforcement of memory limits** through systemd scopes. Those tests are written but skip themselves on hosts without a systemd user manager.
- **Several real user accounts.** The multi-user tests give the broker test identities.
- **A real Telegram bot.** The tests use a mocked Bot API.
- **Policing from an unprivileged account.** The broker runs as the unprivileged `gpu-run` account. Whether NVML shows it other users' GPU processes (which policing depends on) has to be checked on the real server.

Until milestone 6 lands, setup is manual (see [Installation](#installation)). Expect rough edges on the first real deployment.

## How it works

```
 alice's shell            bob's shell
     │ gpu-run                │ gpu-run
     ▼                        ▼
 alice's supervisor       bob's supervisor       per-user services, run as each user
     │   └─► jobs              │   └─► jobs        each job in its own process group
     │                         │                   (and systemd scope, where available)
     └────── /run/gpu-run/broker.sock ──────┐
                                            ▼
                                       gpu-broker                system service
                                        ├─ policy.toml           who may use what
                                        ├─ broker.db             leases, queue, audit trail
                                        └─ NVML                  inventory, metrics, policing
```

- **The broker never runs user code.** It learns who is calling from the kernel (peer credentials on the Unix socket), keeps one ledger of GPU leases, and grants the first queued request that fits. A database index makes it impossible for two jobs to hold the same GPU.
- **Each user's supervisor runs their jobs.** It asks the broker for GPUs, starts each job with only its leased GPUs visible (`CUDA_VISIBLE_DEVICES` set to the GPU UUIDs), and writes stdout and stderr straight to log files. The supervisor is never in a job's output path.
- **Crashes are expected.** If a supervisor dies, its jobs keep running and it reattaches on restart. If its heartbeats stop while its job is still on the GPUs, the lease becomes *orphaned* and keeps those GPUs, so nobody is double-booked. If the broker restarts, it restores every lease and the queue from its database.
- **Enforcement is cooperative by default.** Leases, quotas, and limits bind every job that goes through `gpu-run`. Anyone using a GPU without a lease is detected, reported to the admin, and shown in `gpu-run gpus`, but not prevented. Hard device isolation is the optional milestone 7.

## For researchers

```bash
gpu-run submit --gpus 2 -- python train.py      # everything after -- is your command
gpu-run submit --gpus 0 --time 2h -- ./prep.sh  # CPU-only job with a time limit
gpu-run submit --gpu-ids 3 -- python eval.py    # a specific GPU (it waits if GPU 3 is busy)

gpu-run list                    # your jobs
gpu-run status 01J9Q7           # one job; any unique prefix of the id works
gpu-run logs -f 01J9Q7          # follow its output (stdout and stderr stay separate)
gpu-run metrics 01J9Q7          # CPU, RAM, and GPU utilization over time
gpu-run stop 01J9Q7             # SIGTERM to the whole process tree, SIGKILL after a grace period
gpu-run kill 01J9Q7             # SIGKILL now
gpu-run retry 01J9Q7            # run a finished job again

gpu-run gpus                    # every GPU on the server and who holds it
gpu-run queue                   # who is waiting, in order, and why
gpu-run limits                  # your limits, and the policy rule behind each one
```

Jobs see only an allowlist of your environment variables (such as `PATH`, `HOME`, `VIRTUAL_ENV`, `CONDA_PREFIX`, and `HF_HOME`). Pass others with `--env NAME`. A job that needs a shell gets `--shell`.

Your settings live in `~/.config/gpu-run/config.toml`. To be told when jobs finish, create a Telegram bot, export its token and your chat id, and enable it:

```toml
[notifications.telegram]
enabled = true
token_env = "GPU_RUN_TELEGRAM_BOT_TOKEN"   # names of environment variables, never the values
chat_id_env = "GPU_RUN_TELEGRAM_CHAT_ID"
```

By default you get one message per finished job: succeeded, failed, timed out, preempted, or lost. A "started" message is sent only if the job had to wait for GPUs. Change the list with `enabled_events` under `[notifications]`.

## For lab admins

The broker reads `/etc/gpu-run/policy.toml`. Membership comes from ordinary Unix groups, so adding someone is just `usermod -aG gpu-users,nlp-lab alice`.

```toml
version = 1

[access]
users_group = "gpu-users"
admins_group = "gpu-admins"

[defaults]
max_gpus = 1
max_walltime = "24h"
default_walltime = "12h"
max_memory = "32G"
max_cpus = 8

[groups.nlp-lab]
gpus = [0, 1, 2, 3]       # which GPUs this group may lease
max_gpus = 2              # per user
group_max_gpus = 4        # the whole group combined
max_walltime = "72h"

[users.alice]
max_gpus = 4

[[reservations]]
group = "vision-lab"
gpus = [4, 5]
from = 2026-11-20T00:00:00Z
until = 2026-11-27T00:00:00Z
note = "CVPR deadline"
```

For each limit, a user's own rule wins, then their groups (the most generous value wins), then `[defaults]`. Requests that can never fit are refused at submit, and the message names the rule that blocked them.

```bash
gpu-run admin policy check policy.toml   # validate offline
gpu-run admin reload                     # apply it (or send SIGHUP to the broker)
gpu-run admin status                     # policy, connected users, GPUs, leases, queue
gpu-run admin drain 3                    # stop granting GPU 3; its current job finishes
gpu-run admin kill <job-id>              # stop anyone's GPU job
gpu-run admin preempt <job-id>           # stop it and queue a copy behind the requests already waiting
gpu-run admin audit --since 7d           # who did what
```

A broken policy file is rejected and the previous one stays in force. A reload never kills running jobs. Queued jobs the new policy forbids fail with the rule that blocks them.

The broker can also alert the admin, through `[notifications]` in `/etc/gpu-run/broker.toml`. By default it reports unleased GPU use, orphaned and conflicting leases, policy violations, rejected policy files, and GPU health warnings.

## Installation

Requirements:
- Linux with systemd and cgroup v2.
- The NVIDIA driver, which provides NVML.
- Python 3.11 to 3.13.

CPU and memory limits are enforced only where the systemd user manager has the `cpu` and `memory` cgroup controllers delegated. Without that, jobs still run but without those limits: the supervisor logs why, and `gpu-run status` shows whether a job's limits are enforced.

> Milestone 6 will add `gpu-run admin setup`, unit files, and `gpu-run doctor`. Until then, set up the server by hand, roughly as follows.

**1. Install** the package where every user can run it:

```bash
sudo python3 -m venv /opt/gpu-run
sudo /opt/gpu-run/bin/pip install /path/to/GPU-Runner
sudo ln -s /opt/gpu-run/bin/gpu-run /usr/local/bin/gpu-run
```

**2. Create the account and groups**, and write a policy:

```bash
sudo groupadd --system gpu-users
sudo groupadd --system gpu-admins
sudo useradd --system --no-create-home --groups gpu-users gpu-run
sudo mkdir -p /etc/gpu-run /var/lib/gpu-run
sudo chown gpu-run:gpu-run /var/lib/gpu-run
sudoedit /etc/gpu-run/policy.toml
```

**3. Run the broker** as a system service, `/etc/systemd/system/gpu-broker.service`:

```ini
[Unit]
Description=GPU-Runner broker
After=network.target

[Service]
User=gpu-run
Group=gpu-run
RuntimeDirectory=gpu-run
RuntimeDirectoryMode=0755
ExecStart=/opt/gpu-run/bin/gpu-broker
ExecReload=/bin/kill -HUP $MAINPID
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable --now gpu-broker
```

**4. Each user runs their own supervisor** as a user service, `~/.config/systemd/user/gpu-run.service`:

```ini
[Unit]
Description=GPU-Runner supervisor

[Service]
ExecStart=/opt/gpu-run/bin/gpu-run supervisor
# Stopping the supervisor must never stop the jobs it started.
KillMode=process
Restart=on-failure

[Install]
WantedBy=default.target
```

```bash
systemctl --user enable --now gpu-run
loginctl enable-linger $USER     # keep it running after you log out
```

`KillMode=process` matters. Without it, stopping or restarting the supervisor kills every job that runs in its cgroup, which means every job that isn't in its own systemd scope.

On a single-user machine, skip the broker. Set `broker = "local"` under `[server]` in your config, and your supervisor allocates GPUs itself.

## Development

```bash
python3 -m venv venv
./venv/bin/pip install -e . pytest pytest-timeout
./venv/bin/pytest -q
```

The suite runs on macOS and Linux and takes about a minute. It starts real supervisors and brokers on real Unix sockets and runs real job processes. Along the way:
- GPUs are faked (`gpu_run.monitoring.fake.FakeGpus`).
- Several users are simulated with fixed test identities.
- The Telegram Bot API is mocked, or stood in for by a local HTTP server.

Tests that need a real systemd user manager skip themselves elsewhere, so run the suite on the GPU server as well.

To try the daemons on a machine without NVIDIA GPUs, start the broker with `GPU_BROKER_FAKE_GPUS=2` (for development only; it logs a warning) and point it at a config with `GPU_BROKER_CONFIG`. Point the CLI and the supervisor at their own config with `GPU_RUN_CONFIG`.

```
src/gpu_run/
  cli.py, client.py          the gpu-run command and its socket clients
  supervisor.py, recovery.py the per-user daemon and its restart reconciliation
  processes.py, wrapper.py   process groups, systemd scopes, durable exit results
  lifecycle.py, protocol.py  the job state machine and the wire protocol
  broker/                    the system broker: server, scheduler, leases, policy,
                             enforcement, policing, identity, storage
  monitoring/                NVML adapter, fake GPUs, process and host sampling
  events/, notifications/    the event catalog, the outbox, Telegram
  storage/                   SQLite connection, migrations, repositories
```

The [specification](refined-gpu-job-runner.md) is the source of truth for behaviour. When the implementation settles something the spec left open, the spec is updated to match.

## License

MIT. See [LICENSE](LICENSE).
