# Benchmark grid: every machine at hand

The model benchmark budgets a run in model answers, not in time, so a model's
results do not depend on the machine that ran it. Every model therefore needs to
run only once, on any machine that can hold it. `omega grid` spreads the models
over all the machines you have: this one, other machines reachable with ssh
(Linux, macOS or Windows), and rented GPUs such as Google Colab runtimes. Free
machines come first; a rented one only gets what no free machine can run.

Each job runs entirely on its host: Ollama, the model requests and the
evaluation of the candidate programs, in the host's own sandbox, from a frozen
copy of the committed code. This machine dispatches the jobs, watches the hosts
and copies the new results into `bench/results`.

## Your hosts

Hosts are described in your own file, `~/.config/omega/config.toml` (or the file
`$OMEGA_USER_CONFIG` names), never in the repository. Start from
`scripts/omega-config.example.toml`. Each host has a backend:

| Backend | What | Jobs run as |
|---|---|---|
| `local` | this machine | a detached process in `work_dir` |
| `ssh` | a Linux or macOS machine (`ssh_target`) | a detached process |
| `windows` | a Windows machine with OpenSSH (`ssh_target`, `work_dir`) | a scheduled task that survives sign-outs (S4U, highest privileges) |
| `colab` | a Google Colab runtime (`gpu`, `gpu_gb`, `session`) | a detached process; the runtime is started for the job and stopped after it |

Common settings: `label` (shown in the results), `slots` (jobs at once, default
1), `max_load` (no new job while the load average is at or above it),
`reserve_gb` (memory left free, default 6), `pull` (may models be pulled there;
the default is yes on Colab, no elsewhere), and for rented hosts `cost_per_hour`,
`cost_unit`, `budget` and, optionally, `max_hours`. A host without `cost_per_hour` is free.

## Running the grid

```bash
python3 -m omega_transform grid init --models-file bench/grid-models.txt
python3 -m omega_transform grid run
```

`init` records the models, the examples (all except `toy`), the answer budget
and the hosts, and the commit whose code the hosts run: commit first. `run`
dispatches until nothing is left that a host can run; keep it running (on macOS
it keeps the machine awake). `add --models M …` adds models to a grid that is
already running (`--size-gb` gives the size of an `hf.co/` model, which the
Ollama registry does not know). `stop` starts no new runs, lets the running ones
finish and stops rented hosts. Both are passed to the running dispatcher, which
applies them at its next pass. `clear --host H` lets a host that was blocked
(for example for lack of a sandbox) take jobs again, and `clear --host H --models
M …` lets those models run there again. `code` moves the grid to the committed
`HEAD`: each host gets the new code with its next job.

`status` shows the whole picture; `status --watch` redraws it every minute (or
every `--watch SECONDS`) until Ctrl-C:

- **Runs** done of all, and the **pace**: minutes per run on each host, measured
  from this grid's finished results.
- **Hosts**: each one's state (up, down, busy, load; for rented hosts the money
  spent against the budget and how often a GPU was asked for), and for each
  running job its models with the examples done, the example running now, its
  answers so far and how long it has run, and when the job should end. The
  progress comes from the host itself: a small Python program reads the job's
  logs there (`--no-live` skips it).
- **Queue**: the waiting models, largest first, with their memory, the runs they
  still need and where they can run (which free hosts, which rented GPUs, and
  why not elsewhere).
- **Estimate**: when the free hosts are through at their current pace, and how
  many runs wait for a rented GPU. Runs often end early (no progress), so the
  estimate tends to be on the long side; a rented host that comes up shortens
  it.

```bash
python3 -m omega_transform grid status --watch
```

What the dispatcher does every few minutes (`--every-minutes`, default 5):

1. **What is left.** It reads the results folder: a model's example counts as
   done when a result of the grid's answer budget exists, whichever machine made
   it, unless it failed for a transient reason. Each model waits for the
   examples it still lacks.
2. **Watching the jobs.** Running jobs are asked for their state, and new result
   files are copied into `bench/results` as they appear; logs and the hosts'
   model checks go to `~/.local/state/omega/grid-files/`. A host that stops
   answering keeps its job for two hours (a reboot does not lose work); after
   that the job's models wait again, and if the host comes back with that job
   still running, the job is resumed (or ended if another host took its models
   meanwhile).
3. **Free hosts first.** Each free host with a free slot is probed
   (`omega probe` runs there): its load, free memory and GPU memory, installed
   models and other benchmarks. A host that answers again after being away is a
   target again at once. A busy host (load at `max_load`, somebody else's
   benchmark) gets nothing. Otherwise it gets the largest waiting model that fits
   its free memory now and is installed there (or may be pulled).
4. **Rented hosts second.** Models that no free host can run (too large for the
   memory any free host has shown, not installed and not pullable there, or
   failed there) go to rented hosts. Every rented host whose GPU holds at least
   one of them is asked for at once, in the background, so the dispatcher keeps
   serving the free hosts while a machine is being set up. Whichever comes up
   first takes the waiting models it holds; when several come up together, the
   cheapest chooses first, and one that comes up with nothing left is stopped at
   once. A host the provider has none of free right now is asked again after
   a minute. A model of unknown size goes only to the largest GPU. One job on
   a rented host runs its models side by side (see below). The host is stopped
   as soon as the job ends; it starts no new runs once its budget or the
   `[rented]` limits (see Costs and approval) would be exceeded. When
   the dispatcher ends, it waits for hosts still starting and stops those
   without a job; when it starts, it stops any rented host of the grid that runs
   without a job.
5. **Unsuitable models.** Every job first checks its models on its host (does
   the model load, answer, follow the edit format, and is it fast enough?). A
   model that fails there is marked unsuitable on that host and waits for
   another one: a model too slow on a free host's GPU ends up on a rented one.

**Priorities.** A free host takes the largest waiting model that fits it. To run some
models before or after the others:

```bash
omega grid priority --models phi4 --to first
omega grid priority --models saluki --to last
omega grid priority --models phi4 --to normal   # back to the default
```

A unique part of the model's name is enough. A model set to `last` while it runs on a
free host finishes its started runs, then makes room for a waiting model (`--now`
ends it at once; an unfinished run is repeated later). Nothing else is interrupted.
When no model of a higher priority fits a host, it takes one of a lower priority
rather than stay idle. `grid status` lists the queue in this order.

The state is kept in `~/.local/state/omega/grid.json`: stopping and starting
`grid run` again continues where it was.

## Several models at once

`omega bench --parallel` gives every model a lane of its own: a child benchmark that
runs all examples with that model. A lane starts once both of these hold:

- **Memory:** the model's memory fits beside the lanes already running. The memory
  per model is what the model check measured (`--feasible`). The limit is the GPU
  memory, or the free RAM on a machine without a discrete GPU.
- **Cores:** the evaluation jobs of all lanes fit into the CPU cores this process may
  use.

Both limits are read on the machine that runs the benchmark, when it starts. Large
models start first, and small ones fill the room left over. `--parallel N` caps the
number of lanes. Each grid job runs its models this way.

Runs that share a machine also share its memory bandwidth and its cores, so a model
generates fewer tokens per second than it would alone. Examples that score programs
by their measured speed (the C++ examples) also get noisier timings. Each result
records how many lanes ran when it started (`machine.parallel_runs`).

## Costs and approval

What rented hosts may spend is set in the `[rented]` table of your configuration:

```toml
[rented]
reserve = 0                    # units of the account balance the grid never touches
max_units_per_month = 3000     # what the grid may use per calendar month
# max_hours_per_month = 300    # rented hours per calendar month, in addition
hang_minutes = 60              # a job without activity for this long is ended
orphan_minutes = 120           # a Colab runtime releases itself after this long
                               # without the dispatcher
# speed_up = true              # rented hosts also take what free hosts would run later
```

- **The balance** is read from the provider (`colab usage`) whenever a rented
  host is about to be used.
- **The estimate**: what a run costs is its expected duration on that kind of
  host (measured from this grid's results, per model where known; 60 minutes
  before any data) times the provider's current hourly rate (or the host's
  `cost_per_hour`).
- **`reserve` of 0 or more**: a rented host is started only when its setup and
  one run of each of its models fit between the balance and the reserve and
  within the monthly limits; a running job starts no new runs once its run in
  progress, with a margin, would no longer fit (it finishes, then the host
  stops). All rented hosts spend the same balance, so each check also sets
  aside what the others need to finish their runs in progress. With 0, the grid
  stops in time not to run the balance empty, as far as the estimate holds: a
  run that takes much longer than earlier ones can still use it up. A `reserve`
  above 0 is the cushion for that.
- **`reserve = -1`**: no estimate. Runs may use the balance up; the provider then
  stops them, and no host starts until the balance is positive again. The
  monthly limits still apply.
- **`speed_up = true`** (opt-in; off by default): rented hosts also take waiting
  models that a free host could run, but none takes now because the free hosts
  are busy or paused. A rented host gets them, the largest first, as far as
  they fit its GPU beside each other in one round of lanes, so a session ends
  after one round and the free hosts keep the rest. The grid finishes sooner
  and spends more; the balance, `reserve` and the monthly limits apply as
  always.
- **The monthly limits** count this grid's rented sessions in the current
  calendar month (from the hosts' ledgers, with the provider's measured rate)
  and start at 0 on the 1st.
- **Hung jobs** (`hang_minutes`, 60 by default, on every host): the dispatcher
  reads each running job's activity every 5 minutes, i.e. when a file of the
  job last changed (lane logs grow with every answer, the pull and model-check
  logs during setup). A job that has shown nothing for `hang_minutes` is
  ended: its results are copied, its processes killed, its models count one
  failed job there (two make a model unsuitable on that host), and a rented
  host is stopped. The longest normal silence (a model load, one request with
  its retries) is well below an hour.
- **Rented hosts taken back**: Colab ends a runtime after 24 hours at the latest,
  often in the middle of a job. That is no failure of the job's models: their
  finished runs are kept and the rest is queued again. Only a job that brought no
  result at all before its host was gone counts as failed, so a model that brings
  its host down is not tried without end.
- **Lost dispatcher** (`orphan_minutes`, 120 by default, Colab): every runtime
  runs a watchdog (`scripts/colab-watchdog.sh`, started when the runtime is
  prepared). The dispatcher touches `HEARTBEAT` on the runtime with every
  pass; when that has not happened for `orphan_minutes` (the dispatcher ended,
  the Mac sleeps or lost its network), the watchdog lets the jobs start no new
  runs and releases the runtime itself, through Colab's runtime-management
  service on the VM (`POST $TBE_RUNTIME_ADDR/unassign`, what
  `google.colab.runtime.unassign()` does). It logs to `watchdog.log` in the
  runtime's work folder.
- `max_hours` per host (optional, not set by default) ends a single session:
  no new runs after it, stopped an hour later. A host's own `budget` caps it on
  its own.

**Approval.** Before `grid run` uses rented hosts, it shows a warning, waits 10
seconds, and then shows what may be spent: the hosts and their rates, the
current balance, the reserve, the monthly limits and what of them is used, the
most that can still be used this month, and what happens when a new month
starts. It asks `Confirm usage [y/N]`; Enter alone means no, and the grid does
not start. Without a terminal (a background start) it does not start either,
unless `--skip-cost-confirmation` is given, which approves the costs without
asking. A decline also stops the rented hosts that still run a job of
the grid (after copying their results), so none goes on costing unattended. Every decision (approved, declined, not asked, skipped by the option) is
appended with the time, the user, the command, the chain of processes that
started it (`1234 python3 <- 1200 zsh <- 1100 Terminal <- 1 launchd`: a terminal,
a script, a scheduler or an assistant) and the full text shown to
`~/.local/state/omega/colab_approvals.log`, so it can be checked later.

`grid status` shows a COSTS section: the provider's balance and current rate,
what this grid used this month (against the monthly limit) and in all, the
reserve, about how much may still be used this month and by which limit, and
which rented host runs now, since when and at what cost so far.

## Google Colab

You need a Colab plan with compute units. Which GPUs it can use and what an hour
costs depend on the plan: `colab usage` shows the rate and the balance. Install
Google's command line tool and sign in once (it opens your browser):
`uv tool install google-colab-cli`, then `colab sessions`.

- A Colab host gets bubblewrap, clang and a pinned Ollama release, checked
  against its sha256, when it starts; the models are pulled there.
- Every session is written to a ledger, `~/.local/state/omega/hosts/NAME.json`;
  the budget is computed from it.
- `colab ssh` would create a new runtime for a session that does not exist, so
  no connection is made unless `colab sessions` lists the session: a lost
  runtime never comes back unnoticed and billed.
- `grid status` only uses the connection the dispatcher holds open. Without one
  it shows "no connection to the host now", and it never starts a runtime.
- A runtime without the GPU asked for is not used: a session that `colab
  sessions` lists with other hardware is stopped and asked for again, and the
  setup fails at once where `nvidia-smi` finds no GPU.
- Stopping checks with `colab sessions` that the runtime is gone, and says so
  loudly when it cannot confirm it. A stopped runtime keeps nothing: its disk,
  the models and Ollama are deleted with it, and nothing is written to Google
  Drive.
- The sandbox: since mid-December 2026 Colab allows no namespaces at all
  (bubblewrap and `unshare` fail with "Operation not permitted"; until then
  bubblewrap ran inside a network namespace made by `unshare -n`). The jobs
  run as root there, so each job gets users of its own instead
  (`omega_transform/uidsandbox.py`): the job directory is the only place of
  the jobs they may change, only the evaluator's user may read the problem
  directory, and a seccomp filter allows no network sockets. `omega sandbox`
  says which way is used. A host where no sandbox works at all is blocked
  after its first job, not its models.
- Colab often has no runtime of a kind free (HTTP 503). The dispatcher then asks
  again after a minute (each request itself tries three times within about a
  minute), while the other GPU kinds are asked as well: free GPUs are often taken
  again within minutes, so asking often is what gets one. Run `grid run` with
  `--every-minutes 1` so the passes keep up.

Colab's terms allow ssh access only while the account has compute units. The
Ollama server listens only on the runtime's own loopback address.

## By hand

`omega host status NAME` shows a host's costs and sessions; `probe` copies the
committed code there and probes it; `up` and `down` start and stop a rented host;
`ssh` opens a shell or runs a command there. `down` is always safe to run.
