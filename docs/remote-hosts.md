# Benchmarks on a remote GPU host

A benchmark can run on a rented machine with a larger GPU, such as a Google Colab
runtime, a lab server, or any box you reach with ssh. The whole benchmark runs there:
Ollama, the model requests and the evaluation of the candidate programs, in the
host's own sandbox. Your machine only starts the host, copies the committed code to
it, starts the run, copies the result files back, and stops the host.

Results from a host are separate results. They record the host's CPU, its GPUs and
the host's label, so the reports list them as a machine of their own and never mix
them with your local runs.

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
number of lanes.

Runs that share a machine also share its memory bandwidth and its cores, so a model
generates fewer tokens per second than it would alone. Examples that score programs
by their measured speed (the C++ examples) also get noisier timings. Each result
records how many lanes ran when it started (`machine.parallel_runs`).

## Your configuration

Hosts are described in your own file, `~/.config/omega/config.toml` (or the file
`$OMEGA_USER_CONFIG` names), never in the repository. Start from
`scripts/omega-config.example.toml`:

```toml
[hosts.colab-g4]
label = "Google Colab G4 (RTX PRO 6000, 96 GB)"
backend = "colab"
cost_per_hour = 10.05
cost_unit = "Colab compute units"
budget = 100        # total; no new runs start beyond it
max_hours = 12      # per session: the host is stopped after it

[hosts.colab-g4.colab]
session = "omega-g4"
gpu = "G4"
ssh_key = "~/.ssh/id_ed25519_omega_colab"
```

Every session on a host is written to a ledger,
`~/.local/state/omega/hosts/NAME.json`. The budget and `omega host status` are
computed from it.

## Google Colab

You need a Colab plan with compute units. Which GPUs it can use and what an hour
costs depend on the plan: `colab usage` shows the rate and the balance.

1. Install Google's command line tool and sign in once (it opens your browser):
   `uv tool install google-colab-cli`, then `colab sessions`.
2. Copy the example configuration and adapt the host: GPU, budget, `max_hours`.
3. Commit what you want to run: `omega host up` copies the committed `HEAD` (the
   working tree's edits do not travel).

A run:

```bash
omega host up colab-g4
omega host start colab-g4 -- --models gemma4:e2b qwen3-coder:30b
omega host watch colab-g4
```

- `up` starts the runtime and installs bubblewrap, clang and a pinned Ollama
  release, checked against its sha256. It then starts Ollama and copies the code.
- `start` runs `scripts/remote-bench.sh` there, detached:
  1. checks the sandbox
  2. pulls the models
  3. runs the model check, which measures each model's memory
  4. runs `omega bench --parallel` over every example except `toy`

  Further arguments go to `omega bench` and override the script's defaults. For
  example, this is a short smoke test: 3 answers per run on two examples, with at
  most two lanes: `omega host start colab-g4 -- --models gemma4:e2b --answers 3
  --examples examples/tammes examples/max_cut --parallel 2`.
- `watch` copies new results into `bench/results` every few minutes, and the host's
  logs and model check into `bench/NAME-files`. It ends when the benchmark ends,
  and then it stops the host. It also stops the host:
  - once `max_hours` is reached
  - on Ctrl-C or when it is killed

  Once the budget is spent, no new runs start. On macOS it keeps the machine awake
  while it runs.
- `down` stops the runtime and checks with `colab sessions` that it is gone. If it
  cannot confirm that, it says so loudly: a forgotten runtime keeps costing compute
  units. A stopped runtime keeps nothing: its disk, the models and Ollama are
  deleted with it. Nothing is written to Google Drive.

Colab's terms allow ssh access only while the account has compute units. The Ollama
server listens only on the runtime's own loopback address and is never exposed.
