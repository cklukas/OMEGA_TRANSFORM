<!-- Copyright (c) 2026 by C. Klukas -->
<!-- SPDX-License-Identifier: GPL-3.0-only -->

# Benchmarking models

The examples double as a model benchmark: `omega bench` runs the same
budgeted search for every installed Ollama model (and, optionally, OpenRouter
models) on every example, and records one result file per run. The [Model benchmarks](benchmarks.md) page
and its sub-pages, such as the comparisons
[by developer](benchmarks/developers.md) and [by country](benchmarks/countries.md),
are generated from those files.

## Setting up

`omega bench setup` asks which hosts, problems and models to use and which machine
times the C and C++ programs, and writes your configuration file; Enter takes the
suggestions. `omega bench start` then runs the benchmark in the background, on this
machine or on [all your hosts](remote-hosts.md), `omega bench status` shows how far it
is, and `omega bench` alone says what to do next.

## The budget of a run

Every run, local or cloud, with or without reasoning, gets the same budget:

| Limit | Value | Option |
|---|---|---|
| Answers | at most 100 model answers | `--answers` |
| Safety cap | at most 6 hours; a run that reaches it is marked as not comparable | `--minutes` |
| Early stop | after 15 model answers in a row without progress, and after an escalation that brought none either | `--patience`, `--escalate` |
| Progress | a new best that beats the previous best by at least 0.1% | `search.min_gain` |
| Tokens per answer | 24,576, reasoning included, in both modes | `llm.max_tokens` |
| Answer length | twice the program plus 24,000 characters | `llm.max_answer_chars` |
| Reasoning | at most 8 times the answer's character limit | `llm.max_reasoning_factor` |
| Context window | 40,960 tokens; the prompt gets what the answer leaves | `llm.num_ctx` |
| Cost (OpenRouter) | at most $1 of requests per run | `--max-cost-usd` |

The budget counts model answers, not time. A slow model gets as many answers as
a fast one, so it does not matter which machine or service ran a model: results
from a laptop, a workstation, a rented GPU or OpenRouter go into the same
tables. Only the C and C++ problems depend on a CPU, the one that times their
programs: see [the C++ test host](remote-hosts.md#the-c-test-host).
A model that keeps improving gets all 100 answers; a model that is stuck stops early, so the benchmark spends its time where it changes a result. Before it
stops, a stuck run escalates: 5 answers with reasoning (for models that have a
reasoning mode), 5 that try a substantially different approach as a full
rewrite, and 5 that continue from a strong program off the best one's branch
(see [When the search is stuck](how-it-works.md#when-the-search-is-stuck)). A
new best in any stage returns the run to the normal search. In a pilot on the
workstation (5 examples, 3 models), escalating beat the version 4 runs, which
stopped at once, in 8 of 15 model and example pairs and lost in 3; the runs
got twice as many answers. Small
gains do not count as progress: the timing examples measure run time, whose
noise alone would otherwise produce tiny "new bests" that keep a stuck search
going. The answer's character limit is twice the program plus 24,000
characters; a reasoning model may think for eight times that before its answer
counts as a runaway and is stopped.

The safety cap only stops runs that would otherwise go on for a very long time,
for example a model that writes a few tokens per second. An answer the model is
still writing at the cap is abandoned, and the run ends with `time limit`; the
tables show it as "time cap (not comparable)", since the run did not get its
full budget.

Before a local run, the benchmark loads the model and compares the context
window Ollama reports with the request (or with the model's own maximum, when
that is smaller); when it is shorter, it unloads and tries again, and ends the
run with an error when the window stays short, so that no run gets less room
than its budget. The result records the window the model ran with
(`context_length`).

Each result records why its run ended (`stop_reason`): `iterations` (the
answer budget is used up), `no progress`, `time limit` (the safety cap),
`cost limit`, `model errors` (five failed requests in a row), `interrupted`, or
`error` when the run failed as a whole. The example pages show it as "ended by".

The result files carry a version (`schema`, now 6: the budget is counted in
model answers). The report reads only the current version: results made under
an earlier budget are not comparable and are not shown.

Every model runs once per example, without reasoning: the escalation switches
reasoning on when a run is stuck, which is where it paid off. A model that can
only answer with reasoning runs with `--think`.

## Checking which models work

Installed models are not always usable: a download may be broken, a model may
not fit in memory next to the evaluator, or it may run too slowly to be worth
hours of benchmark time. `omega models` finds out in a few minutes per model:

```bash
python3 -m omega_transform models
```

For each model it measures the load time, the generation speed and the
memory, and checks three things: whether the model answers a greeting
sensibly, whether it can produce a three-line edit in the engine's
SEARCH/REPLACE format that applies, and whether its reasoning mode works. The
model is unloaded afterwards. The verdict is `ok`, `slow` (below 8 generated
tokens per second), `broken` (no sensible answer), `failed to load`,
`not enough RAM` or `too large`. The last two are decided before loading: a
model is never loaded when its estimated size plus a reserve (`--reserve-gb`,
default 6 GB) exceeds the memory free at that moment, other applications
included, or when its weights exceed `--max-size-gb`. With discrete NVIDIA
GPUs, the part of the model that fits into their free memory does not count
against the RAM. The benchmark repeats
the memory check before every run and unloads each model when its run ends.
`--skip-existing` resumes an interrupted benchmark: it leaves out every
example and model that already has a result (not an error) in `--out`. The result goes to
`bench/model-check.json`; `bench --feasible bench/model-check.json` then runs
only the models marked ok, and the benchmark page shows the check as its
first table.

## Running the full benchmark

`scripts/run-benchmarks.sh` is the repeatable way to benchmark: it checks
the installed models first, then runs every model marked ok on every example
twice, without and with the model's reasoning mode ("thinking"; models without one are skipped in that pass),
regenerates this site's benchmark page, and writes a log to `logs/`. Rerun it
after changing the engine, the prompts or the examples, or after pulling new
models:

```bash
scripts/run-benchmarks.sh
```

With up to 100 answers per run this takes days for many models, and longer for
slow ones; on macOS the script keeps the machine awake. `ANSWERS`, `MINUTES`
(the safety cap), `PATIENCE` and `MODES` change the budget and the reasoning
modes, and any `omega bench run` option can be appended:

```bash
ANSWERS=10 MODES=think scripts/run-benchmarks.sh --models qwen3.5:latest --dry-run
```

Large models, or many models at once, can run on a rented GPU instead: see
[Benchmark grid: every machine at hand](remote-hosts.md).

On a shared machine, the script can wait for room instead of skipping every
model that does not fit: `WAIT_LOAD` waits until the 1-minute load average is
below a value, `WAIT_RAM_GB` until at least that much memory is free (measured
like the memory guard measures it), and both must hold at the same time.
`WAIT_HOURS` (default 12) bounds the wait; when it expires, nothing runs and the
log says why. Queued like this, a benchmark starts by itself, for example once
other work has ended overnight:

```bash
WAIT_LOAD=32 WAIT_RAM_GB=14 RESERVE_GB=4 WAIT_HOURS=24 scripts/run-benchmarks.sh
```

## Running a benchmark by hand

List what would run, and the longest it could take:

```bash
python3 -m omega_transform bench run --dry-run
```

Run the models and problems of your configuration (without one: all installed models on
two examples) on this machine, in this terminal:

```bash
python3 -m omega_transform bench run
```

Useful options:

| Option | Effect |
|---|---|
| `--models A B` | Only these models (default: all installed) |
| `--exclude A B` | Leave these out |
| `--max-size-gb 22` | Skip models whose weights exceed this size; they would not fit next to the evaluator in memory |
| `--answers 100` | Budget per run, in model answers |
| `--minutes 360` | Safety cap per run; a run that reaches it is marked as not comparable |
| `--patience 15` | End a run after this many answers in a row without progress; 0 = only the answer budget |
| `--parallel [N]` | Run several models at once, as many as the GPU memory and the CPU cores hold (see [Several models at once](remote-hosts.md#several-models-at-once)) |
| `--examples DIR …` | Problem directories (default: circle packing and the single-threaded matmul, whose CPU-time score stays comparable on a busy machine) |
| `--think` | Enable the reasoning mode of models that support it |
| `--escalate` | When the patience runs out, try reasoning, a bold rewrite and another branch (5 answers each) before ending the run (the default; see [When the search is stuck](how-it-works.md#when-the-search-is-stuck)); `--no-escalate` ends the run at once and adds `+no-escalate` to the variant |
| `--mixed-think` | Answer without reasoning, except on stuck moments and for a quarter of the answers from a top-3 parent; variant `mixed`; in the pilot it did not beat answering without reasoning (see [Reasoning only where it pays off](how-it-works.md#reasoning-only-where-it-pays-off)) |

Tags that point to the same weights (same digest) run only once. A model that
fails to load is recorded as failed and the benchmark continues.

## What is recorded

Each run writes `bench/results/<time>_<example>_<model>.json` with:

- the initial and best score, and their ratio;
- why the run ended (`stop_reason`), the answer budget (`answers_budget`), the
  patience, and the minutes the run took (`wall_minutes`);
- the answer that brought the best (`answers_to_best`) and the tokens the model
  generated over the whole run (`gen_tokens_total`);
- the number of model calls and their duration (mean, median, 90th percentile);
- the model's inference speed: load time, prompt and generation tokens per
  second, and tokens per answer, as reported by Ollama for every call;
- the model's memory while loaded, as reported by Ollama (weights, context
  cache and buffers; shared memory on Apple silicon);
- the outcome of every answer (valid, edit not applicable, compile error,
  crash, timeout, runaway answer stopped);
- each new best with its minute and the number of answers so far (`progress`),
  the number of new bests, and the best idea;
- the answers written with reasoning and the new bests among them
  (`think_calls`, `think_improvements`), and what the escalation did
  (`escalations`: when each stage began and which one found a new best);
- how the best program came about: its ancestry from the initial program on
  (minute, score, outcome, kind of change and idea per step), and its diff
  to the initial program;
- the settings (including the token limits), the OMEGA TRANSFORM version and
  commit, and the machine (for reference only: the report does not group by it).

The full run directories go to `bench/runs/`, which is not committed. They
can be inspected with the usual commands (`status`, `lineage`, `stats`).

## Models that need fixes

Some uploads, mostly community conversions, fail the model check because of
how they are packaged, not because of the model. [Model notes](model-notes.md)
records what was wrong and, where possible, how a model was made usable step
by step (for example LLM-jp-4 8B, whose upload needed a custom Modelfile).

## The overall ranking

Scores of different examples are not comparable: a matrix multiply can gain
×80 while a route heuristic gains ×1.1, so adding up improvement factors would
only rank the C++ kernels. The benchmark page therefore weights every example
equally. Per example, each run's gain over its starting program is
divided by the best **mean** gain any model reached there, giving the run's
share; the reference is a mean so that one lucky run does not set the bar for
everyone (that run may then show more than 100%). A model's share on an
example is the mean over its runs, and its overall share the mean over the
examples: 100% means the best model on every example, 0% no gain. A run whose
model never answered (its result has an `error`, for example "reasoning
exceeded" in think mode) counts as 0%, never as missing; the tables show the
number of runs with the failed ones in brackets. The geometric mean of the
improvement factors, the number of examples won and the number without any
gain are shown alongside, local and cloud models in one table; the size column
gives a local model's download size. Models
with results on fewer than three quarters of the examples are listed without
a rank.

Where a model was run more than once, its share gets a deviation: the
standard error of the mean share, from the spread between its repeated runs.
On an example with a single run, the model's pooled run-to-run variance from
its repeated examples stands in; a model without any repeated run has no
deviation. Ties follow one simple rule: going down the table in order of
share, a model whose range (share ± standard error) reaches the range of the
first model of the current tie group shares that model's rank, and both are
marked `=`; otherwise it starts a new group, ranked by its position. Comparing
with the group's first model rather than the previous one keeps a chain of
small overlaps from tying the whole table. Without repeated runs the ranges are
single points, so only equal shares tie.

Below the ranking, a scatter chart plots each local model's score against its
download size. The marker shows the size class: a circle under 15B parameters, a
square from 15B, a diamond for a run with reasoning. A wide pale band joins the
models that no smaller model beats (the Pareto front): the best score each size
buys. Each developer with two or more models on its own front also gets that
front as a thin line in its colour, for up to five developers, those with the
most models first. The points of all others are grey.

Then a heatmap shows the numbers behind it: one
row per model in ranking order, one column per example, each cell coloured by
the model's share of the best gain there (light for 0%, dark for 100%), and a
last column with the overall share. A hatched cell means every run of the
model on that example failed (it counts as 0%); an empty one, that the model
was not run there. The heatmap is a Mermaid `heatmap-beta` block in the page,
a chart type that ckdocs adds to Mermaid.

On pages of their own, the models are grouped by their developer (Google for
Gemma, OpenAI for gpt-oss, Alibaba for Qwen, and so on): the developer's best
single model, the mean share over all its models, and the mean share when its
best model is picked for each example separately. The last column favours
developers with many models; the number of models is shown next to it.

A country leaderboard follows: each country is represented by its best
ranked model (the country of a model is that of its developer's
headquarters), and every other country's lag behind the leader is given as
the relative shortfall of its share, 1 − share / leader's share.

## Repeated runs and several machines

All runs are kept: a second or third run of the same example, model and
reasoning mode adds to the statistics instead of replacing the earlier one,
whichever machine or service it ran on. The tables do not split results by
machine: with the budget counted in answers, a run on a slow machine gets as
many answers as one on a fast machine. Each example's benchmark page shows the
number of runs, the mean best score and gain ± their standard deviation (a
failed run counts with its starting program), means of the answer statistics
over the completed runs, and error bars of ± 1 standard deviation on the score
and valid-answer charts (the ranking chart shows ± the standard error of the
score). An error bar is cut off where the chart's range ends: at 0, and at 100
for percentages. A single run shows no deviation.

The timing examples (`sort_u32`, `prefix_sum`, `float_parse`, the matrix
multiplies) measure run time on a CPU. Neither their scores nor their gains over
the starting program compare between CPUs: the same program can gain several
times more on a CPU with wider vector units or more cores. So one machine, the
[C++ test host](remote-hosts.md#the-c-test-host), times the programs of all
models, and the tables never mix results timed on different machines. Results
without a `test_machine` were timed by each model's own host, before there was
a test host or with `cpp_test_host = "each"`; the differences between their
gains are partly those of the hosts.

The error bars use the `error` line of ckdocs' XY charts (ckdocs 0.9.0 and
later), an extension of Mermaid's `xychart-beta`: GitHub's own Markdown
preview cannot render a chart that uses it, the published site can.

The bar charts are horizontal, with the model names on the left. Each chart
lists the models in the order of the table above it (the ranking table on the
overview page, the score table on an example page, best first), so on one page
every chart has the same order, and it shows at most the best 15 models; the
tables always list all of them. Chart labels are shortened: no `<org>/` or
`hf.co/<user>/` prefix, no `:free` or `:latest` tag, no `-GGUF` suffix and no
quantisation tag such as `Q4_K_M`, and the reasoning mode only where a chart
mixes modes ("think"; running without reasoning, the standard, is not named).
Where two short names would be the same, those models keep a longer form; the
tables keep the full names.

To merge another machine's results, copy its result files into
`bench/results/` and regenerate the pages; file names carry the start time,
example and model, so they do not collide:

```bash
scp 'benchhost:V:/omega/results/*.json' bench/results/
python3 -m omega_transform report
python3 -m omega_transform docs
```

Commit the copied files with the pages, as with any new results.

### Collecting results automatically

A benchmark on another machine runs for days. `scripts/merge-results.sh` does
the collecting in one step, so that it can run unattended, for example once a
day:

1. It copies the other machine's result folder over ssh and mirrors it into
   `bench/results/`: new results are added, and results deleted there (runs to
   be repeated, models dropped) are deleted here too.
2. It dates new models (`omega model-releases`) and takes an
   [OpenRouter snapshot](openrouter-models.md), which builds up the price
   history.
3. It regenerates the report and the documentation and checks them
   (`omega docs --check`, `ckdocs check`).
4. It commits only these files and, if configured, publishes.

It changes nothing when these files (`bench/results/`, `bench/openrouter/`,
`bench/model-releases.json`, `docs/`) already have uncommitted changes, which
may be someone's work in progress; a failed step leaves its changes in place
for inspection. The settings are shell variables in
`~/.config/omega-merge.env`, outside the repository:

```bash
OMEGA_MERGE_HOST=benchhost                  # ssh host that runs the benchmark
OMEGA_MERGE_RESULTS=V:/omega/results        # its result folder, as scp writes it
OMEGA_MERGE_STATUS='...'                    # optional: a command whose output is logged
OMEGA_MERGE_PUBLISH='git push origin main'  # optional: run after the commit
OMEGA_MERGE_SCRATCH=/path/to/scratch        # optional: where the copy goes ($TMPDIR)
```

The ssh connection must work without a password prompt (a key, as for any
unattended job). On macOS, `scripts/install-merge-job.sh` sets up a daily
launchd job (07:23, or another time as `HH:MM`; `--remove` takes it out again).
launchd runs a time the Mac slept through as soon as it wakes. The job's output
goes to `~/Library/Logs/omega-merge.log`; `launchctl kickstart
gui/$(id -u)/com.klukas.omega-merge` runs it at once.

The job starts through a small launcher program
(`scripts/omega-merge-launcher.c`) rather than through `bash` directly: macOS
lets a program that launchd starts read an external volume only with the
user's permission (Full Disk Access), and the permission then belongs to that
program. The launcher runs this one script and nothing else, so granting it
leaves every other shell script without that access. macOS may ask for the
permission the first time; otherwise add the launcher,
`~/Library/Application Support/OMEGA/omega-merge`, under System Settings >
Privacy & Security > Full Disk Access.

On Linux, a cron entry or a systemd timer that runs the script does the same,
without a launcher.

## Progress over time

Under each ranking, the page lists every developer's models by release date,
to show whether a developer's newer models do better. Release dates come from
the original publication: the creation date of the model's original Hugging
Face repository for local models, and OpenRouter's listing date for cloud
models. Models are compared only within a size class (under 15B and 15B and
up, total parameters), so that a newer but smaller model does not read as a
step back.

Every developer with ranked models from two or more release dates also gets a
chart: a dot per model, its colour and shape by size class, and for each class a line that
follows its best model so far. All these charts share one time axis, so the
pace of two developers can be compared. A developer whose models all came out
on one day has no development to draw and is in the table only.

`omega report` fills these in by itself for every newly benchmarked model and
keeps them in `bench/model-releases.json` (commit it with the results); with
`--offline` it uses the file as it is. It finds a local model's repository so:

- an `hf.co/` model: the repository it names; a quantized copy (GGUF, MLX ...)
  is followed back to the repository it was made from, as long as that carries
  the same name (a ternary build of another model stays itself);
- an Ollama model: the Hugging Face repository its ollama.com page links (of
  several, the one whose parameter count fits); else a Hugging Face search for
  its name, keeping repositories that carry the name and the parameter count
  the benchmark recorded, and taking the oldest of them (fine-tunes and copies
  come later).

The parameter count comes from the results (what Ollama reported on the host
that ran the model). The developer is the owner of the original repository
(`HF_OWNERS` in `omega_transform/report.py`), so a fine-tune is credited to who
made it; models without one are matched by name. A developer's country comes
from its profile (`DEVELOPER_INFO`); `omega report` lists every benchmarked
model that still lacks a date or a developer profile. A wrong repository is
corrected by naming the right one as `repo` in the file and running:

```bash
python3 -m omega_transform model-releases
```

## Publishing results

After each run, the benchmark regenerates `docs/benchmarks.md`, the overview
with the overall ranking, and its sub-pages in `docs/benchmarks/`: the
comparisons by developer and by country, the model check, and one page per
example. The overview also plots score against model size for the local models
(a log scale when the sizes span more than ten times), with the Pareto front
(no other model both smaller and better) of all models and of each developer.
That chart is a Mermaid
`xychart-beta` block with point series (`scatter`), a ckdocs extension that
also places the point labels; cloud models have no size and are left out.
To publish, commit the new files in `bench/results/`. The CI build
regenerates the pages from the committed results before it builds the site,
so the published tables and charts always match the committed numbers. To
regenerate the pages by hand:

```bash
python3 -m omega_transform report
```

Each example's own page (`docs/examples/<name>.md`, linked from the
[example gallery](examples.md)) shows the best result across all models, the
path that led there, and the best program as a diff. Where the evaluator
reports a drawable [solution](defining-problems.md#drawable-solutions), the page
also shows what the starting program and the best program produce, side by
side (`docs/assets/examples/<name>.svg`). These pages are
generated with the reference pages and checked by the tests, so regenerate
them after committing new results:

```bash
python3 -m omega_transform docs
```

## Comparing settings without a full run

`omega replay` re-sends prompts that a run already logged, with a different
model or setting, and reports whether the answers would apply and, with
`--evaluate`, how they score. It answers questions like "does reasoning mode
help this model?" in minutes:

```bash
python3 -m omega_transform replay examples/matmul_cpp/runs/<run> -n 5 --think --evaluate
```

## Interpreting results

Run benchmarks on an otherwise idle machine, or give each run its own share of
a large one (`--parallel` does this by memory and cores): the budget counts
answers, so a busy machine only makes a run slower, but the C++ examples'
timings suffer from any other work.

One run is one sample of a random search. Differences of a few percent
between models mean little unless repeated runs back them; ties in the
ranking mark where they do not. A model that never produces a valid answer,
or whose answers run away, is a clear signal. The C++ examples measure speed,
so their raw scores also depend on the machine and on what else it was doing;
the ranking compares them through each run's gain over its own starting
program.
