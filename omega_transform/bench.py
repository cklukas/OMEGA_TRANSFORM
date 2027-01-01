# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""Model benchmark: the same budgeted search per (model, example).

Every run gets the same budget, counted in model answers, not in time: at most
``--answers`` (100) answers, ended earlier once ``--patience`` (15) answers in a
row brought no new best that is at least 0.1% better (after the escalation), and
the same token limits per answer with and without reasoning, for local and
OpenRouter models alike. So a run's result does not depend on how fast the machine
or the service is; ``--minutes`` is only a safety cap (a run that reaches it is
marked, see ``stop_reason``). Each result records why its run stopped.

Each run's summary is written as one JSON file (``bench/results/``) meant to
be committed: the documentation's benchmark pages are rendered from these files
(``omega_transform.report``), so published charts always come from committed
numbers. Run directories with the full history go to ``bench/runs/`` and stay
local.
"""
from __future__ import annotations

import difflib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import __version__
from .config import ANSWER_ROOM, ModelSpec, load_config
from .database import Database
from .memory import wait_until_fits
from .modelcheck import unload

#: Version of the result files. 4: budgeted runs (time limit, patience, larger token
#: limits) with their stop reason; 5: runs escalate (reasoning, a bold rewrite, another
#: branch) before the patience ends them; 6: the budget is a number of model answers
#: (the time limit is only a safety cap), progress records the answer of each new best.
#: The report reads no other version.
RESULT_SCHEMA = 6
#: Default budget of a benchmark run, in model answers, and its safety cap in minutes.
ANSWER_BUDGET = 100
SAFETY_CAP_MINUTES = 360.0
# The best program's diff is cut after this many lines (a rewrite can be long).
MAX_DIFF_LINES = 400


def installed_models(base_url: str) -> list[dict]:
    """Chat-capable models known to the Ollama server, smallest first (a busy server
    gets time: llm.ollama_get)."""
    from .llm import ollama_get
    models = ollama_get(base_url, "/api/tags").get("models", [])
    chat = [m for m in models if "embed" not in m["name"]
            and "completion" in (m.get("capabilities") or ["completion"])]
    unique: dict[str, dict] = {}  # several tags can name the same weights
    for m in sorted(chat, key=lambda m: (len(m["name"]), m["name"])):
        unique.setdefault(m.get("digest") or m["name"], m)
    return sorted(unique.values(), key=lambda m: m.get("size", 0))


def openrouter_models(names: list[str]) -> list[dict]:
    """Model entries for OpenRouter models, shaped like Ollama's (no size: nothing is loaded)."""
    from .llm import OPENROUTER_URL, urlopen
    try:
        with urlopen(f"{OPENROUTER_URL}/models", timeout=15) as r:
            listed = {m["id"]: m for m in json.loads(r.read()).get("data", [])}
    except (OSError, ValueError):
        listed = {}
    out = []
    for n in names:
        info = listed.get(n, {})
        caps = ["completion"] + (["thinking"] if "reasoning" in
                                 (info.get("supported_parameters") or []) else [])
        out.append({"name": n, "provider": "openrouter", "size": 0, "capabilities": caps,
                    "details": {"parameter_size": ""}})
    return out


def loaded_model_memory(base_url: str, name: str) -> dict:
    """Memory of a loaded model as Ollama reports it (weights, KV cache, buffers)."""
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/ps", timeout=10) as r:
            for m in json.loads(r.read()).get("models", []):
                if m.get("name") == name or m.get("model") == name:
                    return {"model_memory_gb": round(m.get("size", 0) / 1e9, 1),
                            "model_gpu_memory_gb": round(m.get("size_vram", 0) / 1e9, 1),
                            "context_length": m.get("context_length")}
    except (OSError, ValueError):
        pass
    return {}


def trained_context(base_url: str, name: str) -> int | None:
    """The context length a model was trained for, from Ollama's model information."""
    body = json.dumps({"model": name}).encode()
    req = urllib.request.Request(f"{base_url.rstrip('/')}/api/show", data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            info = json.loads(r.read()).get("model_info") or {}
    except (OSError, ValueError):
        return None
    sizes = [v for k, v in info.items() if k.endswith(".context_length") and isinstance(v, int)]
    return max(sizes) if sizes else None


def load_with_context(base_url: str, name: str, num_ctx: int, keep_alive: str,
                      tries: int = 3, log=print, pause: float = 60.0) -> int:
    """Load a model with the full context window and return the context it got.

    Ollama silently loads a model with a smaller window than requested when it
    thinks memory is short; a run would then get less room for prompt and answer
    than the budget promises. Loads, compares with the request (or the model's own
    maximum, when smaller), and retries after unloading; raises when it stays short."""
    want = min(num_ctx, trained_context(base_url, name) or num_ctx)
    body = json.dumps({"model": name, "prompt": "", "keep_alive": keep_alive,
                       "options": {"num_ctx": num_ctx}}).encode()
    got = None
    for attempt in range(1, tries + 1):
        req = urllib.request.Request(f"{base_url.rstrip('/')}/api/generate", data=body,
                                     method="POST", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as r:
            r.read()
        got = loaded_model_memory(base_url, name).get("context_length")
        if got is None or got >= want:
            return got or want
        log(f"  Ollama loaded {name} with a context of {got} tokens instead of {want} "
            f"(attempt {attempt} of {tries}); unloading and trying again")
        unload(base_url, name)
        if attempt < tries:
            time.sleep(pause)
    raise RuntimeError(f"Ollama loads the model with a context of {got} tokens instead of "
                       f"{want}; too little free memory? (commit charge, not only RAM)")


def inference_summary(calls: list[dict]) -> dict:
    """Speed of the model itself, from the per-call stats the server reported."""
    if not calls:
        return {}
    totals = sorted(c["total_seconds"] for c in calls)

    def pct(q: float) -> float:
        return round(totals[min(len(totals) - 1, int(q * len(totals)))], 1)

    def rate(tokens: str, seconds: str) -> float | None:
        t = sum(c[tokens] or 0 for c in calls)
        s = sum(c[seconds] or 0 for c in calls)
        return round(t / s, 1) if s > 0 else None

    done = [c for c in calls if not c["stopped"]]
    cost = sum(c.get("cost_usd") or 0 for c in calls)
    return {
        "cost_usd": round(cost, 4),
        "load_seconds": round(max(c["load_seconds"] or 0 for c in calls), 1),
        "median_call_seconds": pct(0.5),
        "p90_call_seconds": pct(0.9),
        "prompt_tokens_per_s": rate("prompt_tokens", "prompt_seconds"),
        "gen_tokens_per_s": rate("gen_tokens", "gen_seconds"),
        "mean_prompt_tokens": round(sum(c["prompt_tokens"] for c in done) / max(1, len(done))),
        "mean_gen_tokens": round(sum(c["gen_tokens"] for c in done) / max(1, len(done))),
        "gen_tokens_total": sum(c["gen_tokens"] or 0 for c in calls),
        "stopped_calls": sum(1 for c in calls if c["stopped"]),
    }


def _windows_machine_info() -> dict:
    import winreg

    def reg(path: str, name: str) -> str:
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as k:
                return str(winreg.QueryValueEx(k, name)[0]).strip()
        except OSError:
            return ""
    from .winjob import total_bytes
    try:
        mem = total_bytes()
    except OSError:
        mem = 0
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": reg(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString")
        or platform.processor(),
        "model": reg(r"HARDWARE\DESCRIPTION\System\BIOS", "SystemProductName"),
        "cores": str(os.cpu_count() or ""),
        "memory_gb": round(mem / 2**30) if mem else None,
        "python": platform.python_version(),
    }


def gpu_info() -> list[str]:
    """The NVIDIA GPUs Ollama can offload to (name and memory), if nvidia-smi is there."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        out = subprocess.run([smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, encoding="utf-8", timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [", ".join(x.strip() for x in line.split(",")) for line in out.splitlines()
            if line.strip()]


def machine_info() -> dict:
    if sys.platform == "win32":
        info = _windows_machine_info()
    else:
        info = _posix_machine_info()
    gpus = gpu_info()
    if gpus:
        info["gpus"] = gpus
    # Set on remote hosts (omega host start): which rented machine this was, and how many
    # benchmark runs shared it when this one started (bench --parallel).
    if os.environ.get("OMEGA_HOST_LABEL"):
        info["host"] = os.environ["OMEGA_HOST_LABEL"]
    if os.environ.get("OMEGA_PARALLEL_LANES"):
        info["parallel_runs"] = int(os.environ["OMEGA_PARALLEL_LANES"])
    return info


def _posix_machine_info() -> dict:
    def sysctl(key: str) -> str:
        try:
            return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True,
                                  timeout=5).stdout.strip()
        except OSError:
            return ""
    linux = sys.platform.startswith("linux")
    mem = "" if linux else sysctl("hw.memsize")
    if linux:
        try:
            mem = str(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
        except (OSError, ValueError):
            pass
    from .testhost import cpu_name
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": cpu_name() or platform.processor(),
        "model": "" if linux else sysctl("hw.model"),
        "cores": str(os.cpu_count() or "") if linux else sysctl("hw.ncpu"),
        "memory_gb": round(int(mem) / 2**30) if mem.isdigit() else None,
        "python": platform.python_version(),
    }


# Errors that say nothing about the model: the service or the machine failed. A run
# that ended in one of them is run again; a run whose model gave no usable answer
# (cut off, repeating itself, wrong format) is a result and is not.
_TRANSIENT = re.compile(
    r"rate limited|HTTP 429|HTTP 5\d\d|connection|timed out|unreachable|overloaded"
    r"|has no model|initial program does not pass|context of \d+ tokens instead"
    r"|not enough memory|does not fit|C\+\+ test host", re.IGNORECASE)


def transient(error: str | None) -> bool:
    """Whether a run's error is the service's or the machine's fault, not the model's."""
    return bool(error) and bool(_TRANSIENT.search(error))


def to_retry(result: dict) -> bool:
    """Whether a result is to be replaced by running it again: it failed for a
    transient reason, or the run was cut short by requests failing in a row."""
    return transient(result.get("error")) or result.get("stop_reason") == "model errors"


def _results(out_dir: Path):
    for p in sorted(Path(out_dir).glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(d, dict):
            yield p, d


def finished_runs(out_dir: Path) -> set[tuple[str, str, str]]:
    """(example, model, variant) of every result file in ``out_dir`` that counts:
    what ``bench --skip-existing`` does not run again. A run that failed for a
    transient reason (see ``to_retry``) does not count and is run again."""
    return {(d.get("example"), d.get("model"), d.get("variant"))
            for _, d in _results(out_dir)
            if (d.get("llm_calls") or d.get("error")) and not to_retry(d)}


def drop_transient(out_dir: Path, example: str, model: str, variant: str,
                   keep: Path) -> list[Path]:
    """Delete the earlier results of a run that failed for a transient reason, now
    that ``keep`` replaces them; the report would count them as failed repeats."""
    gone = []
    for p, d in _results(out_dir):
        if p != keep and (d.get("example"), d.get("model"), d.get("variant")) == \
                (example, model, variant) and to_retry(d):
            p.unlink()
            gone.append(p)
    return gone


_commits: dict[str, str] = {}


def git_commit(path: Path) -> str:
    """The commit of the code at ``path``, asked once per process: on a busy machine git
    can take longer than its timeout, and that must not stop a benchmark."""
    key = str(path)
    if key not in _commits:
        try:
            _commits[key] = subprocess.run(
                ["git", "-C", key, "rev-parse", "--short", "HEAD"],
                capture_output=True, text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return ""
    return _commits[key]


@dataclass
class BenchResult:
    schema: int
    example: str
    model: str
    #: the model's reasoning mode: "think", "no-think", "mixed" (reasoning only on stuck
    #: moments and some top-3 parents) or "default"; "+no-escalate" when the run stopped
    #: at its patience without escalating first (search.escalation)
    variant: str
    model_size_gb: float
    model_params: str
    started: str
    minutes_budget: float  # the safety cap (schema 6; before: the time limit)
    patience: int  # answers in a row without progress that end the run; 0 = none
    wall_minutes: float
    omega_version: str
    omega_commit: str
    machine: dict
    settings: dict
    initial_score: float | None = None
    best_score: float | None = None
    improvement: float | None = None  # best / initial
    llm_calls: int = 0
    mean_llm_seconds: float = 0.0
    attempts: int = 0
    ok: int = 0
    statuses: dict = field(default_factory=dict)
    sweeps: int = 0
    sweep_variants: int = 0
    improvements: int = 0
    minutes_to_best: float | None = None
    answers_to_best: int | None = None  # model requests (fix-ups included) up to the best
    fix_retries: int | None = None  # of llm_calls: fix-up requests, outside answers_budget
    best_idea: str = ""
    #: [[minutes, best score, model answers so far], ...]: each new best
    progress: list = field(default_factory=list)
    # How the best program came about: its ancestors from the initial program on,
    # [{minutes, score, model, mode, status, idea}, ...], and its diff to the initial program.
    best_lineage: list = field(default_factory=list)
    best_diff: str = ""
    # What the initial and the best program produced, in the evaluator's drawable form
    # (its "solution"); None when the evaluator gives none. Drawn on the example pages.
    initial_solution: dict | None = None
    best_solution: dict | None = None
    error: str = ""
    #: why the run ended: "time limit", "no progress", "cost limit", "model errors",
    #: "iterations", "interrupted" or "error" (the run failed; see ``error``)
    stop_reason: str = ""
    # inference: how fast the model is and what it costs in memory
    model_memory_gb: float | None = None
    model_gpu_memory_gb: float | None = None
    context_length: int | None = None
    load_seconds: float | None = None
    median_call_seconds: float | None = None
    p90_call_seconds: float | None = None
    prompt_tokens_per_s: float | None = None
    gen_tokens_per_s: float | None = None
    mean_prompt_tokens: int | None = None
    mean_gen_tokens: int | None = None
    stopped_calls: int = 0
    provider: str = "ollama"
    #: the run's budget in model answers (schema 6)
    answers_budget: int = 0
    #: tokens the model generated over the whole run (all answers, reasoning included)
    gen_tokens_total: int | None = None
    cost_usd: float = 0.0  # what the run's model requests cost (OpenRouter); 0 for local models
    #: model answers written with reasoning on, and the new bests among them
    think_calls: int = 0
    think_improvements: int = 0
    #: what the escalation did: [{minutes, stage, event: "start" or "progress"}, ...]
    escalations: list = field(default_factory=list)
    #: C and C++ examples: the machine that timed the programs {host, cpu, cores, arch, simd},
    #: how many tests it ran, how many of them other programs disturbed, and the minutes
    #: spent waiting for it; None when the model's own host timed them (``machine``)
    test_machine: dict | None = None


#: escalation stages of a benchmark run (all of them, unless --no-escalate)
ESCALATION = ["think", "bold", "restart"]


def variant_name(think: bool | str | None, escalate: bool = True) -> str:
    """The name a run's reasoning mode is recorded under; escalating is the standard
    and is not named."""
    base = {True: "think", False: "no-think", "mixed": "mixed"}.get(think, "default")
    return base + ("" if escalate else "+no-escalate")


def summarize(db: Database) -> dict:
    """The comparable numbers of one finished run."""
    progs = db.all_programs()
    if not progs:
        return {}
    root = next((p for p in progs if p.mode == "initial"), None)
    t0 = min(p.created for p in progs)
    answers = [p for p in progs if p.mode != "initial" and p.status != "swept"
               and not p.mode.startswith("sweep/")]
    llm = [p for p in answers if p.llm_seconds]
    statuses: dict[str, int] = {}
    for p in answers:
        statuses[p.status] = statuses.get(p.status, 0) + 1
    progress, best, improvements, best_prog = [], None, 0, root
    answer_times = sorted(p.created for p in answers)

    def answers_by(t: float) -> int:
        import bisect
        return bisect.bisect_right(answer_times, t)
    for p in sorted(progs, key=lambda p: p.created):
        if p.ok and (best is None or p.score > best):
            if best is not None:
                improvements += 1
            best, best_prog = p.score, p
            progress.append([round((p.created - t0) / 60, 2), p.score, answers_by(p.created)])
    think = {c["program_id"]: c.get("think") for c in db.calls()}

    def reasoned(p) -> bool:
        # A sweep's winner came from the answer of the program the sweep started from.
        return bool(think.get(p.id) or (p.mode.startswith("sweep/") and think.get(p.parent_id)))

    bests = [p for p in sorted(progs, key=lambda p: p.created) if p.ok]
    new_bests, top = [], None
    for p in bests:
        if top is None or p.score > top:
            if top is not None:
                new_bests.append(p)
            top = p.score
    initial = root.score if root else None
    return {
        "think_calls": sum(1 for v in think.values() if v),
        "think_improvements": sum(1 for p in new_bests if reasoned(p)),
        "escalations": json.loads(db.meta("escalations") or "[]"),
        "initial_score": initial,
        "best_score": best,
        "improvement": (best / initial) if best and initial else None,
        "llm_calls": len(llm),
        # fix-up requests (an immediate retry of a failed answer): outside the answer budget
        "fix_retries": sum(1 for p in answers if p.mode.startswith("retry/")),
        "mean_llm_seconds": round(sum(p.llm_seconds for p in llm) / max(1, len(llm)), 1),
        "attempts": len(answers),
        "ok": statuses.get("ok", 0),
        "statuses": statuses,
        "sweeps": len({p.parent_id for p in progs if p.status == "swept"}),
        "sweep_variants": sum(1 for p in progs if p.status == "swept" or p.mode.startswith("sweep/")),
        "improvements": improvements,
        "minutes_to_best": progress[-1][0] if len(progress) > 1 else None,
        "answers_to_best": progress[-1][2] if len(progress) > 1 else None,
        "best_idea": (best_prog.idea if best_prog else "")[:200],
        "progress": progress,
        **best_details(db, best_prog, root, t0),
        "initial_solution": db.solution(root.id) if root else None,
        "best_solution": db.solution(best_prog.id) if best_prog else None,
    }


def best_details(db: Database, best, root, t0: float) -> dict:
    """The path from the initial program to the best one, and what changed."""
    if best is None:
        return {"best_lineage": [], "best_diff": ""}
    steps = [{"minutes": round((p.created - t0) / 60, 2), "score": p.score,
              "model": p.model, "mode": p.mode, "status": p.status,
              "idea": " ".join(p.idea.split())[:400]}
             for p in db.lineage(best.id, limit=500)]
    diff = ""
    if root is not None and best.id != root.id:
        lines = list(difflib.unified_diff(root.code.splitlines(), best.code.splitlines(),
                                          "initial", "best", lineterm=""))
        if len(lines) > MAX_DIFF_LINES:
            lines = lines[:MAX_DIFF_LINES] + [f"... ({len(lines) - MAX_DIFF_LINES} more lines)"]
        diff = "\n".join(lines) + "\n"
    return {"best_lineage": steps, "best_diff": diff}


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")


def run_bench(examples: list[Path], models: list[dict], minutes: float, out_dir: Path,
              runs_dir: Path, log=print, think: bool | str | None = False, patience: int = 15,
              reserve_gb: float = 6.0, measured: dict[str, float] | None = None,
              max_cost_usd: float = 1.0, wait_ram_minutes: float = 0.0,
              escalate: bool = True, answers: int = ANSWER_BUDGET,
              test_host=None) -> list[Path]:
    """``answers``: the budget in model answers; ``minutes``: the safety cap. ``think``:
    True, False, None (the model's default) or "mixed" (no reasoning, except on stuck
    moments and some top-3 parents). ``escalate``: when patience runs out, try thinking,
    a bold rewrite and another branch before stopping. ``test_host`` (testhost): what
    tests the programs of C and C++ examples; None: this machine, without waiting for a
    quiet moment."""
    from .engine import Engine
    from .testhost import timed

    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    stamp = time.strftime("%Y%m%d-%H%M%S")
    mixed = think == "mixed"
    variant = variant_name(think, escalate)
    for ex in examples:
        for m in models:
            can_think = "thinking" in (m.get("capabilities") or [])
            if think and not can_think:
                log(f"=== skipping {m['name']}: no thinking mode")
                continue
            remote = m.get("provider", "ollama") != "ollama"
            ok, why = (True, "") if remote else wait_until_fits(
                m.get("size", 0), reserve_gb, measured_gb=(measured or {}).get(m["name"]),
                minutes=wait_ram_minutes, log=log)
            if not ok:
                # Checked before every run: other applications change free memory over hours.
                log(f"=== skipping {m['name']}: {why}")
                continue
            try:
                cfg = load_config(ex)
            except Exception as e:  # noqa: BLE001 - one broken problem must not stop the bench
                log(f"=== skipping {ex}: cannot load its configuration: {e}")
                continue
            cfg.llm.models = [ModelSpec(m["name"], provider=m.get("provider"))]
            cfg.llm.max_cost_usd = max_cost_usd if remote else 0.0
            cfg.llm.insights_model = None
            cfg.llm.think = False if mixed else think
            cfg.search.think_mode = "mixed" if mixed else "fixed"
            cfg.search.escalation = [x for x in ESCALATION if x != "think" or can_think] \
                if escalate else []
            cfg.search.max_minutes = minutes
            cfg.search.patience = patience
            cfg.search.iterations = answers
            run_dir = runs_dir / stamp / slug(cfg.name) / f"{slug(m['name'])}_{variant}"
            log(f"=== {cfg.name} with {m['name']} ({variant}), at most {answers} answers "
                f"(cap {minutes:g} min), patience {patience} -> {run_dir}")
            details = m.get("details") or {}
            res = BenchResult(
                schema=RESULT_SCHEMA, example=cfg.name, model=m["name"], variant=variant,
                provider=m.get("provider", "ollama"),
                model_size_gb=round(m.get("size", 0) / 1e9, 1),
                model_params=details.get("parameter_size", ""),
                started=time.strftime("%Y-%m-%dT%H:%M:%S"), minutes_budget=minutes,
                answers_budget=answers,
                patience=patience, wall_minutes=0.0, omega_version=__version__,
                omega_commit=git_commit(Path(__file__).parent), machine=machine_info(),
                settings={"think": think, "think_mode": cfg.search.think_mode,
                          "think_ratio": cfg.search.think_ratio,
                          "escalation": cfg.search.escalation,
                          "escalation_patience": cfg.search.escalation_patience,
                          "islands": cfg.search.islands,
                          "llm_concurrency": cfg.llm.concurrency,
                          "eval_concurrency": cfg.evaluator.concurrency,
                          "sweep_budget": cfg.search.sweep_budget,
                          "temperature": cfg.llm.temperature,
                          "min_gain": cfg.search.min_gain,
                          "num_ctx": cfg.llm.num_ctx, "max_tokens": cfg.llm.max_tokens,
                          "max_answer_chars": cfg.llm.max_answer_chars,
                          "answer_room": ANSWER_ROOM,
                          "max_reasoning_factor": cfg.llm.max_reasoning_factor})
            t0 = time.monotonic()
            eng = None
            try:
                eng = Engine(cfg, run_dir, log=lambda s: log("  " + s),
                             test_host=test_host if timed(cfg) else None)
                problems = eng.llm.check(reserve_gb, measured=measured)
                if problems:
                    raise RuntimeError("; ".join(problems))
                if not remote:
                    load_with_context(cfg.llm.base_url, m["name"], cfg.llm.num_ctx,
                                      cfg.llm.keep_alive, log=log)
                eng.run()
                if eng.fatal:
                    raise RuntimeError(eng.fatal)
                res.stop_reason = eng.stop_reason
                memory = {} if remote else loaded_model_memory(cfg.llm.base_url, m["name"])
                for k, v in {**summarize(eng.db), **inference_summary(eng.db.calls()),
                             **memory}.items():
                    setattr(res, k, v)
                failed = res.statuses.get("llm_error", 0)
                if failed and failed == res.attempts:
                    # Not a search result: the model never answered (overloaded, refused...).
                    reason = next((p.feedback for p in eng.db.all_programs()
                                   if p.status == "llm_error"), "")
                    res.error = f"all {failed} model requests failed: {reason}"[:300]
            except Exception as e:  # noqa: BLE001 - one failing model must not stop the bench
                res.error = f"{type(e).__name__}: {e}"[:500]
                res.stop_reason = "error"
                log(f"  failed: {res.error}")
            finally:
                if eng is not None:
                    res.test_machine = eng.test_machine
                    eng.close()
                if not remote and not os.environ.get("OMEGA_KEEP_LOADED"):
                    # Free the memory now; Ollama alone would keep the model next to the next one.
                    # (A rented GPU host keeps it: reloading a large model takes minutes there,
                    # paid ones, and the next run of this lane needs it again.)
                    unload(cfg.llm.base_url, m["name"])
            res.wall_minutes = round((time.monotonic() - t0) / 60, 1)
            path = out_dir / f"{stamp}_{slug(cfg.name)}_{slug(m['name'])}_{variant}.json"
            path.write_text(json.dumps(asdict(res), indent=1) + "\n", encoding="utf-8",
                            newline="\n")
            written.append(path)
            for p in drop_transient(out_dir, res.example, res.model, variant, keep=path):
                log(f"  replaces {p.name}, which failed for a transient reason")
            log(f"  -> {path.name}: best {res.best_score} (x{(res.improvement or 0):.2f}), "
                f"stopped by {res.stop_reason or '-'} after {res.wall_minutes:g} min, "
                f"{res.llm_calls} LLM calls, {res.gen_tokens_per_s} tok/s, "
                f"{res.model_memory_gb} GB")
    return written
