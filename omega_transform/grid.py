# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""``omega grid``: run the model benchmark on every machine at hand, each model once.

Since result version 6 a run's budget is a number of model answers, so a model's
results do not depend on the machine: every model needs to run only once, on any
host that can hold it. The dispatcher (``omega grid run``) keeps the hosts of the
user configuration (omega_transform.hosts) busy:

- A **job** is one model (on a free host) or a bundle of models (on a rented
  host) on the examples it still lacks. What is done is read from the results
  folder, so a finished run is never run again, wherever it came from.
- Every few minutes it **probes** each host (``omega probe`` there): reachable,
  load, free memory and GPU memory, installed models, other benchmarks. A host
  that comes back becomes a target again; a host that disappears keeps its job
  for a grace period, then the job's models go back into the queue.
- **Free hosts first** (no ``cost_per_hour``): an idle free host gets the largest
  waiting model that fits its free memory now and is installed there (or may be
  pulled), unless it is busy (load at or above ``max_load``, another benchmark).
- **Rented hosts second**: they only get the models that no free host can run
  (too large for every free host, not installed and not pullable there, or
  failed there), bundled into one session with parallel lanes, within the budget
  and ``max_hours``; the session is stopped as soon as the bundle is done.
- A model whose check fails on a host (too slow, broken, does not load) is
  marked unsuitable there and goes to the next host.

New results are copied into the results folder as they come in; logs and model
checks into ``~/.local/state/omega/grid-files``. The state lives in
``~/.local/state/omega/grid.json``.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from . import hosts as H

GRACE_HOURS = 2.0           # a host that stops answering keeps its job this long
DOWN_IGNORED_HOURS = 6.0    # a free host down this long no longer holds models back
UNAVAILABLE_MINUTES = 30.0  # a rented host without capacity is not asked again before
MEASURED_MARGIN_GB = 0.5


def grid_dir() -> Path:
    return H.state_dir().parent


def state_path() -> Path:
    return grid_dir() / "grid.json"


def keep_dir(job: str) -> Path:
    return grid_dir() / "grid-files" / job


def load_state() -> dict:
    try:
        return json.loads(state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise H.HostError(f"no grid set up ({state_path()}): run `omega grid init` first")


def save_state(state: dict) -> None:
    p = state_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
    tmp.replace(p)


def registry_size_gb(model: str) -> float | None:
    """Download size of an Ollama tag from the public Ollama registry; None when the
    registry does not know it (a model made locally, a ``hf.co/`` tag) or cannot be
    reached."""
    from .llm import urlopen
    import urllib.request
    if model.startswith("hf.co/"):
        return None
    name, _, tag = model.partition(":")
    repo = name if "/" in name else f"library/{name}"
    req = urllib.request.Request(
        f"https://registry.ollama.ai/v2/{repo}/manifests/{tag or 'latest'}",
        headers={"Accept": "application/vnd.docker.distribution.manifest.v2+json"})
    try:
        with urlopen(req, timeout=20) as r:
            layers = json.loads(r.read()).get("layers", [])
        return round(sum(x.get("size", 0) for x in layers) / 1e9, 1) or None
    except (OSError, ValueError):
        return None


def init(repo: Path, models: list[str], examples: list[str], answers: int, patience: int,
         hosts: list[str] | None, results: Path, extra: list[str], force: bool = False) -> dict:
    from .config import load_config
    if state_path().exists() and not force:
        old = load_state()
        if any(j["state"] == "running" for j in old.get("jobs", {}).values()):
            raise H.HostError("a grid with running jobs exists: `omega grid stop` it first, "
                              "or pass --force")
    configured = H.load_hosts()
    chosen = hosts or sorted(configured)
    missing = [h for h in chosen if h not in configured]
    if missing:
        raise H.HostError(f"unknown hosts: {', '.join(missing)} (see {H.user_config_path()})")
    names = {e: load_config(repo / e).name for e in examples}
    commit, _ = H.archive(repo)
    state = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "repo": str(repo),
             "commit": commit, "results": str(results.resolve()), "models": models,
             "examples": examples, "example_names": names, "answers": answers,
             "patience": patience, "args": extra, "hosts": {h: {} for h in chosen},
             "jobs": {}, "unsuitable": {}, "stopping": False,
             "sizes": {m: s for m in models if (s := registry_size_gb(m))}}
    save_state(state)
    return state


# ---------------------------------------------------------------- what is left

def done_runs(state: dict) -> set[tuple[str, str]]:
    """(model, example name) of the runs in the results folder that count: the grid's
    answer budget and version, and not failed for a transient reason."""
    from .bench import RESULT_SCHEMA, to_retry
    out = set()
    for p in Path(state["results"]).glob("*.json"):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (isinstance(r, dict) and r.get("schema") == RESULT_SCHEMA
                and r.get("answers_budget") == state["answers"]
                and (r.get("llm_calls") or r.get("error")) and not to_retry(r)):
            out.add((r.get("model"), r.get("example")))
    return out


def missing_examples(state: dict, done: set) -> dict[str, list[str]]:
    """{model: example directories it still lacks}, for the models with any left."""
    out = {}
    for m in state["models"]:
        left = [e for e in state["examples"] if (m, state["example_names"][e]) not in done]
        if left:
            out[m] = left
    return out


def measured_need(state: dict) -> dict[str, float]:
    """Memory each model took in any model check this grid (or the repository) has."""
    found: dict[str, float] = {}
    paths = [Path(state["repo"]) / "bench" / "model-check.json",
             *sorted((grid_dir() / "grid-files").glob("*/model-check.json"))]
    for p in paths:
        try:
            for m in json.loads(p.read_text(encoding="utf-8")).get("models", []):
                if m.get("memory_gb"):
                    found[m["model"]] = max(found.get(m["model"], 0.0), m["memory_gb"])
        except (OSError, ValueError):
            continue
    return found


def need_gb(model: str, measured: dict[str, float], sizes: dict[str, float]) -> float | None:
    """Memory a model needs: measured, else estimated from its size; None: unknown."""
    from .memory import estimate_model_gb
    if model in measured:
        return measured[model] + MEASURED_MARGIN_GB
    if sizes.get(model):
        return estimate_model_gb(sizes[model] * 1e9)
    return None


# ---------------------------------------------------------------- planning

@dataclass
class Offer:
    """What a free host can take right now."""
    host: str
    capacity_gb: float
    installed: dict[str, float]
    can_pull: bool


def capacity(info: dict, reserve_gb: float) -> float:
    """Memory a model can use on a probed host: free RAM (plus free GPU memory, where
    a model can be split between the two) less the reserve."""
    return max(0.0, info.get("ram_available_gb", 0.0) + info.get("gpu_free_gb", 0.0)
               - reserve_gb)


def pick_for_free_host(offer: Offer, waiting: list[str], need: dict[str, float | None],
                       unsuitable: dict[str, str]) -> str | None:
    """The largest waiting model that fits the host now and is there (or may be
    pulled), not marked unsuitable there."""
    fits = []
    for m in waiting:
        if m in unsuitable:
            continue
        if m not in offer.installed and not offer.can_pull:
            continue
        n = need.get(m)
        if n is None:
            n = need_from_size(offer.installed.get(m))
        if n is not None and n <= offer.capacity_gb:
            fits.append((n, m))
    return max(fits)[1] if fits else None


def need_from_size(size_gb: float | None) -> float | None:
    from .memory import estimate_model_gb
    return estimate_model_gb(size_gb * 1e9) if size_gb else None


def free_host_could_run(model: str, free_hosts: dict[str, dict], need: float | None,
                        unsuitable: dict[str, dict]) -> bool:
    """Whether any free host could run the model some time (when idle): not marked
    unsuitable there, installed or pullable, and within the most memory it has shown
    so far. A free host not probed yet might; one down for long is left out by the
    caller."""
    for name, h in free_hosts.items():
        if model in unsuitable.get(name, {}):
            continue
        if not h.get("probed_at"):
            return True
        installed = h.get("installed", {})
        if model not in installed and not h.get("pull"):
            continue
        n = need if need is not None else need_from_size(installed.get(model))
        if n is None or n <= h.get("max_capacity_gb", 0.0):
            return True
    return False


# ---------------------------------------------------------------- the loop

class Dispatcher:
    def __init__(self, state: dict, hosts: dict[str, H.Host], log=print, now=time.time):
        self.state, self.hosts, self.log, self.now = state, hosts, log, now

    # -- helpers
    def hstate(self, name: str) -> dict:
        return self.state["hosts"].setdefault(name, {})

    def running(self, host: str | None = None) -> list[tuple[str, dict]]:
        return [(j, v) for j, v in self.state["jobs"].items()
                if v["state"] == "running" and (host is None or v["host"] == host)]

    def unsuitable(self, host: str) -> dict[str, str]:
        return self.state["unsuitable"].setdefault(host, {})

    def mark_up(self, name: str, up: bool, why: str = "") -> None:
        hs = self.hstate(name)
        if up and hs.get("down_since"):
            self.log(f"{name} is back: a scheduling target again")
            hs.pop("down_since", None)
        elif not up and not hs.get("down_since"):
            self.log(f"{name} is not reachable ({why[:160]}); no new jobs there")
            hs["down_since"] = self.now()
        hs["up"] = up

    def ensure_code(self, host: H.Host) -> None:
        hs = self.hstate(host.name)
        if hs.get("code") != self.state["commit"]:
            H.upload_code(host, Path(self.state["repo"]), self.state["commit"], log=self.log)
            hs["code"] = self.state["commit"]

    def job_args(self) -> list[str]:
        return ["--answers", str(self.state["answers"]), "--patience",
                str(self.state["patience"]), *self.state.get("args", [])]

    def start(self, host: H.Host, models: list[str], examples: list[str]) -> None:
        job = f"{time.strftime('%Y%m%d-%H%M%S')}-{host.name}-{len(self.state['jobs']) + 1}"
        H.start_job(host, job, models, examples, self.job_args(), log=self.log)
        self.state["jobs"][job] = {"host": host.name, "models": models, "examples": examples,
                                   "started": self.now(), "last_seen": self.now(),
                                   "state": "running"}
        self.log(f"{host.name}: job {job} started: {', '.join(models)} "
                 f"on {len(examples)} example(s)")

    # -- step 1: the running jobs
    def collect(self, job: str, info: dict) -> None:
        host = self.hosts.get(info["host"])
        if host is None:
            info["state"] = "ended"
            return
        try:
            H.sync(host, job, Path(self.state["results"]), keep_dir(job), log=self.log)
        except (H.HostError, OSError, subprocess.TimeoutExpired) as e:
            self.log(f"{host.name}: copying results of {job} failed: {e}")

    def finish(self, job: str, info: dict, how: str) -> None:
        info["state"], info["ended"], info["how"] = "ended", self.now(), how
        check = keep_dir(job) / "model-check.json"
        verdicts = {}
        try:
            verdicts = {m["model"]: m for m in
                        json.loads(check.read_text(encoding="utf-8")).get("models", [])}
        except (OSError, ValueError):
            pass
        bad = self.unsuitable(info["host"])
        for m in info["models"]:
            v = verdicts.get(m)
            if v is not None and v.get("verdict") != "ok":
                bad[m] = f"{v.get('verdict')}: {v.get('reason', '')}"[:200]
                self.log(f"{info['host']}: {m} is unsuitable there ({bad[m]}); "
                         "it goes to another host")
            elif v is None and how == "done":
                bad[m] = "not available there (not installed, pull failed or no sandbox)"
        self.log(f"{info['host']}: job {job} {how}")

    def watch_jobs(self) -> None:
        for job, info in self.running():
            host = self.hosts.get(info["host"])
            if host is None:
                self.finish(job, info, "dropped (host no longer configured)")
                continue
            try:
                st = H.job_state(host, job)
            except (H.HostError, OSError, subprocess.TimeoutExpired) as e:
                st, why = "unreachable", str(e)
            else:
                why = ""
            if st == "running":
                info["last_seen"] = self.now()
                self.mark_up(host.name, True)
                self.collect(job, info)
                self.keep_within_limits(host, job, info)
            elif st in ("done", "lost"):
                info["last_seen"] = self.now()
                self.collect(job, info)
                self.finish(job, info, st)
                self.release(host)
            elif st == "gone":
                self.finish(job, info, "lost (the rented host is gone)")
                self.release(host)
            else:
                self.mark_up(host.name, False, why or st)
                if (self.now() - info["last_seen"]) / 3600 > GRACE_HOURS:
                    self.finish(job, info, f"given up ({host.name} unreachable for "
                                           f"{GRACE_HOURS:g} h)")

    def keep_within_limits(self, host: H.Host, job: str, info: dict) -> None:
        """A rented host: no new runs once the budget or ``max_hours`` is reached; an
        hour past ``max_hours`` it is stopped whatever runs."""
        if host.free:
            return
        started = H.session_open(host) or info["started"]
        hours = (self.now() - started) / 3600
        if not info.get("stopping") and (H.over_budget(host) or (
                host.max_hours is not None and hours >= host.max_hours)):
            self.log(f"{host.name}: budget or max_hours reached: no new runs in {job}")
            H.stop_job(host, job)
            info["stopping"] = True
        if host.max_hours is not None and hours >= host.max_hours + 1:
            self.log(f"{host.name}: {hours:.1f} h, past max_hours: stopping the host")
            self.collect(job, info)
            self.finish(job, info, "stopped at max_hours")
            self.release(host)

    def release(self, host: H.Host) -> None:
        """Stop a rented host once it has no running job."""
        if not host.free and not self.running(host.name):
            try:
                H.down(host, log=self.log)
            except H.HostError as e:
                self.log(f"!!! {e}")

    # -- step 2: new jobs
    def plan(self) -> None:
        if self.state.get("stopping"):
            return
        done = done_runs(self.state)
        left = missing_examples(self.state, done)
        busy = {m for _, v in self.running() for m in v["models"]}
        waiting = [m for m in left if m not in busy]
        if not waiting:
            return
        measured = measured_need(self.state)
        sizes: dict[str, float] = dict(self.state.get("sizes", {}))
        for hs in self.state["hosts"].values():
            sizes.update(hs.get("installed", {}))
        need = {m: need_gb(m, measured, sizes) for m in waiting}
        free = [h for h in self.hosts.values() if h.free and h.name in self.state["hosts"]]
        for host in free:
            while len(self.running(host.name)) < host.slots and waiting:
                offer = self.offer(host)
                if offer is None:
                    break
                m = pick_for_free_host(offer, waiting, need, self.unsuitable(host.name))
                if m is None:
                    break
                try:
                    self.start(host, [m], left[m])
                except (H.HostError, OSError, subprocess.TimeoutExpired) as e:
                    self.log(f"{host.name}: starting {m} failed: {e}")
                    self.mark_up(host.name, False, str(e))
                    break
                waiting.remove(m)
        self.plan_rented(waiting, left, need)

    def offer(self, host: H.Host) -> Offer | None:
        """Probe a free host; None when it cannot take a job now."""
        hs = self.hstate(host.name)
        try:
            self.ensure_code(host)
            info = H.probe(host)
        except (H.HostError, OSError, subprocess.TimeoutExpired) as e:
            self.mark_up(host.name, False, str(e))
            return None
        self.mark_up(host.name, True)
        hs["probe"], hs["probed_at"] = info, self.now()
        hs["installed"], hs["pull"] = info.get("models", {}), host.pull
        cap = capacity(info, host.reserve_gb)
        hs["max_capacity_gb"] = max(hs.get("max_capacity_gb", 0.0), cap)
        if not info.get("ollama"):
            self.log(f"{host.name}: Ollama does not answer; no job")
            return None
        if host.max_load is not None and (info.get("load") or 0) >= host.max_load:
            hs["busy"] = f"load {info['load']}"
            return None
        # A job of this grid shows as two bench processes per lane (parent and child);
        # anything beyond that is somebody else's benchmark.
        own = sum(len(v["models"]) for _, v in self.running(host.name))
        if info.get("benchmarks", 0) > 2 * own + own:
            hs["busy"] = "another benchmark runs there"
            return None
        hs.pop("busy", None)
        return Offer(host.name, cap, info.get("models", {}), host.pull)

    def plan_rented(self, waiting: list[str], left: dict[str, list[str]],
                    need: dict[str, float | None]) -> None:
        """Bundle the models no free host can run onto the cheapest rented host that
        holds them, and start that host."""
        now = self.now()
        free_info = {}
        for name, hs in self.state["hosts"].items():
            host = self.hosts.get(name)
            if host is None or not host.free:
                continue
            down = hs.get("down_since")
            if down and (now - down) / 3600 > DOWN_IGNORED_HOURS:
                continue
            free_info[name] = hs
        orphans = [m for m in waiting
                   if not free_host_could_run(m, free_info, need.get(m), self.state["unsuitable"])]
        if not orphans:
            return
        rented = sorted((h for h in self.hosts.values()
                         if not h.free and h.name in self.state["hosts"]),
                        key=lambda h: h.cost_per_hour)
        for host in rented:
            hs = self.hstate(host.name)
            if self.running(host.name) or hs.get("unavailable_until", 0) > now \
                    or H.over_budget(host):
                continue
            gpu = float(host.options.get("gpu_gb") or 0)
            bad = self.unsuitable(host.name)
            largest = max(float(h.options.get("gpu_gb") or 0) for h in rented)
            # A model of unknown size goes only to the largest GPU: a smaller one would be
            # started for nothing if it does not fit.
            bundle = [m for m in orphans if m not in bad and (
                (need.get(m) is None and gpu >= largest) or
                (need.get(m) is not None and (not gpu or need[m] <= gpu - 1)))]
            if not bundle:
                continue
            examples = sorted({e for m in bundle for e in left[m]},
                              key=self.state["examples"].index)
            self.log(f"{host.name}: {len(bundle)} model(s) no free host can run: "
                     f"{', '.join(bundle)}; starting it")
            try:
                H.up(host, log=self.log)
                hs.pop("code", None)  # a new machine: copy the code again
                self.ensure_code(host)
                self.start(host, bundle, examples)
            except H.Unavailable as e:
                hs["unavailable_until"] = now + UNAVAILABLE_MINUTES * 60
                self.log(f"{host.name}: {e}; asking again in {UNAVAILABLE_MINUTES:g} min")
                continue
            except (H.HostError, OSError, subprocess.TimeoutExpired) as e:
                self.log(f"{host.name}: starting failed: {e}")
                hs["unavailable_until"] = now + UNAVAILABLE_MINUTES * 60
                try:
                    H.down(host, log=self.log)
                except H.HostError as e2:
                    self.log(f"!!! {e2}")
                continue
            orphans = [m for m in orphans if m not in bundle]
            if not orphans:
                return

    # -- step 3: stopping
    def stop_all(self) -> None:
        for job, info in self.running():
            host = self.hosts.get(info["host"])
            if host is not None and not info.get("stopping"):
                try:
                    H.stop_job(host, job)
                    info["stopping"] = True
                    self.log(f"{host.name}: no new runs in {job}")
                except (H.HostError, OSError, subprocess.TimeoutExpired) as e:
                    self.log(f"{host.name}: stopping {job} failed: {e}")

    def tick(self) -> None:
        self.watch_jobs()
        if self.state.get("stopping"):
            self.stop_all()
        else:
            self.plan()
        save_state(self.state)

    def finished(self) -> bool:
        if self.running():
            return False
        if self.state.get("stopping"):
            return True
        left = missing_examples(self.state, done_runs(self.state))
        return all(self.nowhere(m) for m in left)

    def nowhere(self, model: str) -> bool:
        """No configured host may run the model any more."""
        return all(model in self.unsuitable(h) for h in self.state["hosts"]
                   if h in self.hosts)


# ---------------------------------------------------------------- commands

def status_text(state: dict, hosts: dict[str, H.Host]) -> str:
    done = done_runs(state)
    left = missing_examples(state, done)
    total = len(state["models"]) * len(state["examples"])
    lines = [f"grid of {state['created']}, code {state['commit']}, {state['answers']} answers "
             f"per run: {total - sum(map(len, left.values()))} of {total} runs done"
             + (" (stopping)" if state.get("stopping") else "")]
    for name, hs in state["hosts"].items():
        h = hosts.get(name)
        kind = "free" if h is None or h.free else f"{h.cost_per_hour:g} {h.cost_unit}/h"
        cond = "down" if hs.get("down_since") else hs.get("busy") or ("up" if hs.get("up")
                                                                       else "not probed")
        jobs = [f"{j} ({', '.join(v['models'])})" for j, v in state["jobs"].items()
                if v["host"] == name and v["state"] == "running"]
        extra = ""
        if h is not None and not h.free:
            extra = f", spent {H.spent(h):.1f} of {h.budget if h.budget is not None else '-'}"
        lines.append(f"  {name} [{kind}{extra}]: {cond}; "
                     + ("running " + "; ".join(jobs) if jobs else "idle"))
    bad = {h: m for h, m in state["unsuitable"].items() if m}
    for h, models in bad.items():
        lines.append(f"  unsuitable on {h}: " + ", ".join(sorted(models)))
    waiting = [m for m in left if not any(m in v["models"] for v in state["jobs"].values()
                                          if v["state"] == "running")]
    if waiting:
        lines.append(f"  waiting: {', '.join(waiting)}")
    return "\n".join(lines)


def run_loop(every_minutes: float, once: bool, log=print) -> int:
    import signal

    def as_exit(signum, frame):
        raise SystemExit(128 + signum)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, as_exit)
    awake = None
    if shutil.which("caffeinate"):  # a sleeping Mac could neither dispatch nor stop hosts
        awake = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    try:
        while True:
            state = load_state()
            hosts = {n: h for n, h in H.load_hosts().items() if n in state["hosts"]}
            d = Dispatcher(state, hosts, log=log)
            d.tick()
            if once:
                return 0
            if d.finished():
                log("grid finished: nothing left that a host can run")
                return 0
            time.sleep(every_minutes * 60)
    finally:
        if awake is not None:
            awake.terminate()


def main(a) -> int:
    def log(line: str) -> None:
        print(time.strftime("%Y-%m-%d %H:%M:%S ") + line, flush=True)
    try:
        if a.action == "init":
            repo = Path(a.repo).resolve()
            models = list(a.models or [])
            if a.models_file:
                models += [x.strip() for x in Path(a.models_file).read_text().splitlines()
                           if x.strip() and not x.lstrip().startswith("#")]
            if not models:
                raise H.HostError("no models: pass --models or --models-file")
            examples = a.examples or sorted(
                str(p.parent.relative_to(repo)) for p in (repo / "examples").glob("*/omega.toml")
                if p.parent.name != "toy")
            state = init(repo, models, examples, a.answers, a.patience, a.hosts,
                         Path(a.results), a.bench_args or [], force=a.force)
            print(status_text(state, H.load_hosts()))
        elif a.action == "run":
            return run_loop(a.every_minutes, a.once, log=log)
        elif a.action == "status":
            print(status_text(load_state(), H.load_hosts()))
        elif a.action == "stop":
            state = load_state()
            state["stopping"] = True
            save_state(state)
            print("stopping: running jobs finish their current runs; rented hosts are "
                  "stopped by `omega grid run` once their jobs end")
    except H.HostError as e:
        print(f"error: {e}")
        return 2
    return 0
