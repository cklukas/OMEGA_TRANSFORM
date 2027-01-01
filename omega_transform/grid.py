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
- With a **C++ test host** (``cpp_test_host``, testhost) the C and C++ programs of every
  model are timed on that one machine, whatever host the model runs on: the dispatcher
  passes them on (testbridge). Only runs tested there count as done. While the test host is
  away, tests wait and no new C or C++ runs start; the other examples go on.
- A model whose check fails on a host (too slow, broken, does not load) is
  marked unsuitable there and goes to the next host.
- A rented host that the provider takes back (Colab does after 24 hours at the
  latest) is no failure of its models: what is left of them is queued again. Only a
  job that brought no result before its host was gone counts as failed.
- A job that shows no activity for ``hang_minutes`` ([rented] policy, 60 by
  default) is ended: its results are copied, it is killed, its models count a
  failed job, and a rented host is stopped. Each Colab runtime also runs a
  watchdog that releases it when the dispatcher has not been heard from for
  ``orphan_minutes`` (scripts/colab-watchdog.sh).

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
from pathlib import Path, PurePosixPath

from . import hosts as H

GRACE_HOURS = 2.0           # a host that stops answering keeps its job this long
DOWN_IGNORED_HOURS = 6.0    # a free host down this long no longer holds models back
RETRY_MINUTES = 1.0         # a rented host without capacity now is asked again after this
REFUSED_MINUTES = 10.0      # ... or refused while another Colab session of ours already runs
FAILED_MINUTES = 30.0       # ... and one whose start failed otherwise
MEASURED_MARGIN_GB = 0.5
FAILURES_ALLOWED = 2        # failed jobs of a model on a host before it counts as unsuitable
HOST_GONE = "lost (the rented host is gone)"  # how a job ended whose rented host was taken away
TESTS_DOWN_MINUTES = 5.0    # a C++ test host away this long holds new C and C++ runs back
NO_SANDBOX = 3              # exit code of scripts/remote-bench.* when the host has no sandbox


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
        raise H.HostError(f"nothing is set up ({state_path()}): run `omega bench setup`, then "
                          "`omega bench start")


def save_state(state: dict) -> None:
    p = state_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
    tmp.replace(p)


#: the newest kind of request this dispatcher understands (1: start, settings, stop --now)
REQUESTS = 1


def up_to_date(state: dict) -> bool:
    """Whether the running dispatcher, if one runs, understands the requests of this
    version: one started before an update ignores what it does not know."""
    pid, info = dispatcher_pid(), state.get("dispatcher") or {}
    return pid is None or (info.get("pid") == pid and info.get("requests", 0) >= REQUESTS)


def requests_path() -> Path:
    return grid_dir() / "grid-requests.json"


#: ``grid priority``: models of a higher level are started first
PRIORITIES = {"first": 1, "normal": 0, "last": -1}


def priority(state: dict, model: str) -> int:
    return state.get("priority", {}).get(model, 0)


def find_models(state: dict, names: list[str]) -> list[str]:
    """The grid's models for the names given: the full name, or a part of it that only
    one model has."""
    out = []
    for name in names:
        hits = [m for m in state["models"] if m == name] or \
               [m for m in state["models"] if name.lower() in m.lower()]
        if len(hits) != 1:
            raise H.HostError(f"{name}: " + ("no such model in the grid" if not hits else
                                             "several models match: " + ", ".join(hits)))
        out.append(hits[0])
    return out


def apply_requests(state: dict, requests: list[dict], log=print) -> None:
    """Changes asked for while the grid runs (``grid add``, ``grid stop``)."""
    for req in requests:
        for m in req.get("add", []):
            if m not in state["models"]:
                state["models"].append(m)
                state.setdefault("added", []).append(m)  # not in the configuration
                log(f"added {m} to the grid")
        state.setdefault("sizes", {}).update(req.get("sizes", {}))
        if req.get("stop"):
            state["stopping"] = "now" if req.get("now") else True
            log("stopping: " + ("running jobs end now" if req.get("now") else "no new runs"))
        if req.get("start") and state.get("stopping"):
            state["stopping"] = False
            log("no longer stopping: models get jobs again")
        if req.get("settings"):
            apply_settings(state, req["settings"], log)
        if req.get("commit") and req["commit"] != state.get("commit"):
            log(f"code {state.get('commit')} -> {req['commit']}: hosts get it with their next job")
            state["commit"] = req["commit"]
        clear = req.get("clear")
        if clear:
            host, models = clear.get("host"), clear.get("models") or []
            hs = state.get("hosts", {}).get(host, {})
            if not models and hs.pop("broken", None):
                log(f"{host}: cleared, a target again")
            for m in models:
                if state.get("unsuitable", {}).get(host, {}).pop(m, None) is not None:
                    log(f"{host}: {m} may run there again")
                state.get("failures", {}).get(host, {}).pop(m, None)
        prio = req.get("priority")
        if prio:
            levels, give_way = state.setdefault("priority", {}), state.setdefault("give_way", {})
            for m in prio["models"]:
                levels.pop(m, None)
                give_way.pop(m, None)
                if PRIORITIES[prio["to"]]:
                    levels[m] = PRIORITIES[prio["to"]]
                if prio["to"] == "last":  # a running job of it makes room for the others
                    give_way[m] = "now" if prio.get("now") else "after the current runs"
            log(f"priority {prio['to']}: {', '.join(prio['models'])}")
        pause = req.get("pause")
        if pause:
            hs = state.setdefault("hosts", {}).setdefault(pause["host"], {})
            hs["paused"] = "now" if pause.get("now") else "after the current runs"
            log(f"{pause['host']}: paused, no new jobs there until it is resumed")
        resume = req.get("resume")
        if resume and state.get("hosts", {}).get(resume, {}).pop("paused", None):
            log(f"{resume}: resumed, a target again")


#: what ``settings`` may change in a grid that exists
SETTINGS = ("models", "examples", "example_names", "answers", "patience", "tests")


def apply_settings(state: dict, new: dict, log=print) -> None:
    """Give an existing grid other models, problems, hosts, budget or C++ test host. What
    it knows about hosts, models and jobs stays, and the finished runs count as before."""
    for key in SETTINGS:
        if key in new:
            state[key] = new[key]
    if state.get("tests") is None:
        state.pop("tests", None)
    if "hosts" in new:
        busy = {v["host"] for v in state.get("jobs", {}).values() if v["state"] == "running"}
        for name in [h for h in state["hosts"] if h not in new["hosts"]]:
            if name in busy:  # still watched until its job has ended
                state["hosts"][name]["paused"] = "after the current runs"
            else:
                del state["hosts"][name]
        for name in new["hosts"]:
            state["hosts"].setdefault(name, {})
    log("new settings: " + ", ".join(k for k in (*SETTINGS, "hosts")
                                     if k in new and k != "example_names"))


def request(req: dict, log=print) -> None:
    """Pass a change to the running dispatcher, which applies it at its next pass (it
    owns the state file and would overwrite a direct edit); with no dispatcher
    running, apply it at once."""
    try:
        lock = lock_dispatcher()
    except H.HostError:
        p = requests_path()
        pending = []
        if p.exists():
            try:
                pending = json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                pending = []
        pending.append(req)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(pending, indent=1) + "\n", encoding="utf-8")
        tmp.replace(p)
        log("passed to the running dispatcher, which applies it shortly")
        return
    try:
        state = load_state()
        apply_requests(state, [req], log=log)
        save_state(state)
    finally:
        lock.close()


def take_requests() -> list[dict]:
    p = requests_path()
    if not p.exists():
        return []
    try:
        reqs = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        reqs = []
    p.unlink(missing_ok=True)
    return reqs if isinstance(reqs, list) else []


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
         hosts: list[str] | None, results: Path, extra: list[str], force: bool = False,
         tests: dict | None = None) -> dict:
    """``tests``: where C and C++ programs are timed (``test_settings``); None: on each
    model's own host."""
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
    if tests:
        state["tests"] = tests
    save_state(state)
    return state


# ---------------------------------------------------------------- the C++ test host

def cpp_problems(repo: Path, examples: list[str]) -> dict[str, str]:
    """{directory: name} of the problems whose programs the C++ test host times."""
    from .config import load_config
    from .testhost import timed
    return {e: c.name for e in examples if timed(c := load_config(repo / e))}


def test_settings(repo: Path, name: str, examples: list[str], cfg, log=print,
                  server=None, machine: dict | None = None) -> dict | None:
    """What the grid records about its C++ test host, which must answer now (unless its
    ``machine`` is known already): its name, the examples it times, the machine it is, and
    the limits of its tests. None when every host tests its own models' programs, or no
    example needs it."""
    from . import testbridge as B
    from .benchconfig import EACH, test_host
    from .loadcheck import Limits
    from .testhost import TestHostError
    cpp = cpp_problems(repo, examples)
    if name == EACH or not cpp:
        return None
    host = test_host(name, H.load_hosts())
    limits = Limits(cfg.cpp_max_busy, cfg.cpp_wait_minutes, cfg.cpp_repeats)
    try:
        if machine is None:
            server = server or B.TestServer(host, repo, B.committed(repo), limits, log=log)
            machine = server.open().wait_ready()
    except TestHostError as e:
        raise H.HostError(f"{e}\nFix that, choose another machine with --cpp-test-host (or "
                          "`omega bench setup`), or pass --cpp-test-host each: then every "
                          "model host times its own programs, and their gains do not "
                          "compare between hosts") from e
    finally:
        if server is not None:
            server.close()
    return {"host": name, "examples": cpp, "machine": machine,
            "limits": [limits.max_busy, limits.wait_minutes, limits.repeats],
            "give_up_minutes": cfg.cpp_give_up_minutes}


def open_bridge(state: dict, log=print):
    """The connection of the running jobs to the grid's C++ test host; None without one."""
    tests = state.get("tests")
    if not tests:
        return None
    from . import testbridge as B
    from .benchconfig import test_host
    from .loadcheck import Limits
    from .testhost import machine_key
    server = B.TestServer(test_host(tests["host"], H.load_hosts()), Path(state["repo"]),
                          state["commit"], Limits(*tests["limits"]), log=log,
                          expect=machine_key(tests["machine"]))
    problems = [PurePosixPath(Path(e).as_posix()).as_posix() for e in tests["examples"]]
    return B.Bridge(server, problems, log=log).open()


def tested_elsewhere(state: dict, result: dict) -> bool:
    """A C or C++ result whose programs another machine timed than this grid's test host:
    it does not compare with the grid's, so the run is still to be done."""
    from .testhost import machine_key
    tests = state.get("tests")
    return bool(tests) and result.get("example") in tests["examples"].values() and \
        machine_key(result.get("test_machine")) != machine_key(tests["machine"])


# ---------------------------------------------------------------- what is left

def done_runs(state: dict) -> set[tuple[str, str]]:
    """(model, example name) of the runs in the results folder that count: the grid's
    answer budget and version, and not failed for a transient reason."""
    return set(done_files(state))


def done_files(state: dict) -> dict[tuple[str, str], tuple[str, str]]:
    """{(model, example name): (result file name, variant)} of the runs that count (see
    ``done_runs``)."""
    from .bench import RESULT_SCHEMA, to_retry
    out = {}
    for p in sorted(Path(state["results"]).glob("*.json")):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (isinstance(r, dict) and r.get("schema") == RESULT_SCHEMA
                and r.get("answers_budget") == state["answers"]
                and (r.get("llm_calls") or r.get("error")) and not to_retry(r)
                and not tested_elsewhere(state, r)):
            out[(r.get("model"), r.get("example"))] = (p.name, r.get("variant"))
    return out


def done_markers(state: dict, models: list[str], examples: list[str]) -> dict[str, str]:
    """Stand-ins for the runs of a job's models and examples that are already done:
    {file name: JSON}. A job runs every model on all of its examples, the union of
    what its models lack; placed in the job's results folder, these make
    ``bench --skip-existing`` there skip the done ones (it reads only example, model
    and variant). They carry no result schema, so nothing counts them as results, and
    copying a job's results back leaves them out (``hosts.sync``)."""
    names = {state["example_names"][e] for e in examples}
    out = {}
    for (m, ex), (fname, variant) in done_files(state).items():
        if m in models and ex in names:
            out[fname] = json.dumps({H.DONE_MARKER: True, "example": ex, "model": m,
                                     "variant": variant, "llm_calls": 1})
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
    disk_free_gb: float | None = None  # where its models live; None: not measured
    sizes: dict | None = None          # download sizes of models not installed there


def capacity(info: dict, reserve_gb: float) -> float:
    """Memory a model can use on a probed host: free RAM (plus free GPU memory, where
    a model can be split between the two) less the reserve."""
    return max(0.0, info.get("ram_available_gb", 0.0) + info.get("gpu_free_gb", 0.0)
               - reserve_gb)


def pick_for_free_host(offer: Offer, waiting: list[str], need: dict[str, float | None],
                       unsuitable: dict[str, str],
                       levels: dict[str, int] | None = None) -> str | None:
    """The largest waiting model that fits the host now and is there (or may be
    pulled), not marked unsuitable there; one of a higher priority (``levels``) goes
    before any larger one."""
    fits = []
    for m in waiting:
        if m in unsuitable:
            continue
        if m not in offer.installed and not offer.can_pull:
            continue
        if m not in offer.installed and offer.disk_free_gb is not None:
            size = (offer.sizes or {}).get(m)
            # a model to pull must fit the disk, with room for runs and the system
            if size is None or size + H.DISK_RESERVE_GB > offer.disk_free_gb:
                continue
        n = need.get(m)
        if n is None:
            n = need_from_size(offer.installed.get(m))
        if n is not None and n <= offer.capacity_gb:
            fits.append(((levels or {}).get(m, 0), n, m))
    return max(fits)[2] if fits else None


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

class Launcher:
    """Starts rented hosts in the background, all at once: a start (one request to the
    provider, then preparing the machine and copying the code) can take many minutes,
    and the dispatcher keeps serving the other hosts meanwhile. ``sync`` runs a start
    at once instead (tests)."""

    def __init__(self, sync: bool = False):
        from concurrent.futures import ThreadPoolExecutor
        self.sync = sync
        self.pool = None if sync else ThreadPoolExecutor(max_workers=8,
                                                         thread_name_prefix="launch")
        self.futures: dict = {}
        self.results: dict = {}

    def submit(self, name: str, fn) -> None:
        if self.sync:
            try:
                self.results[name] = (fn(), None)
            except Exception as e:  # noqa: BLE001 - reported by finished()
                self.results[name] = (None, e)
        else:
            self.futures[name] = self.pool.submit(fn)

    def pending(self, name: str) -> bool:
        return name in self.futures or name in self.results

    def finished(self) -> dict:
        """{host: (result, exception)} of the starts that ended since the last call."""
        for name, f in list(self.futures.items()):
            if f.done():
                del self.futures[name]
                e = f.exception()
                self.results[name] = (None if e else f.result(), e)
        out, self.results = self.results, {}
        return out

    def wait_all(self) -> dict:
        for f in self.futures.values():
            f.exception()
        return self.finished()


#: how often a running job's activity is read (seconds)
HANG_CHECK_S = 300


class Dispatcher:
    def __init__(self, state: dict, hosts: dict[str, H.Host], log=print, now=time.time,
                 launcher: Launcher | None = None, policy=None, tests=None):
        """``tests``: the connection to the C++ test host (testbridge.Bridge), if any."""
        from . import spending
        self.state, self.hosts, self.log, self.now = state, hosts, log, now
        self.launcher = launcher or Launcher(sync=True)
        self.tests = tests
        self.policy = policy if policy is not None else spending.load_policy()
        self._pace = None

    # -- spending (omega_transform.spending)
    def rented_hosts(self) -> list[H.Host]:
        return [h for h in self.hosts.values() if not h.free]

    def usage(self, host: H.Host) -> dict | None:
        from . import spending
        return spending.colab_usage(host) if host.backend == "colab" else None

    def run_minutes(self, host: H.Host, models: list[str]) -> float:
        """Estimated minutes of one run on ``host`` for the slowest of ``models``."""
        from . import gridstatus, spending
        if self._pace is None:
            self._pace = gridstatus.Pace(gridstatus.grid_results(self.state))
        known = [self._pace.by_model.get((host.label, m)) or self._pace.by_host.get(host.label)
                 for m in models]
        mins = [sum(k) / len(k) for k in known if k]
        return max(mins) if mins else spending.DEFAULT_RUN_MINUTES

    def hours_needed(self, starting: bool) -> dict[str, float]:
        """Hours each rented host still needs to finish what it has begun: they all
        spend the same balance. A job that starts no new runs needs less as its last
        runs go on. ``starting``: count the hosts asked for but not up yet, too."""
        from . import spending
        out = {}
        for host in self.rented_hosts():
            jobs = [v for _, v in self.running(host.name)]
            if jobs:
                hours = 0.0
                for v in jobs:
                    h = spending.MARGIN * self.run_minutes(host, v["models"]) / 60
                    if v.get("last_runs_since"):
                        h -= (self.now() - v["last_runs_since"]) / 3600
                    hours = max(hours, h, spending.SETUP_HOURS)  # never 0 while it runs
                out[host.name] = hours
            elif self.launcher.pending(host.name) and (starting or H.session_open(host)):
                minutes = self.hstate(host.name).get("asked_minutes",
                                                     spending.DEFAULT_RUN_MINUTES)
                out[host.name] = spending.SETUP_HOURS + minutes / 60
        return out

    # -- the C++ test host (omega_transform.testbridge)
    def cpp_examples(self) -> set[str]:
        return set((self.state.get("tests") or {}).get("examples") or ())

    def tests_down(self) -> float:
        """Minutes the C++ test host has been away; 0 when it is there or not needed."""
        return self.tests.down_minutes() if self.tests is not None else 0.0

    def serve_tests(self) -> None:
        """Connect the running jobs to the test host, and remember those it let wait: what
        they lack at their end is not their models' fault."""
        if self.tests is None:
            return
        cpp = self.cpp_examples()
        jobs = {j: v for j, v in self.running() if cpp & set(v["examples"])
                and v["host"] in self.hosts}
        self.tests.serve_jobs({j: self.hosts[v["host"]] for j, v in jobs.items()})
        if self.tests_down() > TESTS_DOWN_MINUTES:
            for v in jobs.values():
                v["tests_down"] = True
        server = self.tests.server
        self.state["test_status"] = {"up": self.tests.up, "waiting": server.waiting(),
                                     "why": "" if self.tests.up else server.why_down(),
                                     "down_minutes": round(self.tests_down(), 1),
                                     "at": self.now()}

    def startable(self, left: dict[str, list[str]]) -> dict[str, list[str]]:
        """Without the C and C++ examples while their test host is away."""
        if self.tests_down() <= TESTS_DOWN_MINUTES:
            return left
        cpp = self.cpp_examples()
        held = {m: [e for e in ex if e not in cpp] for m, ex in left.items()}
        return {m: ex for m, ex in held.items() if ex}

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
        sizes = dict(self.state.get("sizes", {}))
        for hs in self.state["hosts"].values():
            sizes.update(hs.get("installed", {}))
        done = done_runs(self.state)
        names = self.state["example_names"]
        done_before = {m: sum((m, names[e]) in done for e in examples) for m in models}
        args = self.job_args()
        if self.cpp_examples() & set(examples):
            from .testbridge import spool_dir
            args += ["--test-spool", spool_dir(host, job), "--test-give-up-minutes",
                     f"{self.state['tests']['give_up_minutes']:g}"]
        H.start_job(host, job, models, examples, args, log=self.log, sizes=sizes,
                    done=done_markers(self.state, models, examples))
        self.state["jobs"][job] = {"host": host.name, "models": models, "examples": examples,
                                   "done_before": done_before,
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
        try:
            exit_code = int((keep_dir(job) / "DONE").read_text().strip() or 1)
        except (OSError, ValueError):
            exit_code = None
        bad = self.unsuitable(info["host"])
        failures = self.state.setdefault("failures", {}).setdefault(info["host"], {})
        if exit_code == NO_SANDBOX:
            # The host's fault, not the models': no model-written code runs there.
            self.hstate(info["host"])["broken"] = (
                f"no sandbox (see {keep_dir(job)}/remote-bench.log); clear it with "
                f"`omega grid clear --host {info['host']}` once fixed")
            self.log(f"{info['host']}: job {job} found no sandbox there: no more jobs "
                     "for this host until it is cleared")
            return
        done = done_runs(self.state)
        names = self.state["example_names"]
        # The provider takes its machines back (Colab after 24 h at the latest), which
        # says nothing about the models. Only a job that brought no result at all counts
        # as failed: one of its models may have brought the machine down each time.
        taken_back = how == HOST_GONE and any(
            sum((m, names[e]) in done for e in info["examples"])
            > info.get("done_before", {}).get(m, 0) for m in info["models"])
        for m in info["models"]:
            v = verdicts.get(m)
            if v is not None and v.get("verdict") != "ok":
                bad[m] = f"{v.get('verdict')}: {v.get('reason', '')}"[:200]
            elif info.get("paused") or info.get("gave_way"):
                pass  # ended for a pause of its host or for other models: not its fault
            elif taken_back:
                pass  # the provider ended it, not the model
            elif info.get("tests_down"):
                pass  # its C and C++ runs could not be tested
            elif v is None and how == "done":
                bad[m] = "not available there (not installed, pull failed or no sandbox)"
            elif how != "done" or exit_code != 0:
                # The job failed for another reason (an error, a lost host): try again,
                # but not without end.
                failures[m] = failures.get(m, 0) + 1
                if failures[m] >= FAILURES_ALLOWED:
                    bad[m] = (f"{failures[m]} failed jobs (last: {how}, exit {exit_code}; "
                              f"see {keep_dir(job)}/remote-bench.log)")
            elif not info.get("stopping"):
                # Exited 0 with an ok model check, yet left the model without progress
                # (for instance, left out by the parallel scheduler): do not loop forever.
                after = sum((m, names[e]) in done for e in info["examples"])
                before = info.get("done_before", {}).get(m, 0)
                if after < len(info["examples"]) and after <= before:
                    failures[m] = failures.get(m, 0) + 1
                    if failures[m] >= FAILURES_ALLOWED:
                        bad[m] = (f"{failures[m]} jobs produced no runs "
                                  f"(see {keep_dir(job)}/remote-bench.log)")
            if m in bad:
                self.log(f"{info['host']}: {m} is unsuitable there ({bad[m]}); "
                         "it goes to another host")
        self.log(f"{info['host']}: job {job} {how}"
                 + (f" (exit {exit_code})" if exit_code else ""))
        host = self.hosts.get(info["host"])
        if (info.get("paused") or info.get("gave_way")) and host is not None:
            why = "for the pause" if info.get("paused") else "to make room"
            try:
                H.unload_models(host, info["models"])
                self.log(f"{host.name}: unloaded {', '.join(info['models'])} {why}")
            except (H.HostError, OSError, subprocess.TimeoutExpired) as e:
                self.log(f"{host.name}: unloading {why} failed: {e}")

    def _undo_failure(self, host_name: str, models: list[str]) -> None:
        """Undo the failure count added when a host was unreachable (not a model fault)."""
        failures = self.state.get("failures", {}).get(host_name, {})
        bad = self.state.get("unsuitable", {}).get(host_name, {})
        for m in models:
            if failures.get(m, 0) > 0:
                failures[m] -= 1
                if failures[m] <= 0:
                    failures.pop(m, None)
            if "given up (" in bad.get(m, ""):
                bad.pop(m, None)

    def reconcile_given_up(self, given_up: list[tuple[str, dict]]) -> None:
        """Check jobs previously given up while their host was unreachable (for instance,
        asleep): once the host answers again, collect any finished runs and either resume
        the job if its work is still needed, or end the leftover remote process so the
        host is not blocked by its own old benchmark."""
        for job, info in given_up:
            host = self.hosts.get(info["host"])
            if host is None:
                info["reconciled"] = True
                continue
            superseded = any(k != job and v["host"] == host.name
                             and v["started"] >= info["started"]
                             for k, v in self.state["jobs"].items())
            if superseded:
                if self.hstate(host.name).get("down_since"):
                    continue
                try:
                    H.sync(host, job, Path(self.state["results"]), keep_dir(job), log=self.log)
                except (H.HostError, OSError, subprocess.TimeoutExpired):
                    continue
                info["reconciled"] = True
                continue
            try:
                st = H.job_state(host, job)
            except (H.HostError, OSError, subprocess.TimeoutExpired) as e:
                st, why = "unreachable", str(e)
            else:
                why = ""
            if st == "unreachable":
                if "429" not in why and "Already-active SSH" not in why:
                    self.mark_up(host.name, False, why or st)
                continue
            if st == "gone":
                info["reconciled"] = True
                self.release(host)
                continue
            self.mark_up(host.name, True)
            hs = self.hstate(host.name)
            self.collect(job, info)
            if st in ("done", "lost"):
                try:
                    exit_code = int((keep_dir(job) / "DONE").read_text().strip() or 1)
                except (OSError, ValueError):
                    exit_code = None
                if st == "done" and exit_code == NO_SANDBOX:
                    self._undo_failure(host.name, info["models"])
                    hs["broken"] = (
                        f"no sandbox (see {keep_dir(job)}/remote-bench.log); clear it with "
                        f"`omega grid clear --host {host.name}` once fixed")
                    self.log(f"{host.name}: job {job} found no sandbox there: no more jobs "
                             "for this host until it is cleared")
                elif st == "done" and exit_code == 0:
                    done = done_runs(self.state)
                    names = self.state["example_names"]
                    made_progress = any(
                        sum((m, names[e]) in done for e in info["examples"])
                        > info.get("done_before", {}).get(m, 0)
                        or all((m, names[e]) in done for e in info["examples"])
                        for m in info["models"]
                    )
                    if made_progress or info.get("stopping"):
                        self._undo_failure(host.name, info["models"])
                    info["how"], info["ended"] = "done", self.now()
                info["reconciled"] = True
                hs.pop("busy", None)
                self.release(host)
                continue
            # st == "running": the job survived while the host was unreachable.
            self._undo_failure(host.name, info["models"])
            busy = {m for _, v in self.running() for m in v["models"]}
            left = missing_examples(self.state, done_runs(self.state))
            can_resume = (
                not hs.get("broken")
                and hs.get("paused") != "now"
                and len(self.running(host.name)) < host.slots
                and not (set(info["models"]) & busy)
                and any(m in left for m in info["models"])
            )
            if can_resume:
                info["state"], info["last_seen"] = "running", self.now()
                for k in ("ended", "how", "reconciled"):
                    info.pop(k, None)
                hs.pop("busy", None)
                self.log(f"{host.name}: job {job} still runs after coming back: "
                         f"resumed ({', '.join(info['models'])})")
                if hs.get("paused"):
                    self.pause_jobs()
                elif self.state.get("stopping"):
                    self.stop_all()
                elif not self.hung(host, job, info):
                    self.keep_within_limits(host, job, info)
            else:
                try:
                    H.kill_job(host, job)
                except (H.HostError, OSError, subprocess.TimeoutExpired) as e:
                    self.log(f"{host.name}: ending leftover job {job} failed: {e}")
                    continue
                self.collect(job, info)
                info["reconciled"] = True
                hs.pop("busy", None)
                self.log(f"{host.name}: ended leftover job {job} after coming back")
                self.release(host)

    def watch_jobs(self) -> None:
        given_up = [(j, v) for j, v in self.state["jobs"].items()
                    if v["state"] == "ended"
                    and str(v.get("how", "")).startswith("given up")
                    and not v.get("reconciled")]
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
            if st == "unreachable" and ("429" in why or "Already-active SSH" in why):
                # Colab admits one ssh connection at a time: someone else is connected,
                # the host is there. Not a sign of a lost host.
                info["last_seen"] = self.now()
                continue
            if st == "running":
                info["last_seen"] = self.now()
                self.mark_up(host.name, True)
                self.collect(job, info)
                if self.hung(host, job, info):
                    continue
                self.keep_within_limits(host, job, info)
            elif st in ("done", "lost"):
                info["last_seen"] = self.now()
                self.collect(job, info)
                self.finish(job, info, st)
                self.release(host)
            elif st == "gone":
                self.finish(job, info, HOST_GONE)
                self.release(host)
            else:
                self.mark_up(host.name, False, why or st)
                if (self.now() - info["last_seen"]) / 3600 > GRACE_HOURS:
                    self.finish(job, info, f"given up ({host.name} unreachable for "
                                           f"{GRACE_HOURS:g} h)")
        self.reconcile_given_up(given_up)

    def hung(self, host: H.Host, job: str, info: dict) -> bool:
        """End a job that has shown no activity (no file in its folder changed) for
        ``hang_minutes`` of the policy: copy its results, kill it, count a failure for
        its models, and stop a rented host. Checked every ``HANG_CHECK_S``."""
        from .jobwatch import job_progress
        if self.now() - info.get("activity_checked", 0) < HANG_CHECK_S:
            return False
        try:
            idle = job_progress(host, job).get("activity_s")
        except (H.HostError, OSError, ValueError, subprocess.TimeoutExpired) as e:
            self.log(f"{host.name}: cannot read the activity of {job}: {e}")
            return False
        info["activity_checked"], info["idle_s"] = self.now(), idle
        limit = self.policy.hang_minutes * 60
        if idle is None or idle <= limit:
            return False
        self.log(f"{host.name}: no activity in {job} for {idle / 60:.0f} min "
                 f"(limit {self.policy.hang_minutes:g}): ending the job")
        try:
            H.kill_job(host, job)
        except (H.HostError, OSError, subprocess.TimeoutExpired) as e:
            self.log(f"{host.name}: killing {job} failed: {e}")
        self.collect(job, info)
        self.finish(job, info, f"hung (no activity for {idle / 60:.0f} min)")
        self.release(host)
        return True

    def keep_within_limits(self, host: H.Host, job: str, info: dict) -> None:
        """A rented host: no new runs once the budget, the [rented] policy or the
        optional ``max_hours`` is reached; an hour past ``max_hours`` it is stopped
        whatever runs."""
        if host.free:
            return
        from . import spending
        started = H.session_open(host) or info["started"]
        hours = (self.now() - started) / 3600
        usage = self.usage(host)
        rate = spending.rate_of(host, usage)
        if rate and rate != host.cost_per_hour:
            H.set_session_rate(host, rate)  # the provider's measured rate, for the month count
        why = None
        if H.over_budget(host):
            why = "its own budget is spent"
        elif host.max_hours is not None and hours >= host.max_hours:
            why = f"max_hours ({host.max_hours:g} h) reached"
        else:
            why = spending.must_wind_down(self.policy, self.rented_hosts(), usage, host,
                                          self.run_minutes(host, info["models"]),
                                          now=self.now(),
                                          others=self.hours_needed(starting=False))
            if why is None and info.get("tests_down") and self.tests_down() > \
                    self.state["tests"]["give_up_minutes"] / 2:
                why = "the C++ test host is away, and this host costs money"
        if why and not info.get("stopping"):
            self.log(f"{host.name}: {why}: no new runs in {job}; the run in progress finishes")
            H.stop_job(host, job)
            info["stopping"], info["last_runs_since"] = True, self.now()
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
                return
            if host.backend == "colab":
                for other, hs in self.state["hosts"].items():
                    h = self.hosts.get(other)
                    if h is not None and h.backend == "colab" and hs.pop("refused", None):
                        hs.pop("unavailable_until", None)

    # -- step 2: new jobs
    def plan(self) -> None:
        if self.state.get("stopping"):
            return
        done = done_runs(self.state)
        left = self.startable(missing_examples(self.state, done))
        busy = {m for _, v in self.running() for m in v["models"]}
        waiting = sorted((m for m in left if m not in busy),
                         key=lambda m: -priority(self.state, m))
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
                m = pick_for_free_host(offer, waiting, need, self.unsuitable(host.name),
                                       self.state.get("priority"))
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
        if hs.get("broken") or hs.get("paused"):
            return None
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
            if hs.get("busy") != "Ollama does not answer":
                self.log(f"{host.name}: Ollama does not answer; no jobs until it does")
            hs["busy"] = "Ollama does not answer"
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
        sizes = dict(self.state.get("sizes", {}))
        for other in self.state["hosts"].values():
            sizes.update(other.get("installed", {}))
        return Offer(host.name, cap, info.get("models", {}), host.pull,
                     info.get("disk_free_gb"), sizes)

    def plan_rented(self, waiting: list[str], left: dict[str, list[str]],
                    need: dict[str, float | None]) -> None:
        """The models no free host can run go to rented hosts. Every rented host that
        could take one of them is asked for at once, in the background; whichever comes
        up first takes the waiting models it holds (the cheapest first, when several
        came up), and one that comes up with nothing left is stopped at once."""
        now = self.now()
        free_info = {}
        for name, hs in self.state["hosts"].items():
            host = self.hosts.get(name)
            if host is None or not host.free:
                continue
            down = hs.get("down_since")
            if down and (now - down) / 3600 > DOWN_IGNORED_HOURS:
                continue
            if hs.get("paused"):
                continue
            free_info[name] = hs
        orphans = [m for m in waiting
                   if not free_host_could_run(m, free_info, need.get(m), self.state["unsuitable"])]
        # [rented] speed_up: the models a free host could run later, but none takes now,
        # may go to a rented host too; the largest first (the slowest on a free host).
        extras = []
        if getattr(self.policy, "speed_up", False):
            extras = sorted((m for m in waiting if m not in orphans and need.get(m) is not None),
                            key=lambda m: (-priority(self.state, m), -need[m]))
        rented = sorted((h for h in self.hosts.values()
                         if not h.free and h.name in self.state["hosts"]),
                        key=lambda h: h.cost_per_hour)
        largest = max((float(h.options.get("gpu_gb") or 0) for h in rented), default=0.0)

        def fitting(host: H.Host, models: list[str]) -> list[str]:
            gpu = float(host.options.get("gpu_gb") or 0)
            bad = self.unsuitable(host.name)
            # A model of unknown size goes only to the largest GPU: a smaller one would
            # be started for nothing if it does not fit.
            out = [m for m in models if m not in bad and (
                (need.get(m) is None and gpu >= largest) or
                (need.get(m) is not None and (not gpu or need[m] <= gpu - 1)))]
            # With speed_up, the models a free host could run fill up the room the
            # others leave on the GPU: one round of lanes, so the session ends soon and
            # leaves the rest to the free hosts.
            if gpu and extras:
                room = gpu - 1 - sum(need.get(m) or 0 for m in out)
                taken = {m for _, v in self.running() for m in v["models"]}
                for m in extras:
                    if m not in bad and m not in out and m not in taken and need[m] <= room:
                        out.append(m)
                        room -= need[m]
            return out

        orphans = self.use_started(rented, orphans, left, fitting)
        # 2. ask every idle rented host that could take a waiting model
        for host in rented:
            hs = self.hstate(host.name)
            if (self.running(host.name) or self.launcher.pending(host.name)
                    or hs.get("broken") or hs.get("paused")
                    or hs.get("unavailable_until", 0) > now
                    or H.over_budget(host)):
                continue
            bundle = fitting(host, orphans)
            if not bundle:
                continue
            from . import spending
            minutes = self.run_minutes(host, bundle)
            ok, why = spending.may_start(self.policy, self.rented_hosts(), self.usage(host),
                                         host, minutes, now=now,
                                         others=self.hours_needed(starting=True))
            if not ok:
                if hs.get("held") != why:
                    self.log(f"{host.name}: not asked for: {why}")
                hs["held"] = why
                continue
            hs.pop("held", None)
            hs["asked_minutes"] = minutes
            sped = [m for m in bundle if m not in orphans]
            self.log(f"{host.name}: asking for it, for {len(bundle)} model(s)"
                     + (f" ({len(sped)} to speed up)" if sped else " no free host can run")
                     + f": {', '.join(bundle)}")
            self.launcher.submit(host.name, lambda h=host: self.launch(h))
        if self.launcher.sync:
            self.use_started(rented, orphans, left, fitting)

    def use_started(self, rented: list[H.Host], orphans: list[str],
                    left: dict[str, list[str]], fitting) -> list[str]:
        """Hosts whose start ended: the cheapest that came up takes the models it holds
        first. Returns the models still waiting."""
        now = self.now()
        started = self.launcher.finished()
        for host in rented:
            if host.name not in started:
                continue
            commit, err = started[host.name]
            hs = self.hstate(host.name)
            hs["tries"], hs["last_try"] = hs.get("tries", 0) + 1, now
            if isinstance(err, H.Unavailable):
                colab_busy = (getattr(err, "refused", False) and
                              any(h.backend == "colab" and self.running(h.name) for h in rented))
                wait = REFUSED_MINUTES if colab_busy else RETRY_MINUTES
                hs["unavailable_until"] = now + wait * 60
                if colab_busy:
                    hs["refused"] = True
                else:
                    hs.pop("refused", None)
                self.log(f"{host.name}: {err}; asking again in {wait:g} min")
                continue
            hs.pop("refused", None)
            if err is not None:
                self.log(f"{host.name}: starting failed: {err}")
                hs["unavailable_until"] = now + FAILED_MINUTES * 60
                self.safe_down(host)
                continue
            hs["code"] = commit
            bundle = fitting(host, orphans)
            if not bundle:
                self.log(f"{host.name}: up, but nothing is left for it: stopping it")
                self.safe_down(host)
                continue
            examples = sorted({e for m in bundle for e in left[m]},
                              key=self.state["examples"].index)
            try:
                self.start(host, bundle, examples)
            except (H.HostError, OSError, subprocess.TimeoutExpired) as e:
                self.log(f"{host.name}: starting the job failed: {e}")
                hs["unavailable_until"] = now + FAILED_MINUTES * 60
                self.safe_down(host)
                continue
            orphans = [m for m in orphans if m not in bundle]
        return orphans

    def launch(self, host: H.Host) -> str:
        """Start a rented host and copy the code there (in the background)."""
        H.up(host, log=lambda line: self.log(f"{host.name}: {line}"), tries=1)
        try:
            return H.upload_code(host, Path(self.state["repo"]), self.state["commit"],
                                 log=self.log)
        except BaseException:
            self.safe_down(host)
            raise

    def safe_down(self, host: H.Host) -> None:
        try:
            H.down(host, log=self.log)
        except H.HostError as e:
            self.log(f"!!! {e}")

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

    def pause_jobs(self) -> None:
        """The jobs of a paused host: no new runs (the running ones finish), or, with
        ``pause --now`` or ``stop --now``, end at once; the models' missing runs go back into the queue."""
        for job, info in self.running():
            how = "now" if self.state.get("stopping") == "now" else \
                self.state["hosts"].get(info["host"], {}).get("paused")
            host = self.hosts.get(info["host"])
            if not how or host is None or info.get("paused") == how:
                continue
            try:
                if how == "now":
                    H.kill_job(host, job)
                elif not info.get("stopping"):
                    H.stop_job(host, job)
            except (H.HostError, OSError, subprocess.TimeoutExpired) as e:
                self.log(f"{host.name}: pausing {job} failed: {e}")
                continue
            info["paused"], info["stopping"] = how, True
            self.log(f"{host.name}: {job} " + ("ended as asked" if how == "now" else
                                                "starts no new runs (pause)"))

    def make_room(self) -> None:
        """A model set to ``last`` while it runs on a free host: its job starts no new
        runs (``--now``: ends at once) when a model of a higher priority waits that the
        host could take. Jobs on rented hosts go on: ending one wastes its setup."""
        asked = self.state.pop("give_way", None)
        if not asked:
            return
        left = missing_examples(self.state, done_runs(self.state))
        busy = {m for _, v in self.running() for m in v["models"]}
        measured, sizes = measured_need(self.state), dict(self.state.get("sizes", {}))
        for hs in self.state["hosts"].values():
            sizes.update(hs.get("installed", {}))
        failed = {}
        for job, info in self.running():
            host = self.hosts.get(info["host"])
            if host is None or not host.free or info.get("gave_way") \
                    or not all(m in asked for m in info["models"]):
                continue
            there = {host.name: self.hstate(host.name)}
            level = max(priority(self.state, m) for m in info["models"])
            if not any(m not in busy and priority(self.state, m) > level and
                       free_host_could_run(m, there, need_gb(m, measured, sizes),
                                           self.state["unsuitable"]) for m in left):
                self.log(f"{host.name}: {job} goes on: no other model waits for this host")
                continue
            now = any(asked[m] == "now" for m in info["models"])
            try:
                (H.kill_job if now else H.stop_job)(host, job)
            except (H.HostError, OSError, subprocess.TimeoutExpired) as e:
                self.log(f"{host.name}: stopping {job} failed, trying again: {e}")
                failed.update({m: asked[m] for m in info["models"]})
                continue
            info["gave_way"], info["stopping"] = True, True
            self.log(f"{host.name}: {job} " + ("ended" if now else "starts no new runs")
                     + " to make room for other models")
        if failed:
            self.state["give_way"] = failed

    def tick(self) -> None:
        apply_requests(self.state, take_requests(), log=self.log)
        self.pause_jobs()
        self.make_room()
        self.watch_jobs()
        self.serve_tests()  # the jobs that ended no longer hold a connection
        if self.state.get("stopping"):
            self.stop_all()
        else:
            self.plan()
        self.serve_tests()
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


def cleanup(state: dict, hosts: dict[str, H.Host], log=print) -> None:
    """Stop any rented host of this grid that has no running job: left over from a
    dispatcher that ended while the host was starting, it would only cost."""
    busy = {v["host"] for v in state["jobs"].values() if v["state"] == "running"}
    for name, host in hosts.items():
        if host.free or name in busy:
            continue
        try:
            if host.backend == "colab" and H.colab_session_alive(host):
                log(f"{name}: running without a job: stopping it")
                H.down(host, log=log)
        except H.HostError as e:
            log(f"!!! {e}")


#: the byte locked on Windows (beyond the pid written at the start of the file)
LOCK_BYTE = 1 << 20


def dispatcher_pid() -> int | None:
    """The pid of the running `omega grid run`, or None when none runs. The lock file
    keeps the pid of the last dispatcher after it ends, so the process is checked too."""
    try:
        with open(grid_dir() / "grid.lock", encoding="utf-8", errors="replace") as f:
            pid = int(f.read(32).strip() or 0)
    except (OSError, ValueError):
        return None
    if pid <= 0:
        return None
    if os.name == "nt":
        # The command line, empty when no such process runs (tasklist does not show it).
        cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command",
               f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine"]
    else:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return None
        except PermissionError:
            pass
        cmd = ["ps", "-o", "command=", "-p", str(pid)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return pid if "grid" in p.stdout and "run" in p.stdout else None  # not a reused pid


def lock_dispatcher():
    """Hold the dispatcher lock for the life of the process, or raise: two dispatchers
    would start the same jobs and rented hosts twice. The lock is the operating system's
    (released when the process ends, however it ends)."""
    path = grid_dir() / "grid.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+")
    try:
        if os.name == "nt":
            import msvcrt
            # A locked byte can be neither read nor written on Windows: lock one far
            # behind the pid, so the pid stays writable here and readable for others.
            f.seek(LOCK_BYTE)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.seek(0)
        other = f.read().strip()
        f.close()
        raise H.HostError(f"another `omega grid run` is running (pid {other or '?'}); "
                          "stop it first")
    f.seek(0)
    f.truncate()
    f.write(str(os.getpid()))
    f.flush()
    return f


def run_loop(every_minutes: float, once: bool, log=print, skip_confirmation: bool = False,
             confirm=None) -> int:
    import signal
    from . import spending
    lock = lock_dispatcher()  # noqa: F841 - held until the process ends
    state = load_state()
    rented = [h for n, h in H.load_hosts().items() if n in state["hosts"] and not h.free]
    ask = confirm or spending.confirm
    if rented and not state.get("stopping") and \
            not ask(spending.load_policy(), rented, skip_confirmation):
        # Not approved: no rented host may go on costing unattended either.
        hosts = {h.name: h for h in rented}
        d = Dispatcher(state, hosts, log=log)
        for job, info in d.running():
            if info["host"] in hosts:
                log(f"{info['host']}: costs not approved: copying the results of {job} and "
                    "stopping the host")
                d.collect(job, info)
                info.update(state="ended", ended=time.time(), how="costs not approved")
                d.safe_down(hosts[info["host"]])
        save_state(state)
        return 3

    def as_exit(signum, frame):
        raise SystemExit(128 + signum)
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):  # Windows has no SIGHUP
            signal.signal(getattr(signal, name), as_exit)
    awake = None
    if shutil.which("caffeinate"):  # a sleeping Mac could neither dispatch nor stop hosts
        awake = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    launcher = Launcher(sync=once)
    state = load_state()
    cleanup(state, {n: h for n, h in H.load_hosts().items() if n in state["hosts"]}, log)
    tests = opened = None
    try:
        while True:
            state = load_state()
            state["dispatcher"] = {"pid": os.getpid(), "requests": REQUESTS}
            hosts = {n: h for n, h in H.load_hosts().items() if n in state["hosts"]}
            wanted = (state.get("tests"), state["commit"])  # `grid code` or new settings
            if wanted != opened:
                if tests is not None:
                    tests.close()
                tests, opened = open_bridge(state, log), wanted
            d = Dispatcher(state, hosts, log=log, launcher=launcher, tests=tests)
            d.tick()
            if once:
                return 0
            if d.finished() and not launcher.futures:
                log("grid finished: nothing left that a host can run")
                return 0
            # A short pause while rented hosts are starting: one that comes up is used
            # (or stopped) within a minute, not only at the next regular pass.
            pause = every_minutes * 60
            end = time.monotonic() + pause
            while time.monotonic() < end:
                time.sleep(min(5.0, max(0.0, end - time.monotonic())))
                if any(f.done() for f in launcher.futures.values()) or \
                        requests_path().exists():  # asked for something: do it now
                    break
    finally:
        if tests is not None:
            tests.close()
        # Hosts still starting: wait for them, and stop those that came up without a job.
        state = load_state()
        hosts = {n: h for n, h in H.load_hosts().items() if n in state["hosts"]}
        for name, (_, err) in launcher.wait_all().items():
            if err is None and name in hosts:
                log(f"{name}: came up as the dispatcher ends: stopping it")
                try:
                    H.down(hosts[name], log=log)
                except H.HostError as e:
                    log(f"!!! {e}")
        if awake is not None:
            awake.terminate()


def default_examples(repo: Path) -> list[str]:
    """Every example except ``toy``, as paths relative to the repository."""
    return sorted(p.parent.relative_to(repo).as_posix()
                  for p in (repo / "examples").glob("*/omega.toml") if p.parent.name != "toy")


def elsewhere(state: dict) -> int:
    """How many runs of this grid only lack a test on its C++ test host."""
    return len(done_runs({**state, "tests": None}) - done_runs(state)) if \
        state.get("tests") else 0


def stamped(line: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S ") + line, flush=True)


def main(a) -> int:
    log = stamped
    try:
        if a.action == "init":
            from .benchconfig import load_benchmark
            cfg = load_benchmark()
            repo = Path(a.repo).resolve()
            models = list(a.models or [])
            if a.models_file:
                models += [x.strip() for x in Path(a.models_file).read_text().splitlines()
                           if x.strip() and not x.lstrip().startswith("#")]
            models = models or cfg.models
            if not models:
                raise H.HostError("no models: run `omega bench setup`, or pass --models or "
                                  "--models-file")
            examples = a.examples or cfg.problems or default_examples(repo)
            gone = [e for e in examples if not (repo / e / "omega.toml").is_file()]
            if gone:
                raise H.HostError(f"no such problem in {repo}: {', '.join(gone)}")
            tests = test_settings(repo, a.cpp_test_host or cfg.cpp_test_host, examples, cfg,
                                  log=log)
            state = init(repo, models, examples,
                         cfg.answers if a.answers is None else a.answers,
                         cfg.patience if a.patience is None else a.patience,
                         a.hosts or cfg.hosts or None,
                         Path(a.results), a.bench_args or [], force=a.force, tests=tests)
            print(status_text(state, H.load_hosts()))
            if tests:
                from .testhost import describe
                print(f"C and C++ programs of every model are timed on {tests['host']} "
                      f"({describe(tests['machine'])})")
                again = elsewhere(state)
                if again:
                    print(f"{again} earlier run(s) of these models were timed on other "
                          "machines and run again: their gains do not compare")
        elif a.action == "run":
            return run_loop(a.every_minutes, a.once, log=log,
                            skip_confirmation=a.skip_cost_confirmation,
                            confirm=(lambda *_: True) if a.costs_approved else None)
        elif a.action == "status":
            from . import gridstatus
            if a.watch:
                return gridstatus.watch(a.watch, live=not a.no_live, all_models=a.all)
            print(gridstatus.report(load_state(), H.load_hosts(), live=not a.no_live,
                                    colour=gridstatus.use_colour(), all_models=a.all))
        elif a.action == "add":
            load_state()  # a grid must exist
            if not a.models:
                raise H.HostError("name the models: grid add --models M [M ...]")
            sizes = {}
            for m in a.models:
                size = a.size_gb if a.size_gb else registry_size_gb(m)
                if size:
                    sizes[m] = size
            request({"add": a.models, "sizes": sizes}, log=print)
            print("added: " + ", ".join(f"{m} ({sizes[m]:g} GB)" if m in sizes else
                                       f"{m} (size unknown)" for m in a.models))
        elif a.action == "code":
            state = load_state()
            commit, _ = H.archive(Path(state["repo"]))
            request({"commit": commit}, log=print)
            print(f"grid code: {state['commit']} -> {commit} (the committed HEAD; hosts get it "
                  "with their next job)")
        elif a.action == "clear":
            load_state()
            if not a.host:
                raise H.HostError("name the host: grid clear --host H [--models M ...]")
            request({"clear": {"host": a.host, "models": a.models or []}}, log=print)
        elif a.action == "priority":
            if not a.models or not a.to:
                raise H.HostError("name the models and the place: grid priority --models M "
                                  "[M ...] --to first|normal|last")
            models = find_models(load_state(), a.models)
            request({"priority": {"models": models, "to": a.to, "now": a.now}}, log=print)
            print(f"{', '.join(models)}: priority {a.to}")
        elif a.action in ("pause", "resume"):
            load_state()
            if not a.host:
                raise H.HostError(f"name the host: grid {a.action} --host H")
            if a.action == "pause":
                request({"pause": {"host": a.host, "now": a.now}}, log=print)
                print(f"{a.host}: no new jobs; " + (
                    "its running job ends now (finished runs are kept)" if a.now else
                    "its running job finishes the runs it has started, then ends"))
            else:
                request({"resume": a.host}, log=print)
        elif a.action == "stop":
            load_state()
            request({"stop": True}, log=print)
            print("stopping: running jobs finish their current runs; rented hosts are "
                  "stopped by `omega grid run` once their jobs end")
    except H.HostError as e:
        print(f"error: {e}")
        return 2
    return 0
