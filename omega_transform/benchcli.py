# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""``omega bench``: one command for the whole benchmark.

``setup`` asks what to benchmark and where, ``start`` runs it in the background on every
host of the configuration, and ``status``, ``pause``, ``resume``, ``stop`` and ``log``
manage it. Without a command it says what is going on and what to do next. The work is done
by the modules behind ``omega configure``, ``omega grid`` and ``omega test-host``; those
commands stay for scripts and for details this one leaves out.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from . import grid as G
from . import hosts as H
from .benchconfig import EACH, HERE, BenchmarkConfig, has_table, load_benchmark

#: the commands by purpose, as the help shows them: name, help
GROUPS = (
    ("Set up", (
        ("setup", "choose hosts, problems, models and the C++ test host, with a suggestion "
                  "for everything"),
        ("hosts", "your hosts and what each is doing"),
        ("check", "whether a machine is suited to time the C and C++ programs"))),
    ("Run", (
        ("start", "start the benchmark in the background, or continue it"),
        ("status", "progress, hosts, running and waiting models, and when it will be done"),
        ("log", "what happened lately"),
        ("pause", "give one host, or all, no new jobs"),
        ("resume", "use a paused host, or all of them, again"),
        ("stop", "end the benchmark; `start` continues it later"))),
    ("Change", (
        ("add", "add models to the benchmark"),
        ("priority", "run models before or after the others"))),
    ("Look", (
        ("results", "the ranking so far"),)),
    ("By hand", (
        ("run", "compare models on this machine only, in this terminal (the grid's jobs use "
                "this too)"),)),
)
HELP = {name: text for _, group in GROUPS for name, text in group}

EXAMPLES = """\
examples:
  omega bench setup                 answer a few questions (Enter takes the suggestion)
  omega bench start                 run it in the background; you can close the terminal
  omega bench status --watch        follow the progress
  omega bench pause lab             keep a host free; `resume lab` uses it again
  omega bench stop                  end after the running runs (--now: at once)
"""

LOG_KEEP_BYTES = 5_000_000  # a longer log becomes bench.log.old at the next start
START_WAIT_S = 20.0         # how long `start` waits for the background process to report


def grouped(groups) -> str:
    """The commands of a parser by purpose, for its help."""
    width = max(len(n) for _, g in groups for n, _ in g) + 2
    return "\n\n".join(f"{title}:\n" + "\n".join(f"  {n:<{width}}{text}" for n, text in g)
                       for title, g in groups)


def me(command: str) -> str:
    """``command`` the way the user started this program."""
    prog = "omega" if Path(sys.argv[0]).stem == "omega" else "python3 -m omega_transform"
    return f"{prog} {command}"


def add_parsers(bench: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    """The commands of ``omega bench``; ``run`` gets its many options from the caller."""
    bench.formatter_class = argparse.RawDescriptionHelpFormatter
    bench.usage = "omega bench [COMMAND] [options]"
    bench.description = ("Benchmark models on your hosts. Without a command: what is going on, "
                         "and what to do next.\n\n" + grouped(GROUPS))
    bench.epilog = EXAMPLES + "\n`omega bench COMMAND --help` explains a command's options."
    bench.set_defaults(fn=overview)
    sub = bench.add_subparsers(dest="bench_cmd", metavar="COMMAND", help=argparse.SUPPRESS)
    ps = {name: sub.add_parser(name, help=text, prog=f"omega bench {name}",
                               description=text[:1].upper() + text[1:] + ".")
          for name, text in HELP.items()}
    for name, fn in (("setup", setup), ("hosts", hosts), ("check", check), ("start", start),
                     ("status", status), ("log", show_log), ("pause", pause),
                     ("resume", resume), ("stop", stop), ("add", add),
                     ("priority", set_priority), ("results", results)):
        ps[name].set_defaults(fn=guarded(fn))
    setup_options(ps["setup"])
    p = ps["check"]
    p.add_argument("host", nargs="?", help="'here' or a configured host (default: the "
                   "configured C++ test host)")
    p.add_argument("--examples", nargs="+", help="C or C++ problem directories to time "
                   "(default: all examples)")
    p.add_argument("--timings", type=int, default=4, help="how often each program is timed")
    p = ps["start"]
    p.add_argument("--repo", default=".", help="repository with the problems; the hosts run "
                   "its committed code")
    which = p.add_mutually_exclusive_group()
    which.add_argument("--new", action="store_true", help="when your configuration changed "
                       "since the last start: use it, without asking")
    which.add_argument("--keep", action="store_true", help="... go on with the old settings, and "
                       "with the old version of the code, without asking")
    p.add_argument("--foreground", action="store_true",
                   help="stay in this terminal and show the log")
    p.add_argument("--every-minutes", type=float, default=5.0, metavar="N",
                   help="pause between looks at the hosts (default 5)")
    p.add_argument("--skip-cost-confirmation", action="store_true",
                   help="use rented hosts without asking for approval of their costs")
    p = ps["status"]
    p.add_argument("-w", "--watch", type=float, nargs="?", const=60.0, metavar="SECONDS",
                   help="refresh every SECONDS (default 60) until Ctrl-C")
    p.add_argument("--all", action="store_true", help="also list the finished models")
    p.add_argument("--no-live", action="store_true",
                   help="do not ask the hosts for the progress of the running runs")
    p = ps["log"]
    p.add_argument("-n", "--lines", type=int, default=30, help="how many lines to show")
    p.add_argument("-f", "--follow", action="store_true", help="go on showing new lines")
    for name in ("pause", "resume"):
        ps[name].add_argument("host", nargs="*", help="host names (default: all)")
    for name in ("pause", "stop"):
        ps[name].add_argument("--now", action="store_true",
                              help="end the running runs at once; they are repeated later "
                                   "(default: let them finish)")
    p = ps["add"]
    p.add_argument("models", nargs="+", metavar="MODEL", help="Ollama model names")
    p.add_argument("--size-gb", type=float, help="their download size, where the Ollama "
                   "registry does not know it (hf.co/ tags)")
    p = ps["priority"]
    p.add_argument("to", choices=["first", "normal", "last"],
                   help="first: before all others; last: after them; normal: the largest that "
                        "fits goes first")
    p.add_argument("models", nargs="+", metavar="MODEL",
                   help="models (a unique part of the name is enough)")
    p.add_argument("--now", action="store_true", help="last: end their running job at once")
    p = ps["results"]
    p.add_argument("--results", metavar="DIR", help="result files (default: those of the "
                   "benchmark, else bench/results)")
    p.add_argument("--all", action="store_true", help="every model (default: the best 20)")
    return ps


def setup_options(p: argparse.ArgumentParser) -> None:
    """Also those of ``omega configure``, which is the same."""
    p.add_argument("--yes", action="store_true",
                   help="ask nothing: keep what the file says and take the defaults for the "
                        "rest (needed when no terminal can ask)")
    p.add_argument("--print", dest="print_only", action="store_true",
                   help="show the file that would be written, and write nothing")
    p.add_argument("--repo", default=".", help="repository with the examples to list")
    p.add_argument("--base-url", help="Ollama server (default http://localhost:11434)")


def guarded(fn):
    """A problem with the setup is a message, not a traceback."""
    def call(a) -> int:
        try:
            return fn(a) or 0
        except H.HostError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    return call


def old_form(argv: list[str]) -> list[str]:
    """``omega bench --models ...``, as before there were commands: ``omega bench run``."""
    if argv[:1] == ["bench"] and len(argv) > 1 and argv[1].startswith("-") \
            and argv[1] not in ("-h", "--help"):
        return ["bench", "run", *argv[1:]]
    return argv


# ---------------------------------------------------------------- what is there

def current() -> dict | None:
    """The state of the benchmark set up last, or None."""
    return G.load_state() if G.state_path().exists() else None


def running_jobs(state: dict) -> list[dict]:
    return [v for v in state["jobs"].values() if v["state"] == "running"]


def progress(state: dict) -> tuple[int, int, int]:
    """Runs done, runs in all, models that still lack some."""
    left = G.missing_examples(state, G.done_runs(state))
    total = len(state["models"]) * len(state["examples"])
    return total - sum(map(len, left.values())), total, len(left)


def why_idle(state: dict) -> str:
    """Why no host has a job now, as far as the hosts say."""
    why = [f"{n}: {text}" for n, hs in state["hosts"].items() if (text := cannot_now(hs))]
    return "".join(f"\n  {line}" for line in why)


def cannot_now(hs: dict) -> str:
    """Why a host takes no job now; empty when nothing speaks against it."""
    if hs.get("paused"):
        return "paused"
    if hs.get("broken"):
        return f"cannot be used: {str(hs['broken'])[:60]}"
    if hs.get("down_since"):
        return "not reachable"
    return f"busy ({hs['busy']})" if hs.get("busy") else ""


def steps(*rows: tuple[str, str]) -> str:
    rows = tuple((me(c), text) for c, text in rows)
    width = max(len(c) for c, _ in rows) + 3
    return "\n".join(f"  {c:<{width}}{text}" for c, text in rows)


def overview(a=None) -> int:
    try:
        state, chosen = current(), load_benchmark()
        known = H.load_hosts()
    except H.HostError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    more = f"\nAll commands: {me('bench --help')}"
    if state is None:
        if known and chosen.models:
            print("Set up, not started yet.\n\n" + steps(
                ("bench start", "run it in the background"),
                ("bench setup", "change hosts, problems or models")) + "\n" + more)
        else:
            print("Nothing is set up yet.\n\n" + steps(
                ("bench setup", "answer a few questions: hosts, problems, models"),
                ("bench start", "then run it in the background")) + "\n" + more)
        return 0
    done, total, waiting = progress(state)
    jobs, pid = running_jobs(state), G.dispatcher_pid()
    where = ", ".join(sorted({v["host"] for v in jobs}))
    print(f"{done} of {total} runs done" + (f", {waiting} model(s) to go" if waiting else "")
          + ".")
    if pid and state.get("stopping"):
        print(f"Stopping: it waits for the running jobs on {where}." if jobs else "Stopping.")
        rows = [("bench status", "what still runs"), ("bench start", "go on after all")]
    elif pid:
        print("Running" + (f", with jobs on {where}." if jobs else
                           "; no job at the moment." + why_idle(state)))
        rows = [("bench status --watch", "follow it"),
                ("bench pause [HOST]", "no new jobs, on one host or all"),
                ("bench stop", "end it after the running runs")]
    elif waiting:
        print("Not running." + (f" Its last jobs, on {where}, may still go on there."
                                if jobs else ""))
        rows = [("bench start", "continue"), ("bench setup", "change what it does")]
    else:
        print("Finished.")
        rows = [("bench results", "the ranking"), ("bench add MODEL", "benchmark more models")]
    print("\n" + steps(*rows) + "\n" + more)
    return 0


# ---------------------------------------------------------------- set up

def setup(a) -> int:
    from .configure import main
    return main(a)


def check(a) -> int:
    from .testcheck import main
    return main(a.host, [Path(e) for e in a.examples] if a.examples else None, a.timings)


def hosts(a=None) -> int:
    from .gridstatus import Style, table, use_colour
    known, state, cfg = H.load_hosts(), current(), load_benchmark()
    if not known:
        print(f"No hosts yet: {me('bench setup')} adds them.")
        return 0
    there = (state or {}).get("hosts", {})
    jobs = {v["host"]: v for v in running_jobs(state)} if state else {}
    tests = ((state or {}).get("tests") or {}).get("host") or (
        EACH if state else cfg.cpp_test_host)
    rows = []
    for name, h in known.items():
        hs = there.get(name, {})
        if state is not None and name not in there:
            now = "times the C and C++ programs" if name == tests else "not used"
        elif name in jobs:
            now = "running " + ", ".join(jobs[name]["models"][:3]) + (
                " ..." if len(jobs[name]["models"]) > 3 else "")
        else:
            now = cannot_now(hs) or "idle"
        if name in jobs and hs.get("paused"):
            now += "; then paused"
        rows.append([name, h.label if h.label != name else "", h.backend,
                     "free" if h.free else "rented", now])
    print("\n".join(table(["HOST", "NAME", "REACHED BY", "COST", "NOW"], rows, set(),
                          Style(use_colour()))))
    print("C and C++ programs are timed on " + machine_text(tests) + ".")
    return 0


# ---------------------------------------------------------------- start

def wanted(repo: Path, cfg: BenchmarkConfig, state: dict | None) -> dict:
    """What the configuration asks for, in the form of the grid state."""
    from .config import load_config
    known = H.load_hosts()
    examples = cfg.problems or G.default_examples(repo)
    gone = [e for e in examples if not (repo / e / "omega.toml").is_file()]
    if gone:
        raise H.HostError(f"no such problem in {repo}: {', '.join(gone)}")
    chosen = cfg.hosts or sorted(known)
    missing = [h for h in chosen if h not in known]
    if missing:
        raise H.HostError(f"unknown hosts: {', '.join(missing)} (see {H.user_config_path()})")
    added = (state or {}).get("added", [])  # by `add`, without changing the file
    models = list(dict.fromkeys([*cfg.models, *added])) if cfg.models else \
        list((state or {}).get("models", []))
    return {"models": models, "examples": examples,
            "example_names": {e: load_config(repo / e).name for e in examples},
            "hosts": chosen, "answers": cfg.answers, "patience": cfg.patience}


def machine_text(test_host: str) -> str:
    return {EACH: "each model's own host", HERE: "this machine"}.get(test_host, test_host)


def changes(state: dict, new: dict, repo: Path, cfg: BenchmarkConfig) -> dict[str, str]:
    """What differs between a benchmark and the configuration: {setting: text}."""
    out = {}
    paused = {n for n, hs in state["hosts"].items() if hs.get("paused")}
    for key, what in (("models", "models"), ("examples", "problems"), ("hosts", "hosts")):
        plus = [x for x in new[key] if x not in state[key]]
        minus = [x for x in state[key] if x not in new[key]
                 and not (key == "hosts" and x in paused)]
        if plus or minus:
            out[key] = f"{what}: " + "; ".join(
                f"{verb} {', '.join(names)}" for verb, names in
                (("add", plus), ("leave out", minus)) if names)
    done = {(m, x) for m, x in G.done_runs(state) if m in new["models"]}

    def again(runs: int) -> str:
        return f" ({runs} finished run(s) are repeated)" if runs else ""
    if new["answers"] != state["answers"]:
        out["answers"] = f"answers per run: {state['answers']} -> {new['answers']}" \
                         + again(len(done))
    if new["patience"] != state["patience"]:
        out["patience"] = f"answers without progress: {state['patience']} -> {new['patience']}"
    old = state.get("tests")
    cpp = G.cpp_problems(repo, new["examples"])
    name = cfg.cpp_test_host if cpp else EACH
    before = old["host"] if old else EACH
    if name != before:
        out["tests"] = f"C and C++ programs timed on: {machine_text(before)} -> " \
                       f"{machine_text(name)}" + ("" if name == EACH else again(
                           sum(x in cpp.values() for _, x in done)))
    elif old and (old["limits"], old["give_up_minutes"]) != (
            [cfg.cpp_max_busy, cfg.cpp_wait_minutes, cfg.cpp_repeats], cfg.cpp_give_up_minutes):
        out["tests"] = "limits of the C and C++ tests"
    return out


def use_new(a, diff: dict[str, str]) -> bool:
    """Whether to take over what changed in the configuration."""
    print("Your configuration differs from the benchmark that was set up:")
    for text in diff.values():
        print(f"  {text}")
    if a.new or a.keep:
        return a.new
    if not sys.stdin.isatty():
        raise H.HostError("pass --new to use the configuration, or --keep to go on as before")
    answer = input("Use the new settings? Finished runs count where they compare. [Y/n] ")
    return answer.strip().lower() in ("", "y", "yes")


def approve(state: dict, a) -> bool:
    """The user's approval of what the rented hosts may cost (spending.confirm)."""
    from . import spending
    rented = [h for n, h in H.load_hosts().items() if n in state["hosts"] and not h.free]
    return spending.confirm(spending.load_policy(), rented, a.skip_cost_confirmation)


def ready() -> bool:
    return bool(H.load_hosts()) and bool(load_benchmark().models)


def first_setup(a) -> None:
    if not ready():
        if not sys.stdin.isatty():
            raise H.HostError(f"nothing is set up: run `{me('bench setup')}` first (--yes takes "
                              "the defaults without asking)")
        print("Nothing is set up yet, so a few questions first.\n")
        setup(argparse.Namespace(yes=False, print_only=False, repo=a.repo, base_url=None))
        if not ready():
            raise H.HostError(f"no hosts or no models are chosen: see {H.user_config_path()}, or "
                              f"run `{me('bench setup')}` again")
        print()


def start(a) -> int:
    state, pid = current(), G.dispatcher_pid()
    if state is None:
        first_setup(a)
        repo, cfg = Path(a.repo).resolve(), load_benchmark()
        new = wanted(repo, cfg, None)
        tests = G.test_settings(repo, cfg.cpp_test_host, new["examples"], cfg, log=print)
        state = G.init(repo, new["models"], new["examples"], cfg.answers, cfg.patience,
                       new["hosts"], repo / "bench" / "results", [], tests=tests)
        again = G.elsewhere(state)
        if again:
            print(f"{again} earlier C and C++ run(s) were timed on other machines and run again: "
                  "their gains do not compare")
    else:
        code = adapt(state, a, pid)
        if code is not None:
            return code
        state = G.load_state()
    if pid:
        print(f"It is running (pid {pid}) and takes over any change shortly. Follow it with "
              f"`{me('bench status --watch')}`.")
        return 0
    done, total, waiting = progress(state)
    if not waiting and not running_jobs(state):
        print(f"Nothing left to do: all {total} runs are done. `{me('bench results')}` shows the "
              f"ranking, `{me('bench add MODEL')}` adds a model.")
        return 0
    print(f"{done} of {total} runs done, {waiting} model(s) to go.")
    if not approve(state, a):
        # As without this command: what runs on rented hosts must not go on costing.
        return G.run_loop(5.0, False, log=print, confirm=lambda *_: False)
    if a.foreground:
        return G.run_loop(a.every_minutes, False, log=G.stamped, confirm=lambda *_: True)
    return launch(a.every_minutes)


def adapt(state: dict, a, pid: int | None) -> int | None:
    """Bring an existing benchmark in line with the configuration and the committed code,
    and take back a stop. An exit code ends ``start``; None goes on."""
    repo, cfg = Path(state["repo"]), load_benchmark()
    requests = []
    if has_table():
        new = wanted(repo, cfg, state)
        diff = changes(state, new, repo, cfg)
        if diff and use_new(a, diff):
            if "tests" in diff or "examples" in diff:
                old = state.get("tests")
                if "tests" in diff and old and any(
                        set(v["examples"]) & set(old["examples"]) for v in running_jobs(state)):
                    raise H.HostError("running jobs still use the old C++ test settings: "
                                      f"`{me('bench stop')}`, and start again once they ended")
                same = old and old["host"] == cfg.cpp_test_host
                new["tests"] = G.test_settings(repo, cfg.cpp_test_host, new["examples"], cfg,
                                               log=print, machine=old["machine"] if same else None)
            requests.append({"settings": new})
    commit, _ = H.archive(repo)
    if commit != state["commit"] and not a.keep:
        print(f"The hosts get the committed code {commit} (was {state['commit']}).")
        requests.append({"commit": commit})
    if state.get("stopping"):
        requests.append({"start": True})
    if not requests:
        return None
    if pid and any("commit" not in r for r in requests):
        if not G.up_to_date(state):
            raise H.HostError("the running benchmark was started by an older version, which "
                              f"cannot do this: `{me('bench stop')}`, and start again once it "
                              "has ended")
        # It goes on without asking, so what is new to it is asked here.
        after = {"hosts": new["hosts"] if "settings" in requests[0] else list(state["hosts"])}
        known = H.load_hosts()
        fresh = [n for n in after["hosts"] if n in known and not known[n].free
                 and (n not in state["hosts"] or state.get("stopping"))]
        if fresh and not approve(after, a):
            return 3
    for r in requests:
        G.request(r, log=lambda s: None)
    return None


def log_path() -> Path:
    return G.grid_dir() / "bench.log"


def launch(every_minutes: float = 5.0, popen=subprocess.Popen,
           wait: float = START_WAIT_S) -> int:
    """``omega grid run`` in the background, its output in the log; the costs of rented hosts
    are approved by now. Waits until it runs, so a failure is seen here."""
    path = log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > LOG_KEEP_BYTES:
        path.replace(path.with_suffix(".log.old"))
    begin = path.stat().st_size if path.exists() else 0
    apart = {"creationflags": 0x00000008 | 0x00000200} if os.name == "nt" else \
        {"start_new_session": True}  # Windows: detached, in a process group of its own
    with open(path, "ab") as out:
        p = popen([sys.executable, "-u", "-m", "omega_transform", "grid", "run",
                   "--costs-approved", "--every-minutes", f"{every_minutes:g}"], cwd=Path(__file__).resolve().parent.parent,
                  stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, **apart)
    end = time.monotonic() + wait
    while p.poll() is None and G.dispatcher_pid() is None and time.monotonic() < end:
        time.sleep(0.2)
    settle = time.monotonic() + min(2.0, wait)  # a quick end: nothing to do, or an error
    while p.poll() is None and time.monotonic() < settle:
        time.sleep(0.2)
    if p.poll() is not None:
        with open(path, "rb") as f:
            f.seek(begin)
            text = f.read().decode("utf-8", "replace").strip()
        print(text)
        print("It has ended already." if p.returncode == 0 else
              f"error: it did not start (exit code {p.returncode})")
        return p.returncode
    print("Started in the background: you can close this terminal.\n\n" + steps(
        ("bench status --watch", "follow the progress"),
        ("bench log -f", "what it does"),
        ("bench stop", "end it after the running runs")))
    return 0


# ---------------------------------------------------------------- manage

def status(a) -> int:
    from . import gridstatus
    if current() is None:
        return overview()
    if a.watch:
        return gridstatus.watch(a.watch, live=not a.no_live, all_models=a.all)
    print(gridstatus.report(G.load_state(), H.load_hosts(), live=not a.no_live,
                            colour=gridstatus.use_colour(), all_models=a.all))
    return 0


def show_log(a, sleep=time.sleep) -> int:
    path = log_path()
    if not path.exists():
        print(f"No log: nothing was started with `{me('bench start')}` yet.")
        return 0
    with open(path, encoding="utf-8", errors="replace") as f:
        print("".join(f.readlines()[-a.lines:]), end="", flush=True)
        try:
            while a.follow:
                line = f.readline()
                if line:
                    print(line, end="", flush=True)
                else:
                    sleep(1.0)
        except KeyboardInterrupt:
            pass
    return 0


def _named(state: dict, names: list[str]) -> list[str]:
    unknown = [n for n in names if n not in state["hosts"]]
    if unknown:
        raise H.HostError(f"not a host of this benchmark: {', '.join(unknown)} (it uses "
                          f"{', '.join(state['hosts'])})")
    return list(dict.fromkeys(names)) or list(state["hosts"])


def pause(a) -> int:
    state = G.load_state()
    names = _named(state, a.host)
    for n in names:
        G.request({"pause": {"host": n, "now": a.now}}, log=lambda s: None)
    busy = sorted({v["host"] for v in running_jobs(state)} & set(names))
    print(f"Paused: {', '.join(names)}. No new jobs there until `{me('bench resume')}`.")
    if busy:
        print(f"The jobs on {', '.join(busy)} " + ("end now; their unfinished runs are repeated "
              "later." if a.now else "finish the runs they have started."))
    return 0


def resume(a) -> int:
    state = G.load_state()
    names = [n for n in _named(state, a.host) if a.host or state["hosts"][n].get("paused")]
    for n in names:
        G.request({"resume": n}, log=lambda s: None)
    print(f"In use again: {', '.join(names)}." if names else "No host is paused.")
    if G.dispatcher_pid() is None:
        print(f"The benchmark is not running: `{me('bench start')}` continues it.")
    return 0


def stop(a) -> int:
    state, pid = G.load_state(), G.dispatcher_pid()
    jobs = running_jobs(state)
    if pid is None and not jobs:
        print("It is not running.")
        return 0
    if a.now and not G.up_to_date(state):
        raise H.HostError("the running benchmark was started by an older version, which cannot "
                          f"end at once: use `{me('bench pause --now')}`, then "
                          f"`{me('bench stop')}`")
    G.request({"stop": True, "now": a.now}, log=lambda s: None)
    where = ", ".join(sorted({v["host"] for v in jobs}))
    if jobs:
        print(f"Stopping: the jobs on {where} " + (
            "end now; their unfinished runs are repeated later." if a.now else
            "finish the runs they have started, which can take a while (--now ends them).")
            + " Results are collected and rented hosts stopped as they end.")
    else:
        print("Stopping.")
    if pid is None:  # its jobs went on alone: something must end and collect them
        return launch()
    print(f"`{me('bench start')}` continues it later.")
    return 0


def add(a) -> int:
    return G.main(argparse.Namespace(action="add", models=a.models, size_gb=a.size_gb))


def set_priority(a) -> int:
    return G.main(argparse.Namespace(action="priority", models=a.models, to=a.to, now=a.now))


def results(a) -> int:
    from . import report as R
    from .gridstatus import Style, table, use_colour
    state = current()
    folder = Path(a.results or (state or {}).get("results") or "bench/results")
    full, rest = R.overall(R.load_results(folder))
    if not full and not rest:
        print(f"No results to compare yet in {folder}.")
        return 0
    rows = [[R._rank_cell(e if e in full else None), e["label"], f"{e['share']:.0%}",
             f"×{e['geo_gain']:.2f}", f"{e['wins']}", str(e["examples"])] for e in full + rest]
    shown = rows if a.all else rows[:20]
    print("\n".join(table(["#", "MODEL", "SCORE", "GAIN", "BEST ON", "PROBLEMS"], shown,
                          {0, 2, 3, 4, 5}, Style(use_colour()))))
    print("SCORE: share of the best model's gain, averaged over the problems. GAIN: improvement "
          "over the starting\nprograms (geometric mean). Models with few results have no rank.")
    if len(rows) > len(shown):
        print(f"{len(rows) - len(shown)} more with --all.")
    print(f"`{me('report')}` writes the detailed pages.")
    return 0
