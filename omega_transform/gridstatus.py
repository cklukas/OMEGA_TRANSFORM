# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""``omega grid status``: what runs where, what waits, and when it will be done.

Built from the grid state (omega_transform.grid), the results folder and, for
the running jobs, a look at the hosts themselves: a small self-contained Python
program (``PROGRESS``) reads the job's lane logs there, so it works whatever
version of the code the host runs. Durations come from the finished results of
this grid: minutes per run on each host (and per model, where known). The
estimates assume the hosts keep their current pace; runs that end early (no
progress) make them pessimistic, rented hosts that come up make them shorter.
"""
from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from . import grid as G
from . import hosts as H

DEFAULT_RUN_MINUTES = 40.0  # before any run of the grid has finished

from .jobwatch import PROGRESS, job_progress, run_python  # noqa: F401 - used here


# ---------------------------------------------------------------- data

def grid_results(state: dict) -> list[dict]:
    """The results of this grid (its answer budget and result version)."""
    from .bench import RESULT_SCHEMA
    out = []
    for p in Path(state["results"]).glob("*.json"):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(r, dict) and r.get("schema") == RESULT_SCHEMA \
                and r.get("answers_budget") == state["answers"]:
            out.append(r)
    return out


class Pace:
    """Minutes per run, measured: per host label and model, per host label, overall."""

    def __init__(self, results: list[dict]):
        self.by_model: dict[tuple[str, str], list[float]] = defaultdict(list)
        self.by_host: dict[str, list[float]] = defaultdict(list)
        self.all: list[float] = []
        for r in results:
            m = r.get("wall_minutes")
            if not m or r.get("error"):
                continue
            label = (r.get("machine") or {}).get("host", "")
            self.by_model[(label, r["model"])].append(m)
            self.by_host[label].append(m)
            self.all.append(m)

    @staticmethod
    def _mean(xs):
        return sum(xs) / len(xs) if xs else None

    def minutes(self, label: str, model: str | None = None) -> float:
        return (self._mean(self.by_model.get((label, model), [])) or
                self._mean(self.by_host.get(label, [])) or self._mean(self.all) or
                DEFAULT_RUN_MINUTES)

    def host_line(self, label: str) -> tuple[float, int] | None:
        xs = self.by_host.get(label)
        return (sum(xs) / len(xs), len(xs)) if xs else None


def fmt_dur(minutes: float | None) -> str:
    if minutes is None:
        return "?"
    if minutes < 90:
        return f"{minutes:.0f} min"
    if minutes < 48 * 60:
        return f"{minutes / 60:.1f} h"
    return f"{minutes / 1440:.1f} days"


def fmt_at(now: float, minutes: float) -> str:
    """A time ahead: "14:20" today, "Sun 03:10" within the week, "Fri 11 Dec 15:40" later."""
    t = now + minutes * 60
    days = (time.mktime(time.localtime(t)[:3] + (0, 0, 0, 0, 0, -1)) -
            time.mktime(time.localtime(now)[:3] + (0, 0, 0, 0, 0, -1))) / 86400
    fmt = "%H:%M" if days < 0.5 else "%a %H:%M" if days < 6.5 else "%a %d %b %H:%M"
    return time.strftime(fmt, time.localtime(t))


def stamp_age_minutes(stamp: str | None, now_stamp: str | None) -> float | None:
    try:
        t0 = time.mktime(time.strptime(stamp, "%Y%m%d-%H%M%S"))
        t1 = time.mktime(time.strptime(now_stamp, "%Y%m%d-%H%M%S"))
        return (t1 - t0) / 60
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- the report

# ---------------------------------------------------------------- presentation

class Style:
    """Colours for a terminal (off for pipes, files and NO_COLOR)."""

    def __init__(self, on: bool):
        self.on = on

    def _c(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.on else text

    def bold(self, t): return self._c("1", t)
    def dim(self, t): return self._c("2", t)
    def green(self, t): return self._c("32", t)
    def yellow(self, t): return self._c("33", t)
    def red(self, t): return self._c("31", t)
    def cyan(self, t): return self._c("36", t)


def use_colour() -> bool:
    import os
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def visible_len(text: str) -> int:
    return len(re.sub(r"\033\[[0-9;]*m", "", text))


def pad(text: str, width: int, right: bool = False) -> str:
    gap = max(0, width - visible_len(text))
    return (" " * gap + text) if right else (text + " " * gap)


def clip(text: str, width: int) -> str:
    return text if len(text) <= width else text[:width - 1] + "…"


def table(headers: list[str], rows: list[list[str]], right: set[int], st: Style) -> list[str]:
    """A table with box-drawing rules; cells may carry colour codes."""
    widths = [max([visible_len(h)] + [visible_len(r[k]) for r in rows if k < len(r)])
              for k, h in enumerate(headers)]

    def rule(left, mid, rightc):
        return st.dim(left + mid.join("─" * (w + 2) for w in widths) + rightc)

    def line(cells, head=False):
        parts = [" " + pad(st.bold(c) if head else c, w, k in right) + " "
                 for k, (c, w) in enumerate(zip(cells, widths))]
        return st.dim("│") + st.dim("│").join(parts) + st.dim("│")
    out = [rule("┌", "┬", "┐"), line(headers, True), rule("├", "┼", "┤")]
    out += [line(r + [""] * (len(headers) - len(r))) for r in rows]
    out.append(rule("└", "┴", "┘"))
    return out


def bar(fraction: float, width: int = 24) -> str:
    full = int(round(max(0.0, min(1.0, fraction)) * width))
    return "█" * full + "░" * (width - full)


def short(model: str) -> str:
    from .report import short_model
    return short_model(model, 1)


# ---------------------------------------------------------------- the report

#: minutes without a finished dispatcher pass before the status warns, and alarms
STALL_WARN_MINUTES = 10.0
STALL_ALARM_MINUTES = 20.0
#: the dispatcher's own long-lived children, not signs of a stall
_EXPECTED_CHILDREN = ("caffeinate", "remote-bench.sh")


def dispatcher_children(pid: int) -> list[tuple[str, str]]:
    """(elapsed, command) of what the dispatcher waits on now, longest first; empty
    where ``ps`` is not available."""
    try:
        p = subprocess.run(["ps", "-A", "-o", "ppid=,etime=,command="], capture_output=True,
                           text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return []
    kids = []
    for line in p.stdout.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[0] == str(pid) and \
                not any(x in parts[2] for x in _EXPECTED_CHILDREN):
            kids.append((parts[1], parts[2]))

    def secs(etime: str) -> int:
        days, _, rest = etime.rpartition("-")
        n = 0
        for x in rest.split(":"):
            n = n * 60 + int(x or 0)
        return n + int(days or 0) * 86400
    return sorted(kids, key=lambda k: -secs(k[0]))


def dispatcher_health(now: float, finished: bool) -> tuple[str, str | None]:
    """The status's dispatcher line, and an alarm for the top of the status (or None).

    The dispatcher is the only thing that collects results, starts jobs and stops rented
    hosts; the hosts go on working without it, so their progress alone looks healthy
    when it has died or hangs (a `colab sessions` call hung 4.5 h on 2026-12-06,
    unnoticed). Every pass ends by saving the grid state: its age is the last pass."""
    try:
        age = (now - G.state_path().stat().st_mtime) / 60
        last = time.strftime("%H:%M", time.localtime(now - age * 60))
        since = f"last pass {last} ({fmt_dur(age)} ago)"
    except OSError:
        age, since = None, "no pass recorded"
    pid = G.dispatcher_pid()
    if pid is None:
        if finished:
            return f"not running (nothing left to do) · {since}", None
        return (f"NOT RUNNING · {since}",
                "THE DISPATCHER IS NOT RUNNING: nothing is collected, no job starts and no "
                "rented host is stopped. Run `omega bench start`.")
    line = f"pid {pid} · {since}"
    if age is None or age < STALL_WARN_MINUTES:
        return line, None
    kids = dispatcher_children(pid)
    if kids:
        line += f" · waiting {kids[0][0]} on: {clip(kids[0][1], 60)}"
    if age < STALL_ALARM_MINUTES:
        return line, None
    return line, (f"THE DISPATCHER HAS MADE NO PASS FOR {fmt_dur(age)}: it may hang; "
                  "nothing is collected and no rented host is stopped meanwhile"
                  + (f". It waits on: {clip(kids[0][1], 70)} (for {kids[0][0]})" if kids else ""))


def why_waiting(prog: dict, others_run: bool) -> str:
    """What a model of a running job without a run of its own waits for, from the job's
    progress; empty when that is not known."""
    if prog.get("error"):
        return "no connection to the host now"
    phase = prog.get("phase")
    if phase == "bench":
        # a lane starts when the GPU memory and the CPU cores left over hold it
        return "waits for a running model to finish" if others_run else "starting"
    return {"start": "starting", "pull": "downloading models", "check": "model check",
            "memory": "model check: too little free memory"}.get(phase, "")


def cpp_tests(state: dict, st) -> str:
    """One line on the machine that times the C and C++ programs of every model."""
    tests, now = state["tests"], state.get("test_status") or {}
    m = tests["machine"]
    out = f"on {tests['host']} ({m.get('cpu', '?')}, {m.get('cores', '?')} cores): "
    if not now:
        return out + st.dim("not connected yet")
    if now["up"]:
        return out + st.green("connected") + (f", {now['waiting']} waiting" if now["waiting"]
                                              else "")
    return out + st.red(f"away for {now['down_minutes']:.0f} min") + \
        f" ({clip(now['why'], 60)}); its tests wait, other examples go on"


def report(state: dict, hosts: dict[str, H.Host], live: bool = True,
           now: float | None = None, colour: bool = False, all_models: bool = False) -> str:
    from . import spending
    st = Style(colour)
    now = time.time() if now is None else now
    hosts = {n: h for n, h in hosts.items() if n in state["hosts"]}
    pace = Pace(grid_results(state))
    done = G.done_runs(state)
    left = G.missing_examples(state, done)
    total = len(state["models"]) * len(state["examples"])
    n_done = total - sum(map(len, left.values()))
    running = [(j, v) for j, v in state["jobs"].items() if v["state"] == "running"]
    label_of = {n: h.label for n, h in hosts.items()}
    rented = sorted((h for h in hosts.values() if not h.free), key=lambda h: h.cost_per_hour)

    # -- the running jobs, from the hosts themselves
    progress: dict[str, dict] = {}
    for job, info in running:
        h = hosts.get(info["host"])
        if h is not None and live:
            try:
                # only looking on: never open a connection of its own to a Colab host
                progress[job] = job_progress(h, job, shared_only=True)
            except (H.HostError, OSError, ValueError, subprocess.TimeoutExpired) as e:
                progress[job] = {"error": str(e)[:60]}
    left_out = {m for p in progress.values() for m in p.get("left_out", [])}
    busy = {m for _, v in running for m in v["models"] if m not in left_out}
    waiting = [m for m in left if m not in busy]

    try:
        policy = spending.load_policy()
    except H.HostError:
        policy = spending.Policy()
    warn_s = max(0.0, policy.hang_minutes - 15) * 60  # quiet jobs are shown from here

    # -- per host: what runs, what waits in its jobs, when they end
    host_state: dict[str, str] = {}     # host -> one-line summary
    rows_by_model: dict[str, list] = {}  # model -> [state, host, done, now, eta, order(, size)]
    free_work = 0.0
    names_of = {e: state["example_names"][e] for e in state["examples"]}
    for name in sorted(state["hosts"], key=lambda n: (n not in hosts or not hosts[n].free,
                                                      hosts[n].cost_per_hour if n in hosts else 0,
                                                      n)):
        h, hs = hosts.get(name), state["hosts"][name]
        if h is None:
            continue
        jobs = [(j, v) for j, v in running if v["host"] == name]
        if hs.get("broken"):
            host_state[name] = st.red("blocked")
            continue
        if hs.get("paused") and not jobs:
            host_state[name] = st.yellow("paused")
            continue
        if not jobs:
            if h.free:
                host_state[name] = (st.red("down") if hs.get("down_since") else
                                    st.yellow("busy: " + hs["busy"]) if hs.get("busy")
                                    else st.dim("idle"))
            elif hs.get("held"):
                host_state[name] = st.yellow("held: " + clip(hs["held"], 50))
            elif hs.get("tries"):
                host_state[name] = st.yellow(f"waiting for a GPU (asked {hs['tries']}×)")
            else:
                host_state[name] = st.dim("idle")
            continue
        summary = st.yellow("pausing") if hs.get("paused") else st.green("running")
        for job, info in jobs:
            prog = progress.get(job, {})
            lanes = {ln["model"]: ln for ln in prog.get("lanes", [])}
            names = [names_of[e] for e in info["examples"]]
            models = [m for m in info["models"] if m not in left_out]
            active = [m for m in models if m in lanes and not lanes[m]["ended"]]
            work = 0.0
            for m in models:
                n_ok = sum((m, x) in done for x in names)
                remaining = len(names) - n_ok
                per_run = pace.minutes(label_of.get(name, ""), m)
                rest = remaining * per_run
                ln = lanes.get(m)
                if ln and not ln["ended"] and remaining:
                    age = stamp_age_minutes(ln.get("started"), prog.get("now"))
                    if age is not None:
                        rest = max(5.0, per_run - age) + (remaining - 1) * per_run
                    rows_by_model[m] = [st.green("running"), name, n_ok,
                                        f"{ln['example']} · answer {ln['answers']}/{state['answers']}",
                                        f"~{fmt_at(now, rest)}", 0]
                elif remaining:
                    rows_by_model[m] = [st.yellow("next"), name, n_ok,
                                        st.dim(why_waiting(prog, bool(active))), "", 1]
                work += rest if remaining else 0.0
            if not active and live and not prog.get("error"):
                summary = st.yellow("starting")
            idle = prog.get("activity_s")
            if idle is not None and idle >= warn_s:
                summary += st.red(f", no activity for {idle / 60:.0f} min "
                                  f"(ended at {policy.hang_minutes:g})")
            job_eta = work / max(1, len(active))
            if not h.free:
                start = H.session_open(h) or info.get("started", now)
                summary += st.dim(f" since {time.strftime('%H:%M', time.localtime(start))}")
                if h.max_hours is not None:
                    limit_at = start + h.max_hours * 3600
                    if now + job_eta * 60 > limit_at:
                        summary += st.dim(f", {h.max_hours:g} h limit "
                                          f"{time.strftime('%a %H:%M', time.localtime(limit_at))}")
            if h.free:
                free_work += job_eta
        host_state[name] = summary

    # -- the queue
    measured = G.measured_need(state)
    sizes = dict(state.get("sizes", {}))
    for hs in state["hosts"].values():
        sizes.update(hs.get("installed", {}))
    free_hosts = {n: state["hosts"].get(n, {}) for n, h in hosts.items() if h.free}
    queue, free_runs, rented_runs = [], 0, 0
    for m in waiting:
        need = G.need_gb(m, measured, sizes)
        free_ok = [n for n, hs in free_hosts.items()
                   if m not in state["unsuitable"].get(n, {}) and (
                       not hs.get("probed_at") or ((m in hs.get("installed", {}) or
                                                    hs.get("pull")) and
                                                   (need is None or
                                                    need <= hs.get("max_capacity_gb", 0))))]
        gpus = [h.options.get("gpu", h.name) for h in rented
                if m not in state["unsuitable"].get(h.name, {}) and
                (need is None or need <= float(h.options.get("gpu_gb") or 0) - 1)]
        n_runs = len(left[m])
        if free_ok:
            where, free_runs = ", ".join(free_ok), free_runs + n_runs
        elif gpus:
            where, rented_runs = "rented: " + " / ".join(gpus), rented_runs + n_runs
        else:
            # installed or pullable somewhere, but never with enough memory free so far
            small = need is not None and any(
                m not in state["unsuitable"].get(n, {}) and
                (m in hs.get("installed", {}) or hs.get("pull")) for n, hs in free_hosts.items())
            where = st.yellow(f"no host had {need:.0f} GB free yet") if small else \
                st.red("no host can run it")
        n_ok = len(state["examples"]) - n_runs
        level = {1: " · first", -1: " · last"}.get(G.priority(state, m), "")
        rows_by_model[m] = [st.dim("queued" + level), where, n_ok,
                            st.dim("after the job running now") if m in left_out else "",
                            "", 2, need or 0.0]
        queue.append((need or 0.0, m, n_runs, where))

    # -- costs
    costs = ""
    if rented:
        try:
            colab = next((h for h in rented if h.backend == "colab"), None)
            usage = spending.colab_usage(colab) if (colab and live) else None
            units, hrs = spending.month_use(rented, now)
            lim = (f" of {policy.max_units_per_month:g}" if policy.max_units_per_month
                   is not None else "")
            costs = f"{units:.1f}{lim} units this month"
            if usage:
                costs += f" · balance {usage['balance']:.1f} · now {usage['rate']:g} units/h"
            costs += " · reserve " + ("none" if policy.accept_empty else f"{policy.reserve:g}")
            r = spending.room(policy, rented, usage, now) if (usage or policy.accept_empty) \
                else None
            if r is not None and r.units is not None:
                costs += f" · ~{r.units:.0f} still usable"
        except H.HostError as e:
            costs = st.red(str(e))

    # -- the page
    up_free = [n for n, h in hosts.items() if h.free and not state["hosts"][n].get("down_since")]
    mean_free = [pace.host_line(hosts[n].label) for n in up_free]
    mean_free = [p[0] for p in mean_free if p]
    per_run = sum(mean_free) / len(mean_free) if mean_free else pace.minutes("")
    finish = (f"free hosts ~{fmt_at(now, (free_work + free_runs * per_run) / len(up_free))}"
              if up_free else "no free host up")
    if rented_runs:
        finish += f" · {rented_runs} runs wait for a rented GPU"
    width = 78
    out = [st.bold("OMEGA benchmark") + st.dim(
               f" · {time.strftime('%a %d %b %H:%M', time.localtime(now))} · code "
               f"{state['commit']} · {state['answers']} answers per run"
               + (" · STOPPING" if state.get("stopping") else "")),
           st.dim("─" * width),
           f"{st.bold('Progress')}  {st.green(bar(n_done / max(1, total)))}  "
           f"{n_done} / {total} runs ({100 * n_done / max(1, total):.1f}%)",
           f"{st.bold('Finish')}    {finish}"]
    if costs:
        out.append(f"{st.bold('Costs')}     {costs}")
    paces = [f"{n} {fmt_dur(p[0])}" for n, h in hosts.items() if (p := pace.host_line(h.label))]
    if paces:
        out.append(f"{st.bold('Per run')}   " + " · ".join(paces))
    out.append(f"{st.bold('Hosts')}     " + " · ".join(f"{n} {v}" for n, v in host_state.items()))
    if state.get("tests"):
        out.append(f"{st.bold('C++ tests')} " + cpp_tests(state, st))
    disp, alarm = dispatcher_health(now, finished=not left and not running)
    out.append(f"{st.bold('Dispatcher')} " + (st.red(disp) if alarm else
                                             st.yellow(disp) if "waiting" in disp else disp))
    if alarm:
        out[2:2] = [st.red(st.bold("!!! " + alarm)), ""]
    guards = f"a job without activity for {policy.hang_minutes:g} min is ended"
    if any(h.backend == "colab" for h in rented):
        guards += (f" · Colab runtimes release themselves after {policy.orphan_minutes:g} min "
                   "without the dispatcher")
    out.append(f"{st.bold('Guards')}    " + st.dim(guards))
    out.append("")
    n_ex = len(state["examples"])
    for m in state["models"]:  # finished models
        if m not in left and m not in rows_by_model:
            rows_by_model[m] = [st.green("✓ done"), "", n_ex, "", "", 3]
    rows = []
    for m, r in rows_by_model.items():
        need = r[6] if len(r) > 6 else (G.need_gb(m, measured, sizes) or 0.0)
        level = G.priority(state, m) if r[5] == 2 else 0  # the queue: in its order
        rows.append((r[5], -level, -need, m, r, need))
    rows.sort()
    shown = rows if all_models else [x for x in rows if x[0] < 3]
    out += table(["MODEL", "SIZE", "STATE", "HOST", "DONE", "NOW", "ETA"],
                 [[clip(short(m), 44), f"{need:.0f} GB" if need else "?", r[0], r[1],
                   f"{r[2]}/{n_ex}", r[3], r[4]] for _, _, _, m, r, need in shown],
                 {1, 4}, st)
    hidden = len(rows) - len(shown)
    if hidden:
        out.append(st.dim(f"  {hidden} finished model(s) not shown (--all)"))
    return "\n".join(out)


def watch(every_seconds: float, live: bool, all_models: bool = False) -> int:
    try:
        while True:
            text = report(G.load_state(), {n: h for n, h in H.load_hosts().items()}, live=live,
                          colour=use_colour(), all_models=all_models)
            bell = "\a" if "!!! " in text else ""  # an alarm also rings, every refresh
            sys.stdout.write(bell + "\033[2J\033[H" + text + f"\n\n(refreshing every "
                             f"{every_seconds:g} s; Ctrl-C to quit)\n")
            sys.stdout.flush()
            time.sleep(every_seconds)
    except KeyboardInterrupt:
        return 0
