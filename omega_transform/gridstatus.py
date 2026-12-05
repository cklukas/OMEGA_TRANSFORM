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

#: Runs on a host with the job's output folder as its argument and prints JSON: per lane
#: the example and model of its current run, the answers so far (budgeted ones: a fix-up
#: repeats its answer's number), when the run started, and whether it has ended.
PROGRESS = r'''
import glob, json, os, re, sys, time
out = sys.argv[1]
lanes = []
for p in glob.glob(os.path.join(out, "logs", "lane-*.log")):
    try:
        with open(p, "rb") as f:
            f.seek(0, 2)
            n = f.tell()
            f.seek(max(0, n - 600000))
            t = f.read().decode("utf-8", "replace")
    except OSError:
        continue
    i = t.rfind("\n=== ")
    if i < 0:
        i = 0 if t.startswith("=== ") else -1
    if i < 0:
        continue
    run = t[i:].lstrip("\n")
    head = run.split("\n", 1)[0]
    m = re.match(r"=== (\S+) with (.+?) \(", head)
    stamp = re.search(r"runs[\\/](\d{8}-\d{6})[\\/]", head)
    its = {int(x) for x in re.findall(r"\bit +(\d+) i\d+", run)}
    lanes.append({"example": m.group(1) if m else "?", "model": m.group(2) if m else "?",
                  "answers": len(its), "started": stamp.group(1) if stamp else None,
                  "ended": bool(re.search(r"\n  -> \S+\.json:", run)),
                  "idle_s": round(time.time() - os.path.getmtime(p))})
left_out = []
try:
    with open(os.path.join(out, "remote-bench.log"), encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.match(r"(?:not available here, left out|pull failed, left out): (\S+)", line)
            if m:
                left_out.append(m.group(1))
except OSError:
    pass
print(json.dumps({"lanes": lanes, "left_out": left_out,
                  "now": time.strftime("%Y%m%d-%H%M%S")}))
'''


def run_python(host: H.Host, code: str, args: list[str], timeout: float = 60) -> str:
    """Run a small Python program on the host (it needs nothing but Python)."""
    if host.backend == "local":
        p = subprocess.run([host.python, "-c", code, *args], capture_output=True, timeout=timeout)
    elif host.windows:
        quoted = " ".join("'" + a.replace("'", "''") + "'" for a in args)
        p = H.run(host, f"""$code = @'
{code}
'@
$f = Join-Path $env:TEMP ('omega-' + $PID + '.py')
Set-Content -Encoding UTF8 $f $code
& {host.python} $f {quoted}
Remove-Item $f -ErrorAction SilentlyContinue
""", check=False, timeout=timeout)
    else:
        p = H.run(host, f"{host.python} - {' '.join(shlex.quote(a) for a in args)} <<'OMEGA_EOF'\n"
                        f"{code}\nOMEGA_EOF\n", check=False, timeout=timeout)
    if p.returncode:
        raise H.HostError((p.stderr or b"").decode(errors="replace")[-200:])
    return H.text(p).splitlines()[-1]


def job_progress(host: H.Host, job: str) -> dict:
    return json.loads(run_python(host, PROGRESS, [host.out_dir(job)]))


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
                progress[job] = job_progress(h, job)
            except (H.HostError, OSError, ValueError, subprocess.TimeoutExpired) as e:
                progress[job] = {"error": str(e)[:60]}
    left_out = {m for p in progress.values() for m in p.get("left_out", [])}
    busy = {m for _, v in running for m in v["models"] if m not in left_out}
    waiting = [m for m in left if m not in busy]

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
        summary = st.green("running")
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
                                        st.dim("waits for GPU memory" if live and not
                                               prog.get("error") else ""), "", 1]
                work += rest if remaining else 0.0
            if not active and live and not prog.get("error"):
                summary = st.yellow("starting")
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
            where = st.red("no host can run it")
        n_ok = len(state["examples"]) - n_runs
        rows_by_model[m] = [st.dim("queued"), where, n_ok,
                            st.dim("after the job running now") if m in left_out else "",
                            "", 2, need or 0.0]
        queue.append((need or 0.0, m, n_runs, where))

    # -- costs
    costs = ""
    if rented:
        try:
            policy = spending.load_policy()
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
    out = [st.bold("OMEGA grid") + st.dim(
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
    out.append("")
    n_ex = len(state["examples"])
    for m in state["models"]:  # finished models
        if m not in left and m not in rows_by_model:
            rows_by_model[m] = [st.green("✓ done"), "", n_ex, "", "", 3]
    rows = []
    for m, r in rows_by_model.items():
        need = r[6] if len(r) > 6 else (G.need_gb(m, measured, sizes) or 0.0)
        rows.append((r[5], -need, m, r, need))
    rows.sort()
    shown = rows if all_models else [x for x in rows if x[0] < 3]
    out += table(["MODEL", "SIZE", "STATE", "HOST", "DONE", "NOW", "ETA"],
                 [[clip(short(m), 44), f"{need:.0f} GB" if need else "?", r[0], r[1],
                   f"{r[2]}/{n_ex}", r[3], r[4]] for _, _, m, r, need in shown],
                 {1, 4}, st)
    hidden = len(rows) - len(shown)
    if hidden:
        out.append(st.dim(f"  {hidden} finished model(s) not shown (grid status --all)"))
    return "\n".join(out)


def watch(every_seconds: float, live: bool, all_models: bool = False) -> int:
    try:
        while True:
            text = report(G.load_state(), {n: h for n, h in H.load_hosts().items()}, live=live,
                          colour=use_colour(), all_models=all_models)
            sys.stdout.write("\033[2J\033[H" + text + f"\n\n(refreshing every "
                             f"{every_seconds:g} s; Ctrl-C to quit)\n")
            sys.stdout.flush()
            time.sleep(every_seconds)
    except KeyboardInterrupt:
        return 0
