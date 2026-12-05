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
    t = now + minutes * 60
    fmt = "%H:%M" if time.strftime("%Y%m%d", time.localtime(t)) == \
        time.strftime("%Y%m%d", time.localtime(now)) else "%a %H:%M"
    return time.strftime(fmt, time.localtime(t))


def stamp_age_minutes(stamp: str | None, now_stamp: str | None) -> float | None:
    try:
        t0 = time.mktime(time.strptime(stamp, "%Y%m%d-%H%M%S"))
        t1 = time.mktime(time.strptime(now_stamp, "%Y%m%d-%H%M%S"))
        return (t1 - t0) / 60
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- the report

def costs_section(hosts: dict[str, H.Host], live: bool, now: float) -> list[str]:
    """The COSTS section: the account balance, what this grid used (this month, all
    time), the configured limits and what may still be used."""
    from . import spending
    rented = [h for h in hosts.values() if not h.free]
    if not rented:
        return []
    out = ["", "COSTS (rented hosts)"]
    try:
        policy = spending.load_policy()
    except H.HostError as e:
        return out + [f"  {e}"]
    colab = next((h for h in rented if h.backend == "colab"), None)
    usage = spending.colab_usage(colab) if (colab and live) else None
    unit = next((h.cost_unit for h in rented if h.cost_unit), "units")
    if usage:
        out.append(f"  balance        {usage['balance']:.1f} {unit} (provider: colab usage); "
                   f"used now at {usage['rate']:g}/h, {usage['assignments']} runtime(s) running")
    else:
        out.append("  balance        " + ("not asked (--no-live)" if not live else
                                         "cannot be read (colab usage)"))
    units, hrs = spending.month_use(rented, now)
    month = time.strftime("%B", time.localtime(now))
    limit = (f" of {policy.max_units_per_month:g} allowed" if policy.max_units_per_month
             is not None else " (no monthly unit limit)")
    hlimit = (f" of {policy.max_hours_per_month:g} h" if policy.max_hours_per_month
              is not None else "")
    out.append(f"  this month     {units:.1f}{limit} in {month}, {hrs:.1f} h{hlimit}")
    total = sum(H.spent(h, now) for h in rented)
    total_h = sum(H.hours_used(h, now) for h in rented)
    out.append(f"  all time       {total:.1f} in {total_h:.1f} h (this grid's sessions)")
    out.append("  reserve        " + ("none (-1): the provider's stop at an empty balance is "
                                      "accepted" if policy.accept_empty else
                                      f"{policy.reserve:g} (never started into)"))
    r = spending.room(policy, rented, usage, now) if (usage or policy.accept_empty) else None
    if r is not None and r.units is not None:
        out.append(f"  may still use  about {r.units:.0f} this month (tightest limit: {r.why})")
    running = []
    for h in rented:
        start = H.session_open(h)
        if start:
            hours = (now - start) / 3600
            rate = spending.rate_of(h, usage)
            running.append(f"{h.name} since {time.strftime('%H:%M', time.localtime(start))} "
                           f"({hours:.1f} h, ~{hours * rate:.1f} {unit} so far)")
    out.append("  running now    " + ("; ".join(running) if running else "nothing"))
    return out



def report(state: dict, hosts: dict[str, H.Host], live: bool = True,
           now: float | None = None) -> str:
    now = time.time() if now is None else now
    results = grid_results(state)
    pace = Pace(results)
    done = G.done_runs(state)
    left = G.missing_examples(state, done)
    total = len(state["models"]) * len(state["examples"])
    n_done = total - sum(map(len, left.values()))
    running = [(j, v) for j, v in state["jobs"].items() if v["state"] == "running"]
    busy_models = {m for _, v in running for m in v["models"]}
    waiting = [m for m in left if m not in busy_models]
    hosts = {n: h for n, h in hosts.items() if n in state["hosts"]}
    label_of = {n: h.label for n, h in hosts.items()}
    out = []
    out.append(f"Grid of {state['created'][:16].replace('T', ' ')}, code {state['commit']}, "
               f"{state['answers']} answers per run" + ("  [STOPPING]" if state.get("stopping")
                                                         else "")
               + f"   ({time.strftime('%a %H:%M', time.localtime(now))})")
    out.append(f"Runs: {n_done} of {total} done ({100 * n_done / max(1, total):.1f}%), "
               f"{len(running)} job(s) running, {len(waiting)} model(s) waiting")
    paces = [f"{n} {fmt_dur(p[0])}/run ({p[1]} runs)" for n, h in hosts.items()
             if (p := pace.host_line(h.label))]
    if paces:
        out.append("Pace: " + ", ".join(paces))
    out += costs_section(hosts, live, now)

    # -- hosts and their jobs
    out.append("")
    out.append("HOSTS")
    free_work = 0.0  # minutes of work queued on the free hosts' running jobs
    order = sorted(state["hosts"], key=lambda n: (not (hosts.get(n) and hosts[n].free),
                                                  hosts[n].cost_per_hour if n in hosts else 0, n))
    for name in order:
        hs = state["hosts"][name]
        h = hosts.get(name)
        if h is None:
            continue
        kind = "free" if h.free else f"{h.cost_per_hour:g}/h"
        if h.free:
            cond = "down" if hs.get("down_since") else hs.get("busy") or (
                "up" if hs.get("up") else "not probed")
            probe = hs.get("probe") or {}
            if probe.get("load") is not None and not hs.get("down_since"):
                cond += f", load {probe['load']}"
        else:
            cond = f"used {H.spent(h, now):.1f}" + (
                f" of its own budget {h.budget:g}" if h.budget is not None else "")
            if hs.get("unavailable_until", 0) > now:
                cond += ", no GPU free"
            since = H.session_open(h)
            if since:
                cond += f", running since {time.strftime('%H:%M', time.localtime(since))}"
            elif hs.get("tries"):
                cond += (f", asked {hs['tries']}x" + (
                    f", last {time.strftime('%H:%M', time.localtime(hs['last_try']))}"
                    if hs.get("last_try") else ""))
        if hs.get("broken"):
            cond = "BLOCKED: " + hs["broken"]
        jobs = [(j, v) for j, v in running if v["host"] == name]
        if not jobs:
            out.append(f"  {name:13s} {kind:8s} {cond}; idle")
            continue
        out.append(f"  {name:13s} {kind:8s} {cond}")
        for job, info in jobs:
            prog = {}
            if live:
                try:
                    prog = job_progress(h, job)
                except (H.HostError, OSError, ValueError, subprocess.TimeoutExpired) as e:
                    prog = {"error": str(e)[:80]}
            lanes = {ln["model"]: ln for ln in prog.get("lanes", [])}
            left_out = set(prog.get("left_out", []))
            names = [state["example_names"][e] for e in info["examples"]]
            active = [m for m in info["models"] if m in lanes and not lanes[m]["ended"]]
            work = 0.0  # minutes of work left in this job, all its models
            for m in info["models"]:
                n_ok = sum((m, x) in done for x in names)
                remaining = len(names) - n_ok
                ln = lanes.get(m)
                per_run = pace.minutes(label_of.get(name, ""), m)
                line = f"      {m}: {n_ok}/{len(names)} examples done"
                if m in left_out:
                    out.append(line + "; NOT RUN in this job (not available or no room on "
                               "the host's disk): it goes back to the queue")
                    continue
                rest = remaining * per_run
                if ln and not ln["ended"] and remaining:
                    age = stamp_age_minutes(ln.get("started"), prog.get("now"))
                    line += (f"; now {ln['example']}, answer {ln['answers']}/{state['answers']}"
                             + (f", running {fmt_dur(age)}" if age is not None else ""))
                    if age is not None:
                        # the current run: what a run usually takes here, less its time so far
                        # (at least a few minutes: it is still going)
                        rest = max(5.0, per_run - age) + (remaining - 1) * per_run
                    line += f"; ~{fmt_dur(rest)} left"
                elif remaining and live and not prog.get("error"):
                    line += "; waiting for a free lane (GPU memory)"
                elif remaining:
                    line += f"; ~{fmt_dur(rest)} left"
                work += rest if remaining else 0.0
                out.append(line)
            if live and not prog.get("error"):
                # Lanes run side by side as far as memory allows; the models waiting start as
                # lanes end. With as many lanes as run now, the job needs about this long:
                job_eta = work / max(1, len(active))
                end_line = f"      job: ~{fmt_dur(job_eta)} left (~{fmt_at(now, job_eta)})"
                if not h.free and h.max_hours is not None:
                    started_at = H.session_open(h) or info.get("started", now)
                    limit_at = started_at + h.max_hours * 3600
                    if now + job_eta * 60 > limit_at:
                        end_line += (f"; but the session limit of {h.max_hours:g} h ends new "
                                     f"runs at {time.strftime('%a %H:%M', time.localtime(limit_at))}"
                                     ": what is left then goes back to the queue")
                out.append(end_line)
            else:
                job_eta = work
            if prog.get("error"):
                out.append(f"      (progress not available: {prog['error']})")
            if h.free:
                free_work += job_eta

    # -- the queue
    measured = G.measured_need(state)
    sizes = dict(state.get("sizes", {}))
    for hs in state["hosts"].values():
        sizes.update(hs.get("installed", {}))
    free_hosts = {n: state["hosts"].get(n, {}) for n, h in hosts.items() if h.free}
    rented = sorted((h for h in hosts.values() if not h.free), key=lambda h: h.cost_per_hour)
    free_runs = colab_runs = 0
    rows = []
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
        why = "; ".join(f"not on {n}: {r[:40]}" for n, r in
                        ((n, state["unsuitable"].get(n, {}).get(m)) for n in free_hosts) if r)
        n_runs = len(left[m])
        if free_ok:
            where = "free host: " + ", ".join(free_ok)
            free_runs += n_runs
        elif gpus:
            where = "Colab: " + "/".join(gpus)
            colab_runs += n_runs
        else:
            where = "no host can run it"
        rows.append((need or 0.0, m, n_runs, where + (f"  ({why})" if why else "")))
    if rows:
        out.append("")
        out.append(f"QUEUE ({len(rows)} models, largest first)")
        for need, m, n_runs, where in sorted(rows, reverse=True):
            size = f"{need:5.1f} GB" if need else "    ? GB"
            out.append(f"  {m[:46]:46s} {size} {n_runs:3d} runs  {where}")

    # -- the estimate
    up_free = [n for n, h in hosts.items() if h.free and not state["hosts"].get(n, {})
               .get("down_since")]
    out.append("")
    out.append("ESTIMATE")
    if up_free:
        free_pace = [pace.host_line(hosts[n].label) for n in up_free]
        mean_free = (sum(p[0] for p in free_pace if p) / max(1, sum(1 for p in free_pace if p))
                     if any(free_pace) else pace.minutes(""))
        total_free = free_work + free_runs * mean_free
        out.append(f"  free hosts ({len(up_free)} up): {free_runs} queued runs + the running "
                   f"jobs = ~{fmt_dur(total_free / len(up_free))} at the current pace "
                   f"(~{fmt_at(now, total_free / len(up_free))})")
    else:
        out.append("  no free host is up")
    if colab_runs:
        colab_up = [h.name for h in rented if any(v["host"] == h.name for _, v in running)]
        out.append(f"  rented GPUs: {colab_runs} runs wait for one"
                   + (f" ({', '.join(colab_up)} running)" if colab_up else
                      "; no estimate until Colab assigns a GPU"))
    return "\n".join(out)


def watch(every_seconds: float, live: bool) -> int:
    try:
        while True:
            text = report(G.load_state(), {n: h for n, h in H.load_hosts().items()}, live=live)
            sys.stdout.write("\033[2J\033[H" + text + f"\n\n(refreshing every "
                             f"{every_seconds:g} s; Ctrl-C to quit)\n")
            sys.stdout.flush()
            time.sleep(every_seconds)
    except KeyboardInterrupt:
        return 0
