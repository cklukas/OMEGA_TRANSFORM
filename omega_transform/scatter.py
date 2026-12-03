# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""Quality against speed: one scatter chart per example page of the benchmark.

The chart is a Mermaid ``xychart-beta`` with point series (``scatter``), an
extension that ckdocs renders (ck-git-hosting 3acdfe5 or later); ckdocs places
the point labels and drops those it cannot place clear of the others.

Each point is a local model (and reasoning mode) on one machine: x is its mean
generation speed in tokens per second (a log scale when the speeds span more
than ten times), y its share of the best mean gain on the example, the measure
of the overall ranking (100% = the best model there, 0% = no gain). Points on
the Pareto front, where no other model is both at least as fast and at least as
good, are highlighted, always labelled and joined by a step line. Cloud models
are left out: their speed is the provider's, measured through the network, and
is not comparable with a model running on the machine.

Standard library only and deterministic: the same results give the same text.
"""
from __future__ import annotations

import math
import re

from .figures import ACCENT

W, H = 760, 500                       # the whole chart
TOL = 0.005                           # qualities this close count as equal on the front
OTHER = "#9aa0b8"                     # points that are not on the front


# ------------------------------------------------------------------ names
_QUANT = re.compile(r"[-:_.]i?q\d+(_[a-z0-9]+)*(-mix)?$", re.I)


def short_name(name: str, limit: int = 24) -> str:
    """A model name short enough for a point label: no namespace or ``hf.co/``
    prefix, no ``:latest``/``:free`` tag, no GGUF marker or quantisation suffix,
    and at most ``limit`` characters. A reasoning mode is appended as a suffix
    ("(think)" becomes " think")."""
    m = re.match(r"^(.*?) \(([^)]*)\)$", name)
    base, mode = (m.group(1), m.group(2)) if m else (name, "")
    base = base.split("/")[-1]
    for tag in (":latest", ":free"):
        base = base.removesuffix(tag)
    prev = None
    while prev != base:
        prev = base
        base = _QUANT.sub("", base)
        base = re.sub(r"[-_.]gguf$", "", base, flags=re.I)
        base = re.sub(r":gguf$", "", base, flags=re.I)
    base = base.rstrip(":-_") or name
    suffix = f" {mode}" if mode and mode not in ("default", "no-think") else ""
    if len(base) + len(suffix) > limit:
        base = base[:max(4, limit - len(suffix) - 1)].rstrip(":-_.") + "…"
    return base + suffix


def unique_names(names: list[str]) -> list[str]:
    """``short_name`` of each name, made unique: names that would collide keep
    their full form, and a number is added if even that collides."""
    shorts = [short_name(n) for n in names]
    seen: dict[str, int] = {}
    for s in shorts:
        seen[s] = seen.get(s, 0) + 1
    out = [n if seen[s] > 1 else s for n, s in zip(names, shorts)]
    used: set[str] = set()
    for i, s in enumerate(out):
        k, t = 2, s
        while t in used:
            t, k = f"{s} #{k}", k + 1
        used.add(t)
        out[i] = t
    return out


# ------------------------------------------------------------------ data
def pareto(points: list[tuple[float, float]], tol: float = TOL) -> list[int]:
    """Indices of the points (speed, quality) that no other point dominates, ordered
    by speed. A point dominates another when it is at least as fast and at least as
    good, and faster or better; qualities within ``tol`` of each other count as
    equal, so a hair's breadth of quality does not put a much slower model on the
    front."""
    front = []
    for i, (x, y) in enumerate(points):
        if not any(ox >= x and oy >= y - tol and (ox > x or oy > y + tol)
                   for j, (ox, oy) in enumerate(points) if j != i):
            front.append(i)
    return sorted(front, key=lambda i: (points[i][0], -points[i][1], i))


def speed_points(rows: list[dict]) -> list[dict]:
    """One point per row (``report.aggregate`` rows of one example, machine and group):
    {label, speed, quality}. Quality is the share of the best mean gain, as in the
    ranking; rows without a measured speed or whose runs all failed get no point,
    but still count for the best gain. Empty when no model gained anything."""
    from .report import label, run_gain
    gains = {}
    for r in rows:
        runs = r.get("_runs") or [r]
        gains[label(r)] = sum(map(run_gain, runs)) / len(runs)
    top = max(gains.values(), default=0.0)
    if top <= 0:
        return []
    out = []
    for r in rows:
        speed = r.get("gen_tokens_per_s")
        if r.get("error") or not speed or speed <= 0:
            continue
        out.append({"label": label(r), "speed": float(speed),
                    "quality": gains[label(r)] / top,
                    "think": r.get("variant") == "think"})
    return sorted(out, key=lambda p: (p["label"], p["speed"]))


# ------------------------------------------------------------------ the chart
def _nice_step(span: float, n: int = 6) -> float:
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    return next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw - 1e-12)


def _num(v: float) -> str:
    """A coordinate: up to three significant digits, no exponent."""
    s = f"{v:.3g}"
    if "e" in s:
        s = f"{v:.0f}"
    return "0" if s == "-0" else s


def x_range(speeds: list[float]) -> tuple[bool, float, float]:
    """(log scale?, low, high) of the speed axis: a log scale when the speeds span
    more than ten times, with room on both sides; otherwise linear from 0."""
    lo, hi = min(speeds), max(speeds)
    if hi / lo > 10:
        return True, float(_num(lo / 1.3)), float(_num(hi * 1.3))
    step = _nice_step(hi * 1.05)
    return False, 0.0, step * math.ceil(hi * 1.05 / step)


def _quote(text: str) -> str:
    return '"' + text.replace('"', "'") + '"'


def chart(points: list[dict], title: str) -> str | None:
    """The Mermaid block for ``points`` ({label, speed, quality, think}); None without
    points."""
    if not points:
        return None
    pts = sorted(points, key=lambda p: (p["label"], p["speed"], p["quality"]))
    log, lo, hi = x_range([p["speed"] for p in pts])
    front = pareto([(p["speed"], p["quality"]) for p in pts])
    on = set(front)
    names = unique_names([p["label"] for p in pts])
    others = sorted((i for i in range(len(pts)) if i not in on),
                    key=lambda i: (-pts[i]["quality"], -pts[i]["speed"], names[i]))
    ymin = min(0, math.floor(min(100 * p["quality"] for p in pts) / 10) * 10)
    scale = "log scale" if log else "linear scale"

    def xy(i: int) -> str:
        return f"{_num(pts[i]['speed'])}, {_num(round(100 * pts[i]['quality'], 1))}"

    def series(name: str, idx: list[int], color: str, think: bool, must: bool) -> str:
        idx = [i for i in idx if pts[i]["think"] == think]
        if not idx:
            return ""
        marker = ", marker: diamond" if think else ""
        cells = ", ".join(f"({xy(i)}, {'!' if must else ''}{_quote(names[i])})" for i in idx)
        return f'    scatter {_quote(name)} {{color: "{color}"{marker}}} [{cells}]\n'

    out = ["```mermaid\n---\nconfig:\n  xyChart:\n",
           f"    width: {W}\n    height: {H}\n",
           "    xAxis:\n      scale: log\n" if log else "",
           "    showLegend: true\n    legendPosition: bottom\n---\nxychart-beta\n",
           f"    title {_quote(title)}\n",
           f'    x-axis "generation speed, tokens/s ({scale}), faster to the right" '
           f"{_num(lo)} --> {_num(hi)}\n",
           f'    y-axis "share of the best mean gain (%), better upwards" {ymin} --> 110\n']
    if len(front) > 1:
        out.append(f'    line {{step: pre, marker: none, color: "{ACCENT}"}} ['
                   + ", ".join(f"({xy(i)})" for i in front) + "]\n")
    out += [series("other models", others, OTHER, False, False),
            series("other models, reasoning on", others, OTHER, True, False),
            series("Pareto front", front, ACCENT, False, True),
            series("Pareto front, reasoning on", front, ACCENT, True, True)]
    out.append("```\n")
    return "".join(out)


# ------------------------------------------------------------------ the page
def speed_section(example: str, rows: list[dict], where: str | None = None) -> str:
    """The "Quality against speed" sub-section for an example page's local models on
    one machine (``where`` when the page has several); "" when there is nothing to
    draw."""
    title = f"{example}, local" + (f", {where}" if where else "") + ": quality against speed"
    block = chart(speed_points(rows), title)
    if block is None:
        return ""
    return ("\n#### Quality against speed\n\n"
            "Each point is a model: its generation speed (tokens/s, mean over its runs) "
            "against its share of the best mean gain on this example, the measure of the "
            "[overall ranking](../benchmarks.md#overall-ranking). The Pareto front, joined "
            "by a line, holds the models that no other model beats on both speed and "
            "quality. Diamonds ran with reasoning; points without a label are in the "
            "tables above. Cloud models are left out, as their speed is the provider's "
            "and not comparable.\n\n" + block)
