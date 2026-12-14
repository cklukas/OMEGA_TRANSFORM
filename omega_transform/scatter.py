# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""Score against model size: one scatter chart on the benchmark overview.

The chart is a Mermaid ``xychart-beta`` with point series (``scatter``), an
extension that ckdocs renders (ck-git-hosting 3acdfe5 or later); ckdocs places
the point labels and drops those it cannot place clear of the others.

Each point is a local model (and reasoning mode): x is its download size in GB
(a log scale when the sizes span more than ten times), y its score in the
overall ranking (100% = the best model on every example). Points on the Pareto
front, where no other model is both at most as large and at least as good, are
highlighted, always labelled and joined by a step line: the best score each size
buys. Cloud models have no size and are left out.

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
    """Indices of the points (size, quality) that no other point dominates, ordered
    by size. A point dominates another when it is at most as large and at least as
    good, and smaller or better; qualities within ``tol`` of each other count as
    equal, so a hair's breadth of quality does not put a much larger model on the
    front."""
    front = []
    for i, (x, y) in enumerate(points):
        if not any(ox <= x and oy >= y - tol and (ox < x or oy > y + tol)
                   for j, (ox, oy) in enumerate(points) if j != i):
            front.append(i)
    return sorted(front, key=lambda i: (points[i][0], points[i][1], i))


def size_points(entries: list[dict]) -> list[dict]:
    """One point per ranking entry (``report.overall``) with a size: {label, size,
    quality, think}."""
    out = [{"label": e["label"], "size": float(e["size_gb"]), "quality": e["share"],
            "think": e["label"].endswith("(think)")}
           for e in entries if e.get("size_gb") and e.get("provider", "ollama") == "ollama"]
    return sorted(out, key=lambda p: (p["label"], p["size"]))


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


def x_range(sizes: list[float]) -> tuple[bool, float, float]:
    """(log scale?, low, high) of the size axis: a log scale when the sizes span
    more than ten times, with room on both sides; otherwise linear from 0."""
    lo, hi = min(sizes), max(sizes)
    if hi / lo > 10:
        return True, float(_num(lo / 1.3)), float(_num(hi * 1.3))
    step = _nice_step(hi * 1.05)
    return False, 0.0, step * math.ceil(hi * 1.05 / step)


def _quote(text: str) -> str:
    return '"' + text.replace('"', "'") + '"'


def chart(points: list[dict], title: str) -> str | None:
    """The Mermaid block for ``points`` ({label, size, quality, think}); None without
    points."""
    if not points:
        return None
    pts = sorted(points, key=lambda p: (p["label"], p["size"], p["quality"]))
    log, lo, hi = x_range([p["size"] for p in pts])
    front = pareto([(p["size"], p["quality"]) for p in pts])
    on = set(front)
    names = unique_names([p["label"] for p in pts])
    others = sorted((i for i in range(len(pts)) if i not in on),
                    key=lambda i: (-pts[i]["quality"], pts[i]["size"], names[i]))
    ymin = min(0, math.floor(min(100 * p["quality"] for p in pts) / 10) * 10)
    scale = "log scale" if log else "linear scale"

    def xy(i: int) -> str:
        return f"{_num(pts[i]['size'])}, {_num(round(100 * pts[i]['quality'], 1))}"

    def series(name: str, idx: list[int], color: str, think: bool, must: bool) -> str:
        idx = [i for i in idx if pts[i]["think"] == think]
        if not idx:
            return ""
        marker = ", marker: diamond" if think else ""
        bold = ", bold: true" if must else ""
        cells = ", ".join(f"({xy(i)}, {'!' if must else ''}{_quote(names[i])})" for i in idx)
        return f'    scatter {_quote(f"{name} ({len(idx)})")} {{color: "{color}"{marker}{bold}}} [{cells}]\n'

    out = ["```mermaid\n---\nconfig:\n  xyChart:\n",
           f"    width: {W}\n    height: {H}\n",
           "    xAxis:\n      scale: log\n" if log else "",
           "    showLegend: true\n    legendPosition: bottom\n---\nxychart-beta\n",
           f"    title {_quote(title)}\n",
           f'    x-axis "model size, GB ({scale}), smaller to the left" '
           f"{_num(lo)} --> {_num(hi)}\n",
           f'    y-axis "score (%), better upwards" {ymin} --> 110\n']
    if len(front) > 1:
        out.append(f'    line {{step: post, marker: none, color: "{ACCENT}"}} ['
                   + ", ".join(f"({xy(i)})" for i in front) + "]\n")
    out += [series("Pareto front", front, ACCENT, False, True),
            series("Pareto front, reasoning on", front, ACCENT, True, True),
            series("other models", others, OTHER, False, False),
            series("other models, reasoning on", others, OTHER, True, False)]
    out.append("```\n")
    return "".join(out)


# ------------------------------------------------------------------ the page
def size_section(entries: list[dict], ranked: set[str] | None = None) -> str:
    """The "Score against size" section of the overview; "" with fewer than two
    local models to draw. ``ranked`` limits the points to the ranked models."""
    pts = size_points([e for e in entries if ranked is None or e["label"] in ranked])
    if len(pts) < 2:
        return ""
    return ("\n### Score against model size\n\n"
            "Each point is a local model: its download size against its score. The line "
            "joins the models that no smaller model beats (the Pareto front): the best "
            "score each size buys. Diamonds ran with reasoning; points without a label are "
            "in the table above. Cloud models have no size and are left out.\n\n"
            + chart(pts, "Score against model size"))
