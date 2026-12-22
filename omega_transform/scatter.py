# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""Score against model size: one scatter chart on the benchmark overview and the
front page.

The chart is a Mermaid ``xychart-beta`` with point series (``scatter``), an
extension that ckdocs renders (ck-git-hosting 1.1.5 or later, for the line
width); ckdocs places the point labels and drops those it finds no room for.

Each point is a local model (and reasoning mode): x is its download size in GB
(a log scale when the sizes span more than ten times), y its score in the
overall ranking (100% = the best model on every example). The marker shows the
size class (total parameters), the colour the developer.

A step line is a Pareto front: it joins the models that no other is both at most
as large and at least as good as, the best score each size buys. A wide pale band
is the front of all models, whose names are bold and always shown; a thin line in
the developer's colour is the front of one developer's models, drawn where it has
two or more. Joining all models of a developer instead would zigzag between its
strong and weak ones. Cloud models have no size and are left out.

Standard library only and deterministic: the same results give the same text.
"""
from __future__ import annotations

import math
import re

from .figures import ACCENT

W, H = 760, 540                       # the whole chart
TOL = 0.005                           # qualities this close count as equal on the front
OTHER = "#8a90a6"                     # developers without a line of their own
BAND = ACCENT + "40"                  # the front of all models: wide and pale
# Five hues, as many as stay apart in any pair for colour-blind readers on both a
# white and a dark page; every point is named too. A developer keeps its colour.
COLORS = ["#2d96e1", "#a54b1e", "#870fff", "#78a500", "#ff1ea5"]
DEVELOPER_COLORS = {"Alibaba (Qwen)": "#2d96e1", "Google": "#a54b1e", "OpenAI": "#870fff",
                    "Mistral AI": "#78a500", "NII (LLM-jp)": "#ff1ea5"}
MARKERS = {"under 15B": "circle", "15B and up": "square", "size unknown": "triangle"}
REASONING = "reasoning on"            # a class of its own: diamonds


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
    quality, think, developer, size_class}; the last two as the entry has them."""
    out = [{"label": e["label"], "size": float(e["size_gb"]), "quality": e["share"],
            "think": e["label"].endswith("(think)"), "developer": e.get("developer", ""),
            "size_class": e.get("size_class", "size unknown")}
           for e in entries if e.get("size_gb") and e.get("provider", "ollama") == "ollama"]
    return sorted(out, key=lambda p: (p["label"], p["size"]))


def developer_fronts(points: list[dict]) -> dict[str, list[dict]]:
    """The Pareto front of each developer that has two or more models on its own
    front, at most as many as there are colours; most models first."""
    groups: dict[str, list[dict]] = {}
    for p in points:
        if p.get("developer") and p["developer"] != "other":
            groups.setdefault(p["developer"], []).append(p)
    fronts = {}
    for who in sorted(groups, key=lambda w: (-len(groups[w]), w)):
        front = pareto([(p["size"], p["quality"]) for p in groups[who]])
        if len(front) > 1 and len(fronts) < len(COLORS):
            fronts[who] = [groups[who][i] for i in front]
    return fronts


def developer_colors(developers: list[str]) -> dict[str, str]:
    """A colour for each of at most five developers: its fixed one, else a free one."""
    fixed = {w: DEVELOPER_COLORS[w] for w in developers if w in DEVELOPER_COLORS}
    free = [c for c in COLORS if c not in fixed.values()]
    return {w: fixed[w] if w in fixed else free.pop(0) for w in developers}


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
    """The Mermaid block for ``points`` (``size_points``; developer and size_class may
    be missing); None without points."""
    if not points:
        return None
    pts = sorted(points, key=lambda p: (p["label"], p["size"], p["quality"]))
    log, lo, hi = x_range([p["size"] for p in pts])
    names = {id(p): n for p, n in zip(pts, unique_names([p["label"] for p in pts]))}
    front = [pts[i] for i in pareto([(p["size"], p["quality"]) for p in pts])]
    on = {id(p) for p in front}
    fronts = developer_fronts(pts)
    colors = developer_colors(list(fronts))
    pts.sort(key=lambda p: (-p["quality"], p["size"], names[id(p)]))
    ymin = min(0, math.floor(min(100 * p["quality"] for p in pts) / 10) * 10)
    ymax = 100 if max(p["quality"] for p in pts) < 0.9 else 110  # room for a label on top
    scale = "log scale" if log else "linear scale"

    def xy(p: dict) -> str:
        return f"{_num(p['size'])}, {_num(round(100 * p['quality'], 1))}"

    def line(name: str, group: list[dict], width: float, color: str) -> str:
        return (f'    line {_quote(name)} {{step: post, marker: none, width: {width:g}, '
                f'color: "{color}"}} [' + ", ".join(f"({xy(p)})" for p in group) + "]\n")

    def dots(name: str, group: list[dict], color: str, marker: str, must: bool) -> str:
        cells = ", ".join(f"({xy(p)}, {'!' if must else ''}{_quote(names[id(p)])})" for p in group)
        return (f"    scatter {_quote(name) + ' ' if name else ''}"
                f'{{color: "{color}", marker: {marker}{", bold: true" if must else ""}}} [{cells}]\n')

    out = ["```mermaid\n---\nconfig:\n  xyChart:\n",
           f"    width: {W}\n    height: {H}\n",
           "    xAxis:\n      scale: log\n" if log else "",
           "    yAxis:\n      gridStyle: dotted\n",
           "    showLegend: true\n    legendPosition: bottom\n---\nxychart-beta\n",
           f"    title {_quote(title)}\n",
           f'    x-axis "model size, GB ({scale}), smaller to the left" '
           f"{_num(lo)} --> {_num(hi)}\n",
           f'    y-axis "score (%), better upwards" {ymin} --> {ymax}\n']
    if len(front) > 1:
        out.append(line(f"best of all ({len(front)})", front, 7, BAND))
    for who, group in fronts.items():
        count = sum(p.get("developer") == who for p in pts)
        out.append(line(f"{who} ({count})", group, 1.6, colors[who]))
    # One series per colour, marker and weight; the first of a class carries its
    # name into the legend, grey where it has points of other developers.
    classes = [*((c, m, [p for p in pts if not p["think"] and p.get("size_class", "size unknown") == c])
                 for c, m in MARKERS.items()),
               (REASONING, "diamond", [p for p in pts if p["think"]])]
    for cls, marker, group in classes:
        title_due = f"{cls} ({len(group)})"
        for who in ["", *fronts]:
            for must in (False, True):
                some = [p for p in group if (id(p) in on) == must
                        and (p.get("developer") if p.get("developer") in fronts else "") == who]
                if some:
                    out.append(dots(title_due, some, colors.get(who, OTHER), marker, must))
                    title_due = ""
    out.append("```\n")
    return "".join(out)


# ------------------------------------------------------------------ the page
def size_chart(entries: list[dict]) -> str:
    """The chart of these models; "" with fewer than two local ones to draw."""
    pts = size_points(entries)
    return chart(pts, "Score against model size") if len(pts) > 1 else ""


def size_section(entries: list[dict], ranked: set[str] | None = None) -> str:
    """The "Score against size" section of the overview; "" with fewer than two
    local models to draw. ``ranked`` limits the points to the ranked models."""
    drawn = size_chart([e for e in entries if ranked is None or e["label"] in ranked])
    if not drawn:
        return ""
    return ("\n### Score against model size\n\n"
            "Each point is a local model: its download size against its score, with a marker "
            "for its size class (total parameters). The wide pale band joins the models that no "
            "smaller model beats (the Pareto front, names in bold): the best score each size "
            "buys. A coloured line is the same front within one developer's models, where two or "
            "more of them are on it; grey points are of other developers. All sizes and scores "
            "are in the table above. Cloud models have no size and are left out.\n\n"
            + drawn)
