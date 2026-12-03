# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""Quality against speed: one scatter chart per example page of the benchmark.

ckdocs draws Mermaid XY charts only as bars and lines, so this chart is an SVG
file (``docs/assets/benchmarks/<example>-speed.svg``) that the example page
embeds as an image. ``omega report`` writes it next to the pages.

Each point is a local model (and reasoning mode) on one machine: x is its mean
generation speed in tokens per second (a log scale when the speeds span more
than ten times), y its share of the best mean gain on the example, the measure
of the overall ranking (100% = the best model there, 0% = no gain). Points on
the Pareto front, where no other model is both at least as fast and at least as
good, are highlighted and joined by a step line. Cloud models are left out:
their speed is the provider's, measured through the network, and is not
comparable with a model running on the machine.

Standard library only and deterministic: the same results give the same bytes.
"""
from __future__ import annotations

import math
import re
from xml.sax.saxutils import escape

from .figures import ACCENT, ACCENT_DARK, BG, BORDER, GRID, INK, MUTED

W, H = 760, 500                       # the whole chart
LEFT, RIGHT, TOP, BOTTOM = 66, 736, 76, 444   # the plot area
FONT = 11                             # point labels
CHAR_W = 0.6 * FONT                   # a generous estimate of a label character's width
R = 4.5                               # marker radius
TOL = 0.005                           # qualities this close count as equal on the front
OTHER = "#9aa0b8"                     # points that are not on the front
FONT_FAMILY = "system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif"


def _f(v: float) -> str:
    s = f"{v:.2f}"
    return "0.00" if s == "-0.00" else s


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


# ------------------------------------------------------------------ axes
def _nice_step(span: float, n: int = 6) -> float:
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    return next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw - 1e-12)


class _Axis:
    """Speed (x) to pixels, on a log scale when the values span more than 10 times."""

    def __init__(self, values: list[float]):
        lo, hi = min(values), max(values)
        self.log = hi / lo > 10
        if self.log:
            self.lo, self.hi = math.log10(lo / 1.3), math.log10(hi * 1.3)
        else:
            step = _nice_step(hi * 1.05)
            self.lo, self.hi = 0.0, step * math.ceil(hi * 1.05 / step)
            self.step = step

    def x(self, v: float) -> float:
        t = math.log10(v) if self.log else v
        return LEFT + (t - self.lo) / (self.hi - self.lo) * (RIGHT - LEFT)

    def ticks(self) -> list[float]:
        if not self.log:
            k = round(self.hi / self.step)
            return [i * self.step for i in range(k + 1)]
        out = []
        for e in range(math.floor(self.lo) - 1, math.ceil(self.hi) + 1):
            for m in (1, 2, 5):
                v = m * 10 ** e
                if self.lo <= math.log10(v) <= self.hi:
                    out.append(v)
        return out


def _y(q: float) -> float:
    """Quality (0 to 1) to pixels, with a little room below 0% and above 100%."""
    return BOTTOM - (q + 0.04) / 1.1 * (BOTTOM - TOP)


def _tick_text(v: float) -> str:
    return f"{v:,.0f}" if v >= 10 else f"{v:g}"


# ------------------------------------------------------------------ labels
def _overlaps(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _candidates(px: float, py: float, w: float, far: bool = False):
    """Label boxes around a point, nearest first: (x0, y0, x1, y1, leader). ``far``
    adds rings further out, for labels that must be placed."""
    h = FONT + 2
    out = []
    rings = [(R + 3, False), (R + 14, True), (R + 28, True)]
    if far:
        rings += [(R + 44, True), (R + 62, True)]
    for d, leader in rings:
        for dx, dy in ((1, 0), (-1, 0), (0, -1), (0, 1), (1, -1), (1, 1), (-1, -1), (-1, 1)):
            if dx > 0:
                x0 = px + d
            elif dx < 0:
                x0 = px - d - w
            else:
                x0 = px - w / 2
            if dy < 0:
                y0 = py - d - h + (2 if dx else 0)
            elif dy > 0:
                y0 = py + d - (2 if dx else 0)
            else:
                y0 = py - h / 2
            out.append((x0, y0, x0 + w, y0 + h, leader))
    return out


def place_labels(points: list[tuple[float, float]], texts: list[str],
                 order: list[int], must: set[int], obstacles=()) -> dict[int, tuple]:
    """Greedy label placement in ``order``: the first box around the point that stays
    inside the plot and clears every marker, every box in ``obstacles`` (such as the
    front's line) and every label placed before it. A point in ``must`` that finds
    no such box may cross the obstacles, and failing that is labelled to its right
    anyway; any other such point stays unlabelled.
    {index: (x0, y0, x1, y1, leader)}"""
    markers = [(x - R - 1, y - R - 1, x + R + 1, y + R + 1) for x, y in points]
    placed: dict[int, tuple] = {}

    def free(c, avoid) -> bool:
        return (c[0] >= LEFT + 2 and c[2] <= RIGHT - 2 and c[1] >= TOP - 4
                and c[3] <= BOTTOM - 2 and not any(_overlaps(c, m) for m in avoid)
                and not any(_overlaps(c, b) for b in placed.values()))
    for i in order:
        px, py = points[i]
        cands = _candidates(px, py, CHAR_W * len(texts[i]) + 2, i in must)
        box = next((c for c in cands if free(c, markers + list(obstacles))), None)
        if box is None and i in must:
            box = next((c for c in cands if free(c, markers)),
                       cands[0] if cands[0][2] <= RIGHT - 2 else cands[1])
        if box is not None:
            placed[i] = box
    return placed


# ------------------------------------------------------------------ drawing
def _marker(x: float, y: float, think: bool, fill: str, stroke: str) -> str:
    if think:
        d = R + 1
        return (f'<path d="M{_f(x)} {_f(y - d)}L{_f(x + d)} {_f(y)}L{_f(x)} {_f(y + d)}'
                f'L{_f(x - d)} {_f(y)}Z" fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>')
    return (f'<circle cx="{_f(x)}" cy="{_f(y)}" r="{R}" fill="{fill}" stroke="{stroke}" '
            'stroke-width="1.2"/>')


def _text(x: float, y: float, text: str, size: float = 12, fill: str = MUTED,
          anchor: str = "start", weight: str = "normal", extra: str = "") -> str:
    return (f'<text x="{_f(x)}" y="{_f(y)}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}"' + (f' font-weight="{weight}"' if weight != "normal" else "")
            + extra + f">{escape(text)}</text>")


def chart(points: list[dict], title: str) -> str | None:
    """The SVG for ``points`` ({label, speed, quality, think}); None without points."""
    if not points:
        return None
    pts = sorted(points, key=lambda p: (p["label"], p["speed"], p["quality"]))
    axis = _Axis([p["speed"] for p in pts])
    xy = [(axis.x(p["speed"]), _y(p["quality"])) for p in pts]
    front = pareto([(p["speed"], p["quality"]) for p in pts])
    on = set(front)
    names = unique_names([p["label"] for p in pts])
    others = sorted((i for i in range(len(pts)) if i not in on),
                    key=lambda i: (-pts[i]["quality"], -pts[i]["speed"], names[i]))
    steps = []  # the front's step line, as thin boxes the labels keep clear of
    for a, b in zip(front, front[1:]):
        (xa, ya), (xb, yb) = xy[a], xy[b]
        steps += [(xa - 1, min(ya, yb), xa + 1, max(ya, yb)), (xa, yb - 1, xb, yb + 1)]
    boxes = place_labels(xy, names, front + others, on, steps)
    scale = "log scale" if axis.log else "linear scale"
    desc = (f"{title}: quality (share of the best mean gain) against generation speed "
            f"(tokens/s, {scale}) of {len(pts)} local models; the Pareto front is highlighted")
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" '
           f'height="{H}" role="img" aria-label="{escape(desc, {chr(34): "&quot;"})}" '
           f'font-family="{FONT_FAMILY}">',
           "<!-- Generated by `omega report` from bench/results/*.json. Do not edit by hand. -->",
           f"<title>{escape(desc)}</title>",
           f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="10" fill="{BG}" '
           f'stroke="{BORDER}"/>',
           _text(16, 26, title, 15, INK, weight="600")]
    # legend
    lx = 16
    legend = [(False, ACCENT, ACCENT_DARK, "Pareto front: no other model faster and better")]
    if others:
        legend.append((False, "#ffffff", OTHER, "other models"))
    if any(p["think"] for p in pts):
        legend.append((True, "#ffffff", MUTED, "reasoning on (think)"))
    for think, fill, stroke, text in legend:
        out.append(_marker(lx + 6, 44, think, fill, stroke))
        out.append(_text(lx + 16, 48, text, 12))
        lx += 16 + 0.5 * 12 * len(text) + 24
    # grid and ticks
    for q in range(0, 101, 20):
        y = _y(q / 100)
        out.append(f'<line x1="{LEFT}" y1="{_f(y)}" x2="{RIGHT}" y2="{_f(y)}" stroke="{GRID}" '
                   'stroke-width="1"/>')
        out.append(_text(LEFT - 8, y + 4, f"{q}%", 11, MUTED, "end"))
    for v in axis.ticks():
        x = axis.x(v)
        out.append(f'<line x1="{_f(x)}" y1="{TOP - 6}" x2="{_f(x)}" y2="{BOTTOM}" '
                   f'stroke="{GRID}" stroke-width="1"/>')
        out.append(_text(x, BOTTOM + 16, _tick_text(v), 11, MUTED, "middle"))
    out.append(f'<line x1="{LEFT}" y1="{BOTTOM}" x2="{RIGHT}" y2="{BOTTOM}" stroke="{MUTED}" '
               'stroke-width="1"/>')
    out.append(_text((LEFT + RIGHT) / 2, BOTTOM + 38,
                     f"generation speed, tokens/s ({scale}) — faster to the right", 12, INK,
                     "middle"))
    cy = (TOP + BOTTOM) / 2
    out.append(_text(18, cy, "share of the best mean gain — better upwards", 12, INK, "middle",
                     extra=f' transform="rotate(-90 18 {_f(cy)})"'))
    # the front's step line: the edge of what it dominates
    if len(front) > 1:
        d = [f"M{_f(xy[front[0]][0])} {_f(xy[front[0]][1])}"]
        for a, b in zip(front, front[1:]):
            d.append(f"V{_f(xy[b][1])}H{_f(xy[b][0])}")
        out.append(f'<path d="{"".join(d)}" fill="none" stroke="{ACCENT}" stroke-width="1.6" '
                   'stroke-opacity="0.7"/>')
    # points: the others first, so the front stays on top
    for i in others + front:
        x, y = xy[i]
        if i in on:
            out.append(_marker(x, y, pts[i]["think"], ACCENT, ACCENT_DARK))
        else:
            out.append(_marker(x, y, pts[i]["think"], "#ffffff", OTHER))
    for i in front + others:
        if i not in boxes:
            continue
        x0, y0, x1, y1, leader = boxes[i]
        px, py = xy[i]
        if leader:
            cx = min(max(px, x0), x1)
            cy2 = min(max(py, y0), y1)
            out.append(f'<line x1="{_f(px)}" y1="{_f(py)}" x2="{_f(cx)}" y2="{_f(cy2)}" '
                       f'stroke="{OTHER}" stroke-width="0.8"/>')
        fill, weight = (ACCENT_DARK, "600") if i in on else (MUTED, "normal")
        out.append(_text(x0 + 1, y1 - 3, names[i], FONT, fill, weight=weight))
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ the page
def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def speed_section(example: str, rows: list[dict], where: str | None = None
                  ) -> tuple[str, dict[str, str]]:
    """The "Quality against speed" sub-section for an example page's local models on
    one machine (``where`` when the page has several), and its SVG keyed by its path
    relative to the docs directory. ("", {}) when there is nothing to draw."""
    pts = speed_points(rows)
    title = f"{example}, local" + (f", {where}" if where else "") + ": quality against speed"
    svg = chart(pts, title)
    if svg is None:
        return "", {}
    rel = f"assets/benchmarks/{example}-speed" + (f"-{_slug(where)}" if where else "") + ".svg"
    text = ("\n#### Quality against speed\n\n"
            "Each point is a model: its generation speed (tokens/s, mean over its runs) "
            "against its share of the best mean gain on this example, the measure of the "
            "[overall ranking](../benchmarks.md#overall-ranking). Highlighted points form "
            "the Pareto front: no other model is both faster and better. Diamonds ran with "
            "reasoning; points without a label are in the tables above. Cloud models are "
            "left out, as their speed is the provider's and not comparable.\n\n"
            f"![{title}](../{rel})\n")
    return text, {rel: svg}
