# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""Draw the overall ranking as a heatmap (SVG) for the benchmark overview page.

One row per model in ranking order, one column per example; a cell's colour is
the model's share of the best gain on that example, exactly the number the
ranking averages (``report._summary``'s ``by_example``). A last column repeats
the model's overall share. A cell whose runs all failed is hatched (it counts as
0% in the ranking); an example without a result of the model stays empty.

The colour scale is sequential and colour-blind safe (ColorBrewer's YlGnBu:
light yellow for 0%, dark blue for 100%); the percentage in a cell is written
in whichever of the ink or white contrasts more with its fill. Standard library
only and deterministic: the same rows give the same bytes.
"""
from __future__ import annotations

import math
import re
from xml.sax.saxutils import escape

from .figures import BG, BORDER, GRID, INK, MUTED

# ColorBrewer YlGnBu, 9 classes: evenly spaced stops from 0% to 100%.
SCALE = ("#ffffd9", "#edf8b1", "#c7e9b4", "#7fcdbb", "#41b6c4",
         "#1d91c0", "#225ea8", "#253494", "#081d58")
WHITE = "#ffffff"

CW, CH = 38, 18     # cell size
PAD = 16            # outer margin
RANK_W = 30         # column of the rank numbers
CHAR = 5.9          # mean width of a label character at font size 11
HEAD_CHAR = 5.6     # ... of a column header character at font size 10.5
ANGLE = 45          # column headers are rotated by this many degrees
TOTAL_GAP = 10      # between the examples and the overall column
REST_GAP = 8        # between ranked and unranked models
FONT = "system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif"


def _f(v: float) -> str:
    s = f"{v:.2f}"
    return "0.00" if s == "-0.00" else s


def _rgb(c: str) -> tuple[int, int, int]:
    return int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)


def colour(share: float) -> str:
    """The fill for a share (clamped to 0..1), interpolated between the scale's stops."""
    t = min(1.0, max(0.0, float(share))) * (len(SCALE) - 1)
    i = min(int(t), len(SCALE) - 2)
    a, b = _rgb(SCALE[i]), _rgb(SCALE[i + 1])
    w = t - i
    return "#" + "".join(f"{round(x + (y - x) * w):02x}" for x, y in zip(a, b))


def _luminance(c: str) -> float:
    def lin(v: int) -> float:
        v /= 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = map(lin, _rgb(c))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    """WCAG contrast ratio of two colours."""
    la, lb = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def text_colour(fill: str) -> str:
    """Ink or white, whichever contrasts more with ``fill``."""
    return INK if contrast(INK, fill) >= contrast(WHITE, fill) else WHITE


def _short(model: str, level: int) -> str:
    """A model name with less noise the lower the ``level``: 0 drops the
    ``hf.co/<user>/`` or ``<org>/`` prefix, ``-GGUF``, ``:latest``, ``:free`` and a
    quantisation tag of a Hugging Face model; 1 keeps the prefix (but not
    ``hf.co/``) and the tag; 2 is the full name."""
    if level >= 2:
        return model
    name = model.removeprefix("hf.co/")
    path, _, tag = name.rpartition(":") if ":" in name else (name, "", "")
    if level == 0:
        path = path.split("/")[-1]
    path = re.sub(r"-gguf(?=$|-)", "", path, flags=re.I)
    if tag in ("latest", "free") or (level == 0 and model.startswith("hf.co/") and
                                     re.fullmatch(r"i?q\d\w*", tag, flags=re.I)):
        tag = ""
    return path + (f":{tag}" if tag else "")


def short_names(rows: list[tuple[str, str]]) -> list[str]:
    """Unique short labels for (model, variant) rows. The variant is kept in
    brackets only when the rows mix variants; a name that would collide with
    another's falls back to a longer form of the model name."""
    mixed = len({v for _, v in rows}) > 1
    levels = [0] * len(rows)

    def name(i: int) -> str:
        model, variant = rows[i]
        base = _short(model, levels[i])
        return f"{base} ({variant})" if mixed and variant != "default" else base

    for _ in range(3):
        names = [name(i) for i in range(len(rows))]
        clash = [i for i, n in enumerate(names) if names.count(n) > 1 and levels[i] < 2]
        if not clash:
            break
        for i in clash:
            levels[i] += 1
    names = [name(i) for i in range(len(rows))]
    seen: dict[str, int] = {}
    for i, n in enumerate(names):  # identical rows: number them, so labels stay unique
        if n in seen or names.count(n) > 1:
            seen[n] = seen.get(n, 0) + 1
            names[i] = f"{n} #{seen[n]}"
    return names


def _text(x: float, y: float, text: str, size: float = 11, fill: str = INK,
          anchor: str = "start", weight: str = "normal", extra: str = "") -> str:
    return (f'<text x="{_f(x)}" y="{_f(y)}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}"' + (f' font-weight="{weight}"' if weight != "normal" else "")
            + extra + f">{escape(text)}</text>")


def heatmap(rows: list[dict], title: str, subtitle: str = "") -> str:
    """The SVG of one group's ranking. ``rows`` in ranking order, each a dict with
    ``model``, ``variant``, ``rank`` (text, "" for an unranked model), ``share``
    (overall), ``by_example`` ({example: share}) and ``failed`` (examples whose
    runs all failed); ``ranked`` False marks the unranked models after the ranked."""
    examples = sorted({x for r in rows for x in r["by_example"]})
    labels = short_names([(r["model"], r.get("variant", "default")) for r in rows])
    name_w = max((len(s) for s in labels), default=0) * CHAR + 12
    heads = examples + ["overall"]
    head_len = max(len(h) for h in heads) * HEAD_CHAR
    cos = math.cos(math.radians(ANGLE))
    head_h = head_len * cos + 12
    left = PAD + RANK_W + name_w
    grid_w = len(examples) * CW + TOTAL_GAP + CW
    top = PAD + (52 if subtitle else 34) + head_h
    split = sum(1 for r in rows if r.get("ranked", True))
    rest_gap = REST_GAP if 0 < split < len(rows) else 0
    grid_h = len(rows) * CH + rest_gap
    legend_y = top + grid_h + 18
    legend_w = 140 + 200 + 28 + CW + 190 + CW + 6 + len("not run") * CHAR
    width = math.ceil(max(left + grid_w + head_len * cos - CW / 2, PAD + legend_w) + PAD)
    height = math.ceil(legend_y + 40)

    def col_x(j: int) -> float:
        return left + j * CW + (TOTAL_GAP if j == len(examples) else 0)

    def row_y(i: int) -> float:
        return top + i * CH + (rest_gap if i >= split else 0)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
           f'width="{width}" height="{height}" role="img" '
           f'aria-label="{escape(title, {chr(34): "&quot;"})}" font-family="{FONT}">',
           "<!-- Generated by `omega report` from bench/results/*.json. "
           "Do not edit by hand. -->",
           f"<title>{escape(title)}</title>",
           '<defs><pattern id="hatch" width="5" height="5" patternUnits="userSpaceOnUse" '
           'patternTransform="rotate(45)">'
           f'<rect width="5" height="5" fill="{BG}"/>'
           f'<line x1="0" y1="0" x2="0" y2="5" stroke="{MUTED}" stroke-width="1.4"/>'
           "</pattern>"
           '<linearGradient id="scale" x1="0" x2="1" y1="0" y2="0">'
           + "".join(f'<stop offset="{_f(k / (len(SCALE) - 1))}" stop-color="{c}"/>'
                     for k, c in enumerate(SCALE))
           + "</linearGradient></defs>",
           f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="10" '
           f'fill="{BG}" stroke="{BORDER}"/>',
           _text(PAD, PAD + 14, title, 15, weight="600")]
    if subtitle:
        out.append(_text(PAD, PAD + 34, subtitle, 12, MUTED))
    # column headers, rotated, starting just above their column's centre
    for j, h in enumerate(heads):
        x, y = col_x(j) + CW / 2, top - 6
        out.append(_text(x, y, h, 10.5, INK if j < len(examples) else MUTED,
                         weight="normal" if j < len(examples) else "600",
                         extra=f' transform="rotate(-{ANGLE} {_f(x)} {_f(y)})"'))
    for i, (r, name) in enumerate(zip(rows, labels)):
        y = row_y(i)
        ty = y + CH / 2 + 4
        if r.get("rank"):
            out.append(_text(PAD + RANK_W - 8, ty, r["rank"], 11, MUTED, "end"))
        out.append(_text(PAD + RANK_W, ty, name, 11))
        cells = [(r["by_example"].get(x), x in r.get("failed", ())) for x in examples]
        cells.append((r["share"], False))
        for j, (share, bad) in enumerate(cells):
            x = col_x(j)
            box = (f'x="{_f(x + 0.5)}" y="{_f(y + 0.5)}" width="{CW - 1}" '
                   f'height="{CH - 1}"')
            if share is None:
                out.append(f'<rect {box} fill="none" stroke="{GRID}" stroke-width="0.8"/>')
                continue
            if bad:
                out.append(f'<rect {box} fill="url(#hatch)"/>')
                continue
            fill = colour(share)
            out.append(f'<rect {box} fill="{fill}"/>')
            out.append(_text(x + CW / 2, ty, f"{share:.0%}", 9.5, text_colour(fill), "middle",
                             weight="600" if j == len(examples) else "normal"))
    if rest_gap:
        y = row_y(split) - rest_gap / 2
        out.append(f'<line x1="{PAD}" y1="{_f(y)}" x2="{_f(left + grid_w)}" y2="{_f(y)}" '
                   f'stroke="{GRID}" stroke-dasharray="3 3"/>')
    # legend: the colour scale, then the two kinds of empty cells
    lx, bar = PAD, 200
    out.append(_text(lx, legend_y + 10, "Share of the best gain:", 11, MUTED))
    sx = lx + 140
    out.append(f'<rect x="{_f(sx)}" y="{_f(legend_y)}" width="{bar}" height="12" '
               f'fill="url(#scale)" stroke="{BORDER}" stroke-width="0.6"/>')
    for k in range(5):
        tx = sx + bar * k / 4
        out.append(f'<line x1="{_f(tx)}" y1="{_f(legend_y + 12)}" x2="{_f(tx)}" '
                   f'y2="{_f(legend_y + 16)}" stroke="{MUTED}" stroke-width="0.8"/>')
        out.append(_text(tx, legend_y + 27, f"{25 * k}%", 10, MUTED, "middle"))
    fx = sx + bar + 28
    out.append(f'<rect x="{_f(fx)}" y="{_f(legend_y - 1)}" width="{CW - 1}" height="{CH - 4}" '
               'fill="url(#hatch)"/>')
    out.append(_text(fx + CW + 6, legend_y + 10, "all runs failed (counts as 0%)", 11, MUTED))
    mx = fx + CW + 190
    out.append(f'<rect x="{_f(mx)}" y="{_f(legend_y - 1)}" width="{CW - 1}" height="{CH - 4}" '
               f'fill="none" stroke="{GRID}" stroke-width="0.8"/>')
    out.append(_text(mx + CW + 6, legend_y + 10, "not run", 11, MUTED))
    out.append("</svg>")
    return "\n".join(out) + "\n"
