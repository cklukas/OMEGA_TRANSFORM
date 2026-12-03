# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""The overall ranking as a heatmap for the benchmark overview page.

One row per model in ranking order, one column per example; a cell's colour is
the model's share of the best gain on that example, exactly the number the
ranking averages (``report._summary``'s ``by_example``). A last column repeats
the model's overall share. A cell whose runs all failed is hatched (it counts as
0% in the ranking); an example without a result of the model stays empty.

The chart is a Mermaid ``heatmap-beta`` block, a chart type that ckdocs renders
(ck-git-hosting 3acdfe5 or later) with ColorBrewer's colour-blind safe YlGnBu
scale: light yellow for 0%, dark blue for 100%. Standard library only and
deterministic: the same rows give the same text.
"""
from __future__ import annotations


def short_names(rows: list[tuple[str, str]]) -> list[str]:
    """Unique short labels for (model, variant) rows, the same as on the bar charts
    (``report.chart_labels``): the variant in brackets only when the rows mix
    variants, a longer form of the name where two would collide."""
    from .report import chart_labels
    return chart_labels([{"model": m, "variant": v} for m, v in rows])


def _quote(text: str) -> str:
    return '"' + str(text).replace('"', "'") + '"'


def _cell(share: float | None, failed: bool) -> str:
    if failed:
        return "failed"
    if share is None:
        return ""
    return f"{min(1.0, max(0.0, float(share))):.4f}".rstrip("0").rstrip(".") or "0"


def heatmap(rows: list[dict], title: str, subtitle: str = "") -> str:
    """The Mermaid block of one group's ranking. ``rows`` in ranking order, each a
    dict with ``model``, ``variant``, ``rank`` (text, "" for an unranked model),
    ``share`` (overall), ``by_example`` ({example: share}) and ``failed`` (examples
    whose runs all failed); ``ranked`` False marks the unranked models after the
    ranked ones, set apart by a dashed separator."""
    examples = sorted({x for r in rows for x in r["by_example"]})
    labels = short_names([(r["model"], r.get("variant", "default")) for r in rows])
    out = ["```mermaid\n---\nconfig:\n  heatmap:\n"
           "    valueFormat: percent\n    decimals: 0\n    min: 0\n    max: 1\n"
           '    legendTitle: "Share of the best gain:"\n'
           '    failedLabel: "all runs failed (counts as 0%)"\n'
           '    emptyLabel: "not run"\n---\nheatmap-beta\n',
           f"    title {_quote(title)}\n",
           f"    subtitle {_quote(subtitle)}\n" if subtitle else "",
           "    columns [" + ", ".join(map(_quote, examples)) + "]\n",
           '    summary "overall"\n']
    split = sum(1 for r in rows if r.get("ranked", True))
    for i, (r, name) in enumerate(zip(rows, labels)):
        if i == split and 0 < split:
            out.append("    separator\n")
        failed = set(r.get("failed", ()))
        cells = ", ".join(_cell(r["by_example"].get(x), x in failed) for x in examples)
        out.append(f"    row {_quote(r.get('rank') or '')} {_quote(name)} [{cells}] "
                   f"[{_cell(r['share'], False)}]\n")
    out.append("```\n")
    return "".join(out)
