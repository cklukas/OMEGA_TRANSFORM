# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
import json
import tempfile
import unittest
from pathlib import Path

from omega_transform.heatmap import heatmap, short_names


def rows():
    return [
        {"model": "a:1", "variant": "think", "rank": "1", "share": 0.75,
         "by_example": {"x": 1.0, "y": 0.5}, "failed": []},
        {"model": "hf.co/u/b-GGUF:Q4_K_M", "variant": "no-think", "rank": "2", "share": 0.25,
         "by_example": {"x": 0.5, "y": 0.0}, "failed": ["y"]},
        {"model": "org/c:free", "variant": "think", "rank": "", "ranked": False, "share": 0.1,
         "by_example": {"x": 0.1}, "failed": []},
    ]


class HeatmapTest(unittest.TestCase):
    def test_short_names(self):
        self.assertEqual(short_names([("hf.co/user/Model-7B-GGUF:Q4_K_M", "default"),
                                      ("org/m:free", "default"), ("x:latest", "default")]),
                         ["Model-7B", "m", "x"])
        # the variant is shown only when the rows mix variants
        self.assertEqual(short_names([("a:1", "think"), ("b:2", "think")]), ["a:1", "b:2"])
        # running without reasoning is the standard and is not named
        self.assertEqual(short_names([("a:1", "think"), ("a:1", "no-think")]),
                         ["a:1 (think)", "a:1"])
        # names that would collide fall back to a longer form
        names = short_names([("one/m:free", "default"), ("two/m:free", "default"),
                             ("hf.co/u/q:Q4_K_M", "default"), ("hf.co/u/q:Q8_0", "default")])
        self.assertEqual(len(set(names)), 4)  # unique, as on the bar charts (chart_labels)
        self.assertEqual(names[2:], ["q:Q4_K_M", "q:Q8_0"])
        same = short_names([("m", "default"), ("m", "default")])
        self.assertEqual(len(set(same)), 2)

    def test_cells(self):
        text = heatmap(rows(), "Local models: share", "Rows in ranking order")
        self.assertIn('    title "Local models: share"\n    subtitle "Rows in ranking order"\n',
                      text)
        self.assertTrue(text.startswith("```mermaid\n---\nconfig:\n  heatmap:\n"))
        self.assertIn("    valueFormat: percent\n", text)
        self.assertIn("\nheatmap-beta\n", text)
        self.assertIn('    title "Local models: share"\n', text)
        self.assertIn('    columns ["x", "y"]\n    summary "overall"\n', text)
        rows_ = [line for line in text.splitlines()
                 if line.startswith(("    row ", "    separator"))]
        self.assertEqual(rows_, [
            '    row "1" "a:1 (think)" [1, 0.5] [0.75]',
            '    row "2" "b" [0.5, failed] [0.25]',              # all runs failed on y
            '    separator',                                   # ranked above, unranked below
            '    row "" "c (think)" [0.1, ] [0.1]',             # unranked, not run on y
        ])
        self.assertTrue(text.endswith("```\n"))

    def test_deterministic(self):
        self.assertEqual(heatmap(rows(), "t"), heatmap(rows(), "t"))
        self.assertNotIn("nan", heatmap(rows(), "t"))
        self.assertNotIn("subtitle", heatmap(rows(), "t"))
        # no separator when every model is ranked, or none is
        ranked = [dict(r, ranked=True) for r in rows()]
        self.assertNotIn("separator", heatmap(ranked, "t"))
        self.assertNotIn("separator", heatmap([dict(r, ranked=False) for r in rows()], "t"))

    def test_report_shows_the_heatmap_with_the_ranking_numbers(self):
        from omega_transform.bench import RESULT_SCHEMA
        from omega_transform.report import write_report
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp) / "bench" / "results"
            results.mkdir(parents=True)
            runs = [("x", "m:1", 2.0), ("x", "n:1", 4.0), ("y", "m:1", 3.0), ("y", "n:1", 1.5)]
            for i, (ex, model, best) in enumerate(runs):
                (results / f"{i}.json").write_text(json.dumps(
                    {"schema": RESULT_SCHEMA, "example": ex, "model": model,
                     "minutes_budget": 5, "best_score": best, "initial_score": 1.0,
                     "improvement": best, "attempts": 1, "ok": 1, "started": str(i)}),
                    encoding="utf-8", newline="\n")
            out = Path(tmp) / "docs" / "benchmarks.md"
            write_report(results, out)
            text = out.read_text(encoding="utf-8")
            self.assertIn("heatmap-beta", text)
            # n gains 3 on x (the best), m gains 1: m's share there is 1/3
            self.assertIn('"m:1" [0.3333, 1]', text)
            self.assertIn('"n:1" [1, 0.25]', text)


if __name__ == "__main__":
    unittest.main()
