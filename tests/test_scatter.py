# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
import tempfile
import unittest
from pathlib import Path

from omega_transform.scatter import (chart, pareto, short_name, speed_points, speed_section,
                                     unique_names, x_range)


def run(model, gain, speed, variant="no-think", **kw):
    return dict(example="ex", model=model, variant=variant, initial_score=1.0,
                best_score=1.0 + gain, improvement=1.0 + gain, gen_tokens_per_s=speed,
                started=model + variant, machine={"cpu": "Apple M1 Max"}, **kw)


def points(n=12):
    return [{"label": f"model-{i}:latest", "speed": 2.0 + 9.0 * i,
             "quality": ((i * 37) % 11) / 10, "think": i % 3 == 0} for i in range(n)]


class ParetoTest(unittest.TestCase):
    def test_front(self):
        pts = [(10, 0.5), (20, 0.9), (30, 0.2), (5, 1.0), (15, 0.4), (30, 0.1)]
        self.assertEqual(pareto(pts), [3, 1, 2])

    def test_equal_points_and_ties(self):
        self.assertEqual(pareto([(10, 0.5), (10, 0.5)]), [0, 1])
        # a slower model that is better only within the tolerance is not on the front
        self.assertEqual(pareto([(5, 1.0), (50, 0.999)]), [1])
        self.assertEqual(pareto([(5, 1.0), (50, 0.9)]), [0, 1])

    def test_empty_and_single(self):
        self.assertEqual(pareto([]), [])
        self.assertEqual(pareto([(3, 0)]), [0])


class NamesTest(unittest.TestCase):
    def test_short_name(self):
        self.assertEqual(short_name("hf.co/LiquidAI/LFM3-1.7B-GGUF:Q4_K_M (think)"),
                         "LFM3-1.7B think")
        self.assertEqual(short_name("gemma4:latest (no-think)"), "gemma4")
        self.assertEqual(short_name("qwen3.6:27b-coding-mtp-q4_K_M"), "qwen3.6:27b-coding-mtp")
        self.assertEqual(short_name("ternary-bonsai-2.5:27b-q2_0"), "ternary-bonsai-2.5:27b")
        self.assertLessEqual(len(short_name("a" * 60 + " (think)")), 24)

    def test_unique(self):
        names = ["a/x:latest", "b/x:latest", "x (think)", "y", "y"]
        out = unique_names(names)
        self.assertEqual(len(set(out)), len(out))
        self.assertEqual(out[2], "x think")


class ChartTest(unittest.TestCase):
    def test_labels_are_unique_and_the_front_is_always_labelled(self):
        pts = points(20) + [{"label": "model-1:latest", "speed": 3.0, "quality": 0.3,
                             "think": False}]
        text = chart(pts, "t")
        labels = [c.split(", ")[-1].lstrip("!").strip('"')
                  for line in text.splitlines() if line.lstrip().startswith("scatter ")
                  for c in line.split("[", 1)[1].rstrip("]").split("), (")]
        labels = [x.rstrip(")") for x in labels]
        self.assertEqual(len(labels), 21)
        self.assertEqual(len(labels), len(set(labels)))
        front = [line for line in text.splitlines() if 'scatter "Pareto front' in line]
        self.assertTrue(front and all(', !"' in line for line in front))
        others = [line for line in text.splitlines() if 'scatter "other models' in line]
        self.assertTrue(others and not any("!" in line for line in others))

    def test_deterministic_and_order_independent(self):
        pts = points()
        a = chart(pts, 'ex: "quality" & speed')
        self.assertEqual(a, chart(list(reversed(pts)), 'ex: "quality" & speed'))
        self.assertTrue(a.startswith("```mermaid\n---\nconfig:\n  xyChart:\n"))
        self.assertTrue(a.endswith("```\n"))
        self.assertIn("    title \"ex: 'quality' & speed\"\n", a)
        self.assertIn("\nxychart-beta\n", a)
        self.assertIn("    line {step: pre, marker: none", a)
        self.assertIn("marker: diamond", a)  # the points that ran with reasoning

    def test_empty_and_one_point(self):
        self.assertIsNone(chart([], "t"))
        text = chart([{"label": "m", "speed": 12.5, "quality": 1.0, "think": False}], "t")
        self.assertIn('scatter "Pareto front" {color: "#', text)
        self.assertIn('[(12.5, 100, !"m")]', text)
        self.assertNotIn("    line ", text)  # a front of one point needs no line

    def test_log_scale_only_for_wide_ranges(self):
        narrow = chart([{"label": "a", "speed": 10, "quality": 1, "think": False},
                        {"label": "b", "speed": 50, "quality": 0.5, "think": False}], "t")
        wide = chart([{"label": "a", "speed": 2, "quality": 1, "think": False},
                      {"label": "b", "speed": 50, "quality": 0.5, "think": False}], "t")
        self.assertIn("linear scale", narrow)
        self.assertNotIn("scale: log", narrow)
        self.assertIn("log scale", wide)
        self.assertIn("    xAxis:\n      scale: log\n", wide)
        self.assertEqual(x_range([2, 50]), (True, 1.54, 65.0))
        self.assertEqual(x_range([10, 50]), (False, 0.0, 60.0))


class DataTest(unittest.TestCase):
    def test_speed_points_use_the_share_of_the_best_mean_gain(self):
        from omega_transform.report import aggregate, run_groups
        results = [run("a", 2.0, 10), run("a", 4.0, 30), run("b", 1.5, 60),
                   run("c", 0.0, 5, error="no answer"), run("d", 1.0, None)]
        rows = [aggregate(rs) for rs in run_groups(results)["ex"].values()]
        pts = {p["label"]: p for p in speed_points(rows)}
        self.assertEqual(sorted(pts), ["a (no-think)", "b (no-think)"])
        self.assertAlmostEqual(pts["a (no-think)"]["quality"], 1.0)
        self.assertAlmostEqual(pts["a (no-think)"]["speed"], 20.0)
        self.assertAlmostEqual(pts["b (no-think)"]["quality"], 0.5)

    def test_no_gain_no_chart(self):
        from omega_transform.report import aggregate, run_groups
        rows = [aggregate(rs) for rs in
                run_groups([run("a", 0.0, 10), run("b", 0.0, 20)])["ex"].values()]
        self.assertEqual(speed_section("ex", rows), "")

    def test_section_and_report(self):
        from omega_transform.report import render
        results = [run("a", 2.0, 10), run("b", 1.0, 60),
                   run("c", 1.0, 30, provider="openrouter")]
        pages = render(results, examples=["ex"])
        self.assertEqual([p for p in pages if not p.endswith(".md")], [])
        page = pages["benchmarks/ex.md"]
        self.assertIn("### Quality against speed\n", page)
        self.assertIn('    title "ex, local: quality against speed"\n', page)
        chart_text = page.split('title "ex, local: quality against speed"', 1)[1].split("```")[0]
        self.assertIn('"a"', chart_text)
        self.assertNotIn('"c"', chart_text)  # cloud models are left out
        self.assertEqual(speed_section("ex", [], "Apple M1 Max"), "")

    def test_write_report_removes_the_old_svg_charts(self):
        import json
        from omega_transform.bench import RESULT_SCHEMA
        from omega_transform.report import write_report
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "bench" / "results"
            results.mkdir(parents=True)
            for i, r in enumerate([run("a", 2.0, 10), run("b", 1.0, 60)]):
                r["schema"] = RESULT_SCHEMA
                (results / f"{i}.json").write_text(json.dumps(r), encoding="utf-8")
            out = root / "docs" / "benchmarks.md"
            assets = root / "docs" / "assets" / "benchmarks"
            assets.mkdir(parents=True)
            for name in ("ex-speed.svg", "heatmap-local.svg"):
                (assets / name).write_text("<svg/>", encoding="utf-8")
            write_report(results, out)
            self.assertFalse(assets.exists())
            self.assertIn("xychart-beta", (root / "docs" / "benchmarks" / "ex.md").read_text())


if __name__ == "__main__":
    unittest.main()
