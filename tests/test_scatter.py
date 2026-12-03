# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from omega_transform.scatter import (chart, pareto, place_labels, short_name, speed_points,
                                     speed_section, unique_names)

SVG = "{http://www.w3.org/2000/svg}"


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


class LabelTest(unittest.TestCase):
    def test_labels_do_not_overlap(self):
        pts = [(100 + 7 * i, 200 + (i % 4) * 5) for i in range(30)]
        texts = [f"label number {i}" for i in range(30)]
        placed = place_labels(pts, texts, list(range(30)), set())
        boxes = list(placed.values())
        for a in range(len(boxes)):
            for b in range(a + 1, len(boxes)):
                x = boxes[a][0] < boxes[b][2] and boxes[b][0] < boxes[a][2]
                y = boxes[a][1] < boxes[b][3] and boxes[b][1] < boxes[a][3]
                self.assertFalse(x and y, (boxes[a], boxes[b]))
        self.assertLess(len(placed), 30)  # crowded: some stay unlabelled

    def test_must_points_are_labelled(self):
        pts = [(100 + 2 * i, 200) for i in range(10)]
        placed = place_labels(pts, ["xxxxxxxxxxxx"] * 10, list(range(10)), {0, 9})
        self.assertIn(0, placed)
        self.assertIn(9, placed)

    def test_chart_labels_are_unique(self):
        pts = points(20) + [{"label": "model-1:latest", "speed": 3.0, "quality": 0.3,
                             "think": False}]
        root = ET.fromstring(chart(pts, "t"))
        texts = [t.text for t in root.iter(SVG + "text")]
        labels = [t for t in texts if t and t.startswith("model-")]
        self.assertEqual(len(labels), len(set(labels)))


class ChartTest(unittest.TestCase):
    def test_deterministic_and_order_independent(self):
        pts = points()
        a = chart(pts, "ex: quality & speed")
        self.assertEqual(a, chart(list(reversed(pts)), "ex: quality & speed"))
        root = ET.fromstring(a)  # well-formed, escaped
        self.assertEqual(root.get("width"), "760")
        self.assertIn("ex: quality &amp; speed", a)

    def test_empty_and_one_point(self):
        self.assertIsNone(chart([], "t"))
        svg = chart([{"label": "m", "speed": 12.5, "quality": 1.0, "think": False}], "t")
        root = ET.fromstring(svg)
        self.assertEqual(len(list(root.iter(SVG + "circle"))), 2)  # the point and the legend
        self.assertIn(">m</text>", svg)

    def test_log_scale_only_for_wide_ranges(self):
        narrow = chart([{"label": "a", "speed": 10, "quality": 1, "think": False},
                        {"label": "b", "speed": 50, "quality": 0.5, "think": False}], "t")
        wide = chart([{"label": "a", "speed": 2, "quality": 1, "think": False},
                      {"label": "b", "speed": 50, "quality": 0.5, "think": False}], "t")
        self.assertIn("linear scale", narrow)
        self.assertIn("log scale", wide)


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
        self.assertEqual(speed_section("ex", rows), ("", {}))

    def test_section_and_report(self):
        from omega_transform.report import render
        results = [run("a", 2.0, 10), run("b", 1.0, 60),
                   run("c", 1.0, 30, provider="openrouter")]
        pages = render(results, examples=["ex"])
        self.assertIn("assets/benchmarks/ex-speed.svg", pages)
        self.assertIn("![ex, local: quality against speed](../assets/benchmarks/ex-speed.svg)",
                      pages["benchmarks/ex.md"])
        self.assertNotIn(">c</text>", pages["assets/benchmarks/ex-speed.svg"])
        text, files = speed_section("ex", [], "Apple M1 Max")
        self.assertEqual((text, files), ("", {}))

    def test_write_report_places_and_prunes_charts(self):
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
            stale = root / "docs" / "assets" / "benchmarks" / "gone-speed.svg"
            stale.parent.mkdir(parents=True)
            stale.write_text("<svg/>", encoding="utf-8")
            write_report(results, out)
            self.assertTrue((root / "docs" / "assets" / "benchmarks" / "ex-speed.svg").exists())
            self.assertFalse(stale.exists())


if __name__ == "__main__":
    unittest.main()
