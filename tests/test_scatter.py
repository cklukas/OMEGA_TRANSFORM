# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
import tempfile
import unittest
from pathlib import Path

from omega_transform.scatter import (COLORS, chart, developer_colors, developer_fronts, pareto, short_name, size_points, size_section,
                                     unique_names, x_range)


def points(n=12):
    return [{"label": f"model-{i}:latest", "size": 2.0 + 9.0 * i,
             "quality": ((i * 37) % 11) / 10, "think": i % 3 == 0} for i in range(n)]


class ParetoTest(unittest.TestCase):
    def test_front(self):
        # (size, quality): smaller and better wins
        pts = [(10, 0.5), (20, 0.9), (30, 0.2), (5, 0.3), (15, 0.4), (40, 1.0)]
        self.assertEqual(pareto(pts), [3, 0, 1, 5])

    def test_equal_points_and_ties(self):
        self.assertEqual(pareto([(10, 0.5), (10, 0.5)]), [0, 1])
        # a larger model that is better only within the tolerance is not on the front
        self.assertEqual(pareto([(5, 0.999), (50, 1.0)]), [0])
        self.assertEqual(pareto([(5, 0.9), (50, 1.0)]), [0, 1])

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
        pts = points(20) + [{"label": "model-1:latest", "size": 3.0, "quality": 0.3,
                             "think": False}]
        text = chart(pts, "t")
        labels = [c.split(", ")[-1].lstrip("!").strip('"')
                  for line in text.splitlines() if line.lstrip().startswith("scatter ")
                  for c in line.split("[", 1)[1].rstrip("]").split("), (")]
        labels = [x.rstrip(")") for x in labels]
        self.assertEqual(len(labels), 21)
        self.assertEqual(len(labels), len(set(labels)))
        dots = [line for line in text.splitlines() if line.lstrip().startswith("scatter ")]
        front = [line for line in dots if "bold: true" in line]
        self.assertTrue(front and all(line.count(', "') == 0 for line in front))
        others = [line for line in dots if line not in front]
        self.assertTrue(others and not any("!" in line for line in others))

    def test_deterministic_and_order_independent(self):
        pts = points()
        a = chart(pts, 'ex: "quality" & size')
        self.assertEqual(a, chart(list(reversed(pts)), 'ex: "quality" & size'))
        self.assertTrue(a.startswith("```mermaid\n---\nconfig:\n  xyChart:\n"))
        self.assertTrue(a.endswith("```\n"))
        self.assertIn("    title \"ex: 'quality' & size\"\n", a)
        self.assertIn("\nxychart-beta\n", a)
        self.assertIn('    line "best of all (5)" {step: post, marker: none, width: 7', a)
        self.assertIn("marker: diamond", a)  # the points that ran with reasoning

    def test_empty_and_one_point(self):
        self.assertIsNone(chart([], "t"))
        text = chart([{"label": "m", "size": 12.5, "quality": 1.0, "think": False}], "t")
        self.assertIn('scatter "size unknown (1)" {color: "#', text)
        self.assertIn('[(12.5, 100, !"m")]', text)
        self.assertNotIn("    line ", text)  # a front of one point needs no line

    def test_series_counts_in_legend(self):
        text = chart([{"label": "a", "size": 2, "quality": 0.8, "think": False},
                      {"label": "b", "size": 10, "quality": 0.9, "think": False},
                      {"label": "c", "size": 15, "quality": 0.5, "think": False},
                      {"label": "d", "size": 20, "quality": 0.4, "think": False}], "t")
        self.assertIn('scatter "size unknown (4)"', text)
        self.assertIn('line "best of all (2)"', text)

    def test_size_classes_have_markers_and_developers_have_fronts(self):
        def p(label, size, quality, who, cls, think=False):
            return {"label": label, "size": size, "quality": quality, "think": think,
                    "developer": who, "size_class": cls}
        small, big = "under 15B", "15B and up"
        pts = [p("g1", 4, 0.3, "Google", small), p("g2", 7, 0.7, "Google", small),
               p("g3", 16, 0.6, "Google", big), p("q1", 5, 0.2, "Alibaba (Qwen)", small),
               p("q2", 40, 0.8, "Alibaba (Qwen)", big), p("m1", 3, 0.4, "Microsoft", small),
               p("m2", 9, 0.3, "Microsoft", small), p("x", 20, 0.5, "", big),
               p("r (think)", 30, 0.1, "Google", big, True)]
        # g3 is larger and weaker than g2; Microsoft's front is m1 alone, so it has no line
        fronts = developer_fronts(pts)
        self.assertEqual({w: [q["label"] for q in g] for w, g in fronts.items()},
                         {"Google": ["g1", "g2"], "Alibaba (Qwen)": ["q1", "q2"]})
        text = chart(pts, "t")
        self.assertIn('line "Google (4)" {step: post, marker: none, width: 1.6, color: "#a54b1e"} '
                      '[(4, 30), (7, 70)]', text)
        self.assertIn('line "Alibaba (Qwen) (2)"', text)
        self.assertNotIn('"Microsoft', text)
        # each class is explained once in the legend, with all its points counted
        for name in ("under 15B (5)", "15B and up (3)", "reasoning on (1)"):
            self.assertEqual(text.count(f'scatter "{name}"'), 1)
        self.assertNotIn("size unknown", text)
        self.assertIn('scatter {color: "#a54b1e", marker: square} [(16, 60, "g3")]', text)
        self.assertIn('marker: diamond} [(30, 10, "r think")]', text)

    def test_a_developer_keeps_its_colour(self):
        self.assertEqual(developer_colors(["Google"]), {"Google": "#a54b1e"})
        both = developer_colors(["New lab", "Google"])
        self.assertEqual(both["Google"], "#a54b1e")
        self.assertEqual(len(set(developer_colors(list("abcde")).values())), len(COLORS))
        many = [{"label": f"{w}{i}", "size": 2.0 + i, "quality": 0.1 + i / 10, "think": False,
                 "developer": w} for w in "abcdefg" for i in range(2)]
        self.assertEqual(len(developer_fronts(many)), len(COLORS))  # the rest stay grey

    def test_log_scale_only_for_wide_ranges(self):
        narrow = chart([{"label": "a", "size": 10, "quality": 1, "think": False},
                        {"label": "b", "size": 50, "quality": 0.5, "think": False}], "t")
        wide = chart([{"label": "a", "size": 2, "quality": 1, "think": False},
                      {"label": "b", "size": 50, "quality": 0.5, "think": False}], "t")
        self.assertIn("linear scale", narrow)
        self.assertNotIn("scale: log", narrow)
        self.assertIn("log scale", wide)
        self.assertIn("    xAxis:\n      scale: log\n", wide)
        self.assertEqual(x_range([2, 50]), (True, 1.54, 65.0))
        self.assertEqual(x_range([10, 50]), (False, 0.0, 60.0))


class SizeSectionTest(unittest.TestCase):
    def entries(self):
        return [{"label": "big:70b", "size_gb": 40.0, "share": 0.9},
                {"label": "small:4b", "size_gb": 2.5, "share": 0.6},
                {"label": "cloud/x:free", "size_gb": 0.0, "share": 1.0},
                {"label": "mid:12b (think)", "size_gb": 7.0, "share": 0.5}]

    def test_points_leave_cloud_models_out(self):
        pts = size_points(self.entries())
        self.assertEqual([p["label"] for p in pts], ["big:70b", "mid:12b (think)", "small:4b"])
        self.assertTrue(next(p for p in pts if p["label"].startswith("mid"))["think"])

    def test_section(self):
        text = size_section(self.entries())
        self.assertIn("### Score against model size", text)
        self.assertIn('x-axis "model size, GB', text)
        self.assertEqual(size_section(self.entries()[:1]), "")  # one point: nothing to compare
        # only ranked models
        self.assertNotIn("mid:12b", size_section(self.entries(), ranked={"big:70b", "small:4b"}))


if __name__ == "__main__":
    unittest.main()
