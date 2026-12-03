# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from omega_transform.figures import INK
from omega_transform.heatmap import SCALE, WHITE, colour, contrast, heatmap, short_names, text_colour

NS = "{http://www.w3.org/2000/svg}"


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
    def test_colour_scale(self):
        self.assertEqual(colour(0), SCALE[0])
        self.assertEqual(colour(1), SCALE[-1])
        self.assertEqual(colour(-0.5), SCALE[0])   # clamped
        self.assertEqual(colour(1.7), SCALE[-1])
        self.assertEqual(colour(0.5), SCALE[4])    # the middle stop
        # light for low, dark for high: luminance falls monotonically
        lum = [contrast(colour(k / 20), "#000000") for k in range(21)]
        self.assertEqual(lum, sorted(lum, reverse=True))

    def test_text_contrasts_with_its_fill(self):
        self.assertEqual(text_colour(colour(0)), INK)
        self.assertEqual(text_colour(colour(1)), WHITE)
        # where ink and white contrast equally (a fill of luminance ~0.21), both reach
        # 4:1; everywhere else the better of the two does more
        for k in range(101):
            fill = colour(k / 100)
            self.assertGreaterEqual(contrast(text_colour(fill), fill), 4.0, fill)

    def test_short_names(self):
        self.assertEqual(short_names([("hf.co/user/Model-7B-GGUF:Q4_K_M", "default"),
                                      ("org/m:free", "default"), ("x:latest", "default")]),
                         ["Model-7B", "m", "x"])
        # the variant is shown only when the rows mix variants
        self.assertEqual(short_names([("a:1", "think"), ("b:2", "think")]), ["a:1", "b:2"])
        self.assertEqual(short_names([("a:1", "think"), ("a:1", "no-think")]),
                         ["a:1 (think)", "a:1 (no-think)"])
        # names that would collide fall back to a longer form
        names = short_names([("one/m:free", "default"), ("two/m:free", "default"),
                             ("hf.co/u/q:Q4_K_M", "default"), ("hf.co/u/q:Q8_0", "default")])
        self.assertEqual(len(set(names)), 4)  # unique, as on the bar charts (chart_labels)
        self.assertEqual(names[2:], ["q:Q4_K_M", "q:Q8_0"])
        same = short_names([("m", "default"), ("m", "default")])
        self.assertEqual(len(set(same)), 2)

    def test_cells(self):
        svg = heatmap(rows(), "Local models: share")
        root = ET.fromstring(svg)
        texts = [t.text for t in root.iter(NS + "text")]
        for value in ("100%", "50%", "75%", "25%", "10%"):
            self.assertIn(value, texts)
        self.assertIn("b (no-think)", texts)  # short names
        self.assertIn("c (think)", texts)
        rects = list(root.iter(NS + "rect"))
        self.assertEqual(sum(r.get("fill") == "url(#hatch)" for r in rects), 2)  # 1 + legend
        # c has no result on y: an empty cell, like the legend's "not run"
        self.assertEqual(sum(r.get("fill") == "none" for r in rects), 2)
        self.assertIn(colour(1.0), [r.get("fill") for r in rects])

    def test_deterministic(self):
        self.assertEqual(heatmap(rows(), "t", "s"), heatmap(rows(), "t", "s"))
        self.assertNotIn("nan", heatmap(rows(), "t"))

    def test_report_writes_the_heatmap_with_the_ranking_numbers(self):
        from omega_transform.bench import RESULT_SCHEMA
        from omega_transform.report import heatmaps, load_results, write_report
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
            assets = out.parent / "assets" / "benchmarks"
            assets.mkdir(parents=True)
            (assets / "heatmap-cloud.svg").write_text("old", encoding="utf-8")
            (assets / "other.svg").write_text("keep", encoding="utf-8")
            write_report(results, out)
            self.assertEqual(sorted(p.name for p in assets.iterdir()),
                             ["heatmap-local.svg", "other.svg"])
            self.assertIn("(assets/benchmarks/heatmap-local.svg)", out.read_text())
            svg = (assets / "heatmap-local.svg").read_text(encoding="utf-8")
            self.assertEqual(svg, heatmaps(load_results(results))["assets/benchmarks/heatmap-local.svg"])
            texts = [t.text for t in ET.fromstring(svg).iter(NS + "text")]
            # n gains 3 on x (the best), m gains 1: m's share there is 1/3
            self.assertIn("33%", texts)
            self.assertIn("100%", texts)


if __name__ == "__main__":
    unittest.main()
