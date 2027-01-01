# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from omega_transform import docgen, report
from omega_transform.docgen import out_of_date, pages

ROOT = Path(__file__).resolve().parent.parent


class DocsTest(unittest.TestCase):
    def test_generated_pages_are_current(self):
        self.assertEqual(out_of_date(ROOT), [], "run `python3 -m omega_transform docs`")

    def test_a_result_not_committed_yet_does_not_outdate_the_pages(self):
        load = report.load_results
        others = docgen.untracked(ROOT / "bench" / "results")  # a grid may run right now

        def with_new(folder, skip=()):
            rows = load(folder, skip)
            if "new.json" in skip or not rows:
                return rows
            best = max(rows, key=lambda r: r.get("improvement") or 0)
            return [*rows, {**best, "model": "newcomer", "_file": "new.json",
                            "best_score": best["best_score"] * 2,
                            "improvement": best["improvement"] * 2}]
        with mock.patch.object(report, "load_results", with_new):
            with mock.patch.object(docgen, "untracked", return_value={"new.json", *others}):
                self.assertEqual(out_of_date(ROOT), [])
            with mock.patch.object(docgen, "untracked", return_value=set()):  # committed
                self.assertNotEqual(out_of_date(ROOT), [])

    @unittest.skipUnless(shutil.which("git"), "needs git")
    def test_untracked_files(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("old.json", "new ü.json"):
                Path(d, name).write_text("{}", encoding="utf-8")
            with mock.patch.dict("os.environ", {"GIT_CEILING_DIRECTORIES": str(Path(d).parent)}):
                self.assertEqual(docgen.untracked(Path(d)), set())  # no repository
                subprocess.run(["git", "init", "-q"], cwd=d, check=True)
                subprocess.run(["git", "add", "old.json"], cwd=d, check=True)
                self.assertEqual(docgen.untracked(Path(d)) - {".git"}, {"new ü.json"})

    def test_every_example_page_is_in_the_navigation(self):
        nav = (ROOT / "ckdocs.yml").read_text(encoding="utf-8")
        for rel in pages():
            if rel.startswith("docs/examples/"):
                self.assertIn(f"- {rel}\n", nav, f"add {rel} to the nav in ckdocs.yml")

    def test_every_benchmark_page_is_in_the_navigation(self):
        import json
        from omega_transform.report import load_results, render
        nav = (ROOT / "ckdocs.yml").read_text(encoding="utf-8")
        check_file = ROOT / "bench" / "model-check.json"
        check = json.loads(check_file.read_text(encoding="utf-8")) if check_file.exists() \
            else None
        folder = ROOT / "bench" / "results"
        for rel in render(load_results(folder, docgen.untracked(folder)), check):
            if not rel.endswith(".md"):
                continue
            with self.subTest(page=rel):
                # `page:` also names the page of a group with pages below it.
                self.assertRegex(nav, rf"(- |page: )docs/{rel}\n",
                                 f"add docs/{rel} to the nav in ckdocs.yml")

    def test_the_front_page_shows_the_chart_of_the_benchmark_page(self):
        from omega_transform.docgen import CHART_END, CHART_START, start_page
        from omega_transform.releases import load
        from omega_transform.report import load_results, render
        folder = ROOT / "bench" / "results"
        releases = load(ROOT / "bench" / "model-releases.json")
        front = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
        chart = front.split(CHART_START)[1].split(CHART_END)[0].strip()
        self.assertTrue(chart.startswith("```mermaid\n"))
        self.assertTrue(any(
            chart in render(load_results(folder, skip), None, releases)["benchmarks.md"]
            for skip in ((), docgen.untracked(folder))), "run `python3 -m omega_transform docs`")
        # without results the block is empty, and the text around it stays
        text = f"before\n{CHART_START}\nold\n{CHART_END}\nafter"
        page = start_page(text, [], [], {})
        self.assertNotIn("old", page)
        self.assertTrue(page.startswith("before\n") and page.endswith("\nafter"))

    def test_example_page(self):
        from omega_transform.config import load_config
        from omega_transform.docgen import example_page
        cfg = load_config(ROOT / "examples" / "toy")
        self.assertIn("has not been benchmarked yet", example_page("toy", "Testing", cfg, []))
        steps = [{"minutes": 0, "score": 1, "mode": "initial", "status": "ok",
                  "idea": "initial program"},
                 {"minutes": 1, "score": None, "mode": "explore/rewrite/x", "status": "invalid",
                  "idea": "a | broken idea"},
                 {"minutes": 2, "score": 5, "mode": "sweep/explore/diff/x", "status": "ok",
                  "idea": "tuned K=5"}]
        result = {"example": cfg.name, "model": "m", "variant": "no-think", "best_score": 5,
                  "initial_score": 1, "improvement": 5.0, "answers_to_best": 7,
                  "answers_budget": 100, "started": "2026-10-13T00:00:00",
                  "best_lineage": steps, "best_diff": "--- initial\n+++ best\n+```\n"}
        page = example_page("toy", "Testing", cfg, [result])
        self.assertIn("**m**", page)  # without reasoning: the standard, not named
        self.assertIn("reached after 7 model requests (budget: 100 answers plus fix-ups)", page)
        self.assertIn("| 1 | invalid | rewrite | a / broken idea |", page)
        self.assertIn("| 2 | 5 | parameter sweep | tuned K=5 |", page)
        self.assertIn("````diff\n", page)  # a fence longer than the backticks inside

    def test_example_page_with_repeated_runs(self):
        from omega_transform.config import load_config
        from omega_transform.docgen import example_page
        cfg = load_config(ROOT / "examples" / "toy")

        def run(best, started, cpu, **kw):
            return dict(example=cfg.name, model="m", variant="think", best_score=best,
                        initial_score=1, improvement=best, answers_to_best=4, improvements=1,
                        answers_budget=100, started=started, machine={"cpu": cpu},
                        model_size_gb=3.3, **kw)
        results = [run(2, "1", "Apple M1 Max"), run(4, "2", "Apple M1 Max"),
                   run(1, "3", "Apple M1 Max", error="answer stopped: reasoning exceeded"),
                   run(5, "4", "Other")]
        page = example_page("toy", "Testing", cfg, results)
        # runs from several machines are pooled: one row per model and mode
        self.assertIn("| Model | Size | Runs | Best | Gain |", page)
        self.assertIn("| m (think) | 3.3 GB | 4 (1 failed) | 3 ± 1.82574 "
                      "| ×3.00 ± 1.83 | 4 | 1 |", page)
        self.assertNotIn("Apple", page)

    def test_every_setting_is_described(self):
        page = pages()["docs/configuration.md"]
        for line in page.splitlines():
            if line.startswith("| `"):
                self.assertFalse(line.rstrip().endswith("|  |"), f"undocumented: {line}")


if __name__ == "__main__":
    unittest.main()
