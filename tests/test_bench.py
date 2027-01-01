# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
import json
import math
import tempfile
import unittest
from pathlib import Path

from omega_transform.bench import summarize
from omega_transform.config import load_config
from omega_transform.engine import Engine
from omega_transform.llm import ScriptedLLM
from omega_transform.report import render, score_at

from test_engine import TOY, incrementer


class BenchTest(unittest.TestCase):
    def test_finished_runs_leave_out_errors(self):
        from omega_transform.bench import finished_runs
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        errors = [(None, 12), ("RuntimeError: timed out", 0), (None, 0),
                  ("all 7 model requests failed: m: rate limited (HTTP 429); try again", 7),
                  ("all 16 model requests failed: m: answer stopped: the answer started "
                   "repeating itself", 16), (None, 9)]
        for i, (err, calls) in enumerate(errors):
            (tmp / f"{i}.json").write_text(json.dumps(
                {"example": f"ex{i}", "model": "m", "variant": "no-think", "error": err,
                 "llm_calls": calls, "stop_reason": "model errors" if i == 5 else "no progress"}),
                encoding="utf-8", newline="\n")
        (tmp / "broken.json").write_text("{", encoding="utf-8")
        # A model that gave no usable answer is a result; a rate limit or timeout is not.
        self.assertEqual(finished_runs(tmp), {("ex0", "m", "no-think"), ("ex4", "m", "no-think")})

    def test_a_retry_replaces_the_transient_failure(self):
        from omega_transform.bench import drop_transient
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        files = {}
        for name, ex, err in [("old", "ex", "RuntimeError: OpenRouter has no model 'm'"),
                              ("own", "ex", "all 3 model requests failed: m: answer stopped"),
                              ("other", "ex2", "rate limited (HTTP 429)"), ("new", "ex", None)]:
            files[name] = tmp / f"{name}.json"
            files[name].write_text(json.dumps({"example": ex, "model": "m",
                                               "variant": "think", "error": err}))
        self.assertEqual(drop_transient(tmp, "ex", "m", "think", keep=files["new"]),
                         [files["old"]])
        self.assertEqual(sorted(p.stem for p in tmp.glob("*.json")), ["new", "other", "own"])

    def test_summarize_run(self):
        cfg = load_config(TOY)
        cfg.search.iterations = 10
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        eng = Engine(cfg, Path(tmp), llm=ScriptedLLM(incrementer), log=lambda s: None)
        self.addCleanup(eng.close)
        eng.run()
        s = summarize(eng.db)
        self.assertEqual(s["initial_score"], 1)
        self.assertGreater(s["best_score"], 1)
        self.assertGreaterEqual(s["attempts"], 10)
        # fix-up requests come on top of the 10 budgeted answers
        self.assertEqual(s["attempts"] - s["fix_retries"], 10)
        self.assertEqual(s["progress"][0][1], 1)
        self.assertEqual(s["progress"][-1][1], s["best_score"])
        # How the best program came about: from the initial program to the best one.
        steps = s["best_lineage"]
        self.assertEqual(steps[0]["mode"], "initial")
        self.assertEqual(steps[-1]["score"], s["best_score"])
        self.assertTrue(all("status" in st and "minutes" in st for st in steps))
        self.assertTrue(s["best_diff"].startswith("--- initial\n+++ best\n"))
        self.assertIn("+", s["best_diff"])

    def test_inference_summary(self):
        from omega_transform.bench import inference_summary
        calls = [dict(total_seconds=t, load_seconds=l, prompt_tokens=1000, prompt_seconds=1.0,
                      gen_tokens=500, gen_seconds=10.0, stopped=0)
                 for t, l in ((20, 9.0), (30, 0.1), (40, 0.1))]
        s = inference_summary(calls)
        self.assertEqual((s["load_seconds"], s["median_call_seconds"]), (9.0, 30))
        self.assertEqual((s["prompt_tokens_per_s"], s["gen_tokens_per_s"]), (1000.0, 50.0))

    def test_render(self):
        base = {"example": "toy", "answers_budget": 8, "initial_score": 1.0,
                "machine": {"cpu": "M1"}, "statuses": {"ok": 3, "edit_error": 1},
                "attempts": 4, "ok": 3, "llm_calls": 4, "mean_llm_seconds": 20}
        results = [
            dict(base, model="a:1b", best_score=2.0, improvement=2.0, started="1",
                 progress=[[0, 1.0, 0], [6, 2.0, 3]], best_idea="did x", model_size_gb=1.2,
                 gen_tokens_total=12000, answers_to_best=3),
            dict(base, model="b:7b", best_score=3.0, improvement=3.0, started="2",
                 progress=[[0, 1.0, 0], [2, 3.0, 1]], model_size_gb=4.7),
            dict(base, model="c:big", error="model failed to load", started="3"),
        ]
        pages = render(results)
        self.assertEqual(set(pages), {"benchmarks.md", "benchmarks/toy.md",
                                      "benchmarks/developers.md", "benchmarks/countries.md",
                                      "benchmarks/model-check.md"})
        self.assertIn("| [toy](benchmarks/toy.md) | 3 models", pages["benchmarks.md"])
        page = pages["benchmarks/toy.md"]
        self.assertTrue(page.split("-->\n")[-1].lstrip().startswith("# toy\n"))
        self.assertLess(page.index("| b:7b"), page.index("| a:1b"))  # best first
        self.assertIn("xychart-beta", page)
        self.assertIn('x-axis ["b:7b", "a:1b"]', page)
        self.assertIn("failed: model failed to load", page)
        self.assertIn("each run at most 8 model answers", page)
        self.assertIn("| Requests | Valid | Requests to best |", page)
        self.assertIn("| a:1b | 1.2 GB | **2** | ×2.00 | 4 | 75% | 3 | 12k | - |", page)
        # the best score as the answers went by: after 2, 4, 6 and 8 answers
        self.assertIn("| after 2 | after 4 | after 6 | after 8 |", page)
        self.assertIn("| a:1b | 1 | 2 | 2 | 2 |", page)
        self.assertEqual(score_at([[0, 1.0, 0], [6, 2.0, 3]], 2), 1.0)
        self.assertEqual(score_at([[0, 1.0, 0], [6, 2.0, 3]], 3), 2.0)
        # no machine is named anywhere
        self.assertNotIn("M1", "".join(pages.values()))
        self.assertIn("No benchmark results", render([])["benchmarks.md"])

    def test_write_report_removes_stale_sub_pages(self):
        import json
        from omega_transform.bench import RESULT_SCHEMA
        from omega_transform.report import write_report
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp) / "bench" / "results"
            results.mkdir(parents=True)
            (results / "1.json").write_text(json.dumps(
                {"schema": RESULT_SCHEMA, "example": "toy", "model": "m:1", "minutes_budget": 5,
                 "best_score": 2.0, "initial_score": 1.0, "attempts": 1, "ok": 1,
                 "started": "1"}),
                encoding="utf-8", newline="\n")
            out = Path(tmp) / "docs" / "benchmarks.md"
            (out.parent / "benchmarks").mkdir(parents=True)
            (out.parent / "benchmarks" / "gone.md").write_text("old", encoding="utf-8", newline="\n")
            write_report(results, out)
            self.assertTrue(out.exists())
            self.assertEqual(sorted(p.name for p in (out.parent / "benchmarks").iterdir()),
                             ["countries.md", "developers.md", "model-check.md", "toy.md"])

    def test_overall_ranking_weights_every_example_equally(self):
        from omega_transform.report import (countries_page, developers_page, ranking,
                                            ranking_section)
        def run(example, model, init, best, **kw):
            return dict(example=example, model=model, initial_score=init, best_score=best,
                        improvement=best / init, started="1", **kw)
        by_example = {
            # a huge gain on one example must not outweigh the other examples
            "matmul": [run("matmul", "a", 1, 100), run("matmul", "b", 1, 50)],
            "tsp": [run("tsp", "a", 1, 1.0), run("tsp", "b", 1, 1.2)],
            "sort": [run("sort", "a", 2, 2.2), run("sort", "b", 2, 2.4)],
            "flat": [run("flat", "a", 1, 1), run("flat", "b", 1, 1)],  # no information
        }
        ranked = {e["label"]: e for e in ranking(by_example)}
        self.assertEqual(ranked["a"]["examples"], 3)
        self.assertAlmostEqual(ranked["a"]["share"], (1 + 0 + 0.5) / 3)
        self.assertAlmostEqual(ranked["b"]["share"], (49 / 99 + 1 + 1) / 3)
        self.assertEqual((ranked["a"]["wins"], ranked["b"]["wins"]), (1, 2))
        self.assertEqual(ranked["a"]["no_gain"], 1)
        self.assertEqual([e["label"] for e in ranking(by_example)], ["b", "a"])
        # a failed run counts as no gain
        failed = {"x": [run("x", "a", 1, 2), dict(run("x", "b", 1, 3), error="boom")]}
        self.assertEqual({e["label"]: e["share"] for e in ranking(failed)}, {"a": 1.0, "b": 0.0})
        from omega_transform.report import developer, developer_ranking
        self.assertEqual([developer(m) for m in ("gemma4:e2b", "gpt-oss:20b", "qwen3-coder:30b",
                                                 "nvidia/nemotron-x:free", "unknown:1b",
                                                 "richardyoung/frognano-4b-2609",
                                                 "muse-glimmer:30b")],
                         ["Google", "OpenAI", "Alibaba (Qwen)", "NVIDIA", "other",
                          "Microsoft", "Meta"])
        self.assertEqual([developer(m) for m in ("devstral-small-2:24b", "glm-4.7-flash:latest",
                                                 "granite4.2:30b", "z-ai/glm-5.3:free")],
                         ["Mistral AI", "Z.ai", "IBM", "Z.ai"])
        self.assertEqual([developer(m) for m in ("ki-krugle-jp/llm-jp-4-8b-thinking:q4_k_m",
                                                 "sakana/fugu-max", "robit/kolibri-1")],
                         ["NII (LLM-jp)", "Sakana AI", "Aleph Alpha"])
        self.assertEqual([developer(m) for m in ("ingu627/exaone4.0:32b",
                                                 "Bored/GigaChat3.1-10B-A1.8B-q4_K_M:latest",
                                                 "yandex/YandexGPT-5-Lite-8B-instruct-GGUF:latest",
                                                 "MichelRosselli/apertus:8b-instruct-2509-q4_k_m",
                                                 "frob/sarvam:30b")],
                         ["LG", "Sber", "Yandex", "Swiss AI Initiative", "Sarvam AI"])
        self.assertEqual(developer("nemotron-3.5-lightning:30b-mlx"), "NVIDIA")
        self.assertEqual(developer("underdog-saluki-27b:iq2-mix"), "Conway")
        devs = developer_ranking([{"label": "g1", "model": "gemma4:a", "share": 0.9,
                                   "by_example": {"x": 1.0, "y": 0.8}},
                                  {"label": "g2", "model": "gemma4:b", "share": 0.5,
                                   "by_example": {"x": 0.0, "y": 1.0}},
                                  {"label": "o", "model": "gpt-oss:20b", "share": 0.95,
                                   "by_example": {"x": 0.9, "y": 1.0}}])
        self.assertEqual([d["developer"] for d in devs], ["OpenAI", "Google"])
        g = devs[1]
        self.assertEqual((g["models"], g["best_label"]), (2, "g1"))
        self.assertAlmostEqual(g["mean_share"], 0.7)
        self.assertAlmostEqual(g["pick_share"], 1.0)  # best of the family per example
        all_runs = [r for rows in by_example.values() for r in rows]
        page = ranking_section(all_runs)
        self.assertIn("## Overall ranking", page)
        self.assertIn("[by developer](benchmarks/developers.md)", page)
        dev_page = developers_page(all_runs)
        self.assertIn("# Models by developer", dev_page)
        self.assertIn("No ranked models from more than one country", countries_page(all_runs))
        from omega_transform.report import country, country_ranking
        self.assertEqual([country(w) for w in ("Google", "Mistral AI", "Swiss AI Initiative",
                                               "Alibaba (Qwen)", "nobody")],
                         ["USA", "France", "Switzerland", "China", "unknown"])
        cr = country_ranking([{"label": "g", "model": "gemma4:a", "share": 0.8},
                              {"label": "o", "model": "gpt-oss:20b", "share": 0.6},
                              {"label": "q", "model": "qwen3:8b", "share": 0.6},
                              {"label": "m", "model": "devstral:24b", "share": 0.2}])
        self.assertEqual([(c["country"], c["label"], c["models"]) for c in cr],
                         [("USA", "g", 2), ("China", "q", 1), ("France", "m", 1)])
        self.assertAlmostEqual(cr[1]["lag"], 0.25)
        self.assertAlmostEqual(cr[2]["lag"], 0.75)
        self.assertIn("## Who develops which model", dev_page)
        self.assertIn("| other | a, b | – |", dev_page)
        from omega_transform.report import DEVELOPERS, DEVELOPER_INFO
        self.assertFalse({who for _, who in DEVELOPERS} - set(DEVELOPER_INFO),
                         "every developer needs a profile")
        two = [dict(run("x", "gemma4:e2b", 1, 2)), dict(run("x", "gpt-oss:20b", 1, 3))]
        g = developers_page(two)
        self.assertIn("- **Google** (founded 1998, Mountain View, USA):", g)
        self.assertNotIn("**Mistral AI**", g)  # only developers with results
        self.assertIn("## Ranking by developer", g)
        self.assertIn("| 2 | China | qwen3:8b | 2025-04-29 | Alibaba (Qwen) | **0%** | −100% | 1 |",
                      countries_page(two + [dict(run("x", "qwen3:8b", 1, 1))],
                                     {"qwen3:8b": {"released": "2025-04-29"}}))
        self.assertIn("| Google | 1 | gemma4:e2b | 2026-04-02 | **50%** |",
                      developers_page(two, {"gemma4:e2b": {"released": "2026-04-02"}}))
        self.assertIn("| 1 | b | – | – | **83%** |", page)  # size and release date unknown
        dated = ranking_section(all_runs, {"b": {"released": "2026-01-02"}})
        self.assertIn("| 1 | b | – | 2026-01-02 | **83%** |", dated)

    def test_results_timed_on_different_machines_never_share_a_table(self):
        from omega_transform.report import comparable, tested_on
        lab = {"cpu": "Lab CPU", "cores": 4}

        def run(model, example="sort", machine=None):
            return {"model": model, "example": example, "test_machine": machine}

        def models(rows):
            return [r["model"] for r in rows if r["example"] == "sort"]
        own = [run("a"), run("b"), run("t", "tour")]
        self.assertEqual(comparable(own), own)  # as before: nothing to tell apart
        self.assertEqual(tested_on(own), "")
        # the first model on the test host does not replace the table of all others ...
        rows = comparable([*own, run("c", machine=lab)])
        self.assertEqual(models(rows), ["a", "b"])
        # ... but the test host counts once it has timed as many models
        rows = comparable([*own, run("c", machine=lab), run("a", machine={**lab, "tests": 9})])
        self.assertEqual(models(rows), ["c", "a"])
        self.assertEqual(len([r for r in rows if r["example"] == "tour"]), 1)
        text = tested_on([r for r in rows if r["example"] == "sort"])
        self.assertIn("same machine (Lab CPU, 4 cores)", text)
        self.assertIn("2 more runs timed on other machines are not shown", text)

    def test_load_results_reads_only_the_current_version(self):
        import json
        from omega_transform.bench import RESULT_SCHEMA
        from omega_transform.report import load_results
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            run = {"example": "toy", "model": "m", "best_score": 2.0, "initial_score": 1.0}
            for name, schema in (("1_old.json", 3), ("2_new.json", RESULT_SCHEMA)):
                (d / name).write_text(json.dumps(dict(run, schema=schema)), encoding="utf-8",
                                      newline="\n")
            (d / "notes.json").write_text("[]", encoding="utf-8", newline="\n")
            self.assertEqual([r["_file"] for r in load_results(d)], ["2_new.json"])

    def test_repeated_runs_mean_and_deviation(self):
        from omega_transform.report import aggregate, mean_sd, run_groups
        self.assertEqual(mean_sd([3]), (3, None))
        m, sd = mean_sd([1.0, 2.0, 3.0])
        self.assertEqual((m, sd), (2.0, 1.0))
        self.assertEqual(mean_sd([]), (None, None))
        # runs from different machines are repeats of the same model like any other
        mac, win = {"cpu": "Apple M1 Max"}, {"cpu": "Intel(R) Core(TM) i7-8700K CPU @ 3.70GHz"}

        def run(best, started, where=mac, **kw):
            return dict(dict(example="toy", model="a", variant="think", initial_score=1.0,
                             best_score=best, improvement=best, started=started, machine=where,
                             llm_calls=10, attempts=10, ok=5, statuses={"ok": 5}), **kw)
        runs = [run(2.0, "1"), run(4.0, "2", llm_calls=20),
                dict(run(1.0, "3"), error="answer stopped: reasoning exceeded"),
                run(9.0, "4", where=win)]
        groups = run_groups(runs)["toy"]
        self.assertEqual(sorted(groups), ["a (think)"])
        row = aggregate(groups["a (think)"])
        self.assertEqual((row["runs"], row["failed_runs"]), (4, 1))
        # the failed run counts with its starting program (score 1, gain ×1)
        self.assertAlmostEqual(row["best_score"], (2 + 4 + 1 + 9) / 4)
        self.assertAlmostEqual(row["best_score_sd"], mean_sd([2.0, 4.0, 1.0, 9.0])[1])
        self.assertAlmostEqual(row["improvement"], (2 + 4 + 1 + 9) / 4)
        self.assertAlmostEqual(row["llm_calls"], 40 / 3)  # calls: completed runs only
        self.assertNotIn("error", row)
        all_failed = aggregate([dict(run(1.0, "1"), error="boom")])
        self.assertEqual((all_failed["error"], all_failed["failed_runs"]), ("boom", 1))

    def test_error_bars(self):
        from omega_transform.report import bar_chart, error_bar
        self.assertIsNone(error_bar(3, None))
        self.assertEqual(error_bar(3, 1), (1, 1))
        self.assertEqual(error_bar(0.5, 2), (0.5, 2))  # the axis starts at 0
        self.assertEqual(error_bar(95, 10, 0, 100), (10, 5))  # a percentage ends at 100
        chart = bar_chart("t", ["a", "b"], [3, 0.5], "y", [(1, 1), None])
        self.assertIn("    bar [3, 0.5]\n    error [1, ]\n", chart)
        self.assertIn("y-axis \"y\" 0 --> 4.4\n", chart)
        chart = bar_chart("t", ["a", "b"], [3, 0.5], "y", [(1, 1), (0.5, 2)])
        self.assertIn("    error [1, 0.5] [1, 2]\n", chart)
        self.assertNotIn("error", bar_chart("t", ["a"], [3], "y", [None]))
        self.assertIn("y-axis \"y\" 0 --> 1.1\n", bar_chart("t", ["a"], [0], "y"))  # all zero

    def test_horizontal_top_charts(self):
        from omega_transform.report import CHART_TOP, bar_chart
        n = CHART_TOP + 5
        chart = bar_chart("t", [f"m{i}" for i in range(n)], list(range(n, 0, -1)), "y",
                          [(1, 1)] * n)
        self.assertTrue(chart.startswith("```mermaid\n---\nconfig:\n  xyChart:\n    height: 520\n"
                                         "---\nxychart-beta horizontal\n"))  # 15 bars
        self.assertIn(f'"m{CHART_TOP - 1}"]', chart)  # the first CHART_TOP, in the given order
        self.assertNotIn(f'"m{CHART_TOP}"', chart)
        self.assertEqual(chart.split("bar [")[1].split("]")[0].count(","), CHART_TOP - 1)
        self.assertEqual(chart.split("error [")[1].split("]")[0].count(","), CHART_TOP - 1)
        self.assertIn(f"The best {CHART_TOP} of {n} models; all are in the table above.", chart)
        self.assertNotIn("The best", bar_chart("t", ["a", "b"], [2, 1], "y"))

    def test_chart_labels(self):
        from omega_transform.report import chart_label, chart_labels, short_model
        cases = {"hf.co/Colby/apertus-v1.5-8b-text-Q4_K_M-GGUF:Q4_K_M": "apertus-v1.5-8b-text",
                 "hf.co/LiquidAI/LFM3-1.7B-GGUF:Q4_K_M": "LFM3-1.7B",
                 "hf.co/llm-jp/llm-jp-4.1-32b-a3b-thinking-gguf:Q4_K_M":
                     "llm-jp-4.1-32b-a3b-thinking",
                 "qwen3:30b-a3b-instruct-2507-q4_K_M": "qwen3:30b-a3b-instruct-2507",
                 "MichelRosselli/apertus:8b-instruct-2509-q4_k_m": "apertus:8b-instruct-2509",
                 "llm-jp-4-8b-omega:q4_k_m": "llm-jp-4-8b-omega",
                 "yandex/YandexGPT-5-Lite-8B-instruct-GGUF:latest": "YandexGPT-5-Lite-8B-instruct",
                 "nvidia/nemotron-3.5-lightning:free": "nemotron-3.5-lightning",
                 "gemma4:latest": "gemma4", "gpt-oss:20b": "gpt-oss:20b",
                 "qwen3-coder:30b": "qwen3-coder:30b", "underdog-saluki-27b:iq2-mix":
                     "underdog-saluki-27b:iq2-mix"}
        for name, short in cases.items():
            self.assertEqual(short_model(name), short, name)
        self.assertEqual(short_model("x/a:q4_k_m", 1), "a:q4_k_m")
        self.assertEqual(short_model("x/a:q4_k_m", 0), "x/a:q4_k_m")
        # The mode only where a chart mixes modes.
        self.assertEqual(chart_labels([{"model": "a:latest", "variant": "think"},
                                       {"model": "o/b:free", "variant": "think"}]), ["a", "b"])
        # running without reasoning is the standard and is not named
        self.assertEqual(chart_labels([{"model": "a", "variant": "think"},
                                       {"model": "a", "variant": "no-think"}]),
                         ["a (think)", "a"])
        self.assertEqual(chart_label({"model": "o/a:free", "variant": "think"}), "a (think)")
        # Unique: colliding short names fall back to a longer form.
        self.assertEqual(chart_labels([{"model": "a:q4_k_m"}, {"model": "a:q8_0"},
                                       {"model": "b:Q4_K_M"}]), ["a:q4_k_m", "a:q8_0", "b"])
        self.assertEqual(chart_labels([{"model": "x/a:q4_k_m"}, {"model": "y/a:q4_k_m"}]),
                         ["x/a:q4_k_m", "y/a:q4_k_m"])
        self.assertEqual(chart_labels([{"model": "a"}, {"model": "a"}]), ["a #1", "a #2"])

    def test_charts_follow_the_score_table(self):
        from omega_transform.report import example_section
        rows = [{"model": f"m{i}:q4_k_m", "best_score": float(i), "ok": 1, "attempts": 1}
                for i in range(20)]
        page = example_section("toy", rows, 10)
        axes = [line for line in page.splitlines() if line.lstrip().startswith("x-axis")]
        self.assertEqual(len(axes), 2)  # score, valid answers
        best = "    x-axis [" + ", ".join(f'"m{i}"' for i in range(19, 4, -1)) + "]"
        self.assertEqual(set(axes), {best})
        self.assertEqual(page.count("The best 15 of 20 models"), 2)
        self.assertIn("| m19:q4_k_m |", page)  # the tables keep full names
        self.assertIn("| m0:q4_k_m |", page)  # and all models

    def test_runs_from_several_machines_are_pooled(self):
        mac = {"cpu": "Apple M1 Max", "model": "Mac13,1", "cores": "10", "memory_gb": 32}
        win = {"cpu": "Intel(R) Core(TM) i7-8700K CPU @ 3.70GHz", "cores": "12",
               "memory_gb": 64, "gpus": ["NVIDIA GeForce GTX 1080 Ti, 11264 MiB"] * 2}

        def run(model, best, started, where, **kw):
            return dict(example="toy", model=model, answers_budget=4, initial_score=1.0,
                        best_score=best, improvement=best, started=started, machine=where,
                        attempts=4, ok=2, llm_calls=4, model_size_gb=2.0,
                        progress=[[0, 1.0, 0], [2, best, 2]], **kw)
        results = [run("a:1", 2.0, "1", mac), run("a:1", 4.0, "2", mac),
                   run("b:1", 3.0, "3", mac), run("a:1", 3.0, "4", win),
                   run("b:1", 1.0, "5", win, error="answer stopped: reasoning exceeded"),
                   run("b:1", 2.0, "6", win)]
        pages = render(results)
        self.assertIn("| [toy](benchmarks/toy.md) | 2 models in 6 runs", pages["benchmarks.md"])
        page = pages["benchmarks/toy.md"]
        self.assertIn("numbers are means over a model's runs", page)
        for text in ("M1", "i7-8700K", "1080"):
            self.assertNotIn(text, "".join(pages.values()))
        self.assertIn("| a:1 | 2.0 GB | 3 | **3** ± 1 | ×3.00 ± 1.00 | 4 |", page)
        # the failed run counts with its starting program: (3 + 1 + 2) / 3
        self.assertIn("| b:1 | 2.0 GB | 3 (1 failed) | **2** ± 1 |", page)
        self.assertIn('title "toy: best score (mean ± sd)"', page)
        self.assertIn("    bar [3, 2]\n    error [1, 1]\n", page)
        # the best score as the answers went by is the mean over the runs
        self.assertIn("| a:1 | 1 | 3 | 3 | 3 |", page)
        overview = pages["benchmarks.md"]
        self.assertEqual(overview.count("| # | Model |"), 1)  # one ranking

    def test_shares(self):
        from omega_transform.report import ranking

        def run(model, gain, example="x", **kw):
            return dict(example=example, model=model, initial_score=10.0,
                        best_score=10.0 * (1 + gain), improvement=1 + gain, started="1", **kw)
        # one lucky run of a does not set the bar: the reference is the best mean gain
        runs = {"x": [run("a", 1.0), run("a", 3.0), run("b", 1.5), run("b", 1.5)]}
        ranked = {e["label"]: e for e in ranking(runs)}
        self.assertAlmostEqual(ranked["a"]["share"], 1.0)  # runs at 50% and 150%
        self.assertAlmostEqual(ranked["b"]["share"], 0.75)
        self.assertEqual((ranked["a"]["runs"], ranked["a"]["wins"]), (2, 1))
        self.assertAlmostEqual(ranked["a"]["sd"], math.sqrt(0.5) / math.sqrt(2))
        self.assertAlmostEqual(ranked["b"]["sd"], 0.0)
        # a model run only once has no deviation
        self.assertIsNone(ranking({"x": [run("a", 1.0), run("b", 2.0)]})[0]["sd"])

    def test_ties_from_overlapping_ranges(self):
        from omega_transform.report import assign_ranks

        def e(share, sd=None):
            return {"share": share, "sd": sd}
        ranked = assign_ranks([e(0.8, 0.05), e(0.74, 0.02), e(0.7, 0.01), e(0.5), e(0.5),
                               e(0.4)])
        self.assertEqual([(x["rank"], x["tied"]) for x in ranked],
                         [(1, True), (1, True), (3, False), (4, True), (4, True), (6, False)])
        # overlapping only the previous model, not the group's first, starts a new group
        chain = assign_ranks([e(0.8, 0.03), e(0.74, 0.03), e(0.68, 0.03)])
        self.assertEqual([x["rank"] for x in chain], [1, 1, 3])
        from omega_transform.report import ranking_section
        tied = ranking_section([dict(example="x", model=m, initial_score=1.0, best_score=b,
                                     improvement=b, started="1")
                                for m, b in (("a", 3.0), ("b", 2.0), ("c", 2.0))])
        self.assertIn("| 2= | b |", tied)
        self.assertIn("| 2= | c |", tied)

    def test_failed_runs_count_as_no_gain_and_are_shown(self):
        from omega_transform.report import ranking_section
        base = dict(example="x", initial_score=1.0, started="1")
        results = [dict(base, model="a", best_score=3.0, improvement=3.0),
                   dict(base, model="a", best_score=2.0, improvement=2.0),
                   dict(base, model="b", best_score=1.0, improvement=1.0,
                        error="answer stopped: reasoning exceeded"),
                   dict(base, model="b", best_score=3.0, improvement=3.0)]
        page = ranking_section(results)
        # a: runs at 133% and 67% of the best mean gain; b: 0% (failed) and 133%
        self.assertIn("| 1= | a | – | – | **100%** ± 33% | ×2.45 | 1 of 1 | 2 |", page)
        self.assertIn("| 1= | b | – | – | **67%** ± 67% | ×1.73 | 0 of 1 | 2 (1 failed) |", page)

    def test_timeline_by_developer_and_size(self):
        from omega_transform.releases import params_b
        from omega_transform.report import size_class, timeline, timeline_section
        self.assertEqual([params_b(x) for x in ("25.2B", "350M", "nvidia/nemotron-3-super-120b-a12b:free",
                                                "qwen3.5:latest", None)],
                         [25.2, 0.35, 120.0, None, None])
        self.assertEqual([size_class(x) for x in (7.5, 15.0, 30.0, None)],
                         ["under 15B", "15B and up", "15B and up", "size unknown"])
        ranked = [{"label": "a (no-think)", "model": "qwen-a", "share": 0.4},
                  {"label": "a (think)", "model": "qwen-a", "share": 0.5},
                  {"label": "b (no-think)", "model": "qwen-b", "share": 0.3},
                  {"label": "c (no-think)", "model": "qwen-c", "share": 0.7},
                  {"label": "d (no-think)", "model": "qwen-d", "share": 0.9}]
        releases = {"qwen-a": {"released": "2025-01-01", "params_b": 30},
                    "qwen-b": {"released": "2026-01-01", "params_b": 8},  # newer but smaller
                    "qwen-c": {"released": "2026-02-01", "params_b": 27},
                    "qwen-d": {"released": "2026-03-01", "params_b": 27}}
        lines = timeline(ranked, releases)
        big = lines[("Alibaba (Qwen)", "15B and up")]
        self.assertEqual([e["label"] for e in big], ["a (think)", "c (no-think)", "d (no-think)"])
        self.assertEqual([e["label"] for e in lines[("Alibaba (Qwen)", "under 15B")]], ["b (no-think)"])
        page = timeline_section(ranked, releases, "local")
        self.assertIn("| Alibaba (Qwen) | 15B and up | 2025-01-01 | a (think) | 30B | 50% |", page)
        # one chart per developer, both size classes in it, on a time axis
        self.assertEqual(page.count("xychart-beta"), 1)
        self.assertIn('x-axis "release date (year; .5 = 1 July)" 2025 --> 2026.5', page)
        self.assertIn('scatter "15B and up (3)" {color: "#7b6cff", marker: square} '
                      '[(2025.000, 50, "qwen-a"), (2026.085, 70, "qwen-c"), (2026.162, 90, "qwen-d")]',
                      page)
        self.assertIn('scatter "under 15B (1)" {color: "#d9822b", marker: circle} [(2026.000, 30, "qwen-b")]', page)
        self.assertEqual(page.count("    line {step: post"), 1)  # one date needs no line

    def test_timeline_chart_for_two_release_dates(self):
        from omega_transform.report import timeline_section, year
        self.assertEqual([year("2026-01-01"), round(year("2026-07-02"), 2), round(year("2024-12-31"), 3)],
                         [2026.0, 2026.5, 2024.997])
        ranked = [{"label": m, "model": m, "share": s} for m, s in (
            ("gemma-a", 0.6), ("gemma-b", 0.5), ("gemma-c", 0.4), ("phi-a", 0.4), ("phi-b", 0.3))]
        # Google: two dates, though only one in each size class; Microsoft: two models, one date
        releases = {"gemma-a": {"released": "2026-03-02", "params_b": 8},
                    "gemma-b": {"released": "2026-05-23", "params_b": 27},
                    "gemma-c": {"released": "2026-05-23", "params_b": 30},
                    "phi-a": {"released": "2024-12-11", "params_b": 14},
                    "phi-b": {"released": "2024-12-11", "params_b": 4}}
        page = timeline_section(ranked, releases, "")
        self.assertEqual(page.count("xychart-beta"), 1)
        self.assertIn('title "Google: share by release date"', page)
        # the line follows the best share so far, so a weaker newer model does not lower it
        releases["gemma-b"]["params_b"] = 8
        page = timeline_section(ranked, releases, "")
        self.assertIn("[(2026.164, 60), (2026.389, 60)]", page)

    def test_model_check_section(self):
        check = {"checked": "2026-10-09T21:30:00", "models": [
            {"model": "good:1", "size_gb": 6.6, "verdict": "ok", "hello_ok": True, "edit_ok": True},
            {"model": "bad:2", "size_gb": 7.0, "verdict": "broken", "reason": "said nothing"}]}
        page = render([], check)["benchmarks/model-check.md"]
        self.assertIn("\n# Model check\n", page)
        self.assertIn("| bad:2 |  | 7.0 | broken |", page)

    def test_feasible_names(self):
        import json, tempfile
        from omega_transform.modelcheck import feasible_names
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"models": [{"model": "a", "verdict": "ok"},
                                  {"model": "b", "verdict": "slow"}]}, f)
        self.assertEqual(feasible_names(f.name), {"a"})

    def test_check_without_memory_keeps_the_earlier_result(self):
        import json
        from omega_transform.modelcheck import ModelCheck, keep_tested
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "check.json"
            self.assertEqual(keep_tested([], path), ([], []))  # no earlier file
            path.write_text(json.dumps({"models": [
                {"model": "a", "params": "7B", "size_gb": 4.7, "thinking_capable": False,
                 "verdict": "ok", "gen_tokens_per_s": 30.0},
                {"model": "b", "params": "", "size_gb": 9.0, "thinking_capable": False,
                 "verdict": "not enough RAM"}]}), encoding="utf-8", newline="\n")
            now = [ModelCheck("a", "7B", 4.7, False, verdict="not enough RAM"),
                   ModelCheck("b", "", 9.0, False, verdict="not enough RAM"),
                   ModelCheck("c", "", 2.0, False, verdict="broken")]
            checks, kept = keep_tested(now, path)
        self.assertEqual(kept, ["a"])
        self.assertEqual([c.verdict for c in checks], ["ok", "not enough RAM", "broken"])
        self.assertEqual(checks[0].gen_tokens_per_s, 30.0)

    def test_local_and_cloud_models_share_one_table(self):
        base = {"example": "toy", "answers_budget": 5, "initial_score": 1.0, "attempts": 2,
                "ok": 1, "best_score": 2.0}
        page = render([dict(base, model="m:1", provider="ollama", started="1",
                            model_size_gb=3.3),
                       dict(base, model="v/x:free", provider="openrouter", started="2")]
                      )["benchmarks/toy.md"]
        self.assertEqual(page.count("| Model | Size |"), 1)
        self.assertIn("| m:1 | 3.3 GB |", page)
        self.assertIn("| v/x:free | cloud |", page)

    def test_variants_are_separate_rows(self):
        base = {"example": "toy", "model": "m:1", "minutes_budget": 5, "best_score": 2.0,
                "initial_score": 1.0, "attempts": 1, "ok": 1}
        page = render([dict(base, variant="think", started="1"),
                       dict(base, variant="no-think", started="2", best_score=1.5)])
        page = page["benchmarks/toy.md"]
        self.assertIn("| m:1 (think) |", page)
        self.assertIn("| m:1 |", page)  # without reasoning: the standard, not named


if __name__ == "__main__":
    unittest.main()
