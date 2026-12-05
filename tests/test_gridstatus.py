# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""``omega grid status`` (omega_transform.gridstatus): progress, queue and estimate."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from omega_transform import gridstatus as S
from omega_transform import hosts as H
from omega_transform.bench import RESULT_SCHEMA

LOG = """=== bin_packing_1d with m:1 (no-think), at most 100 answers (cap 360 min), patience 15 -> /w/out/j/runs/20261205-170000/bin_packing_1d/m-1_no-think
  ★ it    0 i0 #a g1 score 2 (+1) [explore] IDEA: x  [9s llm, 1s eval]
  -> 20261205-170000_bin_packing_1d_m-1_no-think.json: best 2 (x2.00), stopped by no progress
=== tsp_heuristic with m:1 (no-think), at most 100 answers (cap 360 min), patience 15 -> /w/out/j/runs/20261205-173000/tsp_heuristic/m-1_no-think
  ★ it    0 i0 #b g1 score 3 (+1) [explore] IDEA: y  [9s llm, 1s eval]
    it    1 i1 #c g1 score 2 [exploit] IDEA: z  [9s llm, 1s eval]
  ✗ it    2 i2 #d g1 FAILED: compile error [explore] IDEA: w
    it    2 i2 #e g2 score 3 [retry] IDEA: fixed  [5s llm, 1s eval]
"""


class ProgressTest(unittest.TestCase):
    def test_the_current_run_and_its_budgeted_answers(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "logs").mkdir()
            (Path(d) / "logs" / "lane-m-1.log").write_text(LOG, encoding="utf-8")
            host = H.Host("here", "here", "local", options={"python": sys.executable})
            out = json.loads(S.run_python(host, S.PROGRESS, [d]))
        (lane,) = out["lanes"]
        self.assertEqual((lane["example"], lane["model"]), ("tsp_heuristic", "m:1"))
        self.assertEqual(lane["answers"], 3)  # the fix-up of answer 2 is not a new answer
        self.assertEqual(lane["started"], "20261205-173000")
        self.assertFalse(lane["ended"])

    def test_durations(self):
        self.assertEqual(S.fmt_dur(45), "45 min")
        self.assertEqual(S.fmt_dur(150), "2.5 h")
        self.assertEqual(S.fmt_dur(3 * 1440), "3.0 days")
        self.assertAlmostEqual(S.stamp_age_minutes("20261205-170000", "20261205-174500"), 45)


class ReportTest(unittest.TestCase):
    def test_report(self):
        tmp = Path(tempfile.mkdtemp())
        cfg = tmp / "config.toml"
        cfg.write_text("""
[hosts.mac]
label = "Mac"
backend = "local"
[hosts.g4]
label = "G4"
backend = "colab"
cost_per_hour = 10
budget = 100
[hosts.g4.colab]
gpu = "G4"
gpu_gb = 96
""")
        results = tmp / "results"
        results.mkdir()
        for i, ex in enumerate(["x", "y"]):
            (results / f"{i}.json").write_text(json.dumps({
                "schema": RESULT_SCHEMA, "model": "small", "example": ex, "answers_budget": 10,
                "llm_calls": 5, "wall_minutes": 30.0, "machine": {"host": "Mac"}}))
        state = {"created": "2026-12-05T16:45:00", "repo": str(tmp), "commit": "abc",
                 "results": str(results), "models": ["small", "mid", "big"],
                 "examples": ["examples/x", "examples/y", "examples/z"],
                 "example_names": {"examples/x": "x", "examples/y": "y", "examples/z": "z"},
                 "answers": 10, "patience": 15, "args": [], "unsuitable": {}, "stopping": False,
                 "sizes": {"big": 65.0, "mid": 5.0},
                 "jobs": {"j1": {"host": "mac", "models": ["small"],
                                 "examples": ["examples/x", "examples/y", "examples/z"],
                                 "state": "running", "started": 0, "last_seen": 0}},
                 "hosts": {"mac": {"up": True, "probed_at": 1, "installed": {"mid": 5.0},
                                   "max_capacity_gb": 20.0},
                           "g4": {"unavailable_until": 2e9, "tries": 7, "last_try": 1.7e9}}}
        with mock.patch.dict(os.environ, {"OMEGA_USER_CONFIG": str(cfg),
                                          "XDG_STATE_HOME": str(tmp / "state")}):
            text = S.report(state, H.load_hosts(), live=False, now=1.8e9)
        self.assertIn("Runs: 2 of 9 done", text)
        self.assertIn("Pace: mac 30 min/run (2 runs)", text)
        self.assertIn("small: 2/3 examples done; ~30 min left", text)
        self.assertIn("no GPU free, asked 7x", text)
        self.assertIn("COSTS (rented hosts)", text)
        self.assertIn("this month     0.0 (no monthly unit limit)", text)
        self.assertIn("running now    nothing", text)
        self.assertRegex(text, r"big +72\.\d GB +3 runs  Colab: G4")
        self.assertRegex(text, r"mid +6\.\d GB +3 runs  free host: mac")
        self.assertIn("free hosts (1 up): 3 queued runs", text)
        self.assertIn("rented GPUs: 3 runs wait for one", text)
        # free hosts come first
        self.assertLess(text.index("  mac "), text.index("  g4 "))


if __name__ == "__main__":
    unittest.main()
