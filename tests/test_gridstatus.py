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

from omega_transform import grid as G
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

    def test_the_step_a_job_is_at(self):
        lines = [("== 2026-12-26T21:47:46Z code abc, L4\n", "start"),
                 ("== batch 1: m:1 m:2 (later: 0)\n", "pull"),
                 ("== model check\n", "check"),
                 ("checking m:1 (18.2 GB) ...\n", "check"),
                 ("  waiting up to 60 min for memory: needs about 21.0 GB\n", "memory"),
                 ("  ok             load 63.1s, 14.9 tok/s\n", "check"),
                 ("== benchmark: 2 model(s) x 8 example(s)\n", "bench"),
                 ("13:13:02 lane m:1: started\n", "bench")]
        host = H.Host("here", "here", "local", options={"python": sys.executable})
        with tempfile.TemporaryDirectory() as d:
            log, text = Path(d) / "remote-bench.log", ""
            self.assertEqual(json.loads(S.run_python(host, S.PROGRESS, [d]))["phase"], "start")
            for line, phase in lines:
                text += line
                log.write_text(text, encoding="utf-8")
                out = json.loads(S.run_python(host, S.PROGRESS, [d]))
                self.assertEqual(out["phase"], phase, line)

    def test_why_a_model_waits(self):
        self.assertEqual(S.why_waiting({"phase": "check"}, False), "model check")
        self.assertEqual(S.why_waiting({"phase": "memory"}, False),
                         "model check: too little free memory")
        self.assertEqual(S.why_waiting({"phase": "bench"}, True),
                         "waits for a running model to finish")
        self.assertEqual(S.why_waiting({"phase": "bench"}, False), "starting")
        self.assertEqual(S.why_waiting({"error": "x"}, False), "no connection to the host now")
        self.assertEqual(S.why_waiting({}, False), "")  # not asked: nothing is claimed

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
        self.assertIn("2 / 9 runs (22.2%)", text)
        progress = mock.Mock(return_value={"lanes": [], "phase": "check"})
        with mock.patch.dict(os.environ, {"OMEGA_USER_CONFIG": str(cfg),
                                          "XDG_STATE_HOME": str(tmp / "state")}), \
                mock.patch.object(S, "job_progress", progress), \
                mock.patch("omega_transform.spending.colab_usage", return_value=None):
            live = S.report(state, H.load_hosts(), live=True, now=1.8e9)
        self.assertRegex(live, r"│ small .*│ next +│ mac .*│ model check +│")
        self.assertNotIn("GPU memory", live)
        # the status page only looks on: no connection of its own to a Colab host
        self.assertTrue(progress.call_args.kwargs["shared_only"])
        self.assertIn("Per run   mac 30 min", text)
        self.assertRegex(text, r"│ small +│ +\S* *│ running|│ small .*│ next|│ small .*│ queued")
        self.assertIn("g4 waiting for a GPU (asked 7×)", text)
        self.assertRegex(text, r"│ big +│ 72 GB │ queued +│ rented: G4")
        self.assertRegex(text, r"│ mid +│  6 GB │ queued +│ mac")
        self.assertIn("Costs", text)
        lines = text.splitlines()
        self.assertTrue(any(line.startswith("┌") for line in lines))
        # free hosts come first in the host line
        hosts_line = next(line for line in lines if line.startswith("Hosts"))
        self.assertLess(hosts_line.index("mac"), hosts_line.index("g4"))



class DispatcherHealthTest(unittest.TestCase):
    """The hosts work on without the dispatcher, so their progress alone looks healthy
    when it has died or hangs; the status must say so (2026-12-06: 4.5 h unnoticed)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        env = mock.patch.dict(os.environ, {"XDG_STATE_HOME": str(self.tmp / "state")})
        env.start()
        self.addCleanup(env.stop)
        G.save_state({"x": 1})
        self.now = G.state_path().stat().st_mtime

    def test_no_dispatcher_is_an_alarm_unless_the_grid_is_finished(self):
        line, alarm = S.dispatcher_health(self.now + 60, finished=False)
        self.assertTrue(line.startswith("NOT RUNNING"))
        self.assertIn("NOT RUNNING", alarm)
        self.assertIsNone(S.dispatcher_health(self.now, finished=True)[1])

    def test_a_dead_pid_in_the_lock_file_is_not_a_dispatcher(self):
        (G.grid_dir() / "grid.lock").write_text("999999999")
        self.assertIsNone(G.dispatcher_pid())
        (G.grid_dir() / "grid.lock").write_text(str(os.getpid()))  # alive, but not one
        self.assertIsNone(G.dispatcher_pid())

    def test_a_dispatcher_without_a_pass_for_long_is_an_alarm_naming_its_wait(self):
        hung = [("04:36:23", "/Users/x/.local/bin/colab sessions")]
        with mock.patch.object(G, "dispatcher_pid", return_value=42), \
                mock.patch.object(S, "dispatcher_children", return_value=hung):
            line, alarm = S.dispatcher_health(self.now + 60, finished=False)
            self.assertIsNone(alarm)
            self.assertNotIn("waiting", line)
            line, alarm = S.dispatcher_health(self.now + 15 * 60, finished=False)
            self.assertIsNone(alarm)
            self.assertIn("waiting 04:36:23 on: /Users/x/.local/bin/colab sessions", line)
            line, alarm = S.dispatcher_health(self.now + 4.5 * 3600, finished=False)
        self.assertIn("NO PASS FOR 4.5 h", alarm)
        self.assertIn("colab sessions", alarm)

    def test_children_skip_the_expected_ones_and_sort_longest_first(self):
        ps = ("  42 20:03:12 caffeinate -i -w 42\n"
              "  42 07:09:34 bash scripts/remote-bench.sh --job j\n"
              "  42    01:05 colab new -s a\n"
              "  42 1-02:00:00 colab sessions\n"
              "  43 9-00:00:00 other\n")
        with mock.patch.object(S.subprocess, "run",
                               return_value=mock.Mock(stdout=ps, returncode=0)):
            self.assertEqual(S.dispatcher_children(42),
                             [("1-02:00:00", "colab sessions"), ("01:05", "colab new -s a")])


if __name__ == "__main__":
    unittest.main()
