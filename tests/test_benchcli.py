# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""``omega bench``: the one command for the whole benchmark. No host is contacted and nothing
is started: the dispatcher, the archive of the code and the test host are stand-ins."""
import contextlib
import io
import json
import os
import re
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from omega_transform import benchcli as B
from omega_transform import cli, grid, probe
from omega_transform.bench import RESULT_SCHEMA

ROOT = Path(__file__).resolve().parent.parent
LAB = {"host": "lab", "cpu": "Lab CPU", "cores": 4}
HOSTS = '''
[hosts.desk]
backend = "local"
[hosts.lab]
backend = "ssh"
[hosts.lab.ssh]
ssh_target = "lab"
'''
RENTED = '''
[hosts.gpu]
backend = "colab"
cost_per_hour = 2.0
'''
TABLE = '''
[benchmark]
cpp_test_host = "{tests}"
models = [{models}]
problems = ["examples/tsp", "examples/sort_u32_cpp"]
hosts = [{hosts}]
'''


class BenchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        env = {"XDG_STATE_HOME": tmp.name, "OMEGA_USER_CONFIG": str(self.dir / "config.toml")}
        self.launched, self.pid, self.approved = [], None, True
        self.confirm = mock.Mock(side_effect=lambda *a: self.approved or not a[1])
        self.tests = mock.Mock(side_effect=lambda repo, name, examples, cfg, **k: None
                               if name == "each" else {
                                   "host": name, "examples": grid.cpp_problems(repo, examples),
                                   "machine": k.get("machine") or LAB, "give_up_minutes": 60.0,
                                   "limits": [cfg.cpp_max_busy, cfg.cpp_wait_minutes,
                                              cfg.cpp_repeats]})
        for p in (mock.patch.dict(os.environ, env),
                  mock.patch.object(grid, "registry_size_gb", lambda m: 3.0),
                  mock.patch.object(grid, "dispatcher_pid", lambda: self.pid),
                  mock.patch.object(grid, "test_settings", self.tests),
                  mock.patch("omega_transform.hosts.archive", lambda repo: (self.head, None)),
                  mock.patch("omega_transform.spending.confirm", self.confirm),
                  mock.patch.object(B, "launch", lambda *a: self.launched.append(1) or 0)):
            p.start()
            self.addCleanup(p.stop)
        self.head = "abc1234"

    def config(self, models='"small", "big"', tests="here", hosts='"desk", "lab"', more=""):
        (self.dir / "config.toml").write_text(
            TABLE.format(models=models, tests=tests, hosts=hosts) + HOSTS + more)

    def omega(self, *argv, answer=None):
        """(exit code, output) of ``omega bench ...``; ``answer``: a terminal is there."""
        out = io.StringIO()
        tty = mock.Mock(isatty=lambda: answer is not None)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), \
                mock.patch("sys.stdin", tty), \
                mock.patch("builtins.input", side_effect=lambda q: out.write(q) and answer):
            code = cli.main(["bench", *argv])
        return code, out.getvalue()

    def start(self, *argv, **k):
        return self.omega("start", "--repo", str(ROOT), *argv, **k)

    def job(self, host="lab", examples=("examples/tsp",)):
        state = grid.load_state()
        state["jobs"]["j1"] = {"host": host, "models": ["small"], "examples": list(examples),
                               "state": "running"}
        grid.save_state(state)

    def running(self, **info):
        """A dispatcher of this version runs."""
        self.pid = 4711
        state = grid.load_state()
        state["dispatcher"] = {"pid": 4711, "requests": grid.REQUESTS, **info}
        grid.save_state(state)

    # -- what to do next
    def test_without_a_command_it_says_what_to_do_next(self):
        code, text = self.omega()
        self.assertEqual(code, 0)
        self.assertIn("Nothing is set up yet", text)
        self.assertIn("bench setup", text)
        self.config()
        self.assertIn("Set up, not started yet", self.omega()[1])
        self.start()
        self.assertRegex(self.omega()[1], r"(?s)0 of 4 runs done, 2 model\(s\) to go.*Not running")
        self.running()
        state = grid.load_state()
        state["hosts"]["desk"]["busy"] = "load 40.0"
        grid.save_state(state)
        self.assertIn("no job at the moment.\n  desk: busy (load 40.0)", self.omega()[1])
        self.job()
        text = self.omega()[1]
        self.assertIn("Running, with jobs on lab.", text)
        self.assertIn("bench pause", text)
        self.omega("stop")
        self.assertIn("Stopping: it waits for the running jobs on lab", self.omega()[1])

    def test_a_broken_configuration_is_a_message(self):
        (self.dir / "config.toml").write_text("[benchmark\n")
        for argv in ((), ("start",), ("hosts",)):
            code, text = self.omega(*argv)
            self.assertEqual(code, 2, argv)
            self.assertIn("error: cannot read", text)

    def test_every_command_is_in_the_grouped_help(self):
        ap = cli.build_parser()
        names = {n for _, g in cli.GROUPS for n in g}
        sub = next(a for a in ap._actions if hasattr(a, "choices") and a.choices)
        self.assertEqual(names, set(sub.choices))
        bench = next(a for a in sub.choices["bench"]._actions if getattr(a, "choices", None))
        self.assertEqual(set(B.HELP), set(bench.choices))
        for text in (ap.format_help(), sub.choices["bench"].format_help()):
            self.assertIn("omega bench start", text)
            self.assertNotIn("SUPPRESS", text)

    def test_the_old_form_still_runs_a_benchmark(self):
        with mock.patch.object(cli, "cmd_bench", return_value=0) as run:
            self.assertEqual(self.omega("--models", "m1", "m2", "--answers", "5")[0], 0)
            self.assertEqual(self.omega("run", "--models", "m3")[0], 0)
        self.assertEqual([c.args[0].models for c in run.call_args_list], [["m1", "m2"], ["m3"]])
        with self.assertRaises(SystemExit) as e:
            self.omega("--help")
        self.assertEqual(e.exception.code, 0)

    def test_only_a_running_benchmark_counts_as_one(self):
        lines = ["python3 -u -m omega_transform bench --parallel --base-url x",
                 "python3 -m omega_transform bench run --models a",
                 "python3 -m omega_transform bench status --watch",
                 "python3 -m omega_transform bench", "python3 -m omega_transform bench log -f"]
        with mock.patch.object(probe.sys, "platform", "linux"), mock.patch.object(
                probe.subprocess, "run", return_value=mock.Mock(stdout="\n".join(lines))):
            self.assertEqual(probe._benchmarks(), 2)
        self.assertEqual(sum(bool(re.search(probe.RUNS_BENCHMARK, x)) for x in lines), 2)

    # -- start
    def test_start_without_a_setup(self):
        code, text = self.start()
        self.assertEqual(code, 2)
        self.assertIn("bench setup", text)
        with mock.patch.object(B, "setup", side_effect=lambda a: self.config()) as setup:
            code, _ = self.start(answer="")
        setup.assert_called_once()
        self.assertEqual((code, self.launched), (0, [1]))

    def test_start_sets_up_what_the_configuration_says(self):
        self.config()
        self.assertEqual(self.start()[0], 0)
        s = grid.load_state()
        self.assertEqual(s["models"], ["small", "big"])
        self.assertEqual(s["examples"], ["examples/tsp", "examples/sort_u32_cpp"])
        self.assertEqual(list(s["hosts"]), ["desk", "lab"])
        self.assertEqual(s["tests"]["examples"], {"examples/sort_u32_cpp": "sort_u32_single_thread"})
        self.assertEqual(self.launched, [1])

    def test_start_when_it_runs_or_is_finished(self):
        self.config()
        self.start()
        self.launched.clear()
        self.pid = 4711  # of an older version, but there is nothing to ask of it
        code, text = self.start()
        self.assertEqual((code, self.launched), (0, []))
        self.assertIn("It is running (pid 4711)", text)
        self.pid = None
        with mock.patch.object(grid, "missing_examples", lambda *a: {}):
            code, text = self.start()
        self.assertEqual((code, self.launched), (0, []))
        self.assertIn("all 4 runs are done", text)

    def test_a_changed_configuration(self):
        self.config()
        self.start()
        state = grid.load_state()
        state["unsuitable"] = {"desk": {"big": "too slow"}}
        grid.save_state(state)
        self.omega("add", "extra")
        self.config(models='"small", "new"', tests="lab", hosts='"lab"')
        code, text = self.start()  # no terminal: it must be told
        self.assertEqual(code, 2)
        for part in ("add new; leave out big", "hosts: leave out desk", "this machine -> lab",
                     "--new", "--keep"):
            self.assertIn(part, text)
        self.assertNotIn("extra", text)  # added on purpose, not a difference
        self.assertEqual(self.start(answer="n")[0], 0)
        self.assertEqual(grid.load_state()["models"], ["small", "big", "extra"])
        self.assertEqual(self.start(answer="")[0], 0)
        s = grid.load_state()
        self.assertEqual((s["models"], list(s["hosts"]), s["tests"]["host"]),
                         (["small", "new", "extra"], ["lab"], "lab"))
        self.assertEqual(s["unsuitable"], {"desk": {"big": "too slow"}})  # still known
        self.launched.clear()
        self.assertNotIn("differs", self.start()[1])

    def test_it_says_how_many_finished_runs_a_change_repeats(self):
        self.config(tests="each")
        self.start()
        state = grid.load_state()
        state["results"] = str(self.dir / "results")
        grid.save_state(state)
        (self.dir / "results").mkdir()
        for i, (m, x) in enumerate([("small", "sort_u32_single_thread"), ("gone", "x"),
                                    ("big", "sort_u32_single_thread"),
                                    ("big", state["example_names"]["examples/tsp"])]):
            (self.dir / "results" / f"{i}.json").write_text(json.dumps({
                "schema": RESULT_SCHEMA, "model": m, "example": x, "answers_budget": 100,
                "llm_calls": 100}))
        self.config(tests="lab")
        text = self.start("--keep")[1]
        self.assertIn("each model's own host -> lab (2 finished run(s) are repeated)", text)
        path = self.dir / "config.toml"
        path.write_text(path.read_text().replace("[benchmark]", "[benchmark]\nanswers = 50"))
        self.assertIn("100 -> 50 (3 finished run(s) are repeated)", self.start("--keep")[1])

    def test_a_host_with_a_running_job_is_not_dropped(self):
        self.config()
        self.start()
        self.job("desk")
        self.config(hosts='"lab"')
        self.start("--new")
        self.assertEqual(grid.load_state()["hosts"]["desk"], {"paused": "after the current runs"})
        self.assertNotIn("differs", self.start()[1])

    def test_the_test_host_stays_while_jobs_use_it(self):
        self.config()
        self.start()
        self.job(examples=["examples/sort_u32_cpp"])
        self.config(tests="lab")
        code, text = self.start("--new")
        self.assertEqual(code, 2)
        self.assertIn("running jobs still use the old C++ test settings", text)
        self.assertEqual(grid.load_state()["tests"]["host"], "here")

    def test_other_problems_keep_the_known_test_machine(self):
        self.config()
        self.start()
        text = (self.dir / "config.toml").read_text()
        (self.dir / "config.toml").write_text(text.replace(
            '"examples/tsp"', '"examples/tsp", "examples/matmul_st_cpp"'))
        self.start("--new")
        self.assertEqual(self.tests.call_args.kwargs["machine"], LAB)
        self.assertEqual(len(grid.load_state()["tests"]["examples"]), 2)

    def test_newly_committed_code_is_used(self):
        self.config()
        self.start()
        self.head = "def5678"
        self.start("--keep")
        self.assertEqual(grid.load_state()["commit"], "abc1234")
        self.assertIn("committed code def5678 (was abc1234)", self.start()[1])
        self.assertEqual(grid.load_state()["commit"], "def5678")

    def test_an_older_dispatcher_is_not_asked_for_what_it_does_not_know(self):
        self.config()
        self.start()
        self.pid = 4711
        self.config(models='"small"')
        code, text = self.start("--new")
        self.assertEqual(code, 2)
        self.assertIn("older version", text)
        self.assertEqual(self.omega("stop", "--now")[0], 2)
        self.assertEqual(self.omega("stop")[0], 0)  # this it knows

    # -- costs of rented hosts
    def test_rented_hosts_need_approval(self):
        self.config(hosts='"desk", "gpu"', more=RENTED)
        self.approved = False
        with mock.patch.object(grid, "run_loop", return_value=3) as loop:
            self.assertEqual(self.start()[0], 3)
        self.assertFalse(loop.call_args.kwargs["confirm"]())  # stops rented hosts left over
        self.assertEqual(self.launched, [])
        self.approved = True
        self.assertEqual(self.start()[0], 0)
        self.assertEqual(self.launched, [1])

    def test_a_running_benchmark_gets_no_rented_host_without_approval(self):
        self.config(hosts='"desk"', more=RENTED)
        self.start()
        self.running()
        self.config(hosts='"desk", "gpu"', more=RENTED)
        self.approved = False
        self.assertEqual(self.start("--new")[0], 3)
        self.assertEqual(list(grid.load_state()["hosts"]), ["desk"])
        self.approved = True
        self.assertEqual(self.start("--new")[0], 0)
        self.assertEqual(list(grid.load_state()["hosts"]), ["desk", "gpu"])
        # one that only winds down asked for nothing: going on needs approval too
        self.omega("stop")
        self.approved = False
        self.assertEqual(self.start()[0], 3)
        self.assertTrue(grid.load_state()["stopping"])

    # -- manage
    def test_pause_and_resume_one_host_or_all(self):
        self.config()
        self.start()

        def paused():
            return [n for n, h in grid.load_state()["hosts"].items() if h.get("paused")]
        self.assertEqual(self.omega("pause", "lab")[0], 0)
        self.assertEqual(paused(), ["lab"])
        self.assertIn("paused", self.omega("hosts")[1])
        self.omega("pause", "--now")
        self.assertEqual(grid.load_state()["hosts"]["desk"]["paused"], "now")
        self.assertIn("desk, lab", self.omega("resume")[1])
        self.assertEqual(paused(), [])
        self.assertIn("No host is paused", self.omega("resume")[1])
        code, text = self.omega("pause", "nohost")
        self.assertEqual(code, 2)
        self.assertIn("it uses desk, lab", text)

    def test_stop_and_start_again(self):
        self.config()
        self.start()
        self.assertIn("not running", self.omega("stop")[1])
        self.running()
        self.job()
        self.assertIn("finish the runs they have started", self.omega("stop")[1])
        self.assertTrue(grid.load_state()["stopping"])
        self.pid = None  # it has ended
        self.launched.clear()
        self.assertEqual(self.start()[0], 0)
        self.assertFalse(grid.load_state()["stopping"])
        self.assertEqual(self.launched, [1])
        # jobs without a dispatcher: one is started to end and collect them
        self.omega("stop", "--now")
        self.assertEqual(grid.load_state()["stopping"], "now")
        self.assertEqual(self.launched, [1, 1])

    def test_add_and_priority(self):
        self.config()
        self.start()
        self.assertEqual(self.omega("add", "extra")[0], 0)
        self.assertEqual(self.omega("priority", "first", "extr")[0], 0)
        s = grid.load_state()
        self.assertEqual((s["models"][-1], s["priority"]), ("extra", {"extra": 1}))

    def test_log_and_results(self):
        self.assertIn("No log", self.omega("log")[1])
        B.log_path().parent.mkdir(parents=True, exist_ok=True)
        B.log_path().write_text("one\ntwo\nthree\n")
        self.assertEqual(self.omega("log", "-n", "2")[1], "two\nthree\n")
        folder = self.dir / "results"
        folder.mkdir()
        self.assertIn("No results", self.omega("results", "--results", str(folder))[1])
        for m, best in (("good", 4.0), ("poor", 2.0)):
            (folder / f"{m}.json").write_text(json.dumps({
                "schema": RESULT_SCHEMA, "model": m, "example": "x", "started": "1",
                "initial_score": 1.0, "best_score": best, "improvement": best, "error": ""}))
        text = self.omega("results", "--results", str(folder))[1]
        self.assertLess(text.index("good"), text.index("poor"))
        self.assertIn("100%", text)


class LaunchTest(unittest.TestCase):
    """The background start itself, with a stand-in for the process."""

    def launch(self, poll, pid, text=""):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.dict(os.environ, {"XDG_STATE_HOME": d}), \
                mock.patch.object(grid, "dispatcher_pid", lambda: pid):
            def popen(cmd, stdout, **k):
                self.cmd, self.options = cmd, k
                stdout.write(text.encode())
                stdout.flush()
                return types.SimpleNamespace(poll=lambda: poll, returncode=poll)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = B.launch(popen=popen, wait=0.1)
            return code, out.getvalue()

    def test_it_runs_apart_from_the_terminal(self):
        code, text = self.launch(None, 4711)
        self.assertEqual(code, 0)
        self.assertIn("you can close this terminal", text)
        self.assertEqual(self.cmd[4:7], ["grid", "run", "--costs-approved"])
        self.assertTrue(self.options.get("start_new_session") or self.options.get("creationflags"))

    def test_a_failed_start_shows_why(self):
        code, text = self.launch(2, None, "error: no such host\n")
        self.assertEqual(code, 2)
        self.assertIn("error: no such host", text)
        self.assertIn("did not start", text)


if __name__ == "__main__":
    unittest.main()
