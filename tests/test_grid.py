# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""The grid dispatcher (omega_transform.grid) with fake hosts: free hosts first,
rented hosts only for what no free host can run, hosts that go and come back."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from omega_transform import grid, hosts as H
from omega_transform.bench import RESULT_SCHEMA


class FakeTests:
    """Stands in for the connection to the C++ test host (testbridge.Bridge)."""

    def __init__(self, down=0.0):
        self.down, self.served, self.server = down, {}, mock.Mock()
        self.server.waiting.return_value = 2
        self.server.why_down.return_value = "no route"

    @property
    def up(self):
        return not self.down

    def down_minutes(self):
        return self.down

    def serve_jobs(self, jobs):
        self.served = {j: h.name for j, h in jobs.items()}


class FakeWorld:
    """Stands in for the host operations: probes answer from ``probes`` (an exception
    makes a host unreachable), jobs run until ``finish`` is called."""

    def __init__(self, results: Path):
        self.results = results
        self.probes: dict[str, dict | Exception] = {}
        self.jobs: dict[str, str] = {}
        self.started: list[tuple[str, list[str]]] = []
        self.ups: list[str] = []
        self.downs: list[str] = []
        self.checks: dict[str, dict] = {}
        self.unavailable: set[str] = set()
        self.done_code: dict[str, str] = {}
        self.idle: dict[str, float] = {}  # seconds without activity, per job
        self.killed: list[str] = []
        self.done_given: dict[str, dict] = {}  # per job: the stand-ins for done runs

    def probe(self, host):
        p = self.probes.get(host.name, RuntimeError("no answer"))
        if isinstance(p, Exception):
            raise H.HostError(str(p))
        return p

    def start_job(self, host, job, models, examples, args, log=print, sizes=None, done=None):
        self.args = getattr(self, "args", {})
        self.args[job] = (list(examples), list(args))
        self.jobs[job] = "running"
        self.started.append((host.name, list(models)))
        self.done_given[job] = dict(done or {})

    def job_state(self, host, job):
        return self.jobs.get(job, "lost")

    def job_progress(self, host, job):
        return {"lanes": [], "activity_s": self.idle.get(job, 30)}

    def kill_job(self, host, job):
        self.killed.append(job)
        self.jobs[job] = "done"
        if isinstance(self.probes.get(host.name), dict):
            self.probes[host.name]["benchmarks"] = 0

    def sync(self, host, job, dest, keep, log=print):
        keep.mkdir(parents=True, exist_ok=True)
        if job in self.checks:
            (keep / "model-check.json").write_text(json.dumps(self.checks[job]))
        if self.jobs.get(job) == "done":
            (keep / "DONE").write_text(self.done_code.get(job, "0"))
        return []

    def up(self, host, log=print, tries=6):
        self.ups.append(host.name)
        if host.name in self.unavailable:
            raise H.Unavailable(f"no {host.name} free")

    def down(self, host, log=print):
        self.downs.append(host.name)

    def finish(self, job, model, examples, state):
        for i, e in enumerate(examples):
            (self.results / f"{job}-{i}.json").write_text(json.dumps({
                "schema": RESULT_SCHEMA, "model": model, "example": e,
                "answers_budget": state["answers"], "llm_calls": 5}))
        self.jobs[job] = "done"


def free_probe(ram, models, load=1.0, benchmarks=0):
    return {"ram_available_gb": ram, "gpu_free_gb": 0.0, "load": load, "ollama": True,
            "benchmarks": benchmarks, "models": models}


class GridTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        cfg = self.tmp / "config.toml"
        cfg.write_text("""
[hosts.mac]
backend = "local"
max_load = 32
[hosts.win]
backend = "windows"
[hosts.win.windows]
ssh_target = "win"
work_dir = 'V:\\\\grid'
[hosts.l4]
backend = "colab"
cost_per_hour = 2
budget = 100
[hosts.l4.colab]
gpu_gb = 24
[hosts.g4]
backend = "colab"
cost_per_hour = 10
budget = 100
[hosts.g4.colab]
gpu_gb = 96
""")
        env = mock.patch.dict(os.environ, {"OMEGA_USER_CONFIG": str(cfg),
                                           "XDG_STATE_HOME": str(self.tmp / "state")})
        env.start()
        self.addCleanup(env.stop)
        self.results = self.tmp / "results"
        self.results.mkdir()
        self.world = w = FakeWorld(self.results)
        for name in ("probe", "start_job", "job_state", "sync", "up", "down"):
            p = mock.patch.object(H, name, getattr(w, name))
            p.start()
            self.addCleanup(p.stop)
        from omega_transform import jobwatch
        p = mock.patch.object(H, "kill_job", w.kill_job)
        p.start()
        self.addCleanup(p.stop)
        p = mock.patch.object(jobwatch, "job_progress", w.job_progress)
        p.start()
        self.addCleanup(p.stop)
        for name in ("upload_code", "stop_job"):
            p = mock.patch.object(H, name, lambda *a, **k: None)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(H, "over_budget", lambda host, now=None: False)
        p.start()
        self.addCleanup(p.stop)
        from omega_transform import spending
        self.usage = {"balance": 1000.0, "rate": 0.0, "assignments": 0}
        p = mock.patch.object(spending, "colab_usage", lambda host, fresh=False: self.usage)
        p.start()
        self.addCleanup(p.stop)
        self.now = 1_800_000_000.0  # 2027: month starts in 1970 overflow mktime on Windows
        self.lines = []
        self.state = {"created": "t", "repo": str(self.tmp), "commit": "abc",
                      "results": str(self.results), "models": ["small", "mid", "big"],
                      "examples": ["examples/x", "examples/y"],
                      "example_names": {"examples/x": "x", "examples/y": "y"},
                      "answers": 10, "patience": 15, "args": [], "jobs": {}, "unsuitable": {},
                      "stopping": False, "sizes": {"big": 65.0},
                      "hosts": {"mac": {}, "win": {}, "l4": {}, "g4": {}}}

    def dispatcher(self):
        return grid.Dispatcher(self.state, H.load_hosts(), log=self.lines.append,
                               now=lambda: self.now)

    def job_of(self, model):
        return next(j for j, v in self.state["jobs"].items() if model in v["models"]
                    and v["state"] == "running")

    def test_free_hosts_first_then_rented_for_what_nothing_free_runs(self):
        w = self.world
        w.probes["mac"] = free_probe(20.0, {"small": 2.0, "mid": 15.0})
        w.probes["win"] = free_probe(60.0, {"small": 2.0, "mid": 15.0})
        self.dispatcher().tick()
        # the largest model that fits each free host (the Mac's 20 GB less the 6 GB
        # reserve do not hold mid's 17.5); big is installed nowhere
        self.assertEqual(sorted(w.started),
                         [("g4", ["big"]), ("mac", ["small"]), ("win", ["mid"])])
        # every free host was probed and big is on none of them: a rented host gets it,
        # the cheapest whose GPU holds it (65 GB: not the 24 GB L4)
        self.assertEqual(w.ups, ["g4"])
        self.assertIn(("g4", ["big"]), w.started)

    # -- the C++ test host: example y is a C++ problem, timed on "lab"
    LAB = {"host": "Lab", "cpu": "Lab CPU", "cores": 4}

    def with_tests(self, tests):
        self.state["tests"] = {"host": "lab", "examples": {"examples/y": "y"},
                               "machine": self.LAB, "limits": [25, 10, 3],
                               "give_up_minutes": 60}
        d = self.dispatcher()
        d.tests = tests
        return d

    def test_cpp_programs_go_to_the_test_host(self):
        self.world.probes["mac"] = free_probe(20.0, {"small": 2.0})
        tests = FakeTests()
        self.with_tests(tests).tick()
        job = self.job_of("small")
        examples, args = self.world.args[job]
        self.assertEqual(examples, ["examples/x", "examples/y"])
        spool = args[args.index("--test-spool") + 1]
        self.assertEqual(Path(spool).parts[-3:], ("out", job, "tests"))
        self.assertEqual(tests.served[job], "mac")
        self.assertEqual(self.state["test_status"]["waiting"], 2)
        # without a test host nothing changes
        del self.state["tests"]
        self.state["jobs"].clear()
        self.dispatcher().tick()
        self.assertNotIn("--test-spool", self.world.args[self.job_of("small")][1])

    def test_only_runs_timed_on_the_test_host_count(self):
        self.with_tests(None)
        for i, (example, machine) in enumerate([("x", None), ("y", None),
                                                ("y", {"cpu": "Fast CPU", "cores": 64})]):
            (self.results / f"{i}.json").write_text(json.dumps({
                "schema": RESULT_SCHEMA, "model": "small", "example": example,
                "answers_budget": 10, "llm_calls": 5, "test_machine": machine}))
        self.assertEqual(grid.done_runs(self.state), {("small", "x")})
        self.assertEqual(grid.elsewhere(self.state), 1)
        (self.results / "9.json").write_text(json.dumps({
            "schema": RESULT_SCHEMA, "model": "small", "example": "y", "answers_budget": 10,
            "llm_calls": 5, "test_machine": {**self.LAB, "tests": 120}}))
        self.assertEqual(grid.done_runs(self.state), {("small", "x"), ("small", "y")})
        self.assertEqual(grid.elsewhere(self.state), 0)

    def test_without_its_test_host_no_cpp_run_starts_and_the_others_go_on(self):
        self.world.probes["mac"] = free_probe(20.0, {"small": 2.0})
        self.with_tests(FakeTests(down=30)).tick()
        self.assertEqual(self.world.args[self.job_of("small")][0], ["examples/x"])

    def test_an_absent_test_host_is_not_held_against_the_models(self):
        self.world.probes["mac"] = free_probe(20.0, {"small": 2.0})
        for _ in range(grid.FAILURES_ALLOWED + 1):
            tests = FakeTests()
            d = self.with_tests(tests)
            d.tick()
            job = self.job_of("small")
            tests.down = 30  # it goes away while the job runs
            d.serve_tests()
            self.world.jobs[job] = "done"
            d.watch_jobs()
        self.assertEqual(self.state["unsuitable"].get("mac", {}), {})

    def test_status_names_the_test_host(self):
        from omega_transform import gridstatus
        d = self.with_tests(FakeTests(down=12))
        d.serve_tests()
        text = gridstatus.report(self.state, H.load_hosts(), live=False, now=self.now)
        self.assertIn("C++ tests on lab (Lab CPU, 4 cores): away for 12 min (no route)", text)

    def test_init_needs_a_test_host_that_answers(self):
        from omega_transform.benchconfig import BenchmarkConfig
        from omega_transform.testhost import TestHostError
        repo = Path(__file__).resolve().parent.parent
        server = mock.Mock()
        server.open.return_value = server
        server.wait_ready.return_value = self.LAB

        def settings(name, *examples):
            return grid.test_settings(repo, name, list(examples), BenchmarkConfig(), server=server)
        got = settings("here", "examples/tsp", "examples/sort_u32_cpp")
        self.assertEqual((got["host"], got["examples"], got["machine"]),
                         ("here", {"examples/sort_u32_cpp": "sort_u32_single_thread"}, self.LAB))
        server.close.assert_called_once()
        self.assertIsNone(settings("here", "examples/tsp"))  # nothing to time
        self.assertIsNone(settings("each", "examples/sort_u32_cpp"))
        server.wait_ready.side_effect = TestHostError("no sandbox")
        with self.assertRaisesRegex(H.HostError, "no sandbox(.|\n)*--cpp-test-host"):
            settings("here", "examples/sort_u32_cpp")

    def test_speed_up_gives_rented_hosts_what_busy_free_hosts_would_run_later(self):
        from omega_transform import spending
        w = self.world
        busy = dict(load=40.0)  # the Mac's max_load is 32; win counts its own jobs
        w.probes["mac"] = free_probe(20.0, {"small": 2.0, "mid": 15.0}, **busy)
        w.probes["win"] = free_probe(60.0, {"small": 2.0, "mid": 15.0}, benchmarks=9)
        self.dispatcher().tick()
        self.assertEqual(w.started, [("g4", ["big"])])  # by default: only what no free host runs
        self.world = w = FakeWorld(self.results)
        for name in ("probe", "start_job", "job_state", "sync", "up", "down"):
            p = mock.patch.object(H, name, getattr(w, name))
            p.start()
            self.addCleanup(p.stop)
        w.probes["mac"] = free_probe(20.0, {"small": 2.0, "mid": 15.0}, **busy)
        w.probes["win"] = free_probe(60.0, {"small": 2.0, "mid": 15.0}, benchmarks=9)
        self.state["jobs"].clear()
        for hs in self.state["hosts"].values():
            hs.pop("unavailable_until", None)
        d = grid.Dispatcher(self.state, H.load_hosts(), log=self.lines.append,
                            now=lambda: self.now, policy=spending.Policy(speed_up=True))
        d.tick()
        got = {m: h for h, ms in w.started for m in ms}
        self.assertEqual(sorted(got), ["big", "mid", "small"])  # each model once
        self.assertEqual(got["big"], "g4")
        self.assertTrue(any("to speed up" in line for line in self.lines))

    def test_a_host_that_comes_back_becomes_a_target(self):
        w = self.world
        w.probes["mac"] = free_probe(20.0, {"small": 2.0})
        w.probes["win"] = RuntimeError("ssh: connect timed out")
        self.state["models"] = ["small", "mid"]
        self.dispatcher().tick()
        self.assertEqual(w.started, [("mac", ["small"])])
        self.assertTrue(self.state["hosts"]["win"]["down_since"])
        # mid waits: the workstation was never probed, it may have it
        self.assertEqual(w.ups, [])
        w.probes["win"] = free_probe(60.0, {"mid": 15.0})
        self.now += 600
        self.dispatcher().tick()
        self.assertIn(("win", ["mid"]), w.started)
        self.assertTrue(any("win is back" in x for x in self.lines))

    def test_busy_hosts_get_nothing(self):
        w = self.world
        w.probes["mac"] = free_probe(20.0, {"small": 2.0}, load=40.0)
        w.probes["win"] = free_probe(60.0, {"small": 2.0}, benchmarks=2)
        self.state["models"] = ["small"]
        self.dispatcher().tick()
        self.assertEqual(w.started, [])
        self.assertEqual(self.state["hosts"]["mac"]["busy"], "load 40.0")
        self.assertIn("another benchmark", self.state["hosts"]["win"]["busy"])

    def test_done_runs_are_not_run_again_and_a_failed_check_moves_the_model(self):
        w = self.world
        w.probes["mac"] = free_probe(30.0, {"small": 2.0, "mid": 15.0})
        w.probes["win"] = RuntimeError("off")
        self.state["models"] = ["small", "mid"]
        self.dispatcher().tick()
        job = self.job_of("mid")
        # mid is too slow on the Mac: its check says so, the job ends without results
        w.checks[job] = {"models": [{"model": "mid", "verdict": "slow",
                                     "reason": "4.2 tokens/s < 8"}]}
        w.jobs[job] = "done"
        self.now += 600
        self.dispatcher().tick()
        self.assertIn("mid", self.state["unsuitable"]["mac"])
        self.assertEqual(w.started[-1], ("mac", ["small"]))  # the Mac takes the next one
        w.finish(self.job_of("small"), "small", ["x", "y"], self.state)
        self.now += 600
        d = self.dispatcher()
        d.tick()
        self.assertEqual(grid.missing_examples(self.state, grid.done_runs(self.state)),
                         {"mid": ["examples/x", "examples/y"]})
        # the workstation is down for long: mid goes to a rented host
        self.now += 7 * 3600
        self.dispatcher().tick()
        self.assertIn("l4", w.ups)  # mid (15 GB when installed) fits the cheapest

    def test_a_failing_job_is_not_retried_without_end(self):
        w = self.world
        w.probes["mac"] = free_probe(20.0, {"small": 2.0})
        w.probes["win"] = RuntimeError("off")
        self.state["models"] = ["small"]
        for _ in range(grid.FAILURES_ALLOWED):
            self.dispatcher().tick()
            job = self.job_of("small")
            w.checks[job] = {"models": [{"model": "small", "verdict": "ok"}]}
            w.done_code[job] = "2"
            w.jobs[job] = "done"
            self.now += 600
        self.dispatcher().tick()
        self.assertIn("2 failed jobs", self.state["unsuitable"]["mac"]["small"])
        self.assertEqual(len([h for h, _ in w.started if h == "mac"]), grid.FAILURES_ALLOWED)

    def test_a_rented_host_taken_back_is_no_failure_of_its_models(self):
        w = self.world
        w.probes["mac"] = free_probe(10.0, {})
        w.probes["win"] = free_probe(10.0, {})
        self.state["models"] = ["big"]
        self.dispatcher().tick()
        job = self.job_of("big")
        w.finish(job, "big", ["x"], self.state)  # one of its two examples is done
        w.jobs[job] = "gone"
        self.now += 24 * 3600
        self.dispatcher().tick()
        self.assertEqual(self.state["jobs"][job]["how"], grid.HOST_GONE)
        self.assertNotIn("big", self.state["failures"].get("g4", {}))
        self.assertNotIn("big", self.state["unsuitable"].get("g4", {}))
        self.assertNotEqual(self.job_of("big"), job)  # the rest runs there again

    def test_a_rented_host_lost_without_any_result_is_not_retried_without_end(self):
        w = self.world
        w.probes["mac"] = free_probe(10.0, {})
        w.probes["win"] = free_probe(10.0, {})
        self.state["models"] = ["big"]
        for _ in range(grid.FAILURES_ALLOWED):
            self.dispatcher().tick()
            w.jobs[self.job_of("big")] = "gone"
            self.now += 600
        self.dispatcher().tick()
        self.assertIn("2 failed jobs", self.state["unsuitable"]["g4"]["big"])
        self.assertEqual(len([h for h, _ in w.started if h == "g4"]), grid.FAILURES_ALLOWED)

    def test_a_job_that_produces_no_runs_is_not_retried_without_end(self):
        w = self.world
        w.probes["mac"] = free_probe(20.0, {"small": 2.0})
        w.probes["win"] = RuntimeError("off")
        self.state["models"] = ["small"]
        for _ in range(grid.FAILURES_ALLOWED):
            self.dispatcher().tick()
            job = self.job_of("small")
            w.checks[job] = {"models": [{"model": "small", "verdict": "ok"}]}
            w.done_code[job] = "0"
            w.jobs[job] = "done"
            self.now += 600
        self.dispatcher().tick()
        self.assertIn("no runs", self.state["unsuitable"]["mac"]["small"])
        self.assertEqual(len([h for h, _ in w.started if h == "mac"]), grid.FAILURES_ALLOWED)

    def test_a_host_without_sandbox_is_blocked_not_its_models(self):
        w = self.world
        w.probes["mac"] = free_probe(20.0, {})
        w.probes["win"] = free_probe(20.0, {})
        self.state["models"] = ["big"]
        self.dispatcher().tick()
        job = self.job_of("big")
        w.done_code[job] = str(grid.NO_SANDBOX)
        w.jobs[job] = "done"
        self.now += 600
        self.dispatcher().tick()
        self.assertIn("no sandbox", self.state["hosts"]["g4"]["broken"])
        self.assertNotIn("big", self.state["unsuitable"].get("g4", {}))
        self.assertEqual(w.downs, ["g4"])
        n = len(w.ups)
        self.now += 3600
        self.dispatcher().tick()
        self.assertEqual(len(w.ups), n)  # not asked for again
        grid.apply_requests(self.state, [{"clear": {"host": "g4"}}], log=lambda s: None)
        self.assertNotIn("broken", self.state["hosts"]["g4"])

    def test_no_request_when_the_balance_would_not_last(self):
        w = self.world
        w.probes["mac"] = free_probe(10.0, {})
        w.probes["win"] = free_probe(10.0, {})
        self.state["models"] = ["big"]
        self.usage["balance"] = 5.0  # g4: 10 units/h, setup + a 60-minute run need 12.5
        self.dispatcher().tick()
        self.assertEqual(w.ups, [])
        self.assertIn("units needed", self.state["hosts"]["g4"]["held"])
        self.usage["balance"] = 500.0
        self.now += 600
        self.dispatcher().tick()
        self.assertEqual(w.ups, ["g4"])

    def test_a_running_job_winds_down_before_the_balance_runs_out(self):
        w = self.world
        w.probes["mac"] = free_probe(10.0, {})
        w.probes["win"] = free_probe(10.0, {})
        self.state["models"] = ["big"]
        self.dispatcher().tick()
        job = self.job_of("big")
        stopped = []
        with mock.patch.object(H, "stop_job", lambda host, j: stopped.append(j)):
            self.usage["balance"] = 100.0
            self.now += 600
            self.dispatcher().tick()
            self.assertEqual(stopped, [])
            self.usage["balance"] = 10.0  # a run (60 min x 1.25 at 10/h) needs 12.5
            self.now += 600
            self.dispatcher().tick()
        self.assertEqual(stopped, [job])
        self.assertTrue(self.state["jobs"][job]["stopping"])

    def test_rented_hosts_share_the_balance(self):
        from omega_transform import spending
        self.state["jobs"] = {f"j-{h}": {"host": h, "models": [m], "examples": [],
                                         "started": self.now, "last_seen": self.now,
                                         "state": "running"}
                              for h, m in (("l4", "small"), ("g4", "big"))}
        d = self.dispatcher()
        g4, l4 = d.hosts["g4"], d.hosts["l4"]
        job = self.state["jobs"]["j-g4"]
        # one run each (60 min x 1.25): g4 12.5 units, l4 2.5
        self.assertEqual(d.hours_needed(starting=False), {"l4": 1.25, "g4": 1.25})
        stopped = []
        with mock.patch.object(H, "stop_job", lambda host, j: stopped.append(j)):
            self.usage["balance"] = 16.0
            d.keep_within_limits(g4, "j-g4", job)
            self.assertEqual(stopped, [])
            self.usage["balance"] = 14.0  # enough for either host alone, not for both
            d.keep_within_limits(g4, "j-g4", job)
            d.keep_within_limits(l4, "j-l4", self.state["jobs"]["j-l4"])
            self.assertEqual(stopped, ["j-g4", "j-l4"])
        self.now += 1800  # the last runs go on: half an hour less is needed
        self.assertEqual(d.hours_needed(starting=False)["g4"], 0.75)
        self.now += 10 * 3600  # overdue, but still running: never nothing
        self.assertEqual(d.hours_needed(starting=False)["g4"], spending.SETUP_HOURS)

    def test_hosts_asked_for_at_once_share_the_balance(self):
        w = self.world
        w.probes["mac"] = free_probe(20.0, {"small": 2.0, "mid": 15.0}, load=40.0)
        w.probes["win"] = free_probe(60.0, {"small": 2.0, "mid": 15.0}, benchmarks=9)
        from omega_transform import spending
        for balance in (0.0, 13.0):  # the first pass only learns the models' sizes
            self.usage["balance"] = balance  # setup and a run: l4 2.5, g4 12.5
            grid.Dispatcher(self.state, H.load_hosts(), log=self.lines.append,
                            now=lambda: self.now, policy=spending.Policy(speed_up=True)).tick()
        self.assertEqual(w.ups, ["l4"])
        self.assertIn("other rented hosts", self.state["hosts"]["g4"]["held"])

    def test_a_rented_host_is_stopped_when_its_job_ends(self):
        w = self.world
        w.probes["mac"] = free_probe(20.0, {})
        w.probes["win"] = free_probe(20.0, {})
        self.state["models"] = ["big"]
        self.dispatcher().tick()
        job = self.job_of("big")
        w.finish(job, "big", ["x", "y"], self.state)
        self.now += 600
        d = self.dispatcher()
        d.tick()
        self.assertEqual(w.downs, ["g4"])
        self.assertTrue(d.finished())

    def test_a_job_without_activity_is_ended_and_its_rented_host_stopped(self):
        w = self.world
        w.probes["mac"] = free_probe(20.0, {})
        w.probes["win"] = free_probe(20.0, {})
        self.state["models"] = ["big"]
        self.dispatcher().tick()
        job = self.job_of("big")
        w.idle[job] = 59 * 60          # quiet, but within hang_minutes (60)
        self.now += 600
        self.dispatcher().tick()
        self.assertEqual((w.killed, w.downs), ([], []))
        w.idle[job] = 61 * 60
        self.now += 120                # read again only every 5 min
        self.dispatcher().tick()
        self.assertEqual(w.killed, [])
        self.now += 300
        self.dispatcher().tick()
        self.assertEqual(w.killed, [job])
        self.assertEqual(w.downs, ["g4"])
        info = self.state["jobs"][job]
        self.assertEqual(info["state"], "ended")
        self.assertTrue(info["how"].startswith("hung"))
        self.assertEqual(self.state["failures"]["g4"]["big"], 1)

    def test_all_rented_hosts_are_asked_and_the_first_one_up_is_used(self):
        w = self.world
        w.probes["mac"] = free_probe(10.0, {})
        w.probes["win"] = free_probe(10.0, {})
        self.state["models"] = ["mid"]
        self.state["sizes"] = {"mid": 15.0}  # fits both rented GPUs, no free host has it
        self.dispatcher().tick()
        self.assertEqual(sorted(w.ups), ["g4", "l4"])  # asked at once
        self.assertIn(("l4", ["mid"]), w.started)    # the cheaper one came up: it runs mid
        self.assertEqual(w.downs, ["g4"])             # nothing left for the other: stopped

    def test_a_job_of_several_models_skips_the_runs_already_done(self):
        # A job runs all its models on the union of what they lack: "mid" lacks only
        # y, "big" lacks x and y. The job gets a stand-in for mid on x, so that run is
        # not repeated (2026-12-06: devstral ran 5 done examples again on the G4).
        w = self.world
        w.probes["mac"] = free_probe(10.0, {})
        w.probes["win"] = free_probe(10.0, {})
        self.state["models"] = ["mid", "big"]
        self.state["sizes"] = {"mid": 30.0, "big": 65.0}
        (self.results / "r-mid-x.json").write_text(json.dumps({
            "schema": RESULT_SCHEMA, "model": "mid", "example": "x", "variant": "no-think",
            "answers_budget": 10, "llm_calls": 5}))
        self.dispatcher().tick()
        self.assertIn(("g4", ["mid", "big"]), w.started)
        job = self.job_of("big")
        self.assertEqual(self.state["jobs"][job]["examples"], ["examples/x", "examples/y"])
        self.assertEqual(list(w.done_given[job]), ["r-mid-x.json"])
        marker = json.loads(w.done_given[job]["r-mid-x.json"])
        self.assertEqual((marker["model"], marker["example"], marker["variant"]),
                         ("mid", "x", "no-think"))
        self.assertNotIn("schema", marker)  # never counted as a result

    def test_an_unavailable_host_is_asked_again_later(self):
        w = self.world
        w.probes["mac"] = free_probe(10.0, {})
        w.probes["win"] = free_probe(10.0, {})
        w.unavailable = {"l4"}
        self.state["models"] = ["mid"]
        self.state["sizes"] = {"mid": 15.0}
        self.dispatcher().tick()
        self.assertIn(("g4", ["mid"]), w.started)    # the L4 had none free: the G4 runs it
        until = self.state["hosts"]["l4"]["unavailable_until"]
        self.assertAlmostEqual(until - self.now, grid.RETRY_MINUTES * 60)

    def test_refused_colab_allocation_skips_down_and_wakes_when_active_session_ends(self):
        w = self.world
        w.probes["mac"] = free_probe(10.0, {})
        w.probes["win"] = free_probe(10.0, {})
        self.state["models"] = ["mid", "big"]
        self.state["sizes"] = {"mid": 15.0, "big": 65.0}

        def up_refuse_g4_while_l4_runs(host, log=print, tries=6):
            w.ups.append(host.name)
            if host.name == "g4" and any(v["host"] == "l4" and v["state"] == "running"
                                         for v in self.state["jobs"].values()):
                raise H.Unavailable("colab refused G4 allocation", refused=True)

        # Start l4 first, then let big wait for g4 while l4 is active.
        self.state["models"] = ["mid"]
        with mock.patch.object(H, "up", up_refuse_g4_while_l4_runs):
            self.dispatcher().tick()
            l4_job = self.job_of("mid")
            w.downs.clear()  # ignore g4's stop from the initial race
            self.state["models"] = ["mid", "big"]
            self.now += 60
            self.dispatcher().tick()
            self.assertEqual(w.downs, [])  # no spurious `colab stop` for a refused session
            until = self.state["hosts"]["g4"]["unavailable_until"]
            self.assertAlmostEqual(until - self.now, grid.REFUSED_MINUTES * 60)
            # l4 finishes 2 minutes later (before REFUSED_MINUTES): g4 is asked at once.
            w.finish(l4_job, "mid", ["x", "y"], self.state)
            self.now += 120
            self.dispatcher().tick()
            self.assertEqual(w.downs, ["l4"])
            self.assertIn(("g4", ["big"]), w.started)

    def test_a_host_lost_for_long_gives_its_job_back(self):
        w = self.world
        w.probes["mac"] = free_probe(20.0, {"small": 2.0})
        w.probes["win"] = RuntimeError("off")
        self.state["models"] = ["small"]
        self.dispatcher().tick()
        job = self.job_of("small")
        with mock.patch.object(H, "job_state", side_effect=H.HostError("unreachable")):
            self.now += 3600
            self.dispatcher().tick()
            self.assertEqual(self.state["jobs"][job]["state"], "running")  # grace period
            self.now += 2 * 3600
            self.dispatcher().tick()
        self.assertEqual(self.state["jobs"][job]["state"], "ended")
        # the Mac still answers its probe: the model is started there again
        self.assertNotEqual(self.job_of("small"), job)

    def test_a_sleeping_host_that_comes_back_resumes_its_given_up_job(self):
        from omega_transform import spending
        w = self.world
        w.probes["mac"] = free_probe(10.0, {})
        w.probes["win"] = free_probe(60.0, {"mid": 15.0})
        self.state["models"] = ["mid"]
        self.dispatcher().tick()
        job = self.job_of("mid")
        w.probes["win"] = RuntimeError("ssh: connect timed out")
        with mock.patch.object(H, "job_state", side_effect=H.HostError("unreachable")):
            self.now += 3 * 3600
            self.dispatcher().tick()
        self.assertEqual(self.state["jobs"][job]["state"], "ended")
        self.assertEqual(self.state["failures"]["win"]["mid"], 1)
        # win wakes up with its detached job still running (2 bench processes)
        w.probes["win"] = free_probe(60.0, {"mid": 15.0}, benchmarks=2)
        self.state["hosts"]["win"]["busy"] = "another benchmark runs there"
        self.now += 600
        d = grid.Dispatcher(self.state, H.load_hosts(), log=self.lines.append,
                            now=lambda: self.now, policy=spending.Policy(speed_up=True))
        d.tick()
        self.assertEqual(self.job_of("mid"), job)
        self.assertNotIn("ended", self.state["jobs"][job])
        self.assertNotIn("how", self.state["jobs"][job])
        self.assertNotIn("busy", self.state["hosts"]["win"])
        self.assertNotIn("mid", self.state["failures"].get("win", {}))
        self.assertEqual(len(w.started), 1)  # neither restarted on win nor duplicated on colab
        self.assertEqual(w.ups, [])

    def test_a_given_up_job_whose_work_finished_elsewhere_is_ended_on_wake(self):
        w = self.world
        w.probes["mac"] = free_probe(10.0, {})
        w.probes["win"] = free_probe(60.0, {"small": 2.0, "mid": 15.0})
        self.state["models"] = ["mid"]
        self.dispatcher().tick()
        job = self.job_of("mid")
        w.probes["win"] = RuntimeError("ssh: connect timed out")
        with mock.patch.object(H, "job_state", side_effect=H.HostError("unreachable")):
            self.now += 3 * 3600
            self.dispatcher().tick()
            self.now += 7 * 3600
            self.dispatcher().tick()
            # mid moved to l4 and finished while win slept
            l4_job = self.job_of("mid")
            self.assertNotEqual(l4_job, job)
            w.finish(l4_job, "mid", ["x", "y"], self.state)
            self.now += 600
            self.dispatcher().tick()
        # win wakes up still running its old mid job: it is killed so small can start
        self.state["models"].append("small")
        w.probes["win"] = free_probe(60.0, {"small": 2.0, "mid": 15.0}, benchmarks=2)
        self.now += 600
        self.dispatcher().tick()
        self.assertEqual(w.killed, [job])
        self.assertTrue(self.state["jobs"][job]["reconciled"])
        self.assertNotIn("mid", self.state["failures"].get("win", {}))
        self.assertEqual(w.started[-1], ("win", ["small"]))

    def test_a_given_up_job_that_finished_while_unreachable_is_collected(self):
        w = self.world
        w.probes["mac"] = free_probe(10.0, {})
        w.probes["win"] = free_probe(60.0, {"mid": 15.0})
        self.state["models"] = ["mid"]
        self.dispatcher().tick()
        job = self.job_of("mid")
        w.probes["win"] = RuntimeError("ssh: connect timed out")
        with mock.patch.object(H, "job_state", side_effect=H.HostError("unreachable")):
            self.now += 3 * 3600
            self.dispatcher().tick()
        w.finish(job, "mid", ["x", "y"], self.state)
        w.probes["win"] = free_probe(60.0, {"mid": 15.0})
        self.now += 600
        d = self.dispatcher()
        d.tick()
        self.assertEqual(self.state["jobs"][job]["how"], "done")
        self.assertTrue(self.state["jobs"][job]["reconciled"])
        self.assertNotIn("mid", self.state["failures"].get("win", {}))
        self.assertTrue(d.finished())

    def test_stop(self):
        w = self.world
        w.probes["mac"] = free_probe(20.0, {"small": 2.0})
        self.state["models"] = ["small"]
        self.dispatcher().tick()
        self.state["stopping"] = True
        n = len(w.started)
        self.dispatcher().tick()
        self.assertEqual(len(w.started), n)
        self.assertTrue(self.state["jobs"][self.job_of("small")]["stopping"])


    def test_pause_finishes_the_job_unloads_and_starts_nothing_until_resumed(self):
        w = self.world
        w.probes["mac"] = free_probe(20.0, {"small": 2.0})
        self.state["models"] = ["small"]
        self.dispatcher().tick()
        job = self.job_of("small")
        grid.apply_requests(self.state, [{"pause": {"host": "mac"}}], log=lambda s: None)
        stopped, unloaded = [], []
        with mock.patch.object(H, "stop_job", lambda host, j: stopped.append(j)), \
                mock.patch.object(H, "unload_models",
                                  lambda host, models: unloaded.append((host.name, models))):
            self.dispatcher().tick()
            self.assertEqual(stopped, [job])
            self.assertEqual(unloaded, [])  # its started runs still finish
            w.jobs[job] = "done"  # ended without finishing every example
            n = len(w.started)
            self.dispatcher().tick()
            self.assertEqual(self.state["jobs"][job]["state"], "ended")
            self.assertEqual(unloaded, [("mac", ["small"])])
            self.dispatcher().tick()
            self.assertEqual(len(w.started), n)  # paused: nothing new there
        self.assertNotIn("small", self.state["failures"].get("mac", {}))
        self.assertNotIn("small", self.state["unsuitable"].get("mac", {}))
        grid.apply_requests(self.state, [{"resume": "mac"}], log=lambda s: None)
        self.dispatcher().tick()
        self.assertEqual(w.started[-1], ("mac", ["small"]))

    def test_a_model_set_to_last_makes_room_and_waits_for_the_others(self):
        w = self.world
        w.probes["mac"] = free_probe(30.0, {"small": 2.0, "mid": 15.0})
        self.state["models"] = ["small", "mid"]
        self.dispatcher().tick()
        self.assertEqual(w.started, [("mac", ["mid"])])  # the largest
        job = self.job_of("mid")
        grid.apply_requests(self.state, [{"priority": {"models": ["mid"], "to": "last"}}],
                            log=lambda s: None)
        stopped, unloaded = [], []
        with mock.patch.object(H, "stop_job", lambda host, j: stopped.append(j)), \
                mock.patch.object(H, "unload_models", lambda host, ms: unloaded.append(ms)):
            self.dispatcher().tick()
            self.dispatcher().tick()
            self.assertEqual(stopped, [job])  # once; its started runs finish
            self.assertEqual(self.state["jobs"][job]["state"], "running")
            w.jobs[job] = "done"
            self.dispatcher().tick()
        self.assertEqual(unloaded, [["mid"]])
        self.assertEqual(w.started[-1], ("mac", ["small"]))
        self.assertNotIn("mid", self.state["failures"].get("mac", {}))
        self.assertNotIn("mid", self.state["unsuitable"].get("mac", {}))
        # small is done: now it is the last one's turn, with nobody to make room for
        w.finish(self.job_of("small"), "small", self.state["example_names"].values(), self.state)
        self.dispatcher().tick()
        self.assertEqual(w.started[-1], ("mac", ["mid"]))
        grid.apply_requests(self.state, [{"priority": {"models": ["mid"], "to": "last"}}],
                            log=lambda s: None)
        self.dispatcher().tick()
        self.assertFalse(self.state["jobs"][self.job_of("mid")].get("stopping"))

    def test_pause_now_ends_the_job_at_once(self):
        w = self.world
        w.probes["mac"] = free_probe(20.0, {"small": 2.0})
        self.state["models"] = ["small"]
        self.dispatcher().tick()
        job = self.job_of("small")
        grid.apply_requests(self.state, [{"pause": {"host": "mac", "now": True}}],
                            log=lambda s: None)
        with mock.patch.object(H, "unload_models", lambda host, models: None):
            self.dispatcher().tick()
            self.assertEqual(w.killed, [job])
            self.dispatcher().tick()
        self.assertEqual(self.state["jobs"][job]["state"], "ended")
        self.assertNotIn("small", self.state["failures"].get("mac", {}))


class LockTest(unittest.TestCase):
    def test_only_one_dispatcher(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.dict(os.environ, {"XDG_STATE_HOME": d}):
            first = grid.lock_dispatcher()
            import subprocess
            import sys
            # another process cannot take it
            try:
                p = subprocess.run([sys.executable, "-c",
                                    "from omega_transform import grid; grid.lock_dispatcher()"],
                                   capture_output=True, text=True,
                                   env={**os.environ, "XDG_STATE_HOME": d})
            finally:
                first.close()  # before the folder goes: Windows deletes no open file
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("another `omega grid run` is running", p.stderr)


class DeclineTest(GridTest):
    def test_declined_costs_stop_running_rented_hosts(self):
        w = self.world
        w.probes["mac"] = free_probe(10.0, {})
        w.probes["win"] = free_probe(10.0, {})
        self.state["models"] = ["big"]
        self.dispatcher().tick()
        job = self.job_of("big")
        grid.save_state(self.state)
        with mock.patch.object(grid, "lock_dispatcher", lambda: None):
            code = grid.run_loop(1, once=True, log=self.lines.append,
                                 confirm=lambda *a, **k: False)
        self.assertEqual(code, 3)
        state = grid.load_state()
        self.assertEqual(state["jobs"][job]["how"], "costs not approved")
        self.assertEqual(w.downs, ["g4"])


class StopTest(GridTest):
    def test_stop_now_ends_the_jobs_and_start_goes_on(self):
        self.world.probes["mac"] = free_probe(20.0, {"small": 2.0})
        d = self.dispatcher()
        d.tick()
        job = self.job_of("small")
        grid.apply_requests(self.state, [{"stop": True, "now": True}], log=self.lines.append)
        with mock.patch.object(H, "kill_job") as kill:
            d.pause_jobs()
        self.assertEqual(kill.call_args.args[1], job)
        self.assertTrue(self.state["jobs"][job]["stopping"])
        grid.apply_requests(self.state, [{"start": True}], log=self.lines.append)
        self.assertFalse(self.state["stopping"])

    def test_winding_down_asks_for_no_approval(self):
        self.state["stopping"] = True
        grid.save_state(self.state)
        ask = mock.Mock(return_value=False)
        with mock.patch.object(grid, "lock_dispatcher", lambda: None), \
                mock.patch.object(grid, "cleanup"):  # would ask a real provider
            self.assertEqual(grid.run_loop(1, once=True, log=self.lines.append, confirm=ask), 0)
        ask.assert_not_called()
        self.assertTrue(grid.load_state()["dispatcher"]["pid"])


class RequestTest(unittest.TestCase):
    def test_add_and_stop_reach_the_dispatcher(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.dict(os.environ, {"XDG_STATE_HOME": d}):
            grid.save_state({"models": ["a"], "sizes": {}, "stopping": False})
            # no dispatcher: applied at once
            grid.request({"add": ["b"], "sizes": {"b": 5.0}}, log=lambda s: None)
            self.assertEqual(grid.load_state()["models"], ["a", "b"])
            # a dispatcher holds the lock (another process): queued for its next pass
            import subprocess
            import sys
            holder = subprocess.Popen(
                [sys.executable, "-c", "import time; from omega_transform import grid; "
                 "l = grid.lock_dispatcher(); print('locked', flush=True); time.sleep(30)"],
                stdout=subprocess.PIPE, text=True, env={**os.environ, "XDG_STATE_HOME": d})
            try:
                self.assertEqual(holder.stdout.readline().strip(), "locked")
                grid.request({"add": ["c"]}, log=lambda s: None)
                grid.request({"stop": True}, log=lambda s: None)
            finally:
                holder.kill()  # before the folder goes: Windows deletes no open file
                holder.wait()
                holder.stdout.close()
            self.assertEqual(grid.load_state()["models"], ["a", "b"])  # not yet
            state = grid.load_state()
            grid.apply_requests(state, grid.take_requests(), log=lambda s: None)
            self.assertEqual((state["models"], state["stopping"]), (["a", "b", "c"], True))
            self.assertEqual(grid.take_requests(), [])  # taken once


class PickTest(unittest.TestCase):
    def test_a_unique_part_names_a_model(self):
        state = {"models": ["gemma4:latest", "gemma4:e2b", "x/saluki-27b:iq2"]}
        self.assertEqual(grid.find_models(state, ["Saluki", "gemma4:e2b"]),
                         ["x/saluki-27b:iq2", "gemma4:e2b"])
        for name in ("gemma4", "phi"):
            with self.assertRaises(H.HostError):
                grid.find_models(state, [name])

    def test_largest_that_fits_and_is_there(self):
        offer = grid.Offer("mac", 16.0, {"a": 2.0, "b": 12.0, "c": 30.0}, False)
        need = {"a": 3.0, "b": 14.0, "c": 33.0, "d": 1.0}
        self.assertEqual(grid.pick_for_free_host(offer, ["a", "b", "c", "d"], need, {}), "b")
        self.assertEqual(grid.pick_for_free_host(offer, ["a", "b"], need, {"b": "slow"}), "a")
        self.assertEqual(grid.pick_for_free_host(offer, ["a", "b"], need, {}, {"a": 1}), "a")
        self.assertEqual(grid.pick_for_free_host(offer, ["a", "b"], need, {}, {"b": -1}), "a")
        self.assertEqual(grid.pick_for_free_host(offer, ["b"], need, {}, {"b": -1}), "b")
        pull = grid.Offer("x", 16.0, {}, True)
        self.assertEqual(grid.pick_for_free_host(pull, ["d"], need, {}), "d")


if __name__ == "__main__":
    unittest.main()
