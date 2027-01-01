# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""The C++ test host (testhost), its connections (testbridge) and the load check."""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from omega_transform import testbridge as B, testhost as T
from omega_transform import hosts as H
from omega_transform.config import load_config
from omega_transform.evaluator import EvalResult
from omega_transform.loadcheck import Gate, Limits, Window, _share, busy_share, cpu_ticks, spread

ROOT = Path(__file__).resolve().parent.parent
MACHINE = {"cpu": "Test CPU", "cores": 4, "arch": "x", "simd": ""}


def setUpModule():
    """The state folder (ssh sockets, locks) of these tests is not the user's."""
    d = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(d.cleanup)
    env = mock.patch.dict(os.environ, {"XDG_STATE_HOME": d.name})
    env.start()
    unittest.addModuleCleanup(env.stop)


@contextlib.contextmanager
def no_lock():
    yield


class LoadCheckTest(unittest.TestCase):
    def test_this_machine_reports_its_cpu_use(self):
        self.assertIsNotNone(cpu_ticks())
        share = busy_share(0.2)
        self.assertTrue(share is None or 0 <= share <= 1)

    def test_share(self):
        self.assertEqual(_share((10, 100), (35, 200)), 0.25)
        self.assertIsNone(_share((10, 100), (10, 100)))  # no time passed
        self.assertIsNone(_share((100, 1000), (10, 1100)))  # a counter that wrapped
        self.assertIsNone(_share(None, (1, 2)))

    def test_own_cpu_time_is_not_someone_elses(self):
        with mock.patch("omega_transform.loadcheck.cpu_ticks", side_effect=[(0, 0), (50, 100)]), \
                mock.patch("omega_transform.loadcheck.time.monotonic", side_effect=[0, 10]):
            # half of 4 cores over 10 s = 20 CPU seconds, 12 of them ours
            self.assertAlmostEqual(Window(cores=4).others(12), 0.2)

    def gate(self, samples, **limits):
        clock = [0.0]

        def sample():
            clock[0] += 1
            return samples.pop(0) if len(samples) > 1 else samples[0]
        return Gate(Limits(**limits), sample=sample, now=lambda: clock[0]), clock

    def test_gate_waits_for_a_quiet_moment(self):
        gate, clock = self.gate([0.9, 0.9, 0.1])
        self.assertTrue(gate.wait())
        self.assertEqual(clock[0], 3)

    def test_gate_gives_up_and_then_waits_only_briefly_until_it_is_quiet_again(self):
        gate, clock = self.gate([0.9], wait_minutes=2)
        self.assertFalse(gate.wait())
        self.assertGreaterEqual(clock[0], 120)
        before = clock[0]
        self.assertFalse(gate.wait())
        self.assertLess(clock[0] - before, 20)
        gate.sample = lambda: 0.0
        self.assertTrue(gate.wait())
        self.assertFalse(gate.gave_up)

    def test_unknown_load_does_not_block(self):
        gate, _ = self.gate([None])
        self.assertTrue(gate.wait())

    def test_spread(self):
        self.assertAlmostEqual(spread([10, 11, 9]), 0.2)
        self.assertIsNone(spread([1]))


class FakeEvaluator:
    def __init__(self, results):
        self.results, self.ids = list(results), []

    def evaluate(self, code, job_id):
        self.ids.append(job_id)
        return self.results.pop(0)


def ok(score):
    return EvalResult("ok", score, seconds=0.0, usage={"bench": {"cpu_seconds": 1.0}})


class TesterTest(unittest.TestCase):
    def run_it(self, results, others, quiet=None, busy=0.0):
        gate = Gate(Limits(wait_minutes=0), sample=lambda: busy)
        tester = T.Tester(Limits(), gate=gate, lock=no_lock)
        ev = FakeEvaluator(results)
        with mock.patch.object(Window, "others", side_effect=others):
            return tester.evaluate(ev, "code", "p1", quiet), ev

    def test_an_undisturbed_test_counts_alone(self):
        res, ev = self.run_it([ok(5)], [0.0])
        self.assertEqual((res.score, ev.ids), (5, ["p1"]))
        self.assertEqual(res.tests, {"repeats": 1, "disturbed": False})

    def test_a_disturbed_test_is_repeated_and_a_quiet_repeat_counts(self):
        res, ev = self.run_it([ok(1), ok(5)], [0.9, 0.0])
        self.assertEqual((res.score, len(ev.ids)), (5, 2))
        self.assertFalse(res.tests["disturbed"])

    def test_the_median_counts_when_every_test_was_disturbed(self):
        res, ev = self.run_it([ok(1), ok(9), ok(5)], [0.9] * 3)
        self.assertEqual((res.score, len(ev.ids)), (5, 3))
        self.assertTrue(res.tests["disturbed"])

    def test_a_program_that_fails_is_not_repeated(self):
        res, ev = self.run_it([EvalResult("compile_error")], [])
        self.assertEqual((res.status, len(ev.ids)), ("compile_error", 1))

    def test_a_timeout_is_repeated_only_on_a_busy_machine(self):
        self.assertEqual(len(self.run_it([EvalResult("timeout")], [])[1].ids), 1)
        res, ev = self.run_it([EvalResult("timeout")] * 2 + [ok(3)], [0.0], busy=0.9)
        self.assertEqual((res.score, len(ev.ids)), (3, 3))

    def test_the_model_of_this_process_is_kept_quiet_only_when_the_machine_is_busy(self):
        for busy, times in ((0.0, 0), (0.9, 1)):
            lock = mock.Mock()
            self.run_it([ok(1)], [0.0], quiet=lock, busy=busy)
            self.assertEqual((lock.acquire.call_count, lock.release.call_count), (times, times))

    def test_one_test_at_a_time_on_the_whole_machine(self):
        with tempfile.TemporaryDirectory() as d:
            path, order = Path(d) / "lock", []

            def second():
                with T.machine_lock(path):
                    order.append("second")
            with T.machine_lock(path):
                t = threading.Thread(target=second)
                t.start()
                time.sleep(0.3)
                order.append("first")
            t.join(10)
            self.assertEqual(order, ["first", "second"])


class MachineTest(unittest.TestCase):
    def test_this_machine_is_described(self):
        m = T.this_machine()
        self.assertTrue(m["cpu"] and m["cores"] >= 1)
        self.assertIn(m["cpu"], T.describe(m))

    def test_cpu_name_on_linux(self):
        self.assertEqual(T.linux_cpu("model name\t: Some Xeon\nmodel name\t: Some Xeon\n", ""),
                         "Some Xeon")
        # ARM kernels name no model in /proc/cpuinfo; lscpu does
        self.assertEqual(T.linux_cpu("CPU part\t: 0xd0b\n", "Architecture: aarch64\n"
                                     "  Model name:   Big-1\n  Model name:   Little-1\n"),
                         "Big-1 + Little-1")

    def test_the_task_names_the_machine_that_tests(self):
        text = "as fast as possible on the test machine ({test_machine})."
        self.assertEqual(T.with_machine(text, {**MACHINE, "simd": "V via <v.h>"}),
                         "as fast as possible on the test machine (Test CPU, 4 cores, V via <v.h>).")
        self.assertEqual(T.with_machine(text, None), "as fast as possible on the test machine.")

    def test_no_example_assumes_a_machine(self):
        for toml in sorted((ROOT / "examples").glob("*/omega.toml")):
            cfg = load_config(toml)
            with self.subTest(problem=cfg.name):
                if T.timed(cfg):
                    self.assertIn(T.PLACEHOLDER, cfg.description)
                for word in ("Apple", "Intel", "NEON", "AVX", "10 cores"):
                    self.assertNotIn(word, cfg.description + cfg.hints)

    def test_digest_ignores_line_ends_but_not_changes(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"
            for p, data in ((a, b"x\ny\n"), (b, b"x\r\ny\r\n")):
                p.mkdir()
                (p / "f.cpp").write_bytes(data)
            self.assertEqual(T.problem_digest(a), T.problem_digest(b))
            (b / "f.cpp").write_bytes(b"x\nz\n")
            self.assertNotEqual(T.problem_digest(a), T.problem_digest(b))


class FakeTester:
    """Answers with the length of the program as its score."""

    def evaluate(self, evaluator, code, job_id, quiet=None):
        return EvalResult("ok", float(len(code)), seconds=0.1, tests={"repeats": 1,
                                                                     "disturbed": False})


def lines(*objs):
    return io.BytesIO(b"".join(json.dumps(o).encode() + b"\n" for o in objs))


class ServeTest(unittest.TestCase):
    def serve(self, *tests):
        """Serve the requests; the input ends once every one is answered."""
        r, w = os.pipe()
        out, seen = io.BytesIO(), []
        with os.fdopen(r, "rb") as src, os.fdopen(w, "wb") as feed:
            for i, t in enumerate(tests):
                feed.write(json.dumps({"id": f"r{i}", "test": t}).encode() + b"\n")
            feed.flush()

            class Out(io.BytesIO):
                def write(self, data):
                    seen.append(json.loads(data))
                    if sum("result" in s for s in seen) == len(tests):
                        feed.close()
                    return len(data)
            out = Out()
            with mock.patch.object(T, "missing_tools", return_value=""), \
                    mock.patch.object(T, "Evaluator"):
                T.serve(Limits(), ROOT, src, out, tester=FakeTester())
        return seen

    def test_tests_the_problems_of_its_own_copy(self):
        p = ROOT / "examples" / "sort_u32_cpp"
        seen = self.serve(
            {"problem": "examples/sort_u32_cpp", "digest": T.problem_digest(p), "code": "abc"},
            {"problem": "examples/sort_u32_cpp", "digest": "other", "code": "abc"},
            {"problem": "../outside", "digest": "", "code": "abc"},
            {"problem": "examples/toy", "digest": "", "code": "abc"},
            {"problem": "examples/sort_u32_cpp", "digest": T.problem_digest(p)})
        self.assertIn("cpu", seen[0]["hello"]["machine"])
        got = {s["id"]: s["result"] for s in seen if "result" in s}
        self.assertEqual(got["r0"]["score"], 3.0)
        self.assertIn("commit your changes", got["r1"]["error"])
        for r in ("r2", "r3", "r4"):
            self.assertTrue(got[r]["error"].startswith("C++ test host"), got[r])

    def test_says_why_it_cannot_test(self):
        out = io.BytesIO()
        with mock.patch.object(T, "missing_tools", return_value="no sandbox: none here"):
            self.assertEqual(T.serve(Limits(), ROOT, io.BytesIO(), out), 3)
        self.assertEqual(json.loads(out.getvalue())["hello"]["problem"], "no sandbox: none here")


GREEDY = """
import json, sys
print(json.dumps({"score": len(sys.stdin.buffer.read())}))  # waits for the input's end
"""
GREEDY_PROBLEM = """
[problem]
name = "greedy"
language = "c"
initial = "a.c"
[evaluator]
build = ["{python}", "{problem_dir}/evaluate.py"]
command = ["{python}", "evaluate.py"]
isolate = false
build_timeout = 20
stages = [{ name = "main", timeout = 20 }]
"""
SERVE = """
import sys
from pathlib import Path
from omega_transform.loadcheck import Limits
from omega_transform.testhost import serve
sys.exit(serve(Limits(wait_minutes=0, repeats=1), Path(sys.argv[1]), stdin=%s))
"""


class ServeProcessTest(unittest.TestCase):
    """A real server program, whose input stays open as it does on an ssh connection."""

    def ask(self, cmd: list[str], tests: list[dict], seconds: float = 180) -> list[dict]:
        """The answers to requests that are sent at once."""
        with tempfile.TemporaryFile() as errors, subprocess.Popen(
                [sys.executable, "-u", *cmd], cwd=ROOT, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=errors) as server:
            limit = threading.Timer(seconds, server.kill)
            limit.start()
            try:
                server.stdin.write(lines(*({"id": f"r{i}", "test": t}
                                           for i, t in enumerate(tests))).getvalue())
                server.stdin.flush()
                got = {}
                for msg in T.read_lines(server.stdout):
                    if "result" in msg:
                        got[msg["id"]] = msg["result"]
                    if len(got) == len(tests):
                        break
                else:
                    errors.seek(0)
                    self.fail(f"the server ended (exit {server.wait()}) after {len(got)} of "
                              f"{len(tests)} answers: {got} {errors.read().decode()[-1000:]}")
                server.stdin.close()
                self.assertEqual(server.wait(timeout=60), 0)  # the input's end ends it
            finally:
                limit.cancel()
                server.kill()
        return [got[f"r{i}"] for i in range(len(tests))]

    def test_programs_it_starts_cannot_read_the_requests(self):
        with tempfile.TemporaryDirectory() as d:
            problem = Path(d) / "problems" / "greedy"
            problem.mkdir(parents=True)
            for name, data in (("omega.toml", GREEDY_PROBLEM), ("evaluate.py", GREEDY),
                               ("a.c", "")):
                (problem / name).write_text(data)
            request = {"problem": "problems/greedy", "digest": T.problem_digest(problem),
                       "code": "int x;"}
            # Its own input, and one that only the evaluator keeps from them.
            for stdin in ("None", "sys.stdin.buffer"):
                for res in self.ask(["-c", SERVE % stdin, d], [request, request]):
                    with self.subTest(stdin=stdin):
                        self.assertEqual((res.get("status"), res.get("score")), ("ok", 0), res)

    @unittest.skipUnless(os.environ.get("OMEGA_EXAMPLE_TESTS"),
                         "set OMEGA_EXAMPLE_TESTS=1 to compile and time an example (CI does)")
    def test_two_programs_sent_at_once_are_both_tested(self):
        if why := T.missing_tools(ROOT):
            self.skipTest(why)
        problem = ROOT / "examples" / "sort_u32_cpp"
        request = {"problem": "examples/sort_u32_cpp", "digest": T.problem_digest(problem),
                   "code": load_config(problem).initial_path.read_text(encoding="utf-8")}
        for res in self.ask(["-m", "omega_transform", "test-host", "serve", "--wait-minutes", "0",
                             "--repeats", "1"], [request, request], seconds=600):
            self.assertEqual(res.get("status"), "ok", res)

    def test_its_own_input_is_read_by_nobody_else(self):
        code = ("import subprocess, sys\nfrom omega_transform.testhost import own_input\n"
                "mine = own_input()\n"
                "child = [sys.executable, '-c', 'import sys; print(len(sys.stdin.read()))']\n"
                "print(subprocess.run(child, capture_output=True, text=True).stdout.strip())\n"
                "print(mine.read())\n")
        p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, input=b"a\r\nb\n",
                           capture_output=True, timeout=120)
        self.assertEqual(p.stdout.decode().split(), ["0", r"b'a\r\nb\n'"], p.stderr.decode())


class SpoolTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)

    def test_gives_up_only_without_a_sign_of_the_test_host(self):
        spool = T.Spool(self.dir, give_up_minutes=0.4 / 60, poll=0.02)
        t0 = time.time()
        with self.assertRaises(T.TestHostError) as e:
            spool.request({"code": "x"})
        self.assertTrue(str(e.exception).startswith("C++ test host: no answer"))
        self.assertGreater(time.time() - t0, 0.35)
        self.assertEqual(list(self.dir.glob("*.req")), [])  # nobody tests it in vain

    def test_a_long_queue_is_no_reason_to_give_up(self):
        spool = T.Spool(self.dir, give_up_minutes=0.4 / 60, poll=0.02)

        def host():
            for _ in range(10):  # alive, for more than twice the limit
                (self.dir / "alive").write_text("1")
                time.sleep(0.1)
            req = next(self.dir.glob("*.req"))
            T._write(req.with_suffix(".res"), {"status": "ok", "score": 2.0})
        t = threading.Thread(target=host)
        t.start()
        self.assertEqual(spool.request({"code": "x"})["score"], 2.0)
        t.join()
        self.assertEqual([p.name for p in self.dir.iterdir() if p.suffix in (".req", ".res")], [])

    def test_an_error_is_the_hosts_and_marks_the_run_to_be_repeated(self):
        from omega_transform.bench import transient
        client = mock.Mock()
        client.request.return_value = {"error": "has another version of x"}
        ev = T.Remote(client, ROOT).evaluator(load_config(ROOT / "examples/sort_u32_cpp"), None)
        with self.assertRaises(T.TestHostError) as e:
            ev.evaluate("code", "p")
        self.assertTrue(transient(f"RuntimeError: {e.exception}"))

    def test_a_problem_another_machine_cannot_have(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(T.TestHostError):
            cfg = load_config(ROOT / "examples/sort_u32_cpp")
            cfg.problem_dir = Path(d)
            T.Remote(mock.Mock(), ROOT).evaluator(cfg, None)


FAKE_SERVER = r'''
import json, sys
def say(o): print(json.dumps(o), flush=True)
print("Welcome to this machine!", flush=True)     # a login message is skipped
say({"hello": {"machine": %s, "problem": %r}})
n = 0
for line in sys.stdin:
    m = json.loads(line); n += 1
    if %d and n == %d:
        sys.exit(1)                               # the connection breaks
    say({"id": m["id"], "result": {"status": "ok", "score": len(m["test"]["code"])}})
'''


def fake_server(problem="", dies_at=0):
    code = FAKE_SERVER % (json.dumps(MACHINE), problem, dies_at, dies_at)
    return lambda: subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)


class BridgeTest(unittest.TestCase):
    def server(self, start, **kw):
        host = H.Host("lab", "Lab", "local")
        s = B.TestServer(host, ROOT, "abc", Limits(), start=start, upload=lambda: None, **kw)
        s.link.retry = (0.05, 0.1)
        self.addCleanup(s.close)
        return s.open()

    def test_says_what_machine_it_is(self):
        s = self.server(fake_server())
        self.assertEqual(s.wait_ready(20), {"host": "Lab", **MACHINE})
        self.assertTrue(s.up)

    def test_a_host_that_cannot_test_says_why(self):
        s = self.server(fake_server("compiler not found: clang++"))
        with self.assertRaisesRegex(T.TestHostError, "compiler not found"):
            s.wait_ready(20)
        self.assertFalse(s.up)

    def test_another_machine_than_before_is_refused(self):
        s = self.server(fake_server(), expect="Old CPU / 8")
        with self.assertRaisesRegex(T.TestHostError, "is now Test CPU / 4"):
            s.wait_ready(20)

    def test_a_test_survives_a_broken_connection(self):
        starts = [fake_server(dies_at=1), fake_server()]
        s = self.server(lambda: (starts.pop(0) if len(starts) > 1 else starts[0])())
        s.wait_ready(20)
        self.assertEqual(B.Direct(s).request({"code": "abcd"})["score"], 4)

    def test_a_job_reaches_the_test_host_through_its_spool(self):
        """The real relay program, between a job's spool and a stand-in for the server."""
        server = self.server(fake_server())
        server.wait_ready(20)
        with tempfile.TemporaryDirectory() as d:
            host = H.Host("gpu", "GPU", "local", options={"work_dir": d, "python": sys.executable})
            bridge = B.Bridge(server, ["examples/a_cpp"])
            with mock.patch.object(H.Host, "code_dir", str(ROOT)), \
                    mock.patch.object(T, "BEAT_S", 0.2):
                bridge.serve_jobs({"job1": host})
                link = bridge.relays["job1"].link
                try:
                    spool = T.Spool(Path(B.spool_dir(host, "job1")), 0.5)
                    self.assertEqual(spool.request({"problem": "examples/a_cpp",
                                                    "code": "abc"})["score"], 3)
                    refused = spool.request({"problem": "examples/b_cpp", "code": "abc"})
                    self.assertIn("not part of this grid", refused["error"])
                    self.assertEqual(spool.machine()["cpu"], "Test CPU")
                except T.TestHostError as e:
                    self.fail(f"{e} The relay: {link.error}")
                finally:
                    bridge.serve_jobs({})
                    link.close()  # before the folder goes: Windows deletes no open file
            self.assertEqual(bridge.relays, {})

    def test_command_lines(self):
        def host(backend, **o):
            return H.Host("x", "X", backend, options=o)
        cmd, _ = B.command(host("ssh", ssh_target="lab", path_prepend=["/opt/llvm/bin"],
                                env={"A": "b c"}), ["test-host", "serve"])
        self.assertEqual(cmd[-2], "lab")
        self.assertIn("cd omega-work/code && exec env 'A=b c' PATH=/opt/llvm/bin:\"$PATH\" "
                      "python3 -u -m omega_transform test-host serve", cmd[-1])
        cmd, _ = B.command(host("windows", ssh_target="pc", work_dir="D:\\o",
                                path_prepend=["C:\\LLVM\\bin"]), ["test-host", "serve"])
        self.assertEqual(cmd[-1], 'cd /d "D:\\o\\code" && set "PATH=C:\\LLVM\\bin;%PATH%" && '
                         "python -u -m omega_transform test-host serve")
        # this machine: no shell, which would be another one on each system
        here = host("local", work_dir=str(ROOT), python="C:\\Py 3\\python.exe",
                    path_prepend=["/opt/llvm/bin"], env={"A": "b c"})
        cmd, options = B.command(here, ["test-host", "relay", "--spool", "a b"])
        self.assertEqual(cmd, ["C:\\Py 3\\python.exe", "-u", "-m", "omega_transform", "test-host",
                               "relay", "--spool", "a b"])
        self.assertEqual(Path(options["cwd"]), ROOT / "code")
        self.assertEqual(options["env"]["A"], "b c")
        self.assertTrue(options["env"]["PATH"].startswith("/opt/llvm/bin" + os.pathsep))
        self.assertTrue(Path(B.spool_dir(here, "j1")).is_absolute())
        # never a new connection to a Colab host: it could start a new, billed runtime
        cmd, _ = B.command(host("colab"), ["test-host", "relay"])
        self.assertIn("ControlMaster=no", cmd)
        self.assertIn("ProxyCommand=false", cmd)


class EngineTest(unittest.TestCase):
    def engine(self, evaluator):
        from omega_transform.engine import Engine
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        host = mock.Mock()
        host.machine.return_value = {"host": "Lab", **MACHINE}
        host.evaluator.return_value = evaluator
        cfg = load_config(ROOT / "examples" / "sort_u32_cpp")
        eng = Engine(cfg, Path(d.name), llm=mock.Mock(), log=lambda s: None, test_host=host)
        self.addCleanup(eng.close)
        return eng

    def test_the_model_is_told_which_machine_tests(self):
        self.assertIn("(Test CPU, 4 cores)", self.engine(FakeEvaluator([])).cfg.description)

    def test_waiting_for_the_test_host_does_not_use_up_the_time_limit(self):
        res = ok(1)
        res.waited, res.tests = 120.0, {"repeats": 3, "disturbed": True}
        eng = self.engine(FakeEvaluator([res]))
        eng._deadline = 1000.0
        eng._evaluate("code", "p")
        self.assertAlmostEqual(eng._deadline, 1120.0, places=3)
        self.assertEqual({k: eng.test_machine[k] for k in ("tests", "disturbed",
                                                           "waited_minutes")},
                         {"tests": 1, "disturbed": 1, "waited_minutes": 2.0})

    def test_a_test_host_that_is_gone_ends_the_run(self):
        ev = mock.Mock()
        ev.evaluate.side_effect = T.TestHostError("no answer for 60 min")
        eng = self.engine(ev)
        with self.assertRaises(T.TestHostError):
            eng._evaluate("code", "p")
        self.assertTrue(eng._expired())
        self.assertIn("no answer", eng.fatal)


if __name__ == "__main__":
    unittest.main()
