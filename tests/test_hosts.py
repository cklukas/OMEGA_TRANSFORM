# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""Remote GPU hosts (omega_transform.hosts) and parallel lanes (omega_transform.parallel)."""
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

from omega_transform import hosts, parallel
from omega_transform.benchcli import old_form
from omega_transform.cli import build_parser

CONFIG = """
[hosts.g4]
label = "Test G4"
backend = "colab"
cost_per_hour = 10
cost_unit = "units"
budget = 25
max_hours = 3
[hosts.g4.colab]
session = "omega-test"
gpu = "G4"
ssh_key = "{key}"
colab_bin = "{colab}"

[hosts.lab]
backend = "ssh"
[hosts.lab.ssh]
ssh_target = "me@lab"
"""


class HostTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.colab = self.tmp / "colab"
        self.calls = self.tmp / "calls"
        self.listed = self.tmp / "listed"
        self.write_colab()
        cfg = self.tmp / "config.toml"
        # TOML strings take "/" on every system (the "\U" of C:\Users would be an escape)
        cfg.write_text(CONFIG.format(key=(self.tmp / "key").as_posix(),
                                     colab=self.colab.as_posix()))
        env = mock.patch.dict(os.environ, {"OMEGA_USER_CONFIG": str(cfg),
                                           "XDG_STATE_HOME": str(self.tmp / "state")})
        env.start()
        self.addCleanup(env.stop)

    def write_colab(self, new_failures: int = 0):
        """A fake `colab`: logs its arguments; `sessions` prints the file `listed`;
        `new` fails with a 503 ``new_failures`` times."""
        self.colab.write_text(textwrap.dedent(f"""\
            #!/bin/sh
            echo "$@" >> {self.calls}
            case "$1" in
              sessions) cat {self.listed} 2>/dev/null; exit 0;;
              status) exit 1;;
              new) n=$(grep -c '^new' {self.calls}); if [ "$n" -le {new_failures} ]; then
                     echo "HTTP 503 backend unavailable"; exit 1; fi; echo assigned; exit 0;;
              stop) rm -f {self.listed}; exit 0;;
            esac
            """))
        self.colab.chmod(self.colab.stat().st_mode | stat.S_IEXEC)

    def called(self) -> list[str]:
        return self.calls.read_text().splitlines() if self.calls.exists() else []


class ConfigTest(HostTestCase):
    def test_hosts_are_read_from_the_user_file(self):
        h = hosts.load_host("g4")
        self.assertEqual((h.label, h.backend, h.budget, h.max_hours), ("Test G4", "colab", 25, 3))
        self.assertEqual(h.options["session"], "omega-test")
        self.assertEqual(hosts.load_host("lab").options["ssh_target"], "me@lab")

    def test_unknown_host_names_the_file(self):
        with self.assertRaisesRegex(hosts.HostError, "no host 'x'.*configured: g4, lab"):
            hosts.load_host("x")

    def test_unknown_keys_and_missing_target_are_errors(self):
        bad = self.tmp / "bad.toml"
        bad.write_text('[hosts.a]\nbackend = "colab"\nbudgte = 3\n')
        with self.assertRaisesRegex(hosts.HostError, "unknown keys: budgte"):
            hosts.load_hosts(bad)
        bad.write_text('[hosts.a]\nbackend = "ssh"\n')
        with self.assertRaisesRegex(hosts.HostError, "ssh_target"):
            hosts.load_hosts(bad)

    def test_no_file_means_no_hosts(self):
        self.assertEqual(hosts.load_hosts(self.tmp / "missing.toml"), {})


class LedgerTest(HostTestCase):
    def test_sessions_add_up_to_cost_and_budget(self):
        h = hosts.load_host("g4")
        hosts.open_session(h, now=0)
        hosts.open_session(h, now=100)  # already open: no second session
        hosts.close_session(h, now=3600)
        hosts.open_session(h, now=7200)
        self.assertAlmostEqual(hosts.hours_used(h, now=7200 + 1800), 1.5)
        self.assertAlmostEqual(hosts.spent(h, now=7200 + 1800), 15)
        self.assertFalse(hosts.over_budget(h, now=7200 + 1800))
        self.assertTrue(hosts.over_budget(h, now=7200 + 3 * 3600))


@unittest.skipIf(os.name == "nt", "the fake `colab` is a shell script")
class ColabTest(HostTestCase):
    def test_ssh_goes_through_the_colab_proxy(self):
        args = hosts.ssh_base(hosts.load_host("g4"))
        proxy = next(a for a in args if a.startswith("ProxyCommand="))
        self.assertIn(f"{self.colab} ssh --proxy-mode -s omega-test -i", proxy)
        self.assertEqual(args[-1], "root@colab")
        self.assertEqual(hosts.ssh_base(hosts.load_host("lab"))[-1], "me@lab")

    def test_the_proxy_gets_a_ca_bundle(self):
        # the colab tool's WebSocket may not find the system certificates (2026-12-05)
        bundle = self.tmp / "cacert.pem"
        bundle.write_text("x")
        python = self.tmp / "python"  # stands in for the tool's Python: prints the path
        python.write_text(f"#!/bin/sh\necho {bundle}\n")
        python.chmod(0o755)
        self.colab.write_text(f"#!{python}\n")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SSL_CERT_FILE", None)
            hosts._cert_files.clear()
            proxy = next(a for a in hosts.ssh_base(hosts.load_host("g4"))
                         if a.startswith("ProxyCommand="))
        self.assertIn(f"env SSL_CERT_FILE={bundle} ", proxy)

    def test_new_retries_while_the_gpu_is_unavailable(self):
        self.write_colab(new_failures=2)
        with mock.patch.object(hosts.time, "sleep"):
            hosts.colab_new(hosts.load_host("g4"), log=lambda s: None)
        news = [c for c in self.called() if c.startswith("new")]
        self.assertEqual(len(news), 3)
        self.assertEqual(news[0], "new -s omega-test --gpu G4")

    def test_down_confirms_the_session_is_gone_and_closes_the_ledger(self):
        h = hosts.load_host("g4")
        hosts.open_session(h, now=0)
        self.listed.write_text("[omega-test] https://x | Hardware: G4 | Shape: Standard | Variant: GPU\n")
        hosts.down(h, log=lambda s: None)
        self.assertIn("stop -s omega-test", self.called())
        self.assertIsNotNone(hosts.read_ledger(h)["sessions"][0]["end"])

    def test_down_raises_when_the_session_stays(self):
        h = hosts.load_host("g4")
        hosts.open_session(h, now=0)
        self.colab.write_text(f"#!/bin/sh\necho \"$@\" >> {self.calls}\n"
                              f"[ \"$1\" = sessions ] && echo '[omega-test] https://x | Hardware: G4 | Variant: GPU'\nexit 0\n")
        with mock.patch.object(hosts.time, "sleep"), \
                self.assertRaisesRegex(hosts.HostError, "STILL RUN"):
            hosts.down(h, log=lambda s: None)
        self.assertIsNone(hosts.read_ledger(h)["sessions"][0]["end"])  # still counted

    def test_no_connection_to_a_session_colab_does_not_list(self):
        # `colab ssh` would create a new, billed runtime for a missing session.
        h = hosts.load_host("g4")
        with mock.patch.object(hosts.subprocess, "run", wraps=hosts.subprocess.run) as run, \
                self.assertRaisesRegex(hosts.HostError, "not running.*new runtime"):
            hosts.run(h, "true")
        self.assertFalse(any(c.args[0][0] == "ssh" for c in run.call_args_list))
        self.assertEqual(hosts.job_state(h, "job1"), "gone")

    @unittest.skipUnless(shutil.which("ssh"), "needs ssh")
    def test_looking_on_never_starts_a_runtime(self):
        # `grid status --watch` connected in the second its session ended: `colab ssh`
        # made a runtime without a GPU in its place (2026-12-26).
        h = hosts.load_host("g4")
        self.listed.write_text("[omega-test] https://x | Hardware: G4 | Variant: GPU\n")
        # (a short path: that of a socket is limited to about 100 characters)
        with mock.patch.object(hosts, "control_path", lambda host: str(self.tmp / "cm")):
            p = hosts.run(h, "true", check=False, shared_only=True, timeout=30)
        self.assertNotEqual(p.returncode, 0)  # no connection of the dispatcher to share
        self.assertEqual(self.called(), [])   # and `colab` was not even asked

    def test_a_session_with_other_hardware_is_replaced(self):
        h = hosts.load_host("g4")
        self.listed.write_text("[omega-test] m-s-1 | Hardware: CPU | Shape: Standard | "
                               "Variant: DEFAULT\n")
        log = []
        hosts.colab_new(h, log=log.append)
        calls = [c for c in self.called() if c != "sessions"]
        self.assertEqual(calls, ["stop -s omega-test", "new -s omega-test --gpu G4"])
        self.assertIn("colab session omega-test has CPU, not G4: stopping it", log)

    def test_a_session_with_the_right_gpu_is_kept(self):
        self.listed.write_text("[omega-test] gpu-1 | Hardware: G4 | Shape: Standard | "
                               "Variant: GPU\n")
        hosts.colab_new(hosts.load_host("g4"), log=lambda s: None)
        self.assertEqual(set(self.called()), {"sessions"})

    def test_setup_fails_at_once_without_a_gpu(self):
        script = hosts.colab_setup_script(hosts.load_host("g4"))
        empty = self.tmp / "empty"  # as the PATH: no nvidia-smi, nor anything else
        empty.mkdir()
        p = subprocess.run([shutil.which("bash"), "-s"], input=script.encode(),
                           capture_output=True, env={"PATH": str(empty)}, timeout=30)
        self.assertEqual(p.returncode, 1)
        self.assertIn(b"this runtime has no working GPU (asked for: G4)", p.stderr)
        self.assertNotIn(b"mkdir", p.stderr)  # nothing was set up before the check

    def test_job_state_beats_the_heartbeat_and_setup_starts_the_watchdog(self):
        h = hosts.load_host("g4")
        self.listed.write_text("[omega-test] https://x | Hardware: G4 | Variant: GPU\n")
        sent = []
        with mock.patch.object(hosts, "run", lambda host, script, **k: sent.append(script) or
                               subprocess.CompletedProcess([], 0, b"running", b"")):
            self.assertEqual(hosts.job_state(h, "job1"), "running")
        self.assertIn("touch /content/omega/HEARTBEAT", sent[0])
        setup = hosts.colab_setup_script(h)
        self.assertIn("colab-watchdog.sh /content/omega 120", setup)
        self.assertIn("unassign", setup)  # the script itself travels with the setup

    def test_a_hanging_colab_call_is_ended_and_counts_as_failed(self):
        # A `colab sessions` that hung 4.5 h (2026-12-06) stopped the whole dispatcher.
        self.colab.write_text(f"#!/bin/sh\necho \"$@\" >> {self.calls}\nexec sleep 30\n")
        h = hosts.load_host("g4")
        start = time.monotonic()
        with mock.patch.dict(hosts.COLAB_TIMEOUTS, {"sessions": 0.5}):
            self.assertIsNone(hosts.colab_session_alive(h))
        self.assertLess(time.monotonic() - start, 10)
        with mock.patch.dict(hosts.COLAB_TIMEOUTS, {"stop": 0.5, "sessions": 0.5}), \
                mock.patch.object(hosts.time, "sleep"), \
                self.assertRaisesRegex(hosts.HostError, "STILL RUN"):
            hosts.down(h, tries=2, log=lambda s: None)
        self.assertLess(time.monotonic() - start, 20)

    def test_a_new_that_runs_out_of_time_but_made_the_runtime_counts(self):
        self.colab.write_text(textwrap.dedent(f"""\
            #!/bin/sh
            echo "$@" >> {self.calls}
            case "$1" in
              sessions) cat {self.listed} 2>/dev/null; exit 0;;
              new) echo '[omega-test] https://x | Hardware: G4 | Variant: GPU' > {self.listed}
                   exec sleep 30;;
            esac
            """))
        with mock.patch.dict(hosts.COLAB_TIMEOUTS, {"new": 0.5}), \
                mock.patch.object(hosts.time, "sleep"):
            hosts.colab_new(hosts.load_host("g4"), log=lambda s: None)
        self.assertEqual(len([c for c in self.called() if c.startswith("new")]), 1)

    def test_sessions_are_matched_by_their_bracketed_name(self):
        h = hosts.load_host("g4")
        self.listed.write_text("[omega-test2] https://y | Hardware: L4 | Variant: GPU\n")
        self.assertFalse(hosts.colab_session_alive(h))
        self.listed.write_text("[?] https://z | Hardware: G4 | Variant: GPU\n")
        self.assertFalse(hosts.colab_session_alive(h))
        self.assertTrue(hosts.colab_session_alive(h, orphans=True))
        self.listed.write_text("[omega-test] https://x | Hardware: G4 | Variant: GPU\n")
        self.assertTrue(hosts.colab_session_alive(h))

    def test_a_failed_setup_stops_the_host(self):
        h = hosts.load_host("g4")
        self.listed.write_text("")
        with mock.patch.object(hosts, "ensure_key"), \
                mock.patch.object(hosts, "run", side_effect=hosts.HostError("boom")), \
                self.assertRaisesRegex(hosts.HostError, "boom"):
            hosts.up(h, log=lambda s: None)
        self.assertIn("stop -s omega-test", self.called())

    def test_allocation_refused_raises_unavailable_without_stopping(self):
        self.colab.write_text(textwrap.dedent(f"""\
            #!/bin/sh
            echo "$@" >> {self.calls}
            case "$1" in
              sessions) exit 0;;
              new) echo "[colab] Creating session 'omega-test'..."
                   echo "[colab] Allocation refused (precondition failed)." >&2
                   exit 1;;
            esac
            """))
        self.colab.chmod(self.colab.stat().st_mode | stat.S_IEXEC)
        h = hosts.load_host("g4")
        with mock.patch.object(hosts, "ensure_key"), \
                self.assertRaises(hosts.Unavailable) as ctx:
            hosts.up(h, tries=1, log=lambda s: None)
        self.assertTrue(ctx.exception.refused)
        self.assertFalse(any(c.startswith("stop") for c in self.called()))

    def test_up_refuses_once_the_budget_is_spent(self):
        h = hosts.load_host("g4")
        hosts.open_session(h, now=0)
        hosts.close_session(h, now=3 * 3600)
        with mock.patch.object(hosts, "ensure_key"), \
                self.assertRaisesRegex(hosts.HostError, "budget .* is spent"):
            hosts.up(h, log=lambda s: None)
        self.assertFalse(any(c.startswith("new") for c in self.called()))


class CliTest(unittest.TestCase):
    def test_grid_init_passes_the_bench_arguments_on(self):
        a = build_parser().parse_args(["grid", "init", "--models", "m1", "m2", "--answers",
                                       "3", "--bench-args", "--think --max-cost-usd 0.5"])
        self.assertEqual((a.action, a.models, a.answers), ("init", ["m1", "m2"], 3))
        self.assertEqual(a.bench_args, "--think --max-cost-usd 0.5")

    def test_parallel_flag(self):
        p = build_parser()
        self.assertIsNone(p.parse_args(["bench", "run"]).parallel)
        self.assertEqual(p.parse_args(old_form(["bench", "--parallel"])).parallel, 0)
        self.assertEqual(p.parse_args(old_form(["bench", "--parallel", "3"])).parallel, 3)


@unittest.skipIf(os.name == "nt", "needs bash")
class PosixJobTest(unittest.TestCase):
    """The start script of a job on an ssh host, run by a real shell in a home folder."""

    def test_a_work_dir_relative_to_the_home_folder(self):
        from omega_transform.testbridge import spool_dir
        for work_dir in (None, "jobs/omega", "~/grid", "ABSOLUTE"):
            with self.subTest(work_dir=work_dir), tempfile.TemporaryDirectory() as home:
                home = os.path.realpath(home)
                work_dir = f"{home}/abs" if work_dir == "ABSOLUTE" else work_dir
                host = hosts.Host("lab", "Lab", "ssh", options={
                    "ssh_target": "lab", "python": sys.executable,
                    **({"work_dir": work_dir} if work_dir else {})})
                code = Path(home, host.code_dir)
                (code / "scripts").mkdir(parents=True)
                (code / "scripts" / "remote-bench.sh").write_text(
                    'echo "log of $2"; mkdir -p "$SPOOL" && echo x > "$SPOOL/req"\n'
                    'ps -o pgid= -p $$ > "$OMEGA_REMOTE_OUT/group"; echo $$ >> '
                    '"$OMEGA_REMOTE_OUT/group"\necho 0 > "$OMEGA_REMOTE_OUT/DONE"\n')

                def run(h, script, **k):
                    return subprocess.run(["bash", "-s"], input=script.encode(), cwd=home,
                                          env={**os.environ, "HOME": home,
                                               "SPOOL": spool_dir(host, "j1")},
                                          capture_output=True)
                with mock.patch.object(hosts, "run", run), \
                        mock.patch.object(hosts, "require_alive", lambda h: None):
                    hosts.start_job(host, "j1", ["m"], ["examples/x"], [], log=lambda s: None)
                    end = time.time() + 20
                    while hosts.job_state(host, "j1") != "done" and time.time() < end:
                        time.sleep(0.1)
                    self.assertEqual(hosts.job_state(host, "j1"), "done")
                out = Path(home, host.out_dir("j1"))
                self.assertIn("log of /", (out / "remote-bench.log").read_text())
                self.assertEqual((out / "tests" / "req").read_text(), "x\n")
                group, pid = (out / "group").read_text().split()
                self.assertEqual(group, pid)  # a group of its own: `kill_job` ends it all


#: Stands in for the `ollama` command: no model is installed, and a download goes on for
#: two minutes, adding a byte to the file PULLING (default: "job") ten times a second.
FAKE_OLLAMA = """
import os, sys, time
if sys.argv[1] == "pull":
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("PULLING", "job"))
    for _ in range(1200):
        with open(path, "a") as f:
            f.write(".")
        time.sleep(0.1)
sys.exit(1)
"""


class EndJobTest(unittest.TestCase):
    """`--now` ends a job that is downloading its model: the real job script, with a
    stand-in for Ollama, ended by the real `kill_job`."""

    def setUp(self):
        d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # Windows: open files
        self.addCleanup(d.cleanup)
        tmp = Path(os.path.realpath(d.name))
        self.work, self.bin = tmp / "work", tmp / "bin"
        scripts, package = self.work / "code" / "scripts", self.work / "code" / "omega_transform"
        for folder in (self.bin, scripts, package):
            folder.mkdir(parents=True)
        for name in ("remote-bench.sh", "remote-bench.ps1"):
            shutil.copy(Path(__file__).resolve().parent.parent / "scripts" / name, scripts)
        (package / "__main__.py").write_text("")  # the sandbox check passes
        self.fake = self.bin / "fake_ollama.py"
        self.fake.write_text(FAKE_OLLAMA)
        if os.name == "nt":
            (self.bin / "ollama.cmd").write_text(f'@"{sys.executable}" "%~dp0fake_ollama.py" %*\n')
        else:
            (self.bin / "ollama").write_text(
                f'#!/bin/sh\nexec "{sys.executable}" "{self.fake}" "$@"\n')
            (self.bin / "ollama").chmod(0o755)

    def pulled(self, who: str) -> int:
        try:
            return (self.bin / who).stat().st_size
        except OSError:
            return 0

    def wait_for(self, who: str, more: int) -> None:
        """Until that download has gone on by ``more`` bytes."""
        goal, end = self.pulled(who) + more, time.time() + 90
        while self.pulled(who) < goal:
            if time.time() > end:
                logs = [p.read_text(errors="replace") for p in self.work.rglob("*.log")]
                self.fail(f"the download of {who!r} does not go on: {logs}")
            time.sleep(0.05)

    def end_it(self, host: hosts.Host, start, before=lambda: None) -> None:
        """Start the job, end it while it downloads, and see what goes on."""
        other = subprocess.Popen([sys.executable, str(self.fake), "pull", "m"],
                                 env={**os.environ, "PULLING": "other"})
        self.addCleanup(other.wait)
        self.addCleanup(other.kill)
        start()
        self.wait_for("job", 3)
        self.wait_for("other", 1)
        before()
        hosts.kill_job(host, "j1")
        at_the_end = self.pulled("job")
        self.wait_for("other", 20)  # someone else's download of the same model goes on
        self.assertEqual(self.pulled("job"), at_the_end, "the job's download goes on")
        self.assertEqual((self.work / "out" / "j1" / "DONE").read_text().strip(), "killed")

    @unittest.skipIf(os.name == "nt", "needs bash")
    def test_on_this_machine(self):
        host = hosts.Host("here", "Here", "local", pull=True, options={
            "work_dir": str(self.work), "python": sys.executable,
            "env": {"PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}"}})
        self.end_it(host, lambda: hosts.start_job(host, "j1", ["m"], ["examples/x"], [],
                                                  log=lambda s: None))

    @unittest.skipIf(os.name == "nt", "needs bash")
    def test_on_a_posix_host(self):
        host = hosts.Host("lab", "Lab", "ssh", pull=True, options={
            "ssh_target": "lab", "work_dir": str(self.work), "python": sys.executable})

        def run(h, script, **k):
            path = f"{self.bin}{os.pathsep}{os.environ['PATH']}"
            return subprocess.run(["bash", "-s"], input=script.encode(), capture_output=True,
                                  env={**os.environ, "PATH": path})
        with mock.patch.object(hosts, "run", run):
            self.end_it(host, lambda: hosts.start_job(host, "j1", ["m"], ["examples/x"], [],
                                                      log=lambda s: None))

    def windows_job(self, before=lambda script: None) -> None:
        """A job as its scheduled task runs it, but started here: a test registers no task,
        and ends none of this machine's."""
        host = hosts.Host("pc", "PC", "windows", options={"ssh_target": "pc",
                                                          "work_dir": str(self.work)})
        out = Path(host.out_dir("j1"))
        out.mkdir(parents=True)
        (out / "job.json").write_text(json.dumps({
            "models": ["m"], "examples": ["examples/x"], "args": [], "label": "PC", "pull": True,
            "python": sys.executable, "path_prepend": [str(self.bin)], "env": {},
            "reserve_gb": 6}))
        shell = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]

        def start():
            with open(out / "remote-bench.log", "wb") as log:
                script = subprocess.Popen(
                    [*shell, str(self.work / "code" / "scripts" / "remote-bench.ps1"),
                     "-Job", str(out / "job.json")],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            self.addCleanup(script.wait)
            self.addCleanup(script.kill)
            self.script = script

        def run(h, script, **k):
            file = self.work / "end.ps1"
            file.write_text(script, encoding="utf-8-sig")
            p = subprocess.run([*shell, str(file)], capture_output=True, text=True)
            self.assertEqual(p.stderr.strip(), "")
            return p
        with mock.patch.object(hosts, "run", run), \
                mock.patch.object(hosts, "WINDOWS_TASK", f"OmegaTest{os.getpid()}"):
            self.end_it(host, start, lambda: before(self.script))
        self.assertIsNotNone(self.script.wait(timeout=20))

    @unittest.skipUnless(os.name == "nt", "needs Windows")
    def test_on_a_windows_host(self):
        self.windows_job()

    @unittest.skipUnless(os.name == "nt", "needs Windows")
    def test_on_a_windows_host_whose_job_script_has_ended(self):
        """What is left when an earlier attempt ended the task and no more."""
        def end(script):
            script.kill()
            script.wait(timeout=20)
        self.windows_job(end)


class FakeProc:
    def __init__(self, runs: int):
        self.left = runs

    def poll(self):
        self.left -= 1
        return 0 if self.left <= 0 else None


class ParallelTest(unittest.TestCase):
    def lanes(self, sizes: dict[str, float], cap: parallel.Capacity):
        models = [{"name": n, "size": 0} for n in sizes]
        lanes = parallel.plan_order(models, sizes, cap, log=lambda s: None)
        for lane in lanes:
            lane.jobs = 4
        return lanes

    def schedule(self, sizes, cap, runs=3):
        peak = {"gb": 0.0, "lanes": 0, "cores": 0}
        order = []

        def spawn(cmd, **kw):
            order.append(cmd[0])
            peak["gb"] = max(peak["gb"], cap.used_gb)
            peak["lanes"] = max(peak["lanes"], len(cap.running))
            peak["cores"] = max(peak["cores"], cap.used_cores)
            return FakeProc(runs)

        with tempfile.TemporaryDirectory() as d:
            codes = parallel.run_lanes(self.lanes(sizes, cap), cap,
                                       lambda lane, n: [lane.model], Path(d), poll=0,
                                       log=lambda s: None, spawn=spawn)
        return codes, peak, order

    def test_lanes_fill_the_memory_largest_first(self):
        cap = parallel.Capacity(memory_gb=90, cores=48, max_lanes=48)
        sizes = {"big": 65, "mid": 20, "s1": 4, "s2": 4, "s3": 4, "s4": 4}
        codes, peak, order = self.schedule(sizes, cap)
        self.assertEqual(set(codes.values()), {0})
        self.assertEqual(order[0], "big")
        self.assertLessEqual(peak["gb"], 90)
        self.assertGreaterEqual(peak["lanes"], 3)  # small models ran beside the big one

    def test_cores_limit_the_lanes(self):
        cap = parallel.Capacity(memory_gb=1000, cores=10, max_lanes=100)
        _, peak, _ = self.schedule({f"m{i}": 2 for i in range(8)}, cap)
        self.assertEqual(peak["lanes"], 2)  # 4 jobs each, 10 cores
        self.assertLessEqual(peak["cores"], 10)

    def test_a_model_larger_than_the_memory_is_left_out(self):
        cap = parallel.Capacity(memory_gb=90, cores=48, max_lanes=48)
        lanes = self.lanes({"huge": 120, "ok": 10}, cap)
        self.assertEqual([x.model for x in lanes], ["ok"])

    def test_a_model_spilling_into_ram_runs_alone(self):
        cap = parallel.Capacity(memory_gb=22, cores=12, max_lanes=12, max_model_gb=52)
        sizes = {"moe25": 25.0, "small": 8.0, "huge": 60.0}
        lanes = self.lanes(sizes, cap)
        self.assertEqual([x.model for x in lanes], ["moe25", "small"])
        codes, peak, order = self.schedule(sizes, cap)
        self.assertEqual(codes, {"moe25": 0, "small": 0})
        self.assertEqual(order, ["moe25", "small"])
        self.assertEqual(peak["lanes"], 1)  # small does not run beside the spilling model

    def test_stop_file_keeps_lanes_from_starting(self):
        cap = parallel.Capacity(memory_gb=10, cores=48, max_lanes=48)
        with tempfile.TemporaryDirectory() as d:
            stop = Path(d) / "STOP"
            stop.touch()
            codes = parallel.run_lanes(self.lanes({"a": 4, "b": 4}, cap), cap,
                                       lambda lane, n: [lane.model], Path(d), stop_file=stop,
                                       poll=0, log=lambda s: None,
                                       spawn=lambda *a, **k: FakeProc(1))
        self.assertEqual(codes, {"a": -1, "b": -1})


if __name__ == "__main__":
    unittest.main()


class DoneMarkerTest(HostTestCase):
    """Stand-ins for runs already done (grid.done_markers): a job skips them, and they
    never come back as results."""

    MARKER = ('{"%s": true, "example": "x", "model": "m", "variant": "no-think", '
              '"llm_calls": 1}' % hosts.DONE_MARKER)

    def local_host(self):
        cfg = self.tmp / "local.toml"
        cfg.write_text(f'[hosts.here]\nbackend = "local"\n[hosts.here.local]\n'
                       f'work_dir = "{(self.tmp / "work").as_posix()}"\n')
        return hosts.load_hosts(cfg)["here"]

    def test_a_local_job_finds_them_and_skips_those_runs(self):
        from omega_transform.bench import finished_runs
        h = self.local_host()
        with mock.patch.object(hosts.subprocess, "Popen") as popen:
            hosts.start_job(h, "j1", ["m"], ["examples/x"], [], log=lambda s: None,
                            done={"r-m-x.json": self.MARKER})
        popen.assert_called_once()
        results = Path(h.out_dir("j1")) / "results"
        self.assertEqual(finished_runs(results), {("x", "m", "no-think")})
        # a real result of the job comes back, the stand-in does not
        (results / "new.json").write_text('{"schema": 6, "example": "y", "model": "m"}')
        dest, keep = self.tmp / "dest", self.tmp / "keep"
        self.assertEqual(hosts.sync(h, "j1", dest, keep, log=lambda s: None), ["new.json"])
        self.assertFalse((dest / "r-m-x.json").exists())

    @unittest.skipIf(os.name == "nt", "the script is for POSIX hosts; Windows' bash "
                     "may not take Windows paths")
    def test_a_remote_job_script_writes_them_first(self):
        scripts = []
        with mock.patch.object(hosts, "run", lambda host, script, **k: scripts.append(script)
                               or subprocess.CompletedProcess([], 0, "", "")):
            hosts.start_job(hosts.load_host("lab"), "j1", ["m"], ["examples/x"], [],
                            log=lambda s: None, done={"r-m-x.json": self.MARKER})
        script = scripts[0]
        self.assertLess(script.index("/results/r-m-x.json"), script.index("remote-bench.sh"))
        # the part before the job starts, run here with the output folder moved to tmp
        out = hosts.load_host("lab").out_dir("j1")
        head = script[:script.index("\ncd ")].replace(out, (self.tmp / "out").as_posix())
        subprocess.run(["bash", "-c", head], check=True)
        self.assertEqual((self.tmp / "out" / "results" / "r-m-x.json").read_text().strip(),
                         self.MARKER)

    def test_odd_file_names_are_refused(self):
        with self.assertRaises(hosts.HostError):
            hosts.start_job(hosts.load_host("lab"), "j1", ["m"], ["examples/x"], [],
                            log=lambda s: None, done={"../x.json; rm -rf /": "{}"})
