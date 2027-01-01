# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""``omega configure`` and the [benchmark] table it writes."""
import os
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from omega_transform import configure as C, hosts as H
from omega_transform.benchconfig import (BenchmarkConfig, load_benchmark, parse_benchmark,
                                         test_host as pick_test_host)

OLD = """# my machines
[rented]
reserve = 0   # keep

[hosts.lab]
label = "Lab server"
backend = "ssh"
[hosts.lab.ssh]
ssh_target = "me@lab"

# the big one
[hosts.gpu]
backend = "colab"
cost_per_hour = 10
"""


class BenchmarkTableTest(unittest.TestCase):
    def test_defaults_without_a_file(self):
        cfg = load_benchmark(Path("/nonexistent/omega.toml"))
        self.assertEqual((cfg.cpp_test_host, cfg.answers, cfg.models), ("here", 100, []))

    def test_mistakes_are_named(self):
        for raw, text in (({"cpp_tst_host": "x"}, "unknown keys: cpp_tst_host"),
                          ({"answers": "many"}, "answers must be a number"),
                          ({"answers": 0}, "answers must be at least 1"),
                          ({"models": "one"}, "models must be a list"),
                          ({"cpp_test_host": ""}, "must be a name")):
            with self.subTest(raw=raw), self.assertRaisesRegex(H.HostError, text):
                parse_benchmark(raw, "file")

    def test_test_host(self):
        lab = H.Host("lab", "Lab", "ssh", options={"ssh_target": "lab", "work_dir": "/w"})
        rented = H.Host("gpu", "GPU", "colab", cost_per_hour=1)
        mine = H.Host("desk", "Desk", "local", options={"work_dir": "/d"})
        hosts = {"lab": lab, "gpu": rented, "desk": mine}
        # its own folder: a job's copy of the code may be replaced at any time
        self.assertEqual(pick_test_host("lab", hosts).code_dir, "/w/cpp-tests/code")
        self.assertEqual(pick_test_host("here", hosts).label, "Desk")
        self.assertEqual(pick_test_host("here", {}).backend, "local")
        with self.assertRaisesRegex(H.HostError, "rented"):
            pick_test_host("gpu", hosts)
        with self.assertRaisesRegex(H.HostError, "possible: here, desk, gpu, lab, each"):
            pick_test_host("lob", hosts)
        with self.assertRaisesRegex(H.HostError, "means this one"):
            pick_test_host("here", {"here": lab})


class FileTest(unittest.TestCase):
    def table(self, **kw):
        return C.benchmark_table(BenchmarkConfig(**kw), [C.Choice("lab")], [
            C.Choice("here", "this machine"), C.Choice("lab", "", False)],
            [C.Choice("examples/a", "Python: a \"quoted\" one"), C.Choice("examples/b", "", False)],
            [C.Choice("m:1", "1.0 GB"), C.Choice("m:2", "", False)])

    def test_alternatives_stay_as_comments(self):
        text = self.table(cpp_repeats=5)
        raw = tomllib.loads(text)["benchmark"]
        self.assertEqual(raw, {"cpp_test_host": "here", "cpp_repeats": 5, "answers": 100,
                               "patience": 15, "hosts": ["lab"], "problems": ["examples/a"],
                               "models": ["m:1"]})
        for line in ('# cpp_test_host = "lab"', '    # "examples/b",', '    # "m:2",',
                     "# cpp_max_busy = 25"):
            self.assertIn(line, text)

    def test_the_rest_of_the_file_is_untouched(self):
        once = C.replace_table(OLD, "benchmark", self.table())
        self.assertTrue(once.startswith(OLD))
        C.checked(once)
        # again, now with the table in the middle of the file
        middle = self.table() + "\n" + OLD
        again = C.replace_table(middle, "benchmark", self.table(answers=50))
        self.assertTrue(again.endswith(OLD))
        self.assertEqual(again.count("[benchmark]"), 1)
        self.assertEqual(tomllib.loads(again)["benchmark"]["answers"], 50)

    def test_nothing_invalid_is_written(self):
        with self.assertRaises(H.HostError):
            C.checked('[benchmark]\ncpp_test_host = "nowhere"\n')
        with self.assertRaises(H.HostError):
            C.checked("[benchmark\n")

    def test_the_old_file_is_kept(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "sub" / "config.toml"
            self.assertIsNone(C.write("a = 1\n", p))
            if os.name != "nt":
                p.chmod(0o600)
            backup = C.write("a = 2\n", p)
            self.assertEqual((p.read_text(), backup.read_text()), ("a = 2\n", "a = 1\n"))
            if os.name != "nt":
                self.assertEqual({q.stat().st_mode & 0o777 for q in (p, backup)}, {0o600})


class FindTest(unittest.TestCase):
    def test_ssh_hosts_leave_out_patterns_and_git_servers(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config"
            p.write_text("Host *\n  User me\nHost lab pc-?\n  HostName 10.0.0.2\n"
                         "Host code\n  HostName github.com\nHost git\n  User=git\n"
                         "# Host old\nMatch host x\n  User y\nHost pc\n")
            self.assertEqual(C.ssh_hosts(p), ["lab", "pc"])
        self.assertEqual(C.ssh_hosts(Path("/nonexistent")), [])

    def test_models_to_start_with(self):
        here, lab = {"small": 2.0}, {"lab": {"big": 40.0, "small": 2.0}}

        def on(chosen, may_pull):
            return [c.name for c in C.find_models(chosen, ["listed"], here, lab, may_pull) if c.on]
        self.assertEqual(on([], False), ["small", "big"])
        self.assertEqual(on([], True), ["small", "big", "listed"])
        self.assertEqual(on(["mine"], True), ["mine"])  # a choice made before stays
        notes = {c.name: c.note for c in C.find_models(["mine"], [], here, lab, False)}
        self.assertEqual(notes, {"mine": "not installed yet", "big": "40.0 GB, installed on lab",
                                 "small": "2.0 GB, installed on this machine, lab"})

    def test_look_at_a_new_host(self):
        def answer(out, err=b"", code=0):
            return lambda *a, **k: subprocess.CompletedProcess([], code, out, err)
        info = C.look_at("lab", run=answer(b"os=Linux\npython=python3.12\ncpu=Some CPU\n"
                                           b"cores=8\nhas=clang++\n"))
        self.assertEqual((info["backend"], info["python"], info["has"]),
                         ("ssh", "python3.12", ["clang++"]))
        info = C.look_at("pc", run=answer(b"", b"'bash' is not recognized", 1))
        self.assertEqual(info["backend"], "windows")
        with self.assertRaisesRegex(H.HostError, "cannot be reached"):
            C.look_at("off", run=answer(b"", b"bash: connection refused", 255))

    def test_host_names(self):
        self.assertEqual(C.host_name("me@lab.example.org", {}), "lab-example-org")
        self.assertEqual(C.host_name("here", {"here-host"}), "here-host-2")

    def test_numbers(self):
        self.assertEqual(C.numbers("2 5-7, 2", 9), [2, 5, 6, 7])
        for bad in ("0", "10", "7-5", "x", ""):
            self.assertIsNone(C.numbers(bad, 9))


class DialogTest(unittest.TestCase):
    def run_it(self, answers, old="", ssh=(), look=None, busy=0.0, check=None):
        said, answers = [], list(answers)

        def ask(prompt):
            said.append(prompt)
            if not answers:
                raise EOFError
            return answers.pop(0)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.toml"
            p.write_text(old)
            found = C.Found(load_benchmark(p), H.load_hosts(p),
                            [C.Choice("examples/a"), C.Choice("examples/toy", "", False)],
                            [C.Choice("m:1"), C.Choice("m:2", "", False)], list(ssh))
        text = C.configure(C.Dialog(ask if answers else None, said.append), found, old,
                           look=look, check=check, sample=lambda: busy)
        return text, tomllib.loads(text), "\n".join(said)

    def test_enter_everywhere_is_a_working_setup(self):
        _, raw, _ = self.run_it([])
        self.assertEqual(raw["benchmark"]["cpp_test_host"], "here")
        self.assertEqual(raw["benchmark"]["problems"], ["examples/a"])
        self.assertEqual(raw["hosts"]["here"]["backend"], "local")  # this machine runs models

    def test_answers(self):
        look = mock.Mock(return_value={"backend": "ssh", "cpu": "Some CPU", "cores": "8",
                                       "python": "python3.12", "has": ["clang++"]})
        text, raw, said = self.run_it(
            ["n",          # no models on this machine
             "2", "",      # add the second ssh host
             "2",          # ... and test there
             "2", "",      # problems: toy too
             "1-2", "",    # models: the other one
             "50", "x", "5"], ssh=["nas", "lab"], look=look)
        look.assert_called_once_with("lab")  # only the picked host is contacted
        b = raw["benchmark"]
        self.assertEqual(raw["hosts"]["lab"], {
            "label": "Some CPU, 8 cores", "backend": "ssh",
            "ssh": {"ssh_target": "lab", "python": "python3.12"}})
        self.assertEqual((b["cpp_test_host"], b["hosts"], b["problems"], b["models"],
                          b["answers"], b["patience"]),
                         ("lab", ["lab"], ["examples/a", "examples/toy"], ["m:2"], 50, 5))
        self.assertIn("not found there: ollama", said)
        self.assertIn('# cpp_test_host = "here"', text)

    def test_an_existing_setup_is_kept(self):
        old = OLD + '\n[benchmark]\ncpp_test_host = "lab"\nhosts = ["lab"]\nanswers = 30\n'
        text, raw, _ = self.run_it([], old)
        self.assertEqual((raw["benchmark"]["cpp_test_host"], raw["benchmark"]["answers"],
                          raw["benchmark"]["hosts"]), ("lab", 30, ["lab"]))
        self.assertIn('    # "gpu",', text)
        self.assertIn("# the big one\n[hosts.gpu]", text)
        self.assertNotIn('cpp_test_host = "gpu"', text)  # a rented host cannot be one

    def test_a_busy_machine_is_pointed_out(self):
        _, _, said = self.run_it([""], OLD, busy=0.8)
        self.assertIn("This machine is busy", said)
        self.assertIn("80% of its CPU in use now", said)

    def test_enter_alone_gets_past_busy_machines(self):
        for old, want in (("", ["here"]), (OLD, None)):
            with self.subTest(old=bool(old)):
                checked = []
                self.run_it([""] * 30, old, check=lambda n: checked.append(n) or False)
                self.assertEqual(len(checked), len(set(checked)))  # each candidate once
                if want:
                    self.assertEqual(checked, want)

    def test_a_host_that_fails_the_check_is_not_taken_silently(self):
        check = mock.Mock(side_effect=lambda name: name == "here")
        _, raw, _ = self.run_it(["", "2", "y", "n", "1", "y"], OLD, check=check)
        self.assertEqual([c.args[0] for c in check.call_args_list], ["lab", "here"])
        self.assertEqual(raw["benchmark"]["cpp_test_host"], "here")


if __name__ == "__main__":
    unittest.main()
