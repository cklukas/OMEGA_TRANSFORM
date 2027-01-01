# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""Connects model hosts with the C++ test host (testhost), from the machine that runs the
grid or the benchmark.

A ``Link`` keeps one program running on a host and exchanges JSON lines with it, over ssh
or, for this machine, directly; it starts the program again when the connection is lost.
``TestServer`` is the link to ``omega test-host serve`` on the test host, ``Bridge`` adds a
link to ``omega test-host relay`` for every running job. Requests survive any of these
connections: an unanswered one is simply sent again.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import threading
import time
from pathlib import Path

from . import hosts as H
from .loadcheck import Limits
from .testhost import Lines, TestHostError, machine_key, read_lines

SILENT_S = 90.0         # no line for this long: the connection is dead (both ends beat)
RETRY_S = (2.0, 60.0)   # pause before a program is started again: first, and at most
CHECK_S = 180.0         # the time a test host gets to copy the code, start and answer


def command(host: H.Host, args: list[str]) -> tuple[list[str], dict]:
    """(command line, options for Popen) that run ``omega ARGS`` in the host's copy of the
    code, with the PATH and environment its settings ask for. To a Colab host only through
    the connection the dispatcher holds open: a new one could start a new, billed runtime."""
    prepend = [str(x) for x in host.options.get("path_prepend") or []]
    env = {str(k): str(v) for k, v in (host.options.get("env") or {}).items()}
    if host.backend == "local":  # without a shell: Windows has no bash
        path = os.pathsep.join([*prepend, os.environ.get("PATH", "")])
        return [host.python, "-u", "-m", "omega_transform", *args], \
            {"cwd": host.code_dir, "env": {**os.environ, **env, "PATH": path}}
    if host.windows:
        sets = "".join(f'set "{k}={v}" && ' for k, v in env.items())
        if prepend:
            sets += f'set "PATH={";".join(prepend)};%PATH%" && '
        quoted = " ".join(f'"{a}"' if " " in a else a for a in args)
        return H.ssh_base(host) + [f'cd /d "{host.code_dir}" && {sets}{host.python} -u -m '
                                   f"omega_transform {quoted}"], {}
    words = [shlex.quote(f"{k}={v}") for k, v in env.items()]
    if prepend:
        words.append('PATH=' + ":".join(map(shlex.quote, prepend)) + ':"$PATH"')
    line = (f"cd {shlex.quote(host.code_dir)} && exec env {' '.join(words)} {host.python} -u -m "
            f"omega_transform {' '.join(map(shlex.quote, args))}")
    return H.ssh_base(host, shared_only=True) + [line], {}


class Link:
    """A program on a host, kept running until ``close``. ``on_message`` gets what it
    prints; ``prepare`` runs before each start (and may raise); ``on_start`` after it."""

    def __init__(self, name: str, start, on_message, prepare=None, on_start=None,
                 log=lambda line: None, retry=RETRY_S, silent=SILENT_S):
        self.name, self.start_program, self.on_message = name, start, on_message
        self.prepare, self.on_start, self.log = prepare, on_start, log
        self.retry, self.silent = retry, silent
        self.proc: subprocess.Popen | None = None
        self.out: Lines | None = None
        self.last = 0.0
        self.error = ""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"link-{name}")

    def open(self) -> "Link":
        self._thread.start()
        return self

    def send(self, obj: dict) -> bool:
        out = self.out
        return out is not None and out.send(obj)

    def _run(self) -> None:
        pause = self.retry[0]
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                if self.prepare is not None:
                    self.prepare()
                self._session()
            except (H.HostError, TestHostError, OSError, subprocess.SubprocessError) as e:
                self.error = str(e)[:300]
            self.out = None
            if time.monotonic() - t0 > 120:
                pause = self.retry[0]  # it did run for a while: no reason to hold back
            self._stop.wait(pause)
            pause = min(self.retry[1], pause * 2)

    def _session(self) -> None:
        self.last = time.monotonic()
        with self.start_program() as proc:
            self.proc = proc
            self.out = Lines(proc.stdin)
            tail: list[bytes] = []
            threading.Thread(target=lambda: tail.extend(proc.stderr.readlines()[-20:]),
                             daemon=True).start()
            threading.Thread(target=self._watch, args=(proc,), daemon=True).start()
            try:
                if self.on_start is not None:
                    self.on_start()
                for msg in read_lines(proc.stdout):
                    self.last = time.monotonic()
                    self.on_message(msg)
            finally:
                self._end(proc)
            time.sleep(0.1)
            text = b"".join(tail).decode(errors="replace").strip()
            self.error = text[-300:] or f"the connection ended (exit {proc.returncode})"

    def _watch(self, proc) -> None:
        while proc.poll() is None:
            if self._stop.is_set() or time.monotonic() - self.last > self.silent:
                self._end(proc)
                return
            time.sleep(0.5)

    @staticmethod
    def _end(proc) -> None:
        """Close its input, which ends the program on the other side; then the connection."""
        try:
            proc.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()

    def close(self, wait: float = 5.0) -> None:
        self._stop.set()
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(wait)


def program(host: H.Host, args: list[str]):
    """A function that starts ``omega ARGS`` on the host with pipes to it."""
    def start() -> subprocess.Popen:
        cmd, options = command(host, args)
        return subprocess.Popen(cmd, **options, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE)
    return start


def copied_commit(host: H.Host) -> str:
    """The commit of the host's copy of the code, empty when there is none."""
    path = host.path("code", "COMMIT")
    try:
        if host.backend == "local":
            return Path(path).read_text(encoding="utf-8").strip()
        if host.windows:
            return H.text(H.run(host, f"Get-Content -ErrorAction SilentlyContinue '{path}'",
                                check=False, timeout=60))
        return H.text(H.run(host, f"cat {shlex.quote(path)} 2>/dev/null", check=False,
                            timeout=60))
    except OSError:
        return ""


def committed(repo: Path) -> str:
    """The commit another machine would test with."""
    try:
        return H.archive(repo)[0]
    except (OSError, subprocess.CalledProcessError) as e:
        raise H.HostError(f"{repo} is no git checkout: another machine gets the committed code, "
                          "so it needs one") from e


def serve_args(limits: Limits) -> list[str]:
    return ["test-host", "serve", "--max-busy", f"{limits.max_busy:g}", "--wait-minutes",
            f"{limits.wait_minutes:g}", "--repeats", str(limits.repeats)]


class TestServer:
    """The connection to the test host. ``submit`` queues a test; its answer goes to the
    callback, after however many reconnections it takes."""
    __test__ = False

    def __init__(self, host: H.Host, repo: Path, commit: str, limits: Limits,
                 log=lambda line: None, expect: str = "", start=None, upload=None):
        """``expect``: the machine (testhost.machine_key) it must be: results of another
        one would not compare."""
        self.host, self.repo, self.commit, self.log, self.expect = host, repo, commit, log, expect
        self.upload = upload or self._upload
        self.machine: dict | None = None
        self.down_since: float | None = time.time()
        self.problem = ""
        self.queue = 0
        self._lock = threading.Lock()
        self._pending: dict[str, tuple[dict, object]] = {}
        self._ready = threading.Event()  # said hello, or said why it cannot test
        self.link = Link(f"test host {host.name}", start or program(host, serve_args(limits)),
                         self._message, prepare=self._prepare, log=log)

    def open(self) -> "TestServer":
        self.link.open()
        return self

    def _upload(self) -> None:
        if copied_commit(self.host) != self.commit:
            H.upload_code(self.host, self.repo, self.commit, log=self.log)

    def _prepare(self) -> None:
        self._down()
        self.upload()

    def _down(self) -> None:
        if self.down_since is None:
            self.down_since = time.time()
            self.log(f"C++ test host {self.host.name}: connection lost; its tests wait")

    @property
    def up(self) -> bool:
        return self.down_since is None and self.link.out is not None

    def why_down(self) -> str:
        return self.problem or self.link.error or "connecting"

    def _message(self, msg: dict) -> None:
        if isinstance(msg.get("hello"), dict):
            self._hello(msg["hello"])
        elif "beat" in msg:
            self.queue = int(msg.get("queue") or 0)
        elif isinstance(msg.get("result"), dict):
            with self._lock:
                _, callback = self._pending.pop(msg.get("id"), (None, None))
            if callback is not None:
                callback(msg["result"])

    def _hello(self, hello: dict) -> None:
        machine = {"host": self.host.label, **(hello.get("machine") or {})}
        before, self.problem = self.problem, str(hello.get("problem") or "")
        if not self.problem and self.expect and machine_key(machine) != self.expect:
            self.problem = (f"is now {machine_key(machine)}, but this grid's programs are tested "
                            f"on {self.expect}")
        if self.problem:
            if self.problem != before:  # it is asked again and again until that is fixed
                self.log(f"C++ test host {self.host.name}: {self.problem}")
            self._ready.set()
            return
        self.machine = machine
        with self._lock:
            waiting = [(i, t) for i, (t, _) in self._pending.items()]
            self.down_since = None
        self.log(f"C++ test host {self.host.name} is ready: {machine_key(machine)}")
        self._ready.set()
        for rid, test in waiting:
            self.link.send({"id": rid, "test": test})

    def wait_ready(self, seconds: float = CHECK_S) -> dict:
        """The test machine, once it is connected; raises when it cannot test."""
        if not self._ready.wait(seconds) or self.machine is None:
            raise TestHostError(f"{self.host.name} cannot test C and C++ programs: "
                                f"{self.why_down()}")
        return self.machine

    def submit(self, rid: str, test: dict, callback) -> None:
        with self._lock:
            known = rid in self._pending
            self._pending[rid] = (test, callback)
            up = self.down_since is None
        if up and not known:
            self.link.send({"id": rid, "test": test})

    def forget(self, prefix: str) -> None:
        with self._lock:
            for rid in [r for r in self._pending if r.startswith(prefix)]:
                del self._pending[rid]

    def waiting(self) -> int:
        with self._lock:
            return len(self._pending)

    def close(self) -> None:
        self.link.close()


class Direct:
    """A test host for one process (``omega bench --cpp-test-host NAME``), without a grid."""

    def __init__(self, server: TestServer, give_up_minutes: float = 60.0):
        self.server, self.give_up, self._n = server, give_up_minutes * 60, 0
        self._lock = threading.Lock()

    def machine(self) -> dict:
        return self.server.wait_ready()

    def request(self, test: dict) -> dict:
        with self._lock:
            self._n += 1
            rid = f"direct/{self._n}"
        got: list[dict] = []
        done = threading.Event()
        self.server.submit(rid, test, lambda r: (got.append(r), done.set()))
        while not done.wait(1.0):
            down = self.server.down_since
            if down is not None and time.time() - down > self.give_up:
                self.server.forget(rid)
                raise TestHostError(f"no answer from {self.server.host.name} for "
                                    f"{(time.time() - down) / 60:.0f} min: {self.server.why_down()}")
        return got[0]


class _Relay:
    """The link to one job's spool."""

    def __init__(self, bridge: "Bridge", job: str, host: H.Host, start):
        self.bridge, self.job = bridge, job
        self.answers: dict[str, dict] = {}  # kept until the job no longer asks for them
        self.link = Link(f"{host.name} job {job}", start, self._message, log=bridge.log)

    def _message(self, msg: dict) -> None:
        rid, test = msg.get("id"), msg.get("test")
        if isinstance(test, dict) and isinstance(rid, str):
            if rid in self.answers:
                self.link.send({"id": rid, "result": self.answers[rid]})
            elif test.get("problem") not in self.bridge.problems:
                self._answer(rid, {"error": f"{test.get('problem')!r} is not part of this grid"})
            else:
                self.bridge.server.submit(f"{self.job}/{rid}", test,
                                          lambda r: self._answer(rid, r))
        elif "beat" in msg and self.bridge.server.up:
            self.link.send({"machine": self.bridge.server.machine})
            self.link.send({"alive": 1})

    def _answer(self, rid: str, result: dict) -> None:
        if len(self.answers) > 200:  # old ones have long been read
            for old in list(self.answers)[:100]:
                del self.answers[old]
        self.answers[rid] = result
        self.link.send({"id": rid, "result": result})


class Bridge:
    """Connects the running jobs of a grid with its test host (held by ``grid run``)."""

    def __init__(self, server: TestServer, problems: list[str], log=lambda line: None):
        self.server, self.problems, self.log = server, set(problems), log
        self.relays: dict[str, _Relay] = {}

    def open(self) -> "Bridge":
        self.server.open()
        return self

    @property
    def up(self) -> bool:
        return self.server.up

    def down_minutes(self) -> float:
        since = self.server.down_since
        return 0.0 if since is None else (time.time() - since) / 60

    def serve_jobs(self, jobs: dict[str, H.Host]) -> None:
        """One relay per running job; the relays of ended jobs are closed."""
        for job in [j for j in self.relays if j not in jobs]:
            self.relays.pop(job).link.close(wait=0)
            self.server.forget(f"{job}/")
        for job, host in jobs.items():
            if job not in self.relays:
                args = ["test-host", "relay", "--spool", spool_dir(host, job)]
                r = self.relays[job] = _Relay(self, job, host, program(host, args))
                r.link.open()

    def close(self) -> None:
        for r in self.relays.values():
            r.link.close()
        self.server.close()


def spool_dir(host: H.Host, job: str) -> str:
    """Where a job leaves its test requests, for commands that run in the host's copy of the
    code: a work directory relative to the home folder is another one seen from there."""
    path = host.path("out", job, "tests")
    if host.backend == "local":
        return str(Path(path).absolute())
    return path if host.windows or path.startswith("/") else f"../out/{job}/tests"
