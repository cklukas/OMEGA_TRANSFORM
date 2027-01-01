# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""One machine that tests the C and C++ programs of every model.

The score of a C or C++ program is its speed, so it depends on the CPU, and so does the
gain over the starting program (wider vector units and more cores reward the same idea
more). Models may run on any machine; their programs compare only when the same machine
times them all. That machine is the **C++ test host** (``cpp_test_host``, benchconfig):
by default the one where the grid or the benchmark is started, or any host the user names.

On the test host, ``Tester`` compiles and times one program at a time (a lock holds for the
whole machine), waits for a quiet moment first, and repeats a test that other programs
disturbed (``loadcheck``). Around it:

- ``serve`` (``omega test-host serve``) offers it over standard input and output as lines
  of JSON, so an ssh connection is all it needs: no port, no service to install.
- ``relay`` (``omega test-host relay``) runs on a model host beside a grid job and passes
  requests on from a folder (the spool): the job knows nothing about connections, and
  survives their loss.
- ``Remote`` is what the engine gets in place of its own evaluator.

The machine that runs the grid connects the two (``testbridge``), because model hosts and
test host often cannot reach each other. Only the problem's name and the program travel:
the test host evaluates with its own copy of the problem, and refuses another version.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import asdict, fields
from pathlib import Path

from .config import ProblemConfig, load_config
from .evaluator import EvalResult, Evaluator, sandbox_available, sandbox_problem
from .loadcheck import Gate, Limits, Window

ROOT = Path(__file__).resolve().parent.parent
#: In a problem's texts: replaced by the CPU of the machine that tests the programs.
PLACEHOLDER = "{test_machine}"
BEAT_S = 10.0       # both programs say at least this often that they are alive
MAX_CODE = 2_000_000


class TestHostError(Exception):
    """No test result: the test host's (or its connection's) fault, never the program's.
    The text starts with "C++ test host", which marks a run as one to repeat (bench)."""
    __test__ = False  # not a test class, whatever pytest thinks

    def __init__(self, text: str):
        super().__init__(text if text.startswith("C++ test host") else f"C++ test host: {text}")


def timed(cfg: ProblemConfig) -> bool:
    """Whether a problem's programs belong on the test host: compiled ones, whose score
    is their speed on a CPU."""
    return cfg.lang_tag in ("c", "cpp")


def problem_digest(problem_dir: Path) -> str:
    """Identifies a problem's files, whatever line ends a checkout gave them."""
    h = hashlib.sha256()
    for p in sorted(Path(problem_dir).iterdir()):
        if p.is_file() and not p.name.startswith("."):
            h.update(p.name.encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- the machine

def _first_line(cmd: list[str]) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=15,
                             env={**os.environ, "LC_ALL": "C"}).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return out.strip().splitlines()[0].strip() if out.strip() else ""


def linux_cpu(cpuinfo: str, lscpu: str) -> str:
    """The CPU's name from /proc/cpuinfo or, where that has none (ARM), from lscpu."""
    for text, key in ((cpuinfo, "model name"), (lscpu, "Model name")):
        names = [line.split(":", 1)[1].strip() for line in text.splitlines()
                 if line.split(":", 1)[0].strip() == key and ":" in line]
        names = [n for n in dict.fromkeys(names) if n and n != "-"]
        if names:
            return " + ".join(names)
    return ""


def cpu_name() -> str:
    if sys.platform == "win32":
        from .bench import _windows_machine_info
        return _windows_machine_info()["cpu"]
    if sys.platform == "darwin":
        return _first_line(["sysctl", "-n", "machdep.cpu.brand_string"])
    try:
        info = Path("/proc/cpuinfo").read_text(errors="replace")
    except OSError:
        info = ""
    try:
        lscpu = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=15,
                               env={**os.environ, "LC_ALL": "C"}).stdout
    except (OSError, subprocess.TimeoutExpired):
        lscpu = ""
    return linux_cpu(info, lscpu) or platform.processor() or platform.machine()


def simd() -> str:
    """The vector instructions a program may use here, and the header that offers them."""
    arch = platform.machine().lower()
    if arch in ("arm64", "aarch64"):
        return "ARM NEON via <arm_neon.h>"
    if arch not in ("x86_64", "amd64"):
        return ""
    flags: set[str] = set()
    if sys.platform == "win32":
        import ctypes
        present = ctypes.windll.kernel32.IsProcessorFeaturePresent
        flags = {name for name, n in (("avx2", 40), ("avx512f", 41)) if present(n)}
    elif sys.platform == "darwin":
        for key in ("machdep.cpu.features", "machdep.cpu.leaf7_features"):
            flags |= set(_first_line(["sysctl", "-n", key]).lower().split())
    else:
        with contextlib.suppress(OSError):
            m = re.search(r"^flags\s*:(.*)$", Path("/proc/cpuinfo").read_text(errors="replace"),
                          re.M)
            flags = set(m.group(1).split()) if m else set()
    names = [name for flag, name in (("avx2", "AVX2"), ("fma", "FMA"), ("avx512f", "AVX-512"))
             if flag in flags]
    return f"{', '.join(names) or 'SSE2'} via <immintrin.h>"


_machine: list[dict] = []


def this_machine() -> dict:
    """What matters for timings here: {cpu, cores, arch, simd}."""
    if not _machine:
        from .parallel import cpu_cores
        _machine.append({"cpu": cpu_name(), "cores": cpu_cores(),
                         "arch": platform.machine(), "simd": simd()})
    return dict(_machine[0])


def machine_key(m: dict | None) -> str:
    """Results compare when their programs were tested on machines with the same key."""
    return f"{m.get('cpu', '?')} / {m.get('cores', '?')}" if m else ""


def describe(m: dict) -> str:
    """The test machine in a few words, for a prompt."""
    parts = [m.get("cpu") or m.get("arch") or "unknown CPU", f"{m.get('cores', '?')} cores"]
    if m.get("simd"):
        parts.append(m["simd"])
    return ", ".join(parts)


def with_machine(text: str, machine: dict | None) -> str:
    """A problem's text with the test machine filled in; without one (the documentation),
    the parentheses that would name it are left out."""
    if PLACEHOLDER not in text:
        return text
    if machine is None:
        return re.sub(r"\s*\(" + re.escape(PLACEHOLDER) + r"\)", "", text).replace(
            PLACEHOLDER, "the test machine")
    return text.replace(PLACEHOLDER, describe(machine))


# ---------------------------------------------------------------- testing, on the test host

@contextlib.contextmanager
def machine_lock(path: Path | None = None):
    """Held by one tester on this machine at a time, whichever program it belongs to. The
    operating system releases it when its holder ends, however that ends."""
    from .hosts import state_dir
    path = path or state_dir().parent / "cpp-test.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as f:
        if os.name == "nt":
            import msvcrt
            while True:
                try:
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.2)
            try:
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)
            yield


class Tester:
    """Evaluates one program at a time, in quiet moments of this machine."""
    __test__ = False

    def __init__(self, limits: Limits | None = None, gate: Gate | None = None,
                 lock=machine_lock):
        self.limits = limits or Limits()
        self.gate = gate or Gate(self.limits)
        self.lock = lock

    def evaluate(self, evaluator, code: str, job_id: str, quiet=None) -> EvalResult:
        """``quiet``: a lock that keeps a model of this very process from answering; taken
        only when the machine is busy, since the model may be what keeps it busy."""
        t0 = time.monotonic()
        with self.lock():
            res, tests, disturbed = self._evaluate(evaluator, code, job_id, quiet)
        res.waited = max(0.0, time.monotonic() - t0 - res.seconds)
        res.tests = {"repeats": tests, "disturbed": disturbed}
        return res

    def _evaluate(self, evaluator, code, job_id, quiet) -> tuple[EvalResult, int, bool]:
        done: list[EvalResult] = []
        for k in range(max(1, self.limits.repeats)):
            held = quiet is not None and not self.gate.quiet_now()
            if held:
                quiet.acquire()
            try:
                self.gate.wait()
                window = Window()
                res = evaluator.evaluate(code, job_id if k == 0 else f"{job_id}-r{k}")
            finally:
                if held:
                    quiet.release()
            if res.status == "timeout":  # the program's fault only on a quiet machine
                disturbed = not self.gate.quiet_now()
            elif res.status != "ok" or res.score is None:
                return res, k + 1, False
            else:
                others = window.others(sum(u.get("cpu_seconds") or 0 for u in res.usage.values()))
                disturbed = others is not None and others > self.limits.share
            if not disturbed:
                return res, k + 1, False  # one undisturbed test counts alone
            done.append(res)
        ok = sorted((r for r in done if r.status == "ok"), key=lambda r: r.score)
        return (ok[len(ok) // 2] if ok else done[-1]), len(done), True


# ---------------------------------------------------------------- what the engine gets

class Local:
    """The test host is this machine: an Evaluator behind a Tester."""

    def __init__(self, limits: Limits | None = None, label: str = ""):
        self.tester, self.label = Tester(limits), label

    def machine(self) -> dict:
        return {"host": self.label, **this_machine()}

    def evaluator(self, cfg: ProblemConfig, jobs_dir: Path, quiet=None):
        return _LocalEvaluator(self, Evaluator(cfg, jobs_dir, quiet=quiet), quiet)


class _LocalEvaluator:
    def __init__(self, host: Local, evaluator: Evaluator, quiet):
        self.host, self.inner, self.quiet = host, evaluator, quiet

    def machine(self) -> dict:
        return self.host.machine()

    def evaluate(self, code: str, job_id: str) -> EvalResult:
        return self.host.tester.evaluate(self.inner, code, job_id, self.quiet)


class Remote:
    """The test host is another machine; ``client`` carries the requests (``Spool`` in a
    grid job, ``testbridge.Direct`` otherwise)."""

    def __init__(self, client, root: Path = ROOT):
        self.client, self.root = client, Path(root).resolve()

    def machine(self) -> dict:
        return self.client.machine()

    def evaluator(self, cfg: ProblemConfig, jobs_dir: Path, quiet=None):
        return _RemoteEvaluator(self, cfg)


class _RemoteEvaluator:
    def __init__(self, host: Remote, cfg: ProblemConfig):
        try:
            self.problem = cfg.problem_dir.resolve().relative_to(host.root).as_posix()
        except ValueError:
            raise TestHostError(f"{cfg.problem_dir} is outside {host.root}, so another machine "
                                "has no copy of this problem") from None
        self.host, self.digest = host, problem_digest(cfg.problem_dir)

    def machine(self) -> dict:
        return self.host.machine()

    def evaluate(self, code: str, job_id: str) -> EvalResult:
        t0 = time.monotonic()
        reply = self.host.client.request({"problem": self.problem, "digest": self.digest,
                                          "code": code})
        if reply.get("error"):
            raise TestHostError(str(reply["error"]))
        res = result_from(reply)
        res.waited = max(0.0, time.monotonic() - t0 - res.seconds)
        return res


def result_from(data: dict) -> EvalResult:
    """An EvalResult from its JSON; keys another version added are ignored."""
    known = {f.name for f in fields(EvalResult)}
    try:
        return EvalResult(**{k: v for k, v in data.items() if k in known})
    except TypeError as e:
        raise TestHostError(f"unusable answer: {e}") from e


# ---------------------------------------------------------------- lines of JSON

class Lines:
    """Writes JSON lines from several threads; ``broken`` once nobody reads them."""

    def __init__(self, stream):
        self.stream, self.lock, self.broken = stream, threading.Lock(), False

    def send(self, obj: dict) -> bool:
        data = (json.dumps(obj) + "\n").encode("ascii")
        with self.lock:
            try:
                self.stream.write(data)
                self.stream.flush()
            except (OSError, ValueError):
                self.broken = True
        return not self.broken


def read_lines(stream):
    """The JSON objects of a stream; anything else on it (a login message) is skipped."""
    for raw in iter(stream.readline, b""):
        try:
            obj = json.loads(raw)
        except ValueError:
            continue
        if isinstance(obj, dict):
            yield obj


# ---------------------------------------------------------------- omega test-host serve

def check_problem(root: Path, rel: str, digest: str) -> ProblemConfig:
    """The test host's own copy of a problem, if it is the version the request means."""
    path = (root / rel).resolve()
    if not path.is_relative_to(root.resolve()) or not (path / "omega.toml").is_file():
        raise TestHostError(f"no problem {rel!r} there")
    if digest and problem_digest(path) != digest:
        raise TestHostError(f"has another version of {rel}: it tests the committed code, so "
                            "commit your changes first")
    cfg = load_config(path)
    if not timed(cfg):
        raise TestHostError(f"{rel} is no C or C++ problem")
    return cfg


def missing_tools(root: Path) -> str:
    """Why this machine cannot test C and C++ programs; empty if it can."""
    if not sandbox_available():
        return f"no sandbox: {sandbox_problem()}"
    tools = set()
    for toml in sorted((root / "examples").glob("*/omega.toml")):
        with contextlib.suppress(Exception):
            cfg = load_config(toml)
            if timed(cfg):
                tools |= {c[0] for c in (cfg.evaluator.compile, cfg.evaluator.link,
                                         cfg.evaluator.build) if c}
    missing = sorted(t for t in tools if not shutil.which(t))
    return f"compiler not found: {', '.join(missing)} (path_prepend in the host's settings " \
           "adds folders to its PATH)" if missing else ""


def own_input():
    """Standard input as a stream that only this process can read. The programs it starts
    from now on (compilers, sandbox checks, tested programs) get an empty input in its
    place: one that shares it could read the requests, or end it for this process."""
    fd = sys.stdin.fileno()
    mine = os.dup(fd)  # child processes do not inherit it
    nothing = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nothing, fd)
    os.close(nothing)
    return open(mine, "rb")


def serve(limits: Limits, root: Path = ROOT, stdin=None, stdout=None, tester=None) -> int:
    """Test the programs that come in, one after the other, until the input ends."""
    if stdin is None:
        stdin = own_input()  # before any other program starts
    out = Lines(stdout or sys.stdout.buffer)
    jobs: queue.Queue = queue.Queue()
    closed = threading.Event()

    def read() -> None:
        for msg in read_lines(stdin):
            if isinstance(msg.get("test"), dict) and msg.get("id"):
                jobs.put(msg)
        closed.set()
        jobs.put(None)

    def beat() -> None:
        while not closed.wait(BEAT_S) and not out.broken:
            out.send({"beat": 1, "queue": jobs.qsize()})

    problem = missing_tools(root)
    out.send({"hello": {"machine": this_machine(), "problem": problem}})
    if problem:
        return 3
    tester = tester or Tester(limits)
    evaluators: dict[str, Evaluator] = {}
    threading.Thread(target=read, daemon=True).start()
    threading.Thread(target=beat, daemon=True).start()
    with tempfile.TemporaryDirectory(prefix="omega-tests-") as tmp:
        while (msg := jobs.get()) is not None and not closed.is_set() and not out.broken:
            t = msg["test"]
            try:
                code = t.get("code")
                if not isinstance(code, str) or len(code) > MAX_CODE:
                    raise TestHostError("no program in the request")
                key = f"{t.get('problem')}@{t.get('digest')}"
                if key not in evaluators:
                    cfg = check_problem(root, str(t.get("problem")), str(t.get("digest") or ""))
                    evaluators[key] = Evaluator(cfg, Path(tmp) / f"p{len(evaluators)}")
                reply = asdict(tester.evaluate(evaluators[key], code, uuid.uuid4().hex[:12]))
            except Exception as e:  # noqa: BLE001 - one bad request must not stop the others
                reply = {"error": str(TestHostError(str(e) or type(e).__name__))}
            out.send({"id": msg["id"], "result": reply})
    return 0


# ---------------------------------------------------------------- the spool of a grid job

def _write(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(obj), encoding="ascii")
    for attempt in range(20):
        try:
            tmp.replace(path)
            return
        except PermissionError:  # Windows, while someone reads the old file
            time.sleep(0.05 * (attempt + 1))
    tmp.unlink(missing_ok=True)


def _read(path: Path) -> dict | None:
    try:
        v = json.loads(path.read_text(encoding="ascii"))
    except (OSError, ValueError):
        return None
    return v if isinstance(v, dict) else None


class Spool:
    """The job's side: a request is a file ``<id>.req``, its answer ``<id>.res``. The relay
    renews ``alive`` while the test host is connected, so a long queue is told apart from
    a lost connection: only the latter ends the wait, after ``give_up_minutes``."""

    def __init__(self, folder: Path, give_up_minutes: float = 60.0, poll: float = 0.25):
        self.dir, self.give_up, self.poll = Path(folder), give_up_minutes * 60, poll
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lost = False

    def _silent(self, since: float) -> float:
        """Seconds without a sign of the test host, counted from ``since`` at the earliest."""
        try:
            since = max(since, (self.dir / "alive").stat().st_mtime)
        except OSError:
            pass
        return time.time() - since

    def _wait(self, path: Path, what: str) -> dict:
        t0 = time.time()
        touched = 0.0
        while (got := _read(path)) is None:
            silent = self._silent(t0)
            # After one run gave up, the next ones do not wait as long again.
            if silent > (min(60.0, self.give_up) if self._lost else self.give_up):
                self._lost = True
                raise TestHostError(f"{what} for {silent / 60:.0f} min; is the benchmark "
                                    "running, and the test host on?")
            if time.time() - touched > 30:  # the job is not stuck: it waits (jobwatch)
                touched = time.time()
                with contextlib.suppress(OSError):
                    (self.dir / "waiting").write_text(what, encoding="ascii")
            time.sleep(self.poll)
        self._lost = False
        return got

    def machine(self) -> dict:
        return self._wait(self.dir / "machine.json", "not connected")

    def request(self, test: dict) -> dict:
        rid = uuid.uuid4().hex
        req, res = self.dir / f"{rid}.req", self.dir / f"{rid}.res"
        _write(req, test)
        try:
            return self._wait(res, "no answer")
        finally:
            for p in (req, res):
                with contextlib.suppress(OSError):
                    p.unlink()


_ID = re.compile(r"[0-9a-f]{32}")


def relay(folder: Path, stdin=None, stdout=None, poll: float = 0.25) -> int:
    """``omega test-host relay``: the other side of the spool. Sends every open request (all
    of them again after a reconnection) and writes the answers, until the input ends."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = Lines(stdout or sys.stdout.buffer)
    closed = threading.Event()

    def read() -> None:
        for msg in read_lines(stdin or sys.stdin.buffer):
            if isinstance(msg.get("machine"), dict):
                _write(folder / "machine.json", msg["machine"])
            elif isinstance(msg.get("result"), dict) and _ID.fullmatch(str(msg.get("id"))):
                if (folder / f"{msg['id']}.req").exists():  # nobody waits for it otherwise
                    _write(folder / f"{msg['id']}.res", msg["result"])
            elif msg.get("alive"):
                (folder / "alive").write_text(str(time.time()), encoding="ascii")
        closed.set()

    threading.Thread(target=read, daemon=True).start()
    sent: set[str] = set()
    last = 0.0
    while not closed.is_set() and not out.broken:
        open_now = {p.stem for p in folder.glob("*.req") if _ID.fullmatch(p.stem)}
        sent &= open_now
        for rid in sorted(open_now - sent):
            test = _read(folder / f"{rid}.req")
            if test is not None and out.send({"id": rid, "test": test}):
                sent.add(rid)
        if time.monotonic() - last >= BEAT_S:
            last = time.monotonic()
            out.send({"beat": 1})
        closed.wait(poll)
    return 0
