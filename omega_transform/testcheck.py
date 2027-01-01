# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""``omega bench check`` (also ``omega test-host check``): is a machine suited to time C and C++ programs?

It looks at how busy the machine is, then compiles and times the starting programs of the
C and C++ examples several times, the way a benchmark does, and reports how closely the
timings of the same program agree. Nothing is assumed about the machine: the numbers are
measured on it, now.
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

from . import hosts as H
from .benchconfig import EACH, HERE, BenchmarkConfig, load_benchmark, test_host
from .config import load_config
from .loadcheck import Limits, busy_share, spread
from .testhost import (ROOT, Local, Remote, TestHostError, describe, missing_tools, timed)

GOOD, FAIR = 0.03, 0.10  # spread of repeated timings


def cpp_examples(root: Path = ROOT) -> list[Path]:
    out = []
    for toml in sorted((root / "examples").glob("*/omega.toml")):
        try:
            if timed(load_config(toml)):
                out.append(toml.parent)
        except (ValueError, OSError):
            continue
    return out


def connect(name: str, hosts: dict[str, H.Host], limits: Limits, log):
    """(test host for the engine, a function that ends its connection)."""
    host = test_host(name, hosts)
    if host.backend == "local":
        problem = missing_tools(ROOT)
        if problem:
            raise TestHostError(f"{name} cannot test C and C++ programs: {problem}")
        return Local(limits, host.label), lambda: None
    from .testbridge import Direct, TestServer, committed
    server = TestServer(host, ROOT, committed(ROOT), limits, log=log).open()
    try:
        server.wait_ready()
    except TestHostError:
        server.close()
        raise
    return Remote(Direct(server, 5.0)), server.close


def check(name: str, examples: list[Path], timings: int = 4, log=print,
          hosts: dict[str, H.Host] | None = None, cfg: BenchmarkConfig | None = None) -> dict:
    """Time each example's starting program ``timings`` times: {machine, spreads: {example:
    share}, disturbed, tests, seconds, worst}."""
    cfg = cfg or load_benchmark()
    # No long waits here: whether the machine is busy is part of the answer.
    limits = Limits(cfg.cpp_max_busy, 0.5, 1)
    host, close = connect(name, H.load_hosts() if hosts is None else hosts, limits, log)
    out = {"machine": host.machine(), "spreads": {}, "disturbed": 0, "tests": 0, "seconds": 0.0}
    try:
        with tempfile.TemporaryDirectory(prefix="omega-check-") as tmp:
            for ex in examples:
                p = load_config(ex)
                ev = host.evaluator(p, Path(tmp) / p.name)
                code, scores = p.initial_path.read_text(encoding="utf-8"), []
                for k in range(max(2, timings)):
                    t0 = time.monotonic()
                    res = ev.evaluate(code, f"check-{k}")
                    out["seconds"] += time.monotonic() - t0
                    out["tests"] += 1
                    out["disturbed"] += bool(res.tests.get("disturbed"))
                    if res.status != "ok" or res.score is None:
                        raise TestHostError(f"the starting program of {p.name} fails there "
                                            f"({res.status}): {res.feedback[:300]}")
                    scores.append(res.score)
                out["spreads"][p.name] = spread(scores) or 0.0
                log(f"  {p.name}: {timings} timings within {out['spreads'][p.name]:.1%}")
    finally:
        close()
    out["worst"] = max(out["spreads"].values(), default=0.0)
    return out


def verdict(r: dict) -> str:
    busy = f"{r['disturbed']} of {r['tests']} tests were disturbed by other programs"
    if r["disturbed"] * 4 > r["tests"]:
        return (f"busy: {busy}. Tests will wait and repeat there; a quieter machine gives "
                "steadier results sooner.")
    if r["worst"] <= GOOD:
        return f"well suited: repeated timings agree within {r['worst']:.1%}."
    if r["worst"] <= FAIR:
        return f"usable: repeated timings agree within {r['worst']:.1%}."
    return (f"unsteady: repeated timings differ by up to {r['worst']:.0%}, so small gains "
            "drown in noise there.")


def main(name: str | None, examples: list[Path] | None, timings: int) -> int:
    try:
        name = name or load_benchmark().cpp_test_host
        if name == EACH:
            print(f"cpp_test_host is \"{EACH}\": every model host tests its own programs; "
                  "name the host to check")
            return 2
        examples = examples or cpp_examples()
        if not examples:
            print("no C or C++ examples found")
            return 2
        print(f"checking {'this machine' if name == HERE else name} with {len(examples)} "
              f"starting program(s), {timings} timings each ...", flush=True)
        if name == HERE and (share := busy_share()) is not None:
            print(f"  {share:.0%} of its CPU is in use now")
        r = check(name, examples, timings, log=lambda s: print(s, flush=True))
    except (H.HostError, TestHostError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"  {describe(r['machine'])}; a test takes {r['seconds'] / r['tests']:.1f} s")
    print(verdict(r))
    return 0
