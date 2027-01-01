# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""The benchmark protocol of this user: the ``[benchmark]`` table of the user configuration.

``~/.config/omega/config.toml`` (or ``$OMEGA_USER_CONFIG``) says which problems and models
to benchmark, with what budget, on which hosts, and which machine tests the C and C++
programs. Every key is optional; without the file, or without the table, the defaults
below hold. ``omega bench setup`` writes the table, ``omega bench`` and ``omega grid init``
read it, and their command line options win over it.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from . import hosts as H

#: ``cpp_test_host``: this machine, where the grid or the benchmark is started ...
HERE = "here"
#: ... or every model host tests the programs of its own models
EACH = "each"


@dataclass
class BenchmarkConfig:
    #: machine that compiles and times the C and C++ programs of every model: "here" (the
    #: machine where you start the benchmark), a host of this file, or
    #: "each" (every model host tests its own: gains then depend on that host's CPU)
    cpp_test_host: str = HERE
    #: a C/C++ test starts once other programs use less than this share of the test
    #: machine's CPU, in percent; a test disturbed by more than that is repeated
    cpp_max_busy: float = 25.0
    cpp_wait_minutes: float = 10.0  # wait at most this long for a busy test machine
    cpp_repeats: int = 3  # repeat a disturbed test up to this many times in all; median counts
    #: end a run whose C/C++ test machine has not answered for this long (it runs again later)
    cpp_give_up_minutes: float = 60.0
    #: problem directories to benchmark; empty: every example except toy
    problems: list[str] = field(default_factory=list)
    models: list[str] = field(default_factory=list)  # Ollama models to benchmark
    hosts: list[str] = field(default_factory=list)  # hosts the grid uses; empty: all of them
    answers: int = 100  # budget of a run, in model answers
    patience: int = 15  # answers in a row without progress that end a run


def _table(p: Path) -> dict | None:
    try:
        with open(p, "rb") as f:
            return tomllib.load(f).get("benchmark")
    except FileNotFoundError:
        return None
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise H.HostError(f"cannot read {p}: {e}") from e


def has_table() -> bool:
    """Whether the user has written down what to benchmark."""
    return _table(H.user_config_path()) is not None


def load_benchmark(path: Path | None = None) -> BenchmarkConfig:
    p = path or H.user_config_path()
    return parse_benchmark(_table(p) or {}, str(p))


def parse_benchmark(raw: dict, where: str) -> BenchmarkConfig:
    known = {f.name: f for f in fields(BenchmarkConfig)}
    unknown = set(raw) - set(known)
    if unknown:
        raise H.HostError(f"{where}: [benchmark] has unknown keys: {', '.join(sorted(unknown))}")
    cfg = BenchmarkConfig()
    for k, v in raw.items():
        default = getattr(cfg, k)
        if isinstance(default, list):
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                raise H.HostError(f"{where}: [benchmark] {k} must be a list of names")
            v = list(dict.fromkeys(v))
        elif isinstance(default, str):
            if not isinstance(v, str) or not v.strip():
                raise H.HostError(f"{where}: [benchmark] {k} must be a name")
        elif isinstance(v, bool) or not isinstance(v, (int, float)):
            raise H.HostError(f"{where}: [benchmark] {k} must be a number")
        else:
            v = type(default)(v)
        setattr(cfg, k, v)
    for k, low in (("cpp_max_busy", 1), ("cpp_wait_minutes", 0), ("cpp_repeats", 1),
                   ("cpp_give_up_minutes", 1), ("answers", 1), ("patience", 0)):
        if getattr(cfg, k) < low:
            raise H.HostError(f"{where}: [benchmark] {k} must be at least {low}")
    return cfg


def test_host(name: str, hosts: dict[str, H.Host]) -> H.Host:
    """The host that tests C and C++ programs, in a work directory of its own (its copy of
    the code must not be replaced while a model job runs from the host's other one)."""
    if name == HERE:
        local = hosts.get(HERE) or next((h for h in hosts.values() if h.backend == "local"), None)
        if local is not None and local.backend != "local":
            raise H.HostError(f"[hosts.{HERE}] is another machine, but \"{HERE}\" means this "
                              "one: give that host another name")
        host = local or H.Host(HERE, "", "local")
    elif name in hosts:
        host = hosts[name]
    else:
        known = ", ".join([HERE, *sorted(hosts), EACH])
        raise H.HostError(f"unknown C++ test host {name!r} (possible: {known}); set "
                          f"cpp_test_host in {H.user_config_path()} or run `omega bench setup`")
    if not host.free or host.backend == "colab":
        raise H.HostError(f"{name} is a rented host: it is a different machine every time, so "
                          "it cannot be the C++ test host")
    return H.Host(host.name, host.label, host.backend,
                  options={**host.options, "work_dir": host.path("cpp-tests")})
