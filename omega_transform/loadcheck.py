# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""How busy a machine is, and how closely it repeats a timing.

Timed programs need a machine that is quiet enough, whatever machine that is. The
operating system's CPU counters tell which share of all cores is in use (unlike the load
average, they exist on Windows too and do not count waiting processes). ``Gate`` waits
for a quiet moment before a test; ``Window`` tells how much *other* programs used the CPU
while the test ran. Standard library only.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass

#: seconds one look at the CPU counters takes
SAMPLE_S = 1.0
#: a machine that stayed busy for the whole wait gets only this long before the next tests,
#: until it has been quiet once: a run must not wait the full time for every program
SHORT_WAIT_S = 15.0


def cpu_ticks() -> tuple[float, float] | None:
    """(busy, all) CPU time of all cores since the start, in any unit; None if unknown."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes
            idle, kernel, user = (wintypes.FILETIME() for _ in range(3))
            if not ctypes.windll.kernel32.GetSystemTimes(
                    ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
                return None
            i, k, u = ((t.dwHighDateTime << 32) + t.dwLowDateTime for t in (idle, kernel, user))
            return float(k + u - i), float(k + u)  # kernel time includes the idle time
        if sys.platform == "darwin":
            return _darwin_ticks()
        with open("/proc/stat", encoding="ascii") as f:
            v = [float(x) for x in f.readline().split()[1:9]]
        return sum(v) - v[3] - v[4], sum(v)  # idle and waiting for disks are not busy
    except (OSError, ValueError, IndexError, AttributeError):
        return None


def _darwin_ticks() -> tuple[float, float] | None:
    import ctypes
    lib = ctypes.CDLL("/usr/lib/libSystem.dylib")
    lib.mach_host_self.restype = ctypes.c_uint32
    info = (ctypes.c_uint32 * 4)()  # user, system, idle, nice
    count = ctypes.c_uint32(4)
    host = ctypes.c_uint32(lib.mach_host_self())
    if lib.host_statistics(host, 3, ctypes.byref(info), ctypes.byref(count)) != 0:
        return None  # 3: HOST_CPU_LOAD_INFO
    return float(info[0] + info[1] + info[3]), float(sum(info))


def _share(a: tuple[float, float] | None, b: tuple[float, float] | None) -> float | None:
    """The busy share (0 to 1) between two readings; the macOS counters are 32 bits wide
    and wrap around."""
    if a is None or b is None:
        return None
    busy, total = b[0] - a[0], b[1] - a[1]
    if total <= 0 or busy < 0 or busy > total:
        return None
    return busy / total


def busy_share(seconds: float = SAMPLE_S) -> float | None:
    """The share of all cores in use over the next ``seconds``."""
    a = cpu_ticks()
    time.sleep(seconds)
    return _share(a, cpu_ticks())


class Window:
    """Measures what other programs use while something of our own runs."""

    def __init__(self, cores: int | None = None):
        self.cores = cores or os.cpu_count() or 1
        self.t0, self.ticks = time.monotonic(), cpu_ticks()

    def others(self, own_cpu_seconds: float) -> float | None:
        """The share of all cores that other programs used since the start."""
        share = _share(self.ticks, cpu_ticks())
        seconds = time.monotonic() - self.t0
        if share is None or seconds <= 0:
            return None
        return max(0.0, share - own_cpu_seconds / (seconds * self.cores))


@dataclass
class Limits:
    max_busy: float = 25.0  # percent of all cores that other programs may use
    wait_minutes: float = 10.0
    repeats: int = 3

    @property
    def share(self) -> float:
        return self.max_busy / 100


class Gate:
    """Waits until the machine is quiet enough, at most ``limits.wait_minutes``."""

    def __init__(self, limits: Limits, sample=busy_share, now=time.monotonic):
        self.limits, self.sample, self.now = limits, sample, now
        self.gave_up = False  # the last wait ran out, and no quiet moment since

    def quiet_now(self) -> bool:
        share = self.sample()
        quiet = share is None or share <= self.limits.share
        if quiet:
            self.gave_up = False
        return quiet

    def wait(self) -> bool:
        """True once the machine is quiet, False when it stayed busy for the whole wait."""
        limit = self.limits.wait_minutes * 60
        if self.gave_up:
            limit = min(limit, SHORT_WAIT_S)
        end = self.now() + limit
        while not self.quiet_now():
            if self.now() >= end:
                self.gave_up = True
                return False
        return True


def spread(values: list[float]) -> float | None:
    """How far repeated measurements lie apart: (largest - smallest) / median."""
    v = sorted(values)
    mid = v[len(v) // 2] if v else 0
    return (v[-1] - v[0]) / abs(mid) if len(v) > 1 and mid else None
