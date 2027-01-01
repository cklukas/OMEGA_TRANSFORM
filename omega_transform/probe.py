# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""``omega probe``: what this machine can take on now, as one line of JSON.

Run on a benchmark host by the grid dispatcher (omega_transform.grid) before it
gives the host a job: CPU cores, load, free memory, GPU memory, the Ollama models
installed, and how many benchmark processes run already. Standard library only.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys


def _load() -> float | None:
    try:
        return round(os.getloadavg()[0], 1)
    except (AttributeError, OSError):
        return None  # Windows has no load average


#: a command line that runs a benchmark: ``bench run`` or its old form, options right after
#: ``bench``; not ``bench status`` and the other commands that only manage one
RUNS_BENCHMARK = r"omega_transform +bench +(run( |$)|-)"


def _benchmarks() -> int:
    """Running ``omega_transform bench`` benchmarks (any user)."""
    try:
        if sys.platform == "win32":
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object "
                 f"{{ $_.CommandLine -match '{RUNS_BENCHMARK}' }}).Count"],
                capture_output=True, text=True, timeout=60).stdout.strip()
            return int(out or 0)
        out = subprocess.run(["ps", "-ax", "-o", "command"], capture_output=True, text=True,
                             timeout=30).stdout
        return sum(1 for line in out.splitlines()
                   if re.search(RUNS_BENCHMARK, line) and "probe" not in line)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return 0


def disk_free_gb(path: str | None) -> float | None:
    """Free space where the models are stored (None: not configured or not there)."""
    import shutil
    if not path:
        return None
    try:
        return round(shutil.disk_usage(os.path.expanduser(path)).free / 1e9, 1)
    except OSError:
        return None


def probe(base_url: str = "http://localhost:11434", models_dir: str | None = None) -> dict:
    from .memory import available_gb, gpu_free_gb
    from .parallel import cpu_cores, gpu_total_gb
    info = {"platform": sys.platform, "cores": cpu_cores(), "load": _load(),
            "ram_available_gb": round(available_gb() or 0.0, 1),
            "gpu_total_gb": round(gpu_total_gb() or 0.0, 1),
            "gpu_free_gb": round(gpu_free_gb() or 0.0, 1),
            "benchmarks": _benchmarks(), "ollama": False, "models": {},
            "disk_free_gb": disk_free_gb(models_dir)}
    try:
        from .bench import installed_models
        info["models"] = {m["name"]: round(m.get("size", 0) / 1e9, 1)
                          for m in installed_models(base_url)}
        info["ollama"] = True
    except Exception:  # noqa: BLE001 - no Ollama is an answer, not an error
        pass
    return info


def main(models_dir: str | None = None) -> int:
    print(json.dumps(probe(models_dir=models_dir)))
    return 0
