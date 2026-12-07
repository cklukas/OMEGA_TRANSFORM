# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""Several benchmark runs side by side, as many as the machine holds.

``omega bench --parallel`` gives every model a lane: a child ``omega bench`` that
runs all examples with that model, one after the other. A lane starts once

- its model fits into the GPU memory (or, without a discrete GPU, the RAM) that
  the lanes already running leave over, counted with the memory the model check
  measured for each model (``bench --feasible``), and
- the evaluation jobs of all lanes, its own included, fit into the CPU cores of
  this machine.

Both limits are read from the machine the benchmark runs on, when it starts:
nothing is assumed about it. Larger models start first (first-fit decreasing), so
small ones fill the room the large ones leave.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from .memory import (DEFAULT_RESERVE_GB, GPU_OVERHEAD_GB, MEASURED_MARGIN_GB, available_gb,
                     estimate_model_gb)


def cpu_cores() -> int:
    """The cores this process may use (a container's CPU set, not the host's)."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def gpu_total_gb() -> float | None:
    """Memory of all discrete NVIDIA GPUs a model can use, or None without any."""
    smi = None if sys.platform == "darwin" else shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.run([smi, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        mib = [float(x) for x in out.split()]
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    return sum(max(0.0, m * 2**20 / 1e9 - GPU_OVERHEAD_GB) for m in mib) or None


def model_need_gb(m: dict, measured: dict[str, float]) -> float:
    got = measured.get(m["name"])
    return got + MEASURED_MARGIN_GB if got else estimate_model_gb(m.get("size", 0))


@dataclass
class Lane:
    model: str
    need_gb: float
    jobs: int
    proc: subprocess.Popen | None = None
    log: Path | None = None
    started: float = 0.0


@dataclass
class Capacity:
    memory_gb: float
    cores: int
    max_lanes: int
    max_model_gb: float | None = None
    used_gb: float = 0.0
    used_cores: int = 0
    running: list = field(default_factory=list)

    def fits(self, lane: Lane) -> bool:
        if len(self.running) >= self.max_lanes:
            return False
        if not self.running:
            return True  # a lane alone always gets its chance (its own guard decides)
        return (self.used_gb + lane.need_gb <= self.memory_gb
                and self.used_cores + lane.jobs <= self.cores)

    def take(self, lane: Lane) -> None:
        self.running.append(lane)
        self.used_gb += lane.need_gb
        self.used_cores += lane.jobs

    def release(self, lane: Lane) -> None:
        self.running.remove(lane)
        self.used_gb -= lane.need_gb
        self.used_cores -= lane.jobs


def machine_capacity(max_lanes: int | None, reserve_gb: float = DEFAULT_RESERVE_GB,
                     log=print) -> Capacity:
    cores = cpu_cores()
    gpu = gpu_total_gb()
    ram = max(0.0, (available_gb() or 0.0) - reserve_gb)
    if gpu is not None:
        # Pack multiple lanes into GPU memory, but allow a single model to spill
        # into free RAM (matching memory.py and grid.py) when it runs alone.
        memory, where, max_model = gpu, "GPU memory", gpu + ram
    else:
        memory, where, max_model = ram, "free RAM", ram
    cap = Capacity(memory_gb=memory, cores=cores, max_lanes=max_lanes or cores,
                   max_model_gb=max_model)
    extra = f" (up to {max_model:.1f} GB with RAM)" if max_model > memory else ""
    log(f"parallel benchmark: {memory:.1f} GB {where}{extra}, {cores} cores, "
        f"at most {cap.max_lanes} lanes")
    return cap


def plan_order(models: list[dict], measured: dict[str, float], capacity: Capacity,
               log=print) -> list[Lane]:
    """Lanes, largest model first; a model larger than the whole memory is left out."""
    limit = capacity.max_model_gb if capacity.max_model_gb is not None else capacity.memory_gb
    lanes, too_big = [], []
    for m in models:
        need = model_need_gb(m, measured)
        if need > limit:
            too_big.append(f"{m['name']} ({need:.1f} GB)")
            continue
        lanes.append(Lane(m["name"], need, 0))
    if too_big:
        log(f"left out, larger than the memory: {', '.join(too_big)}")
    return sorted(lanes, key=lambda x: -x.need_gb)


def run_lanes(lanes: list[Lane], capacity: Capacity, child_args, log_dir: Path,
              stop_file: Path | None = None, poll: float = 10.0, log=print,
              spawn=subprocess.Popen) -> dict[str, int]:
    """Start lanes as room allows until all have run. ``child_args(lane, running)``
    gives the command of a lane. Returns each model's exit code."""
    log_dir.mkdir(parents=True, exist_ok=True)
    pending = list(lanes)
    codes: dict[str, int] = {}
    while pending or capacity.running:
        stopping = stop_file is not None and stop_file.exists()
        if stopping and pending:
            log(f"stop file {stop_file} found: {len(pending)} lane(s) will not start")
            for lane in pending:
                codes[lane.model] = -1
            pending = []
        for lane in list(pending):
            if not capacity.fits(lane):
                continue
            capacity.take(lane)
            pending.remove(lane)
            lane.log = log_dir / f"lane-{''.join(c if c.isalnum() or c in '._-' else '-' for c in lane.model)}.log"
            env = {**os.environ, "OMEGA_PARALLEL_LANES": str(len(capacity.running))}
            out = open(lane.log, "ab")
            lane.proc = spawn(child_args(lane, len(capacity.running)), stdout=out,
                              stderr=subprocess.STDOUT, env=env)
            out.close()
            lane.started = time.monotonic()
            log(f"lane {lane.model}: started ({lane.need_gb:.1f} GB, {lane.jobs} jobs; now "
                f"{len(capacity.running)} lanes, {capacity.used_gb:.1f} of "
                f"{capacity.memory_gb:.1f} GB, {capacity.used_cores} of {capacity.cores} "
                f"cores) -> {lane.log}")
        for lane in list(capacity.running):
            code = lane.proc.poll()
            if code is None:
                continue
            capacity.release(lane)
            codes[lane.model] = code
            log(f"lane {lane.model}: finished (exit {code}) after "
                f"{(time.monotonic() - lane.started) / 60:.0f} min")
        if pending or capacity.running:
            time.sleep(poll)
    return codes
