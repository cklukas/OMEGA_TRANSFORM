# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""What a running grid job is doing, asked of its host.

``job_progress`` runs a small self-contained Python program (``PROGRESS``) on the
host, whatever version of the code it runs: per lane the run in progress (example,
model, answers so far, start), the models the job left out, the step the job is at
(``phase``), and ``activity_s``, the seconds since the job last wrote anything. The
status view (gridstatus) shows it; the dispatcher (grid) ends jobs that stay silent
too long.
"""
from __future__ import annotations

import json
import shlex
import subprocess

from . import hosts as H

#: Runs on a host with the job's output folder as its argument and prints JSON: per lane
#: the example and model of its current run, the answers so far (budgeted ones: a fix-up
#: repeats its answer's number), when the run started, and whether it has ended.
PROGRESS = r'''
import glob, json, os, re, sys, time
out = sys.argv[1]
lanes = []
for p in glob.glob(os.path.join(out, "logs", "lane-*.log")):
    try:
        with open(p, "rb") as f:
            f.seek(0, 2)
            n = f.tell()
            f.seek(max(0, n - 600000))
            t = f.read().decode("utf-8", "replace")
    except OSError:
        continue
    i = t.rfind("\n=== ")
    if i < 0:
        i = 0 if t.startswith("=== ") else -1
    if i < 0:
        continue
    run = t[i:].lstrip("\n")
    head = run.split("\n", 1)[0]
    m = re.match(r"=== (\S+) with (.+?) \(", head)
    stamp = re.search(r"runs[\\/](\d{8}-\d{6})[\\/]", head)
    its = {int(x) for x in re.findall(r"\bit +(\d+) i\d+", run)}
    lanes.append({"example": m.group(1) if m else "?", "model": m.group(2) if m else "?",
                  "answers": len(its), "started": stamp.group(1) if stamp else None,
                  "ended": bool(re.search(r"\n  -> \S+\.json:", run)),
                  "idle_s": round(time.time() - os.path.getmtime(p))})
left_out = []
# The step the job is at, from its own messages: "start", "pull", "check" (the model
# check), "memory" (the model check waits for free memory) or "bench".
phase = "start"
try:
    with open(os.path.join(out, "remote-bench.log"), encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.match(r"(?:not available here, left out|pull failed, left out): (\S+)", line)
            if m:
                left_out.append(m.group(1))
            if line.startswith("== batch "):
                phase = "pull"
            elif line.startswith("== model check"):
                phase = "check"
            elif line.startswith("== benchmark"):
                phase = "bench"
            elif phase in ("check", "memory") and line.strip():
                phase = "memory" if line.startswith("  waiting up to ") else "check"
except OSError:
    pass
# The job's last sign of life: the newest change of any file it writes, its run
# directories aside (a long model request writes nothing until it ends).
newest = 0.0
for root, dirs, files in os.walk(out):
    dirs[:] = [d for d in dirs if d not in ("runs", "tmp")]
    for f in files:
        try:
            newest = max(newest, os.path.getmtime(os.path.join(root, f)))
        except OSError:
            pass
print(json.dumps({"lanes": lanes, "left_out": left_out, "phase": phase,
                  "activity_s": round(time.time() - newest) if newest else None,
                  "now": time.strftime("%Y%m%d-%H%M%S")}))
'''


def run_python(host: H.Host, code: str, args: list[str], timeout: float = 60,
               shared_only: bool = False) -> str:
    """Run a small Python program on the host (it needs nothing but Python).
    ``shared_only``: see ``hosts.ssh_base``."""
    if host.backend == "local":
        p = subprocess.run([host.python, "-c", code, *args], capture_output=True, timeout=timeout)
    elif host.windows:
        quoted = " ".join("'" + a.replace("'", "''") + "'" for a in args)
        p = H.run(host, f"""$code = @'
{code}
'@
$f = Join-Path $env:TEMP ('omega-' + $PID + '.py')
Set-Content -Encoding UTF8 $f $code
& {host.python} $f {quoted}
Remove-Item $f -ErrorAction SilentlyContinue
""", check=False, timeout=timeout)
    else:
        p = H.run(host, f"{host.python} - {' '.join(shlex.quote(a) for a in args)} <<'OMEGA_EOF'\n"
                        f"{code}\nOMEGA_EOF\n", check=False, timeout=timeout,
                  shared_only=shared_only)
    if p.returncode:
        raise H.HostError((p.stderr or b"").decode(errors="replace")[-200:])
    return H.text(p).splitlines()[-1]


def job_progress(host: H.Host, job: str, shared_only: bool = False) -> dict:
    return json.loads(run_python(host, PROGRESS, [host.out_dir(job)],
                                 shared_only=shared_only))
