# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""Benchmark hosts: the machines a benchmark can run on, this one included.

Hosts are described in the user's own configuration file, never in the
repository: ``~/.config/omega/config.toml`` (or ``$OMEGA_USER_CONFIG``); see
``scripts/omega-config.example.toml``. A benchmark job runs on the host itself:
Ollama, the model requests and the evaluation of candidate programs. This
machine copies the frozen code there, starts the job, copies the result files
back and, for rented hosts, starts and stops the machine. Backends:

- ``local``: this machine, in a frozen copy of the code (``work_dir``).
- ``ssh``: a Linux or macOS machine reachable with ssh (``ssh_target``).
- ``windows``: a Windows machine reachable with ssh; jobs run as scheduled
  tasks that survive sign-outs (S4U, highest privileges).
- ``colab``: a Google Colab runtime, through Google's ``colab`` command line
  (``colab new``, ``colab ssh --proxy-mode`` as the ssh proxy, ``colab stop``).

A host with ``cost_per_hour`` costs money while it runs: every session is
written to a ledger (``~/.local/state/omega/hosts/<name>.json``), and no new
session starts once the configured budget is spent. ``omega grid``
(omega_transform.grid) decides which host runs which model.
"""
from __future__ import annotations

import io
import json
import os
import re
import shlex
import signal
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath

#: The Ollama release installed on Colab hosts, checked against its sha256 before use.
OLLAMA_VERSION = "v0.40.25"
OLLAMA_ASSET = "ollama-linux-amd64.tar.zst"
OLLAMA_SHA256 = "48dae470e2cf4a5d42d36dcf8a9364facef4bd277bf2a7a5e7518a9991d4ef99"

BACKENDS = ("local", "ssh", "windows", "colab")
#: The scheduled task a Windows host runs a job as.
WINDOWS_TASK = "OmegaGrid"


class HostError(Exception):
    pass


def user_config_path() -> Path:
    return Path(os.environ.get("OMEGA_USER_CONFIG") or
                Path.home() / ".config" / "omega" / "config.toml").expanduser()


def state_dir() -> Path:
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base).expanduser() / "omega" / "hosts"


@dataclass
class Host:
    name: str
    label: str
    backend: str
    cost_per_hour: float = 0.0
    cost_unit: str = ""
    budget: float | None = None
    #: hard limit for one session of a rented host, in hours
    max_hours: float | None = None
    #: jobs at once (each job is one or more models, see grid)
    slots: int = 1
    #: start no job while the host's 1-minute load average is at or above this
    max_load: float | None = None
    #: memory to leave free for the system and the evaluation, in GB
    reserve_gb: float = 6.0
    #: whether models that are not installed may be pulled there
    pull: bool = False
    #: backend options: work_dir, python, ssh_target, ssh_key, path_prepend, env (all);
    #: session, gpu, gpu_gb, colab_bin (colab)
    options: dict = field(default_factory=dict)

    @property
    def free(self) -> bool:
        return not self.cost_per_hour

    @property
    def windows(self) -> bool:
        return self.backend == "windows"

    def path(self, *parts: str) -> str:
        """A path on the host, under its work directory."""
        if self.windows:
            return str(PureWindowsPath(self.root, *parts))
        return str(PurePosixPath(self.root, *parts))

    @property
    def root(self) -> str:
        default = {"colab": "/content/omega", "local": str(state_dir().parent / "work" / self.name),
                   "ssh": "omega-work"}.get(self.backend)
        root = self.options.get("work_dir") or default
        if not root:
            raise HostError(f"host {self.name}: set work_dir")
        if self.backend == "local":
            return str(Path(root).expanduser())
        # An ssh session starts in the home folder, and a quoted ~ is not expanded there.
        return (root[2:] or ".") if root.startswith("~/") and not self.windows else root

    @property
    def code_dir(self) -> str:
        return self.path("code")

    def out_dir(self, job: str) -> str:
        return self.path("out", job)

    @property
    def models_dir(self) -> str | None:
        """Where the host's Ollama keeps its models (``models_dir``; on Colab the grid's
        own folder): its free space decides which models may be pulled there."""
        if self.options.get("models_dir"):
            return self.options["models_dir"]
        return self.path("ollama_models") if self.backend == "colab" else None

    @property
    def python(self) -> str:
        windows = self.windows or (self.backend == "local" and os.name == "nt")
        return self.options.get("python") or ("python" if windows else "python3")

    @property
    def ledger_path(self) -> Path:
        return state_dir() / f"{self.name}.json"

    @property
    def ssh_key(self) -> Path:
        return Path(self.options.get("ssh_key") or
                    f"~/.ssh/id_ed25519_omega_{self.name}").expanduser()


_HOST_KEYS = {"label", "backend", "cost_per_hour", "cost_unit", "budget", "max_hours",
              "slots", "max_load", "reserve_gb", "pull", "options", *BACKENDS}


def load_hosts(path: Path | None = None) -> dict[str, Host]:
    p = path or user_config_path()
    if not p.exists():
        return {}
    try:
        with open(p, "rb") as f:
            raw = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise HostError(f"cannot read {p}: {e}") from e
    out = {}
    for name, h in (raw.get("hosts") or {}).items():
        if not isinstance(h, dict):
            raise HostError(f"{p}: [hosts.{name}] must be a table")
        unknown = set(h) - _HOST_KEYS
        if unknown:
            raise HostError(f"{p}: [hosts.{name}] has unknown keys: {', '.join(sorted(unknown))}")
        backend = h.get("backend", "colab")
        if backend not in BACKENDS:
            raise HostError(f"{p}: [hosts.{name}] backend must be one of {', '.join(BACKENDS)}")
        opts = dict(h.get(backend) or {})
        if backend in ("ssh", "windows") and not opts.get("ssh_target"):
            raise HostError(f"{p}: [hosts.{name}.{backend}] needs ssh_target")
        if backend == "windows" and not opts.get("work_dir"):
            raise HostError(f"{p}: [hosts.{name}.windows] needs work_dir (e.g. 'V:\\\\omega')")

        def num(key, default=None):
            v = h.get(key)
            return default if v is None else float(v)
        out[name] = Host(name=name, label=str(h.get("label") or name), backend=backend,
                         cost_per_hour=num("cost_per_hour", 0.0),
                         cost_unit=str(h.get("cost_unit") or ""), budget=num("budget"),
                         max_hours=num("max_hours"), slots=int(h.get("slots") or 1),
                         max_load=num("max_load"), reserve_gb=num("reserve_gb", 6.0),
                         pull=bool(h.get("pull", backend == "colab")), options=opts)
    return out


def load_host(name: str, path: Path | None = None) -> Host:
    hosts = load_hosts(path)
    if name not in hosts:
        where = path or user_config_path()
        known = ", ".join(sorted(hosts)) or "none"
        raise HostError(f"no host {name!r} in {where} (configured: {known}); see "
                        f"scripts/omega-config.example.toml")
    return hosts[name]


# ---------------------------------------------------------------- ledger

def read_ledger(host: Host) -> dict:
    try:
        return json.loads(host.ledger_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"sessions": []}


def write_ledger(host: Host, data: dict) -> None:
    host.ledger_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = host.ledger_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    tmp.replace(host.ledger_path)


def open_session(host: Host, now: float | None = None) -> None:
    data = read_ledger(host)
    if not any(s.get("end") is None for s in data["sessions"]):
        data["sessions"].append({"start": time.time() if now is None else now, "end": None})
        write_ledger(host, data)


def close_session(host: Host, now: float | None = None) -> None:
    data = read_ledger(host)
    for s in data["sessions"]:
        if s.get("end") is None:
            s["end"] = time.time() if now is None else now
    write_ledger(host, data)


def session_open(host: Host) -> float | None:
    """Start time of the open session, if any."""
    return next((s["start"] for s in read_ledger(host)["sessions"] if s.get("end") is None),
                None)


def set_session_rate(host: Host, rate: float) -> None:
    """Record the provider's measured hourly rate on the open session."""
    data = read_ledger(host)
    for sess in data["sessions"]:
        if sess.get("end") is None and sess.get("rate") != rate:
            sess["rate"] = rate
            write_ledger(host, data)
            return


def hours_used(host: Host, now: float | None = None) -> float:
    now = time.time() if now is None else now
    return sum(((s.get("end") or now) - s["start"]) / 3600 for s in read_ledger(host)["sessions"])


def spent(host: Host, now: float | None = None) -> float:
    """Units used by the host's sessions: hours times the measured rate where known."""
    now = time.time() if now is None else now
    return sum(((s.get("end") or now) - s["start"]) / 3600 * (s.get("rate") or host.cost_per_hour)
               for s in read_ledger(host)["sessions"])


def over_budget(host: Host, now: float | None = None) -> bool:
    return host.budget is not None and spent(host, now) >= host.budget


# ---------------------------------------------------------------- connections

def colab_bin(host: Host) -> str:
    b = host.options.get("colab_bin")
    if b:
        return str(Path(b).expanduser())
    return shutil.which("colab") or str(Path.home() / ".local" / "bin" / "colab")


_cert_files: dict[str, str | None] = {}


def colab_cert_file(host: Host) -> str | None:
    """A CA bundle for the ``colab`` command line's WebSocket connection (``colab ssh``).

    Its Python (a uv or pipx tool environment) may not find the system's certificates;
    its other commands bring their own (certifi), but the WebSocket library does not
    use them and fails with CERTIFICATE_VERIFY_FAILED. So the proxy gets certifi's file
    from the command line's own Python as SSL_CERT_FILE (``ssl_cert_file`` overrides)."""
    if host.options.get("ssl_cert_file"):
        return str(Path(host.options["ssl_cert_file"]).expanduser())
    if os.environ.get("SSL_CERT_FILE"):
        return None
    exe = colab_bin(host)
    if exe not in _cert_files:
        found = None
        try:
            first = Path(exe).read_text(errors="replace").splitlines()[0]
            if first.startswith("#!"):
                python = first[2:].strip().split()[0]
                out = subprocess.run([python, "-c", "import certifi; print(certifi.where())"],
                                     capture_output=True, text=True, timeout=30)
                path = out.stdout.strip()
                found = path if out.returncode == 0 and Path(path).is_file() else None
        except (OSError, IndexError, subprocess.TimeoutExpired):
            pass
        _cert_files[exe] = found
    return _cert_files[exe]


def ssh_base(host: Host, shared_only: bool = False) -> list[str]:
    """ssh arguments up to (and including) the destination. ``shared_only``: to a Colab
    host only through the connection the dispatcher holds open, never a new one."""
    if shared_only and host.backend == "colab":
        # Without that connection ssh falls back to the ProxyCommand: one that fails, not
        # `colab ssh`, which would create a runtime for a session that has just ended.
        return ["ssh", "-o", "BatchMode=yes", "-o", "ControlMaster=no",
                "-o", f"ControlPath={control_path(host)}", "-o", "ProxyCommand=false",
                "root@colab"]
    common = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=20",
              "-o", "ServerAliveCountMax=6", "-o", "ConnectTimeout=30"]
    if host.backend == "colab":
        key = str(host.ssh_key)
        session = host.options.get("session", host.name)
        cert = colab_cert_file(host)
        proxy = " ".join(shlex.quote(x) for x in
                         (["env", f"SSL_CERT_FILE={cert}"] if cert else [])
                         + [colab_bin(host), "ssh", "--proxy-mode", "-s", session, "-i", key])
        known = str(state_dir() / f"{host.name}.known_hosts")
        # Every Colab runtime is a new machine with a new host key; the connection itself
        # is authenticated by the colab proxy, so the key is accepted on first use.
        # Colab allows one ssh connection per runtime at a time ("Already-active SSH
        # session", HTTP 429): every connection to it (dispatcher, status, a shell)
        # shares one master connection.
        return common + ["-i", key, "-o", "IdentitiesOnly=yes",
                         "-o", f"UserKnownHostsFile={known}", "-o", f"ProxyCommand={proxy}",
                         "-o", "StrictHostKeyChecking=accept-new",
                         "-o", "ControlMaster=auto", "-o", f"ControlPath={control_path(host)}",
                         "-o", "ControlPersist=600", "root@colab"]
    key = ["-i", str(host.ssh_key), "-o", "IdentitiesOnly=yes"] \
        if host.options.get("ssh_key") else []
    return common + key + [host.options["ssh_target"]]


def control_path(host: Host) -> str:
    """The socket of the shared ssh connection to a host (short: sockets have a length
    limit of about 100 characters)."""
    state_dir().mkdir(parents=True, exist_ok=True)
    return str(state_dir() / f"cm-{host.name}")


def close_master(host: Host) -> None:
    """End the shared ssh connection (before the host goes away)."""
    if os.path.exists(control_path(host)):
        subprocess.run(["ssh", "-o", f"ControlPath={control_path(host)}", "-O", "exit",
                        "root@colab"], capture_output=True, timeout=30)


def require_alive(host: Host) -> None:
    """``colab ssh`` creates a new runtime when the session does not exist: a lost or
    stopped host must never come back that way, unnoticed and billed. So every
    connection to a Colab host first makes sure Colab lists the session. The session can
    still end between this check and the connection (on 2026-12-26 `grid status --watch`
    made a runtime without a GPU that way): what only looks on uses ``shared_only``
    connections, and ``colab_new`` uses no session with other hardware."""
    if host.backend != "colab":
        return
    alive = colab_session_alive(host)
    if alive is not True:
        session = host.options.get("session", host.name)
        raise HostError(f"colab session {session} is not running"
                        + ("" if alive is False else " (cannot list the sessions)")
                        + "; not connecting (that would start a new runtime)")


def run(host: Host, script: str, check: bool = True, timeout: float | None = 600,
        shared_only: bool = False) -> subprocess.CompletedProcess:
    """Run a script on the host and capture its output: bash on Linux and macOS (this
    machine included), PowerShell on Windows (copied there as a file first: a long
    script does not fit a Windows command line). ``shared_only``: see ``ssh_base``."""
    if host.backend == "local":
        p = subprocess.run(["bash", "-s"], input=script.encode(), capture_output=True,
                           timeout=timeout)
    elif host.windows:
        name = f"omega-{os.getpid()}-{time.monotonic_ns()}.ps1"
        with tempfile.TemporaryDirectory() as d:
            local = Path(d) / name
            local.write_text(script, encoding="utf-8-sig")
            remote_tmp = host.path("tmp")
            subprocess.run(ssh_base(host) + [f'if not exist "{remote_tmp}" mkdir "{remote_tmp}"'],
                           capture_output=True, timeout=timeout)
            dest = host.path("tmp", name).replace("\\", "/")
            cp = subprocess.run(["scp", "-q", "-o", "BatchMode=yes", str(local),
                                 f"{host.options['ssh_target']}:{dest}"],
                                capture_output=True, timeout=timeout)
            if cp.returncode:
                raise HostError(f"copying a script to {host.name} failed: "
                                f"{cp.stderr.decode(errors='replace')[-300:]}")
        ps = host.path("tmp", name)
        p = subprocess.run(ssh_base(host) + [
            f'powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "{ps}" '
            f'& del "{ps}"'], capture_output=True, timeout=timeout)
    else:
        if not (shared_only and host.backend == "colab"):
            require_alive(host)
        p = subprocess.run(ssh_base(host, shared_only) + ["bash", "-s"], input=script.encode(),
                           capture_output=True, timeout=timeout)
    if check and p.returncode != 0:
        err = (p.stderr or b"").decode(errors="replace")[-500:]
        raise HostError(f"command failed ({p.returncode}) on {host.name}: {err.strip()}")
    return p


def text(p: subprocess.CompletedProcess) -> str:
    return (p.stdout or b"").decode(errors="replace").replace("\r", "").strip()


def ensure_key(host: Host) -> None:
    if host.backend != "colab":
        return
    key = host.ssh_key
    if not key.exists():
        key.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C",
                        f"omega host {host.name}", "-f", str(key)], check=True)


# ---------------------------------------------------------------- colab life cycle

_RETRY = ("503", "502", "504", "timed out", "timeout", "unavailable", "try again",
          "allocation refused", "precondition failed")
_FATAL = ("401", "403", "429", "quota", "compute units", "not eligible", "permission")


class Unavailable(HostError):
    """The provider has no machine of this kind free right now; try again later."""

    def __init__(self, message: str, refused: bool = False):
        super().__init__(message)
        self.refused = refused


def colab_new(host: Host, tries: int = 6, log=print, pause: float = 30.0) -> None:
    session = host.options.get("session", host.name)
    gpu = host.options.get("gpu", "G4")
    for attempt in range(1, tries + 1):
        # There may be a session already; and an attempt that ran out of time may still
        # have created the runtime.
        if colab_session_alive(host):
            hardware = colab_hardware(host)
            if hardware is None or hardware.upper() == gpu.upper():
                log(f"colab session {session} exists")
                return
            log(f"colab session {session} has {hardware}, not {gpu}: stopping it")
            down(host, log=log)
        args = ["new", "-s", session, "--gpu", gpu]
        if host.options.get("high_mem"):
            args.append("--high-mem")
        log(f"$ {colab_bin(host)} {' '.join(args)}  (attempt {attempt} of {tries})")
        p = colab(host, args,
                  # The command line's own quick retries (3, after 10, 20 and 40 s):
                  # a freed GPU is often taken again within minutes.
                  env={**os.environ, "COLAB_CLI_ASSIGN_RETRIES":
                       str(host.options.get("assign_retries", 3))})
        out = (p.stdout + p.stderr).strip()
        if p.returncode == 0:
            log(out[-400:])
            return
        low = out.lower()
        if any(x in low for x in _FATAL):
            raise HostError(f"colab refused the {gpu} runtime: {out[-400:]}")
        if not any(x in low for x in _RETRY):
            raise HostError(f"colab new failed: {out[-400:]}")
        refused = "allocation refused" in low or "precondition failed" in low
        if attempt == tries:
            if refused:
                raise Unavailable(
                    f"colab refused {gpu} allocation (active session or capacity limit)",
                    refused=True)
            raise Unavailable(f"no {gpu} runtime available ({tries} attempts)")
        wait = min(120.0, pause * attempt)
        log(f"  not available now; trying again in {wait:.0f} s")
        time.sleep(wait)


# Time limits of the colab command line's calls. Without one, a call that hangs (a
# `colab sessions` hung 4.5 h on 2026-12-06) stops the dispatcher: it collects no
# results and stops no rented host, and the runtimes release themselves after 120
# min, losing their work. `new` includes the command line's own assignment retries.
COLAB_TIMEOUTS = {"sessions": 120.0, "usage": 120.0, "stop": 180.0, "new": 900.0}


def colab(host: Host, args: list[str], env: dict | None = None) -> subprocess.CompletedProcess:
    """Run the colab command line with a time limit. A call that runs out of time is
    ended and comes back as a failed call (exit status 124, "timed out" in stderr)."""
    limit = COLAB_TIMEOUTS.get(args[0], 300.0)
    try:
        return subprocess.run([colab_bin(host)] + args, capture_output=True, text=True,
                              timeout=limit, env=env)
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        return subprocess.CompletedProcess(e.cmd, 124, out,
                                           f"colab {args[0]} timed out after {limit:g} s")


def colab_session_alive(host: Host, orphans: bool = False) -> bool | None:
    """Whether Colab still lists the session: True, False, or None (cannot tell).

    ``colab sessions`` prints one line per runtime, ``[NAME] ENDPOINT | Hardware: ...``,
    with ``[?]`` for a runtime the command line has no local name for. ``orphans``
    counts those too: after a stop, any unnamed runtime may still be ours."""
    session = host.options.get("session", host.name)
    p = colab(host, ["sessions"])
    if p.returncode != 0:
        return None
    names = [f"[{session}] "] + (["[?] "] if orphans else [])
    return any(line.strip().startswith(n) for line in p.stdout.splitlines() for n in names)


def colab_hardware(host: Host) -> str | None:
    """The hardware ``colab sessions`` lists for the session ("L4", "CPU", ...), or None
    (not listed, or cannot tell)."""
    p = colab(host, ["sessions"])
    name = f"[{host.options.get('session', host.name)}] "
    for line in p.stdout.splitlines() if p.returncode == 0 else []:
        if line.strip().startswith(name):
            m = re.search(r"\| Hardware: ([^|]+)", line)
            return m.group(1).strip() if m else None
    return None


def colab_setup_script(host: Host) -> str:
    """Prepare a Colab runtime: packages, the pinned Ollama, and the Ollama server. It
    fails at once on a runtime without a GPU."""
    url = f"https://github.com/ollama/ollama/releases/download/{OLLAMA_VERSION}/{OLLAMA_ASSET}"
    root, models = host.root, host.path("ollama_models")
    gpu = host.options.get("gpu", "G4")
    return f"""set -euo pipefail
if ! nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; then
  echo "this runtime has no working GPU (asked for: {gpu})" >&2
  exit 1
fi
mkdir -p {root} {models}
export DEBIAN_FRONTEND=noninteractive
need=""
for t in bwrap clang++ zstd curl; do command -v $t >/dev/null || need=1; done
if [ -n "$need" ]; then
  apt-get update -qq && apt-get install -y -qq bubblewrap clang zstd curl >/dev/null
fi
if [ "$(ollama --version 2>/dev/null | grep -o '[0-9][0-9.]*' | head -1)" != "{OLLAMA_VERSION.lstrip('v')}" ]; then
  curl -fsSL -o {root}/{OLLAMA_ASSET} {shlex.quote(url)}
  echo "{OLLAMA_SHA256}  {root}/{OLLAMA_ASSET}" | sha256sum -c -
  tar --zstd -xf {root}/{OLLAMA_ASSET} -C /usr/local
  rm -f {root}/{OLLAMA_ASSET}
fi
if ! curl -fs http://127.0.0.1:11434/api/tags >/dev/null; then
  OLLAMA_HOST=127.0.0.1:11434 OLLAMA_MODELS={models} OLLAMA_FLASH_ATTENTION=1 \\
  OLLAMA_LOAD_TIMEOUT=15m OLLAMA_MAX_LOADED_MODELS=16 OLLAMA_NUM_PARALLEL=1 \\
  OLLAMA_KEEP_ALIVE=30m setsid nohup ollama serve > {root}/ollama.log 2>&1 &
  for i in $(seq 60); do curl -fs http://127.0.0.1:11434/api/tags >/dev/null && break; sleep 2; done
fi
touch {root}/HEARTBEAT
{watchdog_start(host)}
"""


def watchdog_start(host: Host) -> str:
    """Shell lines that install and (re)start the dead-man's switch on a Colab runtime
    (scripts/colab-watchdog.sh): it releases the runtime when the dispatcher has not
    touched ROOT/HEARTBEAT for ``orphan_minutes`` of the [rented] policy."""
    from .spending import load_policy
    minutes = int(round(load_policy().orphan_minutes))
    body = (Path(__file__).resolve().parent.parent / "scripts" / "colab-watchdog.sh").read_text(
        encoding="utf-8")
    root = host.root
    q = shlex.quote
    return f"""cat > {q(root)}/colab-watchdog.sh <<'OMEGA_WATCHDOG_EOF'
{body}OMEGA_WATCHDOG_EOF
[ -e {q(root)}/watchdog.pid ] && kill "$(cat {q(root)}/watchdog.pid)" 2>/dev/null || true
setsid nohup bash {q(root)}/colab-watchdog.sh {q(root)} {minutes} > /dev/null 2>&1 < /dev/null &
echo "watchdog: releases this runtime after {minutes} min without the dispatcher"
"""


def up(host: Host, log=print, tries: int = 6) -> None:
    """Start a rented host (Colab) and prepare it; other hosts are always there.
    ``tries``: attempts while the provider has no machine free (Unavailable)."""
    if host.backend != "colab":
        return
    ensure_key(host)
    if over_budget(host):
        raise HostError(f"the budget of {host.budget:g} {host.cost_unit} for {host.name} "
                        f"is spent ({spent(host):.1f}); raise it in {user_config_path()}")
    colab_new(host, tries=tries, log=log)
    open_session(host)
    try:
        log(f"preparing {host.name} ...")
        log(text(run(host, colab_setup_script(host), timeout=1800)))
    except BaseException:
        # A host that cannot be used must not keep costing money.
        log(f"preparing {host.name} failed: stopping it")
        down(host, log=log)
        raise


def down(host: Host, log=print, tries: int = 3) -> None:
    """Stop a rented host and make sure it is gone: a forgotten runtime keeps costing."""
    if host.backend != "colab":
        return
    session = host.options.get("session", host.name)
    try:
        close_master(host)
    except (OSError, subprocess.TimeoutExpired):
        pass
    for attempt in range(1, tries + 1):
        p = colab(host, ["stop", "-s", session])
        log((p.stdout + p.stderr).strip() or f"colab stop -s {session}")
        alive = colab_session_alive(host, orphans=True)
        if alive is False:
            close_session(host)
            (state_dir() / f"{host.name}.known_hosts").unlink(missing_ok=True)
            log(f"colab session {session} is gone; nothing of it costs anything any more")
            return
        log(f"  session {session} still listed (attempt {attempt} of {tries})"
            if alive else "  cannot list the Colab sessions to confirm the stop")
        time.sleep(10)
    raise HostError(f"colab session {session} may STILL RUN and cost compute units: check "
                    f"`colab sessions` and stop it (colab stop -s {session}, or in the Colab "
                    f"web UI under Manage sessions)")


# ---------------------------------------------------------------- code and jobs

def archive(repo: Path, rev: str = "HEAD") -> tuple[str, bytes]:
    """The committed code at ``rev`` as a tar archive (``git archive``: the working
    tree's edits do not travel) and its short commit."""
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", rev],
                            capture_output=True, text=True, check=True).stdout.strip()
    data = subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", rev],
                          capture_output=True, check=True).stdout
    return commit, data


def upload_code(host: Host, repo: Path, rev: str = "HEAD", log=print) -> str:
    """Replace the host's copy of the code with the committed code at ``rev``."""
    commit, data = archive(repo, rev)
    code = host.code_dir
    if host.backend == "local":
        shutil.rmtree(code, ignore_errors=True)
        Path(code).mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(data)) as t:
            t.extractall(code, filter="data")
        (Path(code) / "COMMIT").write_text(commit + "\n", encoding="utf-8")
    elif host.windows:
        p = subprocess.run(ssh_base(host) + [
            f'(if exist "{code}" rmdir /s /q "{code}") & mkdir "{code}" '
            f'& tar -xf - -C "{code}" & echo {commit}> "{code}\\COMMIT"'],
            input=data, capture_output=True, timeout=600)
        if p.returncode:
            raise HostError(f"copying the code to {host.name} failed: "
                            f"{p.stderr.decode(errors='replace')[-300:]}")
        # Files written over ssh belong to the Administrators group; the sandbox, which
        # runs without elevation, could not add its access entries to them.
        run(host, f'icacls "{host.root}" /setowner "$env:USERNAME" /T /Q /C | Out-Null')
    else:
        require_alive(host)
        p = subprocess.run(ssh_base(host) + [
            f"rm -rf {shlex.quote(code)} && mkdir -p {shlex.quote(code)} && "
            f"tar -x -C {shlex.quote(code)} && echo {commit} > {shlex.quote(code)}/COMMIT"],
            input=data, capture_output=True, timeout=600)
        if p.returncode:
            raise HostError(f"copying the code to {host.name} failed: "
                            f"{p.stderr.decode(errors='replace')[-300:]}")
    log(f"code at {commit} copied to {host.name}:{code}")
    return commit


def probe(host: Host) -> dict:
    """What the host can take now (``omega probe`` there): cores, load, free memory,
    GPU memory, installed models, and whether another benchmark runs."""
    md = host.models_dir
    if host.backend == "local":
        p = subprocess.run([host.python, "-m", "omega_transform", "probe"]
                           + (["--models-dir", md] if md else []), cwd=host.code_dir,
                           capture_output=True, timeout=120)
    elif host.windows:
        p = subprocess.run(ssh_base(host) + [
            f'cd /d "{host.code_dir}" && {host.python} -m omega_transform probe'
            + (f' --models-dir "{md}"' if md else "")],
            capture_output=True, timeout=120)
    else:
        p = run(host, f"cd {shlex.quote(host.code_dir)} && {host.python} -m omega_transform "
                      "probe" + (f" --models-dir {shlex.quote(md)}" if md else ""),
                check=False, timeout=120)
    if p.returncode:
        raise HostError(f"probing {host.name} failed: "
                        f"{(p.stderr or b'').decode(errors='replace')[-300:]}")
    try:
        return json.loads(text(p).splitlines()[-1])
    except (ValueError, IndexError) as e:
        raise HostError(f"probing {host.name}: unexpected answer {text(p)[-200:]!r}") from e


#: disk space a job leaves free besides its models (runs, logs, the system), in GB
DISK_RESERVE_GB = 25.0


#: Key of a stand-in for a run that is already done (``grid.done_markers``).
DONE_MARKER = "omega_done_marker"


def start_job(host: Host, job: str, models: list[str], examples: list[str],
              bench_args: list[str], log=print, sizes: dict[str, float] | None = None,
              done: dict[str, str] | None = None) -> None:
    """Start a job (the models on the examples, ``scripts/remote-bench``) on the host,
    detached: it survives this connection and, on Windows, sign-outs. ``done``
    ({file name: JSON}) goes into the job's results folder first: stand-ins for the
    runs already done, which the job then skips."""
    out = host.out_dir(job)
    done = done or {}
    for name in done:
        if not re.fullmatch(r"[A-Za-z0-9._:-]+\.json", name):
            raise HostError(f"unexpected result file name: {name!r}")
    spec = {"models": models, "examples": examples, "args": bench_args, "label": host.label,
            "path_prepend": host.options.get("path_prepend") or [],
            "env": host.options.get("env") or {}, "python": host.python,
            "pull": host.pull, "reserve_gb": host.reserve_gb,
            # Models are pulled in batches that fit the disk; on a rented host, whose disk
            # goes with it, a batch is removed again once it is benchmarked.
            "sizes": {m: sizes[m] for m in models if sizes and sizes.get(m)},
            "models_dir": host.models_dir, "disk_reserve_gb": DISK_RESERVE_GB,
            "remove_after": host.backend == "colab"}
    spec_json = json.dumps(spec)
    if host.backend == "local":
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "job.json").write_text(spec_json, encoding="utf-8")
        (Path(out) / "results").mkdir(exist_ok=True)
        for name, data in done.items():
            (Path(out) / "results" / name).write_text(data, encoding="utf-8")
        log_file = open(Path(out) / "remote-bench.log", "ab")
        env = {**os.environ, **spec["env"], "OMEGA_REMOTE_OUT": out,
               "OMEGA_HOST_LABEL": host.label, "PYTHON": host.python}
        subprocess.Popen(["bash", "scripts/remote-bench.sh", "--job", f"{out}/job.json"],
                         cwd=host.code_dir, stdout=log_file, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, env=env, start_new_session=True)
        log_file.close()
    elif host.windows:
        # Without a byte order mark (Set-Content -Encoding UTF8 writes one): Python's
        # json reading would not take the file.
        win_done = "".join(
            f"[IO.File]::WriteAllText((Join-Path $out 'results\\{name}'), @'\n{data}\n'@)\n"
            for name, data in done.items())
        script = f"""$ErrorActionPreference = 'Stop'
$out = '{out}'
New-Item -ItemType Directory -Force $out | Out-Null
Set-Content -Encoding UTF8 (Join-Path $out 'job.json') @'
{spec_json}
'@
New-Item -ItemType Directory -Force (Join-Path $out 'results') | Out-Null
{win_done}$me = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$cmd = 'powershell -NoProfile -ExecutionPolicy Bypass -File "{host.code_dir}\\scripts\\remote-bench.ps1" -Job "' + $out + '\\job.json" > "' + $out + '\\remote-bench.log" 2>&1'
$action = New-ScheduledTaskAction -Execute 'cmd.exe' -Argument ('/c ' + $cmd) -WorkingDirectory '{host.code_dir}'
$principal = New-ScheduledTaskPrincipal -UserId $me -LogonType S4U -RunLevel Highest
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName '{WINDOWS_TASK}' -Action $action -Principal $principal -Settings $settings -Force | Out-Null
icacls "{host.root}" /setowner "$env:USERNAME" /T /Q /C | Out-Null
Start-ScheduledTask -TaskName '{WINDOWS_TASK}'
"started task {WINDOWS_TASK}"
"""
        log(text(run(host, script)))
    else:
        q = shlex.quote
        posix_done = "".join(f"cat > {q(out)}/results/{name} <<'OMEGA_DONE_EOF'\n{data}\n"
                             "OMEGA_DONE_EOF\n" for name, data in done.items())
        script = f"""set -e
mkdir -p {q(out)}
cat > {q(out)}/job.json <<'OMEGA_JOB_EOF'
{spec_json}
OMEGA_JOB_EOF
mkdir -p {q(out)}/results
{posix_done}out=$(cd {q(out)} && pwd)
cd {q(host.code_dir)}
apart=(setsid)  # a session of its own; macOS has no setsid command
command -v setsid > /dev/null || apart=({q(host.python)} -c \\
  'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])')
"${{apart[@]}}" nohup env OMEGA_REMOTE_OUT="$out" OMEGA_HOST_LABEL={q(host.label)} \\
  PYTHON={q(host.python)} bash scripts/remote-bench.sh --job "$out"/job.json \\
  > "$out"/remote-bench.log 2>&1 < /dev/null &
echo "started (pid $!)"
"""
        log(text(run(host, script)))


def job_state(host: Host, job: str) -> str:
    """"done", "running", "lost" (neither finished nor running) or "gone" (the host)."""
    out = host.out_dir(job)
    if host.backend == "local":
        if (Path(out) / "DONE").exists():
            return "done"
        try:
            os.kill(int((Path(out) / "PID").read_text().strip()), 0)
            return "running"
        except (OSError, ValueError):
            return "lost"
    if host.windows:
        p = run(host, f"""if (Test-Path '{out}\\DONE') {{ 'done' }}
elseif ((Get-ScheduledTask -TaskName '{WINDOWS_TASK}' -ErrorAction SilentlyContinue).State -eq 'Running') {{ 'running' }}
else {{ 'lost' }}""", check=False)
        return text(p) or "unreachable"
    try:
        require_alive(host)
    except HostError:
        return "gone"
    q = shlex.quote(out)
    # The dispatcher's heartbeat for the runtime's watchdog (scripts/colab-watchdog.sh)
    beat = f"touch {shlex.quote(host.path('HEARTBEAT'))} 2>/dev/null; " \
        if host.backend == "colab" else ""
    p = run(host, beat + f"""if [ -e {q}/DONE ]; then echo done
elif [ -e {q}/PID ] && kill -0 "$(cat {q}/PID)" 2>/dev/null; then echo running
else echo lost; fi""", check=False)
    if p.returncode:
        # e.g. Colab's "Already-active SSH session" (HTTP 429): the caller decides
        raise HostError((p.stderr or b"").decode(errors="replace")[-300:].strip() or
                        f"ssh failed ({p.returncode})")
    return text(p) or "unreachable"


def stop_job(host: Host, job: str) -> None:
    """No new runs start in the job; the running ones finish."""
    out = host.out_dir(job)
    if host.backend == "local":
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "STOP").touch()
    elif host.windows:
        run(host, f"New-Item -ItemType File -Force '{out}\\STOP' | Out-Null", check=False)
    else:
        run(host, f"mkdir -p {shlex.quote(out)} && touch {shlex.quote(out)}/STOP", check=False)


def unload_models(host: Host, models: list[str]) -> None:
    """Drop the models from the host's Ollama at once (keep_alive 0), freeing its GPU
    and memory: for a paused host, which should not hold them until they expire."""
    if host.windows:
        script = "".join(
            "try { Invoke-RestMethod -Method Post -ContentType 'application/json' "
            "-Uri http://127.0.0.1:11434/api/generate -Body '"
            + json.dumps({"model": m, "keep_alive": 0}).replace("'", "''")
            + "' -TimeoutSec 60 | Out-Null } catch {}\n" for m in models)
    else:
        script = "".join(
            "curl -fs -m 60 -X POST http://127.0.0.1:11434/api/generate -d "
            + shlex.quote(json.dumps({"model": m, "keep_alive": 0})) + " >/dev/null || true\n"
            for m in models)
    run(host, script, check=False, timeout=180)


#: PowerShell: ``Find-Job`` returns the running processes of the job in the folder $out it
#: has not returned before. Those are the ones that name the folder in their command line
#: and all they started, which may not name it (``ollama pull MODEL``), found by their
#: parent's id, also when that parent has ended. Windows gives the id of an ended process
#: to a new one, so a child counts only if it started after its parent, and not if its
#: parent's id belongs to another process now. An Ollama server is left alone, even one
#: that a command of the job started: others may use it by now.
_FIND_JOB = r"""$job = @{}
$file = Get-Item (Join-Path $out 'PID') -ErrorAction SilentlyContinue
if ($file) {  # the job's script, which may have ended
  $id = (Get-Content $file.FullName) -as [uint32]
  if ($id) { $job[$id] = $file.LastWriteTime }
}
function Test-Job($p, $now) {
  if ($p.Name -eq 'ollama app.exe' -or $p.CommandLine -match 'ollama(\.exe)?"?\s+serve\b') { return $false }
  if ($p.CommandLine -and $p.CommandLine.Contains($out + '\')) { return $true }
  $parent = $p.ParentProcessId
  return $job.ContainsKey($parent) -and $p.CreationDate -ge $job[$parent] -and
    (-not $now.ContainsKey($parent) -or $now[$parent] -eq $job[$parent])
}
function Find-Job {
  $all = @(Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID })
  $now = @{}
  foreach ($p in $all) { $now[$p.ProcessId] = $p.CreationDate }
  do {
    $more = @($all | Where-Object { $job[$_.ProcessId] -ne $_.CreationDate -and (Test-Job $_ $now) })
    foreach ($p in $more) { $job[$p.ProcessId] = $p.CreationDate; $p }
  } while ($more.Count)
}
"""


def kill_job(host: Host, job: str) -> None:
    """End the job now, with all its processes, a model download included: the job script's
    process group on Linux and macOS, the scheduled task and the job's process tree on
    Windows. Writes DONE with the code "killed" so the job does not look lost."""
    out = host.out_dir(job)
    if host.backend == "local":
        (Path(out)).mkdir(parents=True, exist_ok=True)
        (Path(out) / "STOP").touch()
        try:
            pid = int((Path(out) / "PID").read_text().strip())
            os.killpg(pid, signal.SIGKILL)
        except (OSError, ValueError):
            pass
        (Path(out) / "DONE").write_text("killed\n")
        return
    if host.windows:
        # Found before the task is stopped, which ends the script but not what it started;
        # then again, for what they started in the meantime.
        run(host, f"$out = '{out}'\n{_FIND_JOB}" + f"""
New-Item -ItemType File -Force '{out}\\STOP' | Out-Null
$found = @(Find-Job)
Stop-ScheduledTask -TaskName '{WINDOWS_TASK}' -ErrorAction SilentlyContinue
Set-Content -Encoding ASCII '{out}\\DONE' 'killed'
for ($i = 0; $found.Count -and $i -lt 10; $i++) {{
  $found | ForEach-Object {{ Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }}
  $found = @(Find-Job)
}}
Remove-Item -ErrorAction SilentlyContinue '{out}\\PID'
""", check=False)
        return
    q = shlex.quote(out)
    run(host, f"""touch {q}/STOP
if [ -e {q}/PID ]; then kill -KILL -- -"$(cat {q}/PID)" 2>/dev/null || kill -KILL "$(cat {q}/PID)" 2>/dev/null; fi
rm -f {q}/PID; echo killed > {q}/DONE
for p in $(pgrep -f {shlex.quote(out + "/")}); do [ "$p" != $$ ] && [ "$p" != $PPID ] && kill -KILL "$p" 2>/dev/null; done
true""", check=False)


def fetch(host: Host, job: str) -> dict[str, bytes]:
    """The job's result files, model check, markers and logs: {relative path: bytes}.
    Run directories (large) stay on the host."""
    out = host.out_dir(job)
    if host.backend == "local":
        base = Path(out)
        files = {}
        for p in base.rglob("*"):
            rel = p.relative_to(base).as_posix()
            if p.is_file() and not rel.startswith(("runs/", "tmp/", "tests/")):
                files[rel] = p.read_bytes()
        return files
    if host.windows:
        cmd = [f'tar -c -C "{out}" --exclude=runs --exclude=tmp --exclude=tests .']
    else:
        require_alive(host)
        cmd = [f"tar -c -C {shlex.quote(out)} --exclude=runs --exclude=tmp --exclude=tests ."]
    p = subprocess.run(ssh_base(host) + cmd, capture_output=True, timeout=600)
    if p.returncode:
        raise HostError(f"copying results from {host.name} failed: "
                        f"{p.stderr.decode(errors='replace')[-300:]}")
    files = {}
    with tarfile.open(fileobj=io.BytesIO(p.stdout)) as t:
        for m in t.getmembers():
            rel = m.name.removeprefix("./")
            if m.isfile() and ".." not in Path(rel).parts and not rel.startswith("/"):
                files[rel] = t.extractfile(m).read()
    return files


def sync(host: Host, job: str, dest: Path, keep: Path, log=print) -> list[str]:
    """Copy the job's new result files into ``dest`` (the results folder) and the rest
    (model check, logs) into ``keep``. Returns the names of the new results."""
    dest.mkdir(parents=True, exist_ok=True)
    keep.mkdir(parents=True, exist_ok=True)
    new = []
    for rel, data in fetch(host, job).items():
        if rel.startswith("results/") and rel.endswith(".json"):
            if DONE_MARKER.encode() in data[:200]:
                continue  # a stand-in placed by start_job, not a result
            target = dest / Path(rel).name
            if not target.exists():
                target.write_bytes(data)
                new.append(target.name)
        else:
            target = keep / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    if new:
        log(f"{host.name}: {len(new)} new result(s)")
    return new


def status(host: Host, log=print) -> None:
    used = hours_used(host)
    line = f"{host.name}: {host.label} ({host.backend})"
    if host.cost_per_hour:
        line += f"; {used:.2f} h used, {spent(host):.1f} {host.cost_unit}"
        if host.budget is not None:
            line += f" of a budget of {host.budget:g}"
    log(line)
    if host.backend == "colab":
        for args in (["sessions"], ["usage"]):
            p = colab(host, args)
            log((p.stdout + p.stderr).strip())


def main(a) -> int:
    """``omega host ACTION NAME``: look at or stop a host by hand."""
    try:
        host = load_host(a.name)
        if host.backend == "colab" and not Path(colab_bin(host)).exists():
            raise HostError(f"the colab command line is not installed ({colab_bin(host)}): "
                            "uv tool install google-colab-cli, then sign in once with "
                            "`colab sessions`")
        if a.action == "status":
            status(host)
        elif a.action == "probe":
            upload_code(host, Path(a.repo).resolve())
            print(json.dumps(probe(host), indent=1))
        elif a.action == "up":
            up(host)
            upload_code(host, Path(a.repo).resolve())
        elif a.action == "down":
            down(host)
        elif a.action == "ssh":
            require_alive(host)
            return subprocess.call(ssh_base(host) + (a.command or []))
    except HostError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0
