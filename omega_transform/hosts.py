# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""Remote GPU hosts: run a whole benchmark on a rented machine.

A host is described in the user's own configuration file, never in the
repository: ``~/.config/omega/config.toml`` (or ``$OMEGA_USER_CONFIG``)::

    [hosts.colab-g4]
    label = "Google Colab G4 (RTX PRO 6000, 96 GB)"
    backend = "colab"
    cost_per_hour = 10.05
    cost_unit = "Colab compute units"
    budget = 1800
    [hosts.colab-g4.colab]
    session = "omega-g4"
    gpu = "G4"
    ssh_key = "~/.ssh/id_ed25519_colab"

The benchmark runs on the host itself: Ollama, the model requests and the
evaluation of candidate programs. This machine only starts the host, copies the
frozen code there, starts the run and copies the result files back. Backends:

- ``colab``: a Google Colab runtime, through Google's ``colab`` command line
  (``colab new``, ``colab ssh --proxy-mode`` as the ssh proxy, ``colab stop``).
- ``ssh``: any machine reachable with plain ssh (``ssh_target``); nothing is
  started or stopped.

Time on a host costs money: every session is written to a ledger
(``~/.local/state/omega/hosts/<name>.json``) and ``omega host watch`` stops the
run and the host once the configured budget is spent.
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

#: The Ollama release installed on hosts, checked against its sha256 before use.
OLLAMA_VERSION = "v0.40.21"
OLLAMA_ASSET = "ollama-linux-amd64.tar.zst"
OLLAMA_SHA256 = "cd138f8e33433ad7d5c227859e7dc04f6333e69fb1ad1729da5d972602064d7b"

#: Where things live on the host.
REMOTE_ROOT = "/content/omega"
REMOTE_CODE = f"{REMOTE_ROOT}/code"
REMOTE_OUT = f"{REMOTE_ROOT}/out"
REMOTE_MODELS = f"{REMOTE_ROOT}/ollama_models"
STOP_FILE = f"{REMOTE_OUT}/STOP"
DONE_FILE = f"{REMOTE_OUT}/DONE"

BACKENDS = ("colab", "ssh")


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
    #: hard limit for one session: ``watch`` stops the host after this many hours
    max_hours: float | None = None
    #: colab: session, gpu, ssh_key, colab_bin; ssh: ssh_target, ssh_key
    options: dict = field(default_factory=dict)

    @property
    def ledger_path(self) -> Path:
        return state_dir() / f"{self.name}.json"

    @property
    def ssh_key(self) -> Path:
        return Path(self.options.get("ssh_key") or
                    f"~/.ssh/id_ed25519_omega_{self.name}").expanduser()


_HOST_KEYS = {"label", "backend", "cost_per_hour", "cost_unit", "budget", "max_hours",
              "colab", "ssh"}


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
        if backend == "ssh" and not opts.get("ssh_target"):
            raise HostError(f"{p}: [hosts.{name}.ssh] needs ssh_target (user@host)")
        budget = h.get("budget")
        out[name] = Host(name=name, label=str(h.get("label") or name), backend=backend,
                         cost_per_hour=float(h.get("cost_per_hour") or 0.0),
                         cost_unit=str(h.get("cost_unit") or ""),
                         budget=None if budget is None else float(budget),
                         max_hours=None if h.get("max_hours") is None
                         else float(h["max_hours"]), options=opts)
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


def hours_used(host: Host, now: float | None = None) -> float:
    now = time.time() if now is None else now
    return sum(((s.get("end") or now) - s["start"]) / 3600 for s in read_ledger(host)["sessions"])


def spent(host: Host, now: float | None = None) -> float:
    return hours_used(host, now) * host.cost_per_hour


def over_budget(host: Host, now: float | None = None) -> bool:
    return host.budget is not None and spent(host, now) >= host.budget


# ---------------------------------------------------------------- commands

def colab_bin(host: Host) -> str:
    b = host.options.get("colab_bin")
    if b:
        return str(Path(b).expanduser())
    found = shutil.which("colab") or str(Path.home() / ".local" / "bin" / "colab")
    return found


def ssh_base(host: Host) -> list[str]:
    """ssh arguments up to (and including) the destination."""
    key = str(host.ssh_key)
    known = str(state_dir() / f"{host.name}.known_hosts")
    common = ["ssh", "-i", key, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
              "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=6",
              "-o", f"UserKnownHostsFile={known}"]
    if host.backend == "colab":
        session = host.options.get("session", host.name)
        proxy = " ".join(shlex.quote(x) for x in
                         [colab_bin(host), "ssh", "--proxy-mode", "-s", session, "-i", key])
        # Every Colab runtime is a new machine with a new host key; the connection itself
        # is authenticated by the colab proxy, so the key is accepted on first use.
        return common + ["-o", f"ProxyCommand={proxy}", "-o", "StrictHostKeyChecking=accept-new",
                         "root@colab"]
    return common + [host.options["ssh_target"]]


def require_alive(host: Host) -> None:
    """``colab ssh`` creates a new runtime when the session does not exist: a lost or
    stopped host must never come back that way, unnoticed and billed. So every
    connection to a Colab host first makes sure Colab lists the session."""
    if host.backend != "colab":
        return
    alive = colab_session_alive(host)
    if alive is not True:
        session = host.options.get("session", host.name)
        raise HostError(f"colab session {session} is not running"
                        + ("" if alive is False else " (cannot list the sessions)")
                        + "; not connecting (that would start a new runtime)")


def remote(host: Host, script: str, check: bool = True, capture: bool = False,
           timeout: float | None = None) -> subprocess.CompletedProcess:
    """Run a bash script on the host (sent on standard input)."""
    require_alive(host)
    p = subprocess.run(ssh_base(host) + ["bash", "-s"], input=script.encode(),
                       capture_output=capture, timeout=timeout)
    if check and p.returncode != 0:
        err = (p.stderr or b"").decode(errors="replace")[-500:] if capture else ""
        raise HostError(f"remote command failed ({p.returncode}) on {host.name}: {err}")
    return p


def ensure_key(host: Host) -> None:
    key = host.ssh_key
    if not key.exists():
        key.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C",
                        f"omega host {host.name}", "-f", str(key)], check=True)


_RETRY = ("503", "502", "504", "timed out", "timeout", "unavailable", "try again")
_FATAL = ("401", "403", "429", "quota", "compute units", "not eligible", "permission")


def colab_new(host: Host, tries: int = 6, log=print) -> None:
    session = host.options.get("session", host.name)
    gpu = host.options.get("gpu", "G4")
    status = subprocess.run([colab_bin(host), "status", "-s", session], capture_output=True,
                            text=True)
    if status.returncode == 0 and "not found" not in (status.stdout + status.stderr).lower():
        log(f"colab session {session} exists")
        return
    for attempt in range(1, tries + 1):
        cmd = [colab_bin(host), "new", "-s", session, "--gpu", gpu]
        if host.options.get("high_mem"):
            cmd.append("--high-mem")
        log(f"$ {' '.join(cmd)}  (attempt {attempt} of {tries})")
        p = subprocess.run(cmd, capture_output=True, text=True,
                           env={**os.environ, "COLAB_CLI_ASSIGN_RETRIES": "0"})
        out = (p.stdout + p.stderr).strip()
        if p.returncode == 0:
            log(out[-400:])
            return
        low = out.lower()
        if any(x in low for x in _FATAL):
            raise HostError(f"colab refused the {gpu} runtime: {out[-400:]}")
        if attempt == tries or not any(x in low for x in _RETRY):
            raise HostError(f"colab new failed: {out[-400:]}")
        pause = min(120, 30 * attempt)
        log(f"  not available now ({out.splitlines()[-1][:120] if out else p.returncode}); "
            f"trying again in {pause} s")
        time.sleep(pause)


def setup_script(label: str) -> str:
    """Prepare the host: packages, the pinned Ollama, and the Ollama server."""
    url = f"https://github.com/ollama/ollama/releases/download/{OLLAMA_VERSION}/{OLLAMA_ASSET}"
    return f"""set -euo pipefail
mkdir -p {REMOTE_ROOT} {REMOTE_OUT} {REMOTE_MODELS}
export DEBIAN_FRONTEND=noninteractive
need=""
for t in bwrap clang++ zstd curl; do command -v $t >/dev/null || need=1; done
if [ -n "$need" ]; then
  apt-get update -qq && apt-get install -y -qq bubblewrap clang zstd curl >/dev/null
fi
if [ "$(ollama --version 2>/dev/null | grep -o '[0-9][0-9.]*' | head -1)" != "{OLLAMA_VERSION.lstrip('v')}" ]; then
  curl -fsSL -o {REMOTE_ROOT}/{OLLAMA_ASSET} {shlex.quote(url)}
  echo "{OLLAMA_SHA256}  {REMOTE_ROOT}/{OLLAMA_ASSET}" | sha256sum -c -
  tar --zstd -xf {REMOTE_ROOT}/{OLLAMA_ASSET} -C /usr/local
  rm -f {REMOTE_ROOT}/{OLLAMA_ASSET}
fi
if ! curl -fs http://127.0.0.1:11434/api/tags >/dev/null; then
  OLLAMA_HOST=127.0.0.1:11434 OLLAMA_MODELS={REMOTE_MODELS} OLLAMA_FLASH_ATTENTION=1 \\
  OLLAMA_LOAD_TIMEOUT=15m OLLAMA_MAX_LOADED_MODELS=16 OLLAMA_NUM_PARALLEL=1 \\
  OLLAMA_KEEP_ALIVE=30m setsid nohup ollama serve > {REMOTE_ROOT}/ollama.log 2>&1 &
  for i in $(seq 60); do curl -fs http://127.0.0.1:11434/api/tags >/dev/null && break; sleep 2; done
fi
echo {shlex.quote(label)} > {REMOTE_ROOT}/host-label
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
nproc; free -g | awk '/Mem:/{{print $2 " GB RAM"}}'
"""


def upload_code(host: Host, repo: Path, rev: str = "HEAD", log=print) -> str:
    """Copy the committed code at ``rev`` (``git archive``: the working tree's edits do
    not travel) to the host, replacing the previous copy. Returns the commit."""
    require_alive(host)
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", rev],
                            capture_output=True, text=True, check=True).stdout.strip()
    arch = subprocess.Popen(["git", "-C", str(repo), "archive", "--format=tar", rev],
                            stdout=subprocess.PIPE)
    script = (f"rm -rf {REMOTE_CODE} && mkdir -p {REMOTE_CODE} && tar -x -C {REMOTE_CODE} && "
              f"echo {commit} > {REMOTE_CODE}/COMMIT")
    p = subprocess.run(ssh_base(host) + [script], stdin=arch.stdout)
    arch.wait()
    if p.returncode or arch.returncode:
        raise HostError("copying the code to the host failed")
    log(f"code at {commit} copied to {host.name}:{REMOTE_CODE}")
    return commit


def up(host: Host, repo: Path, log=print) -> None:
    ensure_key(host)
    if host.backend == "colab":
        if over_budget(host):
            raise HostError(f"the budget of {host.budget:g} {host.cost_unit} for {host.name} "
                            f"is spent ({spent(host):.1f}); raise it in {user_config_path()}")
        colab_new(host, log=log)
        open_session(host)
    try:
        log(f"preparing {host.name} ...")
        p = remote(host, setup_script(host.label), capture=True)
        log(p.stdout.decode(errors="replace").strip())
        upload_code(host, repo, log=log)
    except BaseException:
        # A host that cannot be used must not keep costing money.
        log(f"preparing {host.name} failed: stopping it")
        down(host, log=log)
        raise


def start(host: Host, bench_args: list[str], log=print) -> None:
    """Start the benchmark on the host, detached (it survives this connection)."""
    args = " ".join(shlex.quote(a) for a in bench_args)
    script = f"""set -e
cd {REMOTE_CODE}
rm -f {STOP_FILE} {DONE_FILE}
setsid nohup env OMEGA_HOST_LABEL="$(cat {REMOTE_ROOT}/host-label)" OMEGA_REMOTE_OUT={REMOTE_OUT} \\
  bash scripts/remote-bench.sh {args} > {REMOTE_OUT}/remote-bench.log 2>&1 < /dev/null &
echo "started (pid $!); log {REMOTE_OUT}/remote-bench.log"
"""
    p = remote(host, script, capture=True)
    log(p.stdout.decode(errors="replace").strip())


def sync(host: Host, dest: Path, log=print) -> list[str]:
    """Copy result files the destination does not have yet (and the host's model check
    and logs) back. Returns the names copied."""
    dest.mkdir(parents=True, exist_ok=True)
    have = {p.name for p in dest.glob("*.json")}
    listing = remote(host, f"ls -1 {REMOTE_OUT}/results 2>/dev/null || true",
                     capture=True).stdout.decode().split()
    new = [n for n in listing if n.endswith(".json") and n not in have]
    extra = dest.parent / f"{host.name}-files"
    extra.mkdir(parents=True, exist_ok=True)
    require_alive(host)
    tar = (f"cd {REMOTE_OUT} && tar -c "
           + " ".join(shlex.quote(f"results/{n}") for n in new)
           + " $(ls model-check*.json *.log logs/*.log 2>/dev/null)")
    p = subprocess.run(ssh_base(host) + [tar], capture_output=True)
    if p.returncode:
        raise HostError(f"copying results from {host.name} failed: "
                        f"{p.stderr.decode(errors='replace')[-300:]}")
    import io
    import tarfile
    with tarfile.open(fileobj=io.BytesIO(p.stdout)) as t:
        for m in t.getmembers():
            if not m.isfile() or ".." in Path(m.name).parts or m.name.startswith("/"):
                continue
            data = t.extractfile(m).read()
            target = dest / Path(m.name).name if m.name.startswith("results/") \
                else extra / Path(m.name).name
            target.write_bytes(data)
    if new:
        log(f"copied {len(new)} new result(s) to {dest}")
    return new


def remote_state(host: Host) -> str:
    """"done", "running", "idle" (no benchmark process, no DONE marker) or "gone"."""
    try:
        require_alive(host)
    except HostError:
        return "gone"
    p = remote(host, f"""if [ -e {DONE_FILE} ]; then echo done
elif pgrep -f remote-bench.sh >/dev/null; then echo running; else echo idle; fi""",
               capture=True, check=False)
    return (p.stdout or b"").decode().strip() or "unreachable"


def stop_run(host: Host) -> None:
    """No new runs start on the host; the running ones finish."""
    remote(host, f"mkdir -p {REMOTE_OUT} && touch {STOP_FILE}", check=False)


def colab_session_alive(host: Host, orphans: bool = False) -> bool | None:
    """Whether Colab still lists the session: True, False, or None (cannot tell).

    ``colab sessions`` prints one line per runtime, ``[NAME] ENDPOINT | Hardware: ...``,
    with ``[?]`` for a runtime the command line has no local name for. ``orphans``
    counts those too: after a stop, any unnamed runtime may still be ours."""
    session = host.options.get("session", host.name)
    p = subprocess.run([colab_bin(host), "sessions"], capture_output=True, text=True)
    if p.returncode != 0:
        return None
    names = [f"[{session}] "] + (["[?] "] if orphans else [])
    return any(line.strip().startswith(n) for line in p.stdout.splitlines() for n in names)


def down(host: Host, log=print, tries: int = 3) -> None:
    """Stop the host and make sure it is gone: a forgotten runtime keeps costing."""
    if host.backend != "colab":
        log(f"{host.name} is not managed by omega; nothing to stop")
        return
    session = host.options.get("session", host.name)
    for attempt in range(1, tries + 1):
        p = subprocess.run([colab_bin(host), "stop", "-s", session], capture_output=True,
                           text=True)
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


def watch(host: Host, dest: Path, every_minutes: float = 5.0, keep: bool = False,
          log=print) -> int:
    """Copy results back until the run ends; stop new runs once the budget is spent;
    stop the host afterwards (unless ``keep``)."""
    import signal

    def as_exit(signum, frame):
        raise SystemExit(128 + signum)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, as_exit)
    awake = None
    if shutil.which("caffeinate"):  # a sleeping Mac could not stop the host
        awake = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    stopping = False
    failures = 0
    began = time.time()
    try:
        while True:
            state = remote_state(host)
            if state == "unreachable":
                failures += 1
                log(f"{host.name} unreachable ({failures} in a row)")
                if failures >= 6:
                    log("giving up: the host is gone (results so far are copied)")
                    return 1
            else:
                failures = 0
                try:
                    sync(host, dest, log=log)
                except HostError as e:
                    log(str(e))
            if state == "gone":
                log(f"{host.name} is gone (stopped or lost); results so far are copied")
                return 1
            if state in ("done", "idle"):
                log(f"benchmark on {host.name} {state}")
                return 0
            if host.max_hours is not None and (time.time() - began) / 3600 >= host.max_hours:
                log(f"max_hours ({host.max_hours:g} h) reached: stopping the host now")
                return 1
            if not stopping and over_budget(host):
                log(f"budget spent ({spent(host):.1f} of {host.budget:g} {host.cost_unit}): "
                    "no new runs start; waiting for the running ones")
                stop_run(host)
                stopping = True
            time.sleep(every_minutes * 60)
    finally:
        if not keep:
            down(host, log=log)
        if awake is not None:
            awake.terminate()


def status(host: Host, log=print) -> None:
    used = hours_used(host)
    line = f"{host.name}: {host.label} ({host.backend}); {used:.2f} h used"
    if host.cost_per_hour:
        line += f", {spent(host):.1f} {host.cost_unit}"
    if host.budget is not None:
        line += f" of a budget of {host.budget:g}"
    log(line)
    if host.backend == "colab":
        for args in (["sessions"], ["usage"]):
            p = subprocess.run([colab_bin(host)] + args, capture_output=True, text=True)
            log((p.stdout + p.stderr).strip())
    log(f"benchmark: {remote_state(host)}")


def main(a) -> int:
    """``omega host ACTION NAME``."""
    try:
        host = load_host(a.name)
        if host.backend == "colab" and not Path(colab_bin(host)).exists():
            raise HostError(f"the colab command line is not installed ({colab_bin(host)}): "
                            "uv tool install google-colab-cli, then sign in once with "
                            "`colab sessions`")
        repo = Path(a.repo).resolve()
        dest = Path(a.out)
        if a.action == "up":
            up(host, repo)
        elif a.action == "start":
            start(host, a.bench_args or [])
        elif a.action == "sync":
            sync(host, dest)
        elif a.action == "watch":
            return watch(host, dest, a.every_minutes, keep=a.keep)
        elif a.action == "status":
            status(host)
        elif a.action == "stop":
            stop_run(host)
        elif a.action == "down":
            down(host)
        elif a.action == "ssh":
            require_alive(host)
            return subprocess.call(ssh_base(host) + (a.bench_args or []))
    except HostError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0
