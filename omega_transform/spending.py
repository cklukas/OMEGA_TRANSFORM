# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""What the grid may spend on rented hosts, and the user's consent to it.

The user configuration's ``[rented]`` table (``~/.config/omega/config.toml``)::

    [rented]
    reserve = 0                    # units the grid never touches (see below)
    max_units_per_month = 3000     # what the grid may use per calendar month
    # max_hours_per_month = 300    # rented hours per calendar month, in addition
    hang_minutes = 60              # a job silent this long is ended (any host)
    orphan_minutes = 120           # a rented host without word from the dispatcher this
                                   # long releases itself (its watchdog)

- ``reserve >= 0``: the account balance (``colab usage``) is kept above the reserve.
  A session starts only when its setup and one run of every model it gets fit
  between the balance and the reserve; a running job writes no new runs once the
  run in progress, with a margin, would no longer fit (it finishes, the host stops).
  The rented hosts share one room: each check also sets aside what the other hosts
  need to finish their runs in progress. With 0 the grid stops in time not to run the
  balance empty, as far as the estimate of a run holds.
- ``reserve = -1``: no estimate; the provider's own stop at an empty balance is
  accepted, and no session starts while the balance is not positive.

The monthly limits always apply, counted from the hosts' session ledgers
(omega_transform.hosts) for the current calendar month; they start at 0 on the 1st.
What a run costs is estimated from this grid's results: its minutes per run on that
kind of host (per model where known), times the provider's current rate (``colab
usage``) or the host's ``cost_per_hour``.

Before ``omega grid run`` uses rented hosts the user confirms the spending
(``confirm``); ``--skip-cost-confirmation`` alone skips the question. Every such
decision is appended to ``~/.local/state/omega/colab_approvals.log``: when, who, the
command, the full text shown and the outcome, so it can be checked later.
"""
from __future__ import annotations

import getpass
import os
import re
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass

from . import hosts as H

SETUP_HOURS = 0.25        # starting and preparing a rented host
DEFAULT_RUN_MINUTES = 60  # before any run on such a host has finished
MARGIN = 1.25             # on the estimate of the run in progress
USAGE_TTL = 120.0         # seconds a balance reading is reused


HANG_MINUTES = 60.0
ORPHAN_MINUTES = 120.0


@dataclass
class Policy:
    reserve: float = 0.0
    max_units_per_month: float | None = None
    max_hours_per_month: float | None = None
    #: a job that writes nothing for this long is ended (on any host)
    hang_minutes: float = HANG_MINUTES
    #: a rented host that hears nothing from the dispatcher for this long releases itself
    orphan_minutes: float = ORPHAN_MINUTES
    #: rented hosts also take waiting models a free host could run later (faster, costs more)
    speed_up: bool = False

    @property
    def accept_empty(self) -> bool:
        return self.reserve < 0


def load_policy(path=None) -> Policy:
    p = path or H.user_config_path()
    try:
        with open(p, "rb") as f:
            raw = tomllib.load(f).get("rented") or {}
    except (OSError, tomllib.TOMLDecodeError):
        raw = {}
    unknown = set(raw) - {"reserve", "max_units_per_month", "max_hours_per_month",
                          "hang_minutes", "orphan_minutes", "speed_up"}
    if unknown:
        raise H.HostError(f"{p}: [rented] has unknown keys: {', '.join(sorted(unknown))}")

    def num(k):
        return None if raw.get(k) is None else float(raw[k])
    reserve = num("reserve") or 0.0
    if reserve < 0 and reserve != -1:
        raise H.HostError(f"{p}: [rented] reserve must be >= 0, or -1 to accept the "
                          "provider's stop at an empty balance")
    hang, orphan = num("hang_minutes"), num("orphan_minutes")
    for k, v in (("hang_minutes", hang), ("orphan_minutes", orphan)):
        if v is not None and v < 10:
            raise H.HostError(f"{p}: [rented] {k} must be at least 10 (a model load alone takes "
                              "minutes)")
    speed_up = raw.get("speed_up", False)
    if not isinstance(speed_up, bool):
        raise H.HostError(f"{p}: [rented] speed_up must be true or false")
    return Policy(reserve, num("max_units_per_month"), num("max_hours_per_month"),
                  hang if hang is not None else HANG_MINUTES,
                  orphan if orphan is not None else ORPHAN_MINUTES, speed_up)


# ---------------------------------------------------------------- the account

_usage: dict = {}


def colab_usage(host: H.Host, fresh: bool = False) -> dict | None:
    """{balance, rate, assignments} from ``colab usage`` (cached briefly), or None."""
    exe = H.colab_bin(host)
    hit = _usage.get(exe)
    if hit and not fresh and time.monotonic() - hit[0] < USAGE_TTL:
        return hit[1]
    try:
        out = subprocess.run([exe, "usage"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"balance:\s*([-\d.]+)", out)
    if not m:
        return None
    r = re.search(r"rate:\s*([-\d.]+)", out)
    a = re.search(r"assignments:\s*(\d+)", out)
    info = {"balance": float(m.group(1)), "rate": float(r.group(1)) if r else 0.0,
            "assignments": int(a.group(1)) if a else 0}
    _usage[exe] = (time.monotonic(), info)
    return info


def month_start(now: float) -> float:
    t = time.localtime(now)
    return time.mktime((t.tm_year, t.tm_mon, 1, 0, 0, 0, 0, 0, -1))


def month_use(rented: list[H.Host], now: float | None = None) -> tuple[float, float]:
    """(units, hours) the hosts' sessions used in the current calendar month."""
    now = time.time() if now is None else now
    start = month_start(now)
    units = hours = 0.0
    for h in rented:
        for s in H.read_ledger(h)["sessions"]:
            a, b = max(s["start"], start), (s.get("end") or now)
            if b > a:
                hrs = (b - a) / 3600
                hours += hrs
                units += hrs * (s.get("rate") or h.cost_per_hour)
    return units, hours


def rate_of(host: H.Host, usage: dict | None, rented: list[H.Host] | None = None) -> float:
    """Units per hour on this host: the provider's current rate when this host is the
    only one running, else its ``cost_per_hour``. The provider gives one rate for all
    running hosts: when that is above the sum of what ``rented`` hosts with an open
    session are configured to cost, every host counts as that much dearer."""
    if usage and usage.get("assignments") == 1 and usage.get("rate") and H.session_open(host):
        return usage["rate"]
    if usage and usage.get("rate") and rented:
        running = [h for h in rented if H.session_open(h)]
        expected = sum(h.cost_per_hour for h in running)
        if len(running) == usage.get("assignments") and expected > 0:
            return host.cost_per_hour * max(1.0, usage["rate"] / expected)
    return host.cost_per_hour


# ---------------------------------------------------------------- decisions

@dataclass
class Room:
    """What may still be spent now: ``units`` (None: no limit known to apply)."""
    units: float | None
    why: str


def room(policy: Policy, rented: list[H.Host], usage: dict | None,
         now: float | None = None) -> Room:
    """The units that may still be spent now, the tightest of: the balance above the
    reserve, the monthly unit limit, and (at the rate given later) the monthly hours."""
    limits = []
    if not policy.accept_empty:
        if usage is None:
            return Room(0.0, "the balance cannot be read (colab usage)")
        limits.append((usage["balance"] - policy.reserve,
                       f"balance {usage['balance']:.1f} above the reserve of {policy.reserve:g}"))
    elif usage is not None and usage["balance"] <= 0:
        return Room(0.0, "the balance is used up")
    units, hours = month_use(rented, now)
    if policy.max_units_per_month is not None:
        limits.append((policy.max_units_per_month - units,
                       f"monthly limit {policy.max_units_per_month:g} ({units:.1f} used)"))
    if not limits:
        return Room(None, "no limit")
    left, why = min(limits)
    return Room(max(0.0, left), why)


def hours_left(policy: Policy, rented: list[H.Host], now: float | None = None) -> float | None:
    if policy.max_hours_per_month is None:
        return None
    return max(0.0, policy.max_hours_per_month - month_use(rented, now)[1])


def _committed(rented: list[H.Host], usage: dict | None, host: H.Host,
               others: dict[str, float] | None) -> tuple[float, float]:
    """(hours, units) the hosts other than ``host`` still need."""
    need = [(h, (others or {}).get(h.name, 0.0)) for h in rented if h.name != host.name]
    return (sum(hrs for _, hrs in need),
            sum(hrs * rate_of(h, usage, rented) for h, hrs in need if hrs))


def _beside(amount: float, unit: str) -> str:
    return f" beside {amount:.1f} {unit} for the other rented hosts" if amount else ""


def may_start(policy: Policy, rented: list[H.Host], usage: dict | None, host: H.Host,
              run_minutes: float, now: float | None = None,
              others: dict[str, float] | None = None) -> tuple[bool, str]:
    """Whether a session of ``host`` may start for a job whose longest model needs
    ``run_minutes`` per run: its setup and one run must fit the room beside what the
    other hosts still need (``others``: hours by host name)."""
    need_h = SETUP_HOURS + run_minutes / 60
    other_h, other_units = _committed(rented, usage, host, others)
    hl = hours_left(policy, rented, now)
    if hl is not None and hl < need_h + other_h:
        return False, (f"monthly hour limit: {hl:.1f} h left, {need_h:.1f} h needed"
                       + _beside(other_h, "h"))
    r = room(policy, rented, usage, now)
    if r.units is None:
        return True, r.why
    if policy.accept_empty and r.units > 0 and "monthly" not in r.why:
        return True, r.why
    cost = need_h * rate_of(host, usage, rented)
    if cost + other_units > r.units:
        return False, (f"{cost:.1f} units needed for setup and one run"
                       f"{_beside(other_units, 'units')}, {r.units:.1f} left ({r.why})")
    return True, f"{cost:.1f} of {r.units:.1f} units"


def must_wind_down(policy: Policy, rented: list[H.Host], usage: dict | None, host: H.Host,
                   run_minutes: float, now: float | None = None,
                   others: dict[str, float] | None = None) -> str | None:
    """Why a running job on ``host`` must start no new runs now (None: it may go on):
    the run in progress, with a margin, would no longer fit the room beside what the
    other hosts still need (``others``: hours by host name)."""
    need_h = MARGIN * run_minutes / 60
    other_h, other_units = _committed(rented, usage, host, others)
    hl = hours_left(policy, rented, now)
    if hl is not None and hl < need_h + other_h:
        return f"monthly hour limit: {hl:.1f} h left"
    r = room(policy, rented, usage, now)
    if r.units is None:
        return None
    if policy.accept_empty and "monthly" not in r.why:
        return None  # the provider stops at an empty balance; accepted
    cost = need_h * rate_of(host, usage, rented)
    if cost + other_units > r.units:
        return (f"{r.units:.1f} units left ({r.why}), a run needs about {cost:.1f}"
                + _beside(other_units, "units"))
    return None


# ---------------------------------------------------------------- consent

def approval_text(policy: Policy, rented: list[H.Host], usage: dict | None,
                  now: float | None = None) -> str:
    now = time.time() if now is None else now
    units, hours = month_use(rented, now)
    month = time.strftime("%B %Y", time.localtime(now))
    lines = ["Rented hosts in this grid (they cost money while they run):"]
    for h in sorted(rented, key=lambda h: h.cost_per_hour):
        lines.append(f"  {h.name:12s} {h.label}: about {h.cost_per_hour:g} {h.cost_unit}/hour, "
                     f"at most {h.max_hours or '-'} h per session")
    if usage:
        lines.append(f"Your current balance: {usage['balance']:.1f} units "
                     f"(being used now at {usage['rate']:g}/hour, "
                     f"{usage['assignments']} runtime(s) running).")
    else:
        lines.append("Your current balance: cannot be read (colab usage failed).")
    if policy.accept_empty:
        lines.append("Reserve: none (-1). Runs may use the balance up; the provider then "
                     "stops them, and no host starts until the balance is positive again.")
    else:
        lines.append(f"Reserve: {policy.reserve:g} units stay untouched. No run starts that "
                     "could, by the estimate, take the balance below it.")
    if policy.max_units_per_month is not None:
        lines.append(f"Monthly limit: {policy.max_units_per_month:g} units per calendar month; "
                     f"used in {month}: {units:.1f}.")
    if policy.max_hours_per_month is not None:
        lines.append(f"Monthly hour limit: {policy.max_hours_per_month:g} h; used in {month}: "
                     f"{hours:.1f} h.")
    r = room(policy, rented, usage, now)
    if r.units is not None:
        lines.append(f"At most about {r.units:.0f} more units can be used in {month} "
                     f"(the tightest limit: {r.why}).")
    else:
        lines.append(f"No limit applies in {month} except the provider's.")
    lines.append("On the 1st of each month the monthly count starts at 0 again, so up to the "
                 "monthly limit may be used again (within the balance and the reserve).")
    lines.append("Rented hosts only run models no free host can run, and are stopped as soon "
                 "as their job ends. `omega grid stop` ends all of it.")
    return "\n".join(lines)


def parent_chain(pid: int | None = None, limit: int = 12) -> str:
    """This process and its parents, ``pid name <- pid name <- ...``, so the log shows
    what started the grid (a terminal, a script, a scheduler, an assistant)."""
    pid = os.getpid() if pid is None else pid
    chain = []
    for _ in range(limit):
        name, parent = "?", None
        try:
            if sys.platform == "win32":
                out = subprocess.run(
                    ["powershell", "-NoProfile", "-Command",
                     f"$p = Get-CimInstance Win32_Process -Filter 'ProcessId={pid}'; "
                     "\"$($p.ParentProcessId) $($p.Name)\""],
                    capture_output=True, text=True, timeout=30).stdout.strip()
            else:
                out = subprocess.run(["ps", "-o", "ppid=,comm=", "-p", str(pid)],
                                     capture_output=True, text=True, timeout=10).stdout.strip()
            if out:
                first, _, name = out.partition(" ")
                parent = int(first)
                name = os.path.basename(name.strip()) or "?"
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
        chain.append(f"{pid} {name}")
        if not parent or parent == pid or parent <= 1 and parent != 1:
            break
        if parent == 1:
            chain.append("1 " + ("launchd" if sys.platform == "darwin" else "init"))
            break
        pid = parent
    return " <- ".join(chain)


def consent_log_path():
    return H.state_dir().parent / "colab_approvals.log"


def record(outcome: str, text: str) -> None:
    """Append a decision about rented-host costs to the consent log."""
    try:
        user = getpass.getuser()
    except (OSError, KeyError):
        user = "?"
    entry = (f"===== {time.strftime('%Y-%m-%d %H:%M:%S %z')}  {outcome}\n"
             f"user: {user}  pid: {os.getpid()}\n"
             f"started by: {parent_chain()}\n"
             f"command: {' '.join(sys.argv)}\n"
             f"shown:\n" + "".join(f"  | {line}\n" for line in text.splitlines()) + "\n")
    p = consent_log_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(entry)


def confirm(policy: Policy, rented: list[H.Host], skip: bool, wait: float = 10.0,
            out=sys.stdout, inp=sys.stdin, sleep=time.sleep) -> bool:
    """Ask the user to approve the spending on rented hosts (Enter: no). ``skip``
    (--skip-cost-confirmation) approves without asking. Without a terminal, and
    without ``skip``, the answer is no."""
    if not rented:
        return True
    usage = colab_usage(rented[0], fresh=True) if any(
        h.backend == "colab" for h in rented) else None
    text = approval_text(policy, rented, usage)
    if skip:
        out.write("COST CONFIRMATION SKIPPED (--skip-cost-confirmation): rented hosts may be "
                  "used within these limits:\n" + text + "\n")
        out.flush()
        record("APPROVED WITHOUT ASKING (--skip-cost-confirmation)", text)
        return True
    out.write("\nWARNING: this grid is configured to use rented hosts (Google Colab), "
              "which cost compute units.\n")
    out.flush()
    if not (hasattr(inp, "isatty") and inp.isatty()):
        out.write("No terminal to ask for approval: not starting. Start it in a terminal, "
                  "or pass --skip-cost-confirmation to approve the costs without asking.\n")
        out.flush()
        record("NOT STARTED (no terminal to ask, no --skip-cost-confirmation)", text)
        return False
    sleep(wait)
    out.write("\n" + text + "\n\nDo you approve the use of rented hosts with these limits? "
              "Confirm usage [y/N]: ")
    out.flush()
    answer = (inp.readline() or "").strip().lower()
    if answer in ("y", "yes"):
        record(f"APPROVED (answer {answer!r})", text)
        out.write(f"Approved; recorded in {consent_log_path()}.\n")
        out.flush()
        return True
    record(f"DECLINED (answer {answer!r}; Enter alone means no)", text)
    out.write(f"Not approved: the grid is not started (recorded in {consent_log_path()}).\n")
    out.flush()
    return False
