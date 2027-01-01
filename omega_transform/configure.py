# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""``omega bench setup`` (also ``omega bench setup``): set up the benchmark by answering a few questions.

Finds what there is (this machine, the hosts of the configuration and of ``~/.ssh/config``,
the repository's problems, the models installed or listed), asks what to use, and writes it
all into the user configuration (``hosts.user_config_path``) with every alternative as a
comment beside it, so the file can be edited by hand later. Pressing Enter takes the
default everywhere. The rest of the file (hosts, budgets, comments) stays as it is; the old
file is kept beside the new one. No host is contacted unless the user picks it.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from . import hosts as H
from .benchconfig import EACH, HERE, BenchmarkConfig, load_benchmark, parse_benchmark, test_host
from .config import load_config
from .loadcheck import busy_share

MODELS_FILE = Path("bench") / "grid-models.txt"


# ---------------------------------------------------------------- what there is

@dataclass
class Choice:
    name: str
    note: str = ""
    on: bool = True


@dataclass
class Found:
    """Everything the questions are about."""
    config: BenchmarkConfig
    hosts: dict[str, H.Host]
    problems: list[Choice] = field(default_factory=list)
    models: list[Choice] = field(default_factory=list)
    ssh: list[str] = field(default_factory=list)  # hosts of ~/.ssh/config not configured yet


def one_line(text: str, limit: int = 76) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def find_problems(repo: Path, chosen: list[str]) -> list[Choice]:
    """The repository's problems, and any other directory the configuration names."""
    out = []
    dirs = sorted(p.parent.relative_to(repo).as_posix()
                  for p in (repo / "examples").glob("*/omega.toml"))
    for d in [*dirs, *[c for c in chosen if c not in dirs]]:
        try:
            cfg = load_config(repo / d)
            note = {"cpp": "C++", "c": "C", "python": "Python"}.get(cfg.lang_tag, cfg.language)
            note += ": " + (cfg.summary or cfg.description)
        except (OSError, ValueError) as e:
            note = f"cannot be read: {e}"
        out.append(Choice(d, one_line(note), d in chosen if chosen else
                          not d.endswith("/toy") and not note.startswith("cannot")))
    return out


def listed_models(repo: Path) -> list[str]:
    try:
        lines = (repo / MODELS_FILE).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    return [x.strip() for x in lines if x.strip() and not x.lstrip().startswith("#")]


def known_installs() -> dict[str, dict[str, float]]:
    """{host: {model: GB}} as the grid last saw them; empty without a grid."""
    from .grid import state_path
    try:
        state = json.loads(state_path().read_text(encoding="utf-8"))
        return {n: dict(h.get("installed") or {}) for n, h in state["hosts"].items()}
    except (OSError, ValueError, KeyError, AttributeError):
        return {}


def find_models(chosen: list[str], listed: list[str], here: dict[str, float],
                elsewhere: dict[str, dict[str, float]], may_pull: bool) -> list[Choice]:
    """The models already chosen, the installed ones, then the repository's list. With
    nothing chosen yet: the ones that can run, installed somewhere or, with a host that may
    download models, listed."""
    sizes, places = {}, {}
    for where, models in [("this machine", here), *elsewhere.items()]:
        for m, gb in models.items():
            sizes.setdefault(m, gb)
            places.setdefault(m, [])
            if where not in places[m]:
                places[m].append(where)
    names = list(dict.fromkeys([*chosen, *sorted(places, key=lambda m: sizes[m]), *listed]))
    out = []
    for m in names:
        note = ", ".join(([f"{sizes[m]:.1f} GB"] if sizes.get(m) else [])
                         + (["installed on " + ", ".join(places[m])] if m in places else
                            ["not installed yet"]))
        out.append(Choice(m, note, m in chosen if chosen else
                          m in places or (may_pull and m in listed)))
    return out


def ssh_hosts(path: Path | None = None) -> list[str]:
    """The machines ``~/.ssh/config`` names: no patterns, and no git servers."""
    try:
        lines = (path or Path.home() / ".ssh" / "config").read_text(
            encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    out: dict[str, dict[str, str]] = {}
    current: list[str] = []
    for line in lines:
        m = re.match(r"\s*(\w+)(?:\s*=\s*|\s+)(.+?)\s*$", line)
        if not m or line.lstrip().startswith("#"):
            continue
        key, value = m.group(1).lower(), m.group(2)
        if key in ("host", "match"):
            current = [] if key == "match" else [
                h for h in value.split() if not re.search(r"[*?!]", h)]
            for h in current:
                out.setdefault(h, {})
        else:
            for h in current:
                out[h].setdefault(key, value)
    git = ("github.com", "gitlab.com", "bitbucket.org", "codeberg.org")
    return [h for h, o in out.items() if o.get("user") != "git"
            and h not in git and o.get("hostname") not in git]


def discover(repo: Path, base_url: str | None) -> Found:
    from .config import LLMConfig
    cfg, hosts = load_benchmark(), H.load_hosts()
    here: dict[str, float] = {}
    try:
        from .bench import installed_models
        here = {m["name"]: m.get("size", 0) / 1e9
                for m in installed_models(base_url or LLMConfig().base_url)}
    except Exception:  # noqa: BLE001 - no Ollama here is fine: other hosts may have one
        pass
    # A host entry for this very machine holds the same models as ``here``.
    others = {n: m for n, m in known_installs().items()
              if n in hosts and hosts[n].backend != "local"}
    targets = {h.options.get("ssh_target") for h in hosts.values()} | set(hosts)
    return Found(cfg, hosts, find_problems(repo, cfg.problems),
                 find_models(cfg.models, listed_models(repo), here, others,
                             any(h.pull for h in hosts.values())),
                 [h for h in ssh_hosts() if h not in targets])


# ---------------------------------------------------------------- a new host

_LOOK = r'''echo "os=$(uname -s)"
for p in python3 python3.14 python3.13 python3.12 python3.11; do
  if command -v $p >/dev/null 2>&1 && $p -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
    echo "python=$p"; break; fi; done
if [ "$(uname -s)" = Darwin ]; then
  echo "cpu=$(sysctl -n machdep.cpu.brand_string)"; echo "cores=$(sysctl -n hw.ncpu)"
else
  echo "cpu=$(LC_ALL=C lscpu 2>/dev/null | sed -n 's/^Model name: *//p' | head -1)"; echo "cores=$(nproc)"
fi
for t in clang++ bwrap ollama; do command -v $t >/dev/null 2>&1 && echo "has=$t"; done
true'''


def look_at(target: str, run=H.run) -> dict:
    """What an ssh host is: {backend, cpu, cores, python, has}; raises HostError."""
    import subprocess
    try:
        p = run(H.Host("new", "", "ssh", options={"ssh_target": target}), _LOOK, check=False,
                timeout=60)
    except subprocess.TimeoutExpired as e:
        raise H.HostError(f"{target} does not answer") from e
    out: dict = {"has": []}
    for line in H.text(p).splitlines():
        k, _, v = line.partition("=")
        if k == "has":
            out["has"].append(v.strip())
        elif k in ("os", "cpu", "cores", "python"):
            out[k] = v.strip()
    err = (p.stderr or b"").decode(errors="replace").strip()
    if out.get("os"):
        out["backend"] = "ssh"
    elif p.returncode != 255 and "bash" in err.lower():
        out["backend"] = "windows"  # no bash there, but the connection works
    else:
        raise H.HostError(f"{target} cannot be reached: {err[-200:] or 'no answer'}")
    return out


def toml_str(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def host_name(target: str, taken) -> str:
    base = re.sub(r"[^A-Za-z0-9_-]+", "-", target.split("@")[-1]).strip("-") or "host"
    if base in (HERE, EACH):
        base += "-host"
    name, n = base, 2
    while name in taken:
        name, n = f"{base}-{n}", n + 1
    return name


def host_block(name: str, target: str, info: dict, work_dir: str = "") -> str:
    """The [hosts.*] tables of a new ssh or Windows host."""
    cpu, cores = info.get("cpu"), info.get("cores")
    label = f"{cpu}, {cores} cores" if cpu and cores else name
    windows = info["backend"] == "windows"
    out = [f"[hosts.{name}]",
           f"label = {toml_str(label)}  # shown in the results",
           f'backend = "{info["backend"]}"',
           "# pull = true  # may download models that are not installed there",
           "# max_load = 8  # no new job while its load average is at or above this",
           "", f"[hosts.{name}.{info['backend']}]", f"ssh_target = {toml_str(target)}"]
    if windows:
        out.append(f"work_dir = {toml_str(work_dir)}")
        out.append("# path_prepend = ['C:\\Program Files\\LLVM\\bin']  # clang, for C++ problems")
    else:
        out.append('# work_dir = "omega-work"  # where jobs keep their files')
        if info.get("python") not in (None, "python3"):
            out.append(f"python = {toml_str(info['python'])}")
    return "\n".join(out) + "\n"


def local_block(name: str, machine: dict) -> str:
    return "\n".join([
        f"[hosts.{name}]",
        f"label = {toml_str('{}, {} cores'.format(machine['cpu'], machine['cores']))}"
        "  # shown in the results",
        'backend = "local"',
        f"max_load = {machine['cores']}  # no new job while the load average is at or above this",
        "# reserve_gb = 6  # memory left free for the system", ""])


# ---------------------------------------------------------------- the file

_NUMBERS = (
    ("cpp_max_busy", "percent of its CPU other programs may use while it times a program"),
    ("cpp_wait_minutes", "wait at most this long for a quiet moment"),
    ("cpp_repeats", "repeat a disturbed timing up to this often; the median counts"),
    ("cpp_give_up_minutes", "end a run when the test host is away for this long"),
)


def _list(key: str, comment: list[str], choices: list[Choice]) -> list[str]:
    width = max((len(toml_str(c.name)) for c in choices), default=0) + 1
    out = [*[f"# {c}" for c in comment], f"{key} = ["]
    for c in choices:
        entry = f"{toml_str(c.name)},".ljust(width)
        out.append(("    " if c.on else "    # ") + entry + (f"  # {c.note}" if c.note else ""))
    return out + ["]"]


def benchmark_table(cfg: BenchmarkConfig, hosts: list[Choice], test_hosts: list[Choice],
                    problems: list[Choice], models: list[Choice]) -> str:
    """The [benchmark] table, every alternative listed beside what is chosen."""
    default = BenchmarkConfig()
    out = ["[benchmark]",
           "# Written by `omega bench setup`, which rewrites this table and leaves the rest of",
           "# the file alone. Edit it as you like: a # in front of a line leaves it out.",
           "",
           "# The machine that compiles and times the C and C++ programs of every model, so that",
           "# their speeds compare. Check one with `omega bench check NAME`."]
    for c in test_hosts:
        out.append(f"{'' if c.on else '# '}cpp_test_host = {toml_str(c.name)}"
                   + (f"  # {c.note}" if c.note else ""))
    for key, what in _NUMBERS:
        v = getattr(cfg, key)
        out.append(f"{'# ' if v == getattr(default, key) else ''}{key} = {v:g}  # {what}")
    out += ["", f"answers = {cfg.answers}  # budget of a run, in model answers",
            f"patience = {cfg.patience}  # answers in a row without progress that end a run", ""]
    if hosts:
        out += [*_list("hosts", ["Hosts that run models."], hosts), ""]
    out += [*_list("problems", ["Problems to benchmark."], problems), ""]
    out += _list("models", ["Ollama models to benchmark. Each runs once on every problem, on "
                            "a host that holds it."], models)
    return "\n".join(out) + "\n"


_TABLE = re.compile(r"^\s*\[")


def replace_table(text: str, name: str, block: str) -> str:
    """``text`` (TOML) with the top-level table ``name`` replaced, or added at the end; the
    rest keeps its comments and order."""
    lines = text.splitlines(keepends=True)
    start = next((i for i, x in enumerate(lines)
                  if re.match(rf"\s*\[\s*{re.escape(name)}\s*\]", x)), None)
    if start is None:
        return (text.rstrip() + "\n\n" if text.strip() else "") + block
    end = next((i for i in range(start + 1, len(lines)) if _TABLE.match(lines[i])), len(lines))
    if end < len(lines):  # comments right above the next table belong to it
        while end > start + 1 and (not lines[end - 1].strip()
                                   or lines[end - 1].lstrip().startswith("#")):
            end -= 1
    rest = "".join(lines[end:])
    return "".join(lines[:start]) + block + ("\n" + rest.lstrip("\n") if rest.strip() else "")


def checked(text: str) -> str:
    """The text, once it reads back as a valid configuration; raises otherwise."""
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise H.HostError(f"the new configuration would not be valid: {e}") from e
    cfg = parse_benchmark(raw.get("benchmark") or {}, "the new configuration")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "config.toml"
        p.write_text(text, encoding="utf-8")
        hosts = H.load_hosts(p)
    if cfg.cpp_test_host != EACH:
        test_host(cfg.cpp_test_host, hosts)
    return text


def write(text: str, path: Path) -> Path | None:
    """Write the file; returns where the old one was kept."""
    path.parent.mkdir(parents=True, exist_ok=True)
    backup = mode = None
    if path.exists():
        mode = path.stat().st_mode & 0o777
        backup = path.with_name(f"{path.name}.{time.strftime('%Y%m%d-%H%M%S')}.bak")
        backup.write_bytes(path.read_bytes())
        backup.chmod(mode)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    if mode is not None:
        tmp.chmod(mode)
    os.replace(tmp, path)
    return backup


# ---------------------------------------------------------------- the questions

class Dialog:
    """Questions on a terminal; Enter (or ``ask`` = None) takes the default."""

    def __init__(self, ask=input, say=print):
        self.ask, self.say = ask, say

    def text(self, question: str, default: str) -> str:
        if self.ask is None:
            return default
        try:
            return self.ask(f"{question} [{default}]: ").strip() or default
        except EOFError:
            self.ask = None
            return default

    def yes(self, question: str, default: bool = True) -> bool:
        while True:
            a = self.text(question + (" (y/n)"), "y" if default else "n").lower()
            if a in ("y", "yes", "n", "no"):
                return a.startswith("y")
            self.say("  please answer y or n")

    def number(self, question: str, default: int, low: int) -> int:
        while True:
            a = self.text(question, str(default))
            if a.isdigit() and int(a) >= low:
                return int(a)
            self.say(f"  a whole number from {low}, please")

    def one(self, question: str, options: list[Choice], default: str) -> str:
        """Pick one by its number or name."""
        for i, c in enumerate(options, 1):
            self.say(f"  {i}. {c.name}" + (f"  ({c.note})" if c.note else ""))
        names = [c.name for c in options]
        while True:
            a = self.text(question, default)
            if a.isdigit() and 1 <= int(a) <= len(names):
                return names[int(a) - 1]
            if a in names:
                return a
            self.say(f"  a number from 1 to {len(names)}, please")

    def several(self, what: str, choices: list[Choice]) -> None:
        """Switch entries on and off by their numbers until the user is content."""
        while choices:
            for i, c in enumerate(choices, 1):
                self.say(f"  {i:3}. [{'x' if c.on else ' '}] {c.name}"
                         + (f"  ({c.note})" if c.note else ""))
            if self.ask is None:
                return
            a = self.text(f"{what}: numbers to switch (such as 2 5-7), all, none; Enter when "
                          "done", "done").lower()
            if a == "done":
                return
            picked = numbers(a, len(choices))
            if a in ("all", "none"):
                for c in choices:
                    c.on = a == "all"
            elif picked is None:
                self.say("  not understood")
            else:
                for i in picked:
                    choices[i - 1].on = not choices[i - 1].on


def numbers(text: str, most: int) -> list[int] | None:
    """"2 5-7" -> [2, 5, 6, 7]; None when it is something else."""
    out: list[int] = []
    for part in re.split(r"[\s,]+", text.strip()):
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m:
            return None
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        if not 1 <= a <= b <= most:
            return None
        out += range(a, b + 1)
    return list(dict.fromkeys(out))


def ask_hosts(d: Dialog, found: Found, look=look_at) -> str:
    """Offer this machine and the ssh hosts not configured yet; the new tables."""
    from .testhost import this_machine
    blocks = []
    if found.hosts:
        d.say("  configured: " + ", ".join(f"{n} ({h.backend})" for n, h in found.hosts.items()))
    if not any(h.backend == "local" for h in found.hosts.values()) and HERE not in found.hosts \
            and d.yes("  Run models on this machine?", default=not found.hosts):
        blocks.append(local_block(HERE, this_machine()))
        found.hosts[HERE] = H.Host(HERE, HERE, "local")
    if not found.ssh:
        return "\n".join(blocks)
    if d.ask is None:
        d.say("  also in ~/.ssh/config: " + ", ".join(found.ssh) + " (run `omega bench setup` in "
              "a terminal to add them)")
        return "\n".join(blocks)
    d.say("  ~/.ssh/config names more machines. Only those you pick are contacted.")
    picks = [Choice(h, "", False) for h in found.ssh]
    d.several("Machines to add", picks)
    for target in [c.name for c in picks if c.on]:
        try:
            info = look(target)
        except H.HostError as e:
            d.say(f"  {e}: left out")
            continue
        name, work_dir = host_name(target, found.hosts), ""
        if info["backend"] == "windows":
            work_dir = d.text(f"  {target} runs Windows. Folder for its jobs", "C:\\omega")
        elif not info.get("python"):
            d.say(f"  {target} has no Python 3.11 or later: left out")
            continue
        blocks.append(host_block(name, target, info, work_dir))
        found.hosts[name] = H.Host(name, name, info["backend"],
                                   options={"ssh_target": target, **(
                                       {"work_dir": work_dir} if work_dir else {}), **(
                                       {"python": info["python"]} if info.get("python") else {})})
        missing = [t for t in ("clang++", "ollama") if t not in info["has"]] \
            if info["backend"] == "ssh" else []
        d.say(f"  added {name}: {info.get('cpu') or info['backend']}"
              + (f"; not found there: {', '.join(missing)}" if missing else ""))
    return "\n".join(blocks)


def candidates(hosts: dict[str, H.Host], chosen: str) -> list[Choice]:
    """The machines that can be the C++ test host: this one and every host that is always
    the same machine."""
    out = [Choice(HERE, "this machine, where you start the benchmark")]
    for n, h in hosts.items():
        if h.free and h.backend not in ("colab", "local"):
            out.append(Choice(n, h.label if h.label != n else ""))
    out.append(Choice(EACH, "every model host times its own programs; gains do not compare"))
    for c in out:
        c.on = c.name == chosen
    return out


def ask_test_host(d: Dialog, found: Found, check=None, sample=busy_share) -> list[Choice]:
    cfg = found.config
    known = {c.name for c in candidates(found.hosts, "")}
    default = cfg.cpp_test_host if cfg.cpp_test_host in known else HERE
    options = candidates(found.hosts, default)
    others = len(options) > 2
    share = sample() if d.ask is not None else None
    if share is not None:
        options[0].note += f", {share:.0%} of its CPU in use now"
        if share > cfg.cpp_max_busy / 100:
            d.say("  This machine is busy: tests would wait and repeat. "
                  + ("A quieter host gives steadier results sooner." if others else
                     "Steadier results come from a quieter machine, if you have one."))
    unchecked = [c.name for c in options if c.name != EACH]
    while True:
        name = d.one("Test host", options, default)
        if name == EACH or d.ask is None or check is None or \
                not d.yes(f"  Check {name} now (times a C++ program three times)?"):
            break
        if check(name):
            break
        # Enter alone goes through the candidates once, then takes the last one.
        unchecked = [n for n in unchecked if n != name]
        if d.yes("  Use it all the same?", default=not unchecked):
            break
        default = unchecked[0] if unchecked else name
    for c in options:
        c.on = c.name == name
        if c.name == HERE:
            c.note = "this machine, where you start the benchmark"
    cfg.cpp_test_host = name
    return options


def configure(d: Dialog, found: Found, text: str, look=look_at, check=None,
              sample=busy_share) -> str:
    """Ask, and return the new text of the configuration file."""
    cfg = found.config
    d.say("\n1. Hosts that run models")
    new_hosts = ask_hosts(d, found, look)
    hosts = [Choice(n, h.label if h.label != n else "", not cfg.hosts or n in cfg.hosts)
             for n, h in found.hosts.items()]
    if new_hosts and cfg.hosts:  # just added: meant to be used
        fresh = {m for m in re.findall(r"^\[hosts\.([\w-]+)\]", new_hosts, re.M)}
        for c in hosts:
            c.on = c.on or c.name in fresh
    d.say("\n2. C++ test host: one machine times the C and C++ programs of every model")
    tests = ask_test_host(d, found, check, sample)
    d.say("\n3. Problems")
    d.several("Problems", found.problems)
    d.say("\n4. Models")
    if not found.models:
        d.say("  none found: install some with `ollama pull`, or add names to the file")
    d.several("Models", found.models)
    d.say("\n5. Budget of a run")
    cfg.answers = d.number("Model answers per run", cfg.answers, 1)
    cfg.patience = d.number("End a run after this many answers without progress", cfg.patience, 0)
    if new_hosts:
        text = (text.rstrip() + "\n\n" if text.strip() else "") + new_hosts
    return checked(replace_table(text, "benchmark", benchmark_table(
        cfg, hosts, tests, found.problems, found.models)))


def main(a) -> int:
    from .testcheck import check as run_check
    from .testcheck import cpp_examples, verdict
    from .testhost import TestHostError
    path, repo = H.user_config_path(), Path(a.repo).resolve()
    quiet = a.yes or a.print_only
    if not quiet and not sys.stdin.isatty():
        print("error: no terminal to ask questions on: pass --yes to take the defaults, or "
              "--print to only see them", file=sys.stderr)
        return 2
    say = (lambda s: print(s, file=sys.stderr)) if a.print_only else print
    if not (repo / "examples").is_dir():
        print(f"error: no examples in {repo}: run this in the repository, or pass --repo",
              file=sys.stderr)
        return 2
    try:
        found = discover(repo, a.base_url)

        def check(name: str) -> bool:
            """True when the machine can test and is not busy."""
            try:
                r = run_check(name, cpp_examples(repo)[:1], 3, log=say, hosts=found.hosts,
                              cfg=found.config)
            except (H.HostError, TestHostError) as e:
                say(f"  {e}")
                return False
            say(f"  {name} is {verdict(r)}")
            return not verdict(r).startswith(("busy", "unsteady"))

        say(f"Your configuration: {path}" + ("" if path.exists() else " (new)"))
        if not quiet:
            say("Press Enter to take the suggestion in brackets; Ctrl-C leaves everything as "
                "it is.")
        old = path.read_text(encoding="utf-8") if path.exists() else ""
        text = configure(Dialog(None if quiet else input, say), found, old, check=check)
    except H.HostError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nnothing written")
        return 130
    if a.print_only:
        print(text, end="")
        return 0
    backup = write(text, path)
    say(f"\nwritten: {path}" + (f" (the old file: {backup.name})" if backup else ""))
    from .benchcli import me
    say(f"Next: `{me('bench start')}`. Run `{me('bench setup')}` again at any time.")
    return 0
