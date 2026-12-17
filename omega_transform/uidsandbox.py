# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""The Linux sandbox for machines that allow no namespaces: users and seccomp.

Usage: python -I uidsandbox.py [--candidate] [--problem DIR] WORKDIR -- COMMAND [ARG]...

Since mid-December 2026 Google Colab runs its runtimes (as root, in a Docker
container) under a seccomp filter that refuses every new namespace: bwrap and
``unshare`` fail with "Operation not permitted", and Landlock is missing too. What
is left are the oldest Unix means, and this wrapper, a command prefix like
``bwrap`` (``evaluator.sandbox_prefix``), uses them. Started as root, it

* gives the job directory to a group of its own (derived from the path) and
  makes it writable for that group only;
* lets only the group ``PROBLEM_GID`` read the problem directory (``--problem``);
  if the job directory lies inside it, others may only pass through to it;
* drops to a user of its own: the evaluator's user is in both groups, the
  candidate's user (``--candidate``) only in the job's group, so candidate code
  neither reads the problem directory nor signals or traces the evaluator;
* forbids new privileges (setuid programs stay without effect) and installs a
  seccomp filter: ``socket`` only for local (Unix) sockets, no ``io_uring``, no
  foreign system call ABIs. So there is no network, loopback included.

The process then runs COMMAND in its place (same process id, exit status passed on).
Unlike bwrap it can write to world-writable places (/tmp, /dev/shm) besides the job
directory; nothing there belongs to the jobs or their results.

The script uses the standard library only: it runs with ``python -I``.
"""
from __future__ import annotations

import ctypes
import errno
import os
import platform
import stat
import sys
import zlib
from pathlib import Path

PROBLEM_GID = 61999  # may read problem directories: evaluators only
BASE_ID = 200000     # job ids: an even group/evaluator id, the next odd one for the candidate


def job_ids(workdir: str) -> tuple[int, int, int]:
    """(group, evaluator user, candidate user) of a job directory."""
    base = BASE_ID + 2 * (zlib.crc32(os.fsencode(workdir)) % (1 << 19))
    return base, base, base + 1


def within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def problem_plan(problem: Path, workdir: Path, listdir=os.listdir) -> list[tuple[Path, str]]:
    """What becomes of the problem directory: ("closed", p) only the group
    PROBLEM_GID may read p, others nothing; ("pass", p) others may only pass
    through p, on the way to the job directory within."""
    if not within(workdir, problem) or workdir == problem:
        return [(problem, "closed")]
    plan, d = [], problem
    for part in workdir.relative_to(problem).parts:
        plan.append((d, "pass"))
        plan += [(d / c, "closed") for c in sorted(listdir(d)) if c != part]
        d = d / part
    return plan


def _owner_to_group(mode: int) -> int:
    """The group may read (and pass) what the owner may, never write; others nothing."""
    return (mode & ~0o077) | ((mode & 0o500) >> 3)


def prepare_problem(problem: Path, workdir: Path) -> None:
    for p, how in problem_plan(problem, workdir):
        st = os.lstat(p)
        if stat.S_ISLNK(st.st_mode):
            continue
        mode = _owner_to_group(stat.S_IMODE(st.st_mode)) | (0o001 if how == "pass" else 0)
        if st.st_gid != PROBLEM_GID:
            os.chown(p, -1, PROBLEM_GID)
        if mode != stat.S_IMODE(st.st_mode):
            os.chmod(p, mode)


def prepare_workdir(workdir: Path, gid: int, problem: Path | None) -> None:
    """The job directory: the job's group may change everything in it, others
    nothing; every directory above it may be passed through."""
    for d in workdir.parents:
        if problem is not None and within(d, problem):
            continue  # prepare_problem decides there
        m = stat.S_IMODE(os.stat(d).st_mode)
        if not m & 0o001:
            os.chmod(d, m | 0o001)
    os.chown(workdir, 0, gid)
    os.chmod(workdir, 0o2770)
    for root, dirs, files in os.walk(workdir):
        for name in dirs + files:
            p = os.path.join(root, name)
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                continue
            mode = stat.S_IMODE(st.st_mode)
            want = mode | ((mode & 0o700) >> 3) | (0o2000 if stat.S_ISDIR(st.st_mode) else 0)
            if st.st_gid != gid:
                os.chown(p, -1, gid)
            if want != mode:
                os.chmod(p, want)


# ------------------------------------------------------------------ seccomp

class _Insn(ctypes.Structure):
    _fields_ = [("code", ctypes.c_ushort), ("jt", ctypes.c_ubyte),
                ("jf", ctypes.c_ubyte), ("k", ctypes.c_uint)]


class _Prog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(_Insn))]


LD_ABS, JEQ, JGE, RET = 0x20, 0x15, 0x35, 0x06
RET_KILL_PROCESS, RET_ALLOW, RET_ERRNO = 0x80000000, 0x7FFF0000, 0x00050000
AF_UNIX = 1
IO_URING_SETUP = 425  # the same number on every architecture


def seccomp_program(machine: str | None = None) -> list[tuple[int, int, int, int]]:
    """The filter as (code, jt, jf, k) instructions over struct seccomp_data
    (nr at offset 0, arch at 4, args[0] at 16)."""
    machine = (machine or platform.machine()).lower()
    if machine in ("x86_64", "amd64"):
        arch, socket_nr, x32 = 0xC000003E, 41, True
    elif machine in ("aarch64", "arm64"):
        arch, socket_nr, x32 = 0xC00000B7, 198, False
    else:
        raise OSError(f"no seccomp filter for {machine}")
    prog = [(LD_ABS, 0, 0, 4),
            (JEQ, 1, 0, arch),
            (RET, 0, 0, RET_KILL_PROCESS),          # a foreign ABI (i386, ...)
            (LD_ABS, 0, 0, 0)]
    if x32:
        prog += [(JGE, 0, 1, 0x40000000),
                 (RET, 0, 0, RET_ERRNO | errno.ENOSYS)]
    prog += [(JEQ, 0, 1, IO_URING_SETUP),
             (RET, 0, 0, RET_ERRNO | errno.EPERM),
             (JEQ, 0, 3, socket_nr),
             (LD_ABS, 0, 0, 16),                     # the address family
             (JEQ, 1, 0, AF_UNIX),
             (RET, 0, 0, RET_ERRNO | errno.EACCES),
             (RET, 0, 0, RET_ALLOW)]
    return prog


def install_seccomp() -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
    insns = seccomp_program()
    arr = (_Insn * len(insns))(*[_Insn(*i) for i in insns])
    prog = _Prog(len(insns), arr)
    if libc.prctl(38, 1, 0, 0, 0):  # PR_SET_NO_NEW_PRIVS
        raise OSError(ctypes.get_errno(), "PR_SET_NO_NEW_PRIVS failed")
    if libc.prctl(22, 2, ctypes.addressof(prog), 0, 0):  # PR_SET_SECCOMP, MODE_FILTER
        raise OSError(ctypes.get_errno(), "seccomp filter refused")


# ------------------------------------------------------------------ main

def main(argv: list[str]) -> int:
    candidate, problem = False, None
    try:
        sep = argv.index("--")
    except ValueError:
        sep = -1
    opts, cmd = argv[:sep], argv[sep + 1:]
    while opts and opts[0].startswith("--"):
        o = opts.pop(0)
        if o == "--candidate":
            candidate = True
        elif o == "--problem" and opts:
            problem = Path(os.path.realpath(opts.pop(0)))
        else:
            opts = []
            break
    if sep < 0 or len(opts) != 1 or not cmd:
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    if os.geteuid() != 0:
        print("uidsandbox: must start as root", file=sys.stderr)
        return 126
    workdir = Path(os.path.realpath(opts[0]))
    gid, evaluator, cand = job_ids(str(workdir))
    try:
        if problem is not None:
            prepare_problem(problem, workdir)
        prepare_workdir(workdir, gid, problem)
        os.setgroups([gid] if candidate else [gid, PROBLEM_GID])
        os.setgid(gid)
        os.setuid(cand if candidate else evaluator)
        os.environ["HOME"] = str(workdir)
        install_seccomp()
    except OSError as e:
        print(f"uidsandbox: {e}", file=sys.stderr)
        return 126
    os.umask(0o007)
    try:
        os.execvp(cmd[0], cmd)
    except OSError as e:
        print(f"uidsandbox: cannot run {cmd[0]}: {e}", file=sys.stderr)
        return 127


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
