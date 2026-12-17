# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""The parts of the user sandbox (uidsandbox.py) that need neither Linux nor root:
the ids of a job, what happens to the problem directory, and the seccomp filter.
The sandbox itself is tried on a Colab runtime (see the module's docstring)."""
import errno
import unittest
from pathlib import Path

from omega_transform import uidsandbox as U


def run_filter(prog, nr, arch, arg0=0):
    """Interpret the filter for one system call, as the kernel would."""
    data = {0: nr, 4: arch, 16: arg0}
    a, pc = 0, 0
    while True:
        code, jt, jf, k = prog[pc]
        if code == U.LD_ABS:
            a, pc = data[k], pc + 1
        elif code == U.JEQ:
            pc += 1 + (jt if a == k else jf)
        elif code == U.JGE:
            pc += 1 + (jt if a >= k else jf)
        elif code == U.RET:
            return k
        else:
            raise AssertionError(f"unknown instruction {code:#x}")


class UidSandboxTest(unittest.TestCase):
    def test_job_ids(self):
        g, ev, cand = U.job_ids("/content/omega/runs/r1/jobs/g3")
        self.assertEqual((g, ev), (g, g))
        self.assertEqual(cand, g + 1)
        self.assertEqual(g % 2, 0)
        self.assertGreaterEqual(g, U.BASE_ID)
        self.assertNotEqual(U.job_ids("/content/omega/runs/r1/jobs/g4")[0], g)

    def test_problem_closed_when_the_job_lies_elsewhere(self):
        self.assertEqual(U.problem_plan(Path("/p"), Path("/runs/j1")), [(Path("/p"), "closed")])

    def test_problem_passed_through_to_a_job_inside(self):
        tree = {Path("/p"): ["evaluator.py", "data", "jobs"],
                Path("/p/jobs"): ["j1", "j2"]}
        plan = U.problem_plan(Path("/p"), Path("/p/jobs/j1"), listdir=lambda d: tree[d])
        self.assertEqual(plan, [(Path("/p"), "pass"), (Path("/p/data"), "closed"),
                                (Path("/p/evaluator.py"), "closed"),
                                (Path("/p/jobs"), "pass"), (Path("/p/jobs/j2"), "closed")])

    def test_owner_bits_become_group_bits(self):
        self.assertEqual(U._owner_to_group(0o755), 0o750)
        self.assertEqual(U._owner_to_group(0o700), 0o750)
        self.assertEqual(U._owner_to_group(0o644), 0o640)

    def test_filter(self):
        for machine, arch, socket_nr in (("x86_64", 0xC000003E, 41),
                                         ("aarch64", 0xC00000B7, 198)):
            prog = U.seccomp_program(machine)
            run = lambda nr, a0=0, ar=arch: run_filter(prog, nr, ar, a0)  # noqa: E731
            self.assertEqual(run(socket_nr, 2), U.RET_ERRNO | errno.EACCES)   # AF_INET
            self.assertEqual(run(socket_nr, 10), U.RET_ERRNO | errno.EACCES)  # AF_INET6
            self.assertEqual(run(socket_nr, 16), U.RET_ERRNO | errno.EACCES)  # AF_NETLINK
            self.assertEqual(run(socket_nr, U.AF_UNIX), U.RET_ALLOW)
            self.assertEqual(run(U.IO_URING_SETUP), U.RET_ERRNO | errno.EPERM)
            self.assertEqual(run(0), U.RET_ALLOW)
            self.assertEqual(run(0, ar=0x40000003), U.RET_KILL_PROCESS)  # i386
        x86 = U.seccomp_program("x86_64")
        self.assertEqual(run_filter(x86, 0x40000000 + 41, 0xC000003E, 2),
                         U.RET_ERRNO | errno.ENOSYS)  # x32
        with self.assertRaises(OSError):
            U.seccomp_program("riscv64")

    def test_usage_errors(self):
        self.assertEqual(U.main(["/w"]), 2)
        self.assertEqual(U.main(["--bogus", "/w", "--", "true"]), 2)


if __name__ == "__main__":
    unittest.main()
