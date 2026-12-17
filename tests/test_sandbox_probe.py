# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""Which Linux sandbox the evaluator picks (evaluator.sandbox_backend), with the
probes simulated: bwrap with its own network namespace, bwrap inside one made by
`unshare -n` (Google Colab until 2026-12, where bwrap cannot configure loopback),
users of their own (uidsandbox.py: root without namespaces, Google Colab since
2026-12), or none."""
import subprocess
import unittest
from pathlib import Path
from unittest import mock

from omega_transform import evaluator as E


def probe_results(net_ok: bool, unshare_ok: bool, plain_ok: bool = True):
    def probe(net: bool, unshare: bool = False):
        ok = (unshare_ok if unshare else net_ok if net else plain_ok)
        return subprocess.CompletedProcess([], 0 if ok else 1, "",
                                           "" if ok else "bwrap: loopback: Failed RTM_NEWADDR")
    return probe


class SandboxProbeTest(unittest.TestCase):
    def pick(self, net_ok, unshare_ok, only_loopback=False, root=False, uid_ok=False):
        for cache in (E._backend, E._problem, E._net_by_environment, E._net_by_unshare):
            cache.clear()
        self.addCleanup(lambda: [c.clear() for c in (E._backend, E._problem,
                                                     E._net_by_environment, E._net_by_unshare)])
        with mock.patch.object(E.sys, "platform", "linux"), \
                mock.patch.object(E.shutil, "which", lambda name: f"/usr/bin/{name}"), \
                mock.patch.object(E, "_bwrap_probe", probe_results(net_ok, unshare_ok)), \
                mock.patch.object(E, "_only_loopback", lambda: only_loopback), \
                mock.patch.object(E.os, "geteuid", lambda: 0 if root else 1000, create=True), \
                mock.patch.object(E, "_uid_probe", lambda: subprocess.CompletedProcess(
                    [], 0 if uid_ok else 126, "", "" if uid_ok else "uidsandbox: refused")), \
                mock.patch.object(E, "WINDOWS", False):
            backend = E.sandbox_backend()
            return backend, E.sandbox_status(), E.sandbox_prefix(Path("/w"), hide=Path("/p"))

    def test_bwrap_with_its_own_network_namespace(self):
        backend, status, prefix = self.pick(net_ok=True, unshare_ok=True)
        self.assertEqual(backend, "bwrap")
        self.assertEqual(prefix[0], "bwrap")
        self.assertIn("--unshare-net", prefix)

    def test_colab_bwrap_inside_unshare(self):
        backend, status, prefix = self.pick(net_ok=False, unshare_ok=True)
        self.assertEqual(backend, "bwrap")
        self.assertEqual(prefix[:3], ["unshare", "-n", "bwrap"])
        self.assertNotIn("--unshare-net", prefix)  # the namespace comes from unshare
        self.assertIn("unshare -n", status)
        self.assertEqual(prefix[-3:], ["--bind", str(Path("/w")), str(Path("/w"))])
        self.assertIn("--tmpfs", prefix)

    def test_no_namespace_at_all_means_no_sandbox(self):
        backend, status, prefix = self.pick(net_ok=False, unshare_ok=False)
        self.assertIsNone(backend)
        self.assertEqual(prefix, [])
        self.assertIn("Failed RTM_NEWADDR", status)

    def test_root_without_namespaces_uses_users_of_its_own(self):
        backend, status, prefix = self.pick(net_ok=False, unshare_ok=False, root=True,
                                            uid_ok=True)
        self.assertEqual(backend, "uid")
        self.assertIn("seccomp", status)
        self.assertEqual(prefix[1:3], ["-I", E.UIDSANDBOX])
        self.assertEqual(prefix[3:], ["--candidate", "--problem", str(Path("/p")),
                                      str(Path("/w")), "--"])
        self.assertEqual(E.sandbox_prefix(Path("/w"), problem_dir=Path("/p"))[3:],
                         ["--problem", str(Path("/p")), str(Path("/w")), "--"])

    def test_root_whose_user_sandbox_fails_has_none(self):
        backend, status, prefix = self.pick(net_ok=False, unshare_ok=False, root=True)
        self.assertIsNone(backend)
        self.assertIn("Failed RTM_NEWADDR", status)
        self.assertIn("user sandbox failed too", status)

    def test_a_hanging_try_does_not_end_the_search(self):
        # uconsole CI runner (2026-12): bwrap with its own network namespace hung
        # until its time limit; the filesystem-only way must still be tried.
        for cache in (E._backend, E._problem, E._net_by_environment, E._net_by_unshare):
            cache.clear()
        self.addCleanup(lambda: [c.clear() for c in (E._backend, E._problem,
                                                     E._net_by_environment, E._net_by_unshare)])

        def run(args, **kw):
            if "--unshare-net" in args or args[0] == "unshare":
                raise subprocess.TimeoutExpired(args, kw.get("timeout"))
            return subprocess.CompletedProcess(args, 0, "", "")
        with mock.patch.object(E.sys, "platform", "linux"), \
                mock.patch.object(E.shutil, "which", lambda name: f"/usr/bin/{name}"), \
                mock.patch.object(E.subprocess, "run", run), \
                mock.patch.object(E, "_only_loopback", lambda: True), \
                mock.patch.object(E, "WINDOWS", False):
            self.assertEqual(E.sandbox_backend(), "bwrap")
            self.assertNotIn("--unshare-net", E.sandbox_prefix(Path("/w"), hide=Path("/p")))


if __name__ == "__main__":
    unittest.main()
