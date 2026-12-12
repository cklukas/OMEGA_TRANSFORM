# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""What the grid may spend on rented hosts, and the user's recorded consent
(omega_transform.spending)."""
import io
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from omega_transform import hosts as H
from omega_transform import spending as S


class Tty(io.StringIO):
    def isatty(self):
        return True


class SpendingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        cfg = self.tmp / "config.toml"
        cfg.write_text("""
[rented]
reserve = 100
max_units_per_month = 300
[hosts.g4]
label = "G4"
backend = "colab"
cost_per_hour = 10
max_hours = 12
[hosts.g4.colab]
gpu = "G4"
""")
        env = mock.patch.dict(os.environ, {"OMEGA_USER_CONFIG": str(cfg),
                                           "XDG_STATE_HOME": str(self.tmp / "state")})
        env.start()
        self.addCleanup(env.stop)
        self.host = H.load_host("g4")
        self.policy = S.load_policy()

    def test_policy(self):
        self.assertEqual((self.policy.reserve, self.policy.max_units_per_month), (100, 300))
        bad = self.tmp / "bad.toml"
        bad.write_text("[rented]\nreserve = -5\n")
        with self.assertRaisesRegex(H.HostError, "reserve must be"):
            S.load_policy(bad)
        self.assertEqual((self.policy.hang_minutes, self.policy.orphan_minutes), (60, 120))
        good = self.tmp / "good.toml"
        good.write_text("[rented]\nhang_minutes = 45\norphan_minutes = 90\n")
        self.assertEqual((S.load_policy(good).hang_minutes, S.load_policy(good).orphan_minutes),
                         (45, 90))
        bad.write_text("[rented]\norphan_minutes = 2\n")
        with self.assertRaises(H.HostError):
            S.load_policy(bad)

    def test_month_use_counts_this_month_only(self):
        now = time.mktime((2026, 12, 15, 12, 0, 0, 0, 0, -1))
        H.write_ledger(self.host, {"sessions": [
            {"start": now - 40 * 86400, "end": now - 40 * 86400 + 3600},  # November
            {"start": now - 7200, "end": now - 3600, "rate": 9.0}]})       # December, 1 h
        self.assertEqual(S.month_use([self.host], now), (9.0, 1.0))

    def test_room_and_decisions(self):
        usage = {"balance": 120.0, "rate": 0.0, "assignments": 0}
        r = S.room(self.policy, [self.host], usage)
        self.assertEqual(r.units, 20.0)  # balance above the reserve is the tightest
        ok, why = S.may_start(self.policy, [self.host], usage, self.host, 60)
        self.assertTrue(ok)  # 1.25 h x 10 = 12.5 <= 20
        ok, why = S.may_start(self.policy, [self.host], usage, self.host, 120)
        self.assertFalse(ok)  # 2.25 h x 10 = 22.5 > 20
        self.assertIn("22.5 units needed", why)
        self.assertIsNone(S.must_wind_down(self.policy, [self.host], usage, self.host, 60))
        self.assertIn("units left", S.must_wind_down(self.policy, [self.host], usage,
                                                     self.host, 120))
        self.assertFalse(S.may_start(self.policy, [self.host], None, self.host, 1)[0])

    def test_a_dearer_provider_rate_counts_for_every_running_host(self):
        a, b = (mock.Mock(cost_per_hour=c) for c in (10.0, 2.0))
        with mock.patch.object(S.H, "session_open", lambda h: 1.0):
            usage = {"balance": 100.0, "rate": 15.0, "assignments": 2}
            self.assertAlmostEqual(S.rate_of(a, usage, [a, b]), 12.5)
            self.assertAlmostEqual(S.rate_of(b, usage, [a, b]), 2.5)
            usage["rate"] = 6.0  # cheaper than configured: stay on the safe side
            self.assertEqual(S.rate_of(a, usage, [a, b]), 10.0)
            usage.update(rate=15.0, assignments=3)  # a runtime that is not the grid's
            self.assertEqual(S.rate_of(a, usage, [a, b]), 10.0)

    def test_accepting_an_empty_balance(self):
        p = S.Policy(reserve=-1)
        self.assertTrue(S.may_start(p, [self.host], {"balance": 1.0, "rate": 0,
                                                     "assignments": 0}, self.host, 600)[0])
        self.assertFalse(S.may_start(p, [self.host], {"balance": 0.0, "rate": 0,
                                                      "assignments": 0}, self.host, 1)[0])
        self.assertIsNone(S.must_wind_down(p, [self.host], {"balance": 0.5, "rate": 0,
                                                            "assignments": 1}, self.host, 600))

    def ask(self, answer, skip=False, tty=True):
        inp = Tty(answer) if tty else io.StringIO(answer)
        out = io.StringIO()
        with mock.patch.object(S, "colab_usage", lambda h, fresh=False: {
                "balance": 2500.0, "rate": 9.59, "assignments": 1}):
            ok = S.confirm(self.policy, [self.host], skip, out=out, inp=inp,
                           sleep=lambda s: None)
        return ok, out.getvalue(), S.consent_log_path().read_text(encoding="utf-8")

    def test_confirmation_and_its_log(self):
        ok, shown, log = self.ask("\n")
        self.assertFalse(ok)  # Enter alone means no
        self.assertIn("WARNING", shown)
        self.assertIn("Confirm usage [y/N]", shown)
        self.assertIn("Your current balance: 2500.0", shown)
        self.assertIn("Reserve: 100 units stay untouched", shown)
        self.assertIn("Monthly limit: 300", shown)
        self.assertIn("DECLINED", log)
        self.assertRegex(log, rf"started by: {os.getpid()} \S+ <- {os.getppid()} ")
        self.assertIn("  | Your current balance: 2500.0", log)
        ok, shown, log = self.ask("y\n")
        self.assertTrue(ok)
        self.assertIn("APPROVED (answer 'y')", log)
        self.assertEqual(log.count("====="), 2)  # appended, never overwritten
        ok, shown, log = self.ask("", tty=False)
        self.assertFalse(ok)
        self.assertIn("NOT STARTED (no terminal", log)
        ok, shown, log = self.ask("", skip=True, tty=False)
        self.assertTrue(ok)
        self.assertIn("COST CONFIRMATION SKIPPED", shown)
        self.assertIn("APPROVED WITHOUT ASKING (--skip-cost-confirmation)", log)


if __name__ == "__main__":
    unittest.main()
