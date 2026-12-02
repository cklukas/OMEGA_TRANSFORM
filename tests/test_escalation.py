# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""Escalation instead of stopping (search.escalation) and reasoning only where it
pays off (search.think_mode = "mixed"): the stages run in order, a new best returns
to the normal search, each answer is sent with the reasoning flag the engine chose,
and the results record what happened."""
import json
import random
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from omega_transform import llm
from omega_transform.bench import summarize, variant_name
from omega_transform.config import LLMConfig, ModelSpec, check_search, load_config
from omega_transform.engine import Engine

TOY = Path(__file__).resolve().parent.parent / "examples" / "toy"


class Model:
    """Answers on the toy problem: ``improve(n, think)`` decides whether answer n raises
    the value (a new best) or only adds a comment (no progress). Records each request."""

    def __init__(self, improve=lambda n, think: False):
        self.improve = improve
        self.calls = []  # (think flag as passed, user prompt)
        self.tokens_in = self.tokens_out = 0
        self._lock = threading.Lock()

    def complete(self, messages, rng, model=None, max_chars=0, deadline=None, think=None):
        with self._lock:
            n = len(self.calls)
            self.calls.append((think, messages[-1]["content"]))
            self.last_stats = llm.CallStats("m", think=think)
        cur = messages[-1]["content"].split("## CURRENT PROGRAM", 1)[1]
        v = int(cur.split("    return ", 1)[1].split()[0])
        new = f"{v + 1}" if self.improve(n, think) else f"{v}  # try {n}"
        return (f"IDEA: answer {n}\n<<<<<<< SEARCH\n    return {v}\n=======\n"
                f"    return {new}\n>>>>>>> REPLACE"), "m"

    def check(self, reserve_gb=0.0, measured=None):
        return []


def engine(test, model, think=None, **search):
    cfg = load_config(TOY)
    cfg.llm.think = think
    cfg.evaluator.concurrency = 1
    cfg.search.iterations = 60
    cfg.search.sweep_budget = 0
    cfg.search.insights_interval = 0
    cfg.search.islands = 1
    cfg.search.repair_ratio = 0.0
    for k, v in search.items():
        setattr(cfg.search, k, v)
    tmp = test.enterContext(tempfile.TemporaryDirectory())
    eng = Engine(cfg, Path(tmp), llm=model, log=lambda s: None)
    test.addCleanup(eng.close)
    return eng


class EscalationTest(unittest.TestCase):
    def test_the_stages_run_in_order_before_the_run_stops(self):
        model = Model()
        eng = engine(self, model, patience=4, escalation=["think", "bold", "restart"],
                     escalation_patience=2)
        eng.run()
        self.assertEqual(eng.stop_reason, "no progress")
        events = json.loads(eng.db.meta("escalations"))
        self.assertEqual([(e["stage"], e["event"]) for e in events],
                         [("think", "start"), ("bold", "start"), ("restart", "start")])
        # 4 answers before the escalation and 2 of its own per stage; the answer that was
        # already being written when a stage began (or the run ended) comes on top.
        self.assertTrue(10 <= len(model.calls) <= 14, len(model.calls))
        flags = [t for t, _ in model.calls]
        self.assertEqual(flags[:4], [None] * 4)  # the configured reasoning until stuck
        self.assertTrue(all(flags[5:]))  # from the "think" stage on, answers reason
        prompts = [p for _, p in model.calls]
        stuck = [i for i, p in enumerate(prompts) if "The search is stuck" in p]
        self.assertTrue(stuck and stuck[0] in (4, 5))
        self.assertGreaterEqual(sum("substantially different" in p for p in prompts), 2)
        self.assertTrue(any("another branch than the best one" in p for p in prompts))

    def test_a_new_best_returns_to_the_normal_search(self):
        # The first answer written with reasoning finds a new best; nothing else does.
        first = []

        def improve(n, think):
            if think and not first:
                first.append(n)
                return True
            return False
        model = Model(improve)
        eng = engine(self, model, patience=3, escalation=["think", "bold"],
                     escalation_patience=2)
        eng.run()
        events = [(e["stage"], e["event"]) for e in json.loads(eng.db.meta("escalations"))]
        self.assertEqual(events[:2], [("think", "start"), ("think", "progress")])
        self.assertEqual(events[2:], [("think", "start"), ("bold", "start")])
        self.assertEqual(eng.stop_reason, "no progress")
        s = summarize(eng.db)
        self.assertEqual(s["think_improvements"], 1)
        self.assertGreaterEqual(s["think_calls"], 4)
        self.assertEqual(s["escalations"][1]["event"], "progress")

    def test_without_escalation_patience_stops_the_run(self):
        model = Model()
        eng = engine(self, model, patience=4)
        eng.run()
        self.assertEqual(eng.stop_reason, "no progress")
        self.assertIn(len(model.calls), (4, 5))
        self.assertEqual({t for t, _ in model.calls}, {None})
        self.assertIsNone(eng.db.meta("escalations"))

    def test_think_is_no_stage_when_every_answer_reasons(self):
        model = Model()
        eng = engine(self, model, think=True, patience=2, escalation=["think", "bold"],
                     escalation_patience=1)
        eng.run()
        stages = [e["stage"] for e in json.loads(eng.db.meta("escalations"))]
        self.assertEqual(stages, ["bold"])


class MixedThinkingTest(unittest.TestCase):
    def test_answers_reason_only_from_top_parents_at_the_set_share(self):
        model = Model(lambda n, think: True)  # every answer is a new best: parent = top
        eng = engine(self, model, think_mode="mixed", think_ratio=1.0, iterations=6)
        eng.run()
        self.assertEqual([t for t, _ in model.calls], [True] * 6)

    def test_mixed_without_a_share_never_reasons_unless_stuck(self):
        model = Model()
        eng = engine(self, model, think_mode="mixed", think_ratio=0.0, patience=3,
                     escalation=["think"], escalation_patience=2)
        eng.run()
        flags = [t for t, _ in model.calls]
        self.assertEqual(flags[:3], [False] * 3)  # explicitly off, not the model default
        self.assertEqual(flags[4:6], [True, True])  # the stage's own two answers


class ConfigTest(unittest.TestCase):
    def test_unknown_or_repeated_stages_are_rejected(self):
        from omega_transform.config import SearchConfig
        with self.assertRaises(ValueError):
            check_search(SearchConfig(escalation=["think", "pray"]))
        with self.assertRaises(ValueError):
            check_search(SearchConfig(escalation=["bold", "bold"]))
        with self.assertRaises(ValueError):
            check_search(SearchConfig(think_mode="sometimes"))
        check_search(SearchConfig(escalation=["restart", "think"], think_mode="mixed"))

    def test_variant_names(self):
        # Escalating is the benchmark's standard (version 5) and is not named.
        self.assertEqual(variant_name(False), "no-think")
        self.assertEqual(variant_name(True), "think")
        self.assertEqual(variant_name(False, escalate=False), "no-think+no-escalate")
        self.assertEqual(variant_name("mixed"), "mixed")
        self.assertEqual(variant_name(None), "default")


class RecordingOllama:
    """A local /api/chat that answers at once and keeps every request body."""

    def __init__(self):
        self.bodies = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                outer.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                for line in ({"message": {"content": "ok"}, "done": False},
                             {"message": {}, "done": True, "eval_count": 1}):
                    self.wfile.write((json.dumps(line) + "\n").encode())

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class RequestFlagTest(unittest.TestCase):
    def test_a_request_can_switch_reasoning_on_or_off(self):
        server = RecordingOllama()
        self.addCleanup(server.close)
        ens = llm.Ensemble(LLMConfig(base_url=server.base, models=[ModelSpec("m")], think=False))
        msgs = [{"role": "user", "content": "hi"}]
        ens.complete(msgs, random.Random())
        self.assertIs(ens.last_stats.think, False)
        ens.complete(msgs, random.Random(), think=True)
        self.assertIs(ens.last_stats.think, True)
        ens.cfg.think = None
        ens.complete(msgs, random.Random())
        self.assertEqual([b.get("think", "unset") for b in server.bodies], [False, True, "unset"])


if __name__ == "__main__":
    unittest.main()
