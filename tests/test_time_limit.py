# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""The time limit holds: an answer still being written is abandoned at it
(llm.TimeUp), and the engine ends the run without counting that answer against
the model. (Benchmark runs are budgeted in model answers since result version 6;
the time limit is their safety cap.)"""
import json
import random
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from omega_transform import llm
from omega_transform.config import LLMConfig, ModelSpec, load_config
from omega_transform.engine import Engine

TOY = Path(__file__).resolve().parent.parent / "examples" / "toy"


class EndlessOllama:
    """A local /api/chat that streams one short piece every 50 ms and never ends."""

    def __init__(self):
        self.closed = threading.Event()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                try:
                    for _ in range(2000):
                        line = {"message": {"content": "word "}, "done": False}
                        self.wfile.write((json.dumps(line) + "\n").encode())
                        self.wfile.flush()
                        time.sleep(0.05)
                except OSError:  # the client left: BrokenPipe, reset, or aborted (Windows)
                    outer.closed.set()

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class AbandonTest(unittest.TestCase):
    def test_an_answer_is_abandoned_at_the_deadline(self):
        server = EndlessOllama()
        self.addCleanup(server.close)
        cfg = LLMConfig(base_url=server.base, models=[ModelSpec("endless")])
        t0 = time.monotonic()
        with self.assertRaises(llm.TimeUp) as cm:
            llm.Ensemble(cfg).complete([{"role": "user", "content": "hi"}], random.Random(),
                                       deadline=t0 + 0.5)
        self.assertLess(time.monotonic() - t0, 5.0)
        self.assertIn("word", cm.exception.partial)
        # Leaving the stream closes the connection, so the server stops writing.
        self.assertTrue(server.closed.wait(5.0))

    def test_no_request_starts_after_the_deadline(self):
        cfg = LLMConfig(base_url="http://127.0.0.1:9", models=[ModelSpec("m")])
        with self.assertRaises(llm.TimeUp):
            llm.Ensemble(cfg).complete([{"role": "user", "content": "hi"}], random.Random(),
                                       deadline=time.monotonic() - 1)


class CutOffModel:
    """Answers like a model that improves each time, until the third answer, which
    the time limit cuts off."""

    def __init__(self):
        self.calls, self.deadlines = 0, []
        self.tokens_in = self.tokens_out = 0

    def complete(self, messages, rng, model=None, max_chars=0, deadline=None):
        self.deadlines.append(deadline)
        self.calls += 1
        if self.calls >= 3:
            raise llm.TimeUp("m: answer abandoned at the time limit", "IDEA: half")
        cur = messages[-1]["content"].split("## CURRENT PROGRAM", 1)[1]
        v = int(cur.split("    return ", 1)[1].split()[0])
        return (f"IDEA: return {v + 1}\n<<<<<<< SEARCH\n    return {v}\n=======\n"
                f"    return {v + 1}\n>>>>>>> REPLACE"), "m"

    def check(self, reserve_gb=0.0, measured=None):
        return []


class EngineTest(unittest.TestCase):
    def test_the_run_ends_at_the_limit_without_a_model_error(self):
        cfg = load_config(TOY)
        cfg.evaluator.concurrency = 1
        cfg.search.iterations = 50
        cfg.search.max_minutes = 60
        cfg.search.sweep_budget = 0
        cfg.search.insights_interval = 0
        cfg.search.islands = 1
        model = CutOffModel()
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        eng = Engine(cfg, Path(tmp), llm=model, log=lambda s: None)
        self.addCleanup(eng.close)
        eng.run()
        self.assertEqual(eng.stop_reason, "time limit")
        self.assertEqual(eng.db.count("llm_error"), 0)
        self.assertEqual(model.calls, 3)
        self.assertTrue(all(d is not None for d in model.deadlines))


if __name__ == "__main__":
    unittest.main()
