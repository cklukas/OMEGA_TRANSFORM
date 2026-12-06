# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""Finding a model's original repository, release date and developer
(omega_transform.releases, omega_transform.report), against a fake Hugging Face."""
import unittest
from unittest import mock

from omega_transform import releases as R
from omega_transform import report as P

# repository -> (created, billions of parameters or None, tags)
HUB = {
    "Qwen/Qwen4-35B-A3B": ("2026-12-03", 56.8, []),
    "bartowski/Qwen4-35B-A3B-GGUF": ("2026-12-04", None, ["base_model:quantized:Qwen/Qwen4-35B-A3B"]),
    "Qwen/Qwen3.6-35B-A3B": ("2026-04-15", 35.1, []),
    "prism-ml/Ternary-Bonsai-2.5-27B-GGUF": ("2026-11-25", None,
                                             ["base_model:quantized:Qwen/Qwen3.8-27B"]),
    "Qwen/Qwen3.8-27B": ("2026-08-01", 27.0, []),
    "org/Inkling-2-Mini": ("2026-11-17", 26.1, []),
    "fan/Inkling-2-Mini-Uncensored": ("2026-11-22", 26.1, []),
    "unsloth/Inkling-2-Mini-GGUF": ("2026-11-18", None, ["base_model:quantized:org/Inkling-2-Mini"]),
    "microsoft/phi-4": ("2024-12-11", 14.7, []),
    "microsoft/Phi-4-mini-instruct": ("2025-02-19", 3.8, []),
    "llm-jp/x-32b-gguf": ("2026-09-24", None, []),
    "llm-jp/x-32b": ("2026-09-16", 32.1, []),
}
SEARCH = {"inkling-2-mini": ["unsloth/Inkling-2-Mini-GGUF", "fan/Inkling-2-Mini-Uncensored",
                             "org/Inkling-2-Mini"],
          "phi-4": ["microsoft/Phi-4-mini-instruct", "microsoft/phi-4"],
          "ternary-bonsai-2.5": ["prism-ml/Ternary-Bonsai-2.5-27B-GGUF"]}
PAGES = {"qwen4": ["Qwen/Qwen4-35B-A3B"], "phi4": [], "inkling-2-mini": []}


def fake_json(url):
    if "?search=" in url:
        q = url.split("?search=")[1].split("&")[0]
        return [{"id": r} for r in SEARCH.get(q, [])]
    repo = url.split("/api/models/")[1]
    if repo not in HUB:
        raise OSError("404")
    created, params, tags = HUB[repo]
    return {"createdAt": created + "T00:00:00Z", "tags": tags,
            "safetensors": {"total": params * 1e9} if params else None}


def fake_page(model):
    name = model.split(":")[0]
    if name not in PAGES:
        raise OSError("404")
    return PAGES[name]


class FindRepoTest(unittest.TestCase):
    def setUp(self):
        for target, fn in ((R, "_get_json"), (R, "ollama_page_repos")):
            p = mock.patch.object(target, fn, {"_get_json": fake_json,
                                               "ollama_page_repos": fake_page}[fn])
            p.start()
            self.addCleanup(p.stop)

    def find(self, model, params):
        return R.find_repo(model, params, log=lambda s: None)

    def test_a_quantized_copy_leads_to_its_original(self):
        self.assertEqual(self.find("hf.co/bartowski/Qwen4-35B-A3B-GGUF:Q6_K", 35),
                         ("Qwen/Qwen4-35B-A3B", "source of the quantized copy"))

    def test_an_official_gguf_repository_leads_to_the_plain_one(self):
        self.assertEqual(self.find("hf.co/llm-jp/x-32b-gguf:Q4_K_M", 32)[0], "llm-jp/x-32b")

    def test_the_only_repository_on_the_ollama_page_wins(self):
        # its count (with vision parts) is far off, and a search would find Qwen3.6
        self.assertEqual(self.find("qwen4:35b-a3b", 35), ("Qwen/Qwen4-35B-A3B", "ollama.com page"))

    def test_search_takes_the_oldest_with_the_name_and_size(self):
        # the fine-tune is newer, the GGUF copy leads to the original
        self.assertEqual(self.find("inkling-2-mini:26b-a5b", 26)[0], "org/Inkling-2-Mini")
        # the mini model has the name but not the size
        self.assertEqual(self.find("phi4:14b", 14.7)[0], "microsoft/phi-4")

    def test_a_build_of_another_model_is_not_followed_to_it(self):
        self.assertEqual(self.find("ternary-bonsai-2.5:27b-q2_0", 27)[0],
                         "prism-ml/Ternary-Bonsai-2.5-27B-GGUF")

    def test_refresh_fills_date_repository_and_size_from_the_results(self):
        out = R.refresh({}, [], log=lambda s: None, ollama_url=None,
                        local={"phi4:14b": 14.7}, only_missing=True)
        self.assertEqual(out["phi4:14b"], {"params_b": 14.7, "repo": "microsoft/phi-4",
                                           "found_by": "Hugging Face search",
                                           "released": "2024-12-11", "source": "huggingface"})
        # an entry with a date is left alone
        kept = R.refresh({"phi4:14b": {"released": "2000-01-01"}}, [], log=lambda s: None,
                         ollama_url=None, local={"phi4:14b": 14.7}, only_missing=True)
        self.assertEqual(kept["phi4:14b"]["released"], "2000-01-01")


class DeveloperTest(unittest.TestCase):
    def tearDown(self):
        P.REPOS.clear()

    def test_the_repository_owner_names_the_developer(self):
        model = "hf.co/mmnga-o/Qwen3-Swallow-30B-A3B-RL-v0.2-gguf:Q4_K_M"
        self.assertEqual(P.developer(model), "Alibaba (Qwen)")  # by name only
        P.REPOS[model] = "tokyotech-llm/Qwen3-Swallow-30B-A3B-RL-v0.2"
        self.assertEqual(P.developer(model), "Science Tokyo (Swallow)")
        self.assertEqual(P.country(P.developer(model)), "Japan")
        P.REPOS["x:1"] = "someone/x"
        self.assertEqual(P.developer("x:1"), "someone")  # an unlisted owner as it is

    def test_parameters_from_the_results_and_missing_metadata(self):
        results = [{"model": "a:1", "model_params": "8.2B"}, {"model": "gemma4:9b"}]
        rel = P.with_result_params({"a:1": {"released": "2026-01-01"}}, results)
        self.assertEqual(rel["a:1"]["params_b"], 8.2)
        lines = P.missing_metadata(results, {"a:1": {"released": "2026-01-01"}})
        self.assertEqual(len(lines), 2)
        self.assertIn("a:1: no profile for developer 'other'", lines[0])
        self.assertEqual(lines[1], "gemma4:9b: no release date")


if __name__ == "__main__":
    unittest.main()
