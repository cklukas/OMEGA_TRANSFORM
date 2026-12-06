# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
"""When each benchmarked model was released, for a timeline per developer.

Ollama does not record when a model was released (its pages only say when a tag
was last updated), so the dates come from the model's original publication:

- local models: the creation date of the original Hugging Face repository,
  named per model in ``bench/model-releases.json`` (an Ollama name does not tell
  which repository it came from, so the mapping is kept by hand);
- OpenRouter models: the ``created`` timestamp of OpenRouter's model list.

``omega model-releases`` fills in the dates; the file is committed, so the
benchmark page is rendered without network access.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import urllib.parse
from pathlib import Path

from .llm import OPENROUTER_URL, urlopen

HF_API = "https://huggingface.co/api/models"
DEFAULT_FILE = Path("bench/model-releases.json")


def load(path: Path = DEFAULT_FILE) -> dict[str, dict]:
    """{model: {"repo": ..., "released": "YYYY-MM-DD", "source": ...}}"""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")).get("models", {})
    except (OSError, ValueError):
        return {}


def save(models: dict[str, dict], path: Path = DEFAULT_FILE) -> None:
    Path(path).write_text(json.dumps(
        {"note": "release dates of the benchmarked models; refresh with `omega model-releases`",
         "models": dict(sorted(models.items()))}, indent=1) + "\n", encoding="utf-8", newline="\n")


def released(models: dict[str, dict], model: str) -> str | None:
    return (models.get(model) or {}).get("released")


def params_b(text: str | None) -> float | None:
    """Billions of parameters from Ollama's "25.2B" or a name like "nemotron-3-super-120b"."""
    if not text:
        return None
    m = re.fullmatch(r"\s*([\d.]+)\s*([BM])\s*", text, re.I)
    if m:
        return float(m.group(1)) / (1000 if m.group(2).upper() == "M" else 1)
    m = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)b(?![a-z])", text.lower())
    return float(m.group(1)) if m else None


def ollama_params(base_url: str, model: str) -> float | None:
    """Total parameters of an installed Ollama model, in billions."""
    import urllib.request
    req = urllib.request.Request(f"{base_url}/api/show", data=json.dumps({"model": model}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return params_b((json.loads(r.read()).get("details") or {}).get("parameter_size"))


_CACHE: dict[str, object] = {}


def _get_json(url: str, tries: int = 4):
    """GET a JSON document, once per process; waits and retries when the service
    limits the rate (HTTP 429)."""
    import time
    import urllib.error
    if url in _CACHE:
        return _CACHE[url]
    for attempt in range(tries):
        try:
            with urlopen(url, timeout=30) as r:
                _CACHE[url] = json.loads(r.read())
                return _CACHE[url]
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == tries - 1:
                raise
            wait = float(e.headers.get("Retry-After") or 0) or 15.0 * (attempt + 1)
            time.sleep(min(wait, 120.0))


# ------------------------------------------------------------ finding the repository

OLLAMA_SITE = "https://ollama.com"
#: a found repository's parameter count may differ this much from the model's
PARAMS_TOL = 0.15
_QUANTIZED = re.compile(r"gguf|awq|gptq|mlx|exl2|int4|int8|fp8|bnb|-4bit|-8bit", re.I)


def hf_info(repo: str) -> dict:
    return _get_json(f"{HF_API}/{repo}")


def hf_params_b(info: dict) -> float | None:
    total = (info.get("safetensors") or {}).get("total")
    return round(total / 1e9, 1) if total else None


def quantized_from(info: dict) -> str | None:
    """The repository a quantized copy was made from (Hugging Face's
    ``base_model:quantized:ORG/NAME`` tag)."""
    for t in info.get("tags") or []:
        if t.startswith("base_model:quantized:"):
            return t.split(":", 2)[2]
    return None


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _core(name: str) -> str:
    """A repository or model name without GGUF marker and quantisation suffix."""
    name = re.sub(r"[-_.]gguf$", "", name.split("/")[-1], flags=re.I)
    name = re.sub(r"[-_.](i?q\d[a-z0-9_]*|f16|bf16|fp16|mlx.*|\d+bit)$", "", name, flags=re.I)
    return re.sub(r"[-_.]gguf$", "", name, flags=re.I)


def _same_name(repo: str, name: str) -> bool:
    """Whether a repository carries the model's name (so a quantized copy is followed
    to its original, not to the model it was built from)."""
    return bool(_norm(_core(name))) and _norm(_core(name)) in _norm(repo.split("/")[-1])


def original(repo: str, depth: int = 3) -> str:
    """Follow a quantized copy (GGUF, MLX ...) back to the original repository, as long
    as that carries the same name; an official GGUF repository without such a link
    leads to the same name without "-GGUF" in its organisation, if that exists."""
    name = _core(repo)
    for _ in range(depth):
        try:
            src = quantized_from(hf_info(repo))
        except (OSError, ValueError):
            return repo
        if not src or src == repo or not _same_name(src, name):
            break
        repo = src
    if re.search(r"gguf", repo.split("/")[-1], re.I):
        plain = re.sub(r"[-_.]gguf$", "", repo, flags=re.I)
        if plain != repo:
            try:
                hf_info(plain)
                return plain
            except (OSError, ValueError):
                pass
    return repo


def _exists(repo: str) -> bool:
    try:
        hf_info(repo)
        return True
    except (OSError, ValueError):
        return False


def _base_name(model: str) -> str:
    """"hf.co/org/Name-GGUF:Q4_K_M" -> "Name"; "user/phi4:14b" -> "phi4"."""
    return _core(model.removeprefix("hf.co/").split(":")[0])


def _params_gap(found: float | None, want: float | None) -> float | None:
    """Relative difference of two parameter counts (None: one is unknown)."""
    if not found or not want:
        return None
    return abs(found - want) / want


def ollama_page_repos(model: str) -> list[str]:
    """Hugging Face repositories linked on the model's ollama.com page (library models
    and ``user/model``), in the order they appear."""
    name = model.split(":")[0]
    path = name if "/" in name else f"library/{name}"
    with urlopen(f"{OLLAMA_SITE}/{path}", timeout=30) as r:
        html = r.read().decode("utf-8", errors="replace")
    out = []
    for m in re.finditer(r"huggingface\.co/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", html):
        repo = m.group(1).rstrip(".")
        if repo not in out and not _QUANTIZED.search(repo) and not repo.startswith(
                ("datasets/", "spaces/", "docs/", "blog/", "papers/", "collections/",
                 "organizations/", "models/", "settings/")):
            out.append(repo)
    return out


def hf_search(model: str) -> list[str]:
    """Repositories a Hugging Face search for the model's name finds (the most
    downloaded first), with and without the size from the tag."""
    base = _base_name(model)
    tag = model.split(":")[1] if ":" in model and not model.startswith("hf.co/") else ""
    hyphen = re.sub(r"(?<=[a-z])(?=\d)", "-", base, flags=re.I)   # phi4 -> phi-4
    size = re.match(r"(e?\d+(?:\.\d+)?b)", tag, re.I)
    queries = [hyphen, base] + ([f"{hyphen}-{size.group(1)}", f"{base}-{size.group(1)}"]
                                if size else [])
    out = []
    for q in dict.fromkeys(queries):
        url = f"{HF_API}?search={urllib.parse.quote(q)}&sort=downloads&direction=-1&limit=20"
        for m in _get_json(url):
            if m["id"] not in out:
                out.append(m["id"])
    return out


def _pick(candidates: list[str], name: str, params: float | None) -> str | None:
    """The original among search hits: quantized copies are followed to their source;
    a repository must carry the model's name and, where both are known, its parameter
    count (within ``PARAMS_TOL``). Of those left, the oldest: derivatives come later."""
    seen: dict[str, dict] = {}
    for repo in candidates:
        try:
            src = original(repo)
            if not _same_name(src, name) or src in seen:
                continue
            seen[src] = hf_info(src)
        except (OSError, ValueError):
            continue
    fits = []
    for repo, info in seen.items():
        gap = _params_gap(hf_params_b(info), params)
        if gap is None or gap <= PARAMS_TOL:
            fits.append((gap is None, bool(_QUANTIZED.search(repo)),
                         info.get("createdAt") or "9999", repo))
    # a checked size beats an unknown one, a full-precision repository a quantized one
    return min(fits)[3] if fits else None


def find_repo(model: str, params: float | None, log=print) -> tuple[str, str] | None:
    """(repository, how it was found) of a local model's original Hugging Face
    repository, or None: for ``hf.co/`` models the repository itself, followed back
    from a quantized copy; else the one the model's ollama.com page links (several:
    the one whose parameter count fits best), else a Hugging Face search."""
    if model.startswith("hf.co/"):
        repo = "/".join(model.removeprefix("hf.co/").split(":")[0].split("/")[:2])
        src = original(repo)
        return src, ("source of the quantized copy" if src != repo else "hf.co name")
    try:
        page = ollama_page_repos(model)
    except (OSError, ValueError):
        page = []  # not an ollama.com model (e.g. imported from a file)
    page = [r for r in page if _exists(r)]
    if len(page) == 1:
        return original(page[0]), "ollama.com page"
    if page:
        scored = []
        for repo in page:
            try:
                gap = _params_gap(hf_params_b(hf_info(repo)), params)
            except (OSError, ValueError):
                continue
            if gap is not None and gap <= PARAMS_TOL:
                scored.append((gap, repo))
        if scored:
            return original(min(scored)[1]), "ollama.com page"
    try:
        repo = _pick(hf_search(model), _base_name(model), params)
    except (OSError, ValueError) as e:
        log(f"  {model}: Hugging Face search not available ({e})")
        return None
    return (repo, "Hugging Face search") if repo else None


def hf_created(repo: str) -> str | None:
    """The creation date of a Hugging Face model repository."""
    created = _get_json(f"{HF_API}/{repo}").get("createdAt")
    return created[:10] if created else None


def openrouter_created() -> dict[str, str]:
    """{model id: release date} for every model OpenRouter lists."""
    return {m["id"]: dt.datetime.fromtimestamp(m["created"], dt.timezone.utc).date().isoformat()
            for m in _get_json(f"{OPENROUTER_URL}/models")["data"] if m.get("created")}


def refresh(models: dict[str, dict], cloud_models: list[str], log=print,
            ollama_url: str | None = "http://localhost:11434",
            local: dict[str, float | None] | None = None,
            only_missing: bool = False) -> dict[str, dict]:
    """Fill in release dates: from Hugging Face for entries with a ``repo``, from
    OpenRouter for the given cloud models. Entries that cannot be resolved keep
    their earlier date. Parameter counts (``params_b``) come from the results
    (``local``: {model: billions}), else from Ollama for local models and from the
    name for cloud models. A local model without a repository gets one from
    ``find_repo``. ``only_missing``: look up only models without a date."""
    out = {k: dict(v) for k, v in models.items()}
    for name, params in (local or {}).items():
        entry = out.setdefault(name, {})
        if params and not entry.get("params_b"):
            entry["params_b"] = params
        if entry.get("repo") or entry.get("released"):
            continue
        found = find_repo(name, params, log=log)
        if found:
            entry["repo"], entry["found_by"] = found
            log(f"  {name}: {found[0]} ({found[1]})")
        else:
            log(f"  {name}: no Hugging Face repository found; name one in the file")
    for name, entry in out.items():
        if entry.get("repo") and ollama_url and not entry.get("params_b"):
            try:
                size = ollama_params(ollama_url, name)
            except (OSError, ValueError):
                size = None
            if size:
                entry["params_b"] = size
    for name, entry in out.items():
        if not entry.get("repo") or (only_missing and entry.get("released")):
            continue
        try:
            date = hf_created(entry["repo"])
        except (OSError, ValueError) as e:
            log(f"  {name}: {entry['repo']} not resolved ({e})")
            continue
        if date:
            entry.update(released=date, source="huggingface")
    if only_missing:
        cloud_models = [m for m in cloud_models if not (out.get(m) or {}).get("released")]
    if cloud_models:
        try:
            created = openrouter_created()
        except (OSError, ValueError) as e:
            log(f"  OpenRouter model list not available ({e})")
            created = {}
        for name in cloud_models:
            if name in created:
                out.setdefault(name, {}).update(released=created[name], source="openrouter")
                size = params_b(name)
                if size and "params_b" not in out[name]:
                    out[name]["params_b"] = size
            elif name not in out:
                log(f"  {name}: not listed by OpenRouter")
    return out
