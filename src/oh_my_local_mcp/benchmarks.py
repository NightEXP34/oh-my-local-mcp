"""TinyLeague JSON benchmark fetcher, local disk cache, and model calibration matcher."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import httpx

from .config import Settings

CACHE_TTL_SECONDS = 24 * 60 * 60

_QUANT_RE = re.compile(
    r"(?i)(?:^|[-_.:/])(iq\d+_[a-z0-9]+|q\d+_[a-z0-9_]+|fp16|bf16|fp8|fp4|int8|int4|nvfp4|mxfp4|awq|gptq|gguf|mlx|exl2)(?=$|[-_.:/])"
)
_NOISE_TOKENS = frozenset(
    {
        "gguf",
        "basalt",
        "unsloth",
        "bartowski",
        "lmstudio",
        "mlx",
        "community",
        "latest",
        "instruct",
        "it",
        "chat",
        "hf",
    }
)
_PARAM_TOKEN_RE = re.compile(r"^(?:a)?\d+(?:\.\d+)?b$")


def extract_quantization(raw_model_id: str) -> str | None:
    """Detect common quantization suffixes (e.g. IQ4_XS, Q4_K_M, FP8, AWQ)."""
    matches = _QUANT_RE.findall(raw_model_id)
    for m in matches:
        upper = m.upper()
        if upper != "GGUF":
            return upper
    return None


def _tokenize_model_name(name: str) -> list[str]:
    """Normalize a model name into comparable lowercase tokens with quant/noise stripped."""
    cleaned = name.lower()
    cleaned = re.sub(r"\.(gguf|basalt|safetensors|bin)$", "", cleaned)
    cleaned = _QUANT_RE.sub(" ", cleaned)
    raw_tokens = re.split(r"[^a-z0-9.]+", cleaned)
    tokens: list[str] = []
    for tok in raw_tokens:
        tok = tok.strip(".")
        if not tok or tok in _NOISE_TOKENS:
            continue
        tokens.append(tok)
    return tokens


def _match_score(query_tokens: list[str], candidate: dict[str, Any]) -> float:
    """Compute a conservative similarity score between a local model query and a TinyLeague entry."""
    if not query_tokens:
        return 0.0
    cand_id = str(candidate.get("model_id") or "")
    cand_name = str(candidate.get("display_name") or "")
    cand_tokens = set(_tokenize_model_name(cand_name)) | set(_tokenize_model_name(cand_id.split("/")[-1]))
    if not cand_tokens:
        return 0.0

    q_set = set(query_tokens)
    overlap = q_set & cand_tokens
    if not overlap:
        return 0.0

    # Parameter size tokens (e.g. '27b', '35b', 'a3b') must align strongly to avoid matching wrong sizes.
    q_params = {t for t in q_set if _PARAM_TOKEN_RE.match(t)}
    c_params = {t for t in cand_tokens if _PARAM_TOKEN_RE.match(t)}
    if q_params and c_params and not (q_params & c_params):
        return 0.0

    # Family/prefix token (first non-param token) should match or share prefix.
    q_family = next((t for t in query_tokens if not _PARAM_TOKEN_RE.match(t)), "")
    c_family_tokens = [t for t in cand_tokens if not _PARAM_TOKEN_RE.match(t)]
    family_match = any(
        q_family == ct or (len(q_family) >= 4 and (q_family in ct or ct in q_family))
        for ct in c_family_tokens
    )
    if q_family and not family_match:
        return 0.0

    precision = len(overlap) / len(cand_tokens)
    recall = len(overlap) / len(q_set)
    f1 = (2 * precision * recall) / (precision + recall)
    param_bonus = 0.15 if (q_params and q_params == c_params) else 0.0
    return min(1.0, f1 + param_bonus)


def _derive_calibration(model_entry: dict[str, Any], scores: list[dict[str, Any]], quant: str | None) -> dict[str, Any]:
    """Derive practical prompting and reasoning calibration from model size and benchmark scores."""
    param_b = float(model_entry.get("param_count_b") or 0.0)
    active_b = float(model_entry.get("active_params_b") or param_b)

    coding_keywords = ("swe", "code", "terminal", "repo", "aider", "humaneval", "mbpp")
    agentic_keywords = ("agent", "terminal", "tool", "cowork", "bfcl", "tau")
    coding_vals: list[float] = []
    agentic_vals: list[float] = []
    for item in scores:
        bench = str(item.get("benchmark") or "").lower()
        val = item.get("score")
        if not isinstance(val, (int, float)):
            continue
        if any(k in bench for k in coding_keywords):
            coding_vals.append(float(val))
        if any(k in bench for k in agentic_keywords):
            agentic_vals.append(float(val))

    avg_coding = round(sum(coding_vals) / len(coding_vals), 1) if coding_vals else None
    avg_agentic = round(sum(agentic_vals) / len(agentic_vals), 1) if agentic_vals else None

    is_small = 0.0 < param_b < 12.0
    strong_scores = (avg_coding is not None and avg_coding >= 55.0) or (
        avg_agentic is not None and avg_agentic >= 50.0
    )

    if is_small and not strong_scores:
        prompt_style = "detailed_once"
        prompt_guidance = (
            "Model is under 12B parameters. Over-explain the task once upfront (exact file paths, "
            "function signatures, edge cases, and verify_command) to avoid multi-turn retries, "
            "unless your MODELS.md explicitly notes 'this little model is capable'."
        )
        default_effort = "medium"
    elif strong_scores or param_b >= 20.0:
        prompt_style = "concise"
        prompt_guidance = (
            "Capable model. Keep task prompts concise (goal, target paths, verify_command) to save "
            "orchestrator tokens. Avoid over-explaining routine edits."
        )
        default_effort = "low" if active_b >= 10.0 else "medium"
    else:
        prompt_style = "balanced"
        prompt_guidance = (
            "Mid-tier local model. Provide clear scope, relevant file paths, and a verify_command; "
            "expand step-by-step instructions only for complex refactors."
        )
        default_effort = "medium"

    if quant and any(k in quant for k in ("IQ2", "IQ3", "Q2", "Q3")):
        prompt_guidance += f" Note: aggressive quantization ({quant}) may reduce accuracy below base scores."

    return {
        "prompt_style": prompt_style,
        "suggested_default_reasoning_effort": default_effort,
        "avg_coding_score": avg_coding,
        "avg_agentic_score": avg_agentic,
        "guidance": prompt_guidance,
    }


class TinyLeagueClient:
    """Fetches and caches TinyLeague's GitHub JSON datasets (models.json and scores.json)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.cache_dir = Path(settings.cache_dir).expanduser()

    async def _load_json(self, filename: str, *, refresh: bool = False) -> tuple[dict[str, Any], str]:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self.cache_dir / f"tinyleague_{filename}"

        if not refresh and cache_path.is_file():
            age = time.time() - cache_path.stat().st_mtime
            if age < CACHE_TTL_SECONDS:
                return json.loads(cache_path.read_text(encoding="utf-8")), "cache"

        url = f"{self.settings.benchmark_base_url}/{filename}"
        try:
            async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                data = resp.json()
            cache_path.write_text(json.dumps(data), encoding="utf-8")
            return data, "remote"
        except Exception as exc:
            if cache_path.is_file():
                return json.loads(cache_path.read_text(encoding="utf-8")), f"stale_cache ({exc})"
            raise RuntimeError(f"Failed to fetch {url}: {exc}") from exc

    async def lookup(self, model_query: str, *, refresh: bool = False) -> dict[str, Any]:
        models_doc, models_src = await self._load_json("models.json", refresh=refresh)
        scores_doc, scores_src = await self._load_json("scores.json", refresh=refresh)

        models_list = models_doc.get("models") or []
        scores_by_id = {
            str(entry.get("model_id")): entry.get("scores") or []
            for entry in (scores_doc.get("models") or [])
            if entry.get("model_id")
        }

        quant = extract_quantization(model_query)
        q_tokens = _tokenize_model_name(model_query)

        scored: list[tuple[float, dict[str, Any]]] = []
        for entry in models_list:
            s = _match_score(q_tokens, entry)
            if s > 0.0:
                scored.append((s, entry))
        scored.sort(key=lambda pair: pair[0], reverse=True)

        attribution = {
            "source": "tinyleague.org (by nunodonato)",
            "repository": "https://github.com/nunodonato/tinyleague",
            "data_license": "CC BY 4.0",
            "code_license": "MIT",
            "note": "TinyLeague tracks official base weights (not quants). Name and logo are unlicensed.",
        }

        if not scored or scored[0][0] < 0.65:
            suggestions = [
                {
                    "model_id": e.get("model_id"),
                    "display_name": e.get("display_name"),
                    "param_count_b": e.get("param_count_b"),
                    "similarity": round(sc, 2),
                }
                for sc, e in scored[:5]
            ]
            return {
                "matched": False,
                "query": model_query,
                "detected_quantization": quant,
                "data_source": {"models": models_src, "scores": scores_src},
                "closest_candidates": suggestions,
                "fallback_options": [
                    "Option A (evaluate as you go): start working on the real project and log observed strengths/weaknesses in MODELS.md.",
                    "Option B (manual probe): run a short capability probe via local_agent_run/local_llm_chat first (recommended for frontier orchestrators).",
                ],
                "attribution": attribution,
            }

        best_score, best_entry = scored[0]
        model_id = str(best_entry.get("model_id"))
        raw_scores = scores_by_id.get(model_id, [])

        # Compact benchmark list (top relevant entries, avoiding bloated raw metadata)
        compact_scores = [
            {
                "benchmark": s.get("benchmark"),
                "subtask": s.get("subtask"),
                "score": s.get("score"),
                "metric": s.get("metric"),
            }
            for s in raw_scores
        ]

        kv = best_entry.get("kv_cache") or {}
        arch = best_entry.get("architecture") or {}
        calibration = _derive_calibration(best_entry, raw_scores, quant)

        return {
            "matched": True,
            "confidence": round(best_score, 2),
            "query": model_query,
            "detected_quantization": quant,
            "base_model": {
                "model_id": model_id,
                "display_name": best_entry.get("display_name"),
                "org": best_entry.get("org"),
                "family": best_entry.get("family"),
                "param_count_b": best_entry.get("param_count_b"),
                "active_params_b": best_entry.get("active_params_b"),
                "architecture_type": arch.get("type"),
                "modalities": arch.get("modalities"),
                "supports_vision": best_entry.get("supports_vision"),
                "native_ctx": kv.get("native_ctx"),
                "ref_ctx": kv.get("ref_ctx"),
                "release_date": best_entry.get("official_release_date"),
                "hf_url": best_entry.get("hf_url"),
                "notes": best_entry.get("notes"),
            },
            "benchmarks": compact_scores,
            "calibration": calibration,
            "data_source": {
                "models": models_src,
                "scores": scores_src,
                "generated_at": scores_doc.get("generated_at"),
            },
            "attribution": attribution,
        }
