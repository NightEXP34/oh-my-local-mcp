"""Configuration loader for oh-my-local-mcp."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


DEFAULT_TINYLEAGUE_BASE_URL = "https://raw.githubusercontent.com/nunodonato/tinyleague/main/data"


@dataclass(frozen=True)
class Settings:
    base_url: str
    model: str | None
    api_key: str | None
    timeout_seconds: float
    default_reasoning_effort: str
    default_max_turns: int
    default_command_timeout: int
    max_file_bytes: int
    max_tool_output_chars: int
    max_output_chars: int
    max_reasoning_chars: int
    benchmark_base_url: str
    cache_dir: str
    skill_dirs: tuple[str, ...] = ()
    default_max_wall_seconds: int = 145
    default_max_diff_lines: int = 200

    @classmethod
    def from_env(cls) -> "Settings":
        base_url = os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
        model = os.getenv("LOCAL_LLM_MODEL", "").strip() or None
        api_key = os.getenv("LOCAL_LLM_API_KEY", "").strip() or None
        benchmark_base_url = os.getenv("LOCAL_LLM_BENCHMARK_BASE_URL", DEFAULT_TINYLEAGUE_BASE_URL).rstrip("/")
        default_cache = str(Path.home() / ".cache" / "oh-my-local-mcp")
        cache_dir = os.getenv("LOCAL_LLM_CACHE_DIR", default_cache).strip() or default_cache
        raw_skill_dirs = os.getenv("LOCAL_LLM_SKILL_DIRS", "").strip()
        skill_dirs = tuple(p.strip() for p in raw_skill_dirs.split(os.pathsep) if p.strip()) if raw_skill_dirs else ()
        return cls(
            base_url=base_url,
            model=model,
            api_key=api_key,
            timeout_seconds=_env_float("LOCAL_LLM_TIMEOUT", 300.0),
            default_reasoning_effort=os.getenv("LOCAL_LLM_REASONING_EFFORT", "medium").strip() or "medium",
            default_max_turns=_env_int("LOCAL_LLM_MAX_TURNS", 14),
            default_command_timeout=_env_int("LOCAL_LLM_CMD_TIMEOUT", 45),
            max_file_bytes=_env_int("LOCAL_LLM_MAX_FILE_BYTES", 512_000),
            max_tool_output_chars=_env_int("LOCAL_LLM_MAX_TOOL_OUTPUT_CHARS", 12_000),
            max_output_chars=_env_int("LOCAL_LLM_MAX_OUTPUT_CHARS", 32_000),
            max_reasoning_chars=_env_int("LOCAL_LLM_MAX_REASONING_CHARS", 24_000),
            benchmark_base_url=benchmark_base_url,
            cache_dir=cache_dir,
            skill_dirs=skill_dirs,
            default_max_wall_seconds=_env_int("LOCAL_LLM_MAX_WALL_SECONDS", 145),
            default_max_diff_lines=_env_int("LOCAL_LLM_MAX_DIFF_LINES", 200),
        )
