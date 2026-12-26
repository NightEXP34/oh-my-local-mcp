"""MCP server exposing oh-my-local-mcp tools to Antigravity CLI and other MCP orchestrators."""

from __future__ import annotations

import asyncio
import json
import time
from collections import OrderedDict
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer

from .benchmarks import TinyLeagueClient
from .client import (
    LocalLLMClient,
    LocalLLMError,
    encode_image_data_uri,
    read_context_files,
)
from .config import Settings
from .harness import AgenticHarness
from .skills import discover_available_skills, load_skills_prompt
from .staging import StagedRunManager

ReasoningEffort = Literal["none", "low", "medium", "high", "xhigh", "max"]
WriteMode = Literal["staged", "direct", "readonly"]
DiffMode = Literal["auto", "stat", "full", "none"]

mcp = MCPServer(
    "oh-my-local-mcp",
    instructions=(
        "Local LLM agentic coding harness (ohmypi-style) over MCP. "
        "Use `local_llm_status` to inspect the active local model, `local_llm_benchmark` to fetch "
        "baseline capability scores and prompting calibration from TinyLeague JSON (CC BY 4.0), "
        "`local_agent_run` to delegate coding/refactoring/tests inside an isolated sandboxed IDE "
        "with a Verification Gate, and `local_llm_chat` for fast analysis, disk `file_paths`, "
        "vision `image_paths`, or multi-turn `session_id` conversations. "
        "Zero-Double-Write: worker file changes are staged, never rewritten by you. "
        "Apply them with `local_agent_apply(run_id)` (or pass `write_mode='direct'` to "
        "`local_agent_run` for automatic application after the Verification Gate passes), "
        "and drop them with `local_agent_discard(run_id)` instead of rewriting worker-produced files."
    ),
)

_settings = Settings.from_env()
_client = LocalLLMClient(_settings)
_staging = StagedRunManager()
_harness = AgenticHarness(_client, staging_manager=_staging)
_benchmarks = TinyLeagueClient(_settings)
MAX_SESSIONS = 24
MAX_SESSION_MESSAGES = 40
_sessions: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()


def _touch_session(session_id: str) -> list[dict[str, Any]]:
    """Return the session history, moving it to the most-recently-used position."""
    history = _sessions.pop(session_id, None)
    if history is None:
        history = []
    _sessions[session_id] = history
    return history


def _trim_session(history: list[dict[str, Any]]) -> None:
    """Trim older non-system messages when a session exceeds MAX_SESSION_MESSAGES."""
    if len(history) <= MAX_SESSION_MESSAGES:
        return
    has_system = bool(history) and history[0].get("role") == "system"
    head = 1 if has_system else 0
    body = history[head:]
    keep = body[-(MAX_SESSION_MESSAGES - head):]
    history[:] = history[:head] + keep


def _refresh_runtime() -> tuple[Settings, LocalLLMClient, AgenticHarness, TinyLeagueClient]:
    """Allow runtime env reconfiguration (useful in tests)."""
    global _settings, _client, _harness, _benchmarks
    current = Settings.from_env()
    if current != _settings:
        _settings = current
        _client = LocalLLMClient(_settings)
        _harness = AgenticHarness(_client, staging_manager=_staging)
        _benchmarks = TinyLeagueClient(_settings)
    return _settings, _client, _harness, _benchmarks


@mcp.tool()
async def local_llm_status() -> str:
    """Check health, loaded model, context length, vision support, reasoning efforts, and active sessions."""
    settings, client, _, _ = _refresh_runtime()
    health_res, models_res = await asyncio.gather(
        client.health(), client.list_models(), return_exceptions=True
    )
    if isinstance(health_res, BaseException):
        raise health_res
    health = health_res
    models_error: str | None = None
    models: list[dict[str, Any]] = []
    if isinstance(models_res, LocalLLMError):
        models_error = str(models_res)
    elif isinstance(models_res, BaseException):
        raise models_res
    else:
        models = models_res

    payload: dict[str, Any] = {
        "base_url": settings.base_url,
        "configured_model": settings.model,
        "health": health,
        "models": models,
        "available_skills": sorted(discover_available_skills(settings=settings).keys()),
        "active_sessions": {sid: len(msgs) for sid, msgs in _sessions.items()},
        "staged_runs": _staging.list_staged(),
    }
    if models_error:
        payload["models_error"] = models_error
    return json.dumps(payload, indent=2, ensure_ascii=False)


@mcp.tool()
async def local_llm_benchmark(
    model_query: str | None = None,
    refresh: bool = False,
) -> str:
    """
    Look up baseline benchmarks and prompting calibration for a local model from TinyLeague's GitHub JSON.

    Automatically detects the active model from the local LLM server when `model_query` is omitted,
    normalizes quantization tags (e.g. IQ4_XS, Q4_K_M, GGUF) to match official base weights, caches
    the dataset locally for 24h, and returns CC BY 4.0 attribution plus delegation calibration hints.
    """
    _, client, _, benchmarks = _refresh_runtime()
    query = (model_query or "").strip()
    if not query:
        try:
            query = await client.resolve_model()
        except LocalLLMError as exc:
            return json.dumps(
                {
                    "matched": False,
                    "error": f"Could not auto-detect active model from local server: {exc}",
                    "hint": "Start the local LLM server or pass `model_query` explicitly.",
                },
                indent=2,
            )
    try:
        result = await benchmarks.lookup(query, refresh=refresh)
        return json.dumps(result, indent=2, ensure_ascii=False)
    except Exception as exc:
        return json.dumps(
            {
                "matched": False,
                "query": query,
                "error": str(exc),
                "fallback_options": [
                    "Option A (evaluate as you go): start working on the real project and record strengths/weaknesses in MODELS.md.",
                    "Option B (manual probe): run a short capability check via local_agent_run/local_llm_chat first.",
                ],
            },
            indent=2,
            ensure_ascii=False,
        )


@mcp.tool()
async def local_agent_run(
    task: str,
    workspace_path: str | None = None,
    include_paths: list[str] | None = None,
    verify_command: str | None = None,
    max_turns: int = 14,
    reasoning_effort: ReasoningEffort = "medium",
    temperature: float = 0.2,
    max_tokens: int = 4096,
    model: str | None = None,
    include_full_files: bool = False,
    keep_sandbox: bool = False,
    skills: list[str] | None = None,
    write_mode: WriteMode = "staged",
    diff_mode: DiffMode = "auto",
    max_diff_lines: int | None = None,
    max_wall_seconds: int | None = None,
) -> str:
    """
    Run the local LLM as an autonomous coding worker inside an isolated sandboxed IDE.

    The local LLM inspects files, writes/edits code, runs shell commands/tests in the sandbox,
    iteratively fixes errors, and returns a clean unified diff plus verification output.
    The original `workspace_path` is NEVER modified directly.

    Args:
        task: Detailed engineering task (what to build, fix, refactor, or test).
        workspace_path: Optional path to a project directory or file to copy into the sandbox.
        include_paths: Optional relative paths inside workspace_path to stage (faster for huge repos).
        verify_command: Optional shell command (e.g. 'pytest -q', 'npm test', 'python3 -m py_compile app.py')
            executed as a mandatory Verification Gate before the worker is allowed to finish.
        max_turns: Maximum agentic tool-calling turns (default 14).
        reasoning_effort: Reasoning depth ('none', 'low', 'medium', 'high', 'xhigh', 'max').
        temperature: Sampling temperature (default 0.2).
        max_tokens: Max tokens per turn (default 4096).
        model: Optional model ID override (auto-detected from /v1/models if omitted).
        include_full_files: If true, include full contents of created/modified files in the report.
        keep_sandbox: If true, preserve the temporary sandbox folder on disk and return its path.
        skills: Optional list of skill names (e.g. ['no-ai-slop']) or SKILL.md paths. The MCP server
            reads them directly from disk and injects them into the worker so the orchestrator does
            not waste context re-explaining skill rules.
        write_mode: How worker file changes reach the real workspace (Zero-Double-Write):
            'staged' (default) keeps changes in a staged run applied later via `local_agent_apply(run_id)`;
            'direct' auto-applies changes into `workspace_path` when the Verification Gate passes;
            'readonly' discards all changes and only returns the diff/report.
    """
    _, _, harness, _ = _refresh_runtime()
    try:
        result = await harness.run(
            task=task,
            workspace_path=workspace_path,
            include_paths=include_paths,
            verify_command=verify_command,
            max_turns=max_turns,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            max_tokens=max_tokens,
            model=model,
            keep_sandbox=keep_sandbox,
            include_full_files=include_full_files,
            skills=skills,
            write_mode=write_mode,
            diff_mode=diff_mode,
            max_diff_lines=max_diff_lines,
            max_wall_seconds=max_wall_seconds,
        )
        return result.to_markdown()
    except Exception as exc:
        return f"## Local Agent Harness Error\n\nFailed to execute local agent task: {exc}"


@mcp.tool()
async def local_agent_apply(
    run_id: str,
    target_path: str | None = None,
    force: bool = False,
) -> str:
    """
    Apply a staged `local_agent_run` result into the real workspace (Zero-Double-Write).

    Copies created/modified files from the staged sandbox into the workspace, removes deleted
    files, and cleans up the temp sandbox. Refuses to overwrite files that changed externally
    since the sandbox baseline unless `force=True`.

    Args:
        run_id: Staged run ID returned by `local_agent_run` (e.g. 'run_ab12cd34').
        target_path: Optional destination directory (defaults to the run's original workspace_path).
        force: If true, skip conflict detection and overwrite externally modified files.
    """
    res = _staging.apply(run_id, target_path=target_path, force=force)
    payload = {
        "run_id": res.run_id,
        "ok": res.ok,
        "target_path": str(res.target_path),
        "applied_created": res.applied_created,
        "applied_modified": res.applied_modified,
        "applied_deleted": res.applied_deleted,
        "conflicts": res.conflicts,
        "message": res.message,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


@mcp.tool()
async def local_agent_discard(run_id: str | None = None) -> str:
    """
    Discard staged `local_agent_run` result(s) and delete their temp sandbox directories.

    Args:
        run_id: Staged run ID to discard. If omitted, discards ALL staged runs.
    """
    return _staging.discard(run_id)


@mcp.tool()
async def local_llm_chat(
    prompt: str,
    system_prompt: str | None = None,
    file_paths: list[str] | None = None,
    image_paths: list[str] | None = None,
    reasoning_effort: ReasoningEffort = "medium",
    temperature: float = 0.2,
    max_tokens: int = 4096,
    json_mode: bool = False,
    session_id: str | None = None,
    model: str | None = None,
    skills: list[str] | None = None,
) -> str:
    """
    Direct chat delegation to the local LLM without spawning a sandboxed IDE.

    Supports reading local files directly from disk (`file_paths`) into the local model's context
    window to save orchestrator tokens, loading local skills directly from disk (`skills`),
    local image analysis (`image_paths`) for vision-enabled backends, and stateful multi-turn
    KV-cache reuse (`session_id`).
    """
    settings, client, _, _ = _refresh_runtime()
    start = time.monotonic()

    skills_block, skills_loaded, skills_missing = load_skills_prompt(skills, settings=settings)
    effective_system = system_prompt or ""
    if skills_block:
        effective_system = f"{effective_system}\n\n{skills_block}".strip()

    prompt_text = prompt
    if file_paths:
        files_block = read_context_files(file_paths, settings.max_file_bytes)
        prompt_text = f"{prompt}\n\n## Attached Local Files\n\n{files_block}"

    if image_paths:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        for img in image_paths:
            try:
                uri = encode_image_data_uri(img)
                content.append({"type": "image_url", "image_url": {"url": uri}})
            except Exception as exc:
                content.append({"type": "text", "text": f"[Image load error for {img}: {exc}]"})
        user_message: dict[str, Any] = {"role": "user", "content": content}
    else:
        user_message = {"role": "user", "content": prompt_text}

    if session_id:
        if session_id in _sessions:
            history = _touch_session(session_id)
        else:
            history = []
            if effective_system:
                history.append({"role": "system", "content": effective_system})
            _sessions[session_id] = history
            while len(_sessions) > MAX_SESSIONS:
                _sessions.popitem(last=False)
        messages = list(history) + [user_message]
    else:
        messages = []
        if effective_system:
            messages.append({"role": "system", "content": effective_system})
        messages.append(user_message)

    try:
        resolved_model = await client.resolve_model(model)
        response = await client.chat_completion(
            messages=messages,
            model=resolved_model,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
    except LocalLLMError as exc:
        return f"Local LLM error: {exc}"

    elapsed = time.monotonic() - start
    choice = response["choices"][0]
    assistant_content = (choice.get("message") or {}).get("content") or ""
    usage = response.get("usage") or {}
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    completion_toks = int(usage.get("completion_tokens") or 0)
    tok_per_s = (completion_toks / elapsed) if elapsed > 0 and completion_toks > 0 else 0.0

    if session_id:
        hist = _touch_session(session_id)
        hist.append(user_message)
        hist.append({"role": "assistant", "content": assistant_content})
        _trim_session(hist)
        while len(_sessions) > MAX_SESSIONS:
            _sessions.popitem(last=False)

    meta_parts = [
        f"model={resolved_model}",
        f"prompt_tokens={prompt_toks}",
        f"completion_tokens={completion_toks}",
        f"elapsed={elapsed:.2f}s",
    ]
    if tok_per_s > 0:
        meta_parts.append(f"speed={tok_per_s:.1f} tok/s")
    if session_id:
        meta_parts.append(f"session_id={session_id}")
    if skills_loaded:
        meta_parts.append(f"skills={','.join(skills_loaded)}")
    if skills_missing:
        meta_parts.append(f"missing_skills={','.join(skills_missing)}")

    guard_info = response.get("_oh_my_local_guard")
    guard_notice = ""
    if guard_info:
        guard_notice = f"\n\n[Guard triggered: {guard_info['kind']} - {guard_info['detail']}]"

    return f"{assistant_content}{guard_notice}\n\n---\n_local-llm metrics: {' | '.join(meta_parts)}_"


@mcp.tool()
async def local_llm_clear_session(session_id: str | None = None) -> str:
    """Clear one in-memory `local_llm_chat` session, or clear all sessions if omitted."""
    if session_id:
        removed = _sessions.pop(session_id, None)
        if removed is None:
            return f"Session '{session_id}' did not exist."
        return f"Cleared session '{session_id}' ({len(removed)} messages)."
    count = len(_sessions)
    _sessions.clear()
    return f"Cleared all {count} local LLM session(s)."


def main() -> None:
    """Entry point for stdio MCP server."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
