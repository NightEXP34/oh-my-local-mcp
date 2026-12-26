"""Agentic coding harness loop (ohmypi-style) running a local LLM inside SandboxIDE."""

from __future__ import annotations

import asyncio
import json
import re
import tempfile
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .client import LocalLLMClient, LocalLLMError
from .sandbox import CommandResult, SandboxIDE
from .skills import load_skills_prompt
from .staging import StagedRunManager


WriteMode = Literal["staged", "direct", "readonly"]
DiffMode = Literal["auto", "stat", "full", "none"]


IDE_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and directories inside the sandbox workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative directory path (default '.')."},
                    "max_depth": {"type": "integer", "description": "Max directory depth (default 4)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from the sandbox with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path inside sandbox."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based end line inclusive (default 250)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file inside the sandbox workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path inside sandbox."},
                    "content": {"type": "string", "description": "Complete file content."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace exact text in an existing file inside the sandbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path inside sandbox."},
                    "old_text": {"type": "string", "description": "Exact existing text to replace."},
                    "new_text": {"type": "string", "description": "Replacement text."},
                    "replace_all": {"type": "boolean", "description": "Replace all matches (default false)."},
                    "edits": {
                        "type": "array",
                        "description": (
                            "Optional atomic multi-edit list. When provided, old_text/new_text are ignored. "
                            "All edits are validated in memory and applied in a single write."
                        ),
                        "items": {
                            "type": "object",
                            "properties": {
                                "old_text": {"type": "string", "description": "Exact existing text to replace."},
                                "new_text": {"type": "string", "description": "Replacement text."},
                                "replace_all": {"type": "boolean", "description": "Replace all matches (default false)."},
                            },
                            "required": ["old_text", "new_text"],
                        },
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_file",
            "description": "Delete a file inside the sandbox workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path to delete."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search for a regex pattern across files in the sandbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern to search for."},
                    "path": {"type": "string", "description": "Relative file or directory path (default '.')."},
                    "file_glob": {"type": "string", "description": "Optional filename glob filter (e.g. '*.py')."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command (tests, linters, compilers, scripts) inside the sandbox workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                    "timeout_seconds": {"type": "integer", "description": "Optional timeout in seconds."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish_task",
            "description": (
                "Call ONLY when implementation is complete and you have tested and verified your changes "
                "in the sandbox. If a verify_command is configured, it will be run automatically as a gate."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Concise summary of what was implemented or fixed."},
                    "verification_notes": {
                        "type": "string",
                        "description": "What tests/checks you ran and their outcomes.",
                    },
                },
                "required": ["summary"],
            },
        },
    },
]


HARNESS_SYSTEM_PROMPT = """You are an autonomous local software engineering worker operating inside an isolated sandboxed IDE.
An orchestrator agent has delegated a coding task to you. Your job is to produce clean, tested, error-free code before handing the result back.

Workflow:
1. Inspect only the files you need using `list_files`, `read_file`, or `grep_search`. Batch independent read or search calls in a single turn.
2. Implement the requested changes using `write_file`, `edit_file`, or `delete_file`.
3. ALWAYS verify your changes using `run_command` (run unit tests, syntax checks, or linters).
4. If any test or command fails, read the error carefully, fix the code, and re-run until it passes cleanly.
5. Do not re-read files you already inspected unless they changed, and do not overthink straightforward edits.
6. Do not leave temporary debug scripts behind unless they are proper tests requested by the task.
7. Only when everything passes, call `finish_task` with a concise summary and verification notes.

Always execute commands relative to the sandbox root ('.'). Never cd into or modify paths outside the sandbox.

Be thorough, concise, and never fabricate test results."""


_XML_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_INLINE_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL)
_MUTATING_TOOLS = frozenset({"write_file", "edit_file", "delete_file"})
_READONLY_TOOLS = frozenset({"list_files", "read_file", "grep_search"})
_RECENT_DIFF_FILES: deque[str] = deque()


@dataclass
class ParsedToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class HarnessResult:
    status: str  # verified_success | completed | max_turns_reached | error
    model: str
    summary: str
    verification_notes: str
    verify_result: CommandResult | None
    created_files: list[str]
    modified_files: list[str]
    deleted_files: list[str]
    unified_diff: str
    file_contents: dict[str, str]
    turns_used: int
    tool_calls_count: int
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    repeated_calls_caught: int
    text_loops_caught: int
    elapsed_seconds: float
    sandbox_path: str | None
    skills_loaded: list[str] = field(default_factory=list)
    skills_missing: list[str] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)
    write_mode: str = "staged"
    run_id: str | None = None
    applied_directly: bool = False
    apply_message: str = ""
    diff_mode: str = "auto"
    diff_stat: str = ""
    diff_path: str | None = None
    max_diff_lines: int = 200
    rescue_gate: bool = False

    def to_markdown(self) -> str:
        tok_per_s = (
            (self.completion_tokens / self.elapsed_seconds)
            if self.elapsed_seconds > 0 and self.completion_tokens > 0
            else 0.0
        )
        token_line = f"- **Tokens**: prompt={self.prompt_tokens}, completion={self.completion_tokens}"
        if self.reasoning_tokens > 0:
            token_line += f", reasoning={self.reasoning_tokens}"
        if tok_per_s > 0:
            token_line += f" ({tok_per_s:.1f} tok/s)"

        lines = [
            f"## Local Agent Harness Result (`{self.status}`)",
            f"- **Model**: `{self.model}`",
            f"- **Turns**: {self.turns_used} | **Tool calls**: {self.tool_calls_count} | **Elapsed**: {self.elapsed_seconds:.2f}s",
            token_line,
        ]
        if self.sandbox_path:
            lines.append(f"- **Sandbox Path (kept)**: `{self.sandbox_path}`")
        lines.append(f"- **Write Mode**: `{self.write_mode}`")
        if self.applied_directly:
            lines.append(f"- **Applied Directly**: yes ({self.apply_message})")
        elif self.run_id:
            lines.append(f"- **Staged Run ID**: `{self.run_id}`")
            lines.append(
                f"Call `local_agent_apply(run_id='{self.run_id}')` to copy these changes into the "
                "workspace without rewriting files."
            )
        if self.skills_loaded:
            lines.append(f"- **Skills Loaded (worker-side)**: {', '.join(f'`{s}`' for s in self.skills_loaded)}")
        if self.skills_missing:
            lines.append(f"- **Skills Not Found**: {', '.join(f'`{s}`' for s in self.skills_missing)}")
        if self.rescue_gate:
            lines.append("- **Rescue Verification Gate**: triggered (final-turn verification promoted this run to `verified_success`).")

        # Surface efficiency signals so the orchestrator can tune reasoning_effort / MODELS.md
        efficiency_notes: list[str] = []
        if (
            self.reasoning_tokens >= 1000
            and self.completion_tokens > 0
            and (self.reasoning_tokens / self.completion_tokens) >= 0.65
        ):
            pct = int(round(100 * self.reasoning_tokens / self.completion_tokens))
            efficiency_notes.append(
                f"High reasoning overhead ({pct}% of completion tokens). Consider lowering `reasoning_effort` for routine tasks."
            )
        if self.repeated_calls_caught > 0:
            efficiency_notes.append(
                f"Loop detector intervened {self.repeated_calls_caught} time(s) on repeated tool calls."
            )
        if self.text_loops_caught > 0:
            efficiency_notes.append(
                f"Text loop guard / output limiter intervened {self.text_loops_caught} time(s)."
            )
        if efficiency_notes:
            lines.append("- **Efficiency Notes**: " + " ".join(efficiency_notes))

        lines.append("\n### Summary")
        lines.append(self.summary or "(no summary provided)")

        if self.verification_notes:
            lines.append("\n### Worker Verification Notes")
            lines.append(self.verification_notes)

        # P0.1: diff_mode-aware report formatting.
        compact_stat_mode = self.diff_mode == "stat" or (
            self.diff_mode == "auto" and self.applied_directly and self.status == "verified_success"
        )

        # Render Verification Gate only once: concise pass output, tail 800 chars in compact_stat_mode, full 4000 otherwise.
        if self.verify_result is not None:
            gate = "PASSED" if self.verify_result.exit_code == 0 else "FAILED"
            if self.verify_result.exit_code == 0:
                lines.append(f"\n### Verification Gate (`{self.verify_result.command}` -> {gate})")
                lines.append(f"```text\n{self.verify_result.format(500)}\n```")
            elif compact_stat_mode:
                lines.append(f"\n### Verification Gate (`{self.verify_result.command}` -> {gate})")
                lines.append(f"```text\n{self.verify_result.format(800)}\n```")
            else:
                lines.append(f"\n### Verification Gate (`{self.verify_result.command}` -> {gate})")
                lines.append(f"```text\n{self.verify_result.format(4000)}\n```")

        lines.append("\n### Changed Files")
        if not (self.created_files or self.modified_files or self.deleted_files):
            lines.append("(no file changes)")
        else:
            if self.created_files:
                lines.append(f"- **Created**: {', '.join(f'`{f}`' for f in self.created_files)}")
            if self.modified_files:
                lines.append(f"- **Modified**: {', '.join(f'`{f}`' for f in self.modified_files)}")
            if self.deleted_files:
                lines.append(f"- **Deleted**: {', '.join(f'`{f}`' for f in self.deleted_files)}")

        if self.diff_mode == "none":
            # Compact header + summary + verification gate + changed files + stat only.
            if self.diff_stat:
                lines.append("\n### Diff Stat")
                lines.append(f"```text\n{self.diff_stat}\n```")
            return "\n".join(lines)

        if compact_stat_mode:
            # Compact report: no large inline unified diff, no verbose execution trace.
            if self.diff_stat:
                lines.append("\n### Diff Stat")
                lines.append(f"```text\n{self.diff_stat}\n```")
            if self.diff_path:
                lines.append(f"\nFull diff saved to: `{self.diff_path}`")
            return "\n".join(lines)

        if self.diff_stat:
            lines.append("\n### Diff Stat")
            lines.append(f"```text\n{self.diff_stat}\n```")

        if self.unified_diff:
            diff_lines = self.unified_diff.splitlines()
            if self.diff_mode == "auto" and len(diff_lines) > self.max_diff_lines:
                lines.append("\n### Unified Diff")
                lines.append(
                    f"```diff\n"
                    + "\n".join(diff_lines[: self.max_diff_lines])
                    + f"\n... [truncated: showing {self.max_diff_lines} of {len(diff_lines)} diff lines] ...\n```"
                )
                if self.diff_path:
                    lines.append(f"Full diff saved to: `{self.diff_path}`")
            else:
                lines.append("\n### Unified Diff")
                lines.append(f"```diff\n{self.unified_diff}\n```")

        if self.file_contents:
            lines.append("\n### Full File Contents")
            for rel, content in self.file_contents.items():
                lines.append(f"#### `{rel}`\n```\n{content}\n```")

        omit_trace = (
            self.diff_mode == "auto"
            and self.status == "verified_success"
            and self.repeated_calls_caught == 0
            and self.text_loops_caught == 0
        )
        if self.trace and not omit_trace:
            lines.append("\n### Execution Trace")
            for entry in self.trace:
                lines.append(f"- {entry}")

        return "\n".join(lines)


def _extract_reasoning_tokens(response: dict[str, Any], assistant_msg: dict[str, Any]) -> int:
    """Extract reasoning token count from OpenAI/Basalt/vLLM usage details if available."""
    usage = response.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    if isinstance(details, dict) and isinstance(details.get("reasoning_tokens"), int):
        return int(details["reasoning_tokens"])
    if isinstance(usage.get("reasoning_tokens"), int):
        return int(usage["reasoning_tokens"])
    # Fallback rough estimate when backend emits reasoning_content text without token breakdown
    reasoning_text = assistant_msg.get("reasoning_content") or assistant_msg.get("reasoning") or ""
    if isinstance(reasoning_text, str) and reasoning_text:
        return max(1, len(reasoning_text) // 4)
    return 0


def _extract_tool_calls(message: dict[str, Any], turn: int) -> list[ParsedToolCall]:
    """Extract tool calls from OpenAI native tool_calls or fallback <tool_call> XML tags."""
    parsed: list[ParsedToolCall] = []

    raw_calls = message.get("tool_calls") or []
    if isinstance(raw_calls, list) and raw_calls:
        for idx, tc in enumerate(raw_calls):
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "").strip()
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    args = {"_raw_invalid_json": raw_args}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}
            call_id = str(tc.get("id") or f"call_{turn}_{idx}")
            if name:
                parsed.append(ParsedToolCall(id=call_id, name=name, arguments=args))
        return parsed

    # Fallback: parse Qwen-style <tool_call>{"name": ..., "arguments": ...}</tool_call>
    content = message.get("content") or ""
    if isinstance(content, str) and "<tool_call>" in content:
        for idx, match in enumerate(_XML_TOOL_CALL_RE.finditer(content)):
            try:
                obj = json.loads(match.group(1))
            except json.JSONDecodeError:
                continue
            name = str(obj.get("name") or "").strip()
            args = obj.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if not isinstance(args, dict):
                args = {}
            if name:
                parsed.append(ParsedToolCall(id=f"xml_call_{turn}_{idx}", name=name, arguments=args))
    return parsed


class AgenticHarness:
    """Runs an iterative tool-calling loop with a local LLM inside SandboxIDE."""

    def __init__(self, client: LocalLLMClient, staging_manager: StagedRunManager | None = None) -> None:
        self.client = client
        self.staging_manager = staging_manager

    async def run(
        self,
        *,
        task: str,
        workspace_path: str | None = None,
        include_paths: list[str] | None = None,
        verify_command: str | None = None,
        max_turns: int | None = None,
        reasoning_effort: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        model: str | None = None,
        keep_sandbox: bool = False,
        include_full_files: bool = False,
        skills: list[str] | None = None,
        write_mode: WriteMode = "staged",
        diff_mode: DiffMode = "auto",
        max_diff_lines: int | None = None,
        max_wall_seconds: int | None = None,
    ) -> HarnessResult:
        settings = self.client.settings
        turns_limit = max(1, max_turns or settings.default_max_turns)
        effort = reasoning_effort or settings.default_reasoning_effort
        eff_max_diff_lines = max_diff_lines if max_diff_lines is not None else settings.default_max_diff_lines
        wall_limit = max_wall_seconds if max_wall_seconds is not None else settings.default_max_wall_seconds
        start_time = time.monotonic()

        sandbox = SandboxIDE(
            source_path=workspace_path,
            include_paths=include_paths,
            max_file_bytes=settings.max_file_bytes,
            max_output_chars=settings.max_tool_output_chars,
            default_command_timeout=settings.default_command_timeout,
            keep_sandbox=keep_sandbox,
        )

        trace: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        reasoning_tokens = 0
        tool_calls_count = 0
        repeated_calls_caught = 0
        text_loops_caught = 0
        turns_used = 0
        final_summary = ""
        final_verification_notes = ""
        last_verify_result: CommandResult | None = None
        status = "max_turns_reached"
        resolved_model = model or settings.model or "unknown"

        # Tracks identical calls since the last mutating edit to catch spinning/overthinking loops
        seen_since_mutation: set[str] = set()
        # P0.4: anti-over-read tracking
        consecutive_read_calls = 0

        try:
            resolved_model = await self.client.resolve_model(model)
            if workspace_path is None:
                initial_listing = (
                    "(empty greenfield workspace: no existing files; "
                    "skip list_files/grep_search and write target files directly)"
                )
            else:
                initial_listing = sandbox.list_files(".", max_depth=3)
                if "... [truncated at 300 entries]" in initial_listing:
                    initial_listing = sandbox.list_files(".", max_depth=2)

            skills_block, skills_loaded, skills_missing = load_skills_prompt(
                skills,
                workspace_path=workspace_path,
                settings=settings,
            )
            system_prompt = HARNESS_SYSTEM_PROMPT
            if skills_block:
                system_prompt = f"{HARNESS_SYSTEM_PROMPT}\n\n{skills_block}"

            user_prompt_parts = [f"## Task\n{task}"]
            if verify_command:
                user_prompt_parts.append(
                    f"## Mandatory Verification Command\n`{verify_command}`\n"
                    "This command will be executed automatically when you call `finish_task` and MUST exit with code 0."
                )
            user_prompt_parts.append(f"## Initial Sandbox Workspace Listing\n```\n{initial_listing}\n```")

            messages: list[dict[str, Any]] = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "\n\n".join(user_prompt_parts)},
            ]

            for turn in range(1, turns_limit + 1):
                # P0.3: soft wall-clock deadline — break cleanly BEFORE risking a hard MCP client timeout.
                if turn > 1 and wall_limit > 0 and (time.monotonic() - start_time) >= wall_limit:
                    status = "time_budget_reached"
                    trace.append(
                        f"turn {turn}: soft wall-clock deadline reached "
                        f"({time.monotonic() - start_time:.1f}s >= {wall_limit}s); stopping cleanly."
                    )
                    break
                turns_used = turn
                if wall_limit > 0:
                    remaining_wall = wall_limit - (time.monotonic() - start_time)
                    reserve = 5.0 if wall_limit >= 15 else -1.0
                    turn_timeout = min(settings.timeout_seconds, max(2.0, remaining_wall - reserve))
                else:
                    turn_timeout = None
                try:
                    response = await self.client.chat_completion(
                        messages=messages,
                        model=resolved_model,
                        tools=IDE_TOOLS_SCHEMA,
                        tool_choice="auto",
                        reasoning_effort=effort,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        request_timeout=turn_timeout,
                    )
                except LocalLLMError as exc:
                    if wall_limit > 0 and "timed out" in str(exc).lower():
                        status = "time_budget_reached"
                        trace.append(
                            f"turn {turn}: mid-turn LLM timeout within wall budget "
                            f"({time.monotonic() - start_time:.1f}s >= {wall_limit}s); stopping cleanly."
                        )
                        break
                    raise

                usage = response.get("usage") or {}
                prompt_tokens += int(usage.get("prompt_tokens") or 0)
                completion_tokens += int(usage.get("completion_tokens") or 0)

                choice = response["choices"][0]
                assistant_msg = choice.get("message") or {}
                reasoning_tokens += _extract_reasoning_tokens(response, assistant_msg)
                guard_info = response.get("_oh_my_local_guard")
                if guard_info:
                    text_loops_caught += 1
                    trace.append(f"turn {turn}: text_loop_guard({guard_info['kind']}: {guard_info['detail']})")

                raw_content = assistant_msg.get("content") or ""
                if "<think>" in raw_content:
                    raw_content = _INLINE_THINK_RE.sub("", raw_content).strip()

                tool_calls = _extract_tool_calls({**assistant_msg, "content": raw_content}, turn)

                # Append assistant message preserving native tool_calls if present.
                stored_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": raw_content,
                }
                if assistant_msg.get("tool_calls"):
                    stored_msg["tool_calls"] = assistant_msg["tool_calls"]
                messages.append(stored_msg)

                if not tool_calls:
                    # If the text loop guard aborted the turn before a tool call, nudge the worker to recover.
                    if guard_info and turn < turns_limit:
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"[Guard notice] Your previous output was stopped early ({guard_info['detail']}). "
                                    "Do not repeat text. Use the IDE tools concisely or call `finish_task`."
                                ),
                            }
                        )
                        continue
                    # Model responded with plain text instead of calling finish_task.
                    text = raw_content.strip()
                    if verify_command:
                        last_verify_result = await sandbox.run_command(verify_command)
                        trace.append(
                            f"turn {turn}: auto-verify `{verify_command}` -> exit {last_verify_result.exit_code}"
                        )
                        if last_verify_result.exit_code == 0:
                            final_summary = text
                            status = "verified_success"
                            break
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"Mandatory verification `{verify_command}` FAILED "
                                    f"(exit code {last_verify_result.exit_code}). "
                                    "Fix the issues using the IDE tools and call `finish_task` when passing.\n\n"
                                    + last_verify_result.format(settings.max_tool_output_chars)
                                ),
                            }
                        )
                        continue
                    final_summary = text
                    status = "completed"
                    break

                finished = False
                if (
                    len(tool_calls) > 1
                    and all(tc.name in _READONLY_TOOLS for tc in tool_calls)
                ):
                    # Parallelize pure read-only batches: pre-scan to identify duplicates
                    # and non-duplicates, run non-duplicates concurrently, then iterate
                    # in original order to preserve trace/messages ordering.
                    dup_indices: set[int] = set()
                    to_run: list[tuple[int, ParsedToolCall]] = []
                    for idx, tc in enumerate(tool_calls):
                        tool_calls_count += 1
                        call_sig = f"{tc.name}:{json.dumps(tc.arguments, sort_keys=True, ensure_ascii=False)}"
                        if call_sig in seen_since_mutation:
                            dup_indices.add(idx)
                            repeated_calls_caught += 1
                        else:
                            seen_since_mutation.add(call_sig)
                            to_run.append((idx, tc))
                    outputs = await asyncio.gather(
                        *(asyncio.to_thread(self._dispatch_tool_sync, sandbox, tc) for _, tc in to_run)
                    )
                    out_by_idx: dict[int, str] = {idx: out for (idx, _), out in zip(to_run, outputs)}
                    for idx, tc in enumerate(tool_calls):
                        if idx in dup_indices:
                            tool_output = (
                                f"[Loop detector] You already ran `{tc.name}` with identical arguments "
                                "and no files have changed since then. Use the earlier output and move "
                                "to editing, running a different check, or calling `finish_task`."
                            )
                        else:
                            tool_output = out_by_idx[idx]
                            consecutive_read_calls += 1
                            remaining = turns_limit - turn
                            if 1 <= remaining <= 3:
                                tool_output += f"\n[Turns left: {remaining}/{turns_limit}. Finish edits and call finish_task.]"
                            if consecutive_read_calls >= 5 and remaining <= turns_limit // 2:
                                tool_output += (
                                    "\n[Budget nudge] You have spent half your turn budget reading. "
                                    "Begin writing/editing target files now."
                                )
                                consecutive_read_calls = 0
                        trace.append(f"turn {turn}: {tc.name}({_summarize_args(tc.arguments)})")
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "name": tc.name,
                                "content": tool_output,
                            }
                        )
                    continue

                for tc in tool_calls:
                    tool_calls_count += 1
                    if tc.name == "finish_task":
                        summary_arg = str(tc.arguments.get("summary") or "").strip()
                        notes_arg = str(tc.arguments.get("verification_notes") or "").strip()
                        if verify_command:
                            last_verify_result = await sandbox.run_command(verify_command)
                            trace.append(
                                f"turn {turn}: finish_task gate `{verify_command}` -> exit {last_verify_result.exit_code}"
                            )
                            if last_verify_result.exit_code != 0:
                                tool_output = (
                                    f"VERIFICATION GATE FAILED (exit code {last_verify_result.exit_code}). "
                                    "Task is NOT complete. Inspect the output, fix the code, and retry:\n\n"
                                    + last_verify_result.format(settings.max_tool_output_chars)
                                )
                                messages.append(
                                    {
                                        "role": "tool",
                                        "tool_call_id": tc.id,
                                        "name": tc.name,
                                        "content": tool_output,
                                    }
                                )
                                continue
                            status = "verified_success"
                        else:
                            status = "completed"
                        final_summary = summary_arg
                        final_verification_notes = notes_arg
                        trace.append(f"turn {turn}: finish_task accepted ({status})")
                        finished = True
                        break

                    call_sig = f"{tc.name}:{json.dumps(tc.arguments, sort_keys=True, ensure_ascii=False)}"
                    if tc.name in _MUTATING_TOOLS:
                        seen_since_mutation.clear()
                        consecutive_read_calls = 0
                        tool_output = await self._dispatch_tool(sandbox, tc)
                    elif call_sig in seen_since_mutation:
                        repeated_calls_caught += 1
                        tool_output = (
                            f"[Loop detector] You already ran `{tc.name}` with identical arguments "
                            "and no files have changed since then. Use the earlier output and move "
                            "to editing, running a different check, or calling `finish_task`."
                        )
                    else:
                        seen_since_mutation.add(call_sig)
                        tool_output = await self._dispatch_tool(sandbox, tc)

                    # P0.4: turn-budget countdown & anti-over-read nudge.
                    if tc.name in ("list_files", "read_file", "grep_search"):
                        consecutive_read_calls += 1
                    remaining = turns_limit - turn
                    if 1 <= remaining <= 3:
                        tool_output += f"\n[Turns left: {remaining}/{turns_limit}. Finish edits and call finish_task.]"
                    if consecutive_read_calls >= 5 and remaining <= turns_limit // 2:
                        tool_output += (
                            "\n[Budget nudge] You have spent half your turn budget reading. "
                            "Begin writing/editing target files now."
                        )
                        consecutive_read_calls = 0

                    trace.append(f"turn {turn}: {tc.name}({_summarize_args(tc.arguments)})")
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": tool_output,
                        }
                    )

                if finished:
                    break

            diff = sandbox.compute_diff(include_full_files=include_full_files)
            elapsed = time.monotonic() - start_time

            # Zero-Double-Write: stage sandbox changes instead of forcing the orchestrator
            # to rewrite files itself.
            has_changes = bool(diff.created or diff.modified or diff.deleted)

            # P0.2: Final-Turn Rescue Verification Gate
            rescue_gate = False
            if status in ("max_turns_reached", "time_budget_reached") and verify_command and has_changes:
                last_verify_result = await sandbox.run_command(verify_command)
                trace.append(
                    f"rescue_gate: `{verify_command}` -> exit {last_verify_result.exit_code}"
                )
                if last_verify_result.exit_code == 0:
                    status = "verified_success"
                    rescue_gate = True
                    if not final_summary:
                        final_summary = "Changes passed the automatic final-turn Rescue Verification Gate."

            run_id: str | None = None
            applied_directly = False
            apply_message = ""

            if (
                write_mode == "direct"
                and has_changes
                and workspace_path
                and status in ("verified_success", "completed")
                and self.staging_manager is not None
            ):
                temp_root = sandbox.detach_temp_root()
                staged = self.staging_manager.register(
                    source_path=sandbox.source_path,
                    temp_root=temp_root,
                    workspace=sandbox.workspace,
                    created=diff.created,
                    modified=diff.modified,
                    deleted=diff.deleted,
                    baseline_hashes=sandbox.baseline_hashes(set(diff.modified + diff.deleted)),
                )
                apply_res = self.staging_manager.apply(staged.run_id)
                if apply_res.ok:
                    applied_directly = True
                    apply_message = apply_res.message
                else:
                    # Keep the run registered so the orchestrator can inspect or force-apply.
                    run_id = staged.run_id
                    apply_message = apply_res.message
            elif (
                write_mode == "staged" or (write_mode == "direct" and not applied_directly)
            ) and has_changes and self.staging_manager is not None:
                temp_root = sandbox.detach_temp_root()
                staged = self.staging_manager.register(
                    source_path=sandbox.source_path,
                    temp_root=temp_root,
                    workspace=sandbox.workspace,
                    created=diff.created,
                    modified=diff.modified,
                    deleted=diff.deleted,
                    baseline_hashes=sandbox.baseline_hashes(set(diff.modified + diff.deleted)),
                )
                run_id = staged.run_id
            # Else (readonly / no changes / no staging manager): finally: sandbox.cleanup() removes it.

            # P0.1: diff_path saving
            diff_path: str | None = None
            if diff.unified_diff and (
                diff_mode == "stat"
                or (diff_mode == "auto" and applied_directly and status == "verified_success")
                or (diff_mode == "auto" and len(diff.unified_diff.splitlines()) > eff_max_diff_lines)
            ):
                diff_path = str(Path(tempfile.gettempdir()) / f"oh-my-local-mcp-diff-{uuid.uuid4().hex[:8]}.diff")
                while len(_RECENT_DIFF_FILES) >= 20:
                    old = _RECENT_DIFF_FILES.popleft()
                    Path(old).unlink(missing_ok=True)
                _RECENT_DIFF_FILES.append(diff_path)
                Path(diff_path).write_text(diff.unified_diff + "\n", encoding="utf-8")

            return HarnessResult(
                status=status,
                model=resolved_model,
                summary=final_summary,
                verification_notes=final_verification_notes,
                verify_result=last_verify_result,
                created_files=diff.created,
                modified_files=diff.modified,
                deleted_files=diff.deleted,
                unified_diff=diff.unified_diff,
                file_contents=diff.file_contents,
                turns_used=turns_used,
                tool_calls_count=tool_calls_count,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                reasoning_tokens=reasoning_tokens,
                repeated_calls_caught=repeated_calls_caught,
                text_loops_caught=text_loops_caught,
                elapsed_seconds=elapsed,
                sandbox_path=str(sandbox.workspace) if keep_sandbox else None,
                skills_loaded=skills_loaded,
                skills_missing=skills_missing,
                trace=trace,
                write_mode=write_mode,
                run_id=run_id,
                applied_directly=applied_directly,
                apply_message=apply_message,
                diff_mode=diff_mode,
                diff_stat=diff.stat_summary,
                diff_path=diff_path,
                max_diff_lines=eff_max_diff_lines,
                rescue_gate=rescue_gate,
            )
        finally:
            sandbox.cleanup()

    def _dispatch_tool_sync(self, sandbox: SandboxIDE, tc: ParsedToolCall) -> str:
        """Synchronous dispatch used for parallel read-only batches (no run_command here)."""
        args = tc.arguments
        if "_raw_invalid_json" in args:
            return f"Error: Invalid JSON arguments for tool '{tc.name}': {args['_raw_invalid_json']}"
        try:
            if tc.name == "list_files":
                return sandbox.list_files(
                    path=str(args.get("path", ".")),
                    max_depth=int(args.get("max_depth", 4)),
                )
            if tc.name == "read_file":
                return sandbox.read_file(
                    path=str(args["path"]),
                    start_line=int(args.get("start_line", 1)),
                    end_line=int(args.get("end_line", 250)),
                )
            if tc.name == "grep_search":
                return sandbox.grep_search(
                    pattern=str(args["pattern"]),
                    path=str(args.get("path", ".")),
                    file_glob=args.get("file_glob"),
                )
            return f"Error: Unknown tool '{tc.name}'."
        except KeyError as exc:
            return f"Error: Missing required argument {exc} for tool '{tc.name}'."
        except Exception as exc:
            return f"Error executing '{tc.name}': {exc}"

    async def _dispatch_tool(self, sandbox: SandboxIDE, tc: ParsedToolCall) -> str:
        args = tc.arguments
        if "_raw_invalid_json" in args:
            return f"Error: Invalid JSON arguments for tool '{tc.name}': {args['_raw_invalid_json']}"
        try:
            if tc.name == "list_files":
                return sandbox.list_files(
                    path=str(args.get("path", ".")),
                    max_depth=int(args.get("max_depth", 4)),
                )
            if tc.name == "read_file":
                return sandbox.read_file(
                    path=str(args["path"]),
                    start_line=int(args.get("start_line", 1)),
                    end_line=int(args.get("end_line", 250)),
                )
            if tc.name == "write_file":
                return sandbox.write_file(
                    path=str(args["path"]),
                    content=str(args["content"]),
                )
            if tc.name == "edit_file":
                return sandbox.edit_file(
                    path=str(args["path"]),
                    old_text=str(args.get("old_text", "")),
                    new_text=str(args.get("new_text", "")),
                    replace_all=bool(args.get("replace_all", False)),
                    edits=args.get("edits"),
                )
            if tc.name == "delete_file":
                return sandbox.delete_file(path=str(args["path"]))
            if tc.name == "grep_search":
                return sandbox.grep_search(
                    pattern=str(args["pattern"]),
                    path=str(args.get("path", ".")),
                    file_glob=args.get("file_glob"),
                )
            if tc.name == "run_command":
                res = await sandbox.run_command(
                    command=str(args["command"]),
                    timeout_seconds=int(args["timeout_seconds"]) if args.get("timeout_seconds") else None,
                )
                return res.format(sandbox.max_output_chars)
            return f"Error: Unknown tool '{tc.name}'."
        except KeyError as exc:
            return f"Error: Missing required argument {exc} for tool '{tc.name}'."
        except Exception as exc:
            return f"Error executing '{tc.name}': {exc}"


def _summarize_args(args: dict[str, Any]) -> str:
    parts: list[str] = []
    for k, v in args.items():
        s = repr(v)
        if len(s) > 60:
            s = s[:57] + "..."
        parts.append(f"{k}={s}")
    return ", ".join(parts)
