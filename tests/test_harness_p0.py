"""Tests for P0.1 (diff_path), P0.2 (Rescue Gate), P0.3 (wall-clock budget), P0.4 (turn-budget nudges)."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from oh_my_local_mcp.client import LocalLLMClient
from oh_my_local_mcp.harness import AgenticHarness
from oh_my_local_mcp.staging import StagedRunManager
from oh_my_local_mcp import server
from tests.test_harness import MockLLMServer, _make_settings


def _tool_call(call_id: str, name: str, **arguments: Any) -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)},
                        }
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


def _finish_call(call_id: str, summary: str = "done") -> dict[str, Any]:
    return _tool_call(call_id, "finish_task", summary=summary)


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "app.py").write_text("VALUE = 'original'\n", encoding="utf-8")
    return repo


# ─── P0.1: diff_path saving & HarnessResult fields ─────────────────────────────


async def test_p01_direct_verified_success_auto_diff_mode_omits_unified_diff(tmp_path: Path) -> None:
    """write_mode='direct' + verified_success + diff_mode='auto' omits ### Unified Diff, includes ### Diff Stat, writes diff_path."""
    repo = _make_repo(tmp_path)
    staging = StagedRunManager()

    def worker(req: dict[str, Any], idx: int) -> dict[str, Any]:
        if idx == 0:
            return _tool_call("c1", "write_file", path="hello.py", content="print('hello')\n")
        return _finish_call("c2", "Added hello.py.")

    with MockLLMServer(worker) as mock:
        harness = AgenticHarness(LocalLLMClient(_make_settings(mock.base_url)), staging_manager=staging)
        res = await harness.run(
            task="Add hello.py.",
            workspace_path=str(repo),
            verify_command="python3 hello.py",
            write_mode="direct",
            diff_mode="auto",
        )

    assert res.status == "verified_success"
    assert res.applied_directly is True
    md = res.to_markdown()
    assert "### Unified Diff" not in md
    assert "### Diff Stat" in md
    # diff_path should be written to disk
    assert res.diff_path is not None
    assert Path(res.diff_path).exists()
    content = Path(res.diff_path).read_text(encoding="utf-8")
    assert "hello.py" in content


async def test_p01_diff_mode_full_includes_unified_diff(tmp_path: Path) -> None:
    """diff_mode='full' includes ### Unified Diff."""
    repo = _make_repo(tmp_path)
    staging = StagedRunManager()

    def worker(req: dict[str, Any], idx: int) -> dict[str, Any]:
        if idx == 0:
            return _tool_call("c1", "write_file", path="hello.py", content="print('hello')\n")
        return _finish_call("c2", "Added hello.py.")

    with MockLLMServer(worker) as mock:
        harness = AgenticHarness(LocalLLMClient(_make_settings(mock.base_url)), staging_manager=staging)
        res = await harness.run(
            task="Add hello.py.",
            workspace_path=str(repo),
            verify_command="python3 hello.py",
            write_mode="staged",
            diff_mode="full",
        )

    md = res.to_markdown()
    assert "### Unified Diff" in md


async def test_p01_diff_mode_none_omits_unified_diff_and_trace(tmp_path: Path) -> None:
    """diff_mode='none' omits ### Unified Diff and ### Execution Trace."""
    repo = _make_repo(tmp_path)
    staging = StagedRunManager()

    def worker(req: dict[str, Any], idx: int) -> dict[str, Any]:
        if idx == 0:
            return _tool_call("c1", "write_file", path="hello.py", content="print('hello')\n")
        return _finish_call("c2", "Added hello.py.")

    with MockLLMServer(worker) as mock:
        harness = AgenticHarness(LocalLLMClient(_make_settings(mock.base_url)), staging_manager=staging)
        res = await harness.run(
            task="Add hello.py.",
            workspace_path=str(repo),
            verify_command="python3 hello.py",
            write_mode="staged",
            diff_mode="none",
        )

    md = res.to_markdown()
    assert "### Unified Diff" not in md
    assert "### Execution Trace" not in md


# ─── P0.2: Rescue Verification Gate ─────────────────────────────────────────────


async def test_p02_rescue_gate_passes_promotes_status_and_applies(tmp_path: Path) -> None:
    """Worker writes greet.py and hits max_turns=1 without calling finish_task -> Rescue Gate runs verify_command (exit 0), promotes status, auto-applies."""
    repo = _make_repo(tmp_path)
    staging = StagedRunManager()

    def worker(req: dict[str, Any], idx: int) -> dict[str, Any]:
        # Only one turn: write greet.py, never call finish_task
        return _tool_call("c1", "write_file", path="greet.py", content="print('rescued')\n")

    with MockLLMServer(worker) as mock:
        harness = AgenticHarness(LocalLLMClient(_make_settings(mock.base_url)), staging_manager=staging)
        res = await harness.run(
            task="Add greet.py.",
            workspace_path=str(repo),
            verify_command="python3 greet.py",
            max_turns=1,
            write_mode="direct",
        )

    assert res.status == "verified_success"
    assert res.rescue_gate is True
    assert res.applied_directly is True
    assert (repo / "greet.py").read_text(encoding="utf-8") == "print('rescued')\n"
    assert "rescue_gate" in res.to_markdown()


async def test_p02_rescue_gate_failure_keeps_status_and_workspace(tmp_path: Path) -> None:
    """Rescue Gate failure (exit 1) keeps status == 'max_turns_reached' and does NOT touch real workspace."""
    repo = _make_repo(tmp_path)
    staging = StagedRunManager()

    def worker(req: dict[str, Any], idx: int) -> dict[str, Any]:
        # Only one turn: write greet.py, never call finish_task
        return _tool_call("c1", "write_file", path="greet.py", content="import sys; sys.exit(1)\n")

    with MockLLMServer(worker) as mock:
        harness = AgenticHarness(LocalLLMClient(_make_settings(mock.base_url)), staging_manager=staging)
        res = await harness.run(
            task="Add greet.py.",
            workspace_path=str(repo),
            verify_command="python3 greet.py",
            max_turns=1,
            write_mode="direct",
        )

    assert res.status == "max_turns_reached"
    assert res.rescue_gate is False
    assert res.applied_directly is False
    # Real workspace untouched
    assert not (repo / "greet.py").exists()
    assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 'original'\n"


# ─── P0.3: Wall-clock budget ────────────────────────────────────────────────────


async def test_p03_max_wall_seconds_triggers_time_budget_reached(tmp_path: Path) -> None:
    """max_wall_seconds=1 with a slow 1.2s mock turn 1 triggers status == 'time_budget_reached' on turn 2 and stages partial changes."""
    repo = _make_repo(tmp_path)
    staging = StagedRunManager()

    def slow_worker(req: dict[str, Any], idx: int) -> dict[str, Any]:
        if idx == 0:
            # Simulate a slow turn
            time.sleep(1.2)
            return _tool_call("c1", "write_file", path="slow.py", content="print('slow')\n")
        # Turn 2 should not be reached (wall budget exceeded)
        return _finish_call("c2", "done")

    with MockLLMServer(slow_worker) as mock:
        harness = AgenticHarness(LocalLLMClient(_make_settings(mock.base_url)), staging_manager=staging)
        res = await harness.run(
            task="Add slow.py.",
            workspace_path=str(repo),
            max_turns=5,
            max_wall_seconds=1,
            write_mode="staged",
        )

    assert res.status == "time_budget_reached"
    assert res.run_id is not None
    # Changes should be staged
    assert staging.list_staged() != []


# ─── P0.4: Turn-budget countdown & anti-over-read nudge ─────────────────────────


async def test_p04_budget_nudge_and_turns_left(tmp_path: Path) -> None:
    """5 consecutive list_files calls at half turn budget triggers [Budget nudge] and remaining <= 3 triggers [Turns left:"""
    repo = _make_repo(tmp_path)
    staging = StagedRunManager()

    call_count = [0]

    def worker(req: dict[str, Any], idx: int) -> dict[str, Any]:
        call_count[0] += 1
        # First 5 turns: list_files (triggers budget nudge at 5th)
        # Then finish_task
        if call_count[0] <= 5:
            return _tool_call(f"c{call_count[0]}", "list_files", path=".")
        return _finish_call("c6", "Done reading.")

    with MockLLMServer(worker) as mock:
        harness = AgenticHarness(LocalLLMClient(_make_settings(mock.base_url)), staging_manager=staging)
        res = await harness.run(
            task="Explore the repo.",
            workspace_path=str(repo),
            max_turns=8,
            write_mode="staged",
        )

    # Check that the trace contains budget nudge and turns left messages
    trace_text = "\n".join(res.trace)
    # The tool outputs are not in trace, but we can check the result was completed
    assert res.status == "completed"
    # Verify the tool outputs contained the nudges by checking the messages sent to the LLM
    # The mock server records all requests - check the last request's messages
    last_req = mock.calls[-1]
    messages = last_req.get("messages", [])
    all_tool_content = " ".join(
        msg.get("content", "") for msg in messages if msg.get("role") == "tool"
    )
    assert "[Budget nudge]" in all_tool_content
    assert "[Turns left:" in all_tool_content


async def test_inline_think_stripped_from_history(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    staging = StagedRunManager()

    def worker(req: dict[str, Any], idx: int) -> dict[str, Any]:
        if idx == 0:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "<think>internal scratchpad</think>",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {"name": "list_files", "arguments": json.dumps({"path": "."})},
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
        return _finish_call("c2", "done")

    with MockLLMServer(worker) as mock:
        harness = AgenticHarness(LocalLLMClient(_make_settings(mock.base_url)), staging_manager=staging)
        res = await harness.run(
            task="List files.",
            workspace_path=str(repo),
            write_mode="staged",
        )

    assert res.status == "completed"
    last_req = mock.calls[-1]
    messages = last_req.get("messages", [])
    assistant_contents = [m.get("content", "") for m in messages if m.get("role") == "assistant"]
    for content in assistant_contents:
        assert "<think>" not in content
        assert "internal scratchpad" not in content


async def test_mid_turn_timeout_preserves_changes_and_runs_rescue_gate(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    staging = StagedRunManager()

    def worker(req: dict[str, Any], idx: int) -> dict[str, Any]:
        if idx == 0:
            return _tool_call("c1", "write_file", path="rescued_wall.py", content="print('ok')\n")
        time.sleep(4.0)
        return _finish_call("c2", "done")

    with MockLLMServer(worker) as mock:
        harness = AgenticHarness(LocalLLMClient(_make_settings(mock.base_url)), staging_manager=staging)
        res = await harness.run(
            task="Write rescued_wall.py.",
            workspace_path=str(repo),
            verify_command="python3 rescued_wall.py",
            max_wall_seconds=2,
            write_mode="direct",
        )

    assert res.status == "verified_success"
    assert res.rescue_gate is True
    assert (repo / "rescued_wall.py").exists()


async def test_staged_verified_success_auto_omits_trace_and_keeps_diff(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    staging = StagedRunManager()

    def worker(req: dict[str, Any], idx: int) -> dict[str, Any]:
        if idx == 0:
            return _tool_call("c1", "write_file", path="hello.py", content="print('hello')\n")
        return _finish_call("c2", "Added hello.py.")

    with MockLLMServer(worker) as mock:
        harness = AgenticHarness(LocalLLMClient(_make_settings(mock.base_url)), staging_manager=staging)
        res = await harness.run(
            task="Add hello.py.",
            workspace_path=str(repo),
            verify_command="python3 hello.py",
            write_mode="staged",
            diff_mode="auto",
        )

    md = res.to_markdown()
    assert "### Unified Diff" in md
    assert "### Execution Trace" not in md


async def test_sessions_lru_eviction(monkeypatch) -> None:
    def worker(req: dict[str, Any], idx: int) -> dict[str, Any]:
        return {
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }

    with MockLLMServer(worker) as mock:
        monkeypatch.setenv("LOCAL_LLM_BASE_URL", mock.base_url)
        server._sessions.clear()
        for i in range(server.MAX_SESSIONS):
            await server.local_llm_chat(prompt=f"msg {i}", session_id=f"s_{i}")
        await server.local_llm_chat(prompt="touch", session_id="s_0")
        await server.local_llm_chat(prompt="new", session_id="s_new")
        assert "s_0" in server._sessions
        assert "s_1" not in server._sessions
        assert len(server._sessions) == server.MAX_SESSIONS
        server._sessions.clear()