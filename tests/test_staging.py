"""Zero-Double-Write staging tests: staged runs, local_agent_apply, local_agent_discard, write_mode."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from oh_my_local_mcp.client import LocalLLMClient
from oh_my_local_mcp.harness import AgenticHarness
from oh_my_local_mcp.staging import StagedRunManager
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
    (repo / "old.py").write_text("REMOVE_ME = True\n", encoding="utf-8")
    return repo


def _worker_script(req: dict[str, Any], idx: int) -> dict[str, Any]:
    """Turn 1: modify app.py, delete old.py, create new.py. Turn 2: finish_task."""
    if idx == 0:
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "edit_file",
                                    "arguments": json.dumps(
                                        {
                                            "path": "app.py",
                                            "old_text": "VALUE = 'original'",
                                            "new_text": "VALUE = 'updated'",
                                        }
                                    ),
                                },
                            },
                            {
                                "id": "c2",
                                "type": "function",
                                "function": {"name": "delete_file", "arguments": json.dumps({"path": "old.py"})},
                            },
                            {
                                "id": "c3",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps(
                                        {"path": "new.py", "content": "print('fresh file')\n"}
                                    ),
                                },
                            },
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 15},
        }
    return _finish_call("c4", "Modified app.py, removed old.py, added new.py.")


async def test_staged_run_apply_copies_changes_and_removes_temp(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    staging = StagedRunManager()

    with MockLLMServer(_worker_script) as mock:
        harness = AgenticHarness(LocalLLMClient(_make_settings(mock.base_url)), staging_manager=staging)
        res = await harness.run(
            task="Update app.py, delete old.py, add new.py.",
            workspace_path=str(repo),
            write_mode="staged",
        )

    assert res.status == "completed"
    assert res.run_id is not None
    assert res.applied_directly is False
    # Real workspace untouched before apply
    assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 'original'\n"
    assert (repo / "old.py").exists()
    assert not (repo / "new.py").exists()

    # Grab the temp root before applying so we can assert cleanup afterwards.
    staged_runs = staging._runs
    temp_root = staged_runs[res.run_id].temp_root
    assert temp_root.exists()

    apply_res = staging.apply(res.run_id)
    assert apply_res.ok
    assert apply_res.applied_modified == ["app.py"]
    assert apply_res.applied_created == ["new.py"]
    assert apply_res.applied_deleted == ["old.py"]
    assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 'updated'\n"
    assert (repo / "new.py").read_text(encoding="utf-8") == "print('fresh file')\n"
    assert not (repo / "old.py").exists()
    # Temp sandbox removed and run consumed
    assert not temp_root.exists()
    assert staging.list_staged() == []

    md = res.to_markdown()
    assert "local_agent_apply" in md
    assert res.run_id in md


async def test_staged_apply_conflict_protection_and_force(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    staging = StagedRunManager()

    with MockLLMServer(_worker_script) as mock:
        harness = AgenticHarness(LocalLLMClient(_make_settings(mock.base_url)), staging_manager=staging)
        res = await harness.run(
            task="Update app.py, delete old.py, add new.py.",
            workspace_path=str(repo),
            write_mode="staged",
        )

    assert res.run_id is not None
    # Externally modify app.py after the sandbox baseline was captured.
    (repo / "app.py").write_text("VALUE = 'externally changed'\n", encoding="utf-8")

    conflict_res = staging.apply(res.run_id)
    assert not conflict_res.ok
    assert "app.py" in conflict_res.conflicts[0]
    # Nothing was touched
    assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 'externally changed'\n"
    assert (repo / "old.py").exists()
    assert not (repo / "new.py").exists()
    # Run is still registered after a rejected apply
    assert res.run_id in staging._runs

    forced = staging.apply(res.run_id, force=True)
    assert forced.ok
    assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 'updated'\n"
    assert not (repo / "old.py").exists()
    assert (repo / "new.py").exists()


async def test_discard_removes_temp_without_touching_workspace(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    staging = StagedRunManager()

    with MockLLMServer(_worker_script) as mock:
        harness = AgenticHarness(LocalLLMClient(_make_settings(mock.base_url)), staging_manager=staging)
        res = await harness.run(
            task="Update app.py, delete old.py, add new.py.",
            workspace_path=str(repo),
            write_mode="staged",
        )

    assert res.run_id is not None
    temp_root = staging._runs[res.run_id].temp_root
    assert temp_root.exists()

    msg = staging.discard(res.run_id)
    assert res.run_id in msg
    assert not temp_root.exists()
    assert staging.list_staged() == []
    # Real workspace completely untouched
    assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 'original'\n"
    assert (repo / "old.py").exists()
    assert not (repo / "new.py").exists()


async def test_direct_write_mode_applies_only_when_gate_passes(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    staging = StagedRunManager()

    def simple_worker(req: dict[str, Any], idx: int) -> dict[str, Any]:
        if idx == 0:
            return _tool_call("c1", "write_file", path="greet.py", content="print('direct')\n")
        return _finish_call("c2", "Added greet.py.")

    # Gate passes -> auto-applied into the real workspace.
    with MockLLMServer(simple_worker) as mock:
        harness = AgenticHarness(LocalLLMClient(_make_settings(mock.base_url)), staging_manager=staging)
        res = await harness.run(
            task="Add greet.py.",
            workspace_path=str(repo),
            verify_command="python3 greet.py",
            write_mode="direct",
        )

    assert res.status == "verified_success"
    assert res.applied_directly is True
    assert res.run_id is None
    assert (repo / "greet.py").read_text(encoding="utf-8") == "print('direct')\n"
    assert staging.list_staged() == []
    assert "Applied Directly" in res.to_markdown()

    # Gate never passes (worker runs out of turns) -> real workspace untouched.
    repo2 = _make_repo(tmp_path / "repo2")
    staging2 = StagedRunManager()
    with MockLLMServer(simple_worker) as mock2:
        harness2 = AgenticHarness(LocalLLMClient(_make_settings(mock2.base_url)), staging_manager=staging2)
        res2 = await harness2.run(
            task="Add greet.py.",
            workspace_path=str(repo2),
            verify_command="python3 -c 'import sys; sys.exit(1)'",
            max_turns=1,
            write_mode="direct",
        )

    assert res2.status == "max_turns_reached"
    assert res2.applied_directly is False
    assert not (repo2 / "greet.py").exists()
    assert (repo2 / "app.py").read_text(encoding="utf-8") == "VALUE = 'original'\n"


async def test_readonly_write_mode_never_stages_or_writes(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    staging = StagedRunManager()

    with MockLLMServer(_worker_script) as mock:
        harness = AgenticHarness(LocalLLMClient(_make_settings(mock.base_url)), staging_manager=staging)
        res = await harness.run(
            task="Update app.py, delete old.py, add new.py.",
            workspace_path=str(repo),
            write_mode="readonly",
        )

    assert res.run_id is None
    assert res.applied_directly is False
    assert staging.list_staged() == []
    assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 'original'\n"
    assert (repo / "old.py").exists()
    assert not (repo / "new.py").exists()