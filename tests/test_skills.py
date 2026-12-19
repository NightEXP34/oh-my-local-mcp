"""Tests for host-harness skill discovery, resolution, and worker-side injection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from oh_my_local_mcp import server
from oh_my_local_mcp.client import LocalLLMClient
from oh_my_local_mcp.config import Settings
from oh_my_local_mcp.harness import AgenticHarness
from oh_my_local_mcp.skills import discover_available_skills, load_skills_prompt, resolve_skill_path
from tests.test_harness import MockLLMServer, _make_settings


def _settings_with_skill_dir(base_url: str, skill_dir: Path) -> Settings:
    base = _make_settings(base_url)
    return Settings(
        **{**base.__dict__, "skill_dirs": (str(skill_dir),)},
    )


def test_discover_and_resolve_from_harness_dir(tmp_path: Path) -> None:
    harness_skills = tmp_path / "harness_skills"
    sdir = harness_skills / "my-style"
    sdir.mkdir(parents=True)
    (sdir / "SKILL.md").write_text(
        "---\nname: my-style\ndescription: style\n---\n\n# My Style\nKeep docs short.\n",
        encoding="utf-8",
    )

    cfg = _settings_with_skill_dir("http://127.0.0.1:8080", harness_skills)
    found = discover_available_skills(settings=cfg)
    assert "my-style" in found
    resolved = resolve_skill_path("my-style", settings=cfg)
    assert resolved == (sdir / "SKILL.md").resolve()


def test_workspace_skill_overrides_and_strips_frontmatter(tmp_path: Path) -> None:
    ws = tmp_path / "proj"
    ws_skill = ws / ".agents" / "skills" / "custom-style"
    ws_skill.mkdir(parents=True)
    (ws_skill / "SKILL.md").write_text(
        "---\nname: custom-style\ndescription: test\n---\n\n# Custom Rule\nAlways use snake_case.\n",
        encoding="utf-8",
    )

    block, loaded, missing = load_skills_prompt(["custom-style", "does-not-exist"], workspace_path=str(ws))
    assert loaded == ["custom-style"]
    assert missing == ["does-not-exist"]
    assert "Always use snake_case." in block
    assert "name: custom-style" not in block


async def test_harness_and_chat_inject_skills_worker_side(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness_skills = tmp_path / "harness_skills"
    sdir = harness_skills / "clean-docs"
    sdir.mkdir(parents=True)
    (sdir / "SKILL.md").write_text(
        "---\nname: clean-docs\ndescription: docs\n---\n\n# Clean Docs\nWrite direct prose.\n",
        encoding="utf-8",
    )

    captured_systems: list[str] = []

    def capture_llm(req: dict[str, Any], idx: int) -> dict[str, Any]:
        sys_msg = next((m["content"] for m in req["messages"] if m["role"] == "system"), "")
        captured_systems.append(sys_msg)
        if req.get("tools"):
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
                                    "function": {"name": "finish_task", "arguments": json.dumps({"summary": "Done"})},
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10},
            }
        return {
            "choices": [{"message": {"role": "assistant", "content": "Clean output."}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        }

    with MockLLMServer(capture_llm) as mock:
        cfg = _settings_with_skill_dir(mock.base_url, harness_skills)
        harness = AgenticHarness(LocalLLMClient(cfg))
        res = await harness.run(task="Write clean docs.", skills=["clean-docs"])
        assert res.skills_loaded == ["clean-docs"]
        assert "Write direct prose." in captured_systems[0]
        assert "Skills Loaded (worker-side)" in res.to_markdown()

        monkeypatch.setenv("LOCAL_LLM_BASE_URL", mock.base_url)
        monkeypatch.setenv("LOCAL_LLM_SKILL_DIRS", str(harness_skills))
        chat_out = await server.local_llm_chat(prompt="Summarize cleanly.", skills=["clean-docs"])
        assert "skills=clean-docs" in chat_out
        assert "Write direct prose." in captured_systems[-1]
