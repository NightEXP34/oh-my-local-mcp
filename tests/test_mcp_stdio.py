"""Real MCP stdio transport protocol test (spawns oh-my-local-mcp via stdio)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from tests.test_harness import MockLLMServer


async def test_mcp_stdio_handshake_and_tools() -> None:
    project_root = Path(__file__).resolve().parents[1]

    def simple_llm(req, idx):
        return {
            "choices": [{"message": {"role": "assistant", "content": "OK"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        }

    with MockLLMServer(simple_llm) as mock:
        env = os.environ.copy()
        env["LOCAL_LLM_BASE_URL"] = mock.base_url
        env["PYTHONPATH"] = str(project_root / "src")

        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "oh_my_local_mcp.server"],
            env=env,
        )

        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()

                tools_resp = await session.list_tools()
                tool_names = {t.name for t in tools_resp.tools}
                assert tool_names == {
                    "local_llm_status",
                    "local_llm_benchmark",
                    "local_agent_run",
                    "local_agent_apply",
                    "local_agent_discard",
                    "local_llm_chat",
                    "local_llm_clear_session",
                }

                status_res = await session.call_tool("local_llm_status", {})
                assert not status_res.is_error
                status_text = status_res.content[0].text
                parsed = json.loads(status_text)
                assert parsed["health"]["status"] == "ok"
                assert parsed["models"][0]["id"] == "qwen4-35b-a3b-iq4_xs"


async def test_mcp_stdio_local_agent_run() -> None:
    project_root = Path(__file__).resolve().parents[1]

    def agent_llm(req, idx):
        if idx == 0:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "write_file",
                                        "arguments": json.dumps(
                                            {"path": "greet.py", "content": "print('hello from sandbox')\n"}
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 15},
            }
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {
                                    "name": "finish_task",
                                    "arguments": json.dumps({"summary": "Created and verified greet.py"}),
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 40, "completion_tokens": 12},
        }

    with MockLLMServer(agent_llm) as mock:
        env = os.environ.copy()
        env["LOCAL_LLM_BASE_URL"] = mock.base_url
        env["PYTHONPATH"] = str(project_root / "src")

        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "oh_my_local_mcp.server"],
            env=env,
        )

        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                res = await session.call_tool(
                    "local_agent_run",
                    {
                        "task": "Create greet.py that prints hello from sandbox.",
                        "verify_command": "python3 greet.py",
                        "include_full_files": True,
                    },
                )
                assert not res.is_error
                text = res.content[0].text
                assert "verified_success" in text
                assert "greet.py" in text
                assert "hello from sandbox" in text
