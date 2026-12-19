"""End-to-end tests for AgenticHarness (Verification Gate, XML tool fallback) and local_llm_chat."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import pytest

from oh_my_local_mcp import server
from oh_my_local_mcp.client import LocalLLMClient
from oh_my_local_mcp.config import Settings
from oh_my_local_mcp.harness import AgenticHarness


class MockLLMServer:
    """Tiny local HTTP server speaking Basalt / OpenAI-compatible endpoints."""

    def __init__(self, chat_handler: Callable[[dict[str, Any], int], dict[str, Any]]) -> None:
        self.chat_handler = chat_handler
        self.calls: list[dict[str, Any]] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url = ""

    def __enter__(self) -> "MockLLMServer":
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "model": "qwen4-35b-a3b-iq4_xs",
                            "max_context": 160000,
                            "images": True,
                            "loaded": True,
                            "service": "basalt-mock",
                        },
                    )
                elif self.path == "/v1/models":
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [
                                {
                                    "id": "qwen4-35b-a3b-iq4_xs",
                                    "object": "model",
                                    "context_length": 160000,
                                    "reasoning": {"supported_efforts": ["max", "high", "medium", "low", "none"]},
                                }
                            ],
                        },
                    )
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))
                call_idx = len(parent.calls)
                parent.calls.append(req)
                resp = parent.chat_handler(req, call_idx)
                self._send_json(200, resp)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        host, port = self._server.server_address
        self.base_url = f"http://{host}:{port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()


def _make_settings(base_url: str) -> Settings:
    return Settings(
        base_url=base_url,
        model=None,
        api_key=None,
        timeout_seconds=30.0,
        default_reasoning_effort="medium",
        default_max_turns=10,
        default_command_timeout=15,
        max_file_bytes=512_000,
        max_tool_output_chars=12_000,
        max_output_chars=32_000,
        max_reasoning_chars=24_000,
        benchmark_base_url="http://127.0.0.1:9",
        cache_dir="/tmp/oh-my-local-mcp-test-cache",
    )


async def test_harness_verification_gate_rejects_broken_fix_then_passes(tmp_path: Path) -> None:
    # Real project directory with a bug + unit test
    repo = tmp_path / "mathproj"
    repo.mkdir()
    (repo / "math_utils.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (repo / "test_math.py").write_text(
        "import unittest\n"
        "from math_utils import add\n\n"
        "class TestMath(unittest.TestCase):\n"
        "    def test_add(self):\n"
        "        self.assertEqual(add(2, 3), 5)\n",
        encoding="utf-8",
    )

    def scripted_llm(req: dict[str, Any], idx: int) -> dict[str, Any]:
        if idx == 0:
            # Turn 1: inspect buggy file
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
                                    "function": {"name": "read_file", "arguments": json.dumps({"path": "math_utils.py"})},
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }
        if idx == 1:
            # Turn 2: prematurely call finish_task WITHOUT fixing the bug!
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c2",
                                    "type": "function",
                                    "function": {
                                        "name": "finish_task",
                                        "arguments": json.dumps({"summary": "Done prematurely"}),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 15},
            }
        if idx == 2:
            # Turn 3: verify that Verification Gate rejected finish_task!
            last_tool_msg = req["messages"][-1]
            assert last_tool_msg["role"] == "tool"
            assert "VERIFICATION GATE FAILED" in last_tool_msg["content"]
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c3",
                                    "type": "function",
                                    "function": {
                                        "name": "edit_file",
                                        "arguments": json.dumps(
                                            {
                                                "path": "math_utils.py",
                                                "old_text": "return a - b",
                                                "new_text": "return a + b",
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 180, "completion_tokens": 25},
            }
        # Turn 4: call finish_task after fixing -> Verification Gate should pass!
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c4",
                                "type": "function",
                                "function": {
                                    "name": "finish_task",
                                    "arguments": json.dumps(
                                        {
                                            "summary": "Fixed add() in math_utils.py to sum instead of subtract.",
                                            "verification_notes": "unittest passed.",
                                        }
                                    ),
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 200, "completion_tokens": 30},
        }

    with MockLLMServer(scripted_llm) as mock:
        client = LocalLLMClient(_make_settings(mock.base_url))
        harness = AgenticHarness(client)
        res = await harness.run(
            task="Fix the bug in math_utils.py so tests pass.",
            workspace_path=str(repo),
            verify_command="python3 -m unittest discover -v",
            reasoning_effort="low",
        )

    assert res.status == "verified_success"
    assert res.verify_result is not None
    assert res.verify_result.exit_code == 0
    assert res.modified_files == ["math_utils.py"]
    assert "-    return a - b" in res.unified_diff
    assert "+    return a + b" in res.unified_diff
    assert res.turns_used == 4
    # Crucial: original workspace file was NEVER mutated directly
    assert (repo / "math_utils.py").read_text(encoding="utf-8") == "def add(a, b):\n    return a - b\n"


async def test_harness_xml_tool_call_fallback() -> None:
    def xml_llm(req: dict[str, Any], idx: int) -> dict[str, Any]:
        if idx == 0:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": (
                                '<tool_call>{"name": "write_file", '
                                '"arguments": {"path": "hello.py", "content": "print(123)\\n"}}</tool_call>'
                            ),
                        }
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            }
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": '<tool_call>{"name": "finish_task", "arguments": {"summary": "Created hello.py"}}</tool_call>',
                    }
                }
            ],
            "usage": {"prompt_tokens": 60, "completion_tokens": 15},
        }

    with MockLLMServer(xml_llm) as mock:
        harness = AgenticHarness(LocalLLMClient(_make_settings(mock.base_url)))
        res = await harness.run(
            task="Create hello.py that prints 123",
            verify_command="python3 hello.py",
            include_full_files=True,
        )

    assert res.status == "verified_success"
    assert res.created_files == ["hello.py"]
    assert res.file_contents["hello.py"] == "print(123)\n"


async def test_local_llm_chat_files_vision_and_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample_txt = tmp_path / "notes.txt"
    sample_txt.write_text("secret_key_phrase=ALPHA99\n", encoding="utf-8")
    # Minimal 1x1 PNG bytes
    sample_img = tmp_path / "dot.png"
    sample_img.write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00"
        b"\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
    )

    def echo_llm(req: dict[str, Any], idx: int) -> dict[str, Any]:
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": f"turn={idx} msg_count={len(req['messages'])}",
                    }
                }
            ],
            "usage": {"prompt_tokens": 42, "completion_tokens": 10},
        }

    with MockLLMServer(echo_llm) as mock:
        monkeypatch.setenv("LOCAL_LLM_BASE_URL", mock.base_url)
        await server.local_llm_clear_session()

        out1 = await server.local_llm_chat(
            prompt="Analyze this",
            file_paths=[str(sample_txt)],
            image_paths=[str(sample_img)],
            session_id="sess1",
        )
        assert "turn=0 msg_count=1" in out1
        # Verify file text & base64 image were sent to backend
        first_content = mock.calls[0]["messages"][0]["content"]
        assert isinstance(first_content, list)
        assert "ALPHA99" in first_content[0]["text"]
        assert first_content[1]["image_url"]["url"].startswith("data:image/png;base64,")

        # Follow-up in same session should include history (3 messages: u1, a1, u2)
        out2 = await server.local_llm_chat(prompt="Follow up", session_id="sess1")
        assert "turn=1 msg_count=3" in out2

        cleared = await server.local_llm_clear_session("sess1")
        assert "Cleared session 'sess1'" in cleared


async def test_harness_loop_detector_and_reasoning_telemetry() -> None:
    def looping_llm(req: dict[str, Any], idx: int) -> dict[str, Any]:
        if idx in (0, 1):
            # Repeat the exact same list_files call twice in a row
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": f"c_{idx}",
                                    "type": "function",
                                    "function": {"name": "list_files", "arguments": json.dumps({"path": "."})},
                                }
                            ],
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 1200,
                    "completion_tokens_details": {"reasoning_tokens": 1000},
                },
            }
        # On turn 3, confirm the loop detector intervened in the previous tool output
        assert "[Loop detector]" in req["messages"][-1]["content"]
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c_done",
                                "type": "function",
                                "function": {"name": "finish_task", "arguments": json.dumps({"summary": "Stopped looping"})},
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 60, "completion_tokens": 20},
        }

    with MockLLMServer(looping_llm) as mock:
        harness = AgenticHarness(LocalLLMClient(_make_settings(mock.base_url)))
        res = await harness.run(task="Inspect workspace and finish.")

    assert res.status == "completed"
    assert res.repeated_calls_caught == 1
    assert res.reasoning_tokens == 2000
    md = res.to_markdown()
    assert "High reasoning overhead" in md
    assert "Loop detector intervened 1 time(s)" in md
