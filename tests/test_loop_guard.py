"""Tests for multi-scale TextLoopGuard (short/medium/long, reasoning leniency, SSE abort, ctx limits)."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from oh_my_local_mcp.client import LocalLLMClient
from oh_my_local_mcp.config import Settings
from oh_my_local_mcp.loop_guard import TextLoopGuard, apply_trim


def test_short_text_loop_detected_and_trimmed() -> None:
    guard = TextLoopGuard()
    text = "Answer: " + ("hello world " * 12)
    ev = guard.feed_content(text)
    assert ev is not None
    assert ev.kind == "loop_short"
    assert ev.channel == "content"
    trimmed = apply_trim(text, ev)
    assert trimmed == "Answer: hello world"


def test_short_text_no_false_positive_on_code_or_tables() -> None:
    guard = TextLoopGuard()
    legit_code = (
        "| col1 | col2 | col3 |\n"
        "|------|------|------|\n"
        + ("|  0   |  0   |  0   |\n" * 4)
        + ("-" * 80)
        + "\n"
        + ("    pass\n" * 4)
    )
    assert guard.feed_content(legit_code) is None
    assert guard.check_final() is None


def test_medium_text_loop_contiguous_and_oscillating() -> None:
    # Contiguous medium sentence repeat
    g1 = TextLoopGuard()
    sentence = "We should verify the configuration before running the server.\n"
    ev1 = g1.feed_content("Intro.\n" + sentence * 6)
    assert ev1 is not None
    assert ev1.kind == "loop_medium"

    # Oscillating A-B-A-B medium repeat
    g2 = TextLoopGuard()
    a = "Checking the database schema migration state right now.\n"
    b = "Verifying the rollback handler for the migration script.\n"
    ev2 = g2.feed_content((a + b) * 7)
    assert ev2 is not None
    assert ev2.kind == "loop_medium"


def test_long_text_block_loop_detected() -> None:
    guard = TextLoopGuard()
    paragraph = (
        "To resolve the race condition in the worker pool, acquire the mutex before "
        "inspecting the pending queue, pop the oldest ready job, release the lock, "
        "and dispatch the task with an explicit cancellation token so timeouts clean up cleanly. "
    )
    assert len(paragraph) > 200
    ev = guard.feed_content("Summary:\n" + paragraph * 4)
    assert ev is not None
    assert ev.kind == "loop_long"


def test_reasoning_channel_is_lenient_no_false_positive() -> None:
    """Normal iterative self-checking inside reasoning or <think> must NOT trigger false positives."""
    guard = TextLoopGuard()
    thinking = (
        "Wait, let me check the edge case for empty input first.\n"
        "Wait, let me check the edge case for null input next.\n"
        "Wait, let me check the edge case for empty input first.\n"
        "Wait, let me check the boundary condition at index zero.\n"
        "Wait, let me check the edge case for empty input first.\n"
        "Okay, let me check the return type.\n"
        "Wait, let me check the edge case for empty input first.\n"
        "Wait, let me check the edge case for empty input first.\n"
    )
    # 5 repeats of a medium line would fail in visible content if contiguous,
    # and 6 would fail in content frequency, but reasoning allows up to 9 contiguous / 10 freq.
    assert guard.feed_reasoning(thinking) is None
    assert guard.check_final() is None

    # Inline <think>...</think> also uses lenient reasoning rules
    g2 = TextLoopGuard()
    inline = "<think>\n" + ("Let me double check that step.\n" * 7) + "</think>\nFinal answer: 42."
    assert g2.feed_content(inline) is None
    assert g2.check_final() is None

    # Genuine degenerate thinking loop (16x contiguous short repeat) IS still caught
    g3 = TextLoopGuard()
    ev = g3.feed_reasoning("loop_token_xyz " * 16)
    assert ev is not None
    assert ev.kind == "loop_short"
    assert ev.channel == "reasoning"


def test_output_and_reasoning_context_limiters() -> None:
    g1 = TextLoopGuard(max_output_chars=500, max_reasoning_chars=400)
    ev1 = g1.feed_content("a b c d e f g h i j " * 30)
    assert ev1 is not None
    assert ev1.kind == "output_limit"

    g2 = TextLoopGuard(max_output_chars=500, max_reasoning_chars=300)
    ev2 = g2.feed_reasoning("thought step number " + " ".join(str(i) for i in range(120)))
    assert ev2 is not None
    assert ev2.kind == "reasoning_limit"


async def test_sse_streaming_aborts_early_on_repetition_loop() -> None:
    chunks_sent = 0

    class SSELoopHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            nonlocal chunks_sent
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                # Stream up to 200 chunks of the same repeating phrase; client must abort early!
                for i in range(200):
                    payload = {
                        "id": "chatcmpl-test",
                        "model": "mock-local",
                        "choices": [{"index": 0, "delta": {"content": "repeat_phrase_abc "}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    chunks_sent += 1
                    time.sleep(0.005)
            except (BrokenPipeError, ConnectionResetError):
                pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), SSELoopHandler)
    host, port = srv.server_address
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        settings = Settings(
            base_url=f"http://{host}:{port}",
            model="mock-local",
            api_key=None,
            timeout_seconds=15.0,
            default_reasoning_effort="low",
            default_max_turns=4,
            default_command_timeout=10,
            max_file_bytes=512_000,
            max_tool_output_chars=12_000,
            max_output_chars=32_000,
            max_reasoning_chars=24_000,
            benchmark_base_url="http://127.0.0.1:9",
            cache_dir="/tmp/oh-my-local-mcp-test-cache",
        )
        client = LocalLLMClient(settings)
        resp = await client.chat_completion(messages=[{"role": "user", "content": "hi"}], stream=True)
        assert "_oh_my_local_guard" in resp
        assert resp["_oh_my_local_guard"]["kind"] == "loop_short"
        assert resp["choices"][0]["message"]["content"] == "repeat_phrase_abc"
        assert chunks_sent < 60  # Aborted well before 200 chunks!
    finally:
        srv.shutdown()
        srv.server_close()
