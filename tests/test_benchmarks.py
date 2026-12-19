"""Unit and integration tests for TinyLeague JSON benchmark lookup, caching, and calibration."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from oh_my_local_mcp.benchmarks import TinyLeagueClient, extract_quantization
from oh_my_local_mcp.config import Settings


MOCK_MODELS_JSON = {
    "models": [
        {
            "model_id": "Qwen/Qwen3.8-27B",
            "display_name": "Qwen3.8-27B",
            "org": "Qwen",
            "family": "Qwen3.8",
            "param_count_b": 27.8,
            "active_params_b": 27.8,
            "architecture": {"type": "dense", "modalities": ["text", "vision"], "license": "apache-2.0"},
            "supports_vision": True,
            "official_release_date": "2026-08-05",
            "hf_url": "https://huggingface.co/Qwen/Qwen3.8-27B",
            "kv_cache": {"native_ctx": 262144, "ref_ctx": 131072},
            "notes": "Flagship dense model.",
        },
        {
            "model_id": "Acme/TinyCoder-7B",
            "display_name": "TinyCoder-7B",
            "org": "Acme",
            "family": "TinyCoder",
            "param_count_b": 7.2,
            "active_params_b": 7.2,
            "architecture": {"type": "dense", "modalities": ["text"], "license": "mit"},
            "supports_vision": False,
            "official_release_date": "2026-07-01",
            "hf_url": "https://huggingface.co/Acme/TinyCoder-7B",
            "kv_cache": {"native_ctx": 131072, "ref_ctx": 131072},
            "notes": "Small coding model.",
        },
    ]
}

MOCK_SCORES_JSON = {
    "generated_at": "2026-12-19T10:05:14Z",
    "models": [
        {
            "model_id": "Qwen/Qwen3.8-27B",
            "scores": [
                {"benchmark": "SWE-bench Pro", "score": 61.7, "metric": "%"},
                {"benchmark": "Terminal-Bench 2.1", "score": 73.0, "metric": "%"},
            ],
        },
        {
            "model_id": "Acme/TinyCoder-7B",
            "scores": [
                {"benchmark": "SWE-bench Pro", "score": 28.4, "metric": "%"},
                {"benchmark": "Terminal-Bench 2.1", "score": 31.0, "metric": "%"},
            ],
        },
    ],
}


class MockTinyLeagueServer:
    def __init__(self) -> None:
        self.request_count = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url = ""

    def __enter__(self) -> "MockTinyLeagueServer":
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                parent.request_count += 1
                if self.path.endswith("/models.json"):
                    body = json.dumps(MOCK_MODELS_JSON).encode("utf-8")
                elif self.path.endswith("/scores.json"):
                    body = json.dumps(MOCK_SCORES_JSON).encode("utf-8")
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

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


def _make_settings(bench_url: str, cache_dir: Path) -> Settings:
    return Settings(
        base_url="http://127.0.0.1:8080",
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
        benchmark_base_url=bench_url,
        cache_dir=str(cache_dir),
    )


def test_extract_quantization() -> None:
    assert extract_quantization("qwen3.8-27b-iq4_xs.gguf") == "IQ4_XS"
    assert extract_quantization("llama-3-8b-Q4_K_M") == "Q4_K_M"
    assert extract_quantization("Qwen/Qwen3.8-27B") is None


async def test_tinyleague_lookup_quant_calibration_and_cache(tmp_path: Path) -> None:
    with MockTinyLeagueServer() as mock:
        client = TinyLeagueClient(_make_settings(mock.base_url, tmp_path))

        # Strong 27B quantized model -> should match base weights and advise concise prompts
        res = await client.lookup("qwen3.8-27b-iq4_xs.gguf")
        assert res["matched"] is True
        assert res["detected_quantization"] == "IQ4_XS"
        assert res["base_model"]["model_id"] == "Qwen/Qwen3.8-27B"
        assert res["calibration"]["prompt_style"] == "concise"
        assert res["attribution"]["data_license"] == "CC BY 4.0"
        assert mock.request_count == 2  # models.json + scores.json

        # Second call should hit local disk cache (no extra HTTP requests)
        res_small = await client.lookup("tinycoder-7b-q4_k_m")
        assert res_small["matched"] is True
        assert res_small["base_model"]["model_id"] == "Acme/TinyCoder-7B"
        assert res_small["calibration"]["prompt_style"] == "detailed_once"
        assert "this little model is capable" in res_small["calibration"]["guidance"]
        assert mock.request_count == 2

        # Unlisted model -> matched=False with fallback options
        res_unknown = await client.lookup("custom-finetune-99b")
        assert res_unknown["matched"] is False
        assert len(res_unknown["fallback_options"]) == 2
