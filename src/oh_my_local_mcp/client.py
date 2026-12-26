"""Async HTTP client for OpenAI-compatible local LLM servers with streaming loop guard."""

from __future__ import annotations

import asyncio
import base64
import json
import mimetypes
from pathlib import Path
from typing import Any

import httpx

from .config import Settings
from .loop_guard import GuardEvent, TextLoopGuard, apply_trim


class LocalLLMError(RuntimeError):
    """Raised when the local LLM endpoint fails or returns an invalid response."""


class LocalLLMClient:
    """Thin async client for OpenAI-compatible local LLM APIs (llama.cpp, vLLM, Ollama, LM Studio, etc.)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._cached_model: str | None = settings.model
        self._http_client: httpx.AsyncClient | None = None
        self._http_loop: asyncio.AbstractEventLoop | None = None
        self._unsupported_fields: set[str] = set()

    def _get_http_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._http_client is not None and not self._http_client.is_closed and self._http_loop is loop:
            return self._http_client
        self._http_client = httpx.AsyncClient()
        self._http_loop = loop
        return self._http_client

    async def aclose(self) -> None:
        if self._http_client is not None and not self._http_client.is_closed:
            await self._http_client.aclose()
        self._http_client = None
        self._http_loop = None

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        return headers

    def _endpoint(self, path: str) -> str:
        base = self.settings.base_url.rstrip("/")
        if base.endswith("/v1") and path.startswith("/v1/"):
            return f"{base}{path[3:]}"
        return f"{base}{path}"

    def _root_endpoint(self, path: str) -> str:
        base = self.settings.base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        return f"{base}{path}"

    async def health(self) -> dict[str, Any]:
        """Query /health if available."""
        url = self._root_endpoint("/health")
        client = self._get_http_client()
        try:
            resp = await client.get(url, headers=self._headers(), timeout=10.0)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            return {"status": "unreachable", "error": str(exc), "url": url}

    async def list_models(self) -> list[dict[str, Any]]:
        """Query /v1/models and return the list of model metadata objects."""
        url = self._endpoint("/v1/models")
        client = self._get_http_client()
        try:
            resp = await client.get(url, headers=self._headers(), timeout=15.0)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            raise LocalLLMError(f"Failed to query {url}: {exc}") from exc

        models = data.get("data") or data.get("models") or []
        if not isinstance(models, list):
            return []
        return models

    async def resolve_model(self, override: str | None = None) -> str:
        """Resolve which model ID to use: explicit override > env > auto-detect from /v1/models."""
        if override and override.strip():
            return override.strip()
        if self._cached_model:
            return self._cached_model
        models = await self.list_models()
        if not models:
            raise LocalLLMError(
                f"No models returned by {self._endpoint('/v1/models')}. "
                "Ensure your local LLM server is running or set LOCAL_LLM_MODEL."
            )
        model_id = str(models[0].get("id") or "").strip()
        if not model_id:
            raise LocalLLMError("Local LLM server returned a model entry without an 'id'.")
        self._cached_model = model_id
        return model_id

    async def chat_completion(
        self,
        *,
        messages: list[dict[str, Any]],
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        json_mode: bool = False,
        stream: bool = True,
        request_timeout: float | None = None,
    ) -> dict[str, Any]:
        """
        Send a /v1/chat/completions request using SSE streaming for real-time text-loop abort
        and output-context limiting, with automatic fallback to non-streaming JSON responses.
        """
        resolved_model = await self.resolve_model(model)
        url = self._endpoint("/v1/chat/completions")

        payload: dict[str, Any] = {
            "model": resolved_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        if reasoning_effort and "reasoning_effort" not in self._unsupported_fields:
            payload["reasoning_effort"] = reasoning_effort
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if stream:
            payload["stream"] = True
            if "stream_options" not in self._unsupported_fields:
                payload["stream_options"] = {"include_usage": True}

        eff_timeout = request_timeout if (request_timeout is not None and request_timeout > 0) else self.settings.timeout_seconds
        timeout = httpx.Timeout(eff_timeout, connect=min(15.0, eff_timeout))
        client = self._get_http_client()
        return await self._send_with_fallbacks(client, url, payload, timeout)

    async def _send_with_fallbacks(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict[str, Any],
        timeout: httpx.Timeout,
    ) -> dict[str, Any]:
        current = dict(payload)
        for _ in range(3):
            status, body_text, data = await self._execute_once(client, url, current, timeout)
            if data is not None:
                return data
            if status in (400, 422):
                lower = body_text.lower()
                if "reasoning_effort" in current and (
                    "reasoning_effort" in lower or "unknown" in lower or "extra" in lower
                ):
                    current.pop("reasoning_effort", None)
                    self._unsupported_fields.add("reasoning_effort")
                    continue
                if "stream_options" in current and ("stream_options" in lower or "extra" in lower):
                    current.pop("stream_options", None)
                    self._unsupported_fields.add("stream_options")
                    continue
            raise LocalLLMError(f"Local LLM HTTP {status} from {url}: {body_text[:1500]}")
        raise LocalLLMError(f"Local LLM request to {url} failed after compatibility retries.")

    async def _execute_once(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict[str, Any],
        timeout: httpx.Timeout,
    ) -> tuple[int, str, dict[str, Any] | None]:
        eff_timeout = timeout.read
        guard = TextLoopGuard(
            max_output_chars=self.settings.max_output_chars,
            max_reasoning_chars=self.settings.max_reasoning_chars,
        )
        try:
            async with client.stream("POST", url, headers=self._headers(), json=payload, timeout=timeout) as resp:
                if resp.status_code >= 400:
                    err_bytes = await resp.aread()
                    return resp.status_code, err_bytes.decode("utf-8", errors="replace"), None

                ctype = (resp.headers.get("content-type") or "").lower()
                if "text/event-stream" not in ctype:
                    # Non-streaming JSON response (e.g. mock servers or stream=False)
                    raw = await resp.aread()
                    try:
                        data = json.loads(raw.decode("utf-8", errors="replace"))
                    except Exception as exc:
                        raise LocalLLMError(f"Invalid JSON response from {url}: {exc}") from exc
                    if not isinstance(data, dict) or not data.get("choices"):
                        raise LocalLLMError(f"Unexpected response shape from {url}: {str(data)[:800]}")
                    self._apply_post_hoc_guard(data, guard)
                    return resp.status_code, "", data

                # Real-time SSE streaming assembly with live TextLoopGuard abort
                assembled = await self._consume_sse(resp, guard, str(payload.get("model") or ""))
                return resp.status_code, "", assembled
        except LocalLLMError:
            raise
        except httpx.ConnectError as exc:
            raise LocalLLMError(
                f"Cannot connect to local LLM at {url}. Is your local server running? ({exc})"
            ) from exc
        except httpx.TimeoutException as exc:
            raise LocalLLMError(
                f"Request to local LLM at {url} timed out after {eff_timeout}s."
            ) from exc
        except Exception as exc:
            raise LocalLLMError(f"HTTP error talking to {url}: {exc}") from exc

    async def _consume_sse(
        self,
        resp: httpx.Response,
        guard: TextLoopGuard,
        model_name: str,
    ) -> dict[str, Any]:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls_by_idx: dict[int, dict[str, Any]] = {}
        usage: dict[str, Any] = {}
        finish_reason: str | None = None
        guard_event: GuardEvent | None = None

        async for line in resp.aiter_lines():
            if not line:
                continue
            if not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if not raw or raw == "[DONE]":
                break
            try:
                chunk = json.loads(raw)
            except json.JSONDecodeError:
                continue

            if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                usage = chunk["usage"]
            if chunk.get("model"):
                model_name = str(chunk["model"])

            choices = chunk.get("choices") or []
            if not choices:
                continue
            ch0 = choices[0]
            if ch0.get("finish_reason"):
                finish_reason = str(ch0["finish_reason"])
            delta = ch0.get("delta") or {}

            r_delta = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if isinstance(r_delta, str) and r_delta:
                reasoning_parts.append(r_delta)
                ev = guard.feed_reasoning(r_delta)
                if ev is not None:
                    guard_event = ev
                    finish_reason = "guard_aborted"
                    break

            c_delta = delta.get("content") or ""
            if isinstance(c_delta, str) and c_delta:
                content_parts.append(c_delta)
                ev = guard.feed_content(c_delta)
                if ev is not None:
                    guard_event = ev
                    finish_reason = "guard_aborted"
                    break

            for tc_delta in delta.get("tool_calls") or []:
                idx = int(tc_delta.get("index", 0))
                entry = tool_calls_by_idx.setdefault(
                    idx,
                    {
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if tc_delta.get("id"):
                    entry["id"] = str(tc_delta["id"])
                if tc_delta.get("type"):
                    entry["type"] = str(tc_delta["type"])
                fn_delta = tc_delta.get("function") or {}
                if fn_delta.get("name"):
                    entry["function"]["name"] += str(fn_delta["name"])
                if fn_delta.get("arguments"):
                    entry["function"]["arguments"] += str(fn_delta["arguments"])

        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)

        if guard_event is None:
            guard_event = guard.check_final()

        if guard_event is not None:
            if guard_event.channel == "content":
                content = apply_trim(content, guard_event)
            elif guard_event.channel == "reasoning":
                reasoning = apply_trim(reasoning, guard_event)

        message: dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning:
            message["reasoning_content"] = reasoning
        if tool_calls_by_idx:
            message["tool_calls"] = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx.keys())]

        result: dict[str, Any] = {
            "model": model_name,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason or "stop"}],
            "usage": usage,
        }
        if guard_event is not None:
            result["_oh_my_local_guard"] = {
                "kind": guard_event.kind,
                "channel": guard_event.channel,
                "detail": guard_event.detail,
                "repeat_count": guard_event.repeat_count,
                "unit_len": guard_event.unit_len,
            }
        return result

    def _apply_post_hoc_guard(self, data: dict[str, Any], guard: TextLoopGuard) -> None:
        choice = data["choices"][0]
        msg = choice.get("message") or {}
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        content = msg.get("content") or ""
        if isinstance(reasoning, str) and reasoning:
            guard.feed_reasoning(reasoning)
        if isinstance(content, str) and content:
            guard.feed_content(content)
        ev = guard.check_final()
        if ev is not None:
            if ev.channel == "content" and isinstance(content, str):
                msg["content"] = apply_trim(content, ev)
            elif ev.channel == "reasoning" and isinstance(reasoning, str):
                if "reasoning_content" in msg:
                    msg["reasoning_content"] = apply_trim(reasoning, ev)
                elif "reasoning" in msg:
                    msg["reasoning"] = apply_trim(reasoning, ev)
            data["_oh_my_local_guard"] = {
                "kind": ev.kind,
                "channel": ev.channel,
                "detail": ev.detail,
                "repeat_count": ev.repeat_count,
                "unit_len": ev.unit_len,
            }


def encode_image_data_uri(image_path: str) -> str:
    """Read a local image file and encode it as a base64 data URI."""
    path = Path(image_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    mime, _ = mimetypes.guess_type(str(path))
    if not mime or not mime.startswith("image/"):
        mime = "image/png"
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def read_context_files(file_paths: list[str], max_bytes_per_file: int) -> str:
    """Read local text files directly from disk to inject into a local LLM prompt."""
    sections: list[str] = []
    for raw_path in file_paths:
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            sections.append(f"### File: {raw_path}\n[ERROR: File not found]")
            continue
        size = path.stat().st_size
        data = path.read_bytes()
        if b"\x00" in data[:8192]:
            sections.append(f"### File: {raw_path}\n[SKIPPED: Binary file ({size} bytes)]")
            continue
        truncated = False
        if len(data) > max_bytes_per_file:
            data = data[:max_bytes_per_file]
            truncated = True
        text = data.decode("utf-8", errors="replace")
        note = f"\n[TRUNCATED at {max_bytes_per_file} of {size} bytes]" if truncated else ""
        sections.append(f"### File: {raw_path}\n```\n{text}\n```{note}")
    return "\n\n".join(sections)
