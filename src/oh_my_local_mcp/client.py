"""Async HTTP client for Basalt-Ada and OpenAI-compatible local LLM servers."""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any

import httpx

from .config import Settings


class LocalLLMError(RuntimeError):
    """Raised when the local LLM endpoint fails or returns an invalid response."""


class LocalLLMClient:
    """Thin async client for OpenAI-compatible local LLM APIs (Basalt, llama.cpp, vLLM, Ollama)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._cached_model: str | None = settings.model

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
        """Query /health if available (Basalt, llama.cpp)."""
        url = self._root_endpoint("/health")
        async with httpx.AsyncClient(timeout=10.0) as client:
            try:
                resp = await client.get(url, headers=self._headers())
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:
                return {"status": "unreachable", "error": str(exc), "url": url}

    async def list_models(self) -> list[dict[str, Any]]:
        """Query /v1/models and return the list of model metadata objects."""
        url = self._endpoint("/v1/models")
        async with httpx.AsyncClient(timeout=15.0) as client:
            try:
                resp = await client.get(url, headers=self._headers())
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
    ) -> dict[str, Any]:
        """Send a /v1/chat/completions request with graceful fallback for reasoning_effort."""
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
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        timeout = httpx.Timeout(self.settings.timeout_seconds, connect=15.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await self._post_json(client, url, payload)
            # If a non-Basalt OpenAI-compatible backend rejects reasoning_effort, retry without it.
            if resp.status_code in (400, 422) and "reasoning_effort" in payload:
                body_lower = resp.text.lower()
                if "reasoning_effort" in body_lower or "unknown" in body_lower or "extra" in body_lower:
                    retry_payload = dict(payload)
                    retry_payload.pop("reasoning_effort", None)
                    resp = await self._post_json(client, url, retry_payload)

            if resp.status_code >= 400:
                raise LocalLLMError(f"Local LLM HTTP {resp.status_code} from {url}: {resp.text[:1500]}")

            try:
                data = resp.json()
            except Exception as exc:
                raise LocalLLMError(f"Invalid JSON response from {url}: {exc}") from exc

        if not isinstance(data, dict) or not data.get("choices"):
            raise LocalLLMError(f"Unexpected response shape from {url}: {str(data)[:800]}")
        return data

    async def _post_json(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict[str, Any],
    ) -> httpx.Response:
        try:
            return await client.post(url, headers=self._headers(), json=payload)
        except httpx.ConnectError as exc:
            raise LocalLLMError(
                f"Cannot connect to local LLM at {url}. Is your local server running? ({exc})"
            ) from exc
        except httpx.TimeoutException as exc:
            raise LocalLLMError(
                f"Request to local LLM at {url} timed out after {self.settings.timeout_seconds}s."
            ) from exc
        except Exception as exc:
            raise LocalLLMError(f"HTTP error talking to {url}: {exc}") from exc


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
