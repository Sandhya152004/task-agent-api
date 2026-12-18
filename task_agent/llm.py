"""Minimal client for any OpenAI-compatible API (OpenAI, AI Proxy, Gemini, Groq, local servers)."""

from __future__ import annotations

from typing import Any

import httpx

from .config import Settings, get_settings


class LLMError(RuntimeError):
    """Raised when the LLM provider is missing or returns an error."""


class LLMClient:
    def __init__(self, settings: Settings | None = None, timeout: float = 90.0):
        self.settings = settings or get_settings()
        self.timeout = timeout

    def _post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.settings.llm_api_key:
            raise LLMError("No LLM API key configured. Set LLM_API_KEY (or OPENAI_API_KEY) in your environment.")
        url = f"{self.settings.llm_base_url}/{endpoint}"
        headers = {"Authorization": f"Bearer {self.settings.llm_api_key}"}
        try:
            response = httpx.post(url, json=payload, headers=headers, timeout=self.timeout)
        except httpx.HTTPError as exc:
            raise LLMError(f"Could not reach the LLM provider: {exc}") from exc
        if response.status_code >= 400:
            raise LLMError(f"LLM provider returned HTTP {response.status_code}: {response.text[:300]}")
        return response.json()

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Return the assistant message (may contain ``tool_calls``)."""
        payload: dict[str, Any] = {"model": self.settings.llm_model, "messages": messages, "temperature": 0}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        data = self._post("chat/completions", payload)
        try:
            return data["choices"][0]["message"]
        except (KeyError, IndexError) as exc:
            raise LLMError(f"Unexpected chat response: {str(data)[:300]}") from exc

    def complete(self, prompt: str, *, system: str | None = None, image_data_url: str | None = None) -> str:
        """Single-turn text answer; optionally attach an image (vision models)."""
        content: Any = prompt
        if image_data_url:
            content = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image_data_url}},
            ]
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
        return (self.chat(messages).get("content") or "").strip()

    def transcribe(self, audio: bytes, filename: str) -> str:
        """Speech-to-text via the OpenAI-compatible /audio/transcriptions endpoint."""
        if not self.settings.llm_api_key:
            raise LLMError("No LLM API key configured.")
        try:
            response = httpx.post(
                f"{self.settings.llm_base_url}/audio/transcriptions",
                headers={"Authorization": f"Bearer {self.settings.llm_api_key}"},
                data={"model": self.settings.transcription_model},
                files={"file": (filename, audio)},
                timeout=self.timeout,
            )
        except httpx.HTTPError as exc:
            raise LLMError(f"Could not reach the LLM provider: {exc}") from exc
        if response.status_code >= 400:
            raise LLMError(f"Transcription failed: HTTP {response.status_code}: {response.text[:300]}")
        return response.json().get("text", "")

    def embed(self, texts: list[str]) -> list[list[float]]:
        data = self._post("embeddings", {"model": self.settings.embedding_model, "input": texts})
        try:
            rows = sorted(data["data"], key=lambda r: r.get("index", 0))
            return [row["embedding"] for row in rows]
        except (KeyError, TypeError) as exc:
            raise LLMError(f"Unexpected embeddings response: {str(data)[:300]}") from exc
