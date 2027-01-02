"""ModelClient protocol and loopback-only local model runtime adapters.

Supports:
  1. 'http' — any OpenAI-compatible local endpoint on 127.0.0.1 / localhost
     (Ollama, llama.cpp server, or EduPulse Inference standalone server).
  2. 'edupulse_local' — in-process EduPulse Inference engine (no network calls).
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from app.config import Settings, assert_loopback_url, settings as default_settings


@dataclass
class Completion:
    text: str
    raw: Any = None


class LocalModelError(RuntimeError):
    """Raised when the local model runtime cannot be reached or returns invalid output."""


class ModelClient(Protocol):
    async def complete(
        self, messages: list[dict[str, str]], *, temperature: float = 0.2
    ) -> Completion:
        """Send messages to the configured local model runtime."""
        ...


class LocalOpenAICompatClient:
    """Adapter for local OpenAI-compatible /v1/chat/completions endpoints."""

    def __init__(
        self,
        base_url: str,
        model_name: str,
        timeout_seconds: float = 90.0,
    ) -> None:
        self.base_url = assert_loopback_url(base_url, "MODEL_BASE_URL")
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds

    async def complete(
        self, messages: list[dict[str, str]], *, temperature: float = 0.2
    ) -> Completion:
        url = f"{self.base_url}/v1/chat/completions"
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
            "response_format": {"type": "json_object"},
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(url, json=payload)
                if response.status_code == 400 and "response_format" in response.text.lower():
                    payload.pop("response_format", None)
                    response = await client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
                text = data["choices"][0]["message"]["content"]
                if not isinstance(text, str):
                    raise TypeError("Model content was not text")
                return Completion(text=text, raw=data)
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise LocalModelError(
                f"Local model request failed at {self.base_url} (model={self.model_name}): {exc}"
            ) from exc

    async def health(self) -> dict[str, Any]:
        """Check whether the loopback runtime responds without sending user data."""
        for path in ("/api/tags", "/v1/models", "/health"):
            try:
                async with httpx.AsyncClient(timeout=2.5) as client:
                    resp = await client.get(f"{self.base_url}{path}")
                    if resp.status_code < 400:
                        return {"reachable": True, "endpoint": path, "base_url": self.base_url}
            except httpx.HTTPError:
                continue
        return {"reachable": False, "base_url": self.base_url}


class EduPulseInProcessClient:
    """In-process adapter calling EduPulse Inference directly (zero network)."""

    def __init__(self, model_path: str = "") -> None:
        from edupulse_inference.engine import EduPulseInferenceEngine

        self.engine = EduPulseInferenceEngine.from_checkpoint_or_demo(model_path or None)

    async def complete(
        self, messages: list[dict[str, str]], *, temperature: float = 0.2
    ) -> Completion:
        text = await asyncio.to_thread(self.engine.chat, messages, temperature=temperature)
        return Completion(text=text, raw={"backend": "edupulse_local", "mode": self.engine.mode})

    async def health(self) -> dict[str, Any]:
        return {
            "reachable": True,
            "backend": "edupulse_local",
            "mode": self.engine.mode,
        }


def build_model_client(cfg: Settings | None = None) -> ModelClient:
    active = cfg or default_settings
    if active.model_backend == "edupulse_local":
        return EduPulseInProcessClient(model_path=active.edupulse_model_path)
    return LocalOpenAICompatClient(
        base_url=active.model_base_url,
        model_name=active.model_name,
        timeout_seconds=active.model_timeout_seconds,
    )
