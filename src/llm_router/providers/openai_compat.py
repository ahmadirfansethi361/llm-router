"""Adapter for any OpenAI-compatible chat completions endpoint (OpenAI, Azure, vLLM, Ollama, ...)."""

from __future__ import annotations

import os
import time

from ..models import Completion, ModelSpec, Request
from .base import ProviderError


class OpenAICompatibleProvider:
    def __init__(self, name: str, base_url: str, api_key_env: str = "OPENAI_API_KEY", timeout_s: float = 30.0):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s

    async def complete(self, model: ModelSpec, request: Request) -> Completion:
        import httpx

        body = {
            "model": model.name,
            "messages": [{"role": "user", "content": request.prompt}],
            "max_tokens": request.max_output_tokens,
        }
        if request.expect_json:
            body["response_format"] = {"type": "json_object"}
        start = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                r = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {os.getenv(self.api_key_env, '')}"},
                    json=body,
                )
        except httpx.TimeoutException as e:
            raise ProviderError(f"{self.name}: timeout") from e
        except httpx.TransportError as e:
            raise ProviderError(f"{self.name}: {e}") from e
        if r.status_code == 429 or r.status_code >= 500:
            raise ProviderError(f"{self.name}: HTTP {r.status_code}")
        if r.status_code >= 400:
            raise ProviderError(f"{self.name}: HTTP {r.status_code} {r.text[:200]}", retryable=False)

        data = r.json()
        choice = data["choices"][0]
        usage = data.get("usage", {})
        return Completion(
            text=choice["message"]["content"] or "",
            model=model.name,
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            latency_ms=(time.perf_counter() - start) * 1000,
            ok=choice.get("finish_reason") in (None, "stop"),
        )
