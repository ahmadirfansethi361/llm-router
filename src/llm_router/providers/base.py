"""Provider interface and errors."""

from __future__ import annotations

from typing import Protocol

from ..models import Completion, ModelSpec, Request


class ProviderError(Exception):
    """Raised for failures worth retrying or failing over (timeouts, 5xx, rate limits)."""

    def __init__(self, message: str, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


class Provider(Protocol):
    name: str

    async def complete(self, model: ModelSpec, request: Request) -> Completion: ...
