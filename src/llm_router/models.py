"""Shared types."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelSpec:
    """A model the router can send traffic to.

    ``capability`` is a 0-1 score used by the simulator and by rule-based
    routing; real deployments can set it from their own evals.
    """

    name: str
    provider: str
    input_cost_per_1k: float  # GBP per 1k input tokens
    output_cost_per_1k: float  # GBP per 1k output tokens
    capability: float
    median_latency_ms: float = 800.0

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return input_tokens / 1000 * self.input_cost_per_1k + output_tokens / 1000 * self.output_cost_per_1k


@dataclass
class Request:
    prompt: str
    tenant: str = "default"
    max_output_tokens: int = 400
    expect_json: bool = False
    metadata: dict = field(default_factory=dict)


@dataclass
class Completion:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    ok: bool = True  # the provider says the answer is complete and well-formed


@dataclass
class Result:
    text: str
    model: str | None
    cost: float
    latency_ms: float
    cached: bool = False
    attempts: int = 1
    policy_reason: str = ""
    blocked: str | None = None
    redactions: int = 0
    trace_id: str = ""


def estimate_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token in English)."""
    return max(1, len(text) // 4)
