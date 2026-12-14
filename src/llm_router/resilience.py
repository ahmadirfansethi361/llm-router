"""Retries, circuit breakers, rate limits and budgets.

Clocks and sleeps are injectable so tests and the benchmark run instantly.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TypeVar

from .providers.base import ProviderError

T = TypeVar("T")
Clock = Callable[[], float]
Sleep = Callable[[float], Awaitable[None]]


@dataclass
class RetryPolicy:
    max_attempts: int = 3
    base_delay_s: float = 0.2
    max_delay_s: float = 4.0
    jitter: float = 0.5

    def delay(self, attempt: int, rng: random.Random) -> float:
        d = min(self.max_delay_s, self.base_delay_s * 2 ** (attempt - 1))
        return d * (1 - self.jitter + rng.random() * self.jitter)


async def with_retries(
    fn: Callable[[], Awaitable[T]],
    policy: RetryPolicy,
    sleep: Sleep = asyncio.sleep,
    rng: random.Random | None = None,
) -> tuple[T, int]:
    """Run ``fn`` with exponential backoff. Returns (result, attempts). Re-raises the last error."""
    rng = rng or random.Random()
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return await fn(), attempt
        except ProviderError as e:
            if not e.retryable or attempt == policy.max_attempts:
                raise
            await sleep(policy.delay(attempt, rng))
    raise AssertionError("unreachable")


@dataclass
class CircuitBreaker:
    """closed -> (N consecutive failures) -> open -> (cooldown) -> half-open -> one trial call."""

    failure_threshold: int = 5
    cooldown_s: float = 30.0
    clock: Clock = time.monotonic
    state: str = "closed"
    failures: int = 0
    opened_at: float = 0.0

    def allow(self) -> bool:
        if self.state == "open" and self.clock() - self.opened_at >= self.cooldown_s:
            self.state = "half_open"
        return self.state != "open"

    def record_success(self) -> None:
        self.state, self.failures = "closed", 0

    def record_failure(self) -> None:
        self.failures += 1
        if self.state == "half_open" or self.failures >= self.failure_threshold:
            self.state, self.opened_at = "open", self.clock()


@dataclass
class TokenBucket:
    rate_per_s: float
    burst: float
    clock: Clock = time.monotonic
    tokens: float = -1.0
    updated: float = 0.0

    def take(self, n: float = 1.0) -> bool:
        now = self.clock()
        if self.tokens < 0:
            self.tokens, self.updated = self.burst, now
        self.tokens = min(self.burst, self.tokens + (now - self.updated) * self.rate_per_s)
        self.updated = now
        if self.tokens >= n:
            self.tokens -= n
            return True
        return False


@dataclass
class TenantLimits:
    requests_per_s: float = 20.0
    burst: int = 40
    monthly_budget_gbp: float | None = None


@dataclass
class Governor:
    """Per-tenant rate limiting and spend caps."""

    limits: dict[str, TenantLimits] = field(default_factory=dict)
    default: TenantLimits = field(default_factory=TenantLimits)
    clock: Clock = time.monotonic
    spent: dict[str, float] = field(default_factory=dict)
    _buckets: dict[str, TokenBucket] = field(default_factory=dict)

    def check(self, tenant: str) -> str | None:
        lim = self.limits.get(tenant, self.default)
        if lim.monthly_budget_gbp is not None and self.spent.get(tenant, 0.0) >= lim.monthly_budget_gbp:
            return "budget_exceeded"
        b = self._buckets.setdefault(tenant, TokenBucket(lim.requests_per_s, lim.burst, self.clock))
        return None if b.take() else "rate_limited"

    def charge(self, tenant: str, gbp: float) -> None:
        self.spent[tenant] = self.spent.get(tenant, 0.0) + gbp
