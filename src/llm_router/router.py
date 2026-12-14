"""The request path.

    governor (rate limit, budget)
      -> guardrails (redact PII, screen injection)
      -> semantic cache
      -> policy picks a model (skipping providers whose circuit is open)
      -> call with retries; on failure fail over to the next model
      -> if JSON was requested and the answer isn't valid JSON, escalate once
      -> charge, cache, trace

Quality feedback (a grader score, a thumbs up, a downstream check) arrives
later through ``feedback(trace_id, quality)``. It trains the policy and, by
default, is what admits an answer to the cache: a wrong answer served from cache
is wrong for everyone who asks, so only answers rated good are reused. Set
``cache_after_feedback=False`` to cache immediately when you have no feedback loop.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Mapping, Sequence

from .cache import SemanticCache
from .guardrails import check_input, valid_json
from .models import Completion, ModelSpec, Request, Result
from .policy import Choice, RulesPolicy
from .providers.base import Provider, ProviderError
from .resilience import CircuitBreaker, Governor, RetryPolicy, with_retries
from .tracing import Trace, Tracer


class Router:
    def __init__(
        self,
        models: Sequence[ModelSpec],
        providers: Mapping[str, Provider],
        policy=None,
        cache: SemanticCache | None = None,
        governor: Governor | None = None,
        retry: RetryPolicy | None = None,
        tracer: Tracer | None = None,
        failover: bool = True,
        redact_pii: bool = True,
        block_injection: bool = True,
        cache_after_feedback: bool = True,
        clock=time.monotonic,
        sleep=asyncio.sleep,
        seed: int = 0,
    ) -> None:
        self.models = list(models)
        self.providers = dict(providers)
        self.policy = policy or RulesPolicy()
        self.cache = cache
        self.governor = governor or Governor(clock=clock)
        self.retry = retry or RetryPolicy()
        self.tracer = tracer or Tracer()
        self.failover = failover
        self.redact_pii = redact_pii
        self.block_injection = block_injection
        self.cache_after_feedback = cache_after_feedback
        self.breakers = {p: CircuitBreaker(clock=clock) for p in self.providers}
        self._sleep = sleep
        self._rng = random.Random(seed)
        self._pending: dict[str, Choice] = {}
        self._to_cache: dict[str, tuple[str, str, str]] = {}

    # ------------------------------------------------------------------ main
    async def complete(self, req: Request) -> Result:
        block = self.governor.check(req.tenant)
        if block:
            return self._blocked(req, block)

        g = check_input(req.prompt, block_injection=self.block_injection)
        if g.blocked:
            return self._blocked(req, g.blocked, redactions=g.redaction_count)
        if self.redact_pii and g.redaction_count:
            req = Request(g.text, req.tenant, req.max_output_tokens, req.expect_json, req.metadata)

        if self.cache is not None:
            hit = self.cache.get(req.tenant, req.prompt)
            if hit:
                t = Trace(req.tenant, None, f"cache (sim {hit[1]:.2f})", 0.0, 2.0, cached=True)
                self.tracer.record(t)
                return Result(hit[0], None, 0.0, 2.0, cached=True, attempts=0, policy_reason=t.reason, trace_id=t.id)

        available = [m for m in self.models if self.breakers[m.provider].allow()] or self.models
        choice = self.policy.choose(req, available)
        order = [choice.model] + (self._fallbacks(choice.model, available) if self.failover else [])

        backoff = [0.0]

        async def counting_sleep(s: float) -> None:
            backoff[0] += s
            await self._sleep(s)

        completion, attempts, used, fallbacks, latency = None, 0, None, 0, 0.0
        for i, model in enumerate(order):
            breaker = self.breakers[model.provider]
            if i > 0 and not breaker.allow():
                continue
            try:
                completion, n = await with_retries(
                    lambda m=model: self.providers[m.provider].complete(m, req), self.retry, counting_sleep, self._rng
                )
                attempts += n
                latency += completion.latency_ms
                breaker.record_success()
                used, fallbacks = model, i
                break
            except ProviderError:
                attempts += self.retry.max_attempts
                latency += 1000.0  # time spent on a failed attempt chain (timeout budget)
                breaker.record_failure()

        latency += backoff[0] * 1000
        if completion is None:
            t = Trace(req.tenant, None, choice.reason, 0.0, latency, attempts=attempts, blocked="all_providers_failed")
            self.tracer.record(t)
            return Result("", None, 0.0, latency, attempts=attempts, blocked=t.blocked, trace_id=t.id)

        cost = used.cost(completion.input_tokens, completion.output_tokens)
        if req.expect_json and not valid_json(completion.text):
            stronger = [m for m in available if m.capability > used.capability]
            if stronger:
                m = min(stronger, key=lambda m: m.capability)
                try:
                    c2, n = await with_retries(
                        lambda: self.providers[m.provider].complete(m, req), self.retry, counting_sleep, self._rng
                    )
                    attempts += n
                    latency += c2.latency_ms
                    cost += m.cost(c2.input_tokens, c2.output_tokens)
                    completion, used = c2, m
                except ProviderError:
                    pass

        self.governor.charge(req.tenant, cost)
        cache_entry = (req.tenant, req.prompt, completion.text)
        if self.cache is not None and completion.ok and not self.cache_after_feedback:
            self.cache.put(*cache_entry)
        if used is not choice.model:
            choice = Choice(used, choice.reason + f" -> {used.name}", choice.x)
        t = Trace(
            req.tenant,
            used.name,
            choice.reason,
            cost,
            latency,
            attempts=attempts,
            fallbacks=fallbacks,
            redactions=g.redaction_count,
        )
        self.tracer.record(t)
        self._pending[t.id] = choice
        if self.cache is not None and completion.ok and self.cache_after_feedback:
            self._to_cache[t.id] = cache_entry
        return Result(
            completion.text,
            used.name,
            cost,
            latency,
            attempts=attempts,
            policy_reason=choice.reason,
            redactions=g.redaction_count,
            trace_id=t.id,
        )

    def feedback(self, trace_id: str, quality: float) -> bool:
        """Report how good an answer was (0-1). Trains the policy; returns False for unknown or cached traces."""
        choice = self._pending.pop(trace_id, None)
        entry = self._to_cache.pop(trace_id, None)
        if entry and quality >= 0.5 and self.cache is not None:
            self.cache.put(*entry)  # only answers someone vouched for get reused
        t = self.tracer.get(trace_id)
        if t:
            t.quality = quality
        if choice is None:
            return False
        self.policy.update(choice, quality, t.cost if t else 0.0)
        return True

    # --------------------------------------------------------------- helpers
    def _fallbacks(self, chosen: ModelSpec, available: Sequence[ModelSpec]) -> list[ModelSpec]:
        """Prefer another provider at similar or higher capability, cheapest first."""
        rest = [m for m in available if m.name != chosen.name]
        return sorted(
            rest, key=lambda m: (m.provider == chosen.provider, m.capability < chosen.capability, m.cost(1000, 300))
        )

    def _blocked(self, req: Request, reason: str, redactions: int = 0) -> Result:
        t = Trace(req.tenant, None, "blocked", 0.0, 0.0, blocked=reason, redactions=redactions)
        self.tracer.record(t)
        return Result("", None, 0.0, 0.0, attempts=0, blocked=reason, redactions=redactions, trace_id=t.id)


def default_models() -> list[ModelSpec]:
    """An illustrative three-tier catalogue. Prices are placeholders; set your own."""
    return [
        ModelSpec("small", "provider_a", 0.00012, 0.0005, capability=0.45, median_latency_ms=450),
        ModelSpec("medium", "provider_b", 0.0008, 0.0032, capability=0.70, median_latency_ms=800),
        ModelSpec("large", "provider_a", 0.004, 0.016, capability=0.92, median_latency_ms=1500),
    ]


__all__ = ["Router", "default_models", "Completion"]
