"""A deterministic stand-in for real model APIs.

Each request carries a hidden difficulty in [0, 1] (the benchmark sets it; for
other text it is derived from a hash). A model answers correctly with
probability ``sigmoid(sharpness * (capability - difficulty))``, so strong models
handle hard prompts and cheap models are fine on easy ones. Latency follows a
log-normal around the model's median and grows with output length. Failures
(timeouts, 5xx) can be injected per provider to exercise retries and failover.

None of the numbers come from a real vendor. They exist so routing logic can be
tested and compared offline, repeatably and for free.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random

from ..models import Completion, ModelSpec, Request, estimate_tokens
from .base import ProviderError


def _seed(*parts: object) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def difficulty_of(request: Request) -> float:
    d = request.metadata.get("difficulty")
    if d is not None:
        return float(d)
    return (_seed(request.prompt) % 1000) / 1000


class SimulatedProvider:
    def __init__(self, name: str, failure_rate: float = 0.0, sharpness: float = 12.0, seed: int = 0) -> None:
        self.name = name
        self.failure_rate = failure_rate
        self.sharpness = sharpness
        self.seed = seed
        self.down = False  # set True to simulate a full outage
        self.calls = 0

    def p_correct(self, model: ModelSpec, request: Request) -> float:
        return 1 / (1 + math.exp(-self.sharpness * (model.capability - difficulty_of(request))))

    async def complete(self, model: ModelSpec, request: Request) -> Completion:
        self.calls += 1
        await asyncio.sleep(0)
        rid = request.metadata.get("id", request.prompt)
        attempt_rng = random.Random(_seed(self.seed, rid, model.name, self.calls))
        if self.down or attempt_rng.random() < self.failure_rate:
            raise ProviderError(f"{self.name}: 503 service unavailable")

        answer_rng = random.Random(_seed(self.seed, rid, model.name))  # same answer on retry
        correct = answer_rng.random() < self.p_correct(model, request)
        out_tokens = min(request.max_output_tokens, int(answer_rng.uniform(60, 320)))
        latency = model.median_latency_ms * math.exp(attempt_rng.gauss(0, 0.35)) * (0.6 + out_tokens / 400)
        text = request.metadata.get("gold", "ok") if correct else "a plausible but wrong answer"
        if request.expect_json:
            text = json.dumps({"answer": text}) if correct or answer_rng.random() < 0.5 else text
        return Completion(text, model.name, estimate_tokens(request.prompt), out_tokens, latency)
