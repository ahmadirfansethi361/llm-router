"""HTTP API. Run with: uvicorn llm_router.api:app

By default the router talks to the simulated providers so the service works out
of the box. Point ``LLM_ROUTER_CONFIG`` at a JSON file to use real endpoints:

    {
      "providers": {"openai": {"base_url": "https://api.openai.com/v1", "api_key_env": "OPENAI_API_KEY"}},
      "models": [
        {"name": "gpt-4o-mini", "provider": "openai", "input_cost_per_1k": 0.00012,
         "output_cost_per_1k": 0.00048, "capability": 0.55},
        {"name": "gpt-4o", "provider": "openai", "input_cost_per_1k": 0.002,
         "output_cost_per_1k": 0.008, "capability": 0.9}
      ]
    }
"""

from __future__ import annotations

import json
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .cache import SemanticCache
from .models import ModelSpec, Request
from .policy import LinUCBPolicy
from .providers import OpenAICompatibleProvider, SimulatedProvider
from .router import Router, default_models


def build_router() -> Router:
    path = os.getenv("LLM_ROUTER_CONFIG")
    if not path:
        models = default_models()
        providers = {p: SimulatedProvider(p) for p in {m.provider for m in models}}
    else:
        with open(path) as f:
            cfg = json.load(f)
        models = [ModelSpec(**m) for m in cfg["models"]]
        providers = {name: OpenAICompatibleProvider(name, **p) for name, p in cfg["providers"].items()}
    return Router(models, providers, policy=LinUCBPolicy(models), cache=SemanticCache())


app = FastAPI(title="llm-router", version="0.1.0")
router = build_router()


class RouteIn(BaseModel):
    prompt: str = Field(min_length=1, max_length=32_000)
    tenant: str = "default"
    max_output_tokens: int = Field(400, ge=1, le=8192)
    expect_json: bool = False


class FeedbackIn(BaseModel):
    trace_id: str
    quality: float = Field(ge=0.0, le=1.0)


@app.get("/health")
def health():
    return {"ok": True, "circuits": {p: b.state for p, b in router.breakers.items()}}


@app.post("/v1/route")
async def route(body: RouteIn):
    res = await router.complete(Request(body.prompt, body.tenant, body.max_output_tokens, body.expect_json))
    if res.blocked in ("rate_limited", "budget_exceeded"):
        raise HTTPException(429, res.blocked)
    if res.blocked and res.blocked.startswith("possible prompt injection"):
        raise HTTPException(400, res.blocked)
    if res.blocked:
        raise HTTPException(503, res.blocked)
    return {
        "text": res.text,
        "model": res.model,
        "cached": res.cached,
        "cost_gbp": round(res.cost, 6),
        "latency_ms": round(res.latency_ms, 1),
        "reason": res.policy_reason,
        "redactions": res.redactions,
        "trace_id": res.trace_id,
    }


@app.post("/v1/feedback")
def feedback(body: FeedbackIn):
    return {"trained": router.feedback(body.trace_id, body.quality)}


@app.get("/v1/stats")
def stats():
    s = router.tracer.summary()
    if router.cache is not None:
        s["cache_entries"] = len(router.cache)
    return s
