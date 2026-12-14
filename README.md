# llm-router

A cost-aware gateway for LLM traffic. Each request goes to the cheapest model that can handle it, near-repeats are served from a semantic cache, provider outages fail over automatically, and every call is traced with its cost, latency and the reason for the routing decision.

```text
request -> rate limit / budget -> redact PII, screen injection -> semantic cache
        -> policy picks a model -> retries + circuit breaker + failover -> JSON check / escalate
        -> charge tenant, trace, (later) feedback trains the policy and admits the answer to the cache
```

## Results

Offline benchmark in [`bench/run_bench.py`](bench/run_bench.py): 1,500 requests from a support-plus-engineering assistant (FAQs, extraction, summaries, code fixes, design questions). Each request has a hidden difficulty and a gold answer, and about a fifth are near-repeats. Three simulated models, small, medium and large, with prices and latencies in a realistic ratio. Figures are for requests 301 to 1,500, after the bandit's warm-up.

| Policy | Quality | £ per 1k requests | Cost vs large | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always small | 53.8% | 0.109 | 4% | 481 ms | 952 ms |
| Always medium | 79.2% | 0.633 | 20% | 839 ms | 1,573 ms |
| Always large | 93.9% | 3.109 | 100% | 1,563 ms | 2,885 ms |
| Hand-written rules | 66.8% | 0.638 | 20% | 620 ms | 1,974 ms |
| Rules fitted on 300 labelled requests | 91.0% | 1.196 | 38% | 848 ms | 2,339 ms |
| **Bandit (learns from feedback only)** | **91.9%** | **1.358** | **44%** | 1,001 ms | 2,367 ms |
| **Bandit + semantic cache** | **98.2%** | **0.391** | **13%** | 2 ms | 1,464 ms |

On seeds 1 to 3, the bandit stays within 2 to 4 points of always using the large model, at 43 to 44% of the cost. With the cache, cost falls to 12 to 13% of the large model and the median request never reaches a model.

Points to read alongside the table:

- **Fitted rules vs bandit:** rules fitted to labelled difficulty data are as good as the bandit and slightly cheaper. The bandit's advantage is that it needs no labels, only feedback, and it keeps adapting when models or traffic change.
- **Why cached quality beats the large model:** answers only enter the cache after positive feedback, and the benchmark's feedback is a perfect grader. With noisier feedback, expect cached quality to sit closer to the bandit's.
- **Cache hit rate:** the 60% hit rate reflects how repetitive this workload is. Your traffic will differ.
- **Simulated models:** the models are simulated, so these numbers test the routing logic, not any vendor. The real-provider adapter is included for live traffic.

**Outage drill:** provider_a, which serves the small and large models, goes offline for 225 requests mid-stream.

| Resilience | Failed requests | Quality in window |
| --- | ---: | ---: |
| Retries + circuit breaker + failover | 0 | 78.2% |
| Retries + circuit breaker, no failover | 5 | 78.2% |
| None | 68 | 66.2% |

The circuit breaker alone limits the damage to the 5 requests it takes to trip. Failover catches those too.

## What's inside

| Module | What it does |
| --- | --- |
| `policy.py` | `AlwaysPolicy`, `RulesPolicy` (difficulty estimate -> cheapest capable model) and `LinUCBPolicy`, a contextual bandit with Sherman-Morrison updates. Its reward is learned quality minus a cost penalty, and `cost_weight` sets the trade-off. |
| `cache.py` | Semantic cache: exact hash hits, then cosine similarity over word and character-trigram embeddings. Scoped per tenant, with TTL and LRU eviction. It refuses to match prompts with different numbers, so "order 123" never gets order 456's answer. |
| `resilience.py` | Exponential backoff with jitter, retryable vs fatal errors, a circuit breaker (closed, open, half-open), per-tenant token-bucket rate limits and monthly spend caps. |
| `guardrails.py` | Redacts emails, UK phone numbers, Luhn-valid card numbers, NI numbers and IBANs before a prompt leaves your network. Screens for common prompt-injection phrasing and validates JSON output. |
| `router.py` | Wires it all together. On failure it fails over to another provider. When JSON was requested and the answer isn't valid JSON, it escalates once to a stronger model. |
| `tracing.py` | A trace per request (model, reason, cost, latency, attempts, fallbacks, redactions, quality) with p50/p95 and per-model summaries. Optional SQLite sink. |
| `providers/` | An `OpenAICompatibleProvider` for OpenAI, Azure, vLLM, Ollama or any compatible API, and the deterministic `SimulatedProvider` used in tests and the benchmark. |

## Use it

```python
import asyncio

from llm_router import LinUCBPolicy, Request, Router, SemanticCache, default_models
from llm_router.providers import SimulatedProvider

models = default_models()
providers = {"provider_a": SimulatedProvider("provider_a"), "provider_b": SimulatedProvider("provider_b")}
router = Router(models, providers, policy=LinUCBPolicy(models), cache=SemanticCache())


async def main():
    res = await router.complete(Request("Where is my order 4471?", tenant="acme"))
    print(res.model, res.cost, res.policy_reason)
    router.feedback(res.trace_id, quality=1.0)  # grader score or user rating, 0-1
    print(router.tracer.summary())


asyncio.run(main())
```

### HTTP API

```bash
pip install -e ".[api]"
uvicorn llm_router.api:app
```

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/v1/route` | route a prompt; returns text, model, cost, latency, reason, trace id |
| POST | `/v1/feedback` | `{trace_id, quality}` trains the policy and admits good answers to the cache |
| GET | `/v1/stats` | cost, p50/p95, cache hit rate, traffic per model, fallbacks |
| GET | `/health` | liveness plus circuit-breaker state per provider |

The service starts on simulated providers. Set `LLM_ROUTER_CONFIG` to a JSON file listing real providers and models, as shown in `api.py`, to route live traffic. Rate-limited and over-budget tenants get HTTP 429, and blocked prompts get 400.

## Development

```bash
make install   # editable install with dev and api extras
make test      # 26 tests
make lint      # ruff
make bench     # the benchmark above, about 2 seconds
```

The core has no runtime dependencies. FastAPI and httpx are only needed for the API and live providers.

## Limits

- The difficulty features are keyword and length signals. A small trained classifier on your own traffic will do better.
- The injection screen catches common copy-paste attacks, not a determined adversary. Treat it as one layer.
- The policy, cache and breakers live in process memory. For several instances, move cache and counters to Redis.
- Token counts for the simulator are estimated at about 4 characters per token. Live providers report real usage.

## License

MIT
