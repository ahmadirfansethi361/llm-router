"""Routing benchmark (offline, deterministic).

Replays a mixed workload through several routing policies against simulated
models and reports quality, cost and latency. A second run knocks one provider
offline mid-stream to measure failover.

The workload mimics a support-plus-engineering assistant: FAQs, extraction,
summaries, code fixes and design questions, each with a hidden difficulty. About
a fifth of requests are near-repeats of earlier ones (the cache's job).

Quality is graded by comparing the answer with the hidden gold answer, which is
what an offline grader or labelled eval set gives you in practice.

Usage: python bench/run_bench.py [--n 1500] [--seed 3] [--json]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_router import (  # noqa: E402
    AlwaysPolicy,
    DifficultyModel,
    LinUCBPolicy,
    Request,
    RetryPolicy,
    Router,
    RulesPolicy,
    SemanticCache,
    default_models,
    features,
)
from llm_router.providers import SimulatedProvider  # noqa: E402
from llm_router.tracing import percentile  # noqa: E402

ITEMS = ["headphones", "a laptop stand", "running shoes", "a desk lamp", "a phone case", "a backpack"]
TOPICS = ["a payments service", "a chat app", "an analytics pipeline", "a booking system", "a search API"]
LOREM = (
    "The quarterly report shows revenue grew while churn fell, but support tickets rose after the pricing change, "
    "and the team expects the new onboarding flow to reduce them next quarter."
)

CATEGORIES = [
    # (weight, difficulty range, templates)
    (
        0.30,
        (0.05, 0.30),
        [
            "hi, what are your opening hours?",
            "How do I reset my password?",
            "What's your refund policy for {item}?",
            "Thanks! Can I change the delivery address on order {n}?",
            "Do you ship {item} to Scotland?",
            "Where is my order {n}?",
            "Can I return {item} bought on {d} May?",
            "Is {item} back in stock in size {d}?",
        ],
    ),
    (
        0.20,
        (0.25, 0.50),
        [
            "Extract the invoice number, date and total as JSON from: INV-{n} dated 0{d}/11/2026, total £{t}.",
            "Pull the customer's name and order id out of this email: 'Hi, it's Sam, order {n} hasn't arrived.'",
        ],
    ),
    (
        0.20,
        (0.35, 0.60),
        [
            "Summarise this in two sentences (ticket {n}): " + LOREM,
            "Give me {d} bullet points from: " + LOREM,
            "Summarise call notes {n} for the account manager: customer wants a discount on {item}.",
        ],
    ),
    (
        0.15,
        (0.55, 0.85),
        [
            "Fix the bug in this function:\n```python\ndef mean(xs):\n    return sum(xs) / len(xs) - {n}\n```",
            "Write a SQL query: SELECT the top {d} customers by revenue per month, handling ties.",
            "Refactor this class to remove the race condition in the cache (stack trace attached).",
        ],
    ),
    (
        0.15,
        (0.65, 0.95),
        [
            "Design the architecture for {topic} at 10k requests/s and compare the trade-offs step by step.",
            "Why might p95 latency double after a deploy in {topic}? Analyse likely causes and plan the debug.",
            "What is the probability that at least 2 of {d} independent services fail if each fails 1% of the time? Prove it.",
        ],
    ),
]


def make_workload(n: int, seed: int) -> list[Request]:
    rng = random.Random(seed)
    weights = [c[0] for c in CATEGORIES]
    reqs: list[Request] = []
    by_prompt: dict[str, Request] = {}  # the same question always has the same answer and difficulty
    for i in range(n):
        if reqs and rng.random() < 0.2:
            base = rng.choice(reqs)
            prompt = base.prompt.rstrip("?.!") if rng.random() < 0.5 else base.prompt.lower()
            meta = dict(base.metadata, id=f"r{i}")
            reqs.append(Request(prompt, expect_json=base.expect_json, metadata=meta))
            continue
        _, (lo, hi), templates = rng.choices(CATEGORIES, weights)[0]
        prompt = rng.choice(templates).format(
            item=rng.choice(ITEMS),
            topic=rng.choice(TOPICS),
            n=rng.randint(100, 999),
            d=rng.randint(2, 9),
            t=rng.randint(10, 900),
        )
        seen = by_prompt.get(prompt)
        meta = (
            dict(seen.metadata, id=f"r{i}")
            if seen
            else {"id": f"r{i}", "difficulty": rng.uniform(lo, hi), "gold": f"gold-{i}"}
        )
        reqs.append(Request(prompt, expect_json="as JSON" in prompt, metadata=meta))
        by_prompt.setdefault(prompt, reqs[-1])
    return reqs


async def _no_sleep(_: float) -> None:
    return None


def build(
    policy_name: str, models, train: list[Request], cache: bool = False, failover: bool = True, resilient: bool = True
):
    providers = {
        "provider_a": SimulatedProvider("provider_a", failure_rate=0.02, seed=1),
        "provider_b": SimulatedProvider("provider_b", failure_rate=0.02, seed=2),
    }
    by = {m.name: m for m in models}
    if policy_name.startswith("always-"):
        policy = AlwaysPolicy(by[policy_name.split("-", 1)[1]])
    elif policy_name == "rules":
        policy = RulesPolicy()
    elif policy_name == "rules-fitted":
        dm = DifficultyModel()
        dm.fit([features(r) for r in train], [r.metadata["difficulty"] for r in train])
        policy = RulesPolicy(dm)
    else:
        policy = LinUCBPolicy(models)
    router = Router(
        models, providers, policy=policy, cache=SemanticCache() if cache else None, failover=failover, sleep=_no_sleep
    )
    if not resilient:  # one attempt, no circuit breaker, no failover
        router.retry = RetryPolicy(max_attempts=1)
        for b in router.breakers.values():
            b.failure_threshold = 10**9
    router.governor.default.requests_per_s = 1e9
    router.governor.default.burst = 10**9
    return router, providers


async def run(router: Router, reqs: list[Request], providers=None, outage: tuple[int, int] | None = None) -> dict:
    rows = []
    for i, r in enumerate(reqs):
        if outage and providers:
            providers["provider_a"].down = outage[0] <= i < outage[1]
        res = await router.complete(r)
        good = 1.0 if (res.text and r.metadata["gold"] in res.text) else 0.0
        router.feedback(res.trace_id, good)
        rows.append((good, res.cost, res.latency_ms, res.cached, res.blocked is not None))
    return rows


def summarise(rows, large_cost: float | None = None) -> dict:
    q = sum(r[0] for r in rows) / len(rows)
    cost = sum(r[1] for r in rows)
    lat = [r[2] for r in rows if not r[4]]
    out = {
        "quality": round(q, 4),
        "cost_gbp_per_1k": round(cost / len(rows) * 1000, 4),
        "p50_ms": round(percentile(lat, 0.5)),
        "p95_ms": round(percentile(lat, 0.95)),
        "cache_hit_rate": round(sum(r[3] for r in rows) / len(rows), 3),
        "failed": sum(r[4] for r in rows),
    }
    if large_cost:
        out["cost_vs_large"] = round(cost / len(rows) * 1000 / large_cost, 3)
    return out


async def main_async(n: int, seed: int) -> dict:
    models = default_models()
    reqs = make_workload(n, seed)
    train = [r for r in reqs[:300] if "difficulty" in r.metadata]

    results: dict[str, dict] = {}
    for name, cache in [
        ("always-small", False),
        ("always-medium", False),
        ("always-large", False),
        ("rules", False),
        ("rules-fitted", False),
        ("bandit", False),
        ("bandit+cache", True),
    ]:
        router, _ = build(name.replace("+cache", ""), models, train, cache=cache)
        rows = await run(router, reqs)
        results[name] = {"all": rows, "steady": rows[300:]}

    large = summarise(results["always-large"]["all"])["cost_gbp_per_1k"]
    table = {k: summarise(v["all"], large) for k, v in results.items()}
    steady = {
        k: summarise(v["steady"], summarise(results["always-large"]["steady"])["cost_gbp_per_1k"])
        for k, v in results.items()
    }

    outage = (int(n * 0.4), int(n * 0.55))
    resilience = {}
    for label, failover, resilient in [("full", True, True), ("no failover", False, True), ("none", False, False)]:
        router, providers = build("bandit", models, train, failover=failover, resilient=resilient)
        rows = await run(router, reqs, providers, outage)
        resilience[label] = summarise(rows[outage[0] : outage[1]])
    return {"n": n, "seed": seed, "all": table, "after_warmup": steady, "outage_window": resilience, "outage": outage}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    r = asyncio.run(main_async(a.n, a.seed))
    if a.json:
        print(json.dumps(r, indent=2))
        return
    print(f"{r['n']} requests, seed {r['seed']}. Steady state = requests 301-{r['n']} (after the bandit's warm-up).\n")
    hdr = f"{'policy':16}{'quality':>9}{'£ / 1k req':>12}{'vs large':>10}{'p50 ms':>9}{'p95 ms':>9}{'cache':>8}"
    print(hdr)
    for k, v in r["after_warmup"].items():
        print(
            f"{k:16}{v['quality']:>9.1%}{v['cost_gbp_per_1k']:>12.3f}{v['cost_vs_large']:>10.0%}"
            f"{v['p50_ms']:>9}{v['p95_ms']:>9}{v['cache_hit_rate']:>8.0%}"
        )
    o = r["outage"]
    print(f"\nprovider_a offline for requests {o[0] + 1}-{o[1]} (bandit policy). Resilience:")
    for k, v in r["outage_window"].items():
        print(f"  {k:13} quality {v['quality']:.1%}, failed requests {v['failed']}, p95 {v['p95_ms']} ms")


if __name__ == "__main__":
    main()
