"""Routing policies: which model should answer this request?

* ``AlwaysPolicy``  - one fixed model (the usual default).
* ``RulesPolicy``   - estimated difficulty -> cheapest model whose capability clears it.
* ``LinUCBPolicy``  - a contextual bandit that learns, per model, how often it
  succeeds on requests that look like this one, and trades that off against
  cost. It keeps exploring a little, so it adapts when a model or the traffic
  changes.

All policies see the same request features, built by ``features``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from .models import ModelSpec, Request, estimate_tokens

_CODE = re.compile(r"```|\bdef |\bclass |\bfunction\b|\bSELECT\b|\bregex\b|\bstack trace\b|\bbug\b|\brefactor", re.I)
_MATH = re.compile(r"\d+\s*[-+*/^]\s*\d+|\bprove\b|\bderivative\b|\bintegral\b|\bprobability\b|\bequation\b", re.I)
_REASON = re.compile(
    r"\b(why|compare|trade-?offs?|design|architecture|plan|analy[sz]e|evaluate|step by step|strategy|debug)\b", re.I
)
_STEPS = re.compile(r"(?m)^\s*(?:\d+[.)]|[-*])\s+")
_SIMPLE = re.compile(r"\b(hi|hello|thanks|thank you|opening hours|reset my password|refund policy|what time)\b", re.I)

FEATURE_NAMES = ["bias", "length", "code", "math", "reasoning", "steps", "json", "simple"]


def features(req: Request) -> list[float]:
    p = req.prompt
    return [
        1.0,
        min(1.0, math.log1p(estimate_tokens(p)) / math.log1p(2000)),
        1.0 if _CODE.search(p) else 0.0,
        1.0 if _MATH.search(p) else 0.0,
        min(1.0, len(_REASON.findall(p)) / 2),
        min(1.0, len(_STEPS.findall(p)) / 4),
        1.0 if req.expect_json else 0.0,
        1.0 if _SIMPLE.search(p) else 0.0,
    ]


@dataclass
class DifficultyModel:
    """Linear difficulty estimate in [0, 1]. Ships with hand-set weights; ``fit`` learns them from labelled traffic."""

    weights: list[float] = field(default_factory=lambda: [0.15, 0.35, 0.3, 0.3, 0.2, 0.15, 0.05, -0.25])

    def predict(self, x: Sequence[float]) -> float:
        return max(0.0, min(1.0, sum(w * v for w, v in zip(self.weights, x, strict=True))))

    def fit(self, xs: Sequence[Sequence[float]], ys: Sequence[float], epochs: int = 300, lr: float = 0.1) -> None:
        w = list(self.weights)
        for _ in range(epochs):
            for x, y in zip(xs, ys, strict=True):
                err = sum(a * b for a, b in zip(w, x, strict=True)) - y
                w = [wi - lr * err * xi for wi, xi in zip(w, x, strict=True)]
        self.weights = w


@dataclass
class Choice:
    model: ModelSpec
    reason: str
    x: list[float]


class AlwaysPolicy:
    def __init__(self, model: ModelSpec) -> None:
        self.model = model

    def choose(self, req: Request, models: Sequence[ModelSpec]) -> Choice:
        return Choice(self.model, f"always {self.model.name}", features(req))

    def update(self, choice: Choice, quality: float, cost: float) -> None:
        pass


class RulesPolicy:
    def __init__(self, difficulty: DifficultyModel | None = None, margin: float = 0.1) -> None:
        self.difficulty = difficulty or DifficultyModel()
        self.margin = margin

    def choose(self, req: Request, models: Sequence[ModelSpec]) -> Choice:
        x = features(req)
        d = self.difficulty.predict(x)
        ranked = sorted(models, key=lambda m: m.cost(1000, 300))
        pick = next((m for m in ranked if m.capability >= d + self.margin), max(models, key=lambda m: m.capability))
        return Choice(pick, f"difficulty {d:.2f} -> {pick.name}", x)

    def update(self, choice: Choice, quality: float, cost: float) -> None:
        pass


class _Arm:
    def __init__(self, d: int, prior: float) -> None:
        self.A_inv = [[1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]
        self.b = [0.0] * d
        self.b[0] = prior  # optimistic start on the bias term
        self.n = 0

    def theta(self) -> list[float]:
        return [sum(r[j] * self.b[j] for j in range(len(self.b))) for r in self.A_inv]

    def width(self, x: Sequence[float]) -> float:
        Ax = [sum(r[j] * x[j] for j in range(len(x))) for r in self.A_inv]
        return math.sqrt(max(0.0, sum(a * b for a, b in zip(x, Ax, strict=True))))

    def update(self, x: Sequence[float], reward: float) -> None:
        # Sherman-Morrison: (A + x x^T)^-1 = A^-1 - (A^-1 x x^T A^-1) / (1 + x^T A^-1 x)
        Ax = [sum(r[j] * x[j] for j in range(len(x))) for r in self.A_inv]
        denom = 1.0 + sum(a * b for a, b in zip(x, Ax, strict=True))
        d = len(x)
        self.A_inv = [[self.A_inv[i][j] - Ax[i] * Ax[j] / denom for j in range(d)] for i in range(d)]
        self.b = [bi + reward * xi for bi, xi in zip(self.b, x, strict=True)]
        self.n += 1


class LinUCBPolicy:
    """Reward = quality - cost_weight * (cost / most expensive model's cost for the same request)."""

    def __init__(self, models: Sequence[ModelSpec], alpha: float = 0.5, cost_weight: float = 0.3) -> None:
        self.alpha = alpha
        self.cost_weight = cost_weight
        self.arms = {m.name: _Arm(len(FEATURE_NAMES), prior=0.5) for m in models}
        self._max_cost = max(m.cost(1000, 300) for m in models)

    def _norm_cost(self, m: ModelSpec) -> float:
        return m.cost(1000, 300) / self._max_cost

    def choose(self, req: Request, models: Sequence[ModelSpec]) -> Choice:
        x = features(req)
        best, best_score, detail = None, -math.inf, ""
        for m in models:
            arm = self.arms[m.name]
            est = sum(t * v for t, v in zip(arm.theta(), x, strict=True))
            score = est + self.alpha * arm.width(x) - self.cost_weight * self._norm_cost(m)
            if score > best_score:
                best, best_score, detail = m, score, f"est quality {est:.2f}"
        return Choice(best, f"bandit {best.name} ({detail})", x)

    def update(self, choice: Choice, quality: float, cost: float) -> None:
        self.arms[choice.model.name].update(choice.x, quality)
