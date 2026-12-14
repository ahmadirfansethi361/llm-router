"""Per-request traces and summary stats."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass, field


@dataclass
class Trace:
    tenant: str
    model: str | None
    reason: str
    cost: float
    latency_ms: float
    cached: bool = False
    attempts: int = 0
    fallbacks: int = 0
    blocked: str | None = None
    redactions: int = 0
    quality: float | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


class Tracer:
    def __init__(self, path: str | None = None, keep: int = 50_000) -> None:
        self.traces: list[Trace] = []
        self.keep = keep
        self._db = None
        self._lock = threading.Lock()
        if path:
            self._db = sqlite3.connect(path, check_same_thread=False)
            self._db.execute("CREATE TABLE IF NOT EXISTS traces (id TEXT PRIMARY KEY, row TEXT)")

    def record(self, t: Trace) -> None:
        with self._lock:
            self.traces.append(t)
            if len(self.traces) > self.keep:
                del self.traces[: len(self.traces) - self.keep]
            if self._db:
                self._db.execute("INSERT OR REPLACE INTO traces VALUES (?, ?)", (t.id, json.dumps(asdict(t))))
                self._db.commit()

    def get(self, trace_id: str) -> Trace | None:
        return next((t for t in reversed(self.traces) if t.id == trace_id), None)

    def summary(self) -> dict:
        served = [t for t in self.traces if not t.blocked]
        lat = [t.latency_ms for t in served]
        rated = [t.quality for t in served if t.quality is not None]
        by_model: dict[str, int] = {}
        for t in served:
            by_model[t.model or "cache"] = by_model.get(t.model or "cache", 0) + 1
        return {
            "requests": len(self.traces),
            "blocked": len(self.traces) - len(served),
            "cache_hit_rate": round(sum(t.cached for t in served) / len(served), 4) if served else 0.0,
            "total_cost_gbp": round(sum(t.cost for t in served), 6),
            "p50_latency_ms": round(percentile(lat, 0.5), 1),
            "p95_latency_ms": round(percentile(lat, 0.95), 1),
            "quality": round(sum(rated) / len(rated), 4) if rated else None,
            "by_model": by_model,
            "fallbacks": sum(t.fallbacks for t in served),
            "redactions": sum(t.redactions for t in self.traces),
        }
