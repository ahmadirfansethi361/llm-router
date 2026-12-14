"""Semantic response cache.

Exact repeats hit a hash lookup. Near-duplicates ("what's your refund policy?"
vs "what is the refund policy") hit when cosine similarity of their embeddings
clears a threshold. Entries are scoped per tenant, expire after a TTL and are
evicted least-recently-used. A near-duplicate only matches if it contains the
same numbers, so "status of order 123" never returns the answer for order 456.

The default embedder hashes words and character trigrams, so it catches
rewordings and typos but not deep paraphrases. Pass a neural embedder for those.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import Protocol

_WORD = re.compile(r"[a-z0-9']+")
_STOP = frozenset("a an the is are was what whats what's how do does can i you your my me to of for in on it".split())


class Embedder(Protocol):
    def embed(self, text: str) -> dict[int, float]: ...


class HashingEmbedder:
    def __init__(self, dim: int = 1 << 18) -> None:
        self.dim = dim

    def embed(self, text: str) -> dict[int, float]:
        vec: dict[int, float] = {}
        for w in _WORD.findall(text.lower()):
            if w in _STOP:
                continue
            for key, weight in [("w:" + w, 1.0)] + [("c:" + f"#{w}#"[i : i + 3], 0.3) for i in range(len(w))]:
                k = zlib.crc32(key.encode()) % self.dim
                vec[k] = vec.get(k, 0.0) + weight
        n = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {k: v / n for k, v in vec.items()}


def cosine(a: dict[int, float], b: dict[int, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def _numbers(text: str) -> tuple[str, ...]:
    return tuple(_NUM.findall(text))


def _norm(text: str) -> str:
    return " ".join(_WORD.findall(text.lower()))


@dataclass
class _Entry:
    tenant: str
    numbers: tuple[str, ...]
    vec: dict[int, float]
    value: object
    created: float


class SemanticCache:
    def __init__(
        self,
        threshold: float = 0.92,
        ttl_s: float = 24 * 3600,
        max_entries: int = 10_000,
        embedder: Embedder | None = None,
        clock=time.monotonic,
    ) -> None:
        self.threshold = threshold
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self.embedder = embedder or HashingEmbedder()
        self.clock = clock
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self.hits = self.misses = 0

    @staticmethod
    def _key(tenant: str, text: str) -> str:
        return hashlib.sha256(f"{tenant}\x00{_norm(text)}".encode()).hexdigest()

    def get(self, tenant: str, text: str) -> tuple[object, float] | None:
        """Return (value, similarity) or None."""
        now = self.clock()
        key = self._key(tenant, text)
        e = self._entries.get(key)
        if e and now - e.created < self.ttl_s:
            self._entries.move_to_end(key)
            self.hits += 1
            return e.value, 1.0

        qv = self.embedder.embed(text)
        nums = _numbers(text)
        best, best_sim = None, 0.0
        for k, e in self._entries.items():
            # Never serve an answer computed for different numbers (order ids, amounts, dates).
            if e.tenant != tenant or e.numbers != nums or now - e.created >= self.ttl_s:
                continue
            s = cosine(qv, e.vec)
            if s > best_sim:
                best, best_sim = k, s
        if best is not None and best_sim >= self.threshold:
            self._entries.move_to_end(best)
            self.hits += 1
            return self._entries[best].value, best_sim
        self.misses += 1
        return None

    def put(self, tenant: str, text: str, value: object) -> None:
        key = self._key(tenant, text)
        self._entries[key] = _Entry(tenant, _numbers(text), self.embedder.embed(text), value, self.clock())
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def __len__(self) -> int:
        return len(self._entries)
