"""Run-level metrics for eval reports: latency + API-cost accounting.

Every eval run records a ``RunStats``: wall time, per-question latency
(mean/p50/p95), the number of REAL API calls (disk-cache misses — the cache is
the cost control, so hits are free) and an order-of-magnitude cost estimate.
Pure bookkeeping — no network, works with fake embedders/chats in tests.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from orphee.embed.cache import JsonDiskCache

# Blended approximate list price (USD per 1M input tokens), used ONLY for the
# est_cost_usd order-of-magnitude field. The real budget control is the disk
# cache: api_calls counts cache misses, i.e. the only calls that hit the API.
EST_USD_PER_1M_TOKENS = 0.50
# French text ≈ 4 chars/token (same approximation as the chunking defaults).
EST_CHARS_PER_TOKEN = 4


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolation percentile (p in [0, 100]); 0.0 on empty input."""
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    rank = (p / 100.0) * (len(s) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(s) - 1)
    frac = rank - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def collect_caches(*objs: Any) -> list[JsonDiskCache]:
    """Every JsonDiskCache reachable from the given objects (embedder, chat,
    hybrid searcher...), shallow attribute walk — for hit/miss accounting."""
    found: list[JsonDiskCache] = []
    seen: set[int] = set()

    def walk(o: Any, depth: int) -> None:
        if depth > 3 or id(o) in seen or o is None:
            return
        seen.add(id(o))
        if isinstance(o, JsonDiskCache):
            found.append(o)
            return
        if isinstance(o, str | bytes | int | float | bool):
            return
        if isinstance(o, dict):
            for v in o.values():
                walk(v, depth + 1)
        elif isinstance(o, list | tuple | set):
            for v in o:
                walk(v, depth + 1)
        else:
            # dir() (not vars()) so class-level attributes are seen too
            for name in dir(o):
                if name.startswith("_"):
                    continue
                try:
                    walk(getattr(o, name), depth + 1)
                except Exception:
                    continue

    for o in objs:
        walk(o, 0)
    return found


def cache_snapshot(caches: list[JsonDiskCache]) -> tuple[int, int]:
    """(hits, misses) summed over the given caches."""
    return sum(c.hits for c in caches), sum(c.misses for c in caches)


@dataclass
class RunStats:
    """One eval run's operational metrics (serialized into the JSON reports)."""

    wall_s: float = 0.0
    n: int = 0
    mean_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    api_calls: int = 0  # disk-cache misses == real network calls
    cache_hits: int = 0
    est_cost_usd: float = 0.0  # order of magnitude, see EST_USD_PER_1M_TOKENS

    @classmethod
    def build(
        cls,
        wall_s: float,
        per_question_ms: list[float],
        est_input_tokens: int,
        hits_delta: int,
        misses_delta: int,
    ) -> RunStats:
        n = len(per_question_ms)
        total_calls = hits_delta + misses_delta
        miss_frac = misses_delta / total_calls if total_calls else 0.0
        est_cost = (
            est_input_tokens / EST_CHARS_PER_TOKEN / 1e6 * EST_USD_PER_1M_TOKENS
        ) * miss_frac
        return cls(
            wall_s=wall_s,
            n=n,
            mean_ms=sum(per_question_ms) / n if n else 0.0,
            p50_ms=percentile(per_question_ms, 50),
            p95_ms=percentile(per_question_ms, 95),
            api_calls=misses_delta,
            cache_hits=hits_delta,
            est_cost_usd=est_cost,
        )

    @property
    def cache_hit_rate(self) -> float:
        total = self.api_calls + self.cache_hits
        return self.cache_hits / total if total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "wall_s": round(self.wall_s, 3),
            "n": self.n,
            "mean_ms_per_question": round(self.mean_ms, 2),
            "p50_ms_per_question": round(self.p50_ms, 2),
            "p95_ms_per_question": round(self.p95_ms, 2),
            "api_calls": self.api_calls,
            "cache_hits": self.cache_hits,
            "cache_hit_rate": round(self.cache_hit_rate, 4),
            "est_cost_usd": round(self.est_cost_usd, 6),
        }
