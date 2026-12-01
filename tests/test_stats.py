"""Offline tests for orphee.evaluate.stats + JsonDiskCache hit/miss counters."""

from __future__ import annotations

import pytest

from orphee.embed.cache import JsonDiskCache
from orphee.evaluate.stats import (
    EST_CHARS_PER_TOKEN,
    RunStats,
    cache_snapshot,
    collect_caches,
    percentile,
)


class TestPercentile:
    def test_empty(self) -> None:
        assert percentile([], 50) == 0.0

    def test_single(self) -> None:
        assert percentile([7.0], 95) == 7.0

    def test_interpolation(self) -> None:
        vals = list(range(1, 101))  # 1..100
        assert percentile(vals, 50) == pytest.approx(50.5)
        assert percentile(vals, 95) == pytest.approx(95.05)
        assert percentile(vals, 0) == 1
        assert percentile(vals, 100) == 100


class TestCacheCounters:
    def test_hits_and_misses_counted(self, tmp_path) -> None:
        cache = JsonDiskCache(tmp_path)
        cache.put("k", {"v": 1})
        assert cache.get("k") == {"v": 1}  # hit
        assert cache.get("nope") is None  # miss
        assert (cache.hits, cache.misses) == (1, 1)


class TestCollectCaches:
    def test_finds_nested_cache(self, tmp_path) -> None:
        class FakeChat:
            def __init__(self) -> None:
                self.cache = JsonDiskCache(tmp_path / "c")

        class FakeSearcher:
            def __init__(self) -> None:
                self.reranker = type("R", (), {"chat": FakeChat()})()

        caches = collect_caches(FakeSearcher(), "not-an-object", None)
        assert len(caches) == 1
        assert cache_snapshot(caches) == (0, 0)


class TestRunStats:
    def test_build_and_to_dict(self) -> None:
        s = RunStats.build(
            wall_s=2.0,
            per_question_ms=[10.0, 20.0, 30.0, 100.0],
            est_input_tokens=4 * 1_000_000,  # ~1M tokens
            hits_delta=8,
            misses_delta=2,
        )
        assert s.n == 4
        assert s.api_calls == 2
        assert s.cache_hits == 8
        assert s.cache_hit_rate == pytest.approx(0.8)
        # 1M tokens * 0.50 USD/1M * 20% miss fraction = 0.10 USD
        assert s.est_cost_usd == pytest.approx(0.5 * 0.2, rel=1e-6)
        assert EST_CHARS_PER_TOKEN == 4
        d = s.to_dict()
        assert d["api_calls"] == 2
        assert d["p50_ms_per_question"] == pytest.approx(25.0)
        assert "est_cost_usd" in d

    def test_no_calls_no_cost(self) -> None:
        s = RunStats.build(
            0.1, [5.0], est_input_tokens=10_000, hits_delta=0, misses_delta=0
        )
        assert s.api_calls == 0
        assert s.cache_hit_rate == 0.0
        assert s.est_cost_usd == 0.0
