"""Offline tests for the RRF hybrid searcher (fake store + synthetic store)."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np

from orphee.data.models import Chunk
from orphee.store.base import ScoredChunk
from orphee.store.hybrid import HybridSearcher
from orphee.store.numpy_store import NumpyStore


def make_chunk(
    chunk_id: str,
    title: str,
    text: str,
    max_freshness: date = date(2024, 1, 1),
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=chunk_id.split("#")[0],
        source="asnr-incident-notice",
        url=f"https://example.test/{chunk_id}",
        title=title,
        published=date(2024, 1, 1),
        max_freshness=max_freshness,
        chunk_index=0,
        n_chunks=1,
        text=text,
        n_chars=len(text),
    )


class FakeStore:
    """VectorStore stub returning preset hits and recording the call."""

    name = "fake"
    dim = 4

    def __init__(self, hits: list[ScoredChunk]) -> None:
        self.hits = hits
        self.last_k: int | None = None
        self.last_filters: dict[str, Any] = {}

    def count(self) -> int:
        return len(self.hits)

    def upsert(self, chunks: Any, vectors: np.ndarray, batch_size: int = 256) -> int:
        return len(self.hits)

    def search(
        self,
        query: np.ndarray,
        k: int = 10,
        *,
        max_freshness: date | None = None,
        sources: Any = None,
    ) -> list[ScoredChunk]:
        self.last_k = k
        self.last_filters = {"max_freshness": max_freshness, "sources": sources}
        return self.hits[:k]


class TestLexical:
    def test_full_title_match(self) -> None:
        hybrid = HybridSearcher(FakeStore([]))
        q = {"pompe", "primaire"}
        assert hybrid.lexical(q, "Pompe primaire du réacteur 1", "texte") == 1.0

    def test_no_match(self) -> None:
        hybrid = HybridSearcher(FakeStore([]))
        assert hybrid.lexical({"pompe"}, "Soupape du circuit", "texte") == 0.0

    def test_body_match_counts_once_title_twice(self) -> None:
        hybrid = HybridSearcher(FakeStore([]))
        # q = {pompe, primaire}; title has pompe (x2), body has primaire (x1)
        score = hybrid.lexical({"pompe", "primaire"}, "Pompe auxiliaire", "primaire")
        assert score == (2 * 1 + 1) / (2 * 2)

    def test_empty_query(self) -> None:
        hybrid = HybridSearcher(FakeStore([]))
        assert hybrid.lexical(set(), "Pompe", "pompe") == 0.0


class TestHybridSearch:
    def test_candidates_and_filters_pass_through(self) -> None:
        chunks = [make_chunk(f"c{i}#0", f"doc {i}", f"texte {i}") for i in range(5)]
        hits = [ScoredChunk(c, 0.9 - i * 0.01) for i, c in enumerate(chunks)]
        store = FakeStore(hits)
        hybrid = HybridSearcher(store, candidates=200, rrf_k=60)
        out = hybrid.search(
            "quelque chose",
            np.array([1.0, 0, 0, 0], dtype=np.float32),
            k=3,
            max_freshness=date(2024, 12, 31),
            sources=["asnr-incident-notice"],
        )
        assert store.last_k == 200  # candidates, not k
        assert store.last_filters["max_freshness"] == date(2024, 12, 31)
        assert len(out) == 3
        assert all(isinstance(h, ScoredChunk) for h in out)
        assert [h.score for h in out] == sorted((h.score for h in out), reverse=True)

    def test_empty_query_tokens_returns_vector_order(self) -> None:
        chunks = [make_chunk(f"c{i}#0", f"doc {i}", f"texte {i}") for i in range(3)]
        hits = [ScoredChunk(c, 0.9 - i * 0.01) for i, c in enumerate(chunks)]
        store = FakeStore(hits)
        hybrid = HybridSearcher(store, candidates=10)
        out = hybrid.search("le la les", np.zeros(4, dtype=np.float32), k=2)
        assert [h.chunk.chunk_id for h in out] == ["c0#0", "c1#0"]

    def test_lexical_promotes_gold_across_k_boundary(self) -> None:
        # RRF's real effect: a gold at vector rank 21 (just outside k=20) with
        # a full lexical title match is pulled INTO the top-20 by the fusion.
        decoys = [
            make_chunk(f"d{i}#0", f"document {i}", f"texte {i}") for i in range(199)
        ]
        gold = make_chunk("gold#0", "Pompe primaire réacteur 1", "texte")
        hits = [ScoredChunk(c, 0.95 - 0.001 * i) for i, c in enumerate(decoys)]
        hits.append(ScoredChunk(gold, 0.9305))  # 20 decoys above -> vector rank 21
        hits.sort(key=lambda h: -h.score)
        store = FakeStore(hits)
        hybrid = HybridSearcher(store, candidates=200, rrf_k=60)
        vec = np.array([1.0, 0, 0, 0], dtype=np.float32)
        pure = store.search(vec, k=20)
        assert "gold#0" not in {h.chunk.chunk_id for h in pure}
        fused = hybrid.search("pompe primaire", vec, k=20)
        assert "gold#0" in {h.chunk.chunk_id for h in fused}

    def test_on_numpy_store(self) -> None:
        chunks = [
            make_chunk("a#0", "Pompe primaire", "texte générique a"),
            make_chunk("b#0", "Soupape secondaire", "texte générique b"),
        ]
        store = NumpyStore(
            chunks, np.array([[1.0, 0, 0, 0], [0.99, 0.01, 0, 0]], dtype=np.float32)
        )
        hybrid = HybridSearcher(store, candidates=10, rrf_k=60)
        out = hybrid.search(
            "problème pompe", np.array([0.99, 0.01, 0, 0], dtype=np.float32), k=2
        )
        assert len(out) == 2
        assert {h.chunk.chunk_id for h in out} == {"a#0", "b#0"}
