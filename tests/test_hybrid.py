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
    **anchors: Any,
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
        **anchors,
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

    def iter_chunks(self) -> Any:
        return iter(h.chunk for h in self.hits)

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
    # weights: title300 x2 + anchors x3 + body x2, denominator 5 * |q|

    def test_title_match(self) -> None:
        hybrid = HybridSearcher(FakeStore([]))
        c = make_chunk("c#0", "Pompe primaire du réacteur 1", "texte")
        assert hybrid.lexical({"pompe", "primaire"}, c) == (2 * 2) / (5 * 2)

    def test_no_match(self) -> None:
        hybrid = HybridSearcher(FakeStore([]))
        c = make_chunk("c#0", "Soupape du circuit", "texte")
        assert hybrid.lexical({"pompe"}, c) == 0.0

    def test_body_match_counts_twice(self) -> None:
        hybrid = HybridSearcher(FakeStore([]))
        # q = {pompe, primaire}; title has pompe (x2), body has primaire (x2)
        c = make_chunk("c#0", "Pompe auxiliaire", "primaire")
        assert hybrid.lexical({"pompe", "primaire"}, c) == (2 + 2) / (5 * 2)

    def test_structured_anchors_match(self) -> None:
        # the discriminative signal for letters/notices is in the structured
        # fields (site, reference...), not the body
        hybrid = HybridSearcher(FakeStore([]))
        c = make_chunk(
            "INSSN-OLS-2023-0737#0",
            "Lettre de suite",  # no ref in the title: only anchors can match
            "texte générique de la lettre",
            reference="INSSN-OLS-2023-0737",
            division="OLS",
        )
        # anchors tokens: {inssn, 2023, 0737} ("ols" is < 4 chars, dropped)
        assert hybrid.lexical({"inssn", "2023", "0737"}, c) == (3 * 3) / (5 * 3)
        c2 = make_chunk(
            "c#0", "Avis", "texte", site="Centrale nucléaire de Dampierre-en-Burly"
        )
        assert hybrid.lexical({"dampierre", "burly"}, c2) == (3 * 2) / (5 * 2)

    def test_anchors_outweigh_body(self) -> None:
        hybrid = HybridSearcher(FakeStore([]))
        q = {"dampierre"}
        body_only = make_chunk("a#0", "Avis", "centrale de Dampierre-en-Burly")
        anchor = make_chunk("b#0", "Avis", "texte", site="Dampierre-en-Burly")
        assert hybrid.lexical(q, anchor) > hybrid.lexical(q, body_only)

    def test_empty_query(self) -> None:
        hybrid = HybridSearcher(FakeStore([]))
        c = make_chunk("c#0", "Pompe", "pompe")
        assert hybrid.lexical(set(), c) == 0.0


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

    def test_reranker_reorders_fused_pool(self) -> None:
        class FakeReranker:
            model = "fake"

            def rerank(self, query, documents, top_n=None):
                # reverse the pool: last fused hit becomes first
                return [
                    (len(documents) - 1 - i, 1.0 - i * 0.01)
                    for i in range(len(documents))
                ]

        chunks = [make_chunk(f"c{i}#0", f"doc {i}", f"texte {i}") for i in range(5)]
        hits = [ScoredChunk(c, 0.9 - i * 0.01) for i, c in enumerate(chunks)]
        hybrid = HybridSearcher(
            FakeStore(hits),
            candidates=10,
            rrf_k=60,
            reranker=FakeReranker(),
            rerank_pool=5,
        )
        out = hybrid.search("pompe primaire", np.zeros(4, dtype=np.float32), k=3)
        assert [h.chunk.chunk_id for h in out] == ["c4#0", "c3#0", "c2#0"]
        assert out[0].score == 1.0  # relevance score replaces the RRF score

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
