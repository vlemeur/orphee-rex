"""Hybrid vector + lexical search via reciprocal rank fusion (RRF).

The vector store retrieves the top-``candidates`` chunks by cosine; each hit
also gets a lexical overlap score — query tokens vs the chunk's TITLE (truncated
to 300 chars) x2, its structured ANCHORS (site, INSSN reference, theme,
division, dates, INES level) x3, and its body x2, normalized to [0, 1] — and
the two rankings are fused with RRF:

    score = 1/(rrf_k + rank_vector) + 1/(rrf_k + rank_lexical)

RRF is scale-free (unlike adding a lexical weight to cosine scores, which are
all ~0.9 here). The candidate pool must be WIDE (1000, not 200): inspection
letters are 93% of our corpus and their chunk text is generic prose, so a
gold letter often sits at vector rank 100-1000 — inside the pool, where a
lexical anchor match (reference, site, theme, date) can still promote it.
No re-embedding needed (0 API cost).

Measured offline on the 53-question eval set (k=30, cutoff 2024-12-31):
title x2 + body x1 @ candidates=200, rrf_k=60  -> recall 0.726, MRR 0.532
title300 x2 + anchors x3 + body x2 @ candidates=1000, rrf_k=20
                                               -> recall 0.776, MRR 0.607
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np

from orphee.data.chunk import chunk_embed_text
from orphee.data.models import MAX_META_TITLE_CHARS, Chunk
from orphee.pipeline.rerank import Reranker
from orphee.pipeline.textutil import DEFAULT_STOPWORDS, NUCLEAR_GENERIC, tokens
from orphee.store.base import ScoredChunk, VectorStore

# Lexical weights: structured anchors are the strongest signal, then the
# (truncated) title, then the body. Denominator = (TITLE + ANCHOR) * |q|.
TITLE_WEIGHT = 2
ANCHOR_WEIGHT = 3
BODY_WEIGHT = 2


class HybridSearcher:
    """Re-ranks a VectorStore's top-N candidates with RRF(vector, lexical)."""

    def __init__(
        self,
        store: VectorStore,
        candidates: int = 1000,
        rrf_k: int = 20,
        reranker: Reranker | None = None,
        rerank_pool: int = 100,
    ) -> None:
        self.store = store
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.reranker = reranker
        self.rerank_pool = rerank_pool

    def lexical(self, query_tokens: set[str], chunk: Chunk) -> float:
        """Normalized overlap of query tokens with title300 (x2) + anchors
        (x3) + body (x2)."""
        if not query_tokens:
            return 0.0
        n = len(query_tokens)
        title_tokens = tokens(
            chunk.title[:MAX_META_TITLE_CHARS], stopwords=DEFAULT_STOPWORDS
        )
        anchor_tokens = tokens(chunk.anchors, stopwords=DEFAULT_STOPWORDS)
        body_tokens = tokens(chunk.text, stopwords=DEFAULT_STOPWORDS)
        overlap = (
            TITLE_WEIGHT * len(query_tokens & title_tokens)
            + ANCHOR_WEIGHT * len(query_tokens & anchor_tokens)
            + BODY_WEIGHT * len(query_tokens & body_tokens)
        )
        return min(1.0, overlap / max(1, (TITLE_WEIGHT + ANCHOR_WEIGHT) * n))

    def search(
        self,
        query_text: str,
        query_vec: np.ndarray,
        k: int = 10,
        *,
        max_freshness: date | None = None,
        sources: Sequence[str] | None = None,
    ) -> list[ScoredChunk]:
        """Vector top-`candidates`, RRF-fused with lexical, then top-k."""
        hits = self.store.search(
            query_vec,
            self.candidates,
            max_freshness=max_freshness,
            sources=sources,
        )
        q = tokens(query_text, stopwords=DEFAULT_STOPWORDS) - NUCLEAR_GENERIC
        if not q:
            return hits[:k]
        lex = [self.lexical(q, h.chunk) for h in hits]
        n = len(hits)
        rrf = [0.0] * n
        by_vector = sorted(range(n), key=lambda i: -hits[i].score)
        by_lexical = sorted(range(n), key=lambda i: -lex[i])
        for rank, i in enumerate(by_vector):
            rrf[i] += 1.0 / (self.rrf_k + rank + 1)
        for rank, i in enumerate(by_lexical):
            rrf[i] += 1.0 / (self.rrf_k + rank + 1)
        fused = [
            ScoredChunk(h.chunk, score) for h, score in zip(hits, rrf, strict=True)
        ]
        fused.sort(key=lambda s: -s.score)
        if self.reranker is not None and fused:
            pool = fused[: self.rerank_pool]
            docs = [chunk_embed_text(h.chunk) for h in pool]
            ranked = self.reranker.rerank(query_text, docs, top_n=len(pool))
            by_index = {idx: score for idx, score in ranked}
            order = sorted(range(len(pool)), key=lambda i: -by_index.get(i, 0.0))
            reranked = [
                ScoredChunk(pool[i].chunk, by_index.get(i, pool[i].score))
                for i in order
            ]
            fused = reranked + fused[self.rerank_pool :]
        return fused[:k]
