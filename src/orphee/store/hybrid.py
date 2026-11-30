"""Hybrid vector + lexical search via reciprocal rank fusion (RRF).

The vector store retrieves the top-``candidates`` chunks by cosine; each hit
also gets a lexical overlap score (query tokens vs chunk TITLE tokens x2 +
body tokens x1, normalized to [0, 1]); the two rankings are fused with RRF:

    score = 1/(rrf_k + rank_vector) + 1/(rrf_k + rank_lexical)

RRF is scale-free (unlike adding a lexical weight to cosine scores, which are
all ~0.9 here), and with ~200 candidates the zero-lexical hits get poor
lexical ranks, so a gold doc with a title match is promoted. Why: inspection
letters are 93% of our corpus and their chunk text is generic prose — the
discriminative signal (INSSN reference, theme, site) lives in the TITLE, which
the body embedding alone cannot see. No re-embedding needed (0 API cost).

Measured offline on the 52-question eval set (k=20, cutoff 2024-12-31):
RRF k=60 lifts q* recall 0.750 -> 0.800 vs pure vector.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np

from orphee.store.base import ScoredChunk, VectorStore
from orphee.textutil import DEFAULT_STOPWORDS, NUCLEAR_GENERIC, tokens


class HybridSearcher:
    """Re-ranks a VectorStore's top-N candidates with RRF(vector, lexical)."""

    def __init__(
        self, store: VectorStore, candidates: int = 200, rrf_k: int = 60
    ) -> None:
        self.store = store
        self.candidates = candidates
        self.rrf_k = rrf_k

    def lexical(self, query_tokens: set[str], title: str, text: str) -> float:
        """Normalized overlap of query tokens with title (x2) + body (x1)."""
        if not query_tokens:
            return 0.0
        overlap = 2 * len(query_tokens & tokens(title, stopwords=DEFAULT_STOPWORDS))
        overlap += len(query_tokens & tokens(text, stopwords=DEFAULT_STOPWORDS))
        return min(1.0, overlap / max(1, 2 * len(query_tokens)))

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
        lex = [self.lexical(q, h.chunk.title, h.chunk.text) for h in hits]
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
        return fused[:k]
