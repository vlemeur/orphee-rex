"""Vector-store abstraction: one retrieval surface, two backends.

``VectorStore`` is the mockable retrieval surface used by the retrieve CLI
and the eval harness. Implementations:

- ``NumpyStore`` — exact brute-force cosine over an in-memory normalized
  matrix loaded from data/processed/*.npy. Zero extra dependency, ~ms per
  query at 100k x 1024. The realistic default at our volume.
- ``QdrantStore`` — an embedded Qdrant collection (qdrant-client local mode,
  no server, no network) with payload-carried metadata and server-side
  filtering. Kept to learn the Qdrant API; same surface as numpy.

Both honor the anti-leakage contract: ``max_freshness`` filters out any
chunk newer than the eval cutoff before scoring.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Protocol

import numpy as np

from orphee.data.models import Chunk


@dataclass(frozen=True)
class ScoredChunk:
    """One search hit: the chunk plus its cosine similarity to the query."""

    chunk: Chunk
    score: float


class VectorStore(Protocol):
    """The retrieval surface: upsert chunks+vectors, search by embedding."""

    name: str
    dim: int

    def count(self) -> int:
        """Number of indexed chunks."""
        ...

    def iter_chunks(self) -> Iterator[Chunk]:
        """Stream every indexed chunk (metadata-filter / structured path)."""
        ...

    def upsert(
        self, chunks: Sequence[Chunk], vectors: np.ndarray, batch_size: int = 256
    ) -> int:
        """Index chunks with their embedding rows; returns the number added."""
        ...

    def search(
        self,
        query: np.ndarray,
        k: int = 10,
        *,
        max_freshness: date | None = None,
        sources: Sequence[str] | None = None,
    ) -> list[ScoredChunk]:
        """Top-k chunks by cosine similarity, optionally filtered.

        ``max_freshness`` keeps only chunks whose max_freshness is on or
        before the cutoff (anti-leakage); ``sources`` restricts to the given
        chunk sources (e.g. ["asnr-incident-notice"]).
        """
        ...
