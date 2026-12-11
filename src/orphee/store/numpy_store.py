"""Exact brute-force cosine store over the processed embeddings (numpy only).

Loads data/processed/chunks.jsonl + embeddings-<backend>.npy, L2-normalizes
the matrix once (cosine = dot product), and answers top-k queries with a
masked matmul + argpartition. Exact and dependency-free: at 100k x 1024 a
query is a single ~100k-dim dot product (~ms, ~400 MB RAM).
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from datetime import date
from pathlib import Path

import numpy as np

from orphee.data.chunk import load_chunks
from orphee.data.models import Chunk
from orphee.store.base import ScoredChunk


def _normalize(matrix: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization; zero rows are left as zeros."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (matrix / norms).astype(np.float32)


class NumpyStore:
    """In-memory exact cosine store; persists as chunks JSONL + .npy files."""

    name = "numpy"

    def __init__(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError(
                f"vectors shape {vectors.shape} does not match {len(chunks)} chunks"
            )
        self._chunks = list(chunks)
        self.vectors = vectors
        self.dim = int(vectors.shape[1])
        self._normalized = _normalize(vectors)
        self._freshness_ord = np.array(
            [c.max_freshness.toordinal() for c in self._chunks], dtype=np.int64
        )
        self._sources = np.array([c.source for c in self._chunks])

    @classmethod
    def from_files(
        cls,
        chunks_path: Path | str,
        embeddings_path: Path | str,
        meta_path: Path | str | None = None,
    ) -> NumpyStore:
        """Load chunks JSONL + embeddings .npy; meta (n_chunks/dim) is checked
        when given, so a stale .npy is never silently misaligned."""
        chunks = load_chunks(chunks_path)
        vectors = np.load(embeddings_path)
        if meta_path is not None and Path(meta_path).is_file():
            meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
            if (
                meta.get("n_chunks") != len(chunks)
                or meta.get("dim") != vectors.shape[1]
            ):
                raise ValueError(f"embeddings meta mismatch: {meta_path} ({meta})")
        return cls(chunks, vectors)

    def save(self, chunks_path: Path | str, embeddings_path: Path | str) -> None:
        """Persist chunks (JSONL) + raw vectors (.npy), row order aligned."""
        chunks_path = Path(chunks_path)
        chunks_path.parent.mkdir(parents=True, exist_ok=True)
        with chunks_path.open("w", encoding="utf-8") as out:
            for chunk in self._chunks:
                out.write(chunk.model_dump_json() + "\n")
        np.save(embeddings_path, self.vectors)

    def count(self) -> int:
        return len(self._chunks)

    def iter_chunks(self) -> Iterator[Chunk]:
        return iter(self._chunks)

    def upsert(
        self, chunks: Sequence[Chunk], vectors: np.ndarray, batch_size: int = 256
    ) -> int:
        vectors = np.asarray(vectors, dtype=np.float32)
        if (
            vectors.ndim != 2
            or vectors.shape[1] != self.dim
            or vectors.shape[0] != len(chunks)
        ):
            raise ValueError(
                f"vectors shape {vectors.shape} incompatible with "
                f"{len(chunks)} chunks, dim {self.dim}"
            )
        self._chunks.extend(chunks)
        self.vectors = np.vstack([self.vectors, vectors])
        self._normalized = _normalize(self.vectors)
        self._freshness_ord = np.concatenate(
            [
                self._freshness_ord,
                np.array([c.max_freshness.toordinal() for c in chunks], dtype=np.int64),
            ]
        )
        self._sources = np.concatenate([self._sources, [c.source for c in chunks]])
        return len(chunks)

    def search(
        self,
        query: np.ndarray,
        k: int = 10,
        *,
        max_freshness: date | None = None,
        sources: Sequence[str] | None = None,
    ) -> list[ScoredChunk]:
        q = np.asarray(query, dtype=np.float32)
        if q.shape != (self.dim,):
            raise ValueError(f"query shape {q.shape} != store dim ({self.dim},)")
        n = self.count()
        if n == 0 or k <= 0:
            return []
        norm = float(np.linalg.norm(q))
        qn = q / norm if norm > 0 else q
        mask = np.ones(n, dtype=bool)
        if max_freshness is not None:
            mask &= self._freshness_ord <= max_freshness.toordinal()
        if sources:
            mask &= np.isin(self._sources, list(sources))
        if not mask.any():
            return []
        scores = self._normalized @ qn
        # Top-k over the unmasked candidates only: a masked entry must never
        # surface just because k >= n (its score would be -inf, still returned
        # by a plain argpartition over the full array).
        candidates = np.flatnonzero(mask)
        k = min(k, len(candidates))
        top = candidates[np.argpartition(-scores[candidates], kth=k - 1)[:k]]
        top = top[np.argsort(-scores[top])]
        return [
            ScoredChunk(chunk=self._chunks[int(i)], score=float(scores[i])) for i in top
        ]
