"""Embedded Qdrant vector store (qdrant-client local mode: no server, no network).

Same ``VectorStore`` surface as NumpyStore, backed by a local Qdrant
collection under the store dir (default data/store/qdrant/): one collection
per embedding model, points keyed by uuid5(chunk_id) so re-upserts are
idempotent, and the full chunk (text + citation metadata) in the payload.
``max_freshness`` is additionally stored as an ordinal int so Qdrant range
filters can enforce the anti-leakage cutoff server-side.

At our volume (~100k x 1024) the numpy backend is the realistic default;
this backend exists to exercise a real vector database (open-source,
local-mode) end to end.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import QdrantClient, models
from tqdm import tqdm

from orphee.data.chunk import load_chunks
from orphee.data.models import Chunk
from orphee.store.base import ScoredChunk

DEFAULT_STORE_DIR = "data/store/qdrant"
DEFAULT_COLLECTION = "orphee"
# Payload key holding max_freshness as an int ordinal (Qdrant Range filters
# are numeric; the ISO date stays in the payload for display/validation).
FRESHNESS_ORD_KEY = "max_freshness_ord"


class QdrantStore:
    """Local-mode Qdrant collection wrapped as a VectorStore."""

    name = "qdrant"

    def __init__(
        self,
        store_dir: Path | str = DEFAULT_STORE_DIR,
        collection: str = DEFAULT_COLLECTION,
        dim: int = 1024,
    ) -> None:
        self.store_dir = Path(store_dir)
        self.collection = collection
        self.dim = dim
        self.client = QdrantClient(path=str(self.store_dir))
        existing = {c.name for c in self.client.get_collections().collections}
        if collection not in existing:
            self.client.create_collection(
                collection_name=collection,
                vectors_config=models.VectorParams(
                    size=dim, distance=models.Distance.COSINE
                ),
            )

    @classmethod
    def from_files(
        cls,
        store_dir: Path | str,
        chunks_path: Path | str,
        embeddings_path: Path | str,
        collection: str = DEFAULT_COLLECTION,
        batch_size: int = 256,
    ) -> QdrantStore:
        """Load chunks JSONL + embeddings .npy and upsert them all."""
        chunks = load_chunks(chunks_path)
        vectors = np.load(embeddings_path)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError(
                f"vectors shape {vectors.shape} does not match {len(chunks)} chunks"
            )
        store = cls(store_dir, collection=collection, dim=int(vectors.shape[1]))
        store.upsert(chunks, vectors, batch_size=batch_size)
        return store

    def count(self) -> int:
        return int(self.client.count(collection_name=self.collection).count)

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
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.chunk_id)),
                vector=[float(x) for x in vec],
                payload=_payload(chunk),
            )
            for chunk, vec in zip(chunks, vectors, strict=True)
        ]
        for start in tqdm(
            range(0, len(points), batch_size), desc="upsert qdrant", unit="batch"
        ):
            self.client.upsert(
                collection_name=self.collection,
                points=points[start : start + batch_size],
            )
        return len(points)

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
        must: list[models.FieldCondition] = []
        if sources:
            must.append(
                models.FieldCondition(
                    key="source", match=models.MatchAny(any=list(sources))
                )
            )
        if max_freshness is not None:
            must.append(
                models.FieldCondition(
                    key=FRESHNESS_ORD_KEY,
                    range=models.Range(lte=max_freshness.toordinal()),
                )
            )
        query_filter = models.Filter(must=must) if must else None
        res = self.client.query_points(
            collection_name=self.collection,
            query=[float(x) for x in q],
            limit=k,
            query_filter=query_filter,
            with_payload=True,
        )
        hits: list[ScoredChunk] = []
        for point in res.points:
            payload = dict(point.payload or {})
            payload.pop(FRESHNESS_ORD_KEY, None)
            hits.append(
                ScoredChunk(
                    chunk=Chunk.model_validate(payload), score=float(point.score)
                )
            )
        return hits


def _payload(chunk: Chunk) -> dict[str, Any]:
    payload = chunk.model_dump(mode="json")
    payload[FRESHNESS_ORD_KEY] = chunk.max_freshness.toordinal()
    return payload
