"""Qdrant vector store — embedded local mode by default, or a running server.

Default: qdrant-client **local mode** (no server, no network), storage under
the store dir (default data/store/qdrant/). With ``url=`` (e.g.
http://localhost:6333 — the ``just ui`` container) the same store talks to a
real Qdrant server over HTTP: identical API, payload and filters. Note the
two storages are NOT interchangeable on disk (local mode is SQLite-based,
the server uses segment files) — to move data, re-run the build against the
other target (upserts are idempotent, uuid5 ids).

Same ``VectorStore`` surface as NumpyStore: one collection per embedding
model, points keyed by uuid5(chunk_id) so re-upserts are idempotent, and the
full chunk (text + citation metadata) in the payload. ``max_freshness`` is
additionally stored as an ordinal int so Qdrant range filters can enforce
the anti-leakage cutoff server-side.

At our volume (~100k x 1024) the numpy backend is the realistic default;
this backend exists to exercise a real vector database end to end.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator, Sequence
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
# A Qdrant server rejects requests above its max_request_size (default 32
# MiB); with 1024-d vectors + full-text payloads, 256 points can exceed that.
# Batch by estimated serialized size, capped well under the limit.
MAX_UPSERT_BYTES = 16 * 1024 * 1024
# Rough serialized size of one vector in JSON: ~24 chars per float + overhead.
VECTOR_JSON_CHARS = 24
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
        url: str | None = None,
    ) -> None:
        self.store_dir = Path(store_dir)
        self.collection = collection
        self.dim = dim
        self.url = url
        # Local embedded mode by default; url= targets a running Qdrant
        # server (e.g. the `just ui` container) with the exact same API.
        self.client = (
            QdrantClient(url=url) if url else QdrantClient(path=str(self.store_dir))
        )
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
        url: str | None = None,
    ) -> QdrantStore:
        """Load chunks JSONL + embeddings .npy and upsert them all."""
        chunks = load_chunks(chunks_path)
        vectors = np.load(embeddings_path)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError(
                f"vectors shape {vectors.shape} does not match {len(chunks)} chunks"
            )
        store = cls(
            store_dir, collection=collection, dim=int(vectors.shape[1]), url=url
        )
        store.upsert(chunks, vectors, batch_size=batch_size)
        return store

    def count(self) -> int:
        return int(self.client.count(collection_name=self.collection).count)

    def iter_chunks(self) -> Iterator[Chunk]:
        """Scroll every point (payload only) — the metadata-filter path."""
        offset: str | int | None = None
        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for record in records:
                payload = dict(record.payload or {})
                payload.pop(FRESHNESS_ORD_KEY, None)
                yield Chunk.model_validate(payload)
            if offset is None:
                return

    def upsert(
        self,
        chunks: Sequence[Chunk],
        vectors: np.ndarray,
        batch_size: int = 256,
        max_batch_bytes: int = MAX_UPSERT_BYTES,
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
        # Batch by count AND estimated serialized size: a server rejects
        # upsert requests above its max_request_size (32 MiB default).
        batches: list[list[Any]] = []
        points: list[Any] = []
        batch_bytes = 0
        for chunk, vec in zip(chunks, vectors, strict=True):
            payload = _payload(chunk)
            point = models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.chunk_id)),
                vector=[float(x) for x in vec],
                payload=payload,
            )
            point_bytes = (
                len(json.dumps(payload, ensure_ascii=False))
                + self.dim * VECTOR_JSON_CHARS
                + 128
            )
            if points and (
                len(points) >= batch_size or batch_bytes + point_bytes > max_batch_bytes
            ):
                batches.append(points)
                points = []
                batch_bytes = 0
            points.append(point)
            batch_bytes += point_bytes
        if points:
            batches.append(points)
        for batch in tqdm(batches, desc="upsert qdrant", unit="batch"):
            self.client.upsert(collection_name=self.collection, points=batch)
        return sum(len(batch) for batch in batches)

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
