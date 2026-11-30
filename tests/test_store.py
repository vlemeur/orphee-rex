"""Offline tests for the vector stores (synthetic chunks/vectors, tmp_path).

QdrantStore uses qdrant-client local mode in a tmp_path (no server, no
network); qdrant-client is a declared runtime dependency.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from orphee.data.models import Chunk
from orphee.store.numpy_store import NumpyStore
from orphee.store.qdrant_store import FRESHNESS_ORD_KEY, QdrantStore


def make_chunk(
    chunk_id: str,
    source: str = "asnr-incident-notice",
    max_freshness: date = date(2025, 1, 1),
    text: str = "texte de test",
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=chunk_id.split("#")[0],
        source=source,
        url=f"https://example.test/{chunk_id}",
        title=f"doc {chunk_id}",
        published=date(2024, 6, 1),
        max_freshness=max_freshness,
        chunk_index=0,
        n_chunks=1,
        text=text,
        n_chars=len(text),
    )


# 4-d synthetic corpus: A is exactly the query direction, B at 45°, C orthogonal.
CHUNKS = [
    make_chunk("a#0", text="alpha"),
    make_chunk("b#0", text="beta"),
    make_chunk("c#0", text="gamma"),
]
VECTORS = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ],
    dtype=np.float32,
)
QUERY = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


class TestNumpyStore:
    def test_search_ranks_by_cosine(self) -> None:
        store = NumpyStore(CHUNKS, VECTORS)
        hits = store.search(QUERY, k=2)
        assert [h.chunk.chunk_id for h in hits] == ["a#0", "b#0"]
        assert hits[0].score == pytest.approx(1.0)
        assert hits[1].score == pytest.approx(1 / np.sqrt(2), rel=1e-6)

    def test_search_k_larger_than_count_returns_all(self) -> None:
        store = NumpyStore(CHUNKS, VECTORS)
        assert len(store.search(QUERY, k=99)) == 3

    def test_search_max_freshness_filter(self) -> None:
        fresh = make_chunk("fresh#0", max_freshness=date(2026, 6, 1))
        old = make_chunk("old#0", max_freshness=date(2020, 1, 1))
        vectors = np.array(
            [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32
        )
        store = NumpyStore([fresh, old], vectors)
        hits = store.search(QUERY, k=10, max_freshness=date(2025, 12, 31))
        assert [h.chunk.chunk_id for h in hits] == ["old#0"]

    def test_search_sources_filter(self) -> None:
        letter = make_chunk("l#0", source="asnr-inspection-letter")
        store = NumpyStore([CHUNKS[0], letter], VECTORS[:2])
        hits = store.search(QUERY, k=10, sources=["asnr-incident-notice"])
        assert [h.chunk.chunk_id for h in hits] == ["a#0"]

    def test_search_all_masked_returns_empty(self) -> None:
        store = NumpyStore(CHUNKS, VECTORS)
        assert store.search(QUERY, k=5, sources=["no-such-source"]) == []
        assert store.search(QUERY, k=0) == []

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="does not match"):
            NumpyStore(CHUNKS, VECTORS[:2])
        store = NumpyStore(CHUNKS, VECTORS)
        with pytest.raises(ValueError, match="store dim"):
            store.search(np.array([1.0, 0.0], dtype=np.float32))
        with pytest.raises(ValueError, match="incompatible"):
            store.upsert([make_chunk("d#0")], np.zeros((1, 3), dtype=np.float32))

    def test_upsert_grows_and_is_searchable(self) -> None:
        store = NumpyStore(CHUNKS, VECTORS)
        n = store.upsert(
            [make_chunk("d#0")], np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32)
        )
        assert n == 1
        assert store.count() == 4
        hits = store.search(np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32), k=1)
        assert hits[0].chunk.chunk_id == "d#0"
        assert hits[0].score == pytest.approx(1.0)

    def test_from_files_roundtrip(self, tmp_path: Path) -> None:
        chunks_path = tmp_path / "chunks.jsonl"
        emb_path = tmp_path / "emb.npy"
        meta_path = tmp_path / "emb.meta.json"
        store = NumpyStore(CHUNKS, VECTORS)
        store.save(chunks_path, emb_path)
        meta_path.write_text(json.dumps({"n_chunks": 3, "dim": 4}), encoding="utf-8")
        loaded = NumpyStore.from_files(chunks_path, emb_path, meta_path)
        assert loaded.count() == 3
        assert loaded.dim == 4
        hits = loaded.search(QUERY, k=1)
        assert hits[0].chunk.chunk_id == "a#0"
        assert hits[0].chunk.text == "alpha"

    def test_from_files_meta_mismatch_raises(self, tmp_path: Path) -> None:
        chunks_path = tmp_path / "chunks.jsonl"
        emb_path = tmp_path / "emb.npy"
        meta_path = tmp_path / "emb.meta.json"
        NumpyStore(CHUNKS, VECTORS).save(chunks_path, emb_path)
        meta_path.write_text(json.dumps({"n_chunks": 99, "dim": 4}), encoding="utf-8")
        with pytest.raises(ValueError, match="meta mismatch"):
            NumpyStore.from_files(chunks_path, emb_path, meta_path)


@pytest.fixture
def qdrant_store(tmp_path: Path) -> Iterator[QdrantStore]:
    store = QdrantStore(tmp_path / "qdrant", collection="test", dim=4)
    yield store
    store.client.close()  # avoid the noisy __del__ traceback at interpreter shutdown


class TestQdrantStore:
    def test_upsert_count_and_search(self, qdrant_store: QdrantStore) -> None:
        n = qdrant_store.upsert(CHUNKS, VECTORS)
        assert n == 3
        assert qdrant_store.count() == 3
        hits = qdrant_store.search(QUERY, k=2)
        assert [h.chunk.chunk_id for h in hits] == ["a#0", "b#0"]
        assert hits[0].score == pytest.approx(1.0, rel=1e-5)
        assert hits[1].score == pytest.approx(1 / np.sqrt(2), rel=1e-5)

    def test_reupsert_is_idempotent(self, qdrant_store: QdrantStore) -> None:
        qdrant_store.upsert(CHUNKS, VECTORS)
        qdrant_store.upsert(CHUNKS, VECTORS)  # same uuid5 ids -> overwrite
        assert qdrant_store.count() == 3

    def test_upsert_byte_capped_batching(self, qdrant_store: QdrantStore) -> None:
        # A tiny byte cap must split the upsert into several requests without
        # losing points (server mode rejects requests > 32 MiB).
        n = qdrant_store.upsert(CHUNKS, VECTORS, batch_size=256, max_batch_bytes=1)
        assert n == 3
        assert qdrant_store.count() == 3
        assert qdrant_store.search(QUERY, k=1)[0].chunk.chunk_id == "a#0"

    def test_payload_roundtrip_keeps_citation_metadata(
        self, qdrant_store: QdrantStore
    ) -> None:
        chunk = make_chunk("a#0", max_freshness=date(2025, 3, 4), text="alpha")
        qdrant_store.upsert([chunk], VECTORS[:1])
        hit = qdrant_store.search(QUERY, k=1)[0]
        assert hit.chunk.text == "alpha"
        assert hit.chunk.url == chunk.url
        assert hit.chunk.max_freshness == date(2025, 3, 4)
        assert isinstance(hit.chunk.max_freshness, date)

    def test_search_filters(self, qdrant_store: QdrantStore) -> None:
        fresh = make_chunk("fresh#0", max_freshness=date(2026, 6, 1))
        letter = make_chunk("l#0", source="asnr-inspection-letter")
        chunks = [*CHUNKS, fresh, letter]
        extra = np.array([[1, 0, 0, 0], [1, 0, 0, 0]], dtype=np.float32)
        qdrant_store.upsert(chunks, np.vstack([VECTORS, extra]))
        hits = qdrant_store.search(QUERY, k=10, max_freshness=date(2025, 12, 31))
        assert "fresh#0" not in {h.chunk.chunk_id for h in hits}
        hits = qdrant_store.search(QUERY, k=10, sources=["asnr-inspection-letter"])
        assert [h.chunk.chunk_id for h in hits] == ["l#0"]

    def test_shape_mismatch_raises(self, qdrant_store: QdrantStore) -> None:
        with pytest.raises(ValueError, match="incompatible"):
            qdrant_store.upsert(CHUNKS, VECTORS[:2])
        with pytest.raises(ValueError, match="store dim"):
            qdrant_store.search(np.array([1.0, 0.0], dtype=np.float32))

    def test_from_files(self, tmp_path: Path) -> None:
        chunks_path = tmp_path / "chunks.jsonl"
        emb_path = tmp_path / "emb.npy"
        NumpyStore(CHUNKS, VECTORS).save(chunks_path, emb_path)
        store = QdrantStore.from_files(
            tmp_path / "qdrant", chunks_path, emb_path, "test"
        )
        assert store.count() == 3
        assert FRESHNESS_ORD_KEY not in store.search(QUERY, k=1)[0].chunk.model_dump()
        store.client.close()
