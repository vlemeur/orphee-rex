"""Vector stores: one retrieval surface (VectorStore), two backends.

- NumpyStore: exact cosine over data/processed/*.npy — the realistic default.
- QdrantStore: embedded local-mode Qdrant collection (or a server via url=).
"""

from pathlib import Path

from orphee.store.base import ScoredChunk, VectorStore
from orphee.store.hybrid import HybridSearcher
from orphee.store.numpy_store import NumpyStore
from orphee.store.qdrant_store import (
    DEFAULT_COLLECTION,
    DEFAULT_STORE_DIR,
    QdrantStore,
)

__all__ = [
    "DEFAULT_COLLECTION",
    "DEFAULT_STORE_DIR",
    "HybridSearcher",
    "NumpyStore",
    "QdrantStore",
    "ScoredChunk",
    "VectorStore",
    "open_store",
]


def open_store(
    backend: str,
    *,
    dim: int,
    chunks_path: Path | str = "data/processed/chunks.jsonl",
    embeddings_path: Path | str = "data/processed/embeddings-mistral.npy",
    embeddings_meta_path: Path | str | None = (
        "data/processed/embeddings-mistral.meta.json"
    ),
    store_dir: Path | str = DEFAULT_STORE_DIR,
    collection: str = DEFAULT_COLLECTION,
    url: str | None = None,
) -> VectorStore:
    """Open a store by backend name: "numpy" (from files) or "qdrant"."""
    if backend == "numpy":
        return NumpyStore.from_files(chunks_path, embeddings_path, embeddings_meta_path)
    if backend == "qdrant":
        return QdrantStore(store_dir, collection=collection, dim=dim, url=url)
    raise ValueError(f"unknown backend: {backend!r} (expected 'numpy' or 'qdrant')")
