"""Vector stores: one retrieval surface (VectorStore), two backends.

- NumpyStore: exact cosine over data/processed/*.npy — the realistic default.
- QdrantStore: embedded local-mode Qdrant collection — learning backend.
"""

from orphee.store.base import ScoredChunk, VectorStore
from orphee.store.numpy_store import NumpyStore
from orphee.store.qdrant_store import QdrantStore

__all__ = [
    "NumpyStore",
    "QdrantStore",
    "ScoredChunk",
    "VectorStore",
]
