"""Deterministic local embedder (hashing trick) — offline demo/tests, no API key.

Not a semantic model: each text is embedded by accumulating signed hashes of
its content tokens into a fixed-dim vector (the hashing trick), then
L2-normalized. Texts sharing content words get a non-trivial cosine, which is
enough for the offline demo pipeline (and its mini eval) to behave like a real
retriever. It is NOT a quality replacement for mistral-embed — it exists so
`just demo` and the offline test suite run with zero network and zero API key.

Default dim is 1024 (same as mistral-embed), so the rest of the pipeline
(stores, eval, chat) treats it as a drop-in Embedder.
"""

from __future__ import annotations

import hashlib

import numpy as np

from orphee.embed.client import MISTRAL_EMBED_DIM
from orphee.pipeline.textutil import tokens

HASH_EMBED_DIM = MISTRAL_EMBED_DIM  # drop-in with the API embedder


class HashEmbedder:
    """Embedder Protocol implementation: signed token hashes, L2-normalized."""

    name = "hash"
    model = "hash-blake2b-token"

    def __init__(self, dim: int = HASH_EMBED_DIM) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in tokens(text, min_len=3):
                h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(h[:4], "little") % self.dim
                mat[row, idx] += 1.0 if h[4] & 1 else -1.0
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return (mat / norms).astype(np.float32)
