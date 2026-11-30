"""Build/refresh a persistent vector store from chunks + embeddings (offline).

Only the qdrant backend needs a build step: chunks + embeddings are upserted
into the embedded local collection under --store-dir (no server, no network).
The numpy backend needs no build — it reads chunks.jsonl + .npy directly.
Examples:
    uv run python scripts/build_store.py                # full corpus, local store
    uv run python scripts/build_store.py --limit 5000   # smoke
    uv run python scripts/build_store.py --url http://localhost:6333  # into a server
"""

from __future__ import annotations

import argparse
import logging

import numpy as np

from orphee.data.chunk import load_chunks
from orphee.env import load_env
from orphee.store.qdrant_store import DEFAULT_COLLECTION, DEFAULT_STORE_DIR, QdrantStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=["qdrant"],
        default="qdrant",
        help="only qdrant needs a build step (numpy reads the files directly)",
    )
    parser.add_argument("--chunks", default="data/processed/chunks.jsonl")
    parser.add_argument("--embeddings", default="data/processed/embeddings-mistral.npy")
    parser.add_argument("--store-dir", default=DEFAULT_STORE_DIR)
    parser.add_argument(
        "--url",
        default=None,
        help="target a running Qdrant server (e.g. http://localhost:6333, "
        "the `just ui` container) instead of the local embedded store",
    )
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None, help="max chunks to upsert")
    args = parser.parse_args()
    load_env()  # .env at project root, if present
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    # qdrant-client logs one line per HTTP request — keep the output readable
    logging.getLogger("httpx").setLevel(logging.WARNING)

    chunks = load_chunks(args.chunks)
    vectors = np.load(args.embeddings)
    if args.limit is not None:
        chunks = chunks[: args.limit]
        vectors = vectors[: args.limit]
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        parser.error(
            f"embeddings shape {vectors.shape} does not match {len(chunks)} chunks"
        )
    store = QdrantStore(
        args.store_dir,
        collection=args.collection,
        dim=int(vectors.shape[1]),
        url=args.url,
    )
    n = store.upsert(chunks, vectors, batch_size=args.batch_size)
    target = store.url or store.store_dir
    print(
        f"\n{store.name} store: collection={store.collection} target={target} "
        f"points={store.count()} (upserted {n}, dim={store.dim})"
    )


if __name__ == "__main__":
    main()
