"""Semantic retrieval over the chunk store (query embedded via cached mistral-embed).

Backends: numpy (default — exact cosine over data/processed/*.npy, no build
step) or qdrant (embedded local collection built by `just store-build`).
The query embedding goes through the payload-hash disk cache, so repeated
queries never re-call the API. --max-freshness enforces the anti-leakage
cutoff (chunks newer than the date are excluded before scoring).

The intent router (deterministic, no API) runs first: enumeration queries
(quantifier + metadata anchor) take the structured path — exact metadata
filters, date-sorted, no embedding call; all others take the semantic path
below. --no-route disables the router (A/B comparison).
Examples:
    uv run python scripts/retrieve.py "incident sur le système EDE en 2021" --k 5
    uv run python scripts/retrieve.py "..." --backend qdrant --k 8 --json
    uv run python scripts/retrieve.py "..." --max-freshness 2024-12-31 \
        --source asnr-incident-notice
    uv run python scripts/retrieve.py "Quels incidents INES de niveau 2 en 2023 ?"
    uv run python scripts/retrieve.py "..." --no-route
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date

from orphee.embed import make_embedder
from orphee.env import load_env
from orphee.router import known_sites, route_query
from orphee.store import HybridSearcher, open_store
from orphee.store.qdrant_store import DEFAULT_COLLECTION, DEFAULT_STORE_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="natural-language question")
    parser.add_argument("--backend", choices=["numpy", "qdrant"], default="numpy")
    parser.add_argument("--k", type=int, default=8, help="number of chunks to return")
    parser.add_argument(
        "--cutoff",
        "--max-freshness",
        dest="max_freshness",
        type=date.fromisoformat,
        default=None,
        metavar="YYYY-MM-DD",
        help="anti-leakage cutoff: exclude chunks with max_freshness after this date",
    )
    parser.add_argument(
        "--source",
        action="append",
        default=None,
        help="restrict to this chunk source (repeatable), e.g. asnr-incident-notice",
    )
    parser.add_argument("--chunks", default="data/processed/chunks.jsonl")
    parser.add_argument("--embeddings", default="data/processed/embeddings-mistral.npy")
    parser.add_argument(
        "--embeddings-meta", default="data/processed/embeddings-mistral.meta.json"
    )
    parser.add_argument("--store-dir", default=DEFAULT_STORE_DIR)
    parser.add_argument(
        "--url",
        default=None,
        help="query a running Qdrant server (e.g. http://localhost:6333, "
        "the `just ui` container) instead of the local embedded store",
    )
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="re-rank the vector top-N with a lexical score on title+text "
        "(helps inspection letters, whose signal is in the title)",
    )
    parser.add_argument("--candidates", type=int, default=1000)
    parser.add_argument(
        "--rrf-k", type=int, default=20, help="RRF fusion constant (hybrid mode)"
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="re-score the fused top-pool with a reranker (default backend: llm, "
        "disk-cached)",
    )
    parser.add_argument("--rerank-backend", choices=["llm", "api"], default="llm")
    parser.add_argument("--rerank-pool", type=int, default=100)
    parser.add_argument("--json", action="store_true", help="print results as JSONL")
    parser.add_argument(
        "--no-route",
        action="store_true",
        help="disable the intent router: always use the semantic search (A/B)",
    )
    args = parser.parse_args()
    load_env()  # .env at project root, if present
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    # qdrant-client logs one line per HTTP request — keep the output readable
    logging.getLogger("httpx").setLevel(logging.WARNING)

    embedder = make_embedder()
    store = open_store(
        args.backend,
        dim=embedder.dim,
        chunks_path=args.chunks,
        embeddings_path=args.embeddings,
        embeddings_meta_path=args.embeddings_meta,
        store_dir=args.store_dir,
        collection=args.collection,
        url=args.url,
    )
    route_label = "off"
    results = None
    if not args.no_route:
        sites = known_sites(c.site for c in store.iter_chunks())
        routed, struct_hits = route_query(
            args.query,
            store,
            sites=sites,
            k=args.k,
            max_freshness=args.max_freshness,
            sources=args.source,
        )
        route_label = routed.intent.value
        if struct_hits is not None:
            results = struct_hits  # structured path: no query embedding needed
    if results is None:
        query_vec = embedder.embed([args.query])[0]
        if args.hybrid:
            from orphee.pipeline.rerank import make_reranker

            searcher = HybridSearcher(
                store,
                candidates=args.candidates,
                rrf_k=args.rrf_k,
                reranker=(
                    make_reranker(backend=args.rerank_backend) if args.rerank else None
                ),
                rerank_pool=args.rerank_pool,
            )
            results = searcher.search(
                args.query,
                query_vec,
                args.k,
                max_freshness=args.max_freshness,
                sources=args.source,
            )
        else:
            results = store.search(
                query_vec, args.k, max_freshness=args.max_freshness, sources=args.source
            )

    if args.json:
        for rank, hit in enumerate(results, start=1):
            record = {
                "rank": rank,
                "score": hit.score,
                "route": route_label,
                **hit.chunk.model_dump(mode="json"),
            }
            print(json.dumps(record, ensure_ascii=False))
        return
    print(
        f"store={store.name} dim={store.dim} count={store.count()} "
        f"route={route_label} k={args.k} query={args.query!r}"
    )
    for rank, hit in enumerate(results, start=1):
        c = hit.chunk
        excerpt = c.text[:300].replace("\n", " ")
        print(
            f"\n#{rank}  score={hit.score:.4f}  {c.source}  "
            f"publié={c.published}  freshness={c.max_freshness}"
        )
        print(f"    {c.title}")
        print(f"    {c.url}")
        print(f"    {excerpt}...")


if __name__ == "__main__":
    main()
