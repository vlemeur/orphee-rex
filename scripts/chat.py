"""Cited RAG chat over the ASNR corpus (query embedded + retrieval + chat, all cached).

Pipeline: the intent router classifies the query first (deterministic rules,
no API). Enumeration queries (quantifier + metadata anchor: year, site, INES
level, doc type, INSSN ref) take the STRUCTURED path — exact metadata filters
over the chunks, date-sorted, capped at k, no embedding, no cosine abstention.
All other queries take the SEMANTIC path, unchanged: embed the query (cached
mistral-embed) -> hybrid RRF search (vector top-1000 + lexical anchors),
optionally reranked (top-100) -> top-k chunks as numbered context [n] ->
chat model (default mistral-medium-latest, temperature 0, disk-cached;
--chat-model to override) -> answer with [n] citations.
Abstention if the best cosine is below --min-cosine (semantic path only).
--no-route disables the router (A/B comparison against the pure semantic chain).
Examples:
    uv run python scripts/chat.py "Quels incidents INES de niveau 2 en 2023 ?"
    uv run python scripts/chat.py "..." --k 8 --cutoff 2024-12-31 --no-rerank
    uv run python scripts/chat.py "..." --no-route
"""

from __future__ import annotations

import argparse
import logging
from datetime import date

from orphee.embed import make_embedder
from orphee.embed.client import MistralChat
from orphee.env import load_env
from orphee.pipeline.chat import DEFAULT_UI_CHAT_MODEL, answer, retrieve_context
from orphee.pipeline.rerank import make_reranker
from orphee.router import known_sites, route_query
from orphee.store import HybridSearcher, open_store
from orphee.store.base import ScoredChunk
from orphee.store.qdrant_store import DEFAULT_COLLECTION, DEFAULT_STORE_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="natural-language question")
    parser.add_argument("--k", type=int, default=8, help="chunks used as context")
    parser.add_argument("--backend", choices=["numpy", "qdrant"], default="numpy")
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
        "--source", action="append", default=None, help="restrict to this source"
    )
    parser.add_argument(
        "--no-hybrid", action="store_true", help="plain vector search (no RRF lexical)"
    )
    parser.add_argument(
        "--no-rerank", action="store_true", help="skip the reranking pass (hybrid mode)"
    )
    parser.add_argument(
        "--no-route",
        action="store_true",
        help="disable the intent router: always use the semantic chain (A/B)",
    )
    parser.add_argument("--candidates", type=int, default=1000)
    parser.add_argument("--rrf-k", type=int, default=20)
    parser.add_argument("--rerank-pool", type=int, default=100)
    parser.add_argument(
        "--min-cosine",
        type=float,
        default=0.75,
        help="abstain below this best-cosine (default 0.75; 0 disables)",
    )
    parser.add_argument(
        "--chat-model",
        default=DEFAULT_UI_CHAT_MODEL,
        help="chat model for the answer (every call is payload-cached)",
    )
    parser.add_argument("--chunks", default="data/processed/chunks.jsonl")
    parser.add_argument("--embeddings", default="data/processed/embeddings-mistral.npy")
    parser.add_argument(
        "--embeddings-meta", default="data/processed/embeddings-mistral.meta.json"
    )
    parser.add_argument("--store-dir", default=DEFAULT_STORE_DIR)
    parser.add_argument("--url", default=None, help="query a Qdrant server instead")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    args = parser.parse_args()
    load_env()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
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
    hits: list[ScoredChunk] | None = None
    top_cosine: float | None = None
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
            # structured path: exact metadata match, no embedding, no cosine
            # abstention (top_cosine=None) — same cited-chat contract downstream
            hits = struct_hits
            logging.info(
                "route=structured filters=%s hits=%d",
                routed.filters,
                len(struct_hits),
            )
    if hits is None:
        if args.no_hybrid:
            searcher = None
        else:
            searcher = HybridSearcher(
                store,
                candidates=args.candidates,
                rrf_k=args.rrf_k,
                reranker=None if args.no_rerank else make_reranker(backend="llm"),
                rerank_pool=args.rerank_pool,
            )
        hits, top_cosine = retrieve_context(
            store,
            embedder,
            searcher,
            args.query,
            args.k,
            max_freshness=args.max_freshness,
            sources=args.source,
        )

    text = answer(
        args.query,
        hits,
        MistralChat(),
        min_cosine=args.min_cosine,
        top_cosine=top_cosine,
        model=args.chat_model,
    )
    top_str = f"{top_cosine:.3f}" if top_cosine is not None else "n/a (structure)"
    print(
        f"route={route_label}  cosine(top1)={top_str}  k={args.k}  "
        f"model={args.chat_model}  query={args.query!r}\n"
    )
    print(text)
    print("\nSources:")
    for n, hit in enumerate(hits, start=1):
        c = hit.chunk
        print(f"  [{n}] score={hit.score:.3f}  {c.title}  ({c.published})")
        print(f"      {c.url}")


if __name__ == "__main__":
    main()
