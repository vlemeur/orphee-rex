"""Retrieval eval: recall@k / MRR of the vector store over a question set.

Reads results/eval/questions.jsonl (built by `just make-questions`), embeds
each question via the cached mistral-embed, searches the store top-k with
the anti-leakage cutoff (--max-freshness: only chunks with max_freshness <=
cutoff are eligible), scores at DOCUMENT level, prints a per-question table
and writes a JSON report.
Examples:
    uv run python scripts/eval_retrieval.py --k 10 --max-freshness 2024-12-31
    uv run python scripts/eval_retrieval.py --k 20 --backend qdrant \
        --url http://localhost:6333
"""

from __future__ import annotations

import argparse
import logging
from datetime import date

from orphee.embed import make_embedder
from orphee.env import load_env
from orphee.evaluate import evaluate_retrieval, load_questions
from orphee.store import HybridSearcher, open_store
from orphee.store.qdrant_store import DEFAULT_COLLECTION, DEFAULT_STORE_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", default="results/eval/questions.jsonl")
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="re-rank the vector top-N with a lexical score on title+text",
    )
    parser.add_argument("--candidates", type=int, default=1000)
    parser.add_argument(
        "--rrf-k", type=int, default=20, help="RRF fusion constant (hybrid mode)"
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="re-score the fused top-pool with a reranker (default backend: llm)",
    )
    parser.add_argument(
        "--rerank-backend",
        choices=["llm", "api"],
        default="llm",
        help="llm = listwise chat reranker (default); api = POST /v1/rerank",
    )
    parser.add_argument("--rerank-pool", type=int, default=100)
    parser.add_argument(
        "--rank-probe",
        type=int,
        default=100,
        help="search deeper than k to record the gold's true rank",
    )
    parser.add_argument(
        "--cutoff",
        "--max-freshness",
        dest="max_freshness",
        type=date.fromisoformat,
        default=None,
        metavar="YYYY-MM-DD",
        help="anti-leakage cutoff: only chunks with max_freshness <= this date",
    )
    parser.add_argument("--backend", choices=["numpy", "qdrant"], default="numpy")
    parser.add_argument(
        "--url", default=None, help="qdrant server url, e.g. http://localhost:6333"
    )
    parser.add_argument("--chunks", default="data/processed/chunks.jsonl")
    parser.add_argument("--embeddings", default="data/processed/embeddings-mistral.npy")
    parser.add_argument(
        "--embeddings-meta", default="data/processed/embeddings-mistral.meta.json"
    )
    parser.add_argument("--store-dir", default=DEFAULT_STORE_DIR)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--limit", type=int, default=None, help="max questions to eval")
    parser.add_argument("--out", default="results/eval/retrieval.json")
    args = parser.parse_args()
    load_env()  # .env at project root, if present
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    questions = load_questions(args.questions)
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
    hybrid = None
    if args.hybrid:
        from orphee.pipeline.rerank import make_reranker

        hybrid = HybridSearcher(
            store,
            candidates=args.candidates,
            rrf_k=args.rrf_k,
            reranker=(
                make_reranker(backend=args.rerank_backend) if args.rerank else None
            ),
            rerank_pool=args.rerank_pool,
        )
    report = evaluate_retrieval(
        store,
        embedder,
        questions,
        k=args.k,
        max_freshness=args.max_freshness,
        limit=args.limit,
        hybrid=hybrid,
        rank_probe=args.rank_probe,
    )
    report.save(args.out)
    print(
        f"backend={report.backend} k={report.k} hybrid={args.hybrid} "
        f"rerank={args.rerank} cutoff={report.max_freshness} "
        f"questions={report.n_questions}"
    )
    for r in report.results:
        top = f"{r.scores[0]:.3f}" if r.scores else "-"
        rank = str(r.gold_best_rank) if r.gold_best_rank is not None else "absent"
        print(
            f"  {r.id}  recall@{report.k}={r.recall:.2f}  mrr={r.reciprocal_rank:.2f}  "
            f"gold_rank={rank}  top={top}  {r.question[:60]}"
        )
    print(
        f"mean recall@{report.k} = {report.mean_recall_at_k:.3f}   "
        f"mean MRR = {report.mean_mrr:.3f}"
    )
    if report.stats is not None:
        s = report.stats
        print(
            f"run: wall={s.wall_s:.2f}s  per-q mean={s.mean_ms:.1f}ms "
            f"p50={s.p50_ms:.1f}ms p95={s.p95_ms:.1f}ms  "
            f"api_calls={s.api_calls} cache_hit_rate={s.cache_hit_rate:.1%} "
            f"est_cost=${s.est_cost_usd:.4f}"
        )
    print(f"report -> {args.out}")


if __name__ == "__main__":
    main()
