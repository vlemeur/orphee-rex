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
from orphee.store import open_store
from orphee.store.qdrant_store import DEFAULT_COLLECTION, DEFAULT_STORE_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", default="results/eval/questions.jsonl")
    parser.add_argument("--k", type=int, default=10)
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
    report = evaluate_retrieval(
        store,
        embedder,
        questions,
        k=args.k,
        max_freshness=args.max_freshness,
        limit=args.limit,
    )
    report.save(args.out)
    print(
        f"backend={report.backend} k={report.k} cutoff={report.max_freshness} "
        f"questions={report.n_questions}"
    )
    for r in report.results:
        top = f"{r.scores[0]:.3f}" if r.scores else "-"
        print(
            f"  {r.id}  recall@{report.k}={r.recall:.2f}  "
            f"mrr={r.reciprocal_rank:.2f}  top={top}  {r.question[:70]}"
        )
    print(
        f"mean recall@{report.k} = {report.mean_recall_at_k:.3f}   "
        f"mean MRR = {report.mean_mrr:.3f}"
    )
    print(f"report -> {args.out}")


if __name__ == "__main__":
    main()
