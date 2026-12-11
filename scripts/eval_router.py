"""Paired router-vs-semantic evaluation on the enumeration question set (DEV only).

Runs the SAME enumeration questions (results/eval/enum-questions.jsonl, built
by `just make-questions --enum ... --out results/eval/enum-questions.jsonl`)
through both retrieval paths, with the same k and the same anti-leakage
cutoff, and reports the paired difference (structured - semantic) with a seeded
bootstrap 95% CI:

- semantic path: embed the question (cached mistral-embed) -> hybrid RRF
  (+ optional LLM rerank, like `just chat`) — the v0.1.0 chain, unchanged;
- structured path: the intent router's metadata filters (year, site, INES
  level, doc type, INSSN ref), date-sorted, capped at k — no embedding.

Metrics are set-level (docs/EVAL.md): set recall@k, set precision@k, MRR.
Reports (compare_reports-compatible rows) -> <out-prefix>-semantic.json and
<out-prefix>-structured.json. The sealed 2025-2026 holdout is NOT re-scored
here (scored once, sealed).
Examples:
    uv run python scripts/eval_router.py --k 20 --cutoff 2024-12-31
    uv run python scripts/eval_router.py --k 20 --cutoff 2024-12-31 --limit 10
"""

from __future__ import annotations

import argparse
import logging
from datetime import date
from pathlib import Path

import numpy as np

from orphee.embed import make_embedder
from orphee.env import load_env
from orphee.evaluate.enumeration import evaluate_enumeration
from orphee.evaluate.retrieval import EvalQuestion, load_questions
from orphee.pipeline.rerank import make_reranker
from orphee.router import known_sites, parse_filters, structured_search
from orphee.store import HybridSearcher, open_store
from orphee.store.base import ScoredChunk

N_BOOT = 10000
SEED = 0
METRICS = (
    ("recall", "set recall@k"),
    ("precision", "set precision@k"),
    ("reciprocal_rank", "MRR"),
)
METRIC_LABELS = dict(METRICS)


def bootstrap_ci(
    diffs: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    boot = rng.choice(diffs, size=(n_boot, len(diffs)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", default="results/eval/enum-questions.jsonl")
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument(
        "--cutoff",
        "--max-freshness",
        dest="max_freshness",
        type=date.fromisoformat,
        default=date(2024, 12, 31),
        metavar="YYYY-MM-DD",
        help="anti-leakage cutoff applied on BOTH paths",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out-prefix", default="results/eval/router")
    parser.add_argument(
        "--no-rerank", action="store_true", help="semantic path without the LLM rerank"
    )
    parser.add_argument("--candidates", type=int, default=1000)
    parser.add_argument("--rrf-k", type=int, default=20)
    parser.add_argument("--rerank-pool", type=int, default=100)
    parser.add_argument("--chunks", default="data/processed/chunks.jsonl")
    parser.add_argument("--embeddings", default="data/processed/embeddings-mistral.npy")
    parser.add_argument(
        "--embeddings-meta", default="data/processed/embeddings-mistral.meta.json"
    )
    args = parser.parse_args()
    load_env()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    embedder = make_embedder()
    store = open_store(
        "numpy",
        dim=embedder.dim,
        chunks_path=args.chunks,
        embeddings_path=args.embeddings,
        embeddings_meta_path=args.embeddings_meta,
    )
    questions = load_questions(args.questions)
    if args.limit is not None:
        questions = questions[: args.limit]
    sites = known_sites(c.site for c in store.iter_chunks())
    cutoff = args.max_freshness

    searcher = HybridSearcher(
        store,
        candidates=args.candidates,
        rrf_k=args.rrf_k,
        reranker=None if args.no_rerank else make_reranker(backend="llm"),
        rerank_pool=args.rerank_pool,
    )

    def semantic_retrieve(q: EvalQuestion) -> list[ScoredChunk]:
        vec = embedder.embed([q.question])[0]
        return searcher.search(q.question, vec, args.k, max_freshness=cutoff)

    def structured_retrieve(q: EvalQuestion) -> list[ScoredChunk]:
        filters = parse_filters(q.question, sites=sites)
        return structured_search(store, filters, args.k, max_freshness=cutoff)

    report_sem = evaluate_enumeration(
        questions,
        semantic_retrieve,
        path="semantic",
        k=args.k,
        max_freshness=cutoff,
        cache_objs=(embedder, searcher),
    )
    report_str = evaluate_enumeration(
        questions,
        structured_retrieve,
        path="structure",
        k=args.k,
        max_freshness=cutoff,
        cache_objs=(),
    )
    out_prefix = Path(args.out_prefix)
    sem_path = out_prefix.with_name(out_prefix.name + "-semantic.json")
    str_path = out_prefix.with_name(out_prefix.name + "-structured.json")
    report_sem.save(sem_path)
    report_str.save(str_path)
    print(
        f"semantic   -> {sem_path}  recall@k={report_sem.mean_recall_at_k:.3f} "
        f"precision@k={report_sem.mean_precision_at_k:.3f} "
        f"MRR={report_sem.mean_mrr:.3f}"
    )
    print(
        f"structured -> {str_path}  recall@k={report_str.mean_recall_at_k:.3f} "
        f"precision@k={report_str.mean_precision_at_k:.3f} "
        f"MRR={report_str.mean_mrr:.3f}"
    )

    by_id_sem = {r.id: r for r in report_sem.results}
    by_id_str = {r.id: r for r in report_str.results}
    ids = sorted(set(by_id_sem) & set(by_id_str))
    print(
        f"\npaired comparison (structured - semantic), n={len(ids)}, "
        f"k={args.k}, cutoff={cutoff}:"
    )
    for key, label in METRICS:
        d = np.array(
            [getattr(by_id_str[i], key) - getattr(by_id_sem[i], key) for i in ids],
            dtype=float,
        )
        lo, hi = bootstrap_ci(d)
        print(f"  {label}: diff={d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    print("\n(holdout 2025-2026 sealed: not re-scored here)")


if __name__ == "__main__":
    main()
