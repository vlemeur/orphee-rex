"""LLM-as-judge faithfulness eval (answers judged against the cited excerpts).

Re-runs the cited RAG pipeline over the eval questions — embed/rerank/chat calls
are payload-hash disk-cached, so only the JUDGE calls can hit the API — then
scores each answer's groundedness with a judge LLM (one cached call per
answer). Report -> results/eval/chat-judge.json
Examples:
    uv run python scripts/eval_judge.py --k 8 --cutoff 2024-12-31 --limit 50
    uv run python scripts/eval_judge.py --judge-model mistral-medium-latest
"""

from __future__ import annotations

import argparse
import logging
from datetime import date

from orphee.embed import make_embedder
from orphee.embed.client import DEFAULT_CHAT_MODEL, MistralChat
from orphee.env import load_env
from orphee.evaluate import evaluate_judged, load_questions
from orphee.evaluate.judge import MistralJudge
from orphee.pipeline.chat import DEFAULT_UI_CHAT_MODEL
from orphee.pipeline.rerank import make_reranker
from orphee.store import HybridSearcher, open_store
from orphee.store.qdrant_store import DEFAULT_COLLECTION, DEFAULT_STORE_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", default="results/eval/questions.jsonl")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--cutoff",
        "--max-freshness",
        dest="max_freshness",
        type=date.fromisoformat,
        default=None,
        metavar="YYYY-MM-DD",
    )
    parser.add_argument("--rerank", dest="rerank", action="store_true", default=True)
    parser.add_argument("--no-rerank", dest="rerank", action="store_false")
    parser.add_argument("--rerank-pool", type=int, default=100)
    parser.add_argument("--candidates", type=int, default=1000)
    parser.add_argument("--rrf-k", type=int, default=20)
    parser.add_argument("--min-cosine", type=float, default=0.75)
    parser.add_argument("--no-negatives", action="store_true")
    parser.add_argument(
        "--chat-model", default=DEFAULT_UI_CHAT_MODEL, help="model that answered"
    )
    parser.add_argument(
        "--judge-model",
        default=DEFAULT_CHAT_MODEL,
        help="judge model (every judge call is payload-cached)",
    )
    parser.add_argument("--backend", choices=["numpy", "qdrant"], default="numpy")
    parser.add_argument("--url", default=None)
    parser.add_argument("--chunks", default="data/processed/chunks.jsonl")
    parser.add_argument("--embeddings", default="data/processed/embeddings-mistral.npy")
    parser.add_argument(
        "--embeddings-meta", default="data/processed/embeddings-mistral.meta.json"
    )
    parser.add_argument("--store-dir", default=DEFAULT_STORE_DIR)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--out", default="results/eval/chat-judge.json")
    args = parser.parse_args()
    load_env()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    questions = load_questions(args.questions)
    if args.limit is not None:
        questions = questions[: args.limit]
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
    searcher = HybridSearcher(
        store,
        candidates=args.candidates,
        rrf_k=args.rrf_k,
        reranker=make_reranker(backend="llm") if args.rerank else None,
        rerank_pool=args.rerank_pool,
    )
    report = evaluate_judged(
        store,
        embedder,
        searcher,
        questions,
        chat=MistralChat(),
        judge=MistralJudge(model=args.judge_model),
        k=args.k,
        max_freshness=args.max_freshness,
        min_cosine=args.min_cosine,
        include_negatives=not args.no_negatives,
        model=args.chat_model,
    )
    report.save(args.out)
    print(
        f"judge eval: k={report.k} judge={args.judge_model} "
        f"cutoff={report.max_freshness} questions={report.n_questions}"
    )
    for r in report.results:
        score = f"{r.score:.2f}" if r.score is not None else "-"
        print(
            f"  {r.id} [{r.kind}] {r.verdict} score={score} gold_cited={r.gold_cited} "
            f"unsupported={len(r.unsupported)}  {r.question[:50]}"
        )
    print(
        f"judged positives: mean_score={report.mean_score:.3f} "
        f"grounded={report.frac_grounded:.3f} "
        f"hallucinated={report.frac_hallucinated:.3f} "
        f"gold_cited={report.mean_gold_cited:.3f}"
    )
    print(f"negatives: abstained={report.mean_abstained:.3f}")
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
