"""Fully offline end-to-end demo on the examples/demo mini-corpus.

Runs the real pipeline (raw cache -> ingest -> chunk -> embed -> store ->
hybrid retrieve -> cited chat -> retrieval/chat eval) with NO network and NO
API key, so a fresh clone can see the whole system in seconds. Backends are
deterministic: HashEmbedder (token hashing, 1024-d) + DemoChat (extractive
citations).

Examples:
    uv run python scripts/demo.py                          # offline, defaults
    uv run python scripts/demo.py --out-dir data/demo --k 5
"""

from __future__ import annotations

import argparse
import logging

from orphee.demo.core import DEMO_ROOT, run_demo
from orphee.pipeline.chat import parse_citations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", default="data/demo", help="output dir (gitignored data/)"
    )
    parser.add_argument("--k", type=int, default=5, help="chunks used as context")
    parser.add_argument(
        "--questions", default=None, help="default examples/demo/questions.jsonl"
    )
    parser.add_argument("--max-chars", type=int, default=2000)
    parser.add_argument("--overlap-chars", type=int, default=400)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    print(f"orphee-rex demo — corpus: {DEMO_ROOT}  out: {args.out_dir}")
    print(f"embedder=hash  chat=template  k={args.k}\n")
    result = run_demo(
        args.out_dir,
        questions_path=args.questions,
        k=args.k,
        max_chars=args.max_chars,
        overlap_chars=args.overlap_chars,
    )

    for source, report in result.ingests.items():
        print(f"ingest {source}: {report.parsed}/{report.total} parsed")
    cr = result.chunk_report
    print(
        f"chunk: {cr.documents} docs -> {cr.chunks} chunks "
        f"({cr.max_chars}/{cr.overlap_chars} chars)"
    )
    print(
        f"store: numpy, {result.store.count()} chunks, dim={result.store.dim} "
        f"-> {args.out_dir}/processed/"
    )
    r = result.retrieval
    print(
        f"\nretrieval eval: n={r.n_questions} k={r.k} "
        f"recall@{r.k}={r.mean_recall_at_k:.3f} MRR={r.mean_mrr:.3f}"
    )
    c = result.chat
    print(
        f"chat eval: n={c.n_questions} answered={c.mean_answered:.3f} "
        f"gold_cited={c.mean_gold_cited:.3f} abstained(neg)={c.mean_abstained:.3f}"
    )

    q, intent, n_hits, doc_ids = result.routed
    print(
        f"\nintent router: {q!r} -> {intent} "
        f"({n_hits} passage(s): {', '.join(doc_ids)})"
    )

    print("\n--- cited Q&A (hybrid retrieval + chat) ---")
    for question, text, top_cosine in result.qa:
        print(f"\nQ: {question}   (top cosine={top_cosine:.3f})")
        print(text)
        print(f"citations: {parse_citations(text)}")


if __name__ == "__main__":
    main()
