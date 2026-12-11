"""Set-level evaluation for enumeration questions (strict typing).

An enumeration question ("Quels incidents INES de niveau 2 en 2023 sur le site
X ?") has a gold SET of documents R(q). Two set-level metrics (formal
definitions in docs/EVAL.md):

- **set recall@k**(q) = |D(q,k) ∩ R(q)| / |R(q)| — did the top-k cover the
  whole gold set? (same doc-level recall@k as the retrieval eval);
- **set precision@k**(q) = |D(q,k) ∩ R(q)| / |D(q,k)| — an enumeration that
  drowns the list in irrelevant passages is a failure, even with recall = 1.

``evaluate_enumeration`` runs any retrieval callable (structured path or
semantic chain) over the question set and produces a report whose per-question
rows carry ``recall`` / ``reciprocal_rank`` so the existing
``scripts/compare_reports.py`` (paired diff + bootstrap 95% CI) works unchanged
on the two paths.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from orphee.evaluate.retrieval import EvalQuestion, mrr, recall_at_k
from orphee.evaluate.stats import RunStats, cache_snapshot, collect_caches
from orphee.store.base import ScoredChunk


def set_precision_at_k(
    retrieved_doc_ids: list[str], gold_doc_ids: list[str], k: int
) -> float:
    """Fraction of the top-k retrieved docs that are gold (0 if none retrieved)."""
    if k <= 0:
        return 0.0
    retrieved = set(retrieved_doc_ids[:k])
    if not retrieved:
        return 0.0
    return len(retrieved & set(gold_doc_ids)) / len(retrieved)


@dataclass
class EnumQuestionResult:
    """Per-question outcome of one enumeration eval run."""

    id: str
    question: str
    recall: float  # set recall@k (compare_reports-compatible key)
    reciprocal_rank: float  # MRR (compare_reports-compatible key)
    precision: float  # set precision@k
    retrieved_doc_ids: list[str]
    gold_doc_ids: list[str]


@dataclass
class EnumReport:
    """Aggregated enumeration report: set-level means + per-question rows."""

    path: str  # "structure" | "semantique"
    k: int
    max_freshness: date | None
    n_questions: int
    mean_recall_at_k: float
    mean_precision_at_k: float
    mean_mrr: float
    results: list[EnumQuestionResult]
    stats: RunStats | None = None

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "path": self.path,
            "k": self.k,
            "max_freshness": (
                self.max_freshness.isoformat() if self.max_freshness else None
            ),
            "n_questions": self.n_questions,
            "mean_recall_at_k": self.mean_recall_at_k,
            "mean_precision_at_k": self.mean_precision_at_k,
            "mean_mrr": self.mean_mrr,
            "stats": self.stats.to_dict() if self.stats else None,
            "results": [asdict(r) for r in self.results],
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8",
        )


def evaluate_enumeration(
    questions: list[EvalQuestion],
    retrieve: Callable[[EvalQuestion], list[ScoredChunk]],
    *,
    path: str,
    k: int = 20,
    max_freshness: date | None = None,
    cache_objs: tuple = (),
) -> EnumReport:
    """Run ``retrieve`` per question and score set recall/precision + MRR.

    ``retrieve`` encapsulates the path under test (structured metadata filter
    or semantic hybrid chain) and must already apply the anti-leakage cutoff.
    """
    t_start = time.perf_counter()
    caches = collect_caches(*cache_objs)
    hits0, misses0 = cache_snapshot(caches)
    results: list[EnumQuestionResult] = []
    per_q_ms: list[float] = []
    for q in questions:
        t0 = time.perf_counter()
        hits = retrieve(q)
        per_q_ms.append((time.perf_counter() - t0) * 1000.0)
        retrieved = [h.chunk.doc_id for h in hits]
        results.append(
            EnumQuestionResult(
                id=q.id,
                question=q.question,
                recall=recall_at_k(retrieved, q.doc_ids, k),
                reciprocal_rank=mrr(retrieved, q.doc_ids),
                precision=set_precision_at_k(retrieved, q.doc_ids, k),
                retrieved_doc_ids=retrieved[:k],
                gold_doc_ids=list(q.doc_ids),
            )
        )
    wall_s = time.perf_counter() - t_start
    hits1, misses1 = cache_snapshot(caches)
    stats = RunStats.build(
        wall_s,
        per_q_ms,
        est_input_tokens=sum(len(q.question) for q in questions),
        hits_delta=hits1 - hits0,
        misses_delta=misses1 - misses0,
    )
    n = len(results)
    return EnumReport(
        path=path,
        k=k,
        max_freshness=max_freshness,
        n_questions=n,
        mean_recall_at_k=sum(r.recall for r in results) / n if n else 0.0,
        mean_precision_at_k=sum(r.precision for r in results) / n if n else 0.0,
        mean_mrr=sum(r.reciprocal_rank for r in results) / n if n else 0.0,
        results=results,
        stats=stats,
    )
