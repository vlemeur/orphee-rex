"""Recall@k / MRR retrieval evaluation over a question set (strict typing).

Each EvalQuestion carries its gold documents (doc_ids). The store retrieves
top-k CHUNKS, but scoring is at DOCUMENT level: a retrieved chunk counts as
relevant iff its doc_id is in the gold set — one question may span several
documents (e.g. "all EDE incidents"), and recall@k measures whether the
top-k covers them all:

    recall@k(q) = | D(q,k) ∩ R(q) | / | R(q) |

where D(q,k) = doc_ids of the top-k retrieved chunks, R(q) = gold doc_ids.
MRR = 1 / rank of the first relevant document.

Anti-leakage: the store search is filtered by max_freshness <= cutoff, so a
chunk newer than the cutoff can never be retrieved — recall is honest by
construction. The sealed hold-out (results/eval/holdout.jsonl) is never used
to iterate, only scored once.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from orphee.embed.client import Embedder
from orphee.evaluate.stats import RunStats, cache_snapshot, collect_caches
from orphee.store.base import VectorStore
from orphee.store.hybrid import HybridSearcher


class EvalQuestion(BaseModel):
    """One eval question with its gold documents."""

    id: str
    question: str
    doc_ids: list[str] = Field(min_length=1)


def load_questions(path: Path | str) -> list[EvalQuestion]:
    """Load a questions JSONL; a malformed line raises ValueError with its number."""
    questions: list[EvalQuestion] = []
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    for lineno, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            questions.append(EvalQuestion.model_validate_json(line))
        except ValidationError as exc:
            raise ValueError(f"{path}:{lineno}: invalid question: {exc}") from exc
    return questions


def recall_at_k(retrieved_doc_ids: list[str], gold_doc_ids: list[str], k: int) -> float:
    """Fraction of gold documents present in the top-k retrieved docs."""
    gold = set(gold_doc_ids)
    if not gold or k <= 0:
        return 0.0
    found = set(retrieved_doc_ids[:k]) & gold
    return len(found) / len(gold)


def mrr(retrieved_doc_ids: list[str], gold_doc_ids: list[str]) -> float:
    """1 / rank of the first relevant document in the retrieved list (0 if none)."""
    gold = set(gold_doc_ids)
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in gold:
            return 1.0 / rank
    return 0.0


@dataclass
class QuestionResult:
    """Per-question outcome of one eval run."""

    id: str
    question: str
    recall: float
    reciprocal_rank: float
    retrieved_doc_ids: list[str]
    scores: list[float]
    # rank of the best gold doc within the probed top-`rank_probe`
    # (None if absent): distinguishes near-miss (11-30) from semantic failure
    gold_best_rank: int | None = None


@dataclass
class RetrievalReport:
    """Aggregated eval report: means over the question set + per-question rows."""

    backend: str
    k: int
    max_freshness: date | None
    n_questions: int
    mean_recall_at_k: float
    mean_mrr: float
    results: list[QuestionResult]
    stats: RunStats | None = None  # latency + API-cost accounting of the run

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "backend": self.backend,
            "k": self.k,
            "max_freshness": (
                self.max_freshness.isoformat() if self.max_freshness else None
            ),
            "n_questions": self.n_questions,
            "mean_recall_at_k": self.mean_recall_at_k,
            "mean_mrr": self.mean_mrr,
            "stats": self.stats.to_dict() if self.stats else None,
            "results": [asdict(r) for r in self.results],
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8",
        )


def evaluate_retrieval(
    store: VectorStore,
    embedder: Embedder,
    questions: list[EvalQuestion],
    k: int = 10,
    max_freshness: date | None = None,
    limit: int | None = None,
    hybrid: HybridSearcher | None = None,
    rank_probe: int = 100,
) -> RetrievalReport:
    """Embed each question (batched, disk-cached) and search the store top-k.

    The anti-leakage cutoff is passed to the store search: only chunks with
    max_freshness <= cutoff are eligible, whatever the backend. With
    ``hybrid``, the vector top-N is re-ranked lexically (title+text) first.
    ``rank_probe`` searches deeper than k to record the gold's true rank
    (near-miss vs semantic failure), at no API cost.
    """
    qs = questions[:limit] if limit is not None else questions
    t_start = time.perf_counter()
    caches = collect_caches(embedder, hybrid)
    hits0, misses0 = cache_snapshot(caches)
    vectors = embedder.embed([q.question for q in qs])
    probe = max(k, rank_probe)
    results: list[QuestionResult] = []
    per_q_ms: list[float] = []
    for q, vec in zip(qs, vectors, strict=True):
        t0 = time.perf_counter()
        if hybrid is not None:
            hits = hybrid.search(q.question, vec, probe, max_freshness=max_freshness)
        else:
            hits = store.search(vec, probe, max_freshness=max_freshness)
        per_q_ms.append((time.perf_counter() - t0) * 1000.0)
        retrieved_all = [h.chunk.doc_id for h in hits]
        gold = set(q.doc_ids)
        ranks = [i + 1 for i, doc in enumerate(retrieved_all) if doc in gold]
        results.append(
            QuestionResult(
                id=q.id,
                question=q.question,
                recall=recall_at_k(retrieved_all, q.doc_ids, k),
                reciprocal_rank=mrr(retrieved_all, q.doc_ids),
                retrieved_doc_ids=retrieved_all[:k],
                scores=[h.score for h in hits[:k]],
                gold_best_rank=min(ranks) if ranks else None,
            )
        )
    wall_s = time.perf_counter() - t_start
    hits1, misses1 = cache_snapshot(caches)
    stats = RunStats.build(
        wall_s,
        per_q_ms,
        est_input_tokens=sum(len(q.question) for q in qs),
        hits_delta=hits1 - hits0,
        misses_delta=misses1 - misses0,
    )
    n = len(results)
    return RetrievalReport(
        backend=store.name,
        k=k,
        max_freshness=max_freshness,
        n_questions=n,
        mean_recall_at_k=sum(r.recall for r in results) / n if n else 0.0,
        mean_mrr=sum(r.reciprocal_rank for r in results) / n if n else 0.0,
        results=results,
        stats=stats,
    )
