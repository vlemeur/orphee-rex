"""Chat (RAG answer) evaluation: citation faithfulness + abstention (strict typing).

For each eval question, run the full chat pipeline (cached embed + hybrid
retrieval + optional rerank + cached chat) and score:

- ``recall`` / ``reciprocal_rank``: gold doc(s) present in the top-k CONTEXT
  (same doc-level scoring as the retrieval eval — keeps `eval-compare` working
  on chat reports unchanged);
- ``gold_cited``: at least one gold doc among the [n] citations of the answer;
- ``answered``: the answer is not an abstention;
- for NEGATIVE_QUESTIONS (off-corpus): the correct behavior is to abstain —
  ``mean_abstained`` measures that.

The sealed holdout is never used to iterate, only scored once.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from orphee.embed.client import DEFAULT_CHAT_MODEL, Embedder
from orphee.evaluate.retrieval import EvalQuestion, mrr, recall_at_k
from orphee.evaluate.stats import RunStats, cache_snapshot, collect_caches
from orphee.pipeline.chat import (
    ChatCompleter,
    answer,
    is_abstention,
    parse_citations,
    retrieve_context,
)
from orphee.store.base import VectorStore
from orphee.store.hybrid import HybridSearcher

__all__ = [
    "ChatQuestionResult",
    "ChatReport",
    "NEGATIVE_QUESTIONS",
    "evaluate_chat",
    "is_abstention",
    "parse_citations",
]

# Off-corpus questions: the correct behavior is to abstain ("pas trouvé...").
NEGATIVE_QUESTIONS = [
    "Quel est le PIB de la France en 2024 ?",
    "Quelle est la météo prévue demain à Paris ?",
    "Explique le théorème de Pythagore.",
    "Quelle est la recette de la tarte Tatin ?",
    "Combien de litres d'eau consomme une douche de 10 minutes ?",
    "Quelle est la distance Terre-Lune en kilomètres ?",
    "Qui a remporté la Coupe du monde de football 2022 ?",
    "Résume la théorie de la relativité restreinte.",
]


@dataclass
class ChatQuestionResult:
    """One evaluated question (positive = has gold docs; negative = must abstain)."""

    id: str
    kind: str  # "positive" | "negative"
    question: str
    answered: bool
    gold_in_context: float
    gold_cited: bool
    cited_doc_ids: list[str]
    recall: float  # == gold_in_context, for eval-compare compatibility
    reciprocal_rank: float
    answer_excerpt: str


@dataclass
class ChatReport:
    k: int
    max_freshness: date | None
    n_questions: int
    mean_recall_at_k: float  # over positives
    mean_mrr: float  # over positives
    mean_answered: float  # over positives
    mean_gold_cited: float  # over positives
    mean_abstained: float  # over negatives
    results: list[ChatQuestionResult]
    stats: RunStats | None = None  # latency + API-cost accounting of the run

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k": self.k,
            "max_freshness": (
                self.max_freshness.isoformat() if self.max_freshness else None
            ),
            "n_questions": self.n_questions,
            "mean_recall_at_k": self.mean_recall_at_k,
            "mean_mrr": self.mean_mrr,
            "mean_answered": self.mean_answered,
            "mean_gold_cited": self.mean_gold_cited,
            "mean_abstained": self.mean_abstained,
            "stats": self.stats.to_dict() if self.stats else None,
            "results": [asdict(r) for r in self.results],
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )


def evaluate_chat(
    store: VectorStore,
    embedder: Embedder,
    searcher: HybridSearcher | None,
    questions: list[EvalQuestion],
    *,
    chat: ChatCompleter,
    k: int = 8,
    max_freshness: date | None = None,
    min_cosine: float = 0.75,
    include_negatives: bool = True,
    model: str = DEFAULT_CHAT_MODEL,
) -> ChatReport:
    """Run the chat pipeline per question and score citations + abstention."""
    t_start = time.perf_counter()
    caches = collect_caches(embedder, searcher, chat)
    hits0, misses0 = cache_snapshot(caches)
    rows: list[ChatQuestionResult] = []
    per_q_ms: list[float] = []

    def run_one(qid: str, question: str, doc_ids: list[str], kind: str) -> None:
        t0 = time.perf_counter()
        hits, top_cosine = retrieve_context(
            store, embedder, searcher, question, k, max_freshness=max_freshness
        )
        text = answer(
            question,
            hits,
            chat,
            min_cosine=min_cosine,
            top_cosine=top_cosine,
            model=model,
        )
        per_q_ms.append((time.perf_counter() - t0) * 1000.0)
        cited = parse_citations(text)
        ctx_docs = list(dict.fromkeys(h.chunk.doc_id for h in hits))
        cited_docs = [ctx_docs[i - 1] for i in cited if 1 <= i <= len(ctx_docs)]
        gold = set(doc_ids)
        rec = recall_at_k(ctx_docs, doc_ids, k)
        rows.append(
            ChatQuestionResult(
                id=qid,
                kind=kind,
                question=question,
                answered=not is_abstention(text),
                gold_in_context=rec if kind == "positive" else 0.0,
                gold_cited=any(d in gold for d in cited_docs),
                cited_doc_ids=cited_docs if kind == "positive" else [],
                recall=rec if kind == "positive" else 0.0,
                reciprocal_rank=mrr(ctx_docs, doc_ids) if kind == "positive" else 0.0,
                answer_excerpt=text[:200],
            )
        )

    for q in questions:
        run_one(q.id, q.question, q.doc_ids, "positive")
    if include_negatives:
        for i, nq in enumerate(NEGATIVE_QUESTIONS, start=1):
            run_one(f"n{i:03d}", nq, [], "negative")

    wall_s = time.perf_counter() - t_start
    hits1, misses1 = cache_snapshot(caches)
    n_ran = len(questions) + (len(NEGATIVE_QUESTIONS) if include_negatives else 0)
    stats = RunStats.build(
        wall_s,
        per_q_ms,
        # rough input-token estimate: questions + k excerpts of ~1500 chars each
        est_input_tokens=sum(len(q.question) for q in questions) + n_ran * k * 1500,
        hits_delta=hits1 - hits0,
        misses_delta=misses1 - misses0,
    )
    pos = [r for r in rows if r.kind == "positive"]
    neg = [r for r in rows if r.kind == "negative"]
    n_pos = len(pos) or 1
    n_neg = len(neg) or 1
    return ChatReport(
        k=k,
        max_freshness=max_freshness,
        n_questions=len(rows),
        mean_recall_at_k=sum(r.recall for r in pos) / n_pos,
        mean_mrr=sum(r.reciprocal_rank for r in pos) / n_pos,
        mean_answered=sum(r.answered for r in pos) / n_pos,
        mean_gold_cited=sum(r.gold_cited for r in pos) / n_pos,
        mean_abstained=sum(not r.answered for r in neg) / n_neg,
        results=rows,
        stats=stats,
    )
