"""LLM-as-judge faithfulness eval: is each factual claim of the answer supported?

``gold_cited`` (chat_eval) only checks that a gold document appears among the
`[n]` citations — a citation proxy. Here a judge LLM reads the question, the
numbered context excerpts and the answer, and scores the answer's
GROUNDEDNESS: the fraction of its factual claims supported by the cited
excerpts. One cached chat call per judged answer (``MistralJudge`` goes through
``MistralChat``, so judge calls are payload-hash disk-cached like everything
else — re-runs are free). Abstentions are not judged (nothing claimed ->
score 1.0, verdict "abstained").

Report: ``JudgeReport`` -> results/eval/chat-judge.json (``just eval-judge``).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any, Protocol

from orphee.embed.client import DEFAULT_CHAT_MODEL, Embedder, MistralChat
from orphee.evaluate.chat_eval import NEGATIVE_QUESTIONS
from orphee.evaluate.retrieval import EvalQuestion
from orphee.evaluate.stats import RunStats, cache_snapshot, collect_caches
from orphee.pipeline.chat import (
    ChatCompleter,
    answer,
    build_context,
    is_abstention,
    parse_citations,
    retrieve_context,
)
from orphee.store.base import VectorStore
from orphee.store.hybrid import HybridSearcher

JUDGE_SYSTEM_PROMPT = (
    "Tu es un juge strict d'évaluation de RAG. On te fournit : une question, "
    "les extraits du contexte numérotés [n] (chacun avec une ligne "
    "« métadonnées: ... » : site, niveau INES, référence INSSN, dates de "
    "publication/mise à jour), et la réponse d'un assistant qui cite des "
    "extraits [n]. Tâche : décompose la réponse en affirmations factuelles, "
    "et pour chacune vérifie si elle est supportée par l'extrait cité (texte "
    "OU métadonnées) ou un autre extrait du contexte. Réponds UNIQUEMENT "
    'avec un objet JSON : {"score": <nombre entre 0 et 1 = fraction '
    'd\'affirmations supportées>, "unsupported": [<affirmations non '
    'supportées>], "verdict": "grounded" si score == 1, "partial" si 0 < '
    'score < 1, "hallucinated" si score == 0}. Aucun texte hors du JSON. '
    "RÈGLE : une phrase négative ou méta du type « non mentionné dans les "
    "extraits », « l'extrait ne précise pas » N'EST PAS une affirmation "
    "factuelle — ne la compte ni dans le score ni dans unsupported (c'est un "
    "comportement sain, pas une hallucination)."
)


class Judge(Protocol):
    """The mockable judge surface: (question, answer, context) -> verdict."""

    model: str

    def judge(self, question: str, answer: str, context: str) -> JudgeVerdict: ...


@dataclass
class JudgeVerdict:
    """One judged answer: groundedness score + unsupported claims."""

    score: float | None  # fraction of factual claims supported, None if unparseable
    verdict: str  # grounded | partial | hallucinated | abstained | parse_error
    unsupported: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.S)


def parse_verdict(content: str) -> JudgeVerdict:
    """Extract the judge's JSON verdict (fenced or embedded in prose)."""
    m = _JSON_BLOCK_RE.search(content)
    if not m:
        return JudgeVerdict(
            score=None, verdict="parse_error", unsupported=[content[:200]]
        )
    try:
        data = json.loads(m.group(0))
        score = data.get("score")
        score = float(score) if isinstance(score, int | float) else None
        if score is not None:
            score = min(1.0, max(0.0, score))
        verdict = str(data.get("verdict", ""))
        unsupported = [str(u) for u in data.get("unsupported", [])]
        if verdict not in {"grounded", "partial", "hallucinated"}:
            verdict = (
                ("grounded" if score == 1.0 else "partial" if score else "hallucinated")
                if score is not None
                else "parse_error"
            )
        return JudgeVerdict(score=score, verdict=verdict, unsupported=unsupported)
    except json.JSONDecodeError, TypeError, ValueError:
        return JudgeVerdict(
            score=None, verdict="parse_error", unsupported=[content[:200]]
        )


class MistralJudge:
    """LLM-as-judge via the (disk-cached) Mistral chat client."""

    def __init__(
        self, chat: ChatCompleter | None = None, model: str = DEFAULT_CHAT_MODEL
    ) -> None:
        self.chat = chat or MistralChat()
        self.model = model

    def judge(self, question: str, answer: str, context: str) -> JudgeVerdict:
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\nExtraits du contexte:\n{context}"
                    f"\n\nRéponse à juger:\n{answer}"
                ),
            },
        ]
        content = self.chat.complete(messages, model=self.model, temperature=0.0)
        return parse_verdict(content)


@dataclass
class JudgeResult:
    """One judged question (positive = has gold docs; negative = must abstain)."""

    id: str
    kind: str
    question: str
    verdict: str
    score: float | None
    unsupported: list[str]
    gold_cited: bool
    answer_excerpt: str


@dataclass
class JudgeReport:
    """Aggregated judge report: groundedness over positives + abstention."""

    k: int
    max_freshness: date | None
    n_questions: int
    mean_score: float  # over judged (non-abstained) positives
    frac_grounded: float  # score == 1
    frac_hallucinated: float  # verdict == hallucinated
    mean_gold_cited: float
    mean_abstained: float  # over negatives
    stats: RunStats | None
    results: list[JudgeResult]

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k": self.k,
            "max_freshness": (
                self.max_freshness.isoformat() if self.max_freshness else None
            ),
            "n_questions": self.n_questions,
            "mean_score": self.mean_score,
            "frac_grounded": self.frac_grounded,
            "frac_hallucinated": self.frac_hallucinated,
            "mean_gold_cited": self.mean_gold_cited,
            "mean_abstained": self.mean_abstained,
            "stats": self.stats.to_dict() if self.stats else None,
            "results": [r.__dict__ for r in self.results],
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8",
        )


def evaluate_judged(
    store: VectorStore,
    embedder: Embedder,
    searcher: HybridSearcher | None,
    questions: list[EvalQuestion],
    *,
    chat: ChatCompleter,
    judge: Judge,
    k: int = 8,
    max_freshness: date | None = None,
    min_cosine: float = 0.75,
    include_negatives: bool = True,
    model: str = DEFAULT_CHAT_MODEL,
) -> JudgeReport:
    """Re-run the (cached) chat pipeline per question, then judge each answer.

    The embed/rerank/chat calls are payload-cached, so only the judge calls can
    hit the API. Abstentions (and negatives) are not judged: verdict
    "abstained", score 1.0.
    """
    t_start = time.perf_counter()
    caches = collect_caches(embedder, searcher, chat, judge)
    hits0, misses0 = cache_snapshot(caches)
    rows: list[JudgeResult] = []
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
        ctx_docs = list(dict.fromkeys(h.chunk.doc_id for h in hits))
        cited_docs = [
            ctx_docs[i - 1] for i in parse_citations(text) if 1 <= i <= len(ctx_docs)
        ]
        gold_cited = any(d in set(doc_ids) for d in cited_docs)
        if is_abstention(text):
            verdict = JudgeVerdict(score=1.0, verdict="abstained", unsupported=[])
        else:
            verdict = judge.judge(question, text, build_context(hits))
        per_q_ms.append((time.perf_counter() - t0) * 1000.0)
        rows.append(
            JudgeResult(
                id=qid,
                kind=kind,
                question=question,
                verdict=verdict.verdict,
                score=verdict.score,
                unsupported=verdict.unsupported,
                gold_cited=gold_cited,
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
        # chat + judge both consume the context excerpts
        est_input_tokens=sum(len(q.question) for q in questions) + 2 * n_ran * k * 1500,
        hits_delta=hits1 - hits0,
        misses_delta=misses1 - misses0,
    )
    pos = [r for r in rows if r.kind == "positive"]
    neg = [r for r in rows if r.kind == "negative"]
    judged = [r for r in pos if r.verdict != "abstained" and r.score is not None]
    n_pos = len(pos) or 1
    n_neg = len(neg) or 1
    n_judged = len(judged) or 1
    return JudgeReport(
        k=k,
        max_freshness=max_freshness,
        n_questions=len(rows),
        mean_score=sum(r.score for r in judged) / n_judged if judged else 0.0,
        frac_grounded=sum(1 for r in judged if r.score == 1.0) / n_judged,
        frac_hallucinated=sum(1 for r in judged if r.verdict == "hallucinated")
        / n_judged,
        mean_gold_cited=sum(r.gold_cited for r in pos) / n_pos,
        mean_abstained=sum(1 for r in neg if r.verdict == "abstained") / n_neg,
        stats=stats,
        results=rows,
    )
