"""Retrieval evaluation: recall@k / MRR (retrieval.py) + question-set
generation helpers (questions.py). Strict typing on this module (AGENTS.md)."""

from orphee.evaluate.questions import (
    anchor_tokens,
    build_messages,
    build_topic_messages,
    cluster_docs_by_keyword,
    extract_question,
    has_anchor,
    has_topic_anchor,
)
from orphee.evaluate.retrieval import (
    EvalQuestion,
    QuestionResult,
    RetrievalReport,
    evaluate_retrieval,
    load_questions,
    mrr,
    recall_at_k,
)

__all__ = [
    "EvalQuestion",
    "QuestionResult",
    "RetrievalReport",
    "anchor_tokens",
    "build_messages",
    "build_topic_messages",
    "cluster_docs_by_keyword",
    "evaluate_retrieval",
    "extract_question",
    "has_anchor",
    "has_topic_anchor",
    "load_questions",
    "mrr",
    "recall_at_k",
]
