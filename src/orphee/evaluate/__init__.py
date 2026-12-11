"""Evaluation: retrieval recall@k/MRR (retrieval.py), chat citations +
abstention (chat_eval.py), set-level enumeration metrics (enumeration.py),
question-set generation helpers (questions.py).
Strict typing on this module (AGENTS.md)."""

from orphee.evaluate.chat_eval import (
    NEGATIVE_QUESTIONS,
    ChatQuestionResult,
    ChatReport,
    evaluate_chat,
    parse_citations,
)
from orphee.evaluate.enumeration import (
    EnumQuestionResult,
    EnumReport,
    evaluate_enumeration,
    set_precision_at_k,
)
from orphee.evaluate.judge import (
    Judge,
    JudgeReport,
    JudgeResult,
    JudgeVerdict,
    MistralJudge,
    evaluate_judged,
    parse_verdict,
)
from orphee.evaluate.questions import (
    anchor_tokens,
    build_messages,
    build_topic_messages,
    cluster_docs_by_keyword,
    eligible_documents,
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
from orphee.evaluate.stats import RunStats, collect_caches, percentile

__all__ = [
    "ChatQuestionResult",
    "ChatReport",
    "EnumQuestionResult",
    "EnumReport",
    "EvalQuestion",
    "Judge",
    "JudgeReport",
    "JudgeResult",
    "JudgeVerdict",
    "MistralJudge",
    "NEGATIVE_QUESTIONS",
    "QuestionResult",
    "RetrievalReport",
    "RunStats",
    "anchor_tokens",
    "collect_caches",
    "evaluate_chat",
    "evaluate_enumeration",
    "evaluate_judged",
    "parse_verdict",
    "build_messages",
    "build_topic_messages",
    "cluster_docs_by_keyword",
    "eligible_documents",
    "evaluate_retrieval",
    "extract_question",
    "has_anchor",
    "has_topic_anchor",
    "load_questions",
    "mrr",
    "parse_citations",
    "percentile",
    "recall_at_k",
    "set_precision_at_k",
]
