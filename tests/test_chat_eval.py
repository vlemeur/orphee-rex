"""Offline tests for orphee.evaluate.chat_eval — fake store/embedder/chat."""

from datetime import date

import numpy as np

from orphee.data.models import Chunk
from orphee.evaluate import (
    EvalQuestion,
    evaluate_chat,
    load_questions,
    parse_citations,
)
from orphee.evaluate.chat_eval import NEGATIVE_QUESTIONS
from orphee.store.base import ScoredChunk
from orphee.store.hybrid import HybridSearcher


def make_chunk(chunk_id: str, title: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=chunk_id.split("#")[0],
        source="asnr-incident-notice",
        url=f"https://example.test/{chunk_id}",
        title=title,
        published=date(2024, 1, 1),
        max_freshness=date(2024, 1, 1),
        chunk_index=0,
        n_chunks=1,
        text=text,
        n_chars=len(text),
    )


class FakeStore:
    name = "fake"
    dim = 4

    def __init__(self, hits: list[ScoredChunk]) -> None:
        self.hits = hits

    def count(self) -> int:
        return len(self.hits)

    def upsert(self, chunks, vectors, batch_size: int = 256) -> int:
        return len(self.hits)

    def search(self, query, k=10, *, max_freshness=None, sources=None):
        return self.hits[:k]

    def iter_chunks(self):
        return iter(h.chunk for h in self.hits)


class FakeEmbedder:
    name = "fake"
    dim = 4

    def embed(self, texts):
        return np.zeros((len(texts), 4), dtype=np.float32)


class ScriptedChat:
    """Answers positives with a citation, negatives with an abstention."""

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages, model="m", temperature=0.0) -> str:
        self.calls += 1
        q = messages[-1]["content"]
        if any(nq in q for nq in NEGATIVE_QUESTIONS):
            return "Pas trouvé dans les documents fournis."
        return "D'après [1], l'incident est documenté."


def test_parse_citations() -> None:
    assert parse_citations("selon [1] et [3], cf. [1]") == [1, 3]
    assert parse_citations("pas de citation") == []


def test_evaluate_chat_positive_and_negative() -> None:
    gold = make_chunk("gold#0", "Incident Gravelines", "corps de l'incident")
    decoy = make_chunk("decoy#0", "Autre avis", "texte")
    store = FakeStore([ScoredChunk(gold, 0.9), ScoredChunk(decoy, 0.8)])
    searcher = HybridSearcher(store, candidates=10, rrf_k=20)
    questions = [
        EvalQuestion(id="q1", question="incident Gravelines ?", doc_ids=["gold"]),
    ]
    chat = ScriptedChat()
    rep = evaluate_chat(
        store,
        FakeEmbedder(),
        searcher,
        questions,
        chat=chat,
        k=2,
        min_cosine=0.0,
        include_negatives=True,
    )
    pos = next(r for r in rep.results if r.kind == "positive")
    assert pos.answered and pos.gold_in_context == 1.0 and pos.gold_cited
    assert pos.cited_doc_ids == ["gold"]
    neg = [r for r in rep.results if r.kind == "negative"]
    assert len(neg) == len(NEGATIVE_QUESTIONS)
    assert all(not r.answered for r in neg)  # ScriptedChat abstains on negatives
    assert rep.mean_abstained == 1.0
    assert rep.mean_gold_cited == 1.0


def test_evaluate_chat_abstains_below_min_cosine_without_chat_call() -> None:
    gold = make_chunk("gold#0", "Incident", "corps")
    store = FakeStore([ScoredChunk(gold, 0.5)])  # cosine probe = 0.5
    searcher = HybridSearcher(store, candidates=10, rrf_k=20)
    chat = ScriptedChat()
    rep = evaluate_chat(
        store,
        FakeEmbedder(),
        searcher,
        [EvalQuestion(id="q1", question="?", doc_ids=["gold"])],
        chat=chat,
        k=2,
        min_cosine=0.75,
        include_negatives=False,
    )
    (r,) = rep.results
    assert not r.answered  # ABSTAIN_MESSAGE from the cosine threshold
    assert chat.calls == 0  # no LLM call on mechanical abstention


def test_load_questions_roundtrip(tmp_path) -> None:
    p = tmp_path / "q.jsonl"
    p.write_text(
        '{"id": "q1", "question": "Q ?", "doc_ids": ["d1"]}\n', encoding="utf-8"
    )
    (q,) = load_questions(p)
    assert q.id == "q1" and q.doc_ids == ["d1"]
