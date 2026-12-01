"""Offline tests for the retrieval eval (synthetic store + fake embedder)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from orphee.data.models import Chunk
from orphee.evaluate import (
    EvalQuestion,
    evaluate_retrieval,
    load_questions,
    mrr,
    recall_at_k,
)
from orphee.store.numpy_store import NumpyStore


def make_chunk(
    doc_id: str,
    max_freshness: date = date(2024, 6, 1),
    source: str = "asnr-incident-notice",
) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}#0",
        doc_id=doc_id,
        source=source,
        url=f"https://example.test/{doc_id}",
        title=f"doc {doc_id}",
        published=date(2024, 1, 15),
        max_freshness=max_freshness,
        chunk_index=0,
        n_chunks=1,
        text=f"texte de {doc_id}",
        n_chars=10,
    )


class FakeEmbedder:
    """Deterministic embedder: question text -> a fixed vector (the gold one)."""

    name = "fake"
    dim = 4

    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self.mapping = mapping

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.array([self.mapping[t] for t in texts], dtype=np.float32)


class TestMetrics:
    def test_recall_at_k(self) -> None:
        retrieved = ["a", "b", "c"]
        gold = ["a", "c", "d"]
        assert recall_at_k(retrieved, gold, k=3) == pytest.approx(2 / 3)
        assert recall_at_k(retrieved, gold, k=1) == pytest.approx(1 / 3)
        assert recall_at_k(retrieved, gold, k=99) == pytest.approx(2 / 3)
        assert recall_at_k(retrieved, [], k=3) == 0.0
        assert recall_at_k(retrieved, gold, k=0) == 0.0

    def test_mrr(self) -> None:
        assert mrr(["x", "a", "b"], ["a"]) == pytest.approx(0.5)
        assert mrr(["a"], ["a"]) == pytest.approx(1.0)
        assert mrr(["x", "y"], ["a"]) == 0.0

    def test_load_questions(self, tmp_path: Path) -> None:
        path = tmp_path / "questions.jsonl"
        path.write_text(
            '{"id": "q1", "question": "Q1 ?", "doc_ids": ["d1"]}\n'
            "\n"
            '{"id": "q2", "question": "Q2 ?", "doc_ids": ["d2", "d3"]}\n',
            encoding="utf-8",
        )
        questions = load_questions(path)
        assert [q.id for q in questions] == ["q1", "q2"]
        assert questions[1].doc_ids == ["d2", "d3"]

    def test_load_questions_invalid_line_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "questions.jsonl"
        path.write_text('{"id": "q1", "question": "Q1 ?"}\n', encoding="utf-8")
        with pytest.raises(ValueError, match=":1:"):
            load_questions(path)


class TestEvaluateRetrieval:
    def test_perfect_retrieval(self) -> None:
        chunks = [make_chunk("d1"), make_chunk("d2"), make_chunk("d3")]
        vectors = np.eye(4, dtype=np.float32)[:3]  # d1->e0, d2->e1, d3->e2
        store = NumpyStore(chunks, vectors)
        embedder = FakeEmbedder({"question d1 ?": [1.0, 0, 0, 0]})
        questions = [EvalQuestion(id="q1", question="question d1 ?", doc_ids=["d1"])]
        report = evaluate_retrieval(store, embedder, questions, k=3)
        assert report.n_questions == 1
        assert report.mean_recall_at_k == pytest.approx(1.0)
        assert report.mean_mrr == pytest.approx(1.0)
        assert report.results[0].retrieved_doc_ids[0] == "d1"
        assert report.results[0].gold_best_rank == 1
        assert report.backend == "numpy"
        # run stats recorded (FakeEmbedder has no disk cache -> 0 API calls)
        assert report.stats is not None
        assert report.stats.n == 1
        assert report.stats.api_calls == 0
        assert "est_cost_usd" in report.stats.to_dict()

    def test_gold_best_rank_probe_records_near_miss(self) -> None:
        # gold d2 is retrieved but at rank 2 with k=1 -> recall 0, rank recorded 2
        chunks = [make_chunk("d1"), make_chunk("d2")]
        vectors = np.array([[1.0, 0, 0, 0], [0.9, 0.1, 0, 0]], dtype=np.float32)
        store = NumpyStore(chunks, vectors)
        embedder = FakeEmbedder({"q ?": [1.0, 0, 0, 0]})
        questions = [EvalQuestion(id="q1", question="q ?", doc_ids=["d2"])]
        report = evaluate_retrieval(store, embedder, questions, k=1, rank_probe=10)
        r = report.results[0]
        assert r.recall == 0.0
        assert r.gold_best_rank == 2
        # absent gold -> None
        questions2 = [EvalQuestion(id="q2", question="q ?", doc_ids=["nope"])]
        report2 = evaluate_retrieval(store, embedder, questions2, k=1, rank_probe=10)
        assert report2.results[0].gold_best_rank is None

    def test_partial_recall_and_mrr(self) -> None:
        # Two gold docs; only one is retrieved in the top-k.
        chunks = [make_chunk("d1"), make_chunk("d2"), make_chunk("d3")]
        vectors = np.array(
            [[1.0, 0, 0, 0], [0.9, 0.1, 0, 0], [0, 1.0, 0, 0]], dtype=np.float32
        )
        store = NumpyStore(chunks, vectors)
        embedder = FakeEmbedder({"q ?": [1.0, 0, 0, 0]})
        questions = [
            EvalQuestion(id="q1", question="q ?", doc_ids=["d1", "d3"]),
        ]
        report = evaluate_retrieval(store, embedder, questions, k=1)
        # k=1 -> only d1 retrieved -> recall@1 = 1/2, mrr = 1
        assert report.results[0].recall == pytest.approx(0.5)
        assert report.results[0].reciprocal_rank == pytest.approx(1.0)
        report_k2 = evaluate_retrieval(store, embedder, questions, k=2)
        # k=2 -> d1, d2 -> still only d1 of the gold {d1, d3}
        assert report_k2.results[0].recall == pytest.approx(0.5)

    def test_cutoff_excludes_fresh_gold_doc(self) -> None:
        # The gold doc is newer than the cutoff: its chunk is filtered out of
        # the search, so recall must drop to 0 (anti-leakage end to end).
        fresh = make_chunk("fresh-doc", max_freshness=date(2026, 6, 1))
        old = make_chunk("old-doc", max_freshness=date(2020, 1, 1))
        vectors = np.array([[1.0, 0, 0, 0], [0.0, 1.0, 0, 0]], dtype=np.float32)
        store = NumpyStore([fresh, old], vectors)
        embedder = FakeEmbedder({"q ?": [1.0, 0, 0, 0]})
        questions = [
            EvalQuestion(id="q1", question="q ?", doc_ids=["fresh-doc"]),
        ]
        report = evaluate_retrieval(
            store, embedder, questions, k=5, max_freshness=date(2025, 12, 31)
        )
        assert report.results[0].retrieved_doc_ids == ["old-doc"]
        assert report.results[0].recall == 0.0
        assert report.max_freshness == date(2025, 12, 31)

    def test_report_save(self, tmp_path: Path) -> None:
        chunks = [make_chunk("d1")]
        store = NumpyStore(chunks, np.eye(4, dtype=np.float32)[:1])
        embedder = FakeEmbedder({"q ?": [1.0, 0, 0, 0]})
        questions = [EvalQuestion(id="q1", question="q ?", doc_ids=["d1"])]
        report = evaluate_retrieval(store, embedder, questions, k=1)
        out = tmp_path / "retrieval.json"
        report.save(out)
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["mean_recall_at_k"] == pytest.approx(1.0)
        assert data["results"][0]["id"] == "q1"
        assert data["k"] == 1
