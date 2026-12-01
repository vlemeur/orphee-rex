"""Offline tests for the LLM-as-judge eval (fake chat + fake judge, no network)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from orphee.data.models import Chunk
from orphee.evaluate.judge import (
    JudgeVerdict,
    MistralJudge,
    evaluate_judged,
    parse_verdict,
)
from orphee.evaluate.retrieval import EvalQuestion
from orphee.store.numpy_store import NumpyStore


class TestJudgePrompt:
    def test_prompt_tells_judge_meta_claims_are_neutral(self) -> None:
        from orphee.evaluate.judge import JUDGE_SYSTEM_PROMPT

        assert "N'EST PAS une affirmation factuelle" in JUDGE_SYSTEM_PROMPT
        assert "métadonnées" in JUDGE_SYSTEM_PROMPT


class TestParseVerdict:
    def test_plain_json(self) -> None:
        v = parse_verdict('{"score": 0.5, "unsupported": ["x"], "verdict": "partial"}')
        assert v.score == 0.5
        assert v.verdict == "partial"
        assert v.unsupported == ["x"]

    def test_fenced_and_embedded(self) -> None:
        v = parse_verdict(
            'Voici mon évaluation:\n```json\n{"score": 1, "unsupported": [], '
            '"verdict": "grounded"}\n```\nMerci.'
        )
        assert v.verdict == "grounded"
        assert v.score == 1.0

    def test_score_clamped(self) -> None:
        v = parse_verdict('{"score": 3.7, "unsupported": [], "verdict": "grounded"}')
        assert v.score == 1.0

    def test_verdict_inferred_from_score(self) -> None:
        v = parse_verdict('{"score": 0.0, "unsupported": ["a"]}')
        assert v.verdict == "hallucinated"

    def test_garbage_is_parse_error(self) -> None:
        v = parse_verdict("pas de json ici")
        assert v.verdict == "parse_error"
        assert v.score is None


class FakeChat:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages, model="m", temperature=0.0) -> str:
        self.calls.append(messages)
        return self.reply


class FakeJudge:
    model = "fake-judge"

    def __init__(self) -> None:
        self.calls = 0

    def judge(self, question: str, answer: str, context: str) -> JudgeVerdict:
        self.calls += 1
        assert context  # the judge receives the excerpts
        return JudgeVerdict(
            score=1.0 if "[1]" in answer else 0.0,
            verdict="grounded" if "[1]" in answer else "hallucinated",
            unsupported=[] if "[1]" in answer else ["claim without citation"],
        )


def make_chunk(doc_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}#0",
        doc_id=doc_id,
        source="asnr-incident-notice",
        url=f"https://example.test/{doc_id}",
        title=f"doc {doc_id}",
        published=date(2024, 1, 15),
        max_freshness=date(2024, 6, 1),
        chunk_index=0,
        n_chunks=1,
        text=text,
        n_chars=len(text),
    )


class FakeEmbedder:
    name = "fake"
    dim = 4

    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self.mapping = mapping

    def embed(self, texts: list[str]) -> np.ndarray:
        # unknown texts (e.g. the negative questions) get a default vector
        return np.array(
            [self.mapping.get(t, [0.0, 0.0, 0.0, 1.0]) for t in texts],
            dtype=np.float32,
        )


class TestMistralJudge:
    def test_judge_parses_chat_reply(self) -> None:
        chat = FakeChat('{"score": 0.25, "unsupported": ["u1"], "verdict": "partial"}')
        judge = MistralJudge(chat=chat, model="fake-model")  # type: ignore[arg-type]
        v = judge.judge("q ?", "réponse [1]", "[1] titre — url\ntexte")
        assert v.score == 0.25
        assert v.verdict == "partial"
        # the judge prompt carries question + context + answer
        user = chat.calls[0][-1]["content"]
        assert "q ?" in user and "[1] titre" in user and "réponse [1]" in user


class TestEvaluateJudged:
    def test_end_to_end_offline(self) -> None:
        chunks = [make_chunk("d1", "texte de d1"), make_chunk("d2", "texte de d2")]
        vectors = np.array([[1.0, 0, 0, 0], [0.0, 1.0, 0, 0]], dtype=np.float32)
        store = NumpyStore(chunks, vectors)
        embedder = FakeEmbedder({"question d1 ?": [1.0, 0, 0, 0]})
        # positive question answers with a citation; negatives get no citation
        # -> the chat fake abstains on the negatives via is_abstention text
        chat = FakeChat("Réponse appuyée [1].")
        judge = FakeJudge()
        questions = [EvalQuestion(id="q1", question="question d1 ?", doc_ids=["d1"])]
        report = evaluate_judged(
            store,
            embedder,
            None,
            questions,
            chat=chat,
            judge=judge,
            k=2,
            min_cosine=0.0,
        )
        pos = [r for r in report.results if r.kind == "positive"]
        assert len(pos) == 1 and pos[0].verdict == "grounded"
        assert pos[0].gold_cited is True
        assert report.mean_score == pytest.approx(1.0)
        # negatives: FakeChat's reply is not an abstention sentence, so they are
        # judged too — but the fake judge scores 0 (no [1]); the abstention path
        # is covered when the chat abstains (see test_abstention_not_judged)
        assert report.stats is not None and report.stats.n == len(report.results)
        assert judge.calls == len(report.results)

    def test_abstention_not_judged(self) -> None:
        from orphee.pipeline.chat import ABSTAIN_MESSAGE

        chunks = [make_chunk("d1", "texte de d1")]
        store = NumpyStore(chunks, np.array([[1.0, 0, 0, 0]], dtype=np.float32))
        embedder = FakeEmbedder({"q ?": [1.0, 0, 0, 0]})
        chat = FakeChat(ABSTAIN_MESSAGE)
        judge = FakeJudge()
        questions = [EvalQuestion(id="q1", question="q ?", doc_ids=["d1"])]
        report = evaluate_judged(
            store,
            embedder,
            None,
            questions,
            chat=chat,
            judge=judge,
            k=1,
            min_cosine=0.0,
            include_negatives=False,
        )
        assert report.results[0].verdict == "abstained"
        assert report.results[0].score == 1.0
        assert judge.calls == 0  # abstentions are not sent to the judge
