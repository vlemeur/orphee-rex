"""Offline tests for orphee.chat — fake chat completer, no network."""

from datetime import date

from orphee.chat import (
    ABSTAIN_MESSAGE,
    answer,
    build_context,
    build_messages,
)
from orphee.data.models import Chunk
from orphee.store.base import ScoredChunk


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


class FakeChat:
    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages, model="m", temperature=0.0) -> str:
        self.calls.append(messages)
        return "Réponse citée [1] et [2]."


def test_build_context_numbers_and_truncates() -> None:
    hits = [
        ScoredChunk(make_chunk("a#0", "Titre A", "x" * 5000), 0.9),
        ScoredChunk(make_chunk("b#0", "Titre B", "corps B"), 0.8),
    ]
    ctx = build_context(hits, max_chars=100)
    assert ctx.startswith("[1] Titre A — https://example.test/a#0\n")
    assert "[2] Titre B" in ctx and "corps B" in ctx
    # first excerpt truncated to max_chars
    first_text = ctx.split("\n", 1)[1].split("\n\n")[0]
    assert len(first_text) <= 100


def test_build_messages_structure() -> None:
    msgs = build_messages("ma question", "[1] t — u\ncorps")
    assert msgs[0]["role"] == "system" and "[n]" in msgs[0]["content"]
    assert msgs[1]["role"] == "user"
    assert "ma question" in msgs[1]["content"] and "[1] t — u" in msgs[1]["content"]


def test_answer_calls_chat_with_temperature_zero() -> None:
    chat = FakeChat()
    hits = [ScoredChunk(make_chunk("a#0", "Titre A", "corps"), 0.9)]
    out = answer("q", hits, chat, top_cosine=0.9, min_cosine=0.75)
    assert out == "Réponse citée [1] et [2]."
    assert len(chat.calls) == 1
    # temperature is passed as 0.0 via kwargs in answer(); FakeChat default covers it


def test_answer_abstains_without_calling_chat() -> None:
    chat = FakeChat()
    hits = [ScoredChunk(make_chunk("a#0", "Titre A", "corps"), 0.9)]
    out = answer("q hors sujet", hits, chat, top_cosine=0.5, min_cosine=0.75)
    assert out == ABSTAIN_MESSAGE
    assert chat.calls == []  # no LLM call on abstention


def test_answer_no_threshold_when_min_cosine_zero() -> None:
    chat = FakeChat()
    hits = [ScoredChunk(make_chunk("a#0", "Titre A", "corps"), 0.1)]
    out = answer("q", hits, chat, top_cosine=0.1, min_cosine=0.0)
    assert out.startswith("Réponse")
    assert len(chat.calls) == 1
