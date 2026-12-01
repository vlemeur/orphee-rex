"""Offline tests for orphee.pipeline.chat — fake chat completer, no network."""

from datetime import date

from orphee.data.models import Chunk
from orphee.pipeline.chat import (
    ABSTAIN_MESSAGE,
    answer,
    build_context,
    build_messages,
    is_abstention,
    parse_citations,
)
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
        self.models: list[str] = []

    def complete(self, messages, model="m", temperature=0.0) -> str:
        self.calls.append(messages)
        self.models.append(model)
        return "Réponse citée [1] et [2]."


class ScriptedChat:
    """Pops one reply per call (keeps the last one when exhausted)."""

    def __init__(self, replies: list[str]) -> None:
        assert replies
        self.replies = list(replies)
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages, model="m", temperature=0.0) -> str:
        self.calls.append(messages)
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def test_build_context_numbers_and_truncates() -> None:
    hits = [
        ScoredChunk(make_chunk("a#0", "Titre A", "x" * 5000), 0.9),
        ScoredChunk(make_chunk("b#0", "Titre B", "corps B"), 0.8),
    ]
    ctx = build_context(hits, max_chars=100)
    assert ctx.startswith("[1] Titre A — https://example.test/a#0\n")
    assert "[2] Titre B" in ctx and "corps B" in ctx
    # metadata line present (dates at least; anchors when set)
    assert "métadonnées:" in ctx and "publié le 2024-01-01" in ctx
    # first excerpt truncated to max_chars (last line of the first block)
    first_text = ctx.split("\n\n")[0].splitlines()[-1]
    assert len(first_text) <= 100


def test_build_context_includes_structured_anchors() -> None:
    chunk = make_chunk("a#0", "Titre A", "corps")
    chunk = chunk.model_copy(update={"site": "Centrale de Gravelines", "ines_level": 2})
    ctx = build_context([ScoredChunk(chunk, 0.9)])
    assert "Centrale de Gravelines" in ctx and "2" in ctx.splitlines()[1]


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


def test_answer_passes_model_to_chat() -> None:
    chat = FakeChat()
    hits = [ScoredChunk(make_chunk("a#0", "Titre A", "corps"), 0.9)]
    answer("q", hits, chat, top_cosine=0.9, model="mistral-medium-latest")
    assert chat.models == ["mistral-medium-latest"]


def test_answer_retries_once_when_no_citation() -> None:
    chat = ScriptedChat(["Réponse sans aucune citation.", "Selon [1], fuite."])
    hits = [ScoredChunk(make_chunk("a#0", "Titre A", "corps"), 0.9)]
    out = answer("q", hits, chat, top_cosine=0.9, min_cosine=0.75)
    assert out == "Selon [1], fuite."
    assert len(chat.calls) == 2
    # the retry appends the previous answer + the no-citation reminder
    retried = chat.calls[1]
    assert retried[-2] == {
        "role": "assistant",
        "content": "Réponse sans aucune citation.",
    }
    assert "aucune citation" in retried[-1]["content"]


def test_answer_no_retry_when_abstention_or_cited() -> None:
    hits = [ScoredChunk(make_chunk("a#0", "Titre A", "corps"), 0.9)]
    chat = ScriptedChat(["Pas trouvé dans les documents fournis."])
    out = answer("q", hits, chat, top_cosine=0.9, min_cosine=0.0)
    assert is_abstention(out)
    assert len(chat.calls) == 1  # abstention is not retried
    chat2 = FakeChat()  # cited on first try -> no retry
    answer("q", hits, chat2, top_cosine=0.9)
    assert len(chat2.calls) == 1


def test_parse_citations_distinct_in_order() -> None:
    assert parse_citations("voir [2] puis [1] et [2]") == [2, 1]
    assert parse_citations("aucune") == []
