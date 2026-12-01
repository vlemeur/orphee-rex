"""Offline tests for orphee.pipeline.rerank — fake session + disk cache, no network."""

import pytest

from orphee.embed.client import MistralChat
from orphee.pipeline.rerank import (
    MISTRAL_RERANK_MODEL,
    LLMListwiseReranker,
    MistralReranker,
    _parse_ranking,
    make_reranker,
)


class FakeResponse:
    def __init__(self, payload: dict, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = str(payload)

    def json(self) -> dict:
        return self._payload


class FakeSession:
    def __init__(self) -> None:
        self.headers: dict[str, str] = {}
        self.calls: list[tuple[str, dict]] = []

    def post(self, url: str, json: dict, timeout: float) -> FakeResponse:
        self.calls.append((url, json))
        assert url.endswith("/rerank")
        return FakeResponse(
            {
                "results": [
                    {"index": 1, "relevance_score": 0.9},
                    {"index": 0, "relevance_score": 0.1},
                ]
            }
        )


def test_rerank_returns_index_score_pairs(tmp_path) -> None:
    session = FakeSession()
    rr = MistralReranker(api_key="t", cache_dir=tmp_path / "api", session=session)
    out = rr.rerank("pompe primaire", ["doc a", "doc b"], top_n=2)
    assert out == [(1, 0.9), (0, 0.1)]
    payload = session.calls[0][1]
    assert payload["model"] == MISTRAL_RERANK_MODEL
    assert payload["query"] == "pompe primaire"
    assert payload["documents"] == ["doc a", "doc b"]
    assert payload["top_n"] == 2


def test_rerank_cached(tmp_path) -> None:
    session = FakeSession()
    rr = MistralReranker(api_key="t", cache_dir=tmp_path / "api", session=session)
    rr.rerank("q", ["a", "b"])
    rr.rerank("q", ["a", "b"])
    assert len(session.calls) == 1  # second call served from disk cache


def test_rerank_api_error(tmp_path, monkeypatch) -> None:
    import orphee.embed.client as client_mod

    # 5xx is transient -> retried; patch the backoff so the test stays fast.
    monkeypatch.setattr(client_mod, "RATE_LIMIT_BACKOFF_S", 0.0)
    monkeypatch.setattr(client_mod, "RATE_LIMIT_MAX_RETRIES", 2)

    class ErrSession(FakeSession):
        def post(self, url: str, json: dict, timeout: float) -> FakeResponse:
            return FakeResponse({"error": "boom"}, status_code=500)

    rr = MistralReranker(api_key="t", cache_dir=tmp_path / "api", session=ErrSession())
    with pytest.raises(RuntimeError, match="500"):
        rr.rerank("q", ["a"])


def test_reranker_requires_key(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    with pytest.raises(ValueError, match="MISTRAL_API_KEY"):
        MistralReranker(cache_dir=tmp_path, session=FakeSession())


class ChatSession(FakeSession):
    """Answers chat/completions with a fenced JSON ranking."""

    def post(self, url: str, json: dict, timeout: float) -> FakeResponse:
        if url.endswith("/chat/completions"):
            self.calls.append((url, json))
            content = '```json\n{"ranking": [2, 0, 1]}\n```'
            return FakeResponse({"choices": [{"message": {"content": content}}]})
        return super().post(url, json, timeout)


def test_llm_listwise_reranker_parses_and_scores(tmp_path) -> None:
    session = ChatSession()
    chat = MistralChat(api_key="t", cache_dir=tmp_path / "api", session=session)
    rr = LLMListwiseReranker(chat=chat)
    out = rr.rerank("q", ["d0", "d1", "d2"], top_n=3)
    assert [i for i, _ in out] == [2, 0, 1]
    assert out[0][1] == 1.0 and out[2][1] == pytest.approx(1 / 3)
    # prompt carries the numbered excerpts
    assert "[2] d2" in session.calls[0][1]["messages"][1]["content"]
    rr.rerank("q", ["d0", "d1", "d2"], top_n=3)
    assert len(session.calls) == 1  # cached


def test_parse_ranking_robust() -> None:
    assert _parse_ranking('{"ranking": [1, 0]}', 3) == [1, 0]
    assert _parse_ranking("noise [3, 3, 0, 99, -1] end", 4) == [3, 0]  # dedupe/oob
    assert _parse_ranking("no list here", 3) == []


def test_make_reranker_backends(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", "t")
    rr = make_reranker(backend="llm", cache_dir=tmp_path)
    assert isinstance(rr, LLMListwiseReranker)
    with pytest.raises(ValueError, match="backend"):
        make_reranker(backend="nope", cache_dir=tmp_path)
