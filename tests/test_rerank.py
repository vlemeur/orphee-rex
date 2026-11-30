"""Offline tests for orphee.rerank — fake session + disk cache, no network."""

import pytest

from orphee.rerank import MISTRAL_RERANK_MODEL, MistralReranker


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


def test_rerank_api_error(tmp_path) -> None:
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
