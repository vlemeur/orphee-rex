"""Mistral reranker (cross-encoder) via La Plateforme, disk-cached by payload hash.

``POST /v1/rerank`` with ``{"model", "query", "documents", "top_n"?}`` returns
``{"results": [{"index", "relevance_score"}]}``. Same cache discipline as the
embed/chat clients: a cache hit never touches the network (0 EUR re-runs).
Model id is listable via ``GET /v1/models``.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Protocol

import requests

from orphee.embed.cache import DEFAULT_API_CACHE_DIR, JsonDiskCache, payload_key
from orphee.embed.client import (
    API_BASE,
    DEFAULT_CHAT_MODEL,
    DEFAULT_TIMEOUT_S,
    MistralChat,
    SessionLike,
    post_json_with_retry,
)

logger = logging.getLogger(__name__)

MISTRAL_RERANK_MODEL = "mistral-ranker-latest"  # if La Plateforme exposes /v1/rerank
# Per-document excerpt sent to the listwise LLM reranker (keeps one call ~7k tokens
# for a 100-doc pool).
LLM_RERANK_DOC_CHARS = 300


class Reranker(Protocol):
    """The mockable reranking surface: (query, documents) -> [(index, score)]."""

    model: str

    def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[tuple[int, float]]: ...


class MistralReranker:
    """Cross-encoder reranking via La Plateforme — cached per payload."""

    def __init__(
        self,
        model: str = MISTRAL_RERANK_MODEL,
        api_key: str | None = None,
        cache_dir: Path | str = DEFAULT_API_CACHE_DIR,
        session: SessionLike | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        self.model = model
        api_key = api_key or os.environ.get("MISTRAL_API_KEY", "")
        if not api_key:
            raise ValueError("MISTRAL_API_KEY missing (env or .env)")
        self.session = session or requests.Session()
        self.session.headers["Authorization"] = f"Bearer {api_key}"
        self.cache = JsonDiskCache(cache_dir)
        self.timeout_s = timeout_s

    def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[tuple[int, float]]:
        payload: dict[str, Any] = {
            "model": self.model,
            "query": query,
            "documents": documents,
        }
        if top_n is not None:
            payload["top_n"] = top_n
        key = payload_key(payload)
        cached = self.cache.get(key)
        if cached is not None:
            logger.debug("cache hit: %s", key[:12])
            data = cached
        else:
            logger.info(
                "API call: rerank %s (%d documents)", self.model, len(documents)
            )
            resp = post_json_with_retry(
                self.session, f"{API_BASE}/rerank", payload, self.timeout_s
            )
            data = resp.json()
            self.cache.put(key, data)
        return [(int(r["index"]), float(r["relevance_score"])) for r in data["results"]]


class LLMListwiseReranker:
    """Listwise reranking with the chat model: ONE cached chat call per query that
    ranks the whole candidate pool at once (prompt = query + numbered excerpts,
    answer = JSON index list). Used because La Plateforme exposes no public
    /v1/rerank route (404); the call is payload-hash disk-cached like everything.
    """

    model = DEFAULT_CHAT_MODEL

    def __init__(
        self,
        chat: MistralChat | None = None,
        doc_chars: int = LLM_RERANK_DOC_CHARS,
    ) -> None:
        self.chat = chat or MistralChat()
        self.doc_chars = doc_chars

    def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[tuple[int, float]]:
        n = len(documents)
        top_n = n if top_n is None else min(top_n, n)
        numbered = "\n".join(
            f"[{i}] {doc[: self.doc_chars]}" for i, doc in enumerate(documents)
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You rank documents by relevance to a query. "
                    'Reply with ONLY a JSON object {"ranking": [indices]}, most '
                    "relevant first, using the [i] numbers, no commentary."
                ),
            },
            {
                "role": "user",
                "content": f"Query: {query}\n\nDocuments:\n{numbered}",
            },
        ]
        content = self.chat.complete(messages)
        ranking = _parse_ranking(content, n)
        # pad with the untouched indices, in original order
        seen = set(ranking)
        ranking += [i for i in range(n) if i not in seen]
        ranking = ranking[:top_n]
        return [(idx, 1.0 / (pos + 1)) for pos, idx in enumerate(ranking)]


def _parse_ranking(content: str, n_docs: int) -> list[int]:
    """Extract a valid, deduped index list from the LLM answer (fenced or not)."""
    match = re.search(r"\[[\d\s,\-]+\]", content)
    if not match:
        return []
    try:
        raw = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    out: list[int] = []
    for x in raw:
        if isinstance(x, int) and 0 <= x < n_docs and x not in out:
            out.append(x)
    return out


def make_reranker(
    backend: str = "llm",
    model: str | None = None,
    cache_dir: Path | str = DEFAULT_API_CACHE_DIR,
) -> Reranker:
    """Factory: "llm" (default, listwise chat reranker) or "api" (POST /v1/rerank
    when La Plateforme exposes it). Both are payload-hash disk-cached."""
    if backend == "api":
        return MistralReranker(model=model or MISTRAL_RERANK_MODEL, cache_dir=cache_dir)
    if backend == "llm":
        return LLMListwiseReranker(chat=MistralChat(cache_dir=cache_dir))
    raise ValueError(f"unknown reranker backend: {backend!r}")
