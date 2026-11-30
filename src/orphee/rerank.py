"""Mistral reranker (cross-encoder) via La Plateforme, disk-cached by payload hash.

``POST /v1/rerank`` with ``{"model", "query", "documents", "top_n"?}`` returns
``{"results": [{"index", "relevance_score"}]}``. Same cache discipline as the
embed/chat clients: a cache hit never touches the network (0 EUR re-runs).
Model id is listable via ``GET /v1/models``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Protocol

import requests

from orphee.embed.cache import DEFAULT_API_CACHE_DIR, JsonDiskCache, payload_key
from orphee.embed.client import API_BASE, DEFAULT_TIMEOUT_S, SessionLike

logger = logging.getLogger(__name__)

MISTRAL_RERANK_MODEL = "mistral-ranker-latest"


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
            resp = self.session.post(
                f"{API_BASE}/rerank", json=payload, timeout=self.timeout_s
            )
            if resp.status_code >= 400:
                raise RuntimeError(f"Mistral API {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            self.cache.put(key, data)
        return [(int(r["index"]), float(r["relevance_score"])) for r in data["results"]]


def make_reranker(
    model: str | None = None, cache_dir: Path | str = DEFAULT_API_CACHE_DIR
) -> MistralReranker:
    """Factory: the Mistral API reranker (payload-hash disk-cached)."""
    return MistralReranker(model=model or MISTRAL_RERANK_MODEL, cache_dir=cache_dir)
