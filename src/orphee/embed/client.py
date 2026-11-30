"""mistral-embed client (La Plateforme API, disk-cached) + Mistral chat client.

``MistralEmbedder`` calls mistral-embed (1024-d, 8192-token input window) via
La Plateforme, batch by batch, cached per batch payload under
results/cache/mistral/ — a cache hit never touches the network, so re-runs
are free. Covered by the Vibe Pro subscription's monthly API credit
(25.50 EUR/month); the payload cache keeps us well inside it.

``MistralChat`` is the chat completion client (RAG generation), cached by
payload hash. API key via MISTRAL_API_KEY env / .env — never in code or logs.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import requests
from tqdm import tqdm

from orphee.embed.cache import DEFAULT_API_CACHE_DIR, JsonDiskCache, payload_key

logger = logging.getLogger(__name__)

API_BASE = "https://api.mistral.ai/v1"
MISTRAL_EMBED_MODEL = "mistral-embed"  # 1024-d, 8192-token input window
MISTRAL_EMBED_DIM = 1024
DEFAULT_CHAT_MODEL = "mistral-small-latest"
DEFAULT_TIMEOUT_S = 120.0
# Backoff on transient statuses (429 rate limit + 5xx server errors): base
# seconds, doubled per retry, capped; Retry-After wins if sent.
# Tests monkeypatch this to 0.
RATE_LIMIT_BACKOFF_S = 2.0
RATE_LIMIT_MAX_RETRIES = 8
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


def post_json_with_retry(
    session: SessionLike, url: str, payload: dict[str, Any], timeout_s: float
) -> Any:
    """POST JSON with exponential backoff on transient statuses (429/5xx).

    Other >=400 raise immediately. Failed attempts are NOT cached by the
    callers, so a crashed run only re-pays the calls that never succeeded."""
    delay = RATE_LIMIT_BACKOFF_S
    status = 0
    for attempt in range(RATE_LIMIT_MAX_RETRIES + 1):
        resp = session.post(url, json=payload, timeout=timeout_s)
        status = resp.status_code
        if status in RETRYABLE_STATUS and attempt < RATE_LIMIT_MAX_RETRIES:
            headers = getattr(resp, "headers", None) or {}
            retry_after = headers.get("Retry-After")
            sleep_s = float(retry_after) if retry_after else delay
            logger.info(
                "%d transient, retrying in %.1fs (%d/%d)",
                status,
                sleep_s,
                attempt + 1,
                RATE_LIMIT_MAX_RETRIES,
            )
            time.sleep(min(sleep_s, 60.0))
            delay = min(delay * 2, 60.0)
            continue
        if status >= 400:
            raise RuntimeError(f"Mistral API {status}: {resp.text[:300]}")
        return resp
    raise RuntimeError(f"Mistral API {status}: transient, retries exhausted")


class Embedder(Protocol):
    """The mockable embedding surface: texts -> (n, dim) float32 matrix."""

    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class SessionLike(Protocol):
    """Minimal POST surface — satisfied by requests.Session and test fakes."""

    headers: dict[str, str]

    def post(self, url: str, json: dict[str, Any], timeout: float) -> Any: ...


class MistralEmbedder:
    """mistral-embed via La Plateforme API — cached per batch payload."""

    def __init__(
        self,
        model: str = MISTRAL_EMBED_MODEL,
        api_key: str | None = None,
        cache_dir: Path | str = DEFAULT_API_CACHE_DIR,
        session: SessionLike | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        batch_size: int = 64,
    ) -> None:
        self.name = "mistral"
        self.model = model
        self.dim = MISTRAL_EMBED_DIM
        self.batch_size = batch_size
        self.timeout_s = timeout_s
        api_key = api_key or os.environ.get("MISTRAL_API_KEY", "")
        if not api_key:
            raise ValueError("MISTRAL_API_KEY missing (env or .env)")
        self.session = session or requests.Session()
        self.session.headers["Authorization"] = f"Bearer {api_key}"
        self.cache = JsonDiskCache(cache_dir)

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        key = payload_key(payload)
        cached = self.cache.get(key)
        if cached is not None:
            logger.debug("cache hit: %s", key[:12])
            return cached
        n_inputs = len(payload["input"])
        logger.info("API call: embeddings %s (%d inputs)", payload["model"], n_inputs)
        resp = post_json_with_retry(
            self.session, f"{API_BASE}/embeddings", payload, self.timeout_s
        )
        data = resp.json()
        self.cache.put(key, data)
        return data

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        """POST one batch. On the API's per-request token cap (400, code 3210
        "Too many tokens overall"), split the batch in half and retry. Batches
        that fit keep their exact payload, so disk-cache hits are preserved."""
        try:
            data = self._post({"model": self.model, "input": batch})
        except RuntimeError as exc:
            if len(batch) > 1 and "Too many tokens" in str(exc):
                mid = len(batch) // 2
                logger.info("batch of %d inputs over token cap, splitting", len(batch))
                return self._embed_batch(batch[:mid]) + self._embed_batch(batch[mid:])
            raise
        vecs = [item["embedding"] for item in data["data"]]
        if len(vecs) != len(batch):
            raise RuntimeError("embedding count mismatch in API response")
        return vecs

    def embed(self, texts: list[str]) -> np.ndarray:
        all_vecs: list[list[float]] = []
        n_batches = (len(texts) + self.batch_size - 1) // self.batch_size
        for start in tqdm(
            range(0, len(texts), self.batch_size),
            desc="mistral embed",
            unit="batch",
            total=n_batches,
        ):
            all_vecs.extend(self._embed_batch(texts[start : start + self.batch_size]))
        matrix = np.asarray(all_vecs, dtype=np.float32)
        if matrix.size == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        if matrix.shape[1] != self.dim:
            raise RuntimeError(f"unexpected embedding dim: {matrix.shape[1]}")
        return matrix


class MistralChat:
    """Chat completions (RAG generation) — every call cached by payload hash."""

    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: Path | str = DEFAULT_API_CACHE_DIR,
        session: SessionLike | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        api_key = api_key or os.environ.get("MISTRAL_API_KEY", "")
        if not api_key:
            raise ValueError("MISTRAL_API_KEY missing (env or .env)")
        self.session = session or requests.Session()
        self.session.headers["Authorization"] = f"Bearer {api_key}"
        self.cache = JsonDiskCache(cache_dir)
        self.timeout_s = timeout_s

    def complete(
        self,
        messages: list[dict[str, str]],
        model: str = DEFAULT_CHAT_MODEL,
        temperature: float = 0.0,
    ) -> str:
        payload = {"model": model, "messages": messages, "temperature": temperature}
        key = payload_key(payload)
        cached = self.cache.get(key)
        if cached is not None:
            return str(cached["choices"][0]["message"]["content"])
        logger.info("API call: chat/completions %s", model)
        resp = post_json_with_retry(
            self.session, f"{API_BASE}/chat/completions", payload, self.timeout_s
        )
        data = resp.json()
        self.cache.put(key, data)
        return str(data["choices"][0]["message"]["content"])


def make_embedder(
    model: str | None = None,
    cache_dir: Path | str = DEFAULT_API_CACHE_DIR,
) -> Embedder:
    """Factory: the Mistral API embedder (payload-hash disk-cached)."""
    return MistralEmbedder(model=model or MISTRAL_EMBED_MODEL, cache_dir=cache_dir)
