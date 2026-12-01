"""Cited RAG chat: retrieve top-k chunks, then answer with the Mistral chat model.

The chat call goes through the payload-hash disk cache like everything else, so
re-asking the same question (same context) costs 0 EUR. Abstention: if the best
vector cosine of the query against the store is below ``min_cosine``, we answer
with a fixed abstention message instead of calling the LLM — "correct abstention"
is a first-class eval criterion, ahead of latency.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Protocol

from orphee.embed.client import DEFAULT_CHAT_MODEL, Embedder
from orphee.store.base import ScoredChunk, VectorStore
from orphee.store.hybrid import HybridSearcher

SYSTEM_PROMPT = (
    "Tu es un assistant expert du retour d'expérience nucléaire français (données "
    "publiques de l'ASNR). Réponds en français, UNIQUEMENT à partir des extraits "
    "fournis ci-dessous. RÈGLE ABSOLUE : chaque affirmation factuelle doit être "
    "suivie d'une citation [n] (numéro de l'extrait concerné) — une réponse sans "
    "aucune citation [n] est un échec. Si la réponse n'est pas dans les extraits, "
    "réponds exactement : « Pas trouvé dans les documents fournis. » — n'invente "
    "jamais une source ni un fait."
)

ABSTAIN_MESSAGE = (
    "Pas de réponse trouvée dans les documents (similarité sous le seuil)."
)

# Default chat model for the user-facing CLIs (not for question generation, which
# keeps DEFAULT_CHAT_MODEL): on the chat eval (n=50, cutoff 2024-12-31),
# mistral-medium-latest beats mistral-small-latest on gold_cited
# (+0.14, 95% CI [+0.06, +0.24]); abstention on negatives stays 1.0 either way.
DEFAULT_UI_CHAT_MODEL = "mistral-medium-latest"

CITATION_RE = re.compile(r"\[(\d+)\]")

NO_CITATION_RETRY = (
    "Ta réponse ne contient aucune citation [n]. Reformule en citant "
    "obligatoirement les extraits [n] concernés."
)


def parse_citations(text: str) -> list[int]:
    """Distinct [n] citation indices, in order of appearance."""
    out: list[int] = []
    for m in CITATION_RE.finditer(text):
        n = int(m.group(1))
        if n not in out:
            out.append(n)
    return out


def is_abstention(text: str) -> bool:
    return text == ABSTAIN_MESSAGE or "pas trouvé" in text.lower()


# Per-chunk excerpt cap in the prompt (~375 tokens each; k=8 -> ~3k tokens).
MAX_CONTEXT_CHARS_PER_DOC = 1500


class ChatCompleter(Protocol):
    """Minimal chat surface — satisfied by MistralChat and test fakes."""

    def complete(
        self,
        messages: list[dict[str, str]],
        model: str = ...,
        temperature: float = ...,
    ) -> str: ...


def build_context(
    hits: list[ScoredChunk], max_chars: int = MAX_CONTEXT_CHARS_PER_DOC
) -> str:
    """Numbered excerpts: ``[n] title — url``, a metadata line (structured
    anchors + publication/update dates, so claims about site / INES level /
    INSSN reference / update dates are checkable against the context), then
    the (truncated) text."""
    parts = []
    for n, hit in enumerate(hits, start=1):
        c = hit.chunk
        text = c.text if len(c.text) <= max_chars else c.text[: max_chars - 1] + "…"
        dates = f"publié le {c.published}"
        if c.max_freshness != c.published:
            dates += f", màj le {c.max_freshness}"
        meta = f"{c.anchors} | {dates}" if c.anchors else dates
        parts.append(f"[{n}] {c.title} — {c.url}\nmétadonnées: {meta}\n{text}")
    return "\n\n".join(parts)


def build_messages(query: str, context: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Extraits:\n\n{context}\n\nQuestion: {query}"},
    ]


def answer(
    query: str,
    hits: list[ScoredChunk],
    chat: ChatCompleter,
    *,
    min_cosine: float = 0.0,
    top_cosine: float | None = None,
    model: str = DEFAULT_CHAT_MODEL,
    max_retries: int = 1,
) -> str:
    """Answer with citations; abstain (no LLM call) if top_cosine < min_cosine.

    If the first answer carries no [n] citation (and is not an abstention), retry
    once with an explicit no-citation reminder (each call is payload-cached)."""
    if top_cosine is not None and top_cosine < min_cosine:
        return ABSTAIN_MESSAGE
    messages = build_messages(query, build_context(hits))
    text = chat.complete(messages, model=model, temperature=0.0)
    retries = 0
    while (
        retries < max_retries and not is_abstention(text) and not parse_citations(text)
    ):
        retries += 1
        messages = messages + [
            {"role": "assistant", "content": text},
            {"role": "user", "content": NO_CITATION_RETRY},
        ]
        text = chat.complete(messages, model=model, temperature=0.0)
    return text


def retrieve_context(
    store: VectorStore,
    embedder: Embedder,
    searcher: HybridSearcher | None,
    query: str,
    k: int,
    *,
    max_freshness: date | None = None,
    sources: list[str] | None = None,
) -> tuple[list[ScoredChunk], float]:
    """Embed the query (cached), search top-k (hybrid if searcher, else plain
    vector), and probe the best raw cosine (abstention threshold — independent
    of the fused/rerank score)."""
    vec = embedder.embed([query])[0]
    if searcher is not None:
        hits = searcher.search(
            query, vec, k, max_freshness=max_freshness, sources=sources
        )
    else:
        hits = store.search(vec, k, max_freshness=max_freshness, sources=sources)
    top = store.search(vec, 1, max_freshness=max_freshness, sources=sources)
    return hits, (top[0].score if top else 0.0)
