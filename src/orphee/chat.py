"""Cited RAG chat: retrieve top-k chunks, then answer with the Mistral chat model.

The chat call goes through the payload-hash disk cache like everything else, so
re-asking the same question (same context) costs 0 EUR. Abstention: if the best
vector cosine of the query against the store is below ``min_cosine``, we answer
with a fixed abstention message instead of calling the LLM — "correct abstention"
is a first-class eval criterion, ahead of latency.
"""

from __future__ import annotations

from typing import Protocol

from orphee.store.base import ScoredChunk

SYSTEM_PROMPT = (
    "Tu es un assistant expert du retour d'expérience nucléaire français (données "
    "publiques de l'ASNR). Réponds en français, UNIQUEMENT à partir des extraits "
    "fournis ci-dessous, en citant les sources entre crochets [n] (numéros des "
    "extraits). Cite au moins un [n] par affirmation factuelle. Si la réponse "
    "n'est pas dans les extraits, dis-le explicitement (« pas trouvé dans les "
    "documents fournis ») — n'invente jamais une source ni un fait."
)

ABSTAIN_MESSAGE = (
    "Pas de réponse trouvée dans les documents (similarité sous le seuil)."
)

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
    """Numbered excerpts: ``[n] title — url\\n text`` (text truncated)."""
    parts = []
    for n, hit in enumerate(hits, start=1):
        c = hit.chunk
        text = c.text if len(c.text) <= max_chars else c.text[: max_chars - 1] + "…"
        parts.append(f"[{n}] {c.title} — {c.url}\n{text}")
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
) -> str:
    """Answer with citations; abstain (no LLM call) if top_cosine < min_cosine."""
    if top_cosine is not None and top_cosine < min_cosine:
        return ABSTAIN_MESSAGE
    return chat.complete(build_messages(query, build_context(hits)), temperature=0.0)
