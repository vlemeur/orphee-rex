"""Structured (metadata-filter) retrieval path.

For enumeration queries the router picks this path instead of the vector chain:
the parsed filters are applied exactly over the chunks' normalized citation
metadata, results are sorted by publication date (newest first) and capped at
k. The anti-leakage contract is identical to the semantic path:
``max_freshness`` / ``--cutoff`` and ``sources`` are applied BEFORE capping,
so a chunk newer than the cutoff can never be returned.

All matched chunks get score 1.0: the match is exact (boolean metadata), not a
similarity — the cosine abstention threshold does not apply to this path.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

from orphee.router.intent import (
    Intent,
    QueryFilters,
    RoutedQuery,
    classify,
    matches_filters,
    parse_filters,
)
from orphee.store.base import ScoredChunk, VectorStore

STRUCTURED_SCORE = 1.0


def structured_search(
    store: VectorStore,
    filters: QueryFilters,
    k: int = 8,
    *,
    max_freshness: date | None = None,
    sources: Sequence[str] | None = None,
) -> list[ScoredChunk]:
    """All chunks matching the filters, sorted by published date desc, capped
    at ``k``. ``max_freshness`` (anti-leakage cutoff) and ``sources`` (CLI
    restriction, ANDed with the parsed filter sources) apply before the cap.
    """
    if k <= 0:
        return []
    cli_sources = set(sources) if sources else None
    hits: list[ScoredChunk] = []
    for chunk in store.iter_chunks():
        if max_freshness is not None and chunk.max_freshness > max_freshness:
            continue
        # the parsed doc-type filter and the CLI --source restriction are both
        # restrictions: they AND (never widen each other)
        if filters.sources and chunk.source not in filters.sources:
            continue
        if cli_sources and chunk.source not in cli_sources:
            continue
        if not matches_filters(chunk, filters):
            continue
        hits.append(ScoredChunk(chunk=chunk, score=STRUCTURED_SCORE))
    hits.sort(
        key=lambda h: (h.chunk.published, h.chunk.max_freshness, h.chunk.chunk_id),
        reverse=True,
    )
    return hits[:k]


def route_query(
    query: str,
    store: VectorStore,
    *,
    sites: frozenset[str],
    k: int = 8,
    max_freshness: date | None = None,
    sources: Sequence[str] | None = None,
) -> tuple[RoutedQuery, list[ScoredChunk] | None]:
    """Classify ``query``; on STRUCTURED also run the metadata-filter search.

    Returns ``(routed, hits)`` where ``hits`` is the structured result list on
    STRUCTURED and ``None`` on SEMANTIC (the caller then uses the usual
    vector/hybrid chain).
    """
    intent = classify(query, sites=sites)
    filters = parse_filters(query, sites=sites)
    routed = RoutedQuery(query=query, intent=intent, filters=filters)
    if intent is Intent.STRUCTURED:
        hits = structured_search(
            store, filters, k, max_freshness=max_freshness, sources=sources
        )
        return routed, hits
    return routed, None
