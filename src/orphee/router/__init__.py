"""Intent router: deterministic classification + structured metadata path.

``classify`` routes a query to the SEMANTIC chain (hybrid RRF -> rerank ->
cited chat, unchanged) or to the STRUCTURED path (exact filters over the
chunks' citation metadata, date-sorted, capped at k). Doubtful queries fall
back to SEMANTIC; no API call, fully offline.
"""

from orphee.router.intent import (
    INCIDENT_SOURCES,
    Intent,
    QueryFilters,
    RoutedQuery,
    classify,
    known_sites,
    matches_filters,
    parse_filters,
    site_aliases,
)
from orphee.router.structured import STRUCTURED_SCORE, route_query, structured_search

__all__ = [
    "INCIDENT_SOURCES",
    "STRUCTURED_SCORE",
    "Intent",
    "QueryFilters",
    "RoutedQuery",
    "classify",
    "known_sites",
    "matches_filters",
    "parse_filters",
    "route_query",
    "site_aliases",
    "structured_search",
]
