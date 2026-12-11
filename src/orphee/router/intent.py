"""Deterministic intent classifier + metadata-filter parser (no API, offline).

Two intents:

- ``SEMANTIC`` — "what happened on reactor X?" — served by the existing
  hybrid RRF -> rerank -> chat chain, unchanged;
- ``STRUCTURED`` — enumerations ("all 2019 notices for Gravelines",
  "which INES level-2 incidents in 2023?") — served by an exact metadata
  filter over the chunks' normalized citation fields (year, site, INES level,
  document type / source, INSSN reference).

Classification is rule-based and deterministic. A doubtful query ALWAYS
falls back to ``SEMANTIC`` — the router never blocks, never calls an API.
An LLM fallback may be added behind a flag later; the default must work
offline.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum

from orphee.pipeline.textutil import fold

# Incident-notice sources (INB + transports, medical, patient, industrial).
INCIDENT_SOURCES = frozenset(
    {
        "asnr-incident-notice",
        "asnr-medical-incident-notice",
        "asnr-patient-radiotherapy-incident-notice",
        "asnr-industrial-incident-notice",
    }
)


class Intent(Enum):
    SEMANTIC = "semantic"
    STRUCTURED = "structured"


@dataclass(frozen=True)
class QueryFilters:
    """Metadata filters parsed from a query (all optional).

    ``years`` matches the publication year; ``site`` is a folded site alias
    (e.g. "gravelines"); ``ines_level`` the INES grade; ``sources`` the chunk
    sources (document types); ``reference`` an INSSN reference.
    """

    years: frozenset[int] = frozenset()
    site: str | None = None
    ines_level: int | None = None
    sources: frozenset[str] = frozenset()
    reference: str | None = None

    def has_anchor(self) -> bool:
        """True if at least one metadata anchor was recognized."""
        return bool(
            self.years
            or self.site
            or self.ines_level is not None
            or self.sources
            or self.reference
        )

    def is_empty(self) -> bool:
        return not self.has_anchor()


# --- deterministic patterns (applied on the accent-folded query) ----------

# Enumeration quantifiers: a query with one of these asks for a LIST.
_QUANTIFIERS = (
    r"\btous les\b",
    r"\btoutes les\b",
    r"\btous ces\b",
    r"\bla liste (de|des|du|de la)\b",
    r"\bliste des\b",
    r"\bquels sont les\b",
    r"\bquelles sont les\b",
    r"\bcombien de\b",
    r"\bl'ensemble (de|des|du)\b",
    r"\blister\b",
    r"\brecens(er|ez)\b",
    r"\benum[eé]r(er|ez)\b",
)
QUANTIFIER_RE = re.compile("|".join(_QUANTIFIERS))

# A leading "quel(s)/quelle(s)" + a strong anchor (INES level / INSSN ref)
# also denotes an enumeration ("Quels incidents INES de niveau 2 en 2023 ?")
# without hitting semantic questions ("Quels thèmes ont été inspectés...").
LEADING_QUEL_RE = re.compile(r"^\s*quels?\b|^\s*quelles?\b")

_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_INES_RE = re.compile(
    r"ines[^.]{0,25}?niveau\s*(\d+)\b"
    r"|niveau\s*(\d+)\b[^.]{0,25}?ines\b"
    r"|niveau\s+ines\s*(\d+)\b"
)
_REFERENCE_RE = re.compile(r"\binssn-[a-z]+-\d{4}-\d+\b")

# Document-type keywords -> chunk sources.
_TYPE_PATTERNS: tuple[tuple[re.Pattern[str], frozenset[str]], ...] = (
    (
        re.compile(r"lettres? de suite|\binssn\b|lettre d.?inspection"),
        frozenset({"asnr-inspection-letter"}),
    ),
    (
        re.compile(r"arr[eê]ts? de r[ée]acteurs?|visite partielle|visite d[ée]cennale"),
        frozenset({"asnr-reactor-outage-notice"}),
    ),
    (re.compile(r"avis\s+d.?incident|\bincidents?\b"), frozenset(INCIDENT_SOURCES)),
    (
        re.compile(r"\bavis\b"),
        frozenset(INCIDENT_SOURCES | {"asnr-reactor-outage-notice"}),
    ),
)

# Site-name prefixes stripped when deriving aliases from chunk/document
# ``site`` values ("Centrale nucléaire de Gravelines" -> "gravelines" — the
# example is corpus data, the comment is English).
_SITE_PREFIX_RE = re.compile(
    r"^(centrale nucl[eé]aire de |cnpe de |cnpe du |cea |centre nucl[eé]aire de "
    r"production d.?[eé]lectricit[eé] |centre nucl[eé]aire de )",
    re.I,
)
# Too generic to be a site anchor on their own (first tokens of site values
# like "Centrale nucléaire de X" must never match as a site).
_GENERIC_SITE_TOKENS = frozenset(
    {
        "saint",
        "centre",
        "centrale",
        "france",
        "electricite",
        "nucleaire",
        "reacteur",
        "site",
        "installation",
        "societe",
    }
)
_MIN_SITE_ALIAS_LEN = 5


def site_aliases(site: str | None) -> set[str]:
    """Folded matching aliases for one site value: the full folded name, its
    first significant token ("Dampierre-en-Burly" -> "dampierre"), and the
    "St-" -> "Saint-" expansion ("St-Laurent-des-Eaux" -> "saint-laurent",
    "saint-laurent-des-eaux")."""
    if not site:
        return set()
    f = fold(site)
    stripped = fold(_SITE_PREFIX_RE.sub("", site)).strip()
    aliases = {f} if f else set()
    if stripped:
        aliases.add(stripped)
        parts = re.split(r"[\s\-]+", stripped)
        first = parts[0]
        if len(first) >= _MIN_SITE_ALIAS_LEN and first not in _GENERIC_SITE_TOKENS:
            aliases.add(first)
        if first == "st" and len(parts) > 1:  # "St-Laurent" == "Saint-Laurent"
            second = parts[1]
            if len(second) >= _MIN_SITE_ALIAS_LEN:
                aliases.add("saint-" + second)
            aliases.add("saint-" + "-".join(parts[1:]))
    return {a for a in aliases if len(a) >= 4}


def known_sites(values: Iterable[str | None]) -> frozenset[str]:
    """Derive the known-site alias set from the corpus (chunk/document ``site``
    values), e.g. ``known_sites(chunk.site for chunk in store.iter_chunks())``."""
    aliases: set[str] = set()
    for value in values:
        aliases |= site_aliases(value)
    return frozenset(aliases)


def _match_site(folded_query: str, alias: str) -> bool:
    return re.search(
        r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", folded_query
    )


def parse_filters(query: str, *, sites: Iterable[str] = ()) -> QueryFilters:
    """Extract metadata filters from a natural-language query (deterministic).

    ``sites`` is the corpus-derived alias set (see ``known_sites``); without it
    no site filter is recognized.
    """
    q = fold(query)
    years = frozenset(int(y) for y in _YEAR_RE.findall(q))

    ines_level: int | None = None
    m = _INES_RE.search(q)
    if m:
        ines_level = int(next(g for g in m.groups() if g))
    else:
        # bare "niveau N" in an incident/avis context ("avis d'incident de
        # niveau 1 en 2016...") — not a generic "niveau" mention
        m = re.search(r"niveau\s*(\d+)\b", q)
        if m and re.search(r"\bines\b|\bincidents?\b|\bavis\b", q):
            ines_level = int(m.group(1))

    reference: str | None = None
    m = _REFERENCE_RE.search(q)
    if m:
        reference = m.group(0).upper()

    site: str | None = None
    # shortest alias first: canonical short name ("dampierre" over the full
    # "dampierre-en-burly"), whichever form the query uses
    for alias in sorted(sites, key=len):
        if _match_site(q, alias):
            site = alias
            break

    sources: set[str] = set()
    for pattern, srcs in _TYPE_PATTERNS:
        if pattern.search(q):
            sources |= srcs
    return QueryFilters(
        years=years,
        site=site,
        ines_level=ines_level,
        sources=frozenset(sources),
        reference=reference,
    )


def classify(query: str, *, sites: Iterable[str] = ()) -> Intent:
    """Rule-based intent classification. Doubtful -> SEMANTIC, never an error."""
    filters = parse_filters(query, sites=sites)
    if filters.is_empty():
        return Intent.SEMANTIC
    if QUANTIFIER_RE.search(fold(query)):
        return Intent.STRUCTURED
    if LEADING_QUEL_RE.match(fold(query)) and (
        filters.ines_level is not None or filters.reference is not None
    ):
        return Intent.STRUCTURED
    return Intent.SEMANTIC


def _site_matches(
    obj_site: str | None, obj_site_detail: str | None, alias: str
) -> bool:
    haystacks = (fold(obj_site or ""), fold(obj_site_detail or ""))
    return any(
        re.search(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", h)
        for h in haystacks
        if h
    )


def matches_filters(obj: object, filters: QueryFilters) -> bool:
    """True if a chunk OR an interim document matches all present filters.

    Duck-typed on the shared field names (``published``, ``site``,
    ``site_detail``, ``ines_level``, ``reference``, ``source``) so the same
    matcher serves the structured retrieval path (chunks) and the enumeration
    question verification (documents).
    """
    if (
        filters.years
        and getattr(obj, "published", None) is not None
        and obj.published.year not in filters.years  # type: ignore[attr-defined]
    ):
        return False
    if filters.site and not _site_matches(
        getattr(obj, "site", None), getattr(obj, "site_detail", None), filters.site
    ):
        return False
    if (
        filters.ines_level is not None
        and getattr(obj, "ines_level", None) != filters.ines_level
    ):
        return False
    if filters.reference is not None:
        ref = getattr(obj, "reference", None)
        if not ref or fold(str(ref)).upper() != filters.reference:
            return False
    return not (filters.sources and getattr(obj, "source", None) not in filters.sources)


@dataclass
class RoutedQuery:
    """Outcome of routing one query."""

    query: str
    intent: Intent
    filters: QueryFilters = field(default_factory=QueryFilters)
