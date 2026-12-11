"""Offline tests for the intent router (deterministic, no network, no API).

Covers: intent classification (semantic / structured / hybrid / absurd),
filter parsing (multiple years, site, INES level, INSSN reference, doc type),
doubtful -> semantic fallback, the structured search over a synthetic
NumpyStore (date-desc sort, k cap) and the anti-leakage cutoff on the
structured path.
"""

from datetime import date

import numpy as np

from orphee.data.models import Chunk
from orphee.router import (
    Intent,
    classify,
    known_sites,
    matches_filters,
    parse_filters,
    route_query,
    structured_search,
)
from orphee.store.numpy_store import NumpyStore

SITES = known_sites(
    ["Centrale nucléaire de Gravelines", "Centrale nucléaire de Dampierre-en-Burly"]
)


def _chunk(
    doc_id: str,
    *,
    published: date,
    source: str = "asnr-incident-notice",
    site: str | None = None,
    ines_level: int | None = None,
    reference: str | None = None,
    max_freshness: date | None = None,
    text: str = "Corps du document.",
) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}#0",
        doc_id=doc_id,
        source=source,
        url=f"https://example.test/{doc_id}",
        title=f"Titre {doc_id}",
        published=published,
        max_freshness=max_freshness or published,
        chunk_index=0,
        n_chunks=1,
        text=text,
        n_chars=len(text),
        site=site,
        ines_level=ines_level,
        reference=reference,
    )


def _store() -> NumpyStore:
    chunks = [
        _chunk(
            "ines2-gra-2023",
            published=date(2023, 3, 15),
            site="Centrale nucléaire de Gravelines",
            ines_level=2,
        ),
        _chunk(
            "ines2-dam-2024",
            published=date(2024, 7, 2),
            site="Centrale nucléaire de Dampierre-en-Burly",
            ines_level=2,
        ),
        _chunk(
            "ines1-gra-2023",
            published=date(2023, 9, 3),
            site="Centrale nucléaire de Gravelines",
            ines_level=1,
        ),
        _chunk(
            "avis-gra-2019",
            published=date(2019, 5, 20),
            site="Centrale nucléaire de Gravelines",
        ),
        _chunk(
            "avis-gra-2021",
            published=date(2021, 11, 8),
            site="Centrale nucléaire de Gravelines",
        ),
        _chunk(
            "lettre-2025",
            published=date(2025, 2, 27),
            source="asnr-inspection-letter",
            reference="INSSN-CAE-2025-0257",
            site="Centrale nucléaire de Dampierre-en-Burly",
            max_freshness=date(2025, 3, 1),
        ),
        _chunk(
            "arret-gra-2024",
            published=date(2024, 5, 4),
            source="asnr-reactor-outage-notice",
            site="Centrale nucléaire de Gravelines",
        ),
    ]
    rng = np.random.default_rng(0)
    return NumpyStore(chunks, rng.normal(size=(len(chunks), 8)).astype(np.float32))


class TestClassify:
    def test_semantic_queries(self) -> None:
        for q in (
            "Que s'est-il passé sur la tranche 2 de Gravelines en 2023 ?",
            "Quels thèmes ont été inspectés au CNPE de Golfech en avril 2018 ?",
            "Explique le déroulement de l'événement EDE.",
            "Quelle est la recette de la tarte Tatin ?",  # absurde
            "Combien de litres d'eau consomme une douche de 10 minutes ?",  # no anchor
        ):
            assert classify(q, sites=SITES) is Intent.SEMANTIC, q

    def test_structured_quantifiers(self) -> None:
        for q in (
            "Tous les avis de 2019 sur Gravelines ?",
            "La liste des incidents INES de niveau 2 en 2023",
            "Quels sont les arrêts de réacteur de Gravelines en 2024 ?",
            "Combien de lettres de suite INSSN-CAE-2025-0257 ?",
            "L'ensemble des avis publiés en 2021 à Gravelines",
        ):
            assert classify(q, sites=SITES) is Intent.STRUCTURED, q

    def test_structured_leading_quels_with_ines(self) -> None:
        # the README example: leading "Quels" + INES level -> enumeration
        assert (
            classify("Quels incidents INES de niveau 2 en 2023 ?", sites=SITES)
            is Intent.STRUCTURED
        )
        # leading "Quels" + site/year only -> semantic (no INES / INSSN anchor)
        assert (
            classify("Quels événements à Gravelines en 2023 ?", sites=SITES)
            is Intent.SEMANTIC
        )

    def test_doubtful_falls_back_to_semantic(self) -> None:
        assert classify("tous les documents", sites=SITES) is Intent.SEMANTIC
        assert classify("", sites=SITES) is Intent.SEMANTIC
        assert classify("???", sites=SITES) is Intent.SEMANTIC


class TestParseFilters:
    def test_multiple_years(self) -> None:
        f = parse_filters("avis de 2019 et 2021 sur Gravelines", sites=SITES)
        assert f.years == frozenset({2019, 2021})
        assert f.site == "gravelines"

    def test_site_alias(self) -> None:
        f = parse_filters("à Dampierre-en-Burly", sites=SITES)
        assert f.site == "dampierre"

    def test_ines_level(self) -> None:
        assert parse_filters("INES niveau 2", sites=SITES).ines_level == 2
        assert parse_filters("niveau 3 de l'échelle INES", sites=SITES).ines_level == 3
        assert parse_filters("niveau 2 en 2023", sites=SITES).ines_level is None

    def test_reference_and_type(self) -> None:
        f = parse_filters("lettre de suite INSSN-CAE-2025-0257", sites=SITES)
        assert f.reference == "INSSN-CAE-2025-0257"
        assert f.sources == frozenset({"asnr-inspection-letter"})
        f = parse_filters("arrêt pour visite partielle du réacteur 1", sites=SITES)
        assert f.sources == frozenset({"asnr-reactor-outage-notice"})
        f = parse_filters("avis d'incident médical", sites=SITES)
        assert "asnr-medical-incident-notice" in f.sources

    def test_no_anchor(self) -> None:
        assert parse_filters("que s'est-il passé ?", sites=SITES).is_empty()


class TestStructuredSearch:
    def test_filters_and_date_desc_sort(self) -> None:
        store = _store()
        f = parse_filters("Quels incidents INES de niveau 2 en 2023 ?", sites=SITES)
        hits = structured_search(store, f, 8)
        assert [h.chunk.doc_id for h in hits] == ["ines2-gra-2023"]
        assert all(h.score == 1.0 for h in hits)

    def test_year_only_spans_docs_sorted_desc(self) -> None:
        store = _store()
        f = parse_filters("tous les avis de Gravelines en 2019, 2021", sites=SITES)
        hits = structured_search(store, f, 8)
        assert [h.chunk.doc_id for h in hits] == ["avis-gra-2021", "avis-gra-2019"]

    def test_k_cap(self) -> None:
        store = _store()
        f = parse_filters("tous les avis sur Gravelines", sites=SITES)
        hits = structured_search(store, f, 2)
        assert len(hits) == 2
        assert hits[0].chunk.doc_id == "arret-gra-2024"  # newest first

    def test_cutoff_anti_leakage(self) -> None:
        store = _store()
        f = parse_filters("toutes les lettres de suite", sites=SITES)
        # cutoff before the letter's max_freshness -> excluded
        hits = structured_search(store, f, 8, max_freshness=date(2024, 12, 31))
        assert hits == []
        hits = structured_search(store, f, 8, max_freshness=date(2025, 12, 31))
        assert [h.chunk.doc_id for h in hits] == ["lettre-2025"]

    def test_source_restriction_anded(self) -> None:
        store = _store()
        f = parse_filters("tous les avis de Gravelines en 2024", sites=SITES)
        hits = structured_search(store, f, 8, sources=["asnr-reactor-outage-notice"])
        assert [h.chunk.doc_id for h in hits] == ["arret-gra-2024"]
        hits = structured_search(store, f, 8, sources=["asnr-incident-notice"])
        assert hits == []  # no incident notice in 2024 at Gravelines

    def test_route_query_semantic_returns_no_hits(self) -> None:
        store = _store()
        routed, hits = route_query(
            "Que s'est-il passé à Gravelines ?", store, sites=SITES, k=5
        )
        assert routed.intent is Intent.SEMANTIC
        assert hits is None

    def test_route_query_structured(self) -> None:
        store = _store()
        routed, hits = route_query(
            "Quels incidents INES de niveau 2 en 2024 ?",
            store,
            sites=SITES,
            k=5,
            max_freshness=date(2024, 12, 31),
        )
        assert routed.intent is Intent.STRUCTURED
        assert hits is not None
        assert [h.chunk.doc_id for h in hits] == ["ines2-dam-2024"]


class TestMatchesFiltersOnDocuments:
    def test_duck_typed_matcher(self) -> None:
        chunk = _chunk(
            "x",
            published=date(2023, 1, 1),
            site="Centrale nucléaire de Gravelines",
            ines_level=2,
        )
        f = parse_filters("INES niveau 2 à Gravelines en 2023", sites=SITES)
        assert matches_filters(chunk, f)
        f = parse_filters("INES niveau 1 à Gravelines en 2023", sites=SITES)
        assert not matches_filters(chunk, f)
