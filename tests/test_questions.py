"""Offline tests for the question-generation helpers (no network, no LLM)."""

from __future__ import annotations

from datetime import date

from orphee.data.models import IncidentNotice, OutageNotice
from orphee.evaluate import (
    anchor_tokens,
    build_messages,
    build_topic_messages,
    cluster_docs_by_keyword,
    eligible_documents,
    extract_question,
    has_anchor,
    has_topic_anchor,
)


def make_cattenom_doc() -> OutageNotice:
    """Mirrors the real q034 gold doc (Cattenom, piscine, réacteur 2, 2003)."""
    return OutageNotice(
        id="reacteur-2-indisponibilite-du-circuit-de-refroidissement-de-la-piscine",
        source="asnr-reactor-outage-notice",
        url="https://example.test/reacteur-2",
        title=(
            "Réacteur 2 Indisponibilité du circuit de refroidissement de la "
            "piscine combustible."
        ),
        published=date(2003, 8, 27),
        updated=None,
        site="Centrale nucléaire de Cattenom",
        site_detail="Réacteurs de 1300 MWe - EDF",
        chapo=None,
        ines_level=None,
        body=(
            "Le 12 juin 2003, lors d'une opération de maintenance sur le "
            "circuit de réfrigération de la piscine de stockage du combustible "
            "à Cattenom, le système de refroidissement n'a pas assuré sa "
            "fonction pendant environ 5 heures."
        ),
        reactor="réacteur 2",
        outage_kind=None,
    )


class TestExtractQuestion:
    def test_pure_json(self) -> None:
        assert extract_question('{"question": "Pourquoi ?"}') == "Pourquoi ?"

    def test_json_inside_prose(self) -> None:
        text = 'Voici : {"question": "Quelle date ?"} fin.'
        assert extract_question(text) == "Quelle date ?"

    def test_garbage_returns_none(self) -> None:
        assert extract_question("pas de json ici") is None
        assert extract_question('{"autre": 1}') is None
        assert extract_question('{"question": "   "}') is None
        assert extract_question("{invalid json}") is None


class TestHasAnchor:
    def test_vague_question_rejected(self) -> None:
        doc = make_cattenom_doc()
        vague = "Quel niveau de l'échelle INES a été attribué à cette anomalie ?"
        assert not has_anchor(vague, doc)

    def test_site_anchor_accepted(self) -> None:
        doc = make_cattenom_doc()
        q = "Quel événement a touché la centrale de Cattenom en juin 2003 ?"
        assert has_anchor(q, doc)

    def test_equipment_anchor_accepted(self) -> None:
        doc = make_cattenom_doc()
        q = (
            "Quel niveau INES pour l'indisponibilité du circuit de "
            "refroidissement de la piscine combustible ?"
        )
        assert has_anchor(q, doc)

    def test_year_anchor_accepted(self) -> None:
        doc = make_cattenom_doc()
        q = "Que s'est-il passé en 2003 lors de la maintenance ?"
        assert has_anchor(q, doc)

    def test_generic_only_overlap_rejected(self) -> None:
        doc = make_cattenom_doc()
        # overlaps on "réacteur"/"centrale"/"INES" only -> still vague
        q = "Dans quelle centrale ce réacteur a-t-il connu un niveau INES ?"
        assert not has_anchor(q, doc)

    def test_anchor_tokens_from_structured_fields(self) -> None:
        doc = make_cattenom_doc()
        anchors = anchor_tokens(doc)
        assert "cattenom" in anchors
        assert "piscine" in anchors
        assert "refroidissement" in anchors


class TestBuildMessages:
    def test_roles_and_content(self) -> None:
        doc = make_cattenom_doc()
        messages = build_messages(doc)
        assert [m["role"] for m in messages] == ["system", "user"]
        assert "Cattenom" in messages[1]["content"]
        assert "piscine" in messages[1]["content"]
        assert "AUTO-SUFFISANTE" in messages[1]["content"]

    def test_strict_suffix(self) -> None:
        doc = make_cattenom_doc()
        strict = build_messages(doc, strict=True)[1]["content"]
        plain = build_messages(doc)[1]["content"]
        assert len(strict) > len(plain)
        assert "ATTENTION" in strict


def make_notice(doc_id: str, title: str) -> IncidentNotice:
    return IncidentNotice(
        id=doc_id,
        source="asnr-incident-notice",
        url=f"https://example.test/{doc_id}",
        title=title,
        published=date(2021, 3, 1),
        updated=None,
        site="Centrale nucléaire de Test",
        site_detail=None,
        chapo=None,
        ines_level=1,
        body=f"Texte de {doc_id} sur un sujet précis.",
    )


class TestTopicClustering:
    def test_cluster_by_shared_title_keyword(self) -> None:
        docs = [
            make_notice("p1", "Indisponibilité d'une soupape primaire réacteur 1"),
            make_notice("p2", "Fuite sur une soupape du circuit secondaire"),
            make_notice("p3", "Anomalie soupape de relevage des eaux usées"),
            make_notice("s1", "Réglage incorrect d'une vanne"),
            make_notice("u1", "Montée en puissance trop rapide"),
        ]
        clusters = cluster_docs_by_keyword(docs)
        assert "soupape" in clusters
        assert {d.id for d in clusters["soupape"]} == {"p1", "p2", "p3"}
        # unique keywords (df=1), short noise (len < 6) and generic tokens out
        assert "vanne" not in clusters
        assert "reacteur" not in clusters  # generic token, filtered
        assert "pompe" not in clusters  # len 5 < min_len 6: noise filtered

    def test_max_df_cap(self) -> None:
        docs = [make_notice(f"d{i}", f"Anomalie sur la soupape {i}") for i in range(10)]
        clusters = cluster_docs_by_keyword(docs, max_df=8)
        assert "soupape" not in clusters  # df=10 > max_df=8
        clusters2 = cluster_docs_by_keyword(docs, max_df=12)
        assert len(clusters2["soupape"]) == 10

    def test_has_topic_anchor(self) -> None:
        assert has_topic_anchor("Quels avis concernent les pompes ?", "pompe")
        assert not has_topic_anchor("Quels avis pour cet événement ?", "pompe")

    def test_build_topic_messages(self) -> None:
        docs = [
            make_notice("p1", "Pompe primaire"),
            make_notice("p2", "Pompe secondaire"),
        ]
        messages = build_topic_messages("pompe", docs)
        assert [m["role"] for m in messages] == ["system", "user"]
        user = messages[1]["content"]
        assert "pompe" in user
        assert "Pompe primaire" in user and "Pompe secondaire" in user
        assert "2 documents" in user


class TestEligibleDocuments:
    def _doc(
        self,
        published: date,
        updated: date | None = None,
        body: str = "x" * 500,
    ) -> OutageNotice:
        return OutageNotice(
            id=f"doc-{published.isoformat()}-{updated}",
            source="asnr-reactor-outage-notice",
            url="https://example.test/d",
            title="Titre",
            published=published,
            updated=updated,
            site=None,
            site_detail=None,
            chapo=None,
            ines_level=None,
            body=body,
            reactor=None,
            outage_kind=None,
        )

    def test_cutoff_only(self) -> None:
        docs = [
            self._doc(date(2024, 6, 1)),  # eligible
            self._doc(date(2025, 3, 1)),  # after cutoff
            # max_freshness = updated -> after cutoff even if published before
            self._doc(date(2024, 12, 31), updated=date(2025, 2, 1)),
            self._doc(date(2024, 1, 1), body="short"),  # too short
        ]
        out = eligible_documents(docs, cutoff=date(2024, 12, 31))
        assert [d.published for d in out] == [date(2024, 6, 1)]

    def test_holdout_window(self) -> None:
        docs = [
            self._doc(date(2024, 6, 1)),  # dev period, excluded from holdout
            self._doc(date(2023, 1, 1)),  # before min_freshness
            self._doc(date(2025, 1, 15)),  # holdout
            self._doc(date(2025, 2, 1), body="short"),  # too short
        ]
        out = eligible_documents(
            docs, cutoff=date(2026, 12, 31), min_freshness=date(2025, 1, 1)
        )
        assert [d.published for d in out] == [date(2025, 1, 15)]
