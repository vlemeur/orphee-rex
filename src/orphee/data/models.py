"""Pydantic models for scraped ASNR documents.

Every document carries ``max_freshness`` (anti-leakage metadata): the newest
information date it carries (its update date if any, else its publication
date). Eval pipelines must never use a document whose max_freshness is after
the eval cutoff.
"""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, Field, computed_field


class AsnrDocument(BaseModel):
    """Common fields of every scraped ASNR document (HTML article or PDF)."""

    id: str  # URL slug, or PDF file stem (e.g. INSSN-CAE-2025-0257)
    source: str
    url: str
    title: str
    published: date
    updated: date | None = None

    @computed_field
    @property
    def max_freshness(self) -> date:
        return self.updated or self.published


class ControlArticle(AsnrDocument):
    """One "actualité du contrôle" HTML article (incident notice, outage notice).

    Parsed from the Ibexa CMS structure (ArticleHeader / Tooltip / RichText /
    AsideBlock-incident-level); ``ines_level`` is only set for events graded
    on the INES scale (INB and transports — not patients).
    """

    site: str | None = None
    site_detail: str | None = None
    chapo: str | None = None
    ines_level: int | None = None
    body: str


class IncidentNotice(ControlArticle):
    """One avis d'incident INB, parsed from its ASNR HTML page."""

    source: Literal["asnr-incident-notice"] = "asnr-incident-notice"


class MedicalIncidentNotice(ControlArticle):
    """Avis d'incident du domaine médical (ESR de radioprotection)."""

    source: Literal["asnr-medical-incident-notice"] = "asnr-medical-incident-notice"


class PatientRadiotherapyIncidentNotice(ControlArticle):
    """Avis d'incident affectant un patient en radiothérapie."""

    source: Literal["asnr-patient-radiotherapy-incident-notice"] = (
        "asnr-patient-radiotherapy-incident-notice"
    )


class IndustrialIncidentNotice(ControlArticle):
    """Avis d'incident hors installations nucléaires (domaine industriel)."""

    source: Literal["asnr-industrial-incident-notice"] = (
        "asnr-industrial-incident-notice"
    )


class OutageNotice(ControlArticle):
    """Avis d'information sur un arrêt de réacteur de centrale nucléaire."""

    source: Literal["asnr-reactor-outage-notice"] = "asnr-reactor-outage-notice"
    reactor: str | None = None  # e.g. "réacteur 1", from the title
    outage_kind: str | None = None  # e.g. "visite partielle", from the title


class InspectionLetter(AsnrDocument):
    """One lettre de suite d'inspection INB, parsed from its ASNR PDF.

    ``published`` is the inspection date carried by the letter (the listing
    shows the same date); the letter's own signature date is not parsed.
    """

    source: Literal["asnr-inspection-letter"] = "asnr-inspection-letter"
    reference: str  # e.g. INSSN-CAE-2025-0257
    division: str | None = None  # ASNR division code, e.g. CAE
    inspection_date: date | None = None
    theme: str | None = None  # inspection theme, e.g. "surveillance des activités"
    site: str | None = None  # best-effort, from the recipient address block
    site_detail: str | None = None
    reactor: str | None = None  # e.g. "réacteur 3", from the letter opening
    pdf_pages: int
    body: str  # full text extracted from the PDF


# Inspection-letter titles are unbounded body text (greedy theme capture) —
# truncated for the lexical meta string; the structured fields carry the rest.
MAX_META_TITLE_CHARS = 300


class Chunk(BaseModel):
    """One embeddable chunk of an ASNR document, with its citation metadata.

    ``max_freshness`` is copied from the source document (anti-leakage): the
    eval pipeline must never retrieve a chunk whose max_freshness is after the
    eval cutoff. The optional structured fields are copied from the source
    document as well: they are the discriminative anchors for retrieval
    (inspection-letter bodies are generic prose — the site / reference /
    theme live in the parsed fields, not in the body).
    """

    chunk_id: str  # "<doc_id>#<chunk_index>"
    doc_id: str
    source: str
    url: str
    title: str
    published: date
    max_freshness: date
    chunk_index: int
    n_chunks: int
    text: str
    n_chars: int
    # Structured anchors copied from the source document when present.
    site: str | None = None
    site_detail: str | None = None
    chapo: str | None = None
    ines_level: int | None = None
    reactor: str | None = None
    outage_kind: str | None = None
    reference: str | None = None
    division: str | None = None
    inspection_date: date | None = None
    theme: str | None = None

    @property
    def anchors(self) -> str:
        """Structured anchor fields as one string (no title), for lexical matching."""
        parts = []
        for value in (
            self.site,
            self.site_detail,
            self.chapo,
            self.ines_level,
            self.reactor,
            self.outage_kind,
            self.reference,
            self.division,
            self.inspection_date,
            self.theme,
        ):
            if value is not None:
                parts.append(str(value))
        return " ".join(parts)

    @property
    def meta(self) -> str:
        """Truncated title + structured anchors, for lexical matching.

        Inspection-letter titles are unbounded body text (median ~6k chars,
        max ~222k) — truncated here so lexical scoring stays fast and the
        useful head (INSSN reference, theme) is what remains.
        """
        title = self.title[:MAX_META_TITLE_CHARS]
        anchors = self.anchors
        return f"{title} {anchors}" if anchors else title


# Discriminated union over the "source" literal — validates any interim JSONL line.
_ArticleTypes = (
    IncidentNotice
    | OutageNotice
    | MedicalIncidentNotice
    | PatientRadiotherapyIncidentNotice
    | IndustrialIncidentNotice
)
AsnrDocumentUnion = Annotated[
    _ArticleTypes | InspectionLetter,
    Field(discriminator="source"),
]
