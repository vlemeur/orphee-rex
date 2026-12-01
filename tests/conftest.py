"""Shared fixtures for the offline test suite (synthetic data, no network)."""

import pytest

from orphee.demo.synthpdf import pdf_from_lines

# Minimal synthetic ASNR incident-notice page, mirroring the Ibexa structure
# verified on the real pages during recon (ArticleHeader / Tooltip / RichText
# / AsideBlock), including a lexicon tooltip span in the body.
SYNTHETIC_NOTICE_HTML = """<!doctype html>
<html><head>
<title>Événement test - 03/09/2021 - ASNR</title>
<meta property="og:title" content="Événement test"/>
</head><body>
<div class="ArticleHeader ArticleHeader--red">
  <div class="Tooltip-element">
    <span class="Tooltip-title">Centrale nucléaire de Test</span>
    <span class="Tooltip-description">Réacteurs de 900 MWe - EDF</span>
  </div>
  <h1 class="ArticleHeader-title">Événement significatif test</h1>
  <div class="ArticleHeader-chapo">
    <div class="ibexa_richtext-field"><p>Résumé chapo.</p></div>
  </div>
  <div class="ArticleHeader-infobar">
    <p class="ArticleHeader-date">Publié le 15/02/2017</p>
    <div><small>Date de la dernière mise à jour : 03/09/2021</small></div>
  </div>
</div>
<div class="RichText"><div class="ibexa_richtext-field">
<p>Le 26 janvier 2017, l'exploitant déclare un événement classé au
<span data-title="INES" data-content="lexique">niveau 2</span> de l'échelle INES.</p>
</div></div>
<div class="AsideBlock">
  <h4>Classement de l'incident (INES)</h4>
  <p class="AsideBlock-incident-level">Niveau 2</p>
</div>
</body></html>
"""


@pytest.fixture
def synthetic_notice_html() -> str:
    return SYNTHETIC_NOTICE_HTML


# Synthetic reactor-outage page: same Ibexa structure, title carries the
# reactor number and the outage kind.
SYNTHETIC_OUTAGE_HTML = """<!doctype html>
<html><head>
<title>Arrêt pour visite partielle du réacteur 1 - ASNR</title>
<meta property="og:title" content="Arrêt pour visite partielle du réacteur 1"/>
</head><body>
<div class="ArticleHeader">
  <div class="Tooltip-element">
    <span class="Tooltip-title">Centrale nucléaire de Gravelines</span>
    <span class="Tooltip-description">Réacteurs de 900 MWe - EDF</span>
  </div>
  <h1 class="ArticleHeader-title">Arrêt pour visite partielle du réacteur 1</h1>
  <div class="ArticleHeader-infobar">
    <p class="ArticleHeader-date">Publié le 04/05/2026</p>
  </div>
</div>
<div class="RichText"><div class="ibexa_richtext-field">
<p>Le réacteur 1 de la centrale nucléaire de Gravelines a été arrêté pour
maintenance le 12 juillet 2025.</p>
</div></div>
</body></html>
"""


@pytest.fixture
def synthetic_outage_html() -> str:
    return SYNTHETIC_OUTAGE_HTML


def make_synthetic_letter_pdf(lines: list[str]) -> bytes:
    """Build a minimal valid one-page PDF whose text is `lines` (pypdf-readable).

    Offline test helper — the content stream is latin-1 (WinAnsi), so keep the
    lines ASCII (accents do not round-trip through pypdf here).
    """
    return pdf_from_lines(lines)


# Mirrors the real letter layout ("Lettre de suite de l'inspection du ...
# sur le thème de ..."), kept ASCII: a hand-made PDF stream does not round-trip
# accents through pypdf. Accented date parsing is unit-tested separately.
SYNTHETIC_LETTER_LINES = [
    "Lettre de suite de l'inspection du 27/02/2025 sur le theme de la "
    "surveillance des activites",
    "No dossier : Inspection no INSSN-CAE-2025-0257",
    "Division de Caen",
    "Monsieur le directeur du Centre Nucléaire de Production d'Electricité de "
    "Dampierre-en-Burly",
    "BP 18",
    "18240 OUZOUER-SUR-LOIRE",
    "dans le cadre de l'arret pour simple rechargement du reacteur 3.",
    "Par lettre citee en reference, vous m'avez adresse vos observations.",
]


@pytest.fixture
def synthetic_letter_pdf() -> bytes:
    return make_synthetic_letter_pdf(SYNTHETIC_LETTER_LINES)
