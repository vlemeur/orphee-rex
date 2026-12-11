"""Question-set generation helpers for the retrieval eval (strict typing).

A generated question must be SELF-CONTAINED: a user who has NOT seen the
document must be able to tell which event is meant, from anchors in the
question itself (site/centrale, date, reactor, equipment, INSSN reference...).
A vague question ("quel niveau INES pour cet événement ?") carries no
retrieval signal, so recall@k would measure the question generator, not the
retriever — ``has_anchor`` rejects such questions deterministically (no LLM
needed for the check).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from datetime import date

from orphee.data.models import AsnrDocument
from orphee.pipeline.textutil import (
    DEFAULT_STOPWORDS,
    NUCLEAR_GENERIC,
    fold,
    tokens,
)

SYSTEM_PROMPT = (
    "Tu es un évaluateur d'un moteur de recherche sur le retour d'expérience "
    "nucléaire français (ASNR)."
)

USER_PROMPT_TMPL = (
    "Voici un document ASNR :\n\n"
    "TITRE : {title}\nSITE : {site}\nDATE DE PUBLICATION : {published}\n"
    "TEXTE :\n{body}\n\n"
    "Rédige UNE question en français qu'un utilisateur pourrait poser SANS "
    "avoir vu le document, et dont la réponse se trouve ENTIÈREMENT dans ce "
    "document. La question doit être AUTO-SUFFISANTE : elle identifie "
    "l'événement par ses caractéristiques (site/centrale, date, réacteur, "
    "équipement ou système concerné) et n'utilise JAMAIS « cet événement », "
    "« cette anomalie », « ce document » ou toute autre référence indéfinie. "
    'Réponds UNIQUEMENT avec un JSON valide : {{"question": "..."}}'
)

STRICT_RETRY_SUFFIX = (
    "\nATTENTION : la question précédente était trop vague (aucun élément "
    "identifiant l'événement). Recommence en citant explicitement au moins un "
    "élément du document : nom de la centrale, date, réacteur, équipement, "
    "référence INSSN..."
)

TOPIC_USER_PROMPT_TMPL = (
    "Voici {n} documents ASNR qui portent tous sur le même sujet "
    "« {keyword} » :\n{titles}\n\n"
    "Rédige UNE question en français, naturelle, qu'un utilisateur pourrait "
    "poser SANS avoir vu ces documents, et dont la réponse couvre ces {n} "
    "documents (ex. : lister ou résumer les événements / avis liés à "
    "« {keyword} »). La question DOIT mentionner explicitement « {keyword} ». "
    'Réponds UNIQUEMENT avec un JSON valide : {{"question": "..."}}'
)

STOPWORDS = DEFAULT_STOPWORDS
GENERIC_TOKENS = NUCLEAR_GENERIC

_YEAR_RE = re.compile(r"\d{4}")


def eligible_documents(
    docs: Sequence[AsnrDocument],
    *,
    cutoff: date,
    min_freshness: date | None = None,
    min_chars: int = 400,
) -> list[AsnrDocument]:
    """Docs eligible for question generation: ``max_freshness`` inside the
    [min_freshness, cutoff] window (anti-leakage) and body long enough.

    Pass ``min_freshness`` after the dev cutoff to build the sealed holdout
    from documents never seen during development."""
    return [
        d
        for d in docs
        if d.max_freshness <= cutoff
        and (min_freshness is None or d.max_freshness >= min_freshness)
        and len(d.body) >= min_chars
    ]


def _tokens(s: str, *, min_len: int = 4) -> set[str]:
    return tokens(s, min_len=min_len, stopwords=STOPWORDS)


def extract_question(text: str) -> str | None:
    """Pull the {"question": "..."} JSON object out of a chat answer."""
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    question = data.get("question")
    if isinstance(question, str) and question.strip():
        return question.strip()
    return None


def anchor_tokens(doc: AsnrDocument) -> set[str]:
    """Content tokens that identify the document: title + structured fields."""
    parts = [doc.title, doc.published.isoformat()]
    for attr in (
        "site",
        "site_detail",
        "reactor",
        "outage_kind",
        "reference",
        "division",
        "theme",
    ):
        value = getattr(doc, attr, None)
        if isinstance(value, str):
            parts.append(value)
    tokens: set[str] = set()
    for part in parts:
        tokens |= _tokens(part)
    return tokens


def has_anchor(question: str, doc: AsnrDocument) -> bool:
    """True if the question identifies the document (non-generic token overlap
    with its title/structured fields, or a shared 4-digit year)."""
    overlap = _tokens(question) & anchor_tokens(doc)
    if overlap - GENERIC_TOKENS:
        return True
    body_head = getattr(doc, "body", "")[:2000]
    doc_text = f"{doc.title} {doc.published.isoformat()} {body_head}"
    return bool(set(_YEAR_RE.findall(question)) & set(_YEAR_RE.findall(doc_text)))


def build_messages(
    doc: AsnrDocument, body_chars: int = 3000, strict: bool = False
) -> list[dict[str, str]]:
    """Chat messages asking for one self-contained question about the doc.

    ``strict=True`` appends the retry suffix after a first vague answer.
    """
    site = getattr(doc, "site", None) or "-"
    user = USER_PROMPT_TMPL.format(
        title=doc.title,
        site=site,
        published=doc.published,
        body=doc.body[:body_chars],
    )
    if strict:
        user += STRICT_RETRY_SUFFIX
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def cluster_docs_by_keyword(
    docs: Sequence[AsnrDocument],
    *,
    min_df: int = 2,
    max_df: int = 8,
    min_len: int = 6,
) -> dict[str, list[AsnrDocument]]:
    """Group docs by a salient token (title + theme) shared by min_df..max_df docs.

    Used to build multi-document (thematic) eval questions: the keyword is
    the topic anchor, and the cluster members are the gold doc_ids. Tokens
    must be >= min_len (6 filters out short verbs/noise like "resumer"),
    minus stopwords/generic nuclear vocabulary, so clusters stay tight and
    interpretable.
    """
    df: Counter[str] = Counter()
    doc_keywords: list[set[str]] = []
    for doc in docs:
        theme = getattr(doc, "theme", None) or ""
        keywords = _tokens(f"{doc.title} {theme}", min_len=min_len) - GENERIC_TOKENS
        doc_keywords.append(keywords)
        for kw in keywords:
            df[kw] += 1
    return {
        kw: [doc for doc, kws in zip(docs, doc_keywords, strict=True) if kw in kws]
        for kw, count in df.items()
        if min_df <= count <= max_df
    }


def has_topic_anchor(question: str, keyword: str) -> bool:
    """True if the question mentions the topic keyword, stem-tolerant
    ("pompes" matches keyword "pompe"): a token matches if either is a
    prefix of the other."""
    kw = fold(keyword)
    return any(t.startswith(kw) or kw.startswith(t) for t in _tokens(question))


def build_topic_messages(
    keyword: str, docs: Sequence[AsnrDocument], strict: bool = False
) -> list[dict[str, str]]:
    """Chat messages asking for one multi-doc question about a topic cluster."""
    titles = "\n".join(f"- {d.title} ({d.published})" for d in docs)
    user = TOPIC_USER_PROMPT_TMPL.format(n=len(docs), keyword=keyword, titles=titles)
    if strict:
        user += STRICT_RETRY_SUFFIX
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


ENUM_USER_PROMPT_TMPL = (
    "Voici {n} documents ASNR qui correspondent EXACTEMENT aux critères suivants :\n"
    "CRITÈRES : {criteria}\n"
    "DOCUMENTS :\n{titles}\n\n"
    "Rédige UNE question d'ÉNUMÉRATION en français, naturelle, qu'un utilisateur "
    "pourrait poser SANS avoir vu ces documents, et dont la réponse est la LISTE "
    "de ces {n} documents (ex. : « Quels incidents INES de niveau 2 en 2023 ? », "
    "« Tous les avis publiés en 2019 sur la centrale de Gravelines »). La question "
    "DOIT mentionner explicitement chaque critère (année, site, niveau INES, type "
    "de document) et ne rien ajouter d'autre. "
    'Réponds UNIQUEMENT avec un JSON valide : {{"question": "..."}}'
)

ENUM_RETRY_SUFFIX = (
    "\nATTENTION : la question précédente ne correspond pas exactement aux "
    "critères donnés (critère manquant ou ajouté). Recommence en citant "
    "explicitement chacun des critères : {criteria}."
)


SOURCE_LABELS = {
    "asnr-incident-notice": "avis d'incident INB (installation nucléaire de base)",
    "asnr-medical-incident-notice": "avis d'incident du domaine médical",
    "asnr-patient-radiotherapy-incident-notice": (
        "avis d'incident affectant un patient en radiothérapie"
    ),
    "asnr-industrial-incident-notice": "avis d'incident industriel (hors INB)",
    "asnr-reactor-outage-notice": "avis d'information sur un arrêt de réacteur",
    "asnr-inspection-letter": "lettre de suite d'inspection INB",
}


def describe_enum_criteria(
    *, source: str, year: int, ines_level: int | None, site: str | None
) -> str:
    """Human-readable criteria string for the enumeration prompt (natural
    French labels, not internal source names)."""
    parts = [
        f"type de document : {SOURCE_LABELS.get(source, source)}",
        f"année de publication : {year}",
    ]
    if site:
        parts.append(f"site / installation : {site}")
    if ines_level is not None:
        parts.append(f"niveau INES : {ines_level}")
    return " ; ".join(parts)


def build_enum_messages(
    criteria: str, docs: Sequence[AsnrDocument], strict: bool = False
) -> list[dict[str, str]]:
    """Chat messages asking for one enumeration question over a metadata-filtered
    document set. The question is verified DETERMINISTICALLY afterwards (the
    parsed filters must reproduce exactly the gold set), so a mismatch is retried
    strict once, then skipped."""
    titles = "\n".join(f"- {d.title} ({d.published})" for d in docs)
    user = ENUM_USER_PROMPT_TMPL.format(n=len(docs), criteria=criteria, titles=titles)
    if strict:
        user += ENUM_RETRY_SUFFIX.format(criteria=criteria)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
