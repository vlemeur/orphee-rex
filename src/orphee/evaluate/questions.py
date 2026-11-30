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
import unicodedata
from collections import Counter
from collections.abc import Sequence

from orphee.data.models import AsnrDocument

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

# French stopwords (accent-folded); tokens shorter than 4 chars are dropped
# anyway by _tokens, so this only needs the 4+ char ones.
STOPWORDS = frozenset(
    [
        "alors",
        "ainsi",
        "apres",
        "avec",
        "avant",
        "cette",
        "ceci",
        "cela",
        "dont",
        "depuis",
        "entre",
        "mais",
        "parmi",
        "pendant",
        "pour",
        "quel",
        "quelle",
        "quelles",
        "quels",
        "leur",
        "leurs",
        "notre",
        "tout",
        "tous",
        "toute",
        "toutes",
        "votre",
        "vos",
    ]
)

# Generic nuclear-vocabulary tokens: overlapping on one of these alone does
# NOT prove the question identifies THIS document (every doc says "réacteur",
# "centrale", "INES"...). has_anchor requires a non-generic anchor or a year.
GENERIC_TOKENS = frozenset(
    [
        "reacteur",
        "reacteurs",
        "centrale",
        "nucleaire",
        "nucleaires",
        "incident",
        "incidents",
        "evenement",
        "evenements",
        "anomalie",
        "anomalies",
        "niveau",
        "echelle",
        "ines",
        "asnr",
        "inspection",
        "lettre",
        "suite",
        "arret",
        "arrets",
        "significatif",
        "significative",
        "surete",
        "declaration",
        "declare",
        "document",
        "documents",
        "avis",
        "publie",
        "publication",
        "evenementielle",
    ]
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_YEAR_RE = re.compile(r"\d{4}")


def _fold(s: str) -> str:
    """Lowercase + strip diacritics (NFKD), e.g. 'Événement' -> 'evenement'."""
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(c for c in nfkd if not unicodedata.combining(c)).lower()


def _tokens(s: str) -> set[str]:
    """Content tokens: folded, alphanumeric, len >= 4, minus stopwords."""
    return {
        t for t in _TOKEN_RE.findall(_fold(s)) if len(t) >= 4 and t not in STOPWORDS
    }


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
    min_len: int = 5,
) -> dict[str, list[AsnrDocument]]:
    """Group docs by a salient TITLE token shared by min_df..max_df docs.

    Used to build multi-document (thematic) eval questions: the keyword is
    the topic anchor, and the cluster members are the gold doc_ids. Only
    title tokens are used (len >= min_len, minus stopwords/generic) so
    clusters stay tight and interpretable.
    """
    df: Counter[str] = Counter()
    doc_keywords: list[set[str]] = []
    for doc in docs:
        keywords = {t for t in _tokens(doc.title) if len(t) >= min_len} - GENERIC_TOKENS
        doc_keywords.append(keywords)
        for kw in keywords:
            df[kw] += 1
    return {
        kw: [doc for doc, kws in zip(docs, doc_keywords, strict=True) if kw in kws]
        for kw, count in df.items()
        if min_df <= count <= max_df
    }


def has_topic_anchor(question: str, keyword: str) -> bool:
    """True if the thematic question explicitly mentions the topic keyword."""
    return _fold(keyword) in _tokens(question)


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
