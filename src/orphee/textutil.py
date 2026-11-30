"""Shared text normalization: accent folding + content tokenization."""

from __future__ import annotations

import re
import unicodedata

TOKEN_RE = re.compile(r"[a-z0-9]+")


def fold(s: str) -> str:
    """Lowercase + strip diacritics (NFKD), e.g. 'Événement' -> 'evenement'."""
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(c for c in nfkd if not unicodedata.combining(c)).lower()


def tokens(
    s: str, *, min_len: int = 4, stopwords: frozenset[str] = frozenset()
) -> set[str]:
    """Content tokens: folded, alphanumeric, len >= min_len, minus stopwords."""
    return {
        t for t in TOKEN_RE.findall(fold(s)) if len(t) >= min_len and t not in stopwords
    }


# French stopwords (accent-folded); tokens shorter than 4 chars are dropped
# anyway by tokens(), so this only needs the 4+ char ones.
DEFAULT_STOPWORDS = frozenset(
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

# Generic nuclear vocabulary: overlapping on one of these alone does NOT
# identify a specific document (every ASNR doc says "réacteur", "INES"...).
NUCLEAR_GENERIC = frozenset(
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
