"""Offline tests for the deterministic HashEmbedder (no network, no key)."""

import numpy as np
import pytest

from orphee.embed.client import MISTRAL_EMBED_DIM
from orphee.embed.local import HashEmbedder


def test_dim_matches_mistral_embed_drop_in() -> None:
    emb = HashEmbedder()
    assert emb.dim == MISTRAL_EMBED_DIM == 1024
    assert emb.name == "hash"
    mat = emb.embed(["un texte"])
    assert mat.shape == (1, MISTRAL_EMBED_DIM)
    assert mat.dtype == np.float32


def test_deterministic_across_calls() -> None:
    emb = HashEmbedder()
    a = emb.embed(["système EDE réacteur Gravelines", "lettre INSSN-CAE-2025-0257"])
    b = emb.embed(["système EDE réacteur Gravelines", "lettre INSSN-CAE-2025-0257"])
    np.testing.assert_array_equal(a, b)


def test_unit_norm_and_similarity_structure() -> None:
    emb = HashEmbedder()
    texts = [
        "indisponibilité du système EDE du réacteur 2 de Gravelines",
        "indisponibilité du système EDE du réacteur 2 de Gravelines en mars",
        "arrêt pour visite partielle du réacteur 1 de Gravelines",
        "lettre de suite INSSN-CAE-2025-0257 inspection Dampierre",
    ]
    mat = emb.embed(texts)
    norms = np.linalg.norm(mat, axis=1)
    np.testing.assert_allclose(norms, 1.0, rtol=1e-5)
    cos = mat @ mat.T
    # near-duplicate texts share most content tokens -> high cosine
    assert cos[0, 1] > 0.5
    # texts sharing generic vocabulary ("réacteur", "Gravelines") -> positive
    assert cos[0, 2] > 0.2
    # no shared content token -> cosine ~0 (no hash collision here)
    assert cos[0, 3] == np.float32(0.0)
    # identical text -> cosine 1
    assert cos[0, 0] == pytest.approx(1.0)


def test_empty_text_gives_zero_vector() -> None:
    emb = HashEmbedder()
    mat = emb.embed(["", "   "])
    assert mat.shape == (2, emb.dim)
    np.testing.assert_array_equal(mat, np.zeros((2, emb.dim), dtype=np.float32))
