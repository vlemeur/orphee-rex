"""Offline end-to-end test of the demo pipeline on examples/demo (tmp_path).

Raw cache -> ingest (HTML + PDF) -> chunk -> HashEmbedder -> NumpyStore ->
hybrid RRF -> DemoChat -> retrieval + chat eval. No network, no API key.
"""

from datetime import date
from pathlib import Path

from orphee.data.models import Chunk
from orphee.demo.core import DEMO_ROOT, DemoChat, build_raw_cache, run_demo
from orphee.pipeline.chat import (
    build_context,
    build_messages,
    is_abstention,
    parse_citations,
)
from orphee.store.base import ScoredChunk


def test_build_raw_cache_layout(tmp_path: Path) -> None:
    counts = build_raw_cache(DEMO_ROOT, tmp_path / "raw")
    assert counts == {
        "incident_notices": 2,
        "reactor_outages": 1,
        "inspection_letters_inb": 1,
    }
    for source in counts:
        src_dir = tmp_path / "raw" / source
        assert (src_dir / "urls.txt").is_file()
        assert (src_dir / "manifest.jsonl").is_file()
        assert list((src_dir / "cache").glob("*.gz"))
        assert list((src_dir / "cache").glob("*.json"))


def test_run_demo_end_to_end(tmp_path: Path) -> None:
    result = run_demo(tmp_path / "demo", k=5)

    # ingest parsed every demo document (HTML notices, outage, PDF letter)
    assert all(r.parsed == r.total and r.total > 0 for r in result.ingests.values())
    assert sum(r.parsed for r in result.ingests.values()) == 4
    # the PDF letter went through the real PDF parser
    letter = [
        line
        for line in (tmp_path / "demo/interim/inspection_letters_inb.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(letter) == 1
    assert "INSSN-CAE-2025-0257" in letter[0]

    # chunking + store artifacts on disk
    assert result.chunk_report.chunks >= 4
    assert result.store.count() == result.chunk_report.chunks
    assert (tmp_path / "demo/processed/chunks.jsonl").is_file()
    assert (tmp_path / "demo/processed/embeddings-hash.npy").is_file()

    # retrieval eval on the demo questions: every gold doc is retrieved
    assert result.retrieval.n_questions == 4
    assert result.retrieval.mean_recall_at_k == 1.0
    assert result.retrieval.mean_mrr == 1.0

    # chat eval: answers carry citations, gold docs get cited, negatives abstain
    assert result.chat.mean_gold_cited == 1.0
    assert result.chat.mean_abstained == 1.0

    # the interactive Q&A answers are cited and non-abstaining
    assert len(result.qa) == 4
    for question, text, top_cosine in result.qa:
        assert not is_abstention(text)
        assert parse_citations(text), question
        assert top_cosine > 0.0

    # the intent router sends the enumeration demo query to the structured path,
    # which returns exactly the one INES-2 incident of 2024 in the mini-corpus
    query, intent, n_hits, doc_ids = result.routed
    assert intent == "structured"
    assert query == "Quels incidents INES de niveau 2 en 2024 ?"
    assert n_hits == 1
    assert doc_ids == ["evenement-niveau-2-systeme-rra-dampierre-2024"]


def test_demo_chat_abstains_off_corpus() -> None:
    chunk = Chunk(
        chunk_id="x#0",
        doc_id="x",
        source="asnr-incident-notice",
        url="https://example.test/x",
        title="Événement EDE Gravelines",
        published=date(2023, 3, 15),
        max_freshness=date(2023, 9, 3),
        chunk_index=0,
        n_chunks=1,
        text="Indisponibilité du système EDE du réacteur 2 de Gravelines.",
        n_chars=60,
    )
    hits = [ScoredChunk(chunk, 0.9)]
    chat = DemoChat()
    in_domain = chat.complete(
        build_messages("système EDE de Gravelines", build_context(hits))
    )
    assert parse_citations(in_domain) == [1]
    off = chat.complete(
        build_messages("recette de la tarte Tatin", build_context(hits))
    )
    assert is_abstention(off)
