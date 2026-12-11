"""Fully offline end-to-end demo over a tiny synthetic ASNR corpus.

``just demo`` runs the REAL pipeline on the committed mini-corpus in
``examples/demo/`` — raw cache -> ingest (HTML + PDF parsers) -> chunk ->
embeddings -> NumpyStore -> hybrid RRF search -> cited chat -> retrieval and
chat eval — with no network and no API key:

- the raw store is rebuilt from ``examples/demo/urls.tsv`` into the exact
  HttpClient disk-cache layout (``cache/<sha256>.gz`` + ``.json`` sidecar),
  so ``ingest_cache`` consumes it unchanged;
- embeddings come from ``HashEmbedder`` (deterministic token hashing, 1024-d —
  drop-in with mistral-embed);
- the chat is ``DemoChat``, a deterministic extractive answerer that cites the
  excerpts sharing content tokens with the question (and abstains when none do).

Everything lands under the output dir (default ``data/demo/``, gitignored):
raw/, interim/, processed/ (chunks.jsonl + embeddings-<backend>.npy).
"""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from orphee.data.chunk import (
    DEFAULT_MAX_CHARS,
    DEFAULT_OVERLAP_CHARS,
    ChunkReport,
    chunk_corpus,
    chunk_embed_text,
    load_chunks,
)
from orphee.data.ingest import IngestReport, ingest_cache
from orphee.data.sources import SOURCES
from orphee.demo.synthpdf import pdf_from_lines
from orphee.embed.client import Embedder
from orphee.embed.local import HashEmbedder
from orphee.evaluate.chat_eval import ChatReport, evaluate_chat
from orphee.evaluate.retrieval import (
    EvalQuestion,
    RetrievalReport,
    evaluate_retrieval,
    load_questions,
)
from orphee.net.http import cache_key
from orphee.pipeline.chat import ChatCompleter, answer, retrieve_context
from orphee.pipeline.textutil import DEFAULT_STOPWORDS, NUCLEAR_GENERIC, tokens
from orphee.router import Intent, known_sites, route_query
from orphee.store.base import VectorStore
from orphee.store.hybrid import HybridSearcher
from orphee.store.numpy_store import NumpyStore

DEMO_ROOT = Path(__file__).resolve().parents[3] / "examples" / "demo"
DEMO_URLS_TSV = DEMO_ROOT / "urls.tsv"
DEMO_QUESTIONS = DEMO_ROOT / "questions.jsonl"
# Enumeration query routed by the intent router to the structured path: the
# mini-corpus holds exactly one INES-2 incident published in 2024 (RRA
# Dampierre), so the structured path must return exactly that document.
ROUTER_DEMO_QUERY = "Quels incidents INES de niveau 2 en 2024 ?"
# Fixed timestamp so the rebuilt raw cache is byte-identical across runs.
DEMO_FETCHED_AT = "2026-01-01T00:00:00+00:00"


def read_urls_tsv(path: Path | str = DEMO_URLS_TSV) -> list[tuple[str, str, str, str]]:
    """Parse urls.tsv into (source, url, file, kind) rows ('#' = comment)."""
    rows: list[tuple[str, str, str, str]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 4:
            raise ValueError(f"{path}: expected 4 tab-separated columns: {line!r}")
        rows.append((parts[0], parts[1], parts[2], parts[3]))
    return rows


def build_raw_cache(
    demo_root: Path | str = DEMO_ROOT, raw_root: Path | str = "data/demo/raw"
) -> dict[str, int]:
    """Materialize examples/demo into per-source HttpClient disk caches.

    Returns {source: n_documents}. Layout per source: urls.txt, manifest.jsonl
    and cache/<sha256(url)>.gz + .json — exactly what `just scrape` writes, so
    ingest_cache reads it unchanged. kind=pdf files are text line lists
    rendered to a one-page PDF on the fly.
    """
    demo_root = Path(demo_root)
    raw_root = Path(raw_root)
    rows = read_urls_tsv(demo_root / "urls.tsv")
    counts: dict[str, int] = {}
    urls_by_source: dict[str, list[str]] = {}
    manifests: dict[str, list[str]] = {}
    for source, url, rel_file, kind in rows:
        if source not in SOURCES:
            raise ValueError(f"unknown demo source: {source!r}")
        body = (demo_root / rel_file).read_bytes()
        if kind == "pdf":
            body = pdf_from_lines(body.decode("utf-8").splitlines())
            content_type = "application/pdf"
        elif kind == "html":
            content_type = "text/html; charset=utf-8"
        else:
            raise ValueError(f"unknown kind: {kind!r}")
        cache_dir = raw_root / source / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = cache_key(url)
        (cache_dir / f"{key}.gz").write_bytes(gzip.compress(body))
        (cache_dir / f"{key}.json").write_text(
            json.dumps(
                {
                    "url": url,
                    "status": 200,
                    "content_type": content_type,
                    "fetched_at": DEMO_FETCHED_AT,
                    "bytes": len(body),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        urls_by_source.setdefault(source, []).append(url)
        manifests.setdefault(source, []).append(
            json.dumps(
                {
                    "url": url,
                    "key": key,
                    "status": "ok",
                    "bytes": len(body),
                    "fetched_at": DEMO_FETCHED_AT,
                },
                ensure_ascii=False,
            )
        )
        counts[source] = counts.get(source, 0) + 1
    for source, urls in urls_by_source.items():
        src_dir = raw_root / source
        (src_dir / "urls.txt").write_text("\n".join(urls) + "\n", encoding="utf-8")
        (src_dir / "manifest.jsonl").write_text(
            "\n".join(manifests[source]) + "\n", encoding="utf-8"
        )
    return counts


_EXCERPT_RE = re.compile(r"^\[(\d+)\] (.+?) — (\S+)\n(.*)", re.S)


def parse_excerpts(context: str) -> list[tuple[int, str, str, str]]:
    """Parse the numbered excerpts of build_context: [(n, title, url, text)]."""
    out: list[tuple[int, str, str, str]] = []
    for block in re.split(r"\n\n(?=\[\d+\] )", context.strip()):
        m = _EXCERPT_RE.match(block)
        if m:
            out.append((int(m.group(1)), m.group(2), m.group(3), m.group(4)))
    return out


class DemoChat:
    """Deterministic extractive chat for the offline demo (no LLM).

    Cites the excerpts that share content tokens with the question (same
    tokenization as the hybrid lexical score); answers with the fixed
    abstention sentence when no excerpt matches, so ``is_abstention`` and the
    negative-question eval behave like with a real model.
    """

    model = "demo-template"

    def __init__(
        self, max_excerpts: int = 3, max_chars: int = 240, min_score: int = 2
    ) -> None:
        self.max_excerpts = max_excerpts
        self.max_chars = max_chars
        # Score threshold: long tokens (>=8 chars, e.g. a site name like
        # "dampierre") count double, short ones count single — one shared short
        # word ("prevue" in "météo prévue" vs "durée prévue") must not trigger
        # an answer, but one shared proper noun must.
        self.min_score = min_score

    def complete(
        self,
        messages: list[dict[str, str]],
        model: str = "demo-template",
        temperature: float = 0.0,
    ) -> str:
        user = messages[-1]["content"]
        context, _, question = user.rpartition("Question:")
        q = {
            t
            for t in tokens(question, min_len=4, stopwords=DEFAULT_STOPWORDS)
            - NUCLEAR_GENERIC
            if t.isalpha()
        }
        scored: list[tuple[int, int, str, str]] = []
        for n, title, _url, text in parse_excerpts(context):
            ex = {
                t
                for t in tokens(
                    f"{title} {text}", min_len=4, stopwords=DEFAULT_STOPWORDS
                )
                - NUCLEAR_GENERIC
                if t.isalpha()
            }
            score = sum(2 if len(t) >= 8 else 1 for t in q & ex)
            if score >= self.min_score:
                scored.append((score, n, title, text))
        if not scored:
            return "Pas trouvé dans les documents fournis."
        scored.sort(key=lambda item: (-item[0], item[1]))
        chosen = scored[: self.max_excerpts]
        lines = []
        for _score, n, title, text in chosen:
            first = text.strip().splitlines()[0] if text.strip() else ""
            if len(first) > self.max_chars:
                first = first[: self.max_chars - 1] + "…"
            lines.append(f"- [{n}] « {title} » : {first}")
        cites = " et ".join(f"[{n}]" for _o, n, _t, _x in chosen)
        return f"D'après {cites} :\n" + "\n".join(lines)


@dataclass
class DemoResult:
    """Everything run_demo produced (also what the tests assert on)."""

    out_dir: Path
    raw_counts: dict[str, int]
    ingests: dict[str, IngestReport]
    chunk_report: ChunkReport
    store: VectorStore
    retrieval: RetrievalReport
    chat: ChatReport
    qa: list[tuple[str, str, float]] = field(default_factory=list)
    # (query, intent, n_hits, doc_ids) of the routed demo query
    routed: tuple[str, str, int, list[str]] = ("", "", 0, [])


def run_demo(
    out_dir: Path | str = "data/demo",
    *,
    questions_path: Path | str | None = None,
    k: int = 5,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
    embedder: Embedder | None = None,
    chat: ChatCompleter | None = None,
    demo_root: Path | str = DEMO_ROOT,
) -> DemoResult:
    """Run the full pipeline offline on the examples/demo mini-corpus."""
    out_dir = Path(out_dir)
    raw_root = out_dir / "raw"
    raw_counts = build_raw_cache(demo_root, raw_root)

    interim_dir = out_dir / "interim"
    interim_dir.mkdir(parents=True, exist_ok=True)
    ingests: dict[str, IngestReport] = {}
    for source in raw_counts:
        spec = SOURCES[source]
        report = ingest_cache(
            raw_root / source,
            interim_dir / f"{source}.jsonl",
            url_prefix=spec.base + spec.notice_path_prefix,
            source=source,
        )
        ingests[source] = report

    processed = out_dir / "processed"
    chunk_report = chunk_corpus(
        sorted(interim_dir.glob("*.jsonl")),
        processed / "chunks.jsonl",
        max_chars,
        overlap_chars,
    )

    chunks = load_chunks(processed / "chunks.jsonl")
    embedder = embedder or HashEmbedder()
    matrix = embedder.embed([chunk_embed_text(c) for c in chunks])
    store = NumpyStore(chunks, matrix)
    embeddings_path = processed / f"embeddings-{embedder.name}.npy"
    store.save(processed / "chunks.jsonl", embeddings_path)
    (processed / f"{embeddings_path.stem}.meta.json").write_text(
        json.dumps(
            {
                "backend": embedder.name,
                "model": embedder.model,
                "dim": embedder.dim,
                "n_chunks": int(matrix.shape[0]),
            },
            indent=1,
        ),
        encoding="utf-8",
    )

    searcher = HybridSearcher(store)
    questions: list[EvalQuestion] = load_questions(
        questions_path or Path(demo_root) / "questions.jsonl"
    )
    retrieval = evaluate_retrieval(store, embedder, questions, k=k)
    chat = chat or DemoChat()
    chat_report = evaluate_chat(
        store, embedder, searcher, questions, chat=chat, k=k, min_cosine=0.0
    )

    qa: list[tuple[str, str, float]] = []
    for q in questions:
        hits, top_cosine = retrieve_context(store, embedder, searcher, q.question, k)
        text = answer(q.question, hits, chat, min_cosine=0.0, top_cosine=top_cosine)
        qa.append((q.question, text, top_cosine))

    # intent-router demo: an enumeration query must take the structured path
    sites = known_sites(c.site for c in store.iter_chunks())
    routed_q, routed_hits = route_query(
        ROUTER_DEMO_QUERY, store, sites=sites, k=k, max_freshness=None
    )
    routed = (
        ROUTER_DEMO_QUERY,
        routed_q.intent.value,
        len(routed_hits) if routed_hits is not None else 0,
        [h.chunk.doc_id for h in routed_hits] if routed_hits is not None else [],
    )
    assert routed_q.intent is Intent.STRUCTURED, ROUTER_DEMO_QUERY

    return DemoResult(
        out_dir=out_dir,
        raw_counts=raw_counts,
        ingests=ingests,
        chunk_report=chunk_report,
        store=store,
        retrieval=retrieval,
        chat=chat_report,
        qa=qa,
        routed=routed,
    )
