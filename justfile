set default-list := true

# Synchronize runtime and development dependencies from the lockfile
sync:
    uv sync --locked

# Install the development environment and Git hooks
setup: sync
    uv run --locked prek install

# Check code style and formatting without changing files
lint:
    uv run --locked ruff check .
    uv run --locked ruff format --check .

# Apply code style and formatting fixes
format:
    uv run --locked ruff check . --fix
    uv run --locked ruff format .

# Check types
type-check:
    uv run --locked ty check

# Run the test suite (local, no network)
test:
    uv run --locked pytest

# Test suite with a coverage report (terminal + htmlcov/ + coverage.xml)
test-cov:
    uv run --locked pytest --cov --cov-report=term-missing --cov-report=html:htmlcov --cov-report=xml:coverage.xml

# Run all Git hooks — the single lint gate, never ruff directly
check:
    uv run --locked prek run --all-files

# Run every quality check
all:
    just lint
    just type-check
    just test
    just check

# Scrape public ASNR sources into the local raw cache (network, rate-limited,
# resumable via cache + manifest). Sources: incident_notices (INB, done),
# reactor_outages, medical/patient/industrial_incidents (HTML),
# inspection_letters_inb (PDFs via paginated listing).
# default: ALL sources (resumable per source). e.g. just scrape --limit 50
# (smoke, per source)  ·  just scrape --source <name>  (one source only)
# full history takes hours at the robots.txt Crawl-delay — run in background
scrape *args:
    uv run --locked python scripts/scrape.py {{args}}

# Parse the raw HTML/PDF cache into JSONL records (offline: reads data/raw only).
# default: ALL sources. e.g. just ingest --limit 50   ·   just ingest --source <name>
ingest *args:
    uv run --locked python scripts/ingest.py {{args}}

# Regenerate the architecture diagram (docs/architecture.svg, stdlib only, offline)
diagram:
    uv run --locked python scripts/make_diagram.py

# Fully offline end-to-end demo on the committed mini-corpus (examples/demo/):
# raw cache -> ingest -> chunk -> embeddings -> store -> hybrid retrieve ->
# cited chat -> mini eval. No network, no API key — runs on a fresh clone.
# Backends are deterministic (hash embedder + template chat).
# e.g. just demo   ·   just demo --k 5 --out-dir data/demo
demo *args:
    uv run --locked python scripts/demo.py {{args}}

# Copy the aggregated eval reports into reports/ (committed, so the README
# numbers are verifiable from a clone). The sealed holdout questions
# (results/eval/holdout.jsonl) and the question set are NEVER copied.
publish-reports:
    mkdir -p reports
    cp results/eval/retrieval.json results/eval/hybrid.json results/eval/rerank.json \
       results/eval/chat.json results/eval/chat-medium.json \
       results/eval/holdout-retrieval.json results/eval/holdout-chat.json reports/
    # optional: present only after `just eval-judge` has run
    -cp results/eval/chat-judge.json reports/ 2>/dev/null || true

# Chunk the interim JSONL into embeddable chunks (offline: boilerplate cleaned).
# Sized in chars: 2000 chars ≈ 500 tokens.
# e.g. just chunk --max-chars 1200 --overlap-chars 240
chunk *args:
    uv run --locked python scripts/chunk.py {{args}}

# Embed chunks with mistral-embed (La Plateforme API). Each chunk is embedded
# via chunk_embed_text (contextual citation header prepended — the one embed
# text). Every API batch is cached by payload hash, so re-runs only call the
# API for new chunks.
# e.g. just embed --limit 200   ·   just embed   (full corpus, paid once)
embed *args:
    uv run --locked python scripts/embed.py {{args}}

# Build/refresh the embedded Qdrant store from chunks + embeddings (local
# mode: no server, offline). The numpy backend needs no build step — it reads
# chunks.jsonl + .npy directly.
# e.g. just store-build --limit 5000   ·   just store-build
store-build *args:
    uv run --locked python scripts/build_store.py {{args}}

# Semantic retrieval: embed the query (cached mistral-embed) and top-k search.
# The query is a DEDICATED first parameter: just re-joins {{args}} with plain
# spaces, so a multi-word query must go through {{quote(query)}} to survive
# shell word-splitting. Flags (no spaces in their values) stay in {{args}}.
# e.g. just retrieve "incident sur le système EDE en 2021" --k 5
#      just retrieve "..." --backend qdrant --max-freshness 2024-12-31 \
#          --source asnr-incident-notice --json
retrieve query *args:
    uv run --locked python scripts/retrieve.py {{quote(query)}} {{args}}

# Cited RAG chat: hybrid retrieve (+rerank) top-k -> mistral-small-latest (cached)
# -> answer with [n] citations; abstains if best cosine < --min-cosine
# e.g. just chat "Quels incidents INES de niveau 2 en 2023 ?" --k 8
chat query *args:
    uv run --locked python scripts/chat.py {{quote(query)}} {{args}}

# One-shot Qdrant dashboard: start a pinned Qdrant server container (dedicated
# storage volume data/store/qdrant-server, image version matched to the
# qdrant-client in uv.lock), wait for /readyz, build the store INTO the server,
# then open the Web UI. Re-runnable: upserts are idempotent (uuid5 point ids),
# so `just ui` again just refreshes points; new chunks get added.
# e.g. just ui              ·   just ui --limit 2000   (smoke, faster)
ui *args:
    #!/usr/bin/env bash
    set -euo pipefail
    container=orphee-qdrant
    image=qdrant/qdrant:v1.20.0
    storage="$(pwd)/data/store/qdrant-server"
    if ! docker inspect "$container" >/dev/null 2>&1; then
        mkdir -p "$storage"
        docker run -d --name "$container" -p 6333:6333 -p 6334:6334 \
            -v "$storage:/qdrant/storage" "$image"
    fi
    for _ in $(seq 1 30); do
        curl -sf http://localhost:6333/readyz >/dev/null && break
        sleep 1
    done
    uv run --locked python scripts/build_store.py --url http://localhost:6333 {{args}}
    open http://localhost:6333/dashboard

# Stop and remove the dashboard container (the storage volume stays on disk,
# so `just ui` again is instant)
ui-down:
    docker rm -f orphee-qdrant || true

# Build the eval question set from interim docs (Mistral chat API, disk-cached,
# re-runs are free). --n single-doc factoid questions + --topics multi-doc topic
# questions (clustered by title keyword) + --enum enumeration questions built
# from document metadata (gold = the exact filtered set, verified against the
# router's parsed filters). Only docs with max_freshness <= --cutoff.
# e.g. just make-questions --n 40 --topics 20 --cutoff 2024-12-31
#      just make-questions --enum 12 --cutoff 2024-12-31 --out results/eval/enum-questions.jsonl
make-questions *args:
    uv run --locked python scripts/make_questions.py {{args}}

# Retrieval eval: recall@k + MRR over results/eval/questions.jsonl, with the
# anti-leakage cutoff applied at search time. --hybrid adds a lexical re-rank of
# the vector top-N (title+text). Report -> results/eval/retrieval.json
# e.g. just eval-retrieval --k 20 --cutoff 2024-12-31 --hybrid --rerank
eval-retrieval *args:
    uv run --locked python scripts/eval_retrieval.py {{args}}

# Paired comparison of two eval reports: mean diff (B-A) + bootstrap 95% CI
# e.g. just eval-compare results/eval/baseline.json results/eval/rerank.json
eval-compare a b:
    uv run --locked python scripts/compare_reports.py {{a}} {{b}}

# Router eval (DEV only): the enumeration question set through both retrieval
# paths (structured metadata filters vs semantic hybrid chain), same k + cutoff,
# set recall@k / precision@k / MRR + paired delta with bootstrap 95% CI.
# Reports -> results/eval/router-semantic.json + router-structured.json.
# The sealed 2025-2026 holdout is NOT re-scored.
# e.g. just eval-router --k 20 --cutoff 2024-12-31
eval-router *args:
    uv run --locked python scripts/eval_router.py {{args}}

# Chat eval: cited RAG pipeline over the questions (API cached) -> citations +
# abstention scores. Report -> results/eval/chat.json
# e.g. just eval-chat --k 8 --cutoff 2024-12-31 --limit 50
eval-chat *args:
    uv run --locked python scripts/eval_chat.py {{args}}

# LLM-as-judge faithfulness eval: re-runs the (disk-cached) chat pipeline, then
# a judge LLM scores each answer's groundedness against the cited excerpts
# (one cached judge call per answer). Report -> results/eval/chat-judge.json
# e.g. just eval-judge --k 8 --cutoff 2024-12-31 --limit 50
eval-judge *args:
    uv run --locked python scripts/eval_judge.py {{args}}
