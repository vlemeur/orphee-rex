# orphee-rex

[![CI](https://github.com/vlemeur/orphee-rex/actions/workflows/ci.yml/badge.svg)](https://github.com/vlemeur/orphee-rex/actions/workflows/ci.yml)

Ask the French nuclear operating experience (REX) in natural language —
source-cited answers, evaluated end to end.

Source-cited RAG over public ASNR data — avis d'incident (INB incl. transports,
médical, industriel), avis d'arrêts de réacteurs (HTML) and lettres de suite
d'inspection INB (PDF), from reglementation-controle.asnr.fr; annual reports
next — chat and embeddings on the Mistral API (mistral-embed). Budget: 0 EUR
out of pocket: every API call is cached on disk by payload hash, and the Vibe
Pro subscription covers the API usage with its monthly credit.

## Run

```bash
just setup               # uv sync --locked + install prek hooks
just all                 # lint + type-check + tests + prek — the single gate
just scrape --limit 50   # smoke: all sources, 50 docs each, into the raw cache (network)
just scrape --source inspection_letters_inb --max-pages 3 --limit 30  # one source only
just ingest              # raw cache -> parsed JSONL (offline), all sources
just chunk && just embed # chunks -> embeddings (mistral-embed API, cached;
                         # each chunk embedded with its citation-metadata header)
just store-build --limit 5000  # upsert chunks into the local Qdrant store (offline)
just retrieve "question" --k 8 # semantic search (numpy backend; --backend qdrant)
just ui              # Qdrant server (docker, pinned) + store build + Web UI :6333/dashboard
just ui-down         # stop the dashboard container (storage volume kept)
just make-questions --n 40 --topics 20 --cutoff 2024-12-31  # eval questions (API, cached)
just eval-retrieval --k 20 --cutoff 2024-12-31 --hybrid  # recall@k/MRR -> results/eval/retrieval.json
```

Scrapable sources (`--source`): `incident_notices` (INB, done — transport
incidents are INB notices too, no separate source), `reactor_outages`,
`medical_incidents`, `patient_radiotherapy_incidents`, `industrial_incidents`,
`inspection_letters_inb` (PDFs, enumerated via the paginated listing).
Full-history runs take hours at the robots.txt Crawl-delay (10 s) — resumable
(cache + manifest per source), run in the background.

Domain modules under `src/orphee/` and the `scripts/` CLIs land iteratively,
as sources and pipelines are built.
