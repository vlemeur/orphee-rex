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

## Architecture

<img src="docs/architecture.svg" alt="orphee-rex architecture" width="100%">

Regenerate the diagram with `just diagram` (stdlib only, offline). Tech logos are
vendored from simple-icons (CC0-1.0) in `docs/logos/` and inlined into the SVG, so
it renders identically in a browser, on GitHub, or exported to PNG.
`data/` and `results/` are gitignored and reproducible via the `just` recipes.

## Design choices

- **One embed path**: mistral-embed via La Plateforme only; every chunk is embedded as
  citation-header + raw text. Every API call is disk-cached by payload hash
  (`results/cache/mistral/`), so re-runs cost 0 EUR.
- **Char-based chunking** (~2000 chars / 400 overlap): the embed tokenizer is not public
  and its 8192-token input window dwarfs our chunks, so counting chars is enough.
- **Hybrid retrieval = RRF (Reciprocal Rank Fusion)**: the vector ranking and the
  lexical ranking are fused by summing `1 / (rrf_k + rank)` over both lists
  (`rrf_k = 20`) — scale-free, unlike adding a lexical weight to cosine scores, which
  are all ~0.9 here. It runs over the vector top-1000 plus lexical overlap on
  structured anchors (x3), title (x2), body (x2) — 93% of the corpus is inspection
  letters with generic prose. Measured on the eval set (k=30, cutoff 2024-12-31):
  recall@30 0.726 -> 0.776, MRR 0.532 -> 0.607.
- **Optional reranking**: `--rerank` re-scores the fused top-100 with a listwise LLM
  reranker (one cached `mistral-small-latest` call per query ranking the pool as JSON;
  `--rerank-backend api` uses `POST /v1/rerank` if/when La Plateforme exposes it —
  it 404s today).
- **Eval statistics**: compare two runs with `just eval-compare a.json b.json`
  (paired diff + bootstrap 95% CI). ~50 questions only resolve >=10-point effects —
  grow the set (`just make-questions --n 180 --topics 30 --cutoff ...`) for finer deltas.
- **Anti-leakage by construction**: every chunk carries `max_freshness`; eval search is
  filtered by the cutoff; `results/eval/holdout.jsonl` is sealed and scored once.
- **Two stores**: NumpyStore (exact cosine, eval default) and Qdrant (local + pinned
  docker server for the `:6333` dashboard).
- **Offline tests, secrets in `.env`**: no network in tests; `MISTRAL_API_KEY` never
  in code or logs.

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
just chat "Quels incidents INES de niveau 2 en 2023 ?" --k 8  # cited RAG answer
                                                         # (hybrid+rerank -> chat, cached;
                                                         #  abstains if best cosine < 0.75;
                                                         #  chat model: mistral-medium-latest,
                                                         #  override with --chat-model)
just ui              # Qdrant server (docker, pinned) + store build + Web UI :6333/dashboard
just ui-down         # stop the dashboard container (storage volume kept)
just make-questions --n 40 --topics 20 --cutoff 2024-12-31  # eval questions (API, cached)
just eval-retrieval --k 20 --cutoff 2024-12-31 --hybrid  # recall@k/MRR -> results/eval/retrieval.json
just eval-chat --k 8 --cutoff 2024-12-31 --limit 50       # chat citations + abstention -> results/eval/chat.json
just eval-compare results/eval/hybrid.json results/eval/rerank.json  # paired diff + bootstrap 95% CI
```

Scrapable sources (`--source`): `incident_notices` (INB, done — transport
incidents are INB notices too, no separate source), `reactor_outages`,
`medical_incidents`, `patient_radiotherapy_incidents`, `industrial_incidents`,
`inspection_letters_inb` (PDFs, enumerated via the paginated listing).
Full-history runs take hours at the robots.txt Crawl-delay (10 s) — resumable
(cache + manifest per source), run in the background.

Domain modules under `src/orphee/` and the `scripts/` CLIs land iteratively,
as sources and pipelines are built.
