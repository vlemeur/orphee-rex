# orphee-rex

[![CI](https://github.com/vlemeur/orphee-rex/actions/workflows/ci.yml/badge.svg)](https://github.com/vlemeur/orphee-rex/actions/workflows/ci.yml)

**Source-cited RAG over public ASNR data** — avis d'incident INB (incl.
transports, médical, industriel), avis d'arrêts de réacteurs, lettres de suite
d'inspection INB (PDF), from reglementation-controle.asnr.fr. Ask the French
nuclear operating experience in natural language, get answers with `[n]`
citations, evaluated end to end. Chat + embeddings on the Mistral API
(mistral-embed); every API call is disk-cached by payload hash, so re-runs cost
0 EUR out of pocket.

## Quickstart — offline demo, no API key

Prerequisites: `uv` + `just` (Python 3.14 is pinned in `.python-version`), and a
`MISTRAL_API_KEY` in `.env` (copy `.env.example`) only for the API-backed
pipeline in [Run](#run). `docker` only for `just ui`.

```bash
just setup   # uv sync --locked + prek hooks
just demo    # full pipeline on a tiny committed corpus (examples/demo/):
             # raw cache -> ingest (HTML+PDF) -> chunk -> embed -> numpy store
             # -> hybrid RRF -> cited chat -> mini eval. No network, ~2 s.
```

Real (abridged) output:

```text
$ just demo
ingest incident_notices: 2/2 parsed  ·  reactor_outages: 1/1  ·  inspection_letters_inb: 1/1
chunk: 4 docs -> 4 chunks (2000/400 chars)   store: numpy, dim=1024
retrieval eval: n=4 k=5 recall@5=1.000 MRR=1.000
chat eval: n=12 answered=1.000 gold_cited=1.000 abstained(neg)=1.000

Q: Quel événement a touché le système EDE de la centrale de Gravelines en 2023 ?
D'après [1] et [3] :
- [1] « Événement significatif sur le système EDE de la centrale de Gravelines » : …
- [3] « Arrêt pour visite partielle du réacteur 1 de la centrale de Gravelines » : …
```

The demo runs on deterministic local backends (hash embedder + extractive
template chat, `src/orphee/embed/local.py`, `src/orphee/demo.py`) so a fresh
clone and CI run it as-is. The API-backed pipeline below is the same
architecture with mistral-embed + a Mistral chat model.

## Example — real API-backed answer

```bash
just chat "Quels thèmes ont été inspectés par l'ASN lors de l'inspection renforcée des 3 et 4 avril 2018 au CNPE de Golfech (INB n°135 et 142) ?" --k 8
```

Excerpt from the committed dev report (`reports/chat-medium.json`, question
q004, gold doc `INSSN-BDX-2018-0065` cited):

```text
Les thèmes inspectés lors de l'inspection renforcée des 3 et 4 avril 2018 au
CNPE de Golfech (INB n°135 et 142) étaient :
- Prévention des pollutions et maîtrise des nuisances [1]
- Prélèvements d'eau
…
```

The chat abstains (« Pas trouvé… ») when the best cosine is below the threshold
(`--min-cosine`, default 0.75) — correct abstention is a first-class eval
criterion.

## Results

Full reports are committed in [`reports/`](reports/) — `just publish-reports`
copies them verbatim from `results/eval/`, so the numbers below are verifiable
from a clone (the sealed holdout questions are never committed). Dev set =
questions on docs with `max_freshness <= 2024-12-31`; holdout = 2025–2026 docs
only, sealed and scored once.

| Eval | Config | n | recall@k | MRR |
|---|---|---|---|---|
| Retrieval dev | vector only, k=30 | 53 | 0.767 | 0.665 |
| Retrieval dev | hybrid RRF, k=30 | 208 | 0.911 | 0.720 |
| Retrieval dev | hybrid + LLM rerank, k=30 | 208 | **0.921** | **0.811** |
| Retrieval holdout | hybrid + rerank, k=30 | 74 | 0.898 | 0.857 |
| Chat dev | k=8, mistral-medium-latest | 50 + 8 neg | 0.920 | 0.835 |
| Chat holdout | k=8, mistral-medium-latest | 74 + 8 neg | 0.844 | 0.856 |

Rerank vs hybrid on dev: MRR +0.091, 95% CI [+0.041, +0.141] — significant
(`just eval-compare`); recall diff not significant. Chat: gold doc among the
`[n]` citations 0.66 (medium) vs 0.52 (small) on dev; abstention on the 8
off-corpus negatives 8/8 on both sets. Answer-level faithfulness is judged by
an LLM-as-judge (`just eval-judge`, report in `reports/chat-judge.json`,
definition in [docs/EVAL.md](docs/EVAL.md)): on dev, groundedness mean
**0.838**, fully grounded 52%, **hallucinated 0%**; run 48.7 s wall, p50
747 ms/question, 42 API calls (80% cache hit), est. cost $0.03. Limitations:
single domain, French; holdout n=74; the eval questions are LLM-generated (no
hand-written set yet).

Metric definitions (LaTeX) in [docs/EVAL.md](docs/EVAL.md) — corpus stats and
licence in [docs/DATA.md](docs/DATA.md). Every report also carries run metrics
(latency p50/p95, API calls, cache hit rate, estimated cost).

## Architecture

<img src="docs/architecture.svg" alt="orphee-rex architecture" width="100%">

Regenerate with `just diagram` (stdlib only, offline). Tech logos are vendored
from simple-icons (CC0-1.0) in `docs/logos/`. `data/` and `results/` are
gitignored and reproducible via the `just` recipes.

## Design choices

Full rationale in [docs/DESIGN.md](docs/DESIGN.md).

- **One embed path** — mistral-embed only; every chunk embedded with its
  citation-metadata header; every API call disk-cached (0 EUR re-runs).
- **Char-based chunking** (~2000/400) — the embed tokenizer is not public and
  its 8192-token window dwarfs our chunks.
- **Hybrid = RRF** over the vector top-1000 + lexical anchors x3 / title x2 /
  body x2 (93% of the corpus is generic inspection-letter prose):
  recall@30 0.726 -> 0.776 on dev.
- **Optional LLM rerank** of the fused top-100 (one cached call per query):
  MRR 0.720 -> 0.811.
- **Anti-leakage by construction** — every chunk carries `max_freshness`; eval
  search is filtered by the cutoff; the holdout is sealed, scored once.
- **Two stores** — NumpyStore (exact cosine, eval default) and Qdrant (local +
  pinned docker dashboard on :6333).

## Run

```bash
just setup               # uv sync --locked + install prek hooks
just all                 # lint + type-check + tests + prek — the single gate
just demo                # offline end-to-end demo on examples/demo — see Quickstart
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

Scrapable sources (`--source`): `incident_notices`, `reactor_outages`,
`medical_incidents`, `patient_radiotherapy_incidents`, `industrial_incidents`,
`inspection_letters_inb` (PDFs, enumerated via the paginated listing).
Full-history runs take hours at the robots.txt Crawl-delay (10 s) — resumable
(cache + manifest per source), run in the background.
