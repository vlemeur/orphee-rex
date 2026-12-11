# orphee-rex

[![CI](https://github.com/vlemeur/orphee-rex/actions/workflows/ci.yml/badge.svg)](https://github.com/vlemeur/orphee-rex/actions/workflows/ci.yml)

**Source-cited RAG over public ASNR data** — avis d'incident INB (incl.
transports, médical, industriel), avis d'arrêts de réacteurs, lettres de suite
d'inspection INB (PDF), from reglementation-controle.asnr.fr. Ask the French
nuclear operating experience in natural language, get answers with `[n]`
citations. Every Mistral API call is disk-cached by payload hash: re-runs cost
0 EUR out of pocket.

---

## Quickstart

Prerequisites: `uv` + `just` (Python 3.14 pinned in `.python-version`).
`MISTRAL_API_KEY` in `.env` is only needed for the API-backed pipeline.

### Offline demo (no API key, no network)
```bash
just setup   # uv sync --locked + install prek hooks
just demo    # end-to-end on a tiny committed corpus (examples/demo/)
```
Real output (~2 s):
```text
$ just demo
orphee-rex demo — corpus: examples/demo  out: data/demo
embedder=hash  chat=extractive  k=5

ingest incident_notices: 2/2 parsed · reactor_outages: 1/1 · inspection_letters_inb: 1/1
chunk: 4 docs -> 4 chunks (2000/400 chars)  store: numpy, dim=1024
retrieval eval: n=4 k=5 recall@5=1.000 MRR=1.000
chat eval: n=12 answered=1.000 gold_cited=1.000 abstained(neg)=1.000

Q: Quel événement a touché le système EDE de la centrale de Gravelines en 2023 ?
D'après [1] et [3] :
- [1] « Événement significatif sur le système EDE... »
- [3] « Arrêt pour visite partielle... »
```
The demo uses deterministic local backends (hash embedder + extractive template
chat) so it runs identically on any clone.

### Real API-backed answer
```bash
just chat "Quels thèmes ont été inspectés par l'ASN lors de l'inspection renforcée des 3 et 4 avril 2018 au CNPE de Golfech (INB n°135 et 142) ?" --k 8
```

---

## Results

All reports are committed in [`reports/`](reports/) via `just publish-reports`.
Dev set: questions on docs with `max_freshness <= 2024-12-31`.
Holdout: 2025–2026 docs only, sealed and scored once.

### Retrieval

| Dataset | Config | n | recall@30 | MRR |
|---|---|---|---|---|
| Dev | vector only | 53 | 0.767 | 0.665 |
| Dev | hybrid RRF | 208 | 0.911 | 0.720 |
| Dev | hybrid + LLM rerank | 208 | **0.921** | **0.811** |
| Holdout | hybrid + rerank | 74 | 0.898 | 0.857 |

Rerank vs hybrid on dev: MRR **+0.091**, 95% CI [+0.041, +0.141] — significant
(`just eval-compare`). Recall diff not significant.

Enumeration questions (dev, n=15, k=20, cutoff 2024-12-31): intent router
(structured metadata path) vs semantic chain — set recall@20 **0.927 vs 0.521**
(diff +0.406, 95% CI [+0.198, +0.607]), set precision@20 **1.000 vs 0.202**
(diff +0.798, CI [+0.694, +0.880]); MRR diff +0.133, CI touches 0 (not claimed
significant). Holdout not re-scored. Details in
[`reports/router-eval.md`](reports/router-eval.md).

### Chat (cited RAG)

| Dataset | Model | n + 8 neg | gold_cited | abstained(neg) |
|---|---|---|---|---|
| Dev | mistral-medium-latest | 50 + 8 | **0.920** | 8/8 |
| Holdout | mistral-medium-latest | 74 + 8 | 0.844 | 8/8 |

### Faithfulness (LLM-as-judge)

| Dataset | groundedness | fully grounded | hallucinated | cost |
|---|---|---|---|---|
| Dev | **0.944** | 73% | **0%** | ~$0.03 |

Detailed judge report in [`reports/chat-judge.json`](reports/chat-judge.json).
Each context excerpt carries metadata (site, INES level, INSSN ref, dates), which
the judge uses; meta/negative statements are not counted as factual claims.

**Metric notes**
- **n**: number of evaluated questions
- **recall@k**: fraction of gold documents in the top-k results
- **MRR** (mean reciprocal rank): average of 1/rank of the first gold document
- **gold_cited**: at least one gold document appears in the answer's `[n]` citations

See [docs/EVAL.md](docs/EVAL.md) for formal definitions (LaTeX).

---

## Architecture

<img src="docs/architecture.svg" alt="orphee-rex architecture" width="100%">

Regenerate with `just diagram` (stdlib only, offline).
Tech logos are vendored from simple-icons (CC0-1.0) in `docs/logos/`.
`data/` and `results/` are gitignored and reproducible via the `just` recipes.

---

## Design choices

Full rationale in [docs/DESIGN.md](docs/DESIGN.md).

- **Intent router** — deterministic rules (no API) classify the query first:
  enumeration queries (quantifier + metadata anchor: year, site, INES level,
  doc type, INSSN ref) go to a structured path (exact metadata filters,
  date-sorted, no embedding); everything else, including doubtful queries, goes
  to the semantic chain unchanged. `--no-route` disables it for A/B comparison.

- **One embed path** — mistral-embed only; every chunk embedded with its
  citation-metadata header; every API call disk-cached (0 EUR re-runs).
- **Char-based chunking** (~2000/400) — the embed tokenizer is not public and
  its 8192-token window dwarfs our chunks.
- **Hybrid = RRF** over the vector top-1000 + lexical anchors x3 / title x2 /
  body x2 (93% of the corpus is generic inspection-letter prose):
  recall@30 0.726 → 0.776 on dev.
- **Optional LLM rerank** of the fused top-100 (one cached call per query):
  MRR 0.720 → 0.811.
- **Anti-leakage by construction** — every chunk carries `max_freshness`; eval
  search is filtered by `--cutoff`; the holdout is sealed, scored once.
- **Two stores** — NumpyStore (exact cosine, eval default) and Qdrant (local +
  pinned docker dashboard on :6333).

---

## Run

```bash
just setup               # uv sync --locked + install prek hooks
just all                 # lint + type-check + tests + prek — the single gate

# Offline demo
just demo                # end-to-end on examples/demo — see Quickstart

# Pipeline
just scrape --limit 50   # smoke: all sources, 50 docs each → raw cache (network)
just scrape --source inspection_letters_inb --max-pages 3 --limit 30  # one source
just ingest              # raw cache → parsed JSONL (offline), all sources
just chunk && just embed # chunks → embeddings (mistral-embed API, cached;
                         # each chunk embedded with its citation-metadata header)
just store-build --limit 5000  # upsert chunks into the local Qdrant store

# Search & Chat
just retrieve "question" --k 8  # semantic search (numpy backend; --backend qdrant)
just chat "Quels incidents INES de niveau 2 en 2023 ?" --k 8
                         # cited RAG answer; this enumeration query is served
                         # by the structured path of the intent router
                         # (metadata filters, no embedding; --no-route to
                         # force the semantic hybrid+rerank chain, which also
                         # abstains if best cosine < 0.75;
                         # chat model: mistral-medium-latest, --chat-model to override)

# Eval
just make-questions --n 40 --topics 20 --cutoff 2024-12-31  # eval questions (API, cached)
just eval-retrieval --k 20 --cutoff 2024-12-31 --hybrid      # recall@k/MRR
just eval-chat --k 8 --cutoff 2024-12-31 --limit 50          # chat citations + abstention
just eval-judge --k 8 --cutoff 2024-12-31 --limit 50         # LLM-as-judge faithfulness
just eval-compare results/eval/hybrid.json results/eval/rerank.json  # paired diff + bootstrap 95% CI

# UI
just ui              # Qdrant server (docker, pinned) + store build + Web UI :6333/dashboard
just ui-down         # stop the dashboard container (storage volume kept)

# Reports
just publish-reports  # copy results/eval/*.json → reports/ and commit
```

Scrapable sources (`--source`): `incident_notices`, `reactor_outages`,
`medical_incidents`, `patient_radiotherapy_incidents`, `industrial_incidents`,
`inspection_letters_inb` (PDFs, enumerated via the paginated listing).
Full-history runs take hours at the robots.txt Crawl-delay (10 s) — resumable
(cache + manifest per source), run in the background.

---

Corpus stats and licence in [docs/DATA.md](docs/DATA.md).

## Limitations

- **Single domain**: French nuclear O&M only; not tested on other domains
- **Holdout size**: n=74 (2025-2026 docs) — small for statistical power
- **Eval questions**: LLM-generated (no hand-written gold set)
- **Cost**: ~$0.03 per eval-judge run (cached after first run)
- **Latency**: p95 1.2s/question (API-backed); offline demo is instant
