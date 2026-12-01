# Design choices — full rationale

The details behind the numbers in the README. Every measured claim refers to a
committed report in `reports/` (reproduced with the `just eval-*` recipes, all
API calls disk-cached).

## One embed path: mistral-embed, disk-cached

mistral-embed via La Plateforme only; every chunk is embedded as
citation-header + raw text (`chunk_embed_text` is the one and only embed
input). Every API call is cached on disk by payload hash under
`results/cache/mistral/`, so re-runs never touch the network and cost 0 EUR.

## Char-based chunking (~2000 chars / 400 overlap)

The embed tokenizer is not public and its 8192-token input window dwarfs our
chunks (~500 tokens), so counting characters is enough. Boilerplate is removed
before chunking (tooltip artefacts, PDF letterheads); the interim JSONL stays
the raw source of truth.

## Hybrid retrieval = RRF

Vector ranking and lexical ranking are fused by Reciprocal Rank Fusion,
`score = sum 1/(rrf_k + rank)` over both lists (`rrf_k = 20`) — scale-free,
unlike adding a lexical weight to cosine scores, which are all ~0.9 here. The
pool is the vector top-1000 (wide on purpose: gold documents often sit at
vector rank 100-1000), with lexical overlap on structured anchors (x3), title
(x2), body (x2) — 93% of the corpus is inspection letters with generic prose,
so the discriminative signal is the metadata, not the body. Measured on the
eval set (k=30, cutoff 2024-12-31): recall@30 0.726 -> 0.776, MRR 0.532 -> 0.607.

## Optional LLM reranking

`--rerank` re-scores the fused top-100 with a listwise LLM reranker: one cached
`mistral-small-latest` call per query ranking the pool as JSON.
`--rerank-backend api` uses `POST /v1/rerank` if/when La Plateforme exposes it
(it 404s today). Effect on dev: MRR 0.720 -> 0.811, 95% CI [+0.041, +0.141]
(`just eval-compare`); recall diff not significant.

## Eval statistics

`just eval-compare a.json b.json` gives a paired diff + bootstrap 95% CI.
~50 questions only resolve >=10-point effects — grow the set
(`just make-questions --n 180 --topics 30 --cutoff ...`) for finer deltas.

## Anti-leakage by construction

Every chunk carries `max_freshness` (copied from its source document); eval
search is filtered by the cutoff, so a newer chunk can never be retrieved.
`results/eval/holdout.jsonl` is sealed and scored once, never used to iterate.

## Two stores

- `NumpyStore`: exact cosine over an in-memory normalized matrix — the eval
  default, ~ms per query at 100k x 1024, zero extra dependency.
- `QdrantStore`: embedded local-mode collection or a pinned docker server for
  the `:6333` dashboard (`just ui`). Same `VectorStore` surface, same
  anti-leakage filter.

## Offline tests, secrets in `.env`

No network in tests (synthetic fixtures, mocked HTTP, `tmp_path` caches).
`MISTRAL_API_KEY` comes from `.env` / env only — never in code, logs, or
committed results (`.env.example` is the template; `detect-private-key` runs
in prek/CI).
