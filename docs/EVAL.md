# Evaluation methodology

Question sets and reports live under `results/eval/` (generated, gitignored);
the aggregated reports are committed in `reports/` via `just publish-reports`.
The sealed holdout (`results/eval/holdout.jsonl`) is scored once, never used to
iterate.

## Metrics

For a question $q$, let $R(q)$ be its set of gold document ids and $D(q,k)$ the
set of document ids of the top-$k$ retrieved chunks (scoring is at document
level: one question can span several documents).

- **$n$** — the number of evaluated questions in the set.
- **recall@k** — fraction of the gold documents covered by the top-$k$:

$$\mathrm{recall@k}(q) = \frac{|\,D(q,k) \cap R(q)\,|}{|\,R(q)\,|}$$

- **MRR** (mean reciprocal rank) — $1/\mathrm{rank}$ of the first gold document
  in the retrieved list, averaged over the set ($0$ when absent):

$$\mathrm{MRR} = \frac{1}{n}\sum_{q=1}^{n} \frac{1}{\mathrm{rank}(q)}$$

Chat-level metrics (on top of recall@k/MRR of the context):

- **answered** — the answer is not an abstention;
- **gold_cited** — at least one gold document appears among the answer's `[n]`
  citations (a citation proxy);
- **groundedness** (LLM-as-judge, `just eval-judge`) — a judge LLM decomposes
  the answer into factual claims and checks each against the cited excerpts:

$$\mathrm{groundedness} = \frac{\#\text{claims supported by the cited excerpts}}{\#\text{factual claims}}$$

  with verdict `grounded` ($=1$), `partial`, or `hallucinated` ($=0$).
  Abstentions are not judged (nothing claimed $\Rightarrow$ score 1). Each
  context excerpt carries a `métadonnées:` line (site, INES level, INSSN
  reference, publication/update dates), which the judge may use; meta/negative
  statements (« not mentioned in the excerpts ») are NOT counted as factual
  claims — they are healthy abstention behavior, not hallucinations.
- **abstained** (negatives) — on off-corpus questions, the correct behavior is
  to abstain; we report the abstention rate over the 8 fixed negatives.

## Set-level metrics (enumeration questions)

Enumeration questions (e.g. "Quels incidents INES de niveau 2 en 2023 sur le
site X ?"; gold = the whole filtered set, built by `just make-questions
--enum`) are scored with set-level metrics over the same $D(q,k)$ / $R(q)$:

- **set recall@k** — identical formula to recall@k above (doc-level); for an
  enumeration the whole gold set must be covered by the top-$k$:

$$\mathrm{set\,recall@k}(q) = \frac{|\,D(q,k) \cap R(q)\,|}{|\,R(q)\,|}$$

- **set precision@k** — share of the top-$k$ that is gold; an enumeration that
  drowns the list in irrelevant passages fails even at recall 1 ($0$ when
  $D(q,k)$ is empty):

$$\mathrm{set\,precision@k}(q) = \frac{|\,D(q,k) \cap R(q)\,|}{|\,D(q,k)\,|}$$

## Router-vs-semantic protocol

Paired comparison on the DEV enumeration set only
(`results/eval/enum-questions.jsonl`): each question runs through BOTH paths
with the same $k$ and the same `--cutoff` — the structured path (exact metadata
filters, date-sorted, no embedding) and the semantic chain (hybrid RRF +
rerank, unchanged). The reported effect is the per-question paired difference
(structured − semantic) on set recall@k, set precision@k and MRR, with a
seeded bootstrap 95% CI ($N=10000$, seed 0 — the same mechanics as
`just eval-compare`, which also reads the two router reports directly since
their rows carry `recall` / `reciprocal_rank`). `just eval-router` runs both
paths and prints the delta + CI. The sealed 2025–2026 holdout is NOT re-scored
by this comparison.

## Anti-leakage

Every chunk carries `max_freshness`; eval search is filtered by
`--cutoff` (only chunks with `max_freshness <= cutoff` are eligible), so a
newer document can never be retrieved and inflate the score. Dev set =
questions on documents with `max_freshness <= 2024-12-31`; holdout = questions
on 2025–2026 documents only.

## Significance

`just eval-compare a.json b.json` reports the paired per-question difference
(B − A) with a seeded bootstrap 95% CI. With ~50 questions only ≥10-point
effects resolve; grow the set (`just make-questions --n 180 --topics 30
--cutoff ...`) for finer deltas.

## Run metrics

Every report carries a `stats` block: wall time, per-question latency
(mean/p50/p95), `api_calls` (disk-cache misses = the only real network calls),
`cache_hit_rate`, and `est_cost_usd` (order-of-magnitude estimate: estimated
input tokens x blended list price, pro-rated by the miss fraction — the disk
cache is the actual cost control).
