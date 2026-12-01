# Dataset card — public ASNR operating experience (REX)

Snapshot of the local corpus (`data/`, gitignored, reproducible with
`just scrape`), measured 2026-12-01. All content comes from
reglementation-controle.asnr.fr, published under the French **Licence Ouverte
(Etalab)**; scraping respects `robots.txt` (Crawl-delay 10 s) and every page is
stored once in the raw disk cache (resumable, re-runnable).

## Volume

| Source | Documents | Published range | INES levels | Chunks |
|---|---|---|---|---|
| `incident_notices` (INB, incl. transports) | 3 167 | 1957–2026 (see quality notes) | 0:126, 1:2915, 2:44, 3–7: 4 | 4 645 |
| `reactor_outages` | 982 | 2005–2026 | — | 1 677 |
| `inspection_letters_inb` (PDF) | 10 061 | 2001–2026 (see quality notes) | — | 93 012 |
| `medical_incidents` | 189 | 2000–2026 | 0:2, 1:155, 2:14 | 342 |
| `patient_radiotherapy_incidents` | 133 | 2007–2026 | 1:34, 2:96, 3:2, 4:1 | 251 |
| `industrial_incidents` | 362 | 2000–2026 | 0:16, 1:332, 2:9, 3:2 | 474 |
| **total** | **14 894** | | | **100 401** |

Chunks: ~2 000 chars / 400 overlap (char-based, see DESIGN.md), mean 1 884
chars, 0 empty. Embeddings: 100 401 x 1024 float32 (mistral-embed), disk-cached
API calls: 6 298 payload entries under `results/cache/mistral/`.

93% of chunks are inspection letters — their bodies are generic prose, which is
why retrieval leans on structured anchors (site, INSSN reference, theme,
division, INES level, reactor) copied onto every chunk.

## Schema

Every document (`src/orphee/data/models.py`) carries: `id`, `source`, `url`,
`title`, `published`, `updated`, plus source-specific fields (site, INES level,
reactor, outage kind, INSSN reference, division, inspection date, theme) and
the computed **`max_freshness`** (`updated or published`) used for anti-leakage
in the eval (see EVAL.md). Every chunk copies `max_freshness` + the anchors.

## Quality notes (known issues)

- 3 incident notices with a body < 200 chars (likely thin pages).
- A handful of aberrant parsed dates (e.g. `1957-09-28` on a page that lists INES
  level 6 events, `2922-05-16` / `2105-08-05` on two letters — PDF date parsing
  typos). Worth a date-sanity filter in the parser; they currently only affect
  `max_freshness` of a few docs.
- PDFs without extractable text raise `PdfParseError` and are counted as
  ingest errors, never silently dropped.

## Reproduction

```bash
just scrape            # full history (hours at Crawl-delay 10 s, resumable)
just ingest && just chunk && just embed && just store-build
```
