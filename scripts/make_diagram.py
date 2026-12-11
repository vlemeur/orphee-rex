"""Generate docs/architecture.svg — the repo's architecture diagram (stdlib only).

Single source of truth for the diagram: run `just diagram` (or
`uv run python scripts/make_diagram.py`) to regenerate the SVG after changing
the pipeline. Offline, no dependencies; open the SVG in any browser, export to
PNG from there if needed.

Tech logos are vendored in docs/logos/ from simple-icons (CC0-1.0,
cdn.simpleicons.org); refresh with:
    for s in python pydantic mistralai numpy qdrant docker uv ruff pytest; do \
        curl -sfL "https://cdn.simpleicons.org/$s" -o "docs/logos/$s.svg"; done
"""

from __future__ import annotations

import argparse
import base64
import xml.sax.saxutils as sax
from pathlib import Path

# ---------------------------------------------------------------- palette ---
INK = "#263238"  # main text
MUTED = "#607d8b"  # tech labels / column headers
ARROW = "#546e7a"
BG = "#ffffff"

LAYERS = {
    "ingest": ("#e3f2fd", "#64b5f6"),
    "raw": ("#eceff1", "#90a4ae"),
    "interim": ("#fff3e0", "#ffb74d"),
    "chunks": ("#fffde7", "#ffee58"),
    "embed": ("#f3e5f5", "#ba68c8"),
    "store": ("#e8f5e9", "#81c784"),
    "router": ("#e8eaf6", "#7986cb"),
    "serve": ("#fce4ec", "#f06292"),
    "structured": ("#e0f2f1", "#4db6ac"),
    "side": ("#efebe9", "#a1887f"),
}

# ------------------------------------------------------------------ graph ---
# (col, row, layer, title, [tech lines])
# Serving side (rows 1-2): query -> intent router -> two branches
# (semantic RRF chain / structured metadata filters) -> cited chat [n].
NODES = [
    (
        0,
        0,
        "ingest",
        "ASNR sources",
        [
            "reglementation-controle.asnr.fr",
            "HTML: avis d'incident / arrets",
            "PDF: lettres de suite d'inspection",
            "scripts/scrape.py - httpx, robots.txt",
        ],
        ["python"],
    ),
    (
        1,
        0,
        "raw",
        "Raw cache",
        [
            "data/raw/asnr/<source>/cache/*.gz",
            "sha256 key + manifest.jsonl",
            "resumable, offline re-reads",
        ],
        [],
    ),
    (
        2,
        0,
        "interim",
        "Interim JSONL",
        [
            "data/interim/<source>.jsonl",
            "pydantic models (union by source)",
            "parse.py (HTML) - parse_pdf.py (pypdf)",
            "scripts/ingest.py",
        ],
        ["pydantic"],
    ),
    (
        3,
        0,
        "chunks",
        "Chunks",
        [
            "data/processed/chunks.jsonl",
            "2000 chars / 400 overlap",
            "anchors: site, ref, theme, INES, dates",
            "scripts/chunk.py",
        ],
        [],
    ),
    (
        0,
        1,
        "embed",
        "Embeddings",
        [
            "data/processed/embeddings-mistral.npy",
            "mistral-embed API, 1024-d float32",
            "citation header + chunk text",
            "batch 64, auto-split on token cap",
            "scripts/embed.py",
        ],
        ["mistralai"],
    ),
    (
        1,
        1,
        "store",
        "Vector stores",
        [
            "NumpyStore: exact cosine (eval default)",
            "Qdrant local + server: qdrant-client",
            "payload = full chunk + freshness ord",
            "scripts/build_store.py - just ui",
            "docker qdrant/qdrant:v1.20.0 :6333",
        ],
        ["numpy", "qdrant", "docker"],
    ),
    (
        2,
        1,
        "router",
        "Intent router",
        [
            "deterministic rules, offline",
            "enumeration -> metadata filters",
            "other -> semantic chain",
            "doubt -> semantic (never an error)",
            "scripts/chat.py - --no-route (A/B)",
        ],
        ["python"],
    ),
    (
        3,
        1,
        "serve",
        "Semantic path",
        [
            "retrieve: RRF (reciprocal rank",
            "fusion), vec top-1000 + lexical",
            "anchors x3 / title x2 / body x2",
            "rerank top-100: LLM listwise (opt.)",
            "scripts/retrieve.py, eval_retrieval.py",
        ],
        ["python"],
    ),
    (
        0,
        2,
        "side",
        "Mistral API + caches",
        [
            "mistral-embed (1024-d)",
            "mistral-small-latest (chat, cached)",
            "results/cache/mistral/<sha256>.json",
            "payload hash -> 0 EUR re-runs",
            "results/eval/ questions + holdout",
        ],
        ["mistralai"],
    ),
    (
        2,
        2,
        "structured",
        "Structured path",
        [
            "exact metadata filters",
            "year, site, INES, type, INSSN ref",
            "date desc sort, cap k, no embed",
            "max_freshness <= cutoff (anti-leak)",
        ],
        [],
    ),
    (
        3,
        2,
        "serve",
        "Cited chat [n]",
        [
            "both paths converge here",
            "cited answer [n] (mistral, cached)",
            "abstain if cosine < 0.75",
            "(semantic path only)",
            "scripts/chat.py - eval_chat.py",
        ],
        ["mistralai"],
    ),
]

# edges as (from_node_index, to_node_index, label)
EDGES = [
    (0, 1, None),
    (1, 2, None),
    (2, 3, None),
    (3, 4, "chunk_embed_text"),  # snake: row 0 col 3 -> row 1 col 0
    (4, 5, None),
    (5, 6, None),
    (6, 7, None),  # router -> semantic branch
    (6, 9, None),  # router -> structured branch
    (7, 10, None),  # semantic -> chat
    (9, 10, None),  # structured -> chat
    (4, 8, "API calls, disk-cached"),
    (10, 8, "chat, disk-cached"),
]

BOTTOM = [
    (
        "Toolchain",
        [
            "uv (locked) - just recipes - .env secrets",
            "ruff + ty + prek gate - pytest offline",
            "no network in tests - docker for Qdrant UI",
        ],
        ["python", "uv", "ruff", "pytest", "docker"],
    ),
    (
        "Eval artifacts (results/eval/)",
        [
            "questions.jsonl - retrieval.json",
            "holdout.jsonl sealed, scored once",
            "anti-leakage: max_freshness <= cutoff",
        ],
        [],
    ),
]

# ----------------------------------------------------------------- layout ---
LOGOS_DIR = Path(__file__).resolve().parent.parent / "docs" / "logos"
W, H = 1480, 980
COL_X = [40, 400, 760, 1120]
COL_W = 320
ROW_Y = [170, 390, 610]
NODE_H = 150
BOTTOM_Y = 840
BOTTOM_W = 700


def esc(s: str) -> str:
    return sax.escape(s)


def _rect(x: float, y: float, w: float, h: float, fill: str, stroke: str) -> str:
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="1.4" filter="url(#sh)"/>'
    )


def _icons(right_x: float, y: float, slugs: list[str], logos_dir: Path) -> list[str]:
    """Logo row, right-aligned at (right_x, y), inlined as base64 data URIs so the
    SVG stays self-contained (external refs are blocked when the SVG is used as
    an <img>, e.g. in the GitHub README). Sources: docs/logos/ (simple-icons)."""
    out = []
    for k, slug in enumerate(reversed(slugs)):
        raw = (logos_dir / f"{slug}.svg").read_bytes()
        uri = "data:image/svg+xml;base64," + base64.b64encode(raw).decode()
        x = right_x - 20 - k * 26
        out.append(f'<image href="{uri}" x="{x}" y="{y}" width="20" height="20"/>')
    return out


def _mono(x: float, y: float, line: str) -> str:
    return (
        f'<text x="{x}" y="{y}" font-size="11" '
        f'font-family="SF Mono, Consolas, Menlo, monospace" '
        f'fill="{MUTED}">{esc(line)}</text>'
    )


def node_center(i: int) -> tuple[float, float]:
    col, row = NODES[i][0], NODES[i][1]
    return COL_X[col] + COL_W / 2, ROW_Y[row] + NODE_H / 2


def node_anchor(i: int, side: str) -> tuple[float, float]:
    col, row = NODES[i][0], NODES[i][1]
    x = COL_X[col]
    y = ROW_Y[row]
    return {
        "l": (x, y + NODE_H / 2),
        "r": (x + COL_W, y + NODE_H / 2),
        "t": (x + COL_W / 2, y),
        "b": (x + COL_W / 2, y + NODE_H),
    }[side]


def arrow_path(i: int, j: int) -> tuple[str, tuple[float, float] | None]:
    """Elbow connector between node anchors + optional label anchor."""
    ci, ri = NODES[i][0], NODES[i][1]
    cj, rj = NODES[j][0], NODES[j][1]
    if ri == rj and cj == ci + 1:  # same row, adjacent, left -> right
        x1, y1 = node_anchor(i, "r")
        x2, y2 = node_anchor(j, "l")
        return f"M {x1} {y1} H {x2}", None
    if ri == rj and cj == ci - 1:  # same row, adjacent, right -> left
        x1, y1 = node_anchor(i, "l")
        x2, y2 = node_anchor(j, "r")
        return f"M {x1} {y1} H {x2}", None
    if ri == rj:  # same row, long edge: route below the row
        x1, y1 = node_anchor(i, "b")
        x2, y2 = node_anchor(j, "b")
        corridor = ROW_Y[ri] + NODE_H + 30
        label = ((x1 + x2) / 2, corridor - 6)
        return f"M {x1} {y1} V {corridor} H {x2} V {y2}", label
    if rj > ri and cj < ci:  # snake: down and back to the left column
        x1, y1 = node_anchor(i, "b")
        x2, y2 = node_anchor(j, "t")
        mid_y = (ROW_Y[ri] + NODE_H + ROW_Y[rj]) / 2
        return f"M {x1} {y1} V {mid_y} H {x2} V {y2}", ((x1 + x2) / 2, mid_y - 6)
    # generic: bottom -> top
    x1, y1 = node_anchor(i, "b")
    x2, y2 = node_anchor(j, "t")
    return f"M {x1} {y1} V {y2}", None


def render() -> str:
    p: list[str] = []
    p.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="Segoe UI, Helvetica, Arial, sans-serif">'
    )
    p.append(f'<rect width="{W}" height="{H}" fill="{BG}" rx="16"/>')
    p.append(
        "<defs>"
        '<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        'markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{ARROW}"/></marker>'
        '<filter id="sh" x="-20%" y="-20%" width="140%" height="140%">'
        '<feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#000" '
        'flood-opacity="0.12"/></filter></defs>'
    )
    # title
    p.append(
        f'<text x="40" y="52" font-size="24" font-weight="700" fill="{INK}">'
        "orphee-rex — architecture</text>"
    )
    p.append(
        f'<text x="40" y="76" font-size="12.5" fill="{MUTED}">'
        "source-cited RAG over public ASNR data — ingest top row; serving: "
        "query -> intent router -> semantic (RRF) or structured (metadata "
        "filters) -> cited chat [n]</text>"
    )

    # column headers (one per row, above it)
    headers = [
        ["Ingestion", "Raw", "Interim", "Chunks"],
        ["Embed", "Store", "Route", "Semantic"],
        ["External", "", "Structured", "Chat"],
    ]
    for r, row_headers in enumerate(headers):
        for c, htxt in enumerate(row_headers):
            if not htxt:
                continue
            p.append(
                f'<text x="{COL_X[c]}" y="{ROW_Y[r] - 12}" font-size="11" '
                f'font-weight="700" letter-spacing="2.5" fill="{MUTED}">'
                f"{htxt.upper()}</text>"
            )

    # edges (under nodes)
    for i, j, label in EDGES:
        d, label_anchor = arrow_path(i, j)
        p.append(
            f'<path d="{d}" fill="none" stroke="{ARROW}" stroke-width="1.8" '
            'marker-end="url(#arr)"/>'
        )
        if label:
            mx, my = label_anchor or node_center(i)
            p.append(
                f'<text x="{mx}" y="{my}" font-size="10.5" font-style="italic" '
                f'text-anchor="middle" fill="{MUTED}">{esc(label)}</text>'
            )

    # nodes
    for col, row, layer, title, lines, icons in NODES:
        fill, stroke = LAYERS[layer]
        x, y = COL_X[col], ROW_Y[row]
        p.append(_rect(x, y, COL_W, NODE_H, fill, stroke))
        p.append(
            f'<text x="{x + 14}" y="{y + 26}" font-size="15" '
            f'font-weight="700" fill="{INK}">{esc(title)}</text>'
        )
        p.extend(_icons(x + COL_W - 14, y + 8, icons, LOGOS_DIR))
        for k, line in enumerate(lines):
            p.append(_mono(x + 14, y + 48 + k * 16, line))

    # bottom band
    for b, (title, lines, icons) in enumerate(BOTTOM):
        x = 40 + b * (BOTTOM_W + 40)
        fill, stroke = LAYERS["side"]
        p.append(_rect(x, BOTTOM_Y, BOTTOM_W, 110, fill, stroke))
        p.append(
            f'<text x="{x + 14}" y="{BOTTOM_Y + 24}" font-size="14" '
            f'font-weight="700" fill="{INK}">{esc(title)}</text>'
        )
        p.extend(_icons(x + BOTTOM_W - 14, BOTTOM_Y + 8, icons, LOGOS_DIR))
        for k, line in enumerate(lines):
            p.append(_mono(x + 14, BOTTOM_Y + 46 + k * 17, line))

    p.append("</svg>")
    return "\n".join(p) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="docs/architecture.svg")
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
