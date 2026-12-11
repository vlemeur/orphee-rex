"""Offline test for scripts/make_diagram.py — the SVG must be valid and complete."""

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_make_diagram_emits_valid_svg(tmp_path: Path) -> None:
    out = tmp_path / "arch.svg"
    subprocess.run(
        [sys.executable, str(REPO / "scripts" / "make_diagram.py"), "--out", str(out)],
        check=True,
        capture_output=True,
        text=True,
    )
    root = ET.parse(out).getroot()
    assert root.tag.endswith("svg")
    text = out.read_text(encoding="utf-8")
    for needle in (
        "mistral-embed",
        "chunks.jsonl",
        "Qdrant",
        "holdout",
        "results/cache/mistral",
        "scripts/embed.py",
        "Intent router",
        "Structured path",
        "Semantic path",
        "Cited chat [n]",
    ):
        assert needle in text, needle
