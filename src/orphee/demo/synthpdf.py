"""Build a minimal valid one-page PDF whose text is ``lines`` (pypdf-readable).

Offline helper shared by the test suite (conftest) and the demo corpus
(examples/demo): the content stream is latin-1 (WinAnsi), so keep the lines
ASCII — a hand-made PDF stream does not round-trip accented characters through
pypdf extraction.
"""

from __future__ import annotations


def _pdf_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def pdf_from_lines(lines: list[str]) -> bytes:
    """One-page PDF, Helvetica 10pt, one line per ``Tj`` operator."""
    content = (
        "BT /F1 10 Tf 50 780 Td\n"
        + "\n".join(f"({_pdf_escape(line)}) Tj 0 -14 Td" for line in lines)
        + "\nET"
    )
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream"
        % (len(content), content.encode("latin-1")),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_pos = len(out)
    out += f"xref\n0 {len(objs) + 1}\n".encode() + b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    ).encode()
    return out
