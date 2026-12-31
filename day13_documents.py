"""Day 13 — PDF / document input, with citations.

Documents go in a user message as `document` content blocks, before the question:

- PDFs: `{"type": "document", "source": {"type": "base64", "media_type": "application/pdf", ...}}`.
  The model reads both the text and the page images, so tables and scans work too.
- Plain text: `{"source": {"type": "text", "media_type": "text/plain", "data": ...}}`.

With `"citations": {"enabled": True}` on each document, the answer comes back
split into text blocks, each carrying the exact passages it relied on
(`cited_text` plus a page or character location). This script turns those into
numbered footnotes, which makes answers checkable instead of take-it-on-trust.

Usage:
    python day13_documents.py report.pdf   # ask about your own PDF
    python day13_documents.py              # use a generated inspection report
"""

import base64
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anthropic

from common import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    friendly_api_errors,
    make_client,
    stop_warning,
)

MAX_PDF_BYTES = 32 * 1024 * 1024  # request size limit; PDFs are also capped at 600 pages
# The PDF travels base64-encoded (4 bytes per 3), so the raw file must be ~24 MB or less
# to fit -- and the prompt and other blocks share the same request budget.
MAX_RAW_PDF_BYTES = MAX_PDF_BYTES // 4 * 3

QUESTION = "Is this car safe to buy as-is? List anything that needs fixing, with costs."

SAMPLE_REPORT = [
    "Pre-purchase inspection: 2018 Honda Civic EX",
    "Odometer: 92,140 km. Inspected 2026-11-30.",
    "Brakes: front pads at 3 mm, replace soon (about $280).",
    "Tires: tread 6/32 in, even wear. OK.",
    "A/C: condenser replaced under warranty in 2022. Blows cold.",
    "Engine oil: level slightly high with fuel smell (oil dilution).",
    "Recommendation: safe to drive; fix brakes within 1,000 km.",
]


def make_test_pdf(lines: list[str]) -> bytes:
    """A minimal one-page PDF with each line as text, so the demo needs no files."""

    def escape(text: str) -> str:
        return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    stream = "BT /F1 12 Tf 72 740 Td 16 TL " + " ".join(f"({escape(line)}) '" for line in lines)
    stream += " ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        "/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream.encode('latin-1'))} >>\nstream\n{stream}\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{offset:010d} 00000 n \n" for offset in offsets).encode()
    trailer = f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n"
    out += trailer.encode()
    return bytes(out)


def base64_len(n: int) -> int:
    """Length of n bytes once base64-encoded (padded)."""
    return 4 * ((n + 2) // 3)


def pdf_block(data: bytes, title: str) -> anthropic.types.DocumentBlockParam:
    """Validate a PDF and wrap it as a citable document block."""
    if not data.startswith(b"%PDF-"):
        raise ValueError("not a PDF (missing %PDF- header)")
    if base64_len(len(data)) > MAX_PDF_BYTES:
        raise ValueError(
            f"PDF is {len(data) / 1_048_576:.1f} MB; base64 makes it "
            f"{base64_len(len(data)) / 1_048_576:.1f} MB and the request limit is 32 MB "
            f"(keep the file under {MAX_RAW_PDF_BYTES // 1_048_576} MB)"
        )
    return {
        "type": "document",
        "source": {
            "type": "base64",
            "media_type": "application/pdf",
            "data": base64.standard_b64encode(data).decode("ascii"),
        },
        "title": title,
        "citations": {"enabled": True},
    }


def text_document_block(text: str, title: str) -> anthropic.types.DocumentBlockParam:
    """Wrap plain text as a citable document block (cited by character range)."""
    return {
        "type": "document",
        "source": {"type": "text", "media_type": "text/plain", "data": text},
        "title": title,
        "citations": {"enabled": True},
    }


@dataclass(frozen=True)
class Source:
    cited_text: str
    document_title: str | None
    where: str  # "p. 1" for PDFs, "chars 10-42" for text documents


def describe_location(citation: Any) -> str:
    """Human-readable location. Page ranges are 1-based with an exclusive end."""
    if citation.type == "page_location":
        start, end = citation.start_page_number, citation.end_page_number - 1
        return f"p. {start}" if end <= start else f"pp. {start}-{end}"
    if citation.type == "char_location":
        return f"chars {citation.start_char_index}-{citation.end_char_index}"
    return citation.type


def with_footnotes(content: list[Any]) -> tuple[str, list[Source]]:
    """Join a cited answer's text blocks, adding [n] markers that point at sources."""
    parts: list[str] = []
    sources: list[Source] = []
    for block in content:
        if block.type != "text":
            continue
        parts.append(block.text)
        for citation in getattr(block, "citations", None) or []:
            source = Source(
                citation.cited_text.strip(),
                citation.document_title,
                describe_location(citation),
            )
            if source not in sources:
                sources.append(source)
            parts.append(f"[{sources.index(source) + 1}]")
    return "".join(parts), sources


def ask_documents(
    client: anthropic.Anthropic,
    question: str,
    documents: list[anthropic.types.DocumentBlockParam],
) -> tuple[str, list[Source]]:
    """Ask a question about one or more documents; returns the answer and its sources."""
    # pdf_block() checks each file, but the 32 MB limit is for the whole request:
    # two 20 MB PDFs pass one by one and fail together with a 413.
    total = sum(len(str(d["source"].get("data", ""))) for d in documents)
    if total > MAX_PDF_BYTES:
        raise ValueError(
            f"documents total {total / 1_048_576:.1f} MB encoded; the request limit is 32 MB. "
            "Ask about fewer documents at a time."
        )
    response = client.messages.create(
        model=DEFAULT_MODEL,
        max_tokens=DEFAULT_MAX_TOKENS,
        messages=[{"role": "user", "content": [*documents, {"type": "text", "text": question}]}],
    )
    answer, sources = with_footnotes(response.content)
    # Same rule as final_answer(): a cut-off or refused answer must say so, not pass as complete.
    if warning := stop_warning(response.stop_reason):
        answer = f"{answer}\n[warning: {warning}]"
    return answer, sources


if __name__ == "__main__":
    with friendly_api_errors():
        if len(sys.argv) > 1:
            path = Path(sys.argv[1])
            docs = [pdf_block(path.read_bytes(), path.name)]
        else:
            docs = [pdf_block(make_test_pdf(SAMPLE_REPORT), "Inspection report")]
        answer, sources = ask_documents(make_client(), QUESTION, docs)
        print(answer, "\n")
        for n, source in enumerate(sources, 1):
            print(f'[{n}] {source.document_title}, {source.where}: "{source.cited_text}"')
