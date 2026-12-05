# Day 13 — PDF / document input, with citations

**Script:** `day13_documents.py`

## What it shows
- A document is a content block, placed **before** the question:
  - PDF: `source: {"type": "base64", "media_type": "application/pdf", "data": ...}`. The model sees each page's text **and** image, so tables and scanned pages work.
  - Plain text: `source: {"type": "text", "media_type": "text/plain", "data": ...}`.
- `"citations": {"enabled": True}` makes the answer come back as several text blocks, each with the exact `cited_text` it relied on and where it came from: `page_location` (1-based, end exclusive) for PDFs, `char_location` for text.
- `with_footnotes()` turns that into `answer[1]` plus a numbered source list, de-duplicating repeated citations.
- PDFs are checked locally (the `%PDF-` header and the 32 MB request limit) before sending.
- `make_test_pdf()` writes a valid one-page PDF by hand (objects, content stream, xref table). The tests open it with pypdf in strict mode.

## Takeaways
- Citations turn "trust me" into "check page 1, line 3". Use them whenever answers drive decisions.
- `cited_text` is quoted from the document, so it's reliable evidence; the prose around it is still the model's own words.
- Large PDFs are expensive: every page costs text tokens plus image tokens. Trim to the pages you need, or cache the document across questions (Day 14).
- Document text is untrusted input, just like fetched web pages (Day 11).
