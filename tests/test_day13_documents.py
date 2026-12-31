import base64
import io
from types import SimpleNamespace

import pypdf
import pytest
from sdk_fake import fake_client

from day13_documents import (
    MAX_PDF_BYTES,
    MAX_RAW_PDF_BYTES,
    SAMPLE_REPORT,
    Source,
    ask_documents,
    base64_len,
    describe_location,
    make_test_pdf,
    pdf_block,
    text_document_block,
    with_footnotes,
)

PDF = make_test_pdf(SAMPLE_REPORT)


def cite_page(text, page=1, title="Inspection report"):
    return SimpleNamespace(
        type="page_location",
        cited_text=text,
        document_title=title,
        start_page_number=page,
        end_page_number=page + 1,
    )


def text_block(text, citations=None):
    return SimpleNamespace(type="text", text=text, citations=citations)


def test_generated_pdf_is_valid_and_readable():
    reader = pypdf.PdfReader(io.BytesIO(PDF), strict=True)
    assert len(reader.pages) == 1
    text = reader.pages[0].extract_text()
    assert "front pads at 3 mm" in text
    assert "(about $280)" in text  # parentheses survive escaping


def test_pdf_block_is_citable_base64_document():
    block = pdf_block(PDF, "Report")
    assert block["type"] == "document"
    assert block["source"]["media_type"] == "application/pdf"
    assert base64.standard_b64decode(block["source"]["data"]) == PDF
    assert block["citations"] == {"enabled": True}
    assert block["title"] == "Report"


def test_pdf_block_rejects_non_pdfs_and_oversized_files():
    with pytest.raises(ValueError, match="not a PDF"):
        pdf_block(b"\x89PNG not a pdf", "x")
    with pytest.raises(ValueError, match="limit is 32 MB"):
        pdf_block(PDF + b"0" * MAX_PDF_BYTES, "x")


def test_pdf_limit_is_checked_on_the_base64_size():
    # A 28 MB file is under 32 MB raw but ~37 MB once encoded -- the API would 413 it.
    with pytest.raises(ValueError, match="keep the file under 24 MB"):
        pdf_block(PDF + b"0" * (28 * 1_048_576), "x")
    at_limit = PDF + b"0" * (MAX_RAW_PDF_BYTES - len(PDF))
    assert len(pdf_block(at_limit, "x")["source"]["data"]) <= MAX_PDF_BYTES


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5, 6, 100])
def test_base64_len_matches_the_encoder(n):
    assert base64_len(n) == len(base64.standard_b64encode(b"x" * n))


def test_text_document_block_uses_plain_text_source():
    block = text_document_block("Brakes: worn.", "Notes")
    assert block["source"] == {"type": "text", "media_type": "text/plain", "data": "Brakes: worn."}
    assert block["citations"] == {"enabled": True}


def test_describe_location_handles_pages_and_char_ranges():
    assert describe_location(cite_page("x", page=2)) == "p. 2"
    many = SimpleNamespace(type="page_location", start_page_number=2, end_page_number=5)
    assert describe_location(many) == "pp. 2-4"
    chars = SimpleNamespace(type="char_location", start_char_index=10, end_char_index=42)
    assert describe_location(chars) == "chars 10-42"


def test_with_footnotes_numbers_sources_and_dedupes():
    brakes = cite_page("front pads at 3 mm, replace soon (about $280). ")
    content = [
        text_block("Mostly yes. "),
        text_block("Replace the brake pads", [brakes]),
        text_block(" soon, and the pads again", [brakes]),  # same source → same number
        SimpleNamespace(type="thinking", text="ignored"),
    ]
    answer, sources = with_footnotes(content)
    assert answer == "Mostly yes. Replace the brake pads[1] soon, and the pads again[1]"
    assert sources == [
        Source("front pads at 3 mm, replace soon (about $280).", "Inspection report", "p. 1")
    ]


def test_ask_documents_sends_documents_before_question():
    client = fake_client()
    client.messages.create.return_value = SimpleNamespace(
        content=[text_block("Fix the brakes", [cite_page("replace soon")])], stop_reason="end_turn"
    )
    answer, sources = ask_documents(client, "Safe?", [pdf_block(PDF, "Report")])

    assert answer == "Fix the brakes[1]"
    assert sources[0].where == "p. 1"
    content = client.messages.create.call_args.kwargs["messages"][0]["content"]
    assert [part["type"] for part in content] == ["document", "text"]


def test_ask_documents_flags_a_cut_off_answer():
    client = fake_client()
    client.messages.create.return_value = SimpleNamespace(
        content=[text_block("Fix the bra", [])], stop_reason="max_tokens"
    )
    answer, _ = ask_documents(client, "Safe?", [pdf_block(PDF, "Report")])
    assert answer.startswith("Fix the bra\n[warning: ") and "max_tokens" in answer


def test_documents_over_the_request_limit_together_are_refused_before_sending(monkeypatch):
    from sdk_fake import fake_client

    import day13_documents as d13

    monkeypatch.setattr(d13, "MAX_PDF_BYTES", 1000)  # small stand-in for 32 MB
    pdf = b"%PDF-1.4 " + b"x" * 600  # ~810 bytes encoded: each one fits alone
    docs = [d13.pdf_block(pdf, "a"), d13.pdf_block(pdf, "b")]
    client = fake_client()
    with pytest.raises(ValueError, match="request limit"):
        d13.ask_documents(client, "Which is newer?", docs)
    client.messages.create.assert_not_called()
