from sqlalchemy import select

from pharmtox_km.db.models import ReviewDocument, SourceSpan
from pharmtox_km.ingestion.pdf_provenance import (
    PAGE_SEPARATOR, chunk_document, document_from_row, extract_pdf, extract_text_document, find_in_text, find_span,
    make_simple_pdf, persist_document,
)

PAGES = [
    ["Pharmacology/Toxicology Review (synthetic test document).", "Study TOX-2020-014 used cynomolgus monkeys."],
    ["In the 26-week study the NOAEL was 0.5 mg/kg.", "Thyroid C-cell hyperplasia occurred at 1.5 mg/kg."],
    ["Page three has no findings."],
]


def _pdf_doc():
    return extract_pdf(make_simple_pdf(PAGES), "synthetic_review")


def test_pdf_pages_and_global_offsets():
    doc = _pdf_doc()
    assert doc.n_pages == 3 and [p.page_number for p in doc.pages] == [1, 2, 3]
    full = doc.full_text
    for p in doc.pages:
        assert full[p.start:p.end] == p.text
    assert doc.pages[1].start == doc.pages[0].end + len(PAGE_SEPARATOR)
    assert "NOAEL was 0.5 mg/kg" in doc.pages[1].text


def test_span_lookup_returns_page_and_offsets():
    doc = _pdf_doc()
    loc = find_span(doc, "NOAEL was 0.5 mg/kg")
    assert loc.page_number == 2 and loc.exact
    assert doc.full_text[loc.start_char:loc.end_char] == "NOAEL was 0.5 mg/kg"
    page = doc.pages[1]
    assert page.text[loc.page_start_char:loc.page_end_char] == "NOAEL was 0.5 mg/kg"
    loose = find_span(doc, "thyroid   c-cell HYPERPLASIA")
    assert loose is not None and not loose.exact and loose.page_number == 2
    assert doc.full_text[loose.start_char:loose.end_char].lower() == "thyroid c-cell hyperplasia"
    assert find_span(doc, "not in the document") is None


def test_text_path_page_one_offsets():
    text = "Carcinogenesis: In a 2-year study in rats, doses of 10 mg/kg/day caused tumors."
    doc = extract_text_document(text, "NDA1__nonclinical_toxicology")
    assert doc.n_pages == 1 and doc.pages[0].page_number == 1 and doc.full_text == text
    s, e = find_in_text(text, "10 mg/kg/day")
    assert text[s:e] == "10 mg/kg/day"


def test_chunks_are_exact_slices():
    doc = _pdf_doc()
    ps = chunk_document(doc, max_chars=60)
    assert len(ps) >= 3
    for p in ps:
        assert doc.full_text[p.start_char:p.end_char] == p.text
        assert doc.pages[p.page_number - 1].text[p.page_start_char:p.page_end_char] == p.text
    assert len({p.passage_id for p in ps}) == len(ps)


def test_persist_and_reingest(session):
    doc = _pdf_doc()
    rd = persist_document(session, doc, application_number="NDA215866", brand_name="DEMO", doc_type="Pharm/Tox review")
    session.commit()
    n1 = len(rd.spans)
    assert n1 > 0
    stored = session.scalar(select(ReviewDocument).where(ReviewDocument.doc_id == "synthetic_review"))
    rebuilt = document_from_row(stored)
    for sp in stored.spans:
        assert rebuilt.full_text[sp.start_char:sp.end_char] == sp.text
        assert rebuilt.page_of(sp.start_char).page_number == sp.page_number
    persist_document(session, doc, application_number="NDA215866")  # idempotent re-ingest
    session.commit()
    assert session.query(ReviewDocument).count() == 1
    assert session.query(SourceSpan).count() == n1
