"""Page-indexed text extraction with exact character-offset provenance.

Offsets model
-------------
``ExtractedDocument.full_text`` is the concatenation of page texts joined by
:data:`PAGE_SEPARATOR`. Every page records its global ``[start, end)`` range in ``full_text``,
so any global offset maps to ``(page_number, page_offset)`` and vice versa. Plain-text sources
(e.g. openFDA label sections) are a single page with ``page_number=1`` (or a caller-supplied
page number) and offsets that index the verbatim text.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Iterable

PAGE_SEPARATOR = "\n\f\n"


@dataclass
class PageText:
    page_number: int
    text: str
    start: int  # global offset (inclusive) into full_text
    end: int  # global offset (exclusive)


@dataclass
class SpanLocation:
    doc_id: str
    page_number: int
    start_char: int  # global
    end_char: int  # global
    page_start_char: int
    page_end_char: int
    text: str
    exact: bool = True

    def as_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class Passage:
    passage_id: str
    doc_id: str
    page_number: int
    start_char: int  # global
    end_char: int
    page_start_char: int
    page_end_char: int
    text: str


@dataclass
class ExtractedDocument:
    doc_id: str
    pages: list[PageText]
    source_kind: str = "text"
    sha256: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return PAGE_SEPARATOR.join(p.text for p in self.pages)

    @property
    def n_pages(self) -> int:
        return len(self.pages)

    def page_offsets(self) -> list[list[int]]:
        return [[p.page_number, p.start, p.end] for p in self.pages]

    def page_of(self, global_offset: int) -> PageText:
        for p in self.pages:
            if p.start <= global_offset < p.end or (global_offset == p.end and p is self.pages[-1]):
                return p
        # offset inside a separator: attribute to following page
        for p in self.pages:
            if global_offset < p.start:
                return p
        return self.pages[-1]

    def slice(self, start: int, end: int) -> str:
        return self.full_text[start:end]

    def locate(self, start: int, end: int) -> SpanLocation:
        page = self.page_of(start)
        return SpanLocation(
            doc_id=self.doc_id,
            page_number=page.page_number,
            start_char=start,
            end_char=end,
            page_start_char=start - page.start,
            page_end_char=min(end, page.end) - page.start,
            text=self.full_text[start:end],
        )


def _build(doc_id: str, page_texts: Iterable[tuple[int, str]], source_kind: str, sha: str, meta: dict | None = None) -> ExtractedDocument:
    pages: list[PageText] = []
    cursor = 0
    for i, (num, txt) in enumerate(page_texts):
        if i > 0:
            cursor += len(PAGE_SEPARATOR)
        pages.append(PageText(page_number=num, text=txt, start=cursor, end=cursor + len(txt)))
        cursor += len(txt)
    if not pages:
        pages = [PageText(1, "", 0, 0)]
    return ExtractedDocument(doc_id=doc_id, pages=pages, source_kind=source_kind, sha256=sha, metadata=meta or {})


def extract_text_document(text: str, doc_id: str, page_number: int = 1, source_kind: str = "text", metadata: dict | None = None) -> ExtractedDocument:
    """Plain-text ingestion path (openFDA label sections, notes). Text is kept verbatim."""
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return _build(doc_id, [(page_number, text)], source_kind, sha, metadata)


def _read_bytes(src: str | Path | bytes | BinaryIO) -> bytes:
    if isinstance(src, (bytes, bytearray)):
        return bytes(src)
    if isinstance(src, (str, Path)):
        return Path(src).read_bytes()
    return src.read()


def extract_pdf(src: str | Path | bytes | BinaryIO, doc_id: str | None = None, use_pdfminer_fallback: bool = True) -> ExtractedDocument:
    """Extract page-indexed text from a PDF with pypdf (pdfminer.six fallback for empty pages)."""
    from pypdf import PdfReader

    data = _read_bytes(src)
    sha = hashlib.sha256(data).hexdigest()
    if doc_id is None:
        doc_id = Path(src).stem if isinstance(src, (str, Path)) else f"pdf_{sha[:12]}"
    reader = PdfReader(io.BytesIO(data))
    texts: list[str] = []
    for page in reader.pages:
        try:
            t = page.extract_text() or ""
        except Exception:  # pragma: no cover - malformed page
            t = ""
        texts.append(t)
    if use_pdfminer_fallback and texts and not any(t.strip() for t in texts):
        try:  # pragma: no cover - only for PDFs pypdf cannot decode
            from pdfminer.high_level import extract_text as pm_extract

            texts = [pm_extract(io.BytesIO(data), page_numbers=[i]) or "" for i in range(len(texts))]
        except Exception:
            pass
    return _build(doc_id, [(i + 1, t) for i, t in enumerate(texts)], "pdf", sha, {"n_pages": len(texts)})


# --------------------------------------------------------------------------- span lookup
def _normalize_with_map(s: str, casefold: bool = True) -> tuple[str, list[int]]:
    """Collapse whitespace runs to one space (and casefold); return mapping to original indices."""
    out: list[str] = []
    idx: list[int] = []
    prev_space = False
    for i, ch in enumerate(s):
        if ch.isspace():
            if prev_space:
                continue
            out.append(" ")
            idx.append(i)
            prev_space = True
        else:
            c = ch.lower() if casefold else ch
            # map typographic dashes/quotes to ASCII so extracted quotes still match
            c = {"\u2013": "-", "\u2014": "-", "\u2212": "-", "\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u00a0": " "}.get(c, c)
            out.append(c)
            idx.append(i)
            prev_space = False
    return "".join(out), idx


def find_span(doc: ExtractedDocument, quote: str, start_hint: int = 0) -> SpanLocation | None:
    """Locate ``quote`` in the document; exact match first, then whitespace/case-insensitive."""
    full = doc.full_text
    if not quote:
        return None
    pos = full.find(quote, start_hint)
    if pos < 0 and start_hint:
        pos = full.find(quote)
    if pos >= 0:
        return doc.locate(pos, pos + len(quote))
    nf, fmap = _normalize_with_map(full)
    nq, _ = _normalize_with_map(quote.strip())
    if not nq:
        return None
    npos = nf.find(nq)
    if npos < 0:
        return None
    start = fmap[npos]
    end = fmap[npos + len(nq) - 1] + 1
    loc = doc.locate(start, end)
    loc.exact = False
    return loc


def find_in_text(text: str, quote: str) -> tuple[int, int] | None:
    """Offsets of ``quote`` within ``text`` (exact, then whitespace/case-insensitive)."""
    doc = extract_text_document(text, "_tmp")
    loc = find_span(doc, quote)
    return (loc.start_char, loc.end_char) if loc else None


# --------------------------------------------------------------------------- chunking
_SENT_END = re.compile(r"(?<=[.;:!?])\s+(?=[A-Z(\[0-9])")


def chunk_document(doc: ExtractedDocument, max_chars: int = 900, overlap_sentences: int = 0) -> list[Passage]:
    """Split each page into sentence-aligned passages (never crossing page boundaries).

    Passage text is always an exact slice ``full_text[start_char:end_char]``.
    """
    passages: list[Passage] = []
    for page in doc.pages:
        text = page.text
        if not text.strip():
            continue
        bounds = [0] + [m.end() for m in _SENT_END.finditer(text)] + [len(text)]
        sents = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1) if bounds[i] < bounds[i + 1]]
        i = 0
        while i < len(sents):
            s0 = sents[i][0]
            j = i
            while j + 1 < len(sents) and sents[j + 1][1] - s0 <= max_chars:
                j += 1
            e = sents[j][1]
            # trim surrounding whitespace while keeping exact-slice property
            while s0 < e and text[s0].isspace():
                s0 += 1
            while e > s0 and text[e - 1].isspace():
                e -= 1
            if e > s0:
                k = len(passages)
                passages.append(Passage(
                    passage_id=f"{doc.doc_id}__p{page.page_number}_{k:04d}",
                    doc_id=doc.doc_id,
                    page_number=page.page_number,
                    start_char=page.start + s0,
                    end_char=page.start + e,
                    page_start_char=s0,
                    page_end_char=e,
                    text=text[s0:e],
                ))
            nxt = j + 1 - overlap_sentences
            i = nxt if nxt > i else j + 1
    return passages


# --------------------------------------------------------------------------- persistence
def persist_document(session, doc: ExtractedDocument, application_number: str | None = None, brand_name: str = "",
                     doc_type: str = "", title: str = "", section_field: str = "", source_path: str = "",
                     passages: list[Passage] | None = None, max_chars: int = 900):
    """Store a document and its passage spans. Returns the ``ReviewDocument`` row."""
    from ..db.models import Application, ReviewDocument, SourceSpan
    from sqlalchemy import select

    app = None
    if application_number:
        app = session.scalar(select(Application).where(Application.application_number == application_number))
        if app is None:
            app = Application(application_number=application_number, brand_name=brand_name or "")
            session.add(app)
            session.flush()
    existing = session.scalar(select(ReviewDocument).where(ReviewDocument.doc_id == doc.doc_id))
    if existing is not None:  # re-ingest: detach dependants from old spans, then replace
        from sqlalchemy import update

        from ..db.models import AuditLog, ToxFinding

        old_ids = [sp.id for sp in existing.spans]
        if old_ids:
            session.execute(update(ToxFinding).where(ToxFinding.source_span_id.in_(old_ids)).values(source_span_id=None))
            session.execute(update(AuditLog).where(AuditLog.source_span_id.in_(old_ids)).values(source_span_id=None))
        session.delete(existing)
        session.flush()
    rd = ReviewDocument(
        doc_id=doc.doc_id, application=app, doc_type=doc_type, title=title or doc.doc_id,
        source_kind=doc.source_kind, section_field=section_field, source_path=source_path,
        sha256=doc.sha256, n_pages=doc.n_pages, page_offsets_json=json.dumps(doc.page_offsets()),
        full_text=doc.full_text,
    )
    session.add(rd)
    session.flush()
    for p in (passages if passages is not None else chunk_document(doc, max_chars=max_chars)):
        session.add(SourceSpan(
            document_id=rd.id, doc_id=doc.doc_id, passage_id=p.passage_id, span_kind="passage",
            page_number=p.page_number, start_char=p.start_char, end_char=p.end_char,
            page_start_char=p.page_start_char, page_end_char=p.page_end_char, text=p.text,
        ))
    session.flush()
    return rd


def add_quote_span(session, review_document, doc: ExtractedDocument, quote: str, span_kind: str = "quote"):
    """Locate ``quote`` in ``doc`` and store it as a SourceSpan (None if not found)."""
    from ..db.models import SourceSpan

    loc = find_span(doc, quote)
    if loc is None:
        return None
    span = SourceSpan(
        document_id=review_document.id, doc_id=doc.doc_id, passage_id=None, span_kind=span_kind,
        page_number=loc.page_number, start_char=loc.start_char, end_char=loc.end_char,
        page_start_char=loc.page_start_char, page_end_char=loc.page_end_char, text=loc.text,
    )
    session.add(span)
    session.flush()
    return span


def document_from_row(review_document) -> ExtractedDocument:
    """Rebuild an :class:`ExtractedDocument` (with identical offsets) from a stored row."""
    full = review_document.full_text or ""
    offs = review_document.page_offsets or [[1, 0, len(full)]]
    pages = [PageText(int(n), full[s:e], int(s), int(e)) for n, s, e in offs]
    return ExtractedDocument(doc_id=review_document.doc_id, pages=pages, source_kind=review_document.source_kind,
                             sha256=review_document.sha256)


# --------------------------------------------------------------------------- tiny PDF writer
def _pdf_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_simple_pdf(pages: list[list[str]] | list[str]) -> bytes:
    """Write a minimal, valid multi-page PDF (Helvetica, one text line per entry).

    Dependency-free; used for tests and demos. ``pages`` is a list of pages, each a list of
    lines (a plain string is treated as a single line). Only Latin-1 text is supported.
    """
    norm_pages = [[p] if isinstance(p, str) else list(p) for p in pages]
    objs: list[bytes] = []
    n = len(norm_pages)
    # object numbering: 1 catalog, 2 pages, 3 font, then (page, content) pairs
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode())
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    for i, lines in enumerate(norm_pages):
        content_lines = ["BT", "/F1 11 Tf", "14 TL", "72 740 Td"]
        for j, line in enumerate(lines):
            content_lines.append(f"({_pdf_escape(line)}) Tj")
            if j < len(lines) - 1:
                content_lines.append("T*")
        content_lines.append("ET")
        stream = "\n".join(content_lines).encode("latin-1")
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>".encode())
        objs.append(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for k, body in enumerate(objs, start=1):
        offsets.append(out.tell())
        out.write(f"{k} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objs) + 1}\n".encode())
    out.write(b"0000000000 65535 f \n")
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()
