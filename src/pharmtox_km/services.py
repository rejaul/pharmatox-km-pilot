"""Service layer shared by the FastAPI backend and the Streamlit workbench."""
from __future__ import annotations

import json
import re
from datetime import date
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .db.models import Application, AuditLog, MeetingMinute, ReviewDocument, SourceSpan, ToxFinding
from .genai.extractor import Extractor, get_provider
from .genai.hallucination_auditor import canonical_species, verify_finding_against_span
from .genai.toi_rag import TOI_DICTIONARY, HybridTOIRetriever, get_dense_backend, match_concepts
from .ingestion.minute_capture import minute_to_dict, parse_minutes, persist_minutes
from .ingestion.pdf_provenance import extract_pdf, extract_text_document, persist_document


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s or "").strip("_") or "doc"


# --------------------------------------------------------------------------- ingestion
def ingest(session: Session, *, content: bytes | None = None, text: str | None = None, filename: str = "",
           application_number: str | None = None, brand_name: str = "", doc_type: str = "", doc_id: str | None = None,
           section_field: str = "", page_number: int = 1, max_chars: int = 900) -> dict:
    """Ingest a PDF (bytes starting with %PDF) or plain text into the DB with passage spans."""
    if content is not None and content[:4] == b"%PDF":
        base = doc_id or f"{application_number or 'doc'}__{_slug(filename.rsplit('.', 1)[0] if filename else 'pdf')}"
        doc = extract_pdf(content, base)
    else:
        if text is None:
            if content is None:
                raise ValueError("provide a PDF/text file or text")
            text = content.decode("utf-8", errors="replace")
        base = doc_id or f"{application_number or 'doc'}__{_slug(section_field or (filename.rsplit('.', 1)[0] if filename else 'text'))}"
        doc = extract_text_document(text, base, page_number=page_number)
    rd = persist_document(session, doc, application_number=application_number, brand_name=brand_name, doc_type=doc_type,
                          section_field=section_field, source_path=filename, max_chars=max_chars)
    session.add(AuditLog(entity_type="review_document", action="ingest", status="OK",
                         details_json=json.dumps({"doc_id": rd.doc_id, "n_pages": rd.n_pages, "sha256": rd.sha256})))
    _RETRIEVERS.clear()
    return {"doc_id": rd.doc_id, "document_pk": rd.id, "source_kind": rd.source_kind, "n_pages": rd.n_pages,
            "n_spans": len(rd.spans), "application_number": application_number}


def get_document(session: Session, doc_id: str) -> dict | None:
    rd = session.scalar(select(ReviewDocument).where(ReviewDocument.doc_id == doc_id))
    if rd is None:
        return None
    return {"doc_id": rd.doc_id, "title": rd.title, "source_kind": rd.source_kind, "n_pages": rd.n_pages,
            "application_number": rd.application.application_number if rd.application else None,
            "full_text": rd.full_text, "page_offsets": rd.page_offsets,
            "spans": [span_to_dict(sp) for sp in rd.spans]}


def list_documents(session: Session, application_number: str | None = None) -> list[dict]:
    q = select(ReviewDocument).order_by(ReviewDocument.id)
    if application_number:
        q = q.join(Application).where(Application.application_number == application_number)
    return [{"doc_id": d.doc_id, "title": d.title, "source_kind": d.source_kind, "n_pages": d.n_pages,
             "application_number": d.application.application_number if d.application else None}
            for d in session.scalars(q).all()]


def span_to_dict(sp: SourceSpan) -> dict:
    return {"span_id": sp.id, "doc_id": sp.doc_id, "passage_id": sp.passage_id, "span_kind": sp.span_kind,
            "page_number": sp.page_number, "start_char": sp.start_char, "end_char": sp.end_char,
            "page_start_char": sp.page_start_char, "page_end_char": sp.page_end_char, "text": sp.text}


# --------------------------------------------------------------------------- retrieval + extraction
_RETRIEVERS: dict[tuple, tuple[HybridTOIRetriever, dict[str, SourceSpan]]] = {}


def load_passages(session: Session) -> list[dict]:
    rows = session.execute(
        select(SourceSpan, ReviewDocument, Application)
        .join(ReviewDocument, SourceSpan.document_id == ReviewDocument.id)
        .outerjoin(Application, ReviewDocument.application_id == Application.id)
        .where(SourceSpan.span_kind == "passage")
        .order_by(SourceSpan.id)
    ).all()
    return [{"passage_id": sp.passage_id, "text": sp.text, "doc_id": sp.doc_id, "span_id": sp.id,
             "page_number": sp.page_number, "start_char": sp.start_char, "end_char": sp.end_char,
             "application_number": app.application_number if app else ""} for sp, rd, app in rows]


def get_retriever(session: Session, embed_backend: str = "auto") -> tuple[HybridTOIRetriever | None, list[dict]]:
    n, mx = session.execute(select(func.count(SourceSpan.id), func.max(SourceSpan.id)).where(SourceSpan.span_kind == "passage")).one()
    key = (str(session.get_bind().url), n, mx, embed_backend)
    passages = load_passages(session)
    if not passages:
        return None, []
    if key not in _RETRIEVERS:
        _RETRIEVERS.clear()
        _RETRIEVERS[key] = (HybridTOIRetriever(get_dense_backend(embed_backend)).fit(passages), {})
    return _RETRIEVERS[key][0], passages


def run_query(session: Session, query: str, application_number: str | None = None, top_k: int = 5,
              provider: str = "mock", mode: str = "schema", model: str | None = None, audit: bool = True,
              drop_unverified: bool = False, persist: bool = False, embed_backend: str = "auto") -> dict:
    retriever, passages = get_retriever(session, embed_backend)
    if retriever is None:
        return {"query": query, "hits": [], "findings": [], "ucr": None, "note": "no passages ingested"}
    hits = retriever.search(query, k=top_k, application_number=application_number)
    by_pid = {p["passage_id"]: p for p in passages}
    hit_passages = [{"passage_id": h.passage_id, "text": h.text} for h in hits]
    prov = get_provider(provider, **({"model": model} if model and provider == "ollama" else {}))
    result = Extractor(prov, mode=mode).extract(hit_passages, query=query) if hit_passages else None
    texts = {h.passage_id: h.text for h in hits}
    findings, checked, flagged = [], 0, 0
    for f in (result.findings if result else []):
        d = f.model_dump()
        if audit:
            rep = verify_finding_against_span(d, texts.get(d["passage_id"], ""), allowed_passage_ids=texts.keys())
            d["audit_status"], d["audit_flags"], d["ucr"] = rep.status, rep.flagged_fields, rep.unsupported_claim_rate
            checked += len(rep.checked_fields)
            flagged += len(rep.flagged_fields)
            if drop_unverified and not rep.verified:
                continue
        pinfo = by_pid.get(d["passage_id"])
        d["span_id"] = pinfo["span_id"] if pinfo else None
        d["page_number"] = pinfo["page_number"] if pinfo else None
        d["application_number"] = pinfo["application_number"] if pinfo else application_number
        findings.append(d)
    if persist:
        for d in findings:
            if d.get("application_number"):
                d["finding_id"] = save_finding(session, d, extraction_method=f"{prov.name}:{prov.model}")["id"]
    return {
        "query": query,
        "application_number": application_number,
        "hits": [{"passage_id": h.passage_id, "score": h.score, "rank": h.rank, "bm25_rank": h.bm25_rank,
                  "dense_rank": h.dense_rank, "doc_id": h.doc_id, "application_number": h.application_number,
                  "span_id": by_pid[h.passage_id]["span_id"], "page_number": by_pid[h.passage_id]["page_number"],
                  "text": h.text} for h in hits],
        "findings": findings,
        "ucr": (flagged / checked) if (audit and checked) else (0.0 if audit else None),
        "provider": prov.name, "model": prov.model, "mode": mode,
        "latency_s": result.latency_s if result else 0.0, "error": result.error if result else "",
    }


# --------------------------------------------------------------------------- findings / audit
def _get_or_create_app(session: Session, application_number: str) -> Application:
    app = session.scalar(select(Application).where(Application.application_number == application_number))
    if app is None:
        app = Application(application_number=application_number)
        session.add(app)
        session.flush()
    return app


def save_finding(session: Session, d: dict, extraction_method: str = "manual") -> dict:
    app = _get_or_create_app(session, d["application_number"])
    span = session.get(SourceSpan, d["span_id"]) if d.get("span_id") else None
    if span is None and d.get("passage_id"):
        span = session.scalar(select(SourceSpan).where(SourceSpan.passage_id == d["passage_id"]))
    role = d.get("dose_role") or ""
    tf = ToxFinding(application=app, study_id=d.get("study_id") or "", species=d.get("species") or "",
                    species_text=d.get("species_text") or "", route=d.get("route") or "", duration_weeks=d.get("duration_weeks"),
                    dose_value=d.get("dose_value"), dose_unit=d.get("dose_unit") or "", dose_role=role,
                    noael_value=d.get("noael_value", d.get("dose_value") if role == "NOAEL" else None),
                    noael_unit=d.get("noael_unit") or (d.get("dose_unit") or "" if role == "NOAEL" else ""),
                    loael_value=d.get("loael_value", d.get("dose_value") if role == "LOAEL" else None),
                    exposure_margin=d.get("exposure_margin"), exposure_basis=d.get("exposure_basis") or "",
                    target_organs_json=json.dumps(d.get("target_organs") or []), source_page=span.page_number if span else 1,
                    source_span=d.get("quote") or "", source_span_id=span.id if span else None,
                    passage_id=(span.passage_id or "") if span else (d.get("passage_id") or ""),
                    extraction_method=extraction_method)
    session.add(tf)
    session.flush()
    audit_stored_finding(session, tf, actor=extraction_method)
    return tf.to_dict()


def _finding_claims(tf: ToxFinding) -> dict:
    d = {"study_id": tf.study_id, "species": tf.species, "duration_weeks": tf.duration_weeks, "dose_value": tf.dose_value,
         "dose_unit": tf.dose_unit, "exposure_margin": tf.exposure_margin, "quote": tf.source_span or None}
    if tf.noael_value is not None and tf.noael_value != tf.dose_value:
        d["noael_value"], d["noael_unit"] = tf.noael_value, tf.noael_unit
    if tf.loael_value is not None and tf.loael_value != tf.dose_value:
        d["loael_value"] = tf.loael_value
    return d


def audit_stored_finding(session: Session, tf: ToxFinding, actor: str = "system") -> dict:
    span_text = tf.provenance.text if tf.provenance is not None else ""
    rep = verify_finding_against_span(_finding_claims(tf), span_text)
    if tf.provenance is None:
        rep.verified = False
        rep.flagged_fields = rep.flagged_fields + ["provenance:missing"]
    tf.audit_status = "VERIFIED" if rep.verified else "UNVERIFIED"
    session.add(AuditLog(finding_id=tf.id, source_span_id=tf.source_span_id, action="audit", status=tf.audit_status,
                         unsupported_claim_rate=rep.unsupported_claim_rate, flagged_fields_json=json.dumps(rep.flagged_fields),
                         actor=actor))
    session.flush()
    return {"finding_id": tf.id, "status": tf.audit_status, "flagged_fields": rep.flagged_fields,
            "unsupported_claim_rate": rep.unsupported_claim_rate}


EDITABLE_FIELDS = {"study_id", "species", "species_text", "route", "duration_weeks", "noael_value", "noael_unit", "loael_value",
                   "dose_value", "dose_unit", "dose_role", "exposure_margin", "exposure_basis", "target_organs",
                   "reviewer_note", "quote"}


def update_finding(session: Session, finding_id: int, changes: dict, actor: str = "reviewer") -> dict:
    tf = session.get(ToxFinding, finding_id)
    if tf is None:
        raise KeyError(finding_id)
    before = tf.to_dict()
    for k, v in changes.items():
        if k not in EDITABLE_FIELDS:
            continue
        if isinstance(v, float) and v != v:  # NaN from data editors
            v = None
        if k == "target_organs":
            tf.target_organs_json = json.dumps(v if isinstance(v, list) else [s.strip() for s in str(v or "").split(";") if s.strip()])
        elif k == "quote":
            tf.source_span = v or ""
        else:
            setattr(tf, k, v)
    session.flush()
    session.add(AuditLog(finding_id=tf.id, action="update", status="EDITED", actor=actor,
                         details_json=json.dumps({"before": before, "changes": changes}, default=str)))
    rep = audit_stored_finding(session, tf, actor=actor)
    return {**tf.to_dict(), "audit": rep}


def list_findings(session: Session, application_number: str | None = None) -> list[dict]:
    q = select(ToxFinding).order_by(ToxFinding.id)
    if application_number:
        q = q.join(Application).where(Application.application_number == application_number)
    return [tf.to_dict() for tf in session.scalars(q).all()]


def audit_submission(session: Session, finding: dict, span_text: str | None = None, span_id: int | None = None,
                     passage_id: str | None = None, actor: str = "api") -> dict:
    span = None
    if span_text is None:
        if span_id is not None:
            span = session.get(SourceSpan, span_id)
        elif passage_id:
            span = session.scalar(select(SourceSpan).where(SourceSpan.passage_id == passage_id))
        if span is None:
            raise LookupError("span not found; provide span_text, span_id or passage_id")
        span_text = span.text
    rep = verify_finding_against_span(finding, span_text)
    session.add(AuditLog(source_span_id=span.id if span else None, entity_type="submitted_finding", action="audit",
                         status=rep.status, unsupported_claim_rate=rep.unsupported_claim_rate,
                         flagged_fields_json=json.dumps(rep.flagged_fields), details_json=json.dumps({"finding": finding}, default=str),
                         actor=actor))
    session.flush()
    return {"status": rep.status, **rep.model_dump(), "span_id": span.id if span else None}


# --------------------------------------------------------------------------- precedents
def _organ_terms(organ: str) -> list[str]:
    concepts = match_concepts(organ, categories={"organ", "endpoint"})
    terms = {organ.lower()}
    for c in concepts:
        terms.update(t.lower() for t in TOI_DICTIONARY[c]["terms"] if len(t) > 2)
    return sorted(terms)


def search_precedents(session: Session, organ: str | None = None, species: str | None = None,
                      min_duration_weeks: float | None = None, max_duration_weeks: float | None = None,
                      dose_role: str | None = None, exclude_application: str | None = None, limit: int = 200) -> list[dict]:
    """Cross-NDA precedent search. Organ matching uses TOI synonyms (e.g. 'liver' finds 'hepatocellular necrosis')."""
    q = select(ToxFinding).join(Application).order_by(Application.application_number, ToxFinding.id)
    if min_duration_weeks is not None:
        q = q.where(ToxFinding.duration_weeks >= min_duration_weeks)
    if max_duration_weeks is not None:
        q = q.where(ToxFinding.duration_weeks <= max_duration_weeks)
    if dose_role:
        q = q.where(ToxFinding.dose_role == dose_role)
    if exclude_application:
        q = q.where(Application.application_number != exclude_application)
    terms = _organ_terms(organ) if organ else []
    want_species = canonical_species(species) if species else None
    out = []
    for tf in session.scalars(q).all():
        if want_species and canonical_species(tf.species) != want_species:
            continue
        if terms:
            hay = " ".join(tf.target_organs + [tf.source_span or ""]).lower()
            if not any(re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", hay) for t in terms):
                continue
        d = tf.to_dict()
        d["brand_name"] = tf.application.brand_name
        if tf.provenance is not None:
            d["provenance"] = span_to_dict(tf.provenance)
        out.append(d)
        if len(out) >= limit:
            break
    return out


# --------------------------------------------------------------------------- minutes
def store_minutes(session: Session, text: str, application_number: str | None = None, title: str = "",
                  meeting_date: date | None = None) -> dict:
    parsed = parse_minutes(text)
    mm = persist_minutes(session, text, parsed, application_number=application_number, title=title, meeting_date=meeting_date)
    return minute_to_dict(mm)


def list_minutes(session: Session, application_number: str | None = None) -> list[dict]:
    q = select(MeetingMinute).order_by(MeetingMinute.id)
    if application_number:
        q = q.join(Application).where(Application.application_number == application_number)
    return [minute_to_dict(m) for m in session.scalars(q).all()]


def list_applications(session: Session) -> list[dict]:
    return [{"application_number": a.application_number, "brand_name": a.brand_name}
            for a in session.scalars(select(Application).order_by(Application.application_number)).all()]


def audit_summary(session: Session, application_number: str | None = None) -> dict[str, Any]:
    fs = list_findings(session, application_number)
    n = len(fs)
    unv = sum(1 for f in fs if f["audit_status"] == "UNVERIFIED")
    return {"n_findings": n, "n_unverified": unv, "unverified_rate": unv / n if n else 0.0}
