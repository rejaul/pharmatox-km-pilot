"""FastAPI backend for pharmtox-km-copilot.

Endpoints
---------
GET  /health                         service + DB status
POST /ingest                         multipart: ``file`` (PDF or text) or ``text`` form field -> document + spans
GET  /documents, /documents/{doc_id} stored documents with spans (provenance)
POST /query                          TOI-RAG retrieval + extraction + audit (optionally persisted)
POST /minutes                        JSON {text, ...} -> parsed + stored minutes;  POST /minutes/upload (multipart)
GET  /minutes                        list stored minutes with decisions/action items
GET  /precedents                     cross-NDA precedent search (organ / species / duration / dose_role)
POST /audit                          audit a submitted finding against span text / span_id / passage_id
GET  /findings, PUT /findings/{id}   list / edit (re-audited) structured findings
"""
from __future__ import annotations

from datetime import date
from typing import Any, Iterator, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import text as sql_text
from sqlalchemy.orm import Session

from .. import __version__, services
from ..db.session import get_database_url, get_engine, make_sessionmaker, vector_backend


class QueryRequest(BaseModel):
    query: str
    application_number: str | None = None
    top_k: int = Field(5, ge=1, le=50)
    provider: Literal["mock", "ollama"] = "mock"
    model: str | None = None
    mode: Literal["free", "schema"] = "schema"
    audit: bool = True
    drop_unverified: bool = False
    persist: bool = False


class MinutesRequest(BaseModel):
    text: str
    application_number: str | None = None
    title: str = ""
    meeting_date: date | None = None


class AuditRequest(BaseModel):
    finding: dict[str, Any]
    span_text: str | None = None
    span_id: int | None = None
    passage_id: str | None = None


class FindingUpdate(BaseModel):
    changes: dict[str, Any]
    actor: str = "reviewer"


def create_app(database_url: str | None = None) -> FastAPI:
    app = FastAPI(title="pharmtox-km-copilot", version=__version__)
    engine = get_engine(database_url)
    sm = make_sessionmaker(engine)
    app.state.engine = engine

    def get_session() -> Iterator[Session]:
        s = sm()
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()

    @app.get("/health")
    def health() -> dict[str, str]:
        try:
            with engine.connect() as c:
                c.execute(sql_text("SELECT 1"))
            db = "ok"
        except Exception as exc:  # pragma: no cover
            db = f"error: {exc}"
        return {"status": "ok", "version": __version__, "database": db, "dialect": engine.dialect.name,
                "vector_backend": vector_backend(engine), "database_url": get_database_url(database_url).split("@")[-1]}

    @app.post("/ingest")
    async def ingest(file: UploadFile | None = File(None), text: str | None = Form(None),
                     application_number: str | None = Form(None), brand_name: str = Form(""), doc_type: str = Form(""),
                     doc_id: str | None = Form(None), section_field: str = Form(""), page_number: int = Form(1),
                     s: Session = Depends(get_session)):
        if file is None and not text:
            raise HTTPException(422, "provide a file or a text field")
        content = await file.read() if file is not None else None
        try:
            return services.ingest(s, content=content, text=text if file is None else None,
                                   filename=file.filename if file is not None else "", application_number=application_number,
                                   brand_name=brand_name, doc_type=doc_type, doc_id=doc_id, section_field=section_field,
                                   page_number=page_number)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/documents")
    def documents(application_number: str | None = None, s: Session = Depends(get_session)):
        return services.list_documents(s, application_number)

    @app.get("/documents/{doc_id}")
    def document(doc_id: str, s: Session = Depends(get_session)):
        d = services.get_document(s, doc_id)
        if d is None:
            raise HTTPException(404, "document not found")
        return d

    @app.post("/query")
    def query(req: QueryRequest, s: Session = Depends(get_session)):
        return services.run_query(s, req.query, req.application_number, req.top_k, req.provider, req.mode, req.model,
                                  req.audit, req.drop_unverified, req.persist)

    @app.post("/minutes")
    def minutes_post(req: MinutesRequest, s: Session = Depends(get_session)):
        return services.store_minutes(s, req.text, req.application_number, req.title, req.meeting_date)

    @app.post("/minutes/upload")
    async def minutes_upload(file: UploadFile = File(...), application_number: str | None = Form(None),
                             title: str = Form(""), s: Session = Depends(get_session)):
        raw = (await file.read()).decode("utf-8", errors="replace")
        return services.store_minutes(s, raw, application_number, title or file.filename or "")

    @app.get("/minutes")
    def minutes_get(application_number: str | None = None, s: Session = Depends(get_session)):
        return services.list_minutes(s, application_number)

    @app.get("/precedents")
    def precedents(organ: str | None = None, species: str | None = None,
                   min_duration_weeks: float | None = Query(None, ge=0), max_duration_weeks: float | None = Query(None, ge=0),
                   dose_role: str | None = None, exclude_application: str | None = None, limit: int = Query(200, ge=1, le=2000),
                   s: Session = Depends(get_session)):
        return services.search_precedents(s, organ, species, min_duration_weeks, max_duration_weeks, dose_role,
                                          exclude_application, limit)

    @app.post("/audit")
    def audit(req: AuditRequest, s: Session = Depends(get_session)):
        try:
            return services.audit_submission(s, req.finding, req.span_text, req.span_id, req.passage_id)
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/findings")
    def findings(application_number: str | None = None, s: Session = Depends(get_session)):
        return services.list_findings(s, application_number)

    @app.put("/findings/{finding_id}")
    def update(finding_id: int, req: FindingUpdate, s: Session = Depends(get_session)):
        try:
            return services.update_finding(s, finding_id, req.changes, req.actor)
        except KeyError as exc:
            raise HTTPException(404, "finding not found") from exc

    @app.get("/applications")
    def applications(s: Session = Depends(get_session)):
        return services.list_applications(s)

    return app


app = create_app()
