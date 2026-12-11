"""SQLAlchemy 2.0 relational (+ optional vector) schema for FDA Pharm/Tox knowledge management.

Design notes
------------
* Every extracted object (toxicity finding, meeting decision, action item) points to a
  :class:`SourceSpan` row, which records ``(doc_id, page_number, start_char, end_char, text)``.
  ``start_char``/``end_char`` are *global* offsets into ``ReviewDocument.full_text``;
  ``page_start_char``/``page_end_char`` are offsets within the page text.
* Embeddings use :class:`EmbeddingType`, which maps to ``pgvector.sqlalchemy.Vector`` on
  PostgreSQL when the optional ``pgvector`` package is importable, and to a JSON list of
  floats everywhere else (SQLite, or PostgreSQL without pgvector).
"""
from __future__ import annotations

import json
import os
from datetime import date, datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator

try:  # optional production dependency
    from pgvector.sqlalchemy import Vector as _PgVector  # type: ignore

    HAS_PGVECTOR = True
except Exception:  # pragma: no cover - depends on optional package
    _PgVector = None
    HAS_PGVECTOR = False


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _embed_dim() -> int | None:
    raw = os.environ.get("PHARMTOX_EMBED_DIM", "").strip()
    return int(raw) if raw.isdigit() else None


class EmbeddingType(TypeDecorator):
    """Dialect-aware embedding column: pgvector ``vector`` on PostgreSQL, JSON elsewhere."""

    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect):  # noqa: D401
        if dialect.name == "postgresql" and HAS_PGVECTOR:
            return dialect.type_descriptor(_PgVector(_embed_dim()))
        return dialect.type_descriptor(JSON())

    def process_bind_param(self, value: Any, dialect):
        if value is None:
            return None
        vec = [float(x) for x in list(value)]
        return vec

    def process_result_value(self, value: Any, dialect):
        if value is None:
            return None
        if isinstance(value, str):  # some drivers return JSON text
            value = json.loads(value)
        return [float(x) for x in list(value)]


class Base(DeclarativeBase):
    pass


class Application(Base):
    __tablename__ = "applications"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    application_number: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    brand_name: Mapped[str] = mapped_column(String(128), default="")
    generic_name: Mapped[str] = mapped_column(String(256), default="")
    sponsor: Mapped[str] = mapped_column(String(256), default="")
    therapeutic_area: Mapped[str] = mapped_column(String(128), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    documents: Mapped[list["ReviewDocument"]] = relationship(back_populates="application", cascade="all, delete-orphan")
    findings: Mapped[list["ToxFinding"]] = relationship(back_populates="application", cascade="all, delete-orphan")
    minutes: Mapped[list["MeetingMinute"]] = relationship(back_populates="application")


class ReviewDocument(Base):
    """A source document: review PDF, openFDA label section, or captured meeting notes."""

    __tablename__ = "review_documents"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    doc_id: Mapped[str] = mapped_column(String(160), unique=True, index=True)
    application_id: Mapped[int | None] = mapped_column(ForeignKey("applications.id"), nullable=True, index=True)
    doc_type: Mapped[str] = mapped_column(String(64), default="")
    title: Mapped[str] = mapped_column(String(512), default="")
    source_kind: Mapped[str] = mapped_column(String(32), default="text")  # pdf | text | openfda_label | minutes
    section_field: Mapped[str] = mapped_column(String(128), default="")
    source_path: Mapped[str] = mapped_column(String(1024), default="")
    sha256: Mapped[str] = mapped_column(String(64), default="")
    n_pages: Mapped[int] = mapped_column(Integer, default=1)
    page_offsets_json: Mapped[str] = mapped_column(Text, default="[]")  # [[page_number, start, end], ...]
    full_text: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    application: Mapped[Application | None] = relationship(back_populates="documents")
    spans: Mapped[list["SourceSpan"]] = relationship(back_populates="document", cascade="all, delete-orphan")

    @property
    def page_offsets(self) -> list[list[int]]:
        return json.loads(self.page_offsets_json or "[]")


class SourceSpan(Base):
    """Exact provenance span. ``start_char``/``end_char`` index ``ReviewDocument.full_text``."""

    __tablename__ = "source_spans"
    __table_args__ = (UniqueConstraint("passage_id", name="uq_source_spans_passage_id"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("review_documents.id"), index=True)
    doc_id: Mapped[str] = mapped_column(String(160), index=True)
    passage_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    span_kind: Mapped[str] = mapped_column(String(32), default="passage")  # passage | quote | minute_item
    page_number: Mapped[int] = mapped_column(Integer, default=1)
    start_char: Mapped[int] = mapped_column(Integer)
    end_char: Mapped[int] = mapped_column(Integer)
    page_start_char: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page_end_char: Mapped[int | None] = mapped_column(Integer, nullable=True)
    text: Mapped[str] = mapped_column(Text, default="")
    embedding: Mapped[list[float] | None] = mapped_column(EmbeddingType(), nullable=True)
    embedding_model: Mapped[str] = mapped_column(String(128), default="")

    document: Mapped[ReviewDocument] = relationship(back_populates="spans")


class MeetingMinute(Base):
    __tablename__ = "meeting_minutes"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    application_id: Mapped[int | None] = mapped_column(ForeignKey("applications.id"), nullable=True, index=True)
    document_id: Mapped[int | None] = mapped_column(ForeignKey("review_documents.id"), nullable=True)
    title: Mapped[str] = mapped_column(String(512), default="")
    meeting_type: Mapped[str] = mapped_column(String(64), default="")
    meeting_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    attendees_json: Mapped[str] = mapped_column(Text, default="[]")
    raw_text: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    application: Mapped[Application | None] = relationship(back_populates="minutes")
    document: Mapped[ReviewDocument | None] = relationship()
    decisions: Mapped[list["MinuteDecision"]] = relationship(back_populates="minute", cascade="all, delete-orphan")
    action_items: Mapped[list["MinuteActionItem"]] = relationship(back_populates="minute", cascade="all, delete-orphan")

    @property
    def attendees(self) -> list[str]:
        return json.loads(self.attendees_json or "[]")


class MinuteDecision(Base):
    __tablename__ = "minute_decisions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    minute_id: Mapped[int] = mapped_column(ForeignKey("meeting_minutes.id"), index=True)
    text: Mapped[str] = mapped_column(Text)
    source_span_id: Mapped[int | None] = mapped_column(ForeignKey("source_spans.id"), nullable=True)

    minute: Mapped[MeetingMinute] = relationship(back_populates="decisions")
    source_span: Mapped[SourceSpan | None] = relationship()


class MinuteActionItem(Base):
    __tablename__ = "minute_action_items"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    minute_id: Mapped[int] = mapped_column(ForeignKey("meeting_minutes.id"), index=True)
    description: Mapped[str] = mapped_column(Text)
    owner: Mapped[str] = mapped_column(String(256), default="")
    due_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    due_text: Mapped[str] = mapped_column(String(128), default="")
    status: Mapped[str] = mapped_column(String(32), default="OPEN")
    source_span_id: Mapped[int | None] = mapped_column(ForeignKey("source_spans.id"), nullable=True)

    minute: Mapped[MeetingMinute] = relationship(back_populates="action_items")
    source_span: Mapped[SourceSpan | None] = relationship()


class ToxFinding(Base):
    __tablename__ = "tox_findings"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    application_id: Mapped[int] = mapped_column(ForeignKey("applications.id"), index=True)
    study_id: Mapped[str] = mapped_column(String(64), default="")
    species: Mapped[str] = mapped_column(String(64))
    species_text: Mapped[str] = mapped_column(String(128), default="")
    route: Mapped[str] = mapped_column(String(64), default="")
    duration_weeks: Mapped[float | None] = mapped_column(Float, nullable=True)
    noael_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    noael_unit: Mapped[str] = mapped_column(String(32), default="")
    loael_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    dose_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    dose_unit: Mapped[str] = mapped_column(String(32), default="")
    dose_role: Mapped[str] = mapped_column(String(32), default="")  # NOAEL | LOAEL | effect_dose | no_effect_dose
    exposure_margin: Mapped[float | None] = mapped_column(Float, nullable=True)
    exposure_basis: Mapped[str] = mapped_column(String(32), default="")  # AUC | BSA | Cmax | mg/m2 | dose | ""
    target_organs_json: Mapped[str] = mapped_column(Text, default="[]")
    source_page: Mapped[int] = mapped_column(Integer, default=1)
    source_span: Mapped[str] = mapped_column(Text, default="")  # verbatim supporting quote (legacy field)
    source_span_id: Mapped[int | None] = mapped_column(ForeignKey("source_spans.id"), nullable=True, index=True)
    passage_id: Mapped[str] = mapped_column(String(200), default="")
    extraction_method: Mapped[str] = mapped_column(String(64), default="")  # gold | mock | ollama:<model> | manual
    audit_status: Mapped[str] = mapped_column(String(32), default="PENDING")  # PENDING | VERIFIED | UNVERIFIED
    reviewer_note: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, onupdate=_utcnow)

    application: Mapped[Application] = relationship(back_populates="findings")
    provenance: Mapped[SourceSpan | None] = relationship()

    @property
    def target_organs(self) -> list[str]:
        return json.loads(self.target_organs_json or "[]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "application_number": self.application.application_number if self.application else None,
            "study_id": self.study_id,
            "species": self.species,
            "species_text": self.species_text,
            "route": self.route,
            "duration_weeks": self.duration_weeks,
            "noael_value": self.noael_value,
            "noael_unit": self.noael_unit,
            "loael_value": self.loael_value,
            "dose_value": self.dose_value,
            "dose_unit": self.dose_unit,
            "dose_role": self.dose_role,
            "exposure_margin": self.exposure_margin,
            "exposure_basis": self.exposure_basis,
            "target_organs": self.target_organs,
            "source_page": self.source_page,
            "quote": self.source_span,
            "source_span_id": self.source_span_id,
            "passage_id": self.passage_id,
            "extraction_method": self.extraction_method,
            "audit_status": self.audit_status,
            "reviewer_note": self.reviewer_note,
        }


class AuditLog(Base):
    __tablename__ = "audit_logs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    finding_id: Mapped[int | None] = mapped_column(ForeignKey("tox_findings.id"), nullable=True, index=True)
    source_span_id: Mapped[int | None] = mapped_column(ForeignKey("source_spans.id"), nullable=True)
    entity_type: Mapped[str] = mapped_column(String(64), default="tox_finding")
    action: Mapped[str] = mapped_column(String(64), default="audit")  # audit | create | update | ingest
    status: Mapped[str] = mapped_column(String(32), default="")
    unsupported_claim_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    flagged_fields_json: Mapped[str] = mapped_column(Text, default="[]")
    details_json: Mapped[str] = mapped_column(Text, default="{}")
    actor: Mapped[str] = mapped_column(String(128), default="system")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


__all__ = [
    "Base", "Application", "ReviewDocument", "SourceSpan", "MeetingMinute", "MinuteDecision",
    "MinuteActionItem", "ToxFinding", "AuditLog", "EmbeddingType", "HAS_PGVECTOR",
]
