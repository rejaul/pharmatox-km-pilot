import json

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from pharmtox_km.db.models import (
    Application, AuditLog, EmbeddingType, MeetingMinute, MinuteActionItem, MinuteDecision, ReviewDocument, SourceSpan,
    ToxFinding,
)
from pharmtox_km.db.session import get_database_url, is_postgres, make_engine, init_db, session_scope, vector_backend


def test_database_url_resolution(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert get_database_url().startswith("sqlite:///")
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@h:5432/db")
    assert get_database_url() == "postgresql+psycopg://u:p@h:5432/db"
    assert is_postgres(get_database_url())
    assert get_database_url("sqlite://") == "sqlite://"


def test_in_memory_engine_and_vector_fallback():
    eng = init_db(make_engine("sqlite:///:memory:"))
    assert vector_backend(eng) == "json"
    with session_scope(eng) as s:
        app = Application(application_number="NDA000001", brand_name="X")
        s.add(app)
    with session_scope(eng) as s:
        assert s.scalar(select(Application.brand_name)) == "X"


def test_embedding_type_postgres_dialect_is_guarded():
    from sqlalchemy.dialects import postgresql, sqlite
    from pharmtox_km.db import models

    impl_pg = EmbeddingType().load_dialect_impl(postgresql.dialect())
    impl_sq = EmbeddingType().load_dialect_impl(sqlite.dialect())
    from sqlalchemy import JSON

    assert isinstance(impl_sq, JSON)
    if models.HAS_PGVECTOR:
        assert type(impl_pg).__name__.upper() == "VECTOR"
    else:
        assert isinstance(impl_pg, JSON)


def test_full_graph_roundtrip(session):
    app = Application(application_number="NDA215866", brand_name="DEMO")
    doc = ReviewDocument(doc_id="d1", application=app, full_text="abc NOAEL 5 mg/kg", page_offsets_json="[[1,0,17]]")
    session.add_all([app, doc])
    session.flush()
    span = SourceSpan(document_id=doc.id, doc_id="d1", passage_id="d1__0", page_number=1, start_char=4, end_char=17,
                      text=doc.full_text[4:17], embedding=[0.1, 0.2, 0.3])
    session.add(span)
    session.flush()
    f = ToxFinding(application=app, species="rat", noael_value=5.0, noael_unit="mg/kg", loael_value=15.0, dose_value=5.0,
                   dose_unit="mg/kg", dose_role="NOAEL", exposure_basis="AUC", source_span_id=span.id,
                   target_organs_json=json.dumps(["liver"]))
    session.add(f)
    mm = MeetingMinute(application=app, title="T", attendees_json='["A"]')
    mm.decisions.append(MinuteDecision(text="agreed", source_span=span))
    mm.action_items.append(MinuteActionItem(description="do x", owner="A"))
    session.add(mm)
    session.add(AuditLog(action="audit", status="VERIFIED"))
    session.commit()
    got = session.scalar(select(ToxFinding))
    assert got.provenance.text == "NOAEL 5 mg/kg"
    assert got.loael_value == 15.0 and got.dose_role == "NOAEL" and got.exposure_basis == "AUC"
    assert got.target_organs == ["liver"]
    assert got.to_dict()["application_number"] == "NDA215866"
    assert session.scalar(select(SourceSpan)).embedding == pytest.approx([0.1, 0.2, 0.3])
    m = session.scalar(select(MeetingMinute))
    assert m.attendees == ["A"] and m.decisions[0].source_span.passage_id == "d1__0"


def test_unique_application_number(session):
    session.add_all([Application(application_number="NDA1"), Application(application_number="NDA1")])
    with pytest.raises(IntegrityError):
        session.flush()


def test_sqlite_foreign_keys_enforced(session):
    session.add(ToxFinding(application_id=999, species="rat"))
    with pytest.raises(IntegrityError):
        session.flush()
