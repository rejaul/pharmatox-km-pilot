import importlib.util
from pathlib import Path

from sqlalchemy import select

from pharmtox_km.db.models import AuditLog, SourceSpan, ToxFinding
from pharmtox_km.db.session import get_engine, session_scope

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location("fetch_project2_data", ROOT / "scripts" / "fetch_project2_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_offline_demo_populates_db(db_url):
    mod = _load_script()
    counts = mod.populate_offline_demo(db_url)
    assert counts == {"applications": 2, "documents": 2, "findings": 2, "verified": 2}
    mod.populate_offline_demo(db_url)  # idempotent
    with session_scope(get_engine(db_url)) as s:
        fs = s.scalars(select(ToxFinding)).all()
        assert len(fs) == 2 and all(f.audit_status == "VERIFIED" for f in fs)
        f = next(x for x in fs if x.application.application_number == "NDA215866")
        assert f.noael_value == 0.5 and f.provenance.page_number == 42
        assert f.provenance.text.startswith("In the 26-week")
        assert s.query(AuditLog).count() >= 2 and s.query(SourceSpan).count() == 2


def test_highlight_helper():
    import sys

    sys.argv = ["app.py"]
    from pharmtox_km.ui.app import highlight

    html = highlight("abc <NOAEL> def", [(4, 11, "#ff0"), (5, 8, "#0ff")])
    assert '<mark style="background:#ff0;padding:0 1px">&lt;NOAEL&gt;</mark>' in html
    assert html.startswith("abc ") and html.endswith(" def")


def test_streamlit_workbench_renders(db_url, monkeypatch):
    from streamlit.testing.v1 import AppTest

    _load_script().populate_offline_demo(db_url)
    monkeypatch.setenv("DATABASE_URL", db_url)
    at = AppTest.from_file(str(ROOT / "src" / "pharmtox_km" / "ui" / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    assert any("Structured findings" in h.value for h in at.subheader)
    assert len(at.markdown) > 0
