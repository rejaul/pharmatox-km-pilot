import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)  # legacy tests use repo-relative paths
_TMP = Path(tempfile.mkdtemp(prefix="pharmtox_test_"))
# keep module-level app creation (pharmtox_km.api.main) away from the real data/processed DB
os.environ.setdefault("DATABASE_URL", f"sqlite:///{(_TMP / 'session_default.db').as_posix()}")

FIXTURE = ROOT / "tests" / "fixtures" / "synthetic_corpus"


@pytest.fixture()
def db_url(tmp_path):
    return f"sqlite:///{(tmp_path / 'test.db').as_posix()}"


@pytest.fixture()
def engine(db_url):
    from pharmtox_km.db.session import init_db, make_engine

    eng = init_db(make_engine(db_url))
    yield eng
    eng.dispose()


@pytest.fixture()
def session(engine):
    from pharmtox_km.db.session import make_sessionmaker

    s = make_sessionmaker(engine)()
    yield s
    s.close()


@pytest.fixture(scope="session")
def fixture_paths():
    return {"passages": str(FIXTURE / "corpus_passages.csv"), "sections": str(FIXTURE / "corpus_sections.csv"),
            "silver": str(FIXTURE / "silver_findings.csv")}
