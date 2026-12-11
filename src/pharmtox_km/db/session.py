"""Engine/session factory.

``DATABASE_URL`` selects the backend. Default is a local SQLite file
(``sqlite:///data/processed/pharmtox_km.db``). A ``postgresql+psycopg://...`` URL switches to
PostgreSQL; if the optional ``pgvector`` package is installed the ``vector`` extension is
created and :class:`~pharmtox_km.db.models.SourceSpan.embedding` becomes a pgvector column.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from .models import HAS_PGVECTOR, Base

DEFAULT_SQLITE_PATH = Path("data/processed/pharmtox_km.db")


def get_database_url(url: str | None = None) -> str:
    if url:
        return url
    env = os.environ.get("DATABASE_URL", "").strip()
    if env:
        return env
    return f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}"


def is_postgres(url_or_engine) -> bool:
    name = url_or_engine.dialect.name if isinstance(url_or_engine, Engine) else str(url_or_engine)
    return name.startswith("postgres")


def make_engine(url: str | None = None, echo: bool = False) -> Engine:
    url = get_database_url(url)
    if url.startswith("sqlite"):
        in_memory = url in ("sqlite://", "sqlite:///:memory:") or ":memory:" in url
        kwargs: dict = {"connect_args": {"check_same_thread": False}}
        if in_memory:
            kwargs["poolclass"] = StaticPool
        else:
            db_path = url.split("sqlite:///", 1)[-1]
            if db_path:
                Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(url, echo=echo, future=True, **kwargs)

        @event.listens_for(engine, "connect")
        def _fk_on(dbapi_conn, _rec):  # enforce FK constraints in SQLite
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()

        return engine
    return create_engine(url, echo=echo, future=True, pool_pre_ping=True)


def init_db(engine: Engine) -> Engine:
    """Create tables (and the pgvector extension on PostgreSQL when available)."""
    if is_postgres(engine) and HAS_PGVECTOR:
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)
    return engine


def vector_backend(engine: Engine) -> str:
    return "pgvector" if (is_postgres(engine) and HAS_PGVECTOR) else "json"


def make_sessionmaker(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)


_ENGINES: dict[str, Engine] = {}


def get_engine(url: str | None = None) -> Engine:
    """Cached, initialised engine for ``url`` (or ``DATABASE_URL``/SQLite default)."""
    key = get_database_url(url)
    if key not in _ENGINES:
        _ENGINES[key] = init_db(make_engine(key))
    return _ENGINES[key]


@contextmanager
def session_scope(engine: Engine | None = None) -> Iterator[Session]:
    engine = engine or get_engine()
    sm = make_sessionmaker(engine)
    session = sm()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
