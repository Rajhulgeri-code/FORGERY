"""Database engine and session management (PostgreSQL primary + automatic local fallback)."""
from __future__ import annotations

import logging
from typing import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.app.config import settings

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    pass


def _create_db_engine():
    # Try PostgreSQL first per paper's System Architecture
    try:
        pg_engine = create_engine(
            settings.DATABASE_URL,
            pool_pre_ping=True,
            connect_args={"connect_timeout": 2},
        )
        with pg_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("Connected to PostgreSQL primary store.")
        return pg_engine, "postgresql"
    except Exception as exc:
        logger.warning("PostgreSQL unreachable (%s); using local SQLite store at %s", exc, settings.SQLITE_FALLBACK_URL)
        sq_engine = create_engine(
            settings.SQLITE_FALLBACK_URL,
            connect_args={"check_same_thread": False},
        )
        return sq_engine, "sqlite"


engine, DB_BACKEND = _create_db_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
