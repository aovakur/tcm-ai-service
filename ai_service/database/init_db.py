"""
Database initialization module
Creates async engine, session factory, and initializes tables
"""

from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from typing import Generator

from ai_service.utils.config import AppConfig
from ai_service.database.models import Base


_engine = None
_session_factory = None


async def init_database(config: AppConfig):
    """
    Initialize database connection and create tables
    """
    global _engine, _session_factory

    _engine = create_async_engine(
        config.database.async_url,
        pool_size=config.database.pool_size,
        max_overflow=config.database.max_overflow,
        pool_pre_ping=True,
        echo=False,
    )

    # Create all tables defined in SQLAlchemy models
    async with _engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    _session_factory = async_sessionmaker(_engine, class_=AsyncSession, expire_on_commit=False)

    return _engine, _session_factory


def get_session_factory():
    """Get the session factory"""
    if _session_factory is None:
        raise RuntimeError("Database not initialized. Call init_database() first.")
    return _session_factory


async def get_db_session():
    """Yield one database session for FastAPI dependency injection."""
    async with get_session_factory()() as session:
        yield session


async def cleanup_database():
    """Cleanup database connections"""
    global _engine, _session_factory

    if _engine:
        await _engine.dispose()
        _engine = None
        _session_factory = None
