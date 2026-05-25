"""
Database utilities and connection management
"""
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import Session
from contextlib import asynccontextmanager
from typing import AsyncGenerator
import logging

from config.settings import settings
from src.models import Base

logger = logging.getLogger(__name__)


# Create async engine
engine = create_async_engine(
    settings.DATABASE_URL,
    echo=settings.DEBUG,
    pool_pre_ping=True,
    pool_size=10,
    max_overflow=20,
)

# Create session factory
AsyncSessionLocal = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def init_db():
    """
    Initialize database tables
    Create all tables defined in models
    """
    logger.info("Initializing database tables...")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables created successfully")


async def drop_db():
    """
    Drop all database tables
    WARNING: Use with caution!
    """
    logger.warning("Dropping all database tables...")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    logger.warning("All database tables dropped")


@asynccontextmanager
async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    Get database session
    Use as dependency in FastAPI endpoints
    
    Example:
        @app.get("/users")
        async def get_users(db: AsyncSession = Depends(get_db)):
            result = await db.execute(select(User))
            return result.scalars().all()
    """
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception as e:
            await session.rollback()
            logger.error(f"Database error: {e}")
            raise
        finally:
            await session.close()


async def get_db_session() -> AsyncSession:
    """
    Get database session (alternative for non-FastAPI usage)
    Remember to close the session after use
    """
    return AsyncSessionLocal()


class DatabaseManager:
    """
    Database manager for common operations
    """
    
    @staticmethod
    async def health_check() -> bool:
        """
        Check database connectivity
        Returns True if database is accessible
        """
        try:
            async with engine.begin() as conn:
                await conn.execute("SELECT 1")
            return True
        except Exception as e:
            logger.error(f"Database health check failed: {e}")
            return False
    
    @staticmethod
    async def get_table_counts() -> dict:
        """
        Get row counts for all tables
        Useful for monitoring and debugging
        """
        from sqlalchemy import select, func
        from src.models import (
            User, DataSource, Document, Chunk,
            Query, SyncLog, AuditLog, SystemMetric
        )
        
        counts = {}
        async with AsyncSessionLocal() as session:
            for model in [User, DataSource, Document, Chunk, Query, SyncLog, AuditLog, SystemMetric]:
                result = await session.execute(select(func.count()).select_from(model))
                counts[model.__tablename__] = result.scalar()
        
        return counts
    
    @staticmethod
    async def vacuum_analyze():
        """
        Run VACUUM ANALYZE on PostgreSQL
        Helps maintain database performance
        """
        try:
            async with engine.begin() as conn:
                await conn.execute("VACUUM ANALYZE")
            logger.info("Database vacuum analyze completed")
        except Exception as e:
            logger.error(f"Vacuum analyze failed: {e}")


# Dependency for FastAPI
async def get_db_dependency() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency"""
    async with get_db() as session:
        yield session