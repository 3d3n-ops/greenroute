from functools import lru_cache

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from infergy.config import get_settings


class Base(DeclarativeBase):
    pass


@lru_cache
def _engine():
    s = get_settings()
    return create_async_engine(s.database_url, echo=s.debug, pool_pre_ping=True)


@lru_cache
def _session_factory():
    return async_sessionmaker(_engine(), class_=AsyncSession, expire_on_commit=False)


engine = property(lambda self: _engine())


async def get_db():
    async with _session_factory()() as session:
        yield session
