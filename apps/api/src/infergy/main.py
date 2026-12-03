from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from infergy.config import get_settings
from infergy.db import _engine, Base
import infergy.models  # noqa: F401 — register all ORM models
from infergy.routers import health, inference, internal, keys


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine = _engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    await engine.dispose()


app = FastAPI(
    title="Infergy",
    description="Green compute platform for AI — carbon-aware inference, serving, and training.",
    version="0.1.0",
    lifespan=lifespan,
)

settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(inference.router)
app.include_router(keys.router)
app.include_router(internal.router)
