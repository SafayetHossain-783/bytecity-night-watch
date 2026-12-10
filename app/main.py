"""FastAPI entry point for the Night Watch service."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app.core.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Configure application logging on startup."""
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    yield


app = FastAPI(
    title="Night Watch — Byte City API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, str]:
    """Readiness check required by the Night Watch API contract."""
    return {"status": "ok"}


@app.post("/decide")
async def decide() -> JSONResponse:
    """Placeholder endpoint until Step 2 request validation is implemented."""
    return JSONResponse(status_code=501, content={"error": "NOT_IMPLEMENTED"})
