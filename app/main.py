"""FastAPI entry point for the Night Watch service."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.schemas.events import ValidationError
from app.services.validator import parse_json_object, validate_event_payload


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
async def decide(request: Request) -> JSONResponse:
    """Validate incoming event payloads; sequencer wiring comes in Step 3."""
    raw_body = await request.body()
    try:
        payload = parse_json_object(raw_body)
        validate_event_payload(payload)
    except ValidationError as exc:
        return JSONResponse(status_code=exc.status_code, content={"error": exc.error_code})

    return JSONResponse(status_code=501, content={"error": "NOT_IMPLEMENTED"})
