"""FastAPI entry point for the Night Watch service."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.schemas.events import ValidationError
from app.services.compiler import HybridRuleCompiler
from app.services.engine import NightWatchEngine
from app.services.sequencer import SessionManager
from app.services.validator import parse_json_object, validate_event_payload

rule_compiler = HybridRuleCompiler(settings=settings)
engine = NightWatchEngine(compiler=rule_compiler.compile_ruleset)
session_manager = SessionManager(processor=engine.process_event)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Configure logging on startup and clean up sessions/HTTP client on shutdown."""
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    app.state.rule_compiler = rule_compiler
    app.state.session_manager = session_manager
    yield
    session_manager.reset()
    await rule_compiler.aclose()


app = FastAPI(
    title="Night Watch — Byte City API",
    version="0.1.0",
    lifespan=lifespan,
)
app.state.rule_compiler = rule_compiler
app.state.session_manager = session_manager


@app.get("/health")
async def health() -> dict[str, str]:
    """Readiness check required by the Night Watch API contract."""
    return {"status": "ok"}


@app.post("/decide")
async def decide(request: Request) -> JSONResponse:
    """Parse, validate, sequence, and process an incoming Night Watch event."""
    raw_body = await request.body()
    try:
        payload = parse_json_object(raw_body)
        validate_event_payload(payload)
        status_code, body = await request.app.state.session_manager.handle_event(payload)
    except ValidationError as exc:
        return JSONResponse(status_code=exc.status_code, content={"error": exc.error_code})

    return JSONResponse(status_code=status_code, content=body)
