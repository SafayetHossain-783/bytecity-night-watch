"""Tests for health endpoint and configuration parsing."""

from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app


def test_health_returns_ok() -> None:
    """GET /health must return HTTP 200 with exact {"status": "ok"}."""
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_parsed_llm_chain_order() -> None:
    """Default LLM chain preserves all 7 provider/model entries in order."""
    assert settings.parsed_llm_chain == [
        ("groq", "openai/gpt-oss-120b"),
        ("groq", "qwen/qwen3.8-27b"),
        ("groq", "openai/gpt-oss-20b"),
        ("gemini", "gemini-3.5-flash-lite"),
        ("gemini", "gemini-3.6-flash"),
        ("gemini", "gemini-3.8-flash"),
        ("gemini", "gemini-4-hydrogen"),
    ]
