# Byte City Night Watch API (`bytecity-night-watch`)

Real-time banking fraud rule engine built with **Python 3.11 + FastAPI** for **Byte City AI Hackathon (RUET CSE Fest 2K27 — Mission 01: Night Watch)**.

## Architecture

- **`app/main.py`** — FastAPI service exposing `GET /health` (`200 {"status": "ok"}`) and synchronous `POST /decide`.
- **`app/services/validator.py` & `app/schemas/events.py`** — Immediate JSON and schema validation across all 15 event types (`MALFORMED_JSON`, `MISSING_FIELD`, `INVALID_FIELD`, `UNKNOWN_TYPE`, `UNKNOWN_SESSION`, `UNKNOWN_ACCOUNT`) before sequencing so `400` errors never consume a `seq` or mutate state.
- **`app/services/sequencer.py`** — Isolated per-`session_id` state, canonical payload idempotency + `409 PAYLOAD_MISMATCH`, out-of-order buffering with non-resetting `gap_timeout_ms` + `409 STALE_SEQ`, and per-session async serialization for concurrent rush-hour bursts.
- **`app/services/features.py`** — Exact computation of all 8 built-in facts and all 49 `f.*` Keyword-Table history features (`[t - W, t]` windows, Dhaka `UTC+06:00` time math, arbitrary-precision integer arithmetic, strict typed key matching, and inclusive/exclusive current-event rules).
- **`app/services/engine.py`** — Strictly typed condition evaluator (`eq`, `neq`, `gt`, `gte`, `lt`, `lte`, `in`, `not_in`, Unicode NFC `contains_any`, `is_missing`, `all`, `any`, `not`), priority/code-point sorting, 7-step money pipeline (money-in, `ACCOUNT_FROZEN`, `INSUFFICIENT_FUNDS`, rules, Dhaka hourly `hold_capacity_per_hour`, `FREEZE`, debit/hold/`INTERNAL` credit), and `ANALYST_VERDICT` handling.
- **`app/services/compiler.py`** — Hybrid English-to-AST compiler with per-rule caching, per-model circuit breaker, strict AST validation, 7-model Groq + Gemini fallback chain (`groq:openai/gpt-oss-120b` → `groq:qwen/qwen3.8-27b` → `groq:openai/gpt-oss-20b` → `gemini:gemini-3.5-flash-lite` → `gemini:gemini-3.6-flash` → `gemini:gemini-3.8-flash` → `gemini:gemini-4-hydrogen`), and a local deterministic §1.7 fallback parser.

---

## Local Setup & Run

### 1. Environment Variables
Copy `.env.example` to `.env` and fill in your API keys (never commit `.env`):
```bash
cp .env.example .env
```

### 2. Install & Run (with `uv` or `pip`)
```bash
uv venv --python 3.11
uv pip install --python .venv/Scripts/python.exe -r requirements.txt pytest pytest-asyncio
.venv/Scripts/uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```
> **Important:** Always run with `--workers 1` so in-memory session state, sequence buffers, and locks remain consistent across concurrent requests.

### 3. Run Tests
```bash
.venv/Scripts/pytest -v
```

---

## Deployment (Docker / Render / Railway / Koyeb / Fly.io)

This repository includes a production `Dockerfile` and `render.yaml`:

```bash
docker build -t bytecity-night-watch .
docker run -p 8000:8000 --env-file .env bytecity-night-watch
```

When deploying to Render / Railway / Koyeb / Fly.io:
1. Deploy from this GitHub repo using the `Dockerfile`.
2. Set `GEMINI_API_KEY` and `GROQ_API_KEY` in the provider's environment variables.
3. Verify the live HTTPS endpoint with:
```bash
python scripts/verify_live.py https://your-deployed-url.example.com
```

---

## Tech Stack & Third-Party Credits

- **Runtime & Framework**: Python 3.11, [FastAPI](https://fastapi.tiangolo.com/), [Starlette](https://www.starlette.io/), [Uvicorn](https://www.uvicorn.org/)
- **Validation & HTTP**: [Pydantic v2](https://docs.pydantic.dev/), [pydantic-settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/), [httpx](https://www.python-httpx.org/), [python-dotenv](https://github.com/theskumar/python-dotenv)
- **Testing & Tooling**: [pytest](https://docs.pytest.org/), [pytest-asyncio](https://pytest-asyncio.readthedocs.io/), [uv](https://docs.astral.sh/uv/)
- **LLM Inference APIs**: [Groq API](https://console.groq.com/) and [Google Gemini API](https://ai.google.dev/)

## AI Tools Disclosure

Per Byte City Rulebook §4.1:
- **AI Coding Assistant**: Antigravity (Google DeepMind Gemini coding agent) was used during the hackathon to assist with architecture design, code implementation, and test generation. The `api-builder` FastAPI skill reference was used as structural guidance.
- **Runtime AI Models**: Groq (`openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`) and Google Gemini (`gemini-3.5-flash-lite`, `gemini-3.6-flash`, `gemini-3.8-flash`, `gemini-4-hydrogen`) APIs are used at runtime to compile natural-English fraud rules into validated JSON rule ASTs.
