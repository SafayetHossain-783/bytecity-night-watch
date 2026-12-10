"""Tests for the 7-model Groq+Gemini rule compiler, circuit breaker, cache, and §1.7 fallback."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from app.core.config import Settings
from app.main import app
from app.services.compiler import (
    SYSTEM_PROMPT,
    HybridRuleCompiler,
    compile_rule_deterministic,
    validate_compiled_rule_ast,
)
from app.services.engine import NightWatchEngine
from app.services.features import BUILTIN_FACTS, FEATURE_SPECS
from app.services.sequencer import SessionManager


def test_system_prompt_contains_all_keywords() -> None:
    for fact in BUILTIN_FACTS:
        assert fact in SYSTEM_PROMPT, f"Missing built-in fact {fact} in SYSTEM_PROMPT"
    for feat in FEATURE_SPECS:
        assert feat in SYSTEM_PROMPT, f"Missing feature {feat} in SYSTEM_PROMPT"


def test_validate_compiled_rule_ast() -> None:
    valid = {
        "when": {
            "all": [
                {"fact": "event.amount", "op": "gte", "value": 50000},
                {"fact": "event.memo", "op": "is_missing"},
                {"not": {"fact": "event.merchant.country", "op": "in", "value": ["BD"]}},
            ]
        },
        "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
        "stop": False,
    }
    norm = validate_compiled_rule_ast(valid)
    assert norm is not None
    # freeze forced False when decision != DECLINE
    assert norm["then"]["freeze"] is False
    assert norm["when"]["all"][1] == {"fact": "event.memo", "op": "is_missing", "value": None}

    # Invalid ASTs
    assert validate_compiled_rule_ast({"when": {"fact": "a", "op": "bad_op", "value": 1}, "then": {"decision": "HOLD", "reason": "NONE"}, "stop": False}) is None
    assert validate_compiled_rule_ast({"when": {"fact": "a", "op": "gte", "value": True}, "then": {"decision": "HOLD", "reason": "NONE"}, "stop": False}) is None
    assert validate_compiled_rule_ast({"when": {"fact": "a", "op": "in", "value": "BD"}, "then": {"decision": "HOLD", "reason": "NONE"}, "stop": False}) is None
    assert validate_compiled_rule_ast({"when": {"fact": "a", "op": "eq", "value": 1}, "then": {"decision": "HOLD", "reason": "NONE"}, "stop": "yes"}) is None
    assert validate_compiled_rule_ast({"when": {"fact": "a", "op": "contains_any", "value": [123]}, "then": {"decision": "HOLD", "reason": "NONE"}, "stop": False}) is None


@pytest.mark.asyncio
async def test_7_model_fallback_chain_and_circuit_breaker() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.groq.com":
            body = json.loads(request.content)
            model = body["model"]
            calls.append(f"groq:{model}")
            if model == "openai/gpt-oss-120b":
                return httpx.Response(429, json={"error": "rate_limit"})
            if model == "qwen/qwen3.8-27b":
                return httpx.Response(500, json={"error": "server_error"})
            if model == "openai/gpt-oss-20b":
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": "not json at all"}}]},
                )
        elif request.url.host == "generativelanguage.googleapis.com":
            # path: /v1beta/models/{model}:generateContent
            model = request.url.path.split("/models/")[1].split(":")[0]
            calls.append(f"gemini:{model}")
            if model == "gemini-3.5-flash-lite":
                return httpx.Response(404, json={"error": "not_found"})
            if model == "gemini-3.6-flash":
                ast_payload = {
                    "rules": [
                        {
                            "index": 0,
                            "when": {"fact": "event.amount", "op": "gte", "value": 5000},
                            "then": {
                                "decision": "HOLD",
                                "reason": "ACCOUNT_TAKEOVER",
                                "freeze": False,
                            },
                            "stop": False,
                        }
                    ]
                }
                return httpx.Response(
                    200,
                    json={
                        "candidates": [
                            {"content": {"parts": [{"text": json.dumps(ast_payload)}]}}
                        ]
                    },
                )
        return httpx.Response(500)

    cfg = Settings(
        gemini_api_key="test-gemini-key",
        groq_api_key="test-groq-key",
        llm_cooldown_s=60.0,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        compiler = HybridRuleCompiler(settings=cfg, http_client=client)
        rs1 = await compiler.compile_ruleset(
            {
                "version": "R-1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [
                    {
                        "id": "R-1",
                        "priority": 10,
                        "enabled": True,
                        "text": "If the amount is at least 5000 Taka, hold it for the analysts as an account takeover, and keep checking the rest.",
                    }
                ],
            }
        )
        assert rs1 is not None
        assert rs1.rules[0].when == {"fact": "event.amount", "op": "gte", "value": 5000}
        assert calls == [
            "groq:openai/gpt-oss-120b",
            "groq:qwen/qwen3.8-27b",
            "groq:openai/gpt-oss-20b",
            "gemini:gemini-3.5-flash-lite",
            "gemini:gemini-3.6-flash",
        ]

        # Same text -> cached, 0 extra calls!
        calls.clear()
        rs1_cached = await compiler.compile_ruleset(
            {
                "version": "R-1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [
                    {
                        "id": "R-1",
                        "priority": 10,
                        "enabled": True,
                        "text": "If the amount is at least 5000 Taka, hold it for the analysts as an account takeover, and keep checking the rest.",
                    }
                ],
            }
        )
        assert rs1_cached is not None
        assert calls == []

        # Disabled rule -> 0 calls!
        rs_disabled = await compiler.compile_ruleset(
            {
                "version": "R-1b",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [
                    {
                        "id": "R-DIS",
                        "priority": 10,
                        "enabled": False,
                        "text": "Anything disabled.",
                    }
                ],
            }
        )
        assert rs_disabled is not None
        assert calls == []

        # New rule text: circuit breaker skips 429/500/404 models; hits openai/gpt-oss-20b (no HTTP error cooldown)
        # Wait: openai/gpt-oss-20b returned 200 invalid JSON (no cooldown), then skips 3.5-flash-lite (404 cooled down) -> 3.6-flash
        rs2 = await compiler.compile_ruleset(
            {
                "version": "R-2",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [
                    {
                        "id": "R-2",
                        "priority": 10,
                        "enabled": True,
                        "text": "If the amount is at least 9000 Taka, hold it for the analysts as an account takeover, and keep checking the rest.",
                    }
                ],
            }
        )
        assert rs2 is not None
        assert calls == [
            "groq:openai/gpt-oss-20b",
            "gemini:gemini-3.6-flash",
        ]


@pytest.mark.asyncio
async def test_gemini_payload_compliance_and_thinking_retry() -> None:
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_payloads.append(body)
        gen_cfg = body["generationConfig"]
        assert "thinkingBudget" not in gen_cfg
        assert "frequencyPenalty" not in gen_cfg
        assert "presencePenalty" not in gen_cfg

        if "thinkingConfig" in gen_cfg:
            return httpx.Response(400, json={"error": {"message": "thinkingConfig unsupported"}})

        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "rules": [
                                                {
                                                    "index": 0,
                                                    "when": {"fact": "event.amount", "op": "gt", "value": 100},
                                                    "then": {"decision": "DECLINE", "reason": "CARD_TESTING", "freeze": False},
                                                    "stop": True,
                                                }
                                            ]
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    cfg = Settings(
        gemini_api_key="test-key",
        groq_api_key="",
        llm_chain="gemini:gemini-3.8-flash",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        compiler = HybridRuleCompiler(settings=cfg, http_client=client)
        rs = await compiler.compile_ruleset(
            {
                "version": "R-G",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [
                    {
                        "id": "R-1",
                        "priority": 10,
                        "enabled": True,
                        "text": "If amount is more than 100, decline it as card testing, and don't check any further rules.",
                    }
                ],
            }
        )
        assert rs is not None
        assert len(seen_payloads) == 2
        assert "thinkingConfig" in seen_payloads[0]["generationConfig"]
        assert "thinkingConfig" not in seen_payloads[1]["generationConfig"]


@pytest.mark.asyncio
async def test_groq_think_tag_stripping_and_extraction() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        content = (
            "<think>Let me map this carefully...</think>\n```json\n"
            + json.dumps(
                {
                    "rules": [
                        {
                            "index": 0,
                            "when": {"fact": "event.amount", "op": "gte", "value": 1000},
                            "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
                            "stop": False,
                        }
                    ]
                }
            )
            + "\n```"
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    cfg = Settings(
        groq_api_key="test-groq",
        gemini_api_key="",
        llm_chain="groq:qwen/qwen3.8-27b",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        compiler = HybridRuleCompiler(settings=cfg, http_client=client)
        rs = await compiler.compile_ruleset(
            {
                "version": "R-Q",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [
                    {
                        "id": "R-1",
                        "priority": 10,
                        "enabled": True,
                        "text": "If amount is at least 1000, hold it as mule activity, and keep checking the rest.",
                    }
                ],
            }
        )
        assert rs is not None
        assert rs.rules[0].decision == "HOLD"
        assert rs.rules[0].reason == "MULE_ACTIVITY"


def test_deterministic_fallback_diverse_rules() -> None:
    # 1. contains_any with Bangla & English + not + in + segment
    r1 = compile_rule_deterministic(
        'Hold it for the analysts as a social engineering scam when all of these hold: '
        'the customer is an elderly customer, it is not the case that the merchant country is one of "BD", '
        'and the memo contains any of these, ignoring case: "invest", "জরুরি". Keep checking the rest.'
    )
    assert r1 is not None
    assert r1["then"] == {"decision": "HOLD", "reason": "SOCIAL_ENGINEERING_SCAM", "freeze": False}
    assert r1["stop"] is False
    assert r1["when"] == {
        "all": [
            {"fact": "event.customer.segment", "op": "eq", "value": "ELDERLY"},
            {"not": {"fact": "event.merchant.country", "op": "in", "value": ["BD"]}},
            {"fact": "event.memo", "op": "contains_any", "value": ["invest", "জরুরি"]},
        ]
    }

    # 2. is_missing + confirmed_fraud + rail neq
    r2 = compile_rule_deterministic(
        "If the memo is missing or null, and the payee is a confirmed fraudster, "
        "and the rail is not equal to \"INTERNAL\", then decline it as mule activity, freeze the account, and don't check any further rules."
    )
    assert r2 is not None
    assert r2["then"] == {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": True}
    assert r2["stop"] is True
    assert r2["when"] == {
        "all": [
            {"fact": "event.memo", "op": "is_missing", "value": None},
            {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
            {"fact": "event.rail", "op": "neq", "value": "INTERNAL"},
        ]
    }

    # 3. f.small_card_10m & inclusive f.out_sum_30m_inc
    r3 = compile_rule_deterministic(
        "If there were 3 or more card payments of at most 100 Taka on the same card in the 10 minutes before this event, "
        "then decline it as card testing, and don't check any further rules."
    )
    assert r3 is not None
    assert r3["when"] == {"fact": "f.small_card_10m", "op": "gte", "value": 3}

    r4 = compile_rule_deterministic(
        "If the sum of outgoing payments (transfers, MFS cash-outs, card payments or bill payments) from the same account in the 30 minutes before this event including this one is more than 40000 Taka, "
        "then hold it for the analysts as a dormant reactivation, and keep checking the rest."
    )
    assert r4 is not None
    assert r4["when"] == {"fact": "f.out_sum_30m_inc", "op": "gt", "value": 40000}
    assert r4["then"]["reason"] == "DORMANT_REACTIVATION"


@pytest.mark.asyncio
async def test_night_0_full_http_replay_with_english_rules_no_api_keys() -> None:
    night0_path = Path(
        r"C:\Users\Safay\.gemini\antigravity\brain\c27af8a1-3f19-45f9-b803-29649aec35cc\scratch\spec\problem_set\Night_Watch_Night_0.json"
    )
    if not night0_path.exists():
        pytest.skip("Night_Watch_Night_0.json scratch file not present")

    data = json.loads(night0_path.read_text(encoding="utf-8"))
    by_seq = {d["event"]["seq"]: d for d in data["deliveries"]}

    compiler = HybridRuleCompiler(
        settings=Settings(gemini_api_key="", groq_api_key="")
    )
    app.state.session_manager = SessionManager(
        processor=NightWatchEngine(compiler=compiler.compile_ruleset).process_event
    )

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            for seq in (1, 2):
                resp = await client.post("/decide", json=by_seq[seq]["event"])
                assert resp.status_code == by_seq[seq]["status"]
                assert resp.json() == by_seq[seq]["body"]

            # OOO wave [4, 3]
            t4 = asyncio.create_task(client.post("/decide", json=by_seq[4]["event"]))
            await asyncio.sleep(0.03)
            t3 = asyncio.create_task(client.post("/decide", json=by_seq[3]["event"]))
            res4, res3 = await asyncio.gather(t4, t3)
            assert res4.status_code == by_seq[4]["status"] and res4.json() == by_seq[4]["body"]
            assert res3.status_code == by_seq[3]["status"] and res3.json() == by_seq[3]["body"]

            for seq in (5, 6, 7):
                resp = await client.post("/decide", json=by_seq[seq]["event"])
                assert resp.status_code == by_seq[seq]["status"]
                actual = resp.json()
                expected = by_seq[seq]["body"]
                if "explanation" in expected:
                    assert isinstance(actual.get("explanation"), str) and actual["explanation"]
                    for k, v in expected.items():
                        if k != "explanation":
                            assert actual[k] == v
                else:
                    assert actual == expected
    finally:
        app.state.session_manager.reset()
        await compiler.aclose()
