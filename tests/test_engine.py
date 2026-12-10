"""Comprehensive tests for rule evaluation, 7-step pipeline, and bank mechanics."""

import asyncio
import copy
import json
from pathlib import Path

import httpx
import pytest

from app.main import app
from app.services.engine import (
    CompiledRule,
    CompiledRuleset,
    NightWatchEngine,
    eval_condition,
    passthrough_rule_compiler,
)
from app.services.sequencer import SessionManager


@pytest.fixture(autouse=True)
def reset_sessions() -> None:
    app.state.session_manager = SessionManager(processor=NightWatchEngine().process_event)
    yield
    app.state.session_manager.reset()


def make_customer(cust_id: str = "C-1") -> dict:
    return {
        "id": cust_id,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 400,
        "last_active_days": 1,
        "avg_monthly_out": 30000,
        "home_geo": "Dhaka",
    }


def make_start(
    rules: list[dict],
    *,
    session_id: str = "S-eng",
    default_decision: str = "APPROVE",
    default_reason: str = "NONE",
    hold_capacity_per_hour: int = 5,
    gap_timeout_ms: int = 1500,
    accounts: list[dict] | None = None,
) -> dict:
    return {
        "session_id": session_id,
        "seq": 1,
        "type": "SESSION_START",
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": hold_capacity_per_hour,
            "gap_timeout_ms": gap_timeout_ms,
            "accounts": accounts
            or [
                {"account_id": "A-1", "customer_id": "C-1", "balance": 100000},
                {"account_id": "A-2", "customer_id": "C-2", "balance": 10000},
            ],
            "rules": {
                "version": "R-1",
                "default": {"decision": default_decision, "reason": default_reason},
                "rules": rules,
            },
        },
    }


def make_transfer(
    seq: int,
    ts: str = "2026-12-10T22:10:00+06:00",
    *,
    session_id: str = "S-eng",
    account_id: str = "A-1",
    cust_id: str = "C-1",
    amount: int = 1000,
    rail: str = "NPSB",
    cp_id: str = "X-1",
    first_seen: str | None = None,
    memo: str | None = "rent",
) -> dict:
    ev = {
        "session_id": session_id,
        "seq": seq,
        "type": "TRANSFER",
        "ts": ts,
        "received_at": ts,
        "customer": make_customer(cust_id),
        "account_id": account_id,
        "amount": amount,
        "rail": rail,
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {
            "account_id": cp_id,
            "bank": "EBL",
            "name": "Payee",
            "first_seen": first_seen,
        },
    }
    if memo is not None:
        ev["memo"] = memo
    return ev


def test_operators_strict_types_unicode_and_nesting() -> None:
    facts = {
        "flag": True,
        "num": 5000000000,
        "text_nfc": "Caf\u00e9 \u099c\u09b0\u09c1\u09b0\u09bf",
        "text_nfd": "Cafe\u0301",
        "empty": "",
        "null_val": None,
    }
    getter = lambda k: facts.get(k)

    # Strict bool != int
    assert eval_condition({"fact": "flag", "op": "eq", "value": True}, getter) is True
    assert eval_condition({"fact": "flag", "op": "eq", "value": 1}, getter) is False
    assert eval_condition({"fact": "flag", "op": "neq", "value": 1}, getter) is False
    assert eval_condition({"fact": "flag", "op": "gt", "value": 0}, getter) is False
    assert eval_condition({"fact": "flag", "op": "in", "value": [1, "true"]}, getter) is False
    assert eval_condition({"fact": "flag", "op": "not_in", "value": [1, False]}, getter) is True

    # >32-bit integer arithmetic comparisons
    assert eval_condition({"fact": "num", "op": "gt", "value": 4999999999}, getter) is True
    assert eval_condition({"fact": "num", "op": "gte", "value": 5000000000}, getter) is True
    assert eval_condition({"fact": "num", "op": "lt", "value": 5000000000}, getter) is False
    assert eval_condition({"fact": "num", "op": "lte", "value": 5000000000}, getter) is True

    # Missing/null: is_missing True, every other op (including neq & not_in) False; not flips it
    assert eval_condition({"fact": "null_val", "op": "is_missing", "value": None}, getter) is True
    assert eval_condition({"fact": "missing_key", "op": "is_missing", "value": None}, getter) is True
    assert eval_condition({"fact": "null_val", "op": "neq", "value": "x"}, getter) is False
    assert eval_condition({"fact": "null_val", "op": "not_in", "value": ["x"]}, getter) is False
    assert eval_condition({"not": {"fact": "null_val", "op": "neq", "value": "x"}}, getter) is True

    # Empty array semantics
    assert eval_condition({"fact": "num", "op": "in", "value": []}, getter) is False
    assert eval_condition({"fact": "num", "op": "not_in", "value": []}, getter) is True
    assert eval_condition({"fact": "text_nfc", "op": "contains_any", "value": []}, getter) is False

    # Unicode NFC normalization + case-insensitive + Bangla + empty string element
    assert (
        eval_condition(
            {"fact": "text_nfd", "op": "contains_any", "value": ["CAF\u00c9"]},
            getter,
        )
        is True
    )
    assert (
        eval_condition(
            {"fact": "text_nfc", "op": "contains_any", "value": ["\u099c\u09b0\u09c1\u09b0\u09bf"]},
            getter,
        )
        is True
    )
    assert eval_condition({"fact": "empty", "op": "contains_any", "value": [""]}, getter) is True
    assert eval_condition({"fact": "num", "op": "contains_any", "value": ["5"]}, getter) is False

    # Empty all / any
    assert eval_condition({"all": []}, getter) is True
    assert eval_condition({"any": []}, getter) is False


@pytest.mark.asyncio
async def test_priority_tiebreak_disabled_stop_and_multi_match() -> None:
    rules = [
        {
            "id": "R-B",
            "priority": 10,
            "enabled": True,
            "when": {"fact": "f.out_count_10m", "op": "gte", "value": 0},
            "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY"},
            "stop": False,
        },
        {
            "id": "R-A",
            "priority": 10,
            "enabled": True,
            "when": {"fact": "counterparty.is_new", "op": "eq", "value": True},
            "then": {"decision": "APPROVE", "reason": "ACCOUNT_TAKEOVER"},
            "stop": False,
        },
        {
            "id": "R-DISABLED",
            "priority": 1,
            "enabled": False,
            "when": {"fact": "f.failed_logins_45m", "op": "gte", "value": 0},
            "then": {"decision": "DECLINE", "reason": "CARD_TESTING"},
            "stop": True,
        },
        {
            "id": "R-STOP",
            "priority": 20,
            "enabled": True,
            "when": {"fact": "event.amount", "op": "gte", "value": 500},
            "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER"},
            "stop": True,
        },
        {
            "id": "R-AFTER-STOP",
            "priority": 30,
            "enabled": True,
            "when": {"fact": "txn.hour", "op": "gte", "value": 0},
            "then": {"decision": "DECLINE", "reason": "DORMANT_REACTIVATION"},
            "stop": False,
        },
    ]

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.post("/decide", json=make_start(rules))).status_code == 200
        resp = await client.post("/decide", json=make_transfer(2, amount=1000))
        assert resp.status_code == 200
        body = resp.json()

    # R-A (prio 10, "R-A" < "R-B") -> R-B (prio 10) -> R-STOP (prio 20, stops before R-AFTER-STOP)
    assert body["decision"] == "HOLD"
    assert body["matched_rules"] == ["R-A", "R-B", "R-STOP"]
    # Deduped in evaluation order: ACCOUNT_TAKEOVER (R-A), MULE_ACTIVITY (R-B)
    assert body["reason_codes"] == ["ACCOUNT_TAKEOVER", "MULE_ACTIVITY"]
    # Facts includes R-AFTER-STOP's txn.hour (enabled, after stop) but NOT R-DISABLED's f.failed_logins_45m
    assert body["facts"] == {
        "counterparty.is_new": True,
        "f.out_count_10m": 0,
        "txn.hour": 22,
    }


@pytest.mark.asyncio
async def test_pipeline_money_in_freeze_funds_and_hold_capacity() -> None:
    rules = [
        {
            "id": "R-FREEZE",
            "priority": 5,
            "enabled": True,
            "when": {"fact": "event.amount", "op": "eq", "value": 9999},
            "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
            "stop": True,
        },
        {
            "id": "R-HOLD",
            "priority": 10,
            "enabled": True,
            "when": {"fact": "event.amount", "op": "eq", "value": 1000},
            "then": {"decision": "HOLD", "reason": "SOCIAL_ENGINEERING_SCAM"},
            "stop": True,
        },
    ]

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post(
            "/decide",
            json=make_start(
                rules,
                hold_capacity_per_hour=1,
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 15000}],
            ),
        )

        # Hold #1 in hour 22 -> HOLD (uses 1/1 capacity), balance 15000 -> 14000
        r2 = await client.post(
            "/decide", json=make_transfer(2, ts="2026-12-10T22:05:00+06:00", amount=1000)
        )
        assert r2.json()["decision"] == "HOLD"
        assert r2.json()["reason_codes"] == ["SOCIAL_ENGINEERING_SCAM"]
        assert r2.json()["balance_after"] == 14000

        # Resolve Hold #1 as FRAUD -> releases 1000 back to 15000, but capacity does NOT return!
        await client.post(
            "/decide",
            json={
                "session_id": "S-eng",
                "seq": 3,
                "type": "ANALYST_VERDICT",
                "ts": "2026-12-10T22:06:00+06:00",
                "received_at": "2026-12-10T22:06:00+06:00",
                "ref_seq": 2,
                "verdict": "FRAUD",
            },
        )

        # Hold #2 in same Dhaka hour 22 -> HOLD_CAPACITY_EXCEEDED -> APPROVE, matched_rules preserved!
        r4 = await client.post(
            "/decide", json=make_transfer(4, ts="2026-12-10T22:30:00+06:00", amount=1000)
        )
        b4 = r4.json()
        assert b4["decision"] == "APPROVE"
        assert b4["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
        assert b4["matched_rules"] == ["R-HOLD"]
        assert b4["balance_after"] == 14000

        # Next Dhaka hour (23) resets capacity -> HOLD succeeds again
        r5 = await client.post(
            "/decide", json=make_transfer(5, ts="2026-12-10T23:00:00+06:00", amount=1000)
        )
        assert r5.json()["decision"] == "HOLD"
        assert r5.json()["balance_after"] == 13000

        # Step 3: Insufficient funds (balance 13000 < 20000)
        r6 = await client.post(
            "/decide", json=make_transfer(6, ts="2026-12-10T23:05:00+06:00", amount=20000)
        )
        b6 = r6.json()
        assert b6["decision"] == "DECLINE"
        assert b6["reason_codes"] == ["INSUFFICIENT_FUNDS"]
        assert b6["matched_rules"] == []
        assert b6["balance_after"] == 13000
        assert "facts" not in b6

        # Step 6: Freeze account
        r7 = await client.post(
            "/decide", json=make_transfer(7, ts="2026-12-10T23:10:00+06:00", amount=9999)
        )
        b7 = r7.json()
        assert b7["decision"] == "DECLINE"
        assert b7["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
        assert b7["balance_after"] == 13000

        # Step 2: Subsequent money-out on frozen account -> ACCOUNT_FROZEN
        r8 = await client.post(
            "/decide", json=make_transfer(8, ts="2026-12-10T23:15:00+06:00", amount=100)
        )
        b8 = r8.json()
        assert b8["decision"] == "DECLINE"
        assert b8["reason_codes"] == ["ACCOUNT_FROZEN"]
        assert b8["matched_rules"] == []
        assert b8["actions"] == []
        assert b8["balance_after"] == 13000

        # Step 1: Money-in STILL credits frozen account!
        r9 = await client.post(
            "/decide",
            json={
                "session_id": "S-eng",
                "seq": 9,
                "type": "SALARY_CREDIT",
                "ts": "2026-12-10T23:20:00+06:00",
                "received_at": "2026-12-10T23:20:00+06:00",
                "customer": make_customer("C-1"),
                "account_id": "A-1",
                "amount": 5000,
                "source": "Employer",
            },
        )
        b9 = r9.json()
        assert b9["decision"] == "APPROVE"
        assert b9["reason_codes"] == ["NONE"]
        assert b9["balance_after"] == 18000


@pytest.mark.asyncio
async def test_internal_transfer_and_analyst_verdicts() -> None:
    rules = [
        {
            "id": "R-HOLD-INT",
            "priority": 10,
            "enabled": True,
            "when": {"fact": "event.amount", "op": "eq", "value": 3000},
            "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY"},
            "stop": True,
        },
        {
            "id": "R-CONFIRMED",
            "priority": 5,
            "enabled": True,
            "when": {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
            "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY"},
            "stop": True,
        },
    ]

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post("/decide", json=make_start(rules))

        # Approved INTERNAL transfer credits A-2 immediately (10000 -> 12000)
        r2 = await client.post(
            "/decide",
            json=make_transfer(2, amount=2000, rail="INTERNAL", cp_id="A-2"),
        )
        assert r2.json()["decision"] == "APPROVE"
        assert r2.json()["balance_after"] == 98000
        assert app.state.session_manager.sessions["S-eng"].accounts["A-2"] == 12000

        # Held INTERNAL transfer reserves A-1 (98000 -> 95000) but does NOT credit A-2 yet
        r3 = await client.post(
            "/decide",
            json=make_transfer(3, amount=3000, rail="INTERNAL", cp_id="A-2"),
        )
        assert r3.json()["decision"] == "HOLD"
        assert r3.json()["balance_after"] == 95000
        assert app.state.session_manager.sessions["S-eng"].accounts["A-2"] == 12000

        # LEGIT verdict captures hold and credits A-2 (12000 -> 15000)
        await client.post(
            "/decide",
            json={
                "session_id": "S-eng",
                "seq": 4,
                "type": "ANALYST_VERDICT",
                "ts": "2026-12-10T22:15:00+06:00",
                "received_at": "2026-12-10T22:15:00+06:00",
                "ref_seq": 3,
                "verdict": "LEGIT",
            },
        )
        assert app.state.session_manager.sessions["S-eng"].accounts["A-2"] == 15000

        # Repeated FRAUD verdict on already-resolved seq=3 has NO money effect,
        # but DOES mark A-2 as confirmed_fraud!
        await client.post(
            "/decide",
            json={
                "session_id": "S-eng",
                "seq": 5,
                "type": "ANALYST_VERDICT",
                "ts": "2026-12-10T22:16:00+06:00",
                "received_at": "2026-12-10T22:16:00+06:00",
                "ref_seq": 3,
                "verdict": "FRAUD",
            },
        )
        assert app.state.session_manager.sessions["S-eng"].accounts["A-1"] == 95000
        assert app.state.session_manager.sessions["S-eng"].accounts["A-2"] == 15000

        # Next transfer to A-2 hits R-CONFIRMED because counterparty.confirmed_fraud == True
        r6 = await client.post(
            "/decide",
            json=make_transfer(6, amount=500, rail="INTERNAL", cp_id="A-2"),
        )
        assert r6.json()["decision"] == "DECLINE"
        assert r6.json()["matched_rules"] == ["R-CONFIRMED"]
        assert r6.json()["facts"]["counterparty.confirmed_fraud"] is True


@pytest.mark.asyncio
async def test_422_compilation_failed_behavior_on_start_and_update() -> None:
    async def selective_compiler(raw: dict) -> CompiledRuleset | None:
        if raw["version"] == "BAD":
            return None
        return await passthrough_rule_compiler(raw)

    app.state.session_manager = SessionManager(
        processor=NightWatchEngine(compiler=selective_compiler).process_event
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        bad_start = make_start(
            [], session_id="S-422", default_decision="HOLD", default_reason="NONE"
        )
        bad_start["config"]["rules"]["version"] = "BAD"

        r1 = await client.post("/decide", json=bad_start)
        r1_dup = await client.post("/decide", json=bad_start)
        assert r1.status_code == 422 and r1.json() == {"error": "COMPILATION_FAILED"}
        assert r1_dup.status_code == 422 and r1_dup.json() == {"error": "COMPILATION_FAILED"}

        # Session exists with default HOLD and no rules
        r2 = await client.post(
            "/decide", json=make_transfer(2, session_id="S-422", amount=500)
        )
        assert r2.status_code == 200
        assert r2.json()["decision"] == "HOLD"
        assert r2.json()["matched_rules"] == []

        # Valid RULES_UPDATE installs real rule
        good_update = {
            "session_id": "S-422",
            "seq": 3,
            "type": "RULES_UPDATE",
            "ts": "2026-12-10T22:20:00+06:00",
            "received_at": "2026-12-10T22:20:00+06:00",
            "rules": {
                "version": "GOOD-2",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [
                    {
                        "id": "R-1",
                        "priority": 10,
                        "enabled": True,
                        "when": {"fact": "event.amount", "op": "gte", "value": 100},
                        "then": {"decision": "DECLINE", "reason": "CARD_TESTING"},
                        "stop": True,
                    }
                ],
            },
        }
        assert (await client.post("/decide", json=good_update)).status_code == 200

        # Failed RULES_UPDATE keeps GOOD-2 live
        bad_update = copy.deepcopy(good_update)
        bad_update["seq"] = 4
        bad_update["rules"]["version"] = "BAD"
        r4 = await client.post("/decide", json=bad_update)
        assert r4.status_code == 422 and r4.json() == {"error": "COMPILATION_FAILED"}

        r5 = await client.post(
            "/decide", json=make_transfer(5, session_id="S-422", amount=500)
        )
        assert r5.json()["decision"] == "DECLINE"
        assert r5.json()["matched_rules"] == ["R-1"]


@pytest.mark.asyncio
async def test_night_0_full_http_replay_with_rule_language_asts() -> None:
    night0_path = Path(
        r"C:\Users\Safay\.gemini\antigravity\brain\c27af8a1-3f19-45f9-b803-29649aec35cc\scratch\spec\problem_set\Night_Watch_Night_0.json"
    )
    if not night0_path.exists():
        pytest.skip("Night_Watch_Night_0.json scratch file not present")

    data = json.loads(night0_path.read_text(encoding="utf-8"))

    # Exact compiled rules for P-03 from Night_Watch_Rule_Language.pdf §1.7
    r1 = CompiledRuleset(
        version="R-1",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=[
            CompiledRule(
                id="R-ATO-02",
                priority=10,
                enabled=True,
                when={
                    "all": [
                        {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                        {"fact": "counterparty.is_new", "op": "eq", "value": True},
                        {
                            "any": [
                                {"fact": "event.amount", "op": "gte", "value": 50000},
                                {"fact": "f.out_count_10m", "op": "gte", "value": 1},
                            ]
                        },
                    ]
                },
                decision="DECLINE",
                reason="ACCOUNT_TAKEOVER",
                freeze=True,
                stop=True,
            )
        ],
    )
    r2 = CompiledRuleset(
        version="R-2",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=[
            r1.rules[0],
            CompiledRule(
                id="R-ATO-03",
                priority=20,
                enabled=True,
                when={
                    "all": [
                        {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
                        {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                    ]
                },
                decision="HOLD",
                reason="ACCOUNT_TAKEOVER",
                freeze=False,
                stop=False,
            ),
        ],
    )

    async def night0_compiler(raw: dict) -> CompiledRuleset | None:
        return r1 if raw["version"] == "R-1" else r2

    app.state.session_manager = SessionManager(
        processor=NightWatchEngine(compiler=night0_compiler).process_event
    )

    deliveries = data["deliveries"]
    # Deliver in exact P-03 wave order: seq 1, seq 2, [seq 4 before seq 3], seq 5, seq 6, seq 7
    by_seq = {d["event"]["seq"]: d for d in deliveries}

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
