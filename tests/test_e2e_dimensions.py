"""End-to-end integration tests covering all 9 Night Watch scoring dimensions."""

import asyncio
import copy
import random

import httpx
import pytest

from app.main import app
from app.services.engine import NightWatchEngine
from app.services.sequencer import SessionManager


@pytest.fixture(autouse=True)
def reset_sessions() -> None:
    app.state.session_manager = SessionManager(processor=NightWatchEngine().process_event)
    yield
    app.state.session_manager.reset()


def make_customer(
    cust_id: str = "C-1",
    *,
    avg_monthly_out: int = 30000,
    home_geo: str = "Dhaka",
) -> dict:
    return {
        "id": cust_id,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 500,
        "last_active_days": 1,
        "avg_monthly_out": avg_monthly_out,
        "home_geo": home_geo,
    }


def make_start(
    session_id: str,
    rules: list[dict],
    *,
    accounts: list[dict] | None = None,
    hold_capacity_per_hour: int = 5,
    gap_timeout_ms: int = 120,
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
                {"account_id": "A-2", "customer_id": "C-2", "balance": 20000},
            ],
            "rules": {
                "version": "R-1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": rules,
            },
        },
    }


def make_bill(
    session_id: str,
    seq: int,
    ts: str,
    *,
    account_id: str = "A-1",
    cust_id: str = "C-1",
    amount: int = 5000,
    avg_monthly_out: int = 30000,
) -> dict:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "BILL_PAY",
        "ts": ts,
        "received_at": ts,
        "customer": make_customer(cust_id, avg_monthly_out=avg_monthly_out),
        "account_id": account_id,
        "amount": amount,
        "biller_category": "ELECTRICITY",
    }


@pytest.mark.asyncio
async def test_dim1_facts_and_features_across_rules_update() -> None:
    """Dimension 1 (18m): new features introduced mid-night see prior history."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.post("/decide", json=make_start("S-d1", []))).status_code == 200

        # Pre-RULES_UPDATE history: 2 failed logins, 1 beneficiary add, 1 MFS cashout, 2 small cards
        events = [
            {
                "session_id": "S-d1",
                "seq": 2,
                "type": "LOGIN",
                "ts": "2026-12-10T22:05:00+06:00",
                "received_at": "2026-12-10T22:05:00+06:00",
                "customer": make_customer("C-1"),
                "device_id": "D-1",
                "geo": "Dhaka",
                "success": False,
            },
            {
                "session_id": "S-d1",
                "seq": 3,
                "type": "LOGIN",
                "ts": "2026-12-10T22:10:00+06:00",
                "received_at": "2026-12-10T22:10:00+06:00",
                "customer": make_customer("C-1"),
                "device_id": "D-1",
                "geo": "Dhaka",
                "success": False,
            },
            {
                "session_id": "S-d1",
                "seq": 4,
                "type": "BENEFICIARY_ADD",
                "ts": "2026-12-10T22:12:00+06:00",
                "received_at": "2026-12-10T22:12:00+06:00",
                "customer": make_customer("C-1"),
                "beneficiary": {"account_id": "X-9", "bank": "EBL", "name": "Z"},
            },
            {
                "session_id": "S-d1",
                "seq": 5,
                "type": "MFS_CASHOUT",
                "ts": "2026-12-10T22:15:00+06:00",
                "received_at": "2026-12-10T22:15:00+06:00",
                "customer": make_customer("C-1"),
                "account_id": "A-1",
                "amount": 1000,
                "agent_id": "AG-1",
                "geo": "Dhaka",
            },
            {
                "session_id": "S-d1",
                "seq": 6,
                "type": "CARD_TXN",
                "ts": "2026-12-10T22:18:00+06:00",
                "received_at": "2026-12-10T22:18:00+06:00",
                "customer": make_customer("C-1"),
                "account_id": "A-1",
                "amount": 50,
                "card_id": "CARD-1",
                "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
                "entry_mode": "POS",
            },
        ]
        for ev in events:
            assert (await client.post("/decide", json=ev)).status_code == 200

        # RULES_UPDATE introduces rules referencing those features + avg_monthly_out=0
        ru = {
            "session_id": "S-d1",
            "seq": 7,
            "type": "RULES_UPDATE",
            "ts": "2026-12-10T22:20:00+06:00",
            "received_at": "2026-12-10T22:20:00+06:00",
            "rules": {
                "version": "R-2",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [
                    {
                        "id": "R-ALL-FACTS",
                        "priority": 10,
                        "enabled": True,
                        "when": {
                            "all": [
                                {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
                                {"fact": "f.out_sum_30m_inc", "op": "gte", "value": 3000},
                                {"fact": "f.agents_90m", "op": "gte", "value": 0},
                                {"fact": "f.small_card_10m", "op": "is_missing", "value": None},
                                {"fact": "counterparty.mins_since_beneficiary_add", "op": "lte", "value": 20},
                                {"fact": "counterparty.first_seen_days", "op": "eq", "value": 2},
                                {"fact": "txn.amount_pct_of_monthly_avg", "op": "gte", "value": 200000},
                            ]
                        },
                        "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER"},
                        "stop": True,
                    }
                ],
            },
        }
        assert (await client.post("/decide", json=ru)).status_code == 200

        tr = {
            "session_id": "S-d1",
            "seq": 8,
            "type": "TRANSFER",
            "ts": "2026-12-10T22:25:00+06:00",
            "received_at": "2026-12-10T22:25:00+06:00",
            "customer": make_customer("C-1", avg_monthly_out=0),
            "account_id": "A-1",
            "amount": 2000,
            "rail": "NPSB",
            "device_id": "D-1",
            "geo": "Dhaka",
            "counterparty": {
                "account_id": "X-9",
                "bank": "EBL",
                "name": "Z",
                "first_seen": "2026-12-08",
            },
        }
        resp = await client.post("/decide", json=tr)
        body = resp.json()
        assert body["decision"] == "HOLD"
        assert body["facts"] == {
            "f.failed_logins_45m": 2,
            "f.out_sum_30m_inc": 3050,
            "f.agents_90m": 1,
            "f.small_card_10m": None,
            "counterparty.mins_since_beneficiary_add": 13,
            "counterparty.first_seen_days": 2,
            "txn.amount_pct_of_monthly_avg": 200000,
        }


@pytest.mark.asyncio
async def test_dim2_rule_engine_nesting_unicode_and_stop_facts() -> None:
    """Dimension 2 (14m): 5-level nesting, NFC Bangla, neq/not_in missing, stop + facts."""
    rules = [
        {
            "id": "R-5LVL",
            "priority": 10,
            "enabled": True,
            "when": {
                "all": [
                    {
                        "any": [
                            {"fact": "event.memo", "op": "contains_any", "value": ["জরুরি"]},
                            {"not": {"fact": "event.biller_category", "op": "neq", "value": "X"}},
                        ]
                    },
                    {"not": {"fact": "event.merchant.country", "op": "not_in", "value": ["BD"]}},
                    {"fact": "counterparty.is_new", "op": "neq", "value": 1},  # False!
                ]
            },
            "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY"},
            "stop": True,
        },
        {
            "id": "R-LOW-PRIO",
            "priority": 20,
            "enabled": True,
            "when": {"fact": "txn.hour", "op": "gte", "value": 0},
            "then": {"decision": "HOLD", "reason": "CARD_TESTING"},
            "stop": False,
        },
        {
            "id": "R-DISABLED",
            "priority": 1,
            "enabled": False,
            "when": {"fact": "account.balance", "op": "gte", "value": 0},
            "then": {"decision": "DECLINE", "reason": "DORMANT_REACTIVATION"},
            "stop": True,
        },
    ]

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post("/decide", json=make_start("S-d2", rules))
        tr = {
            "session_id": "S-d2",
            "seq": 2,
            "type": "TRANSFER",
            "ts": "2026-12-10T22:10:00+06:00",
            "received_at": "2026-12-10T22:10:00+06:00",
            "customer": make_customer("C-1"),
            "account_id": "A-1",
            "amount": 500,
            "rail": "NPSB",
            "device_id": "D-1",
            "geo": "Dhaka",
            "counterparty": {
                "account_id": "X-1",
                "bank": "EBL",
                "name": "Z",
                "first_seen": None,
            },
            "memo": "জরুরি সাহায্য",
        }
        body = (await client.post("/decide", json=tr)).json()
        # counterparty.is_new neq 1 is False (type mismatch bool != int), so R-5LVL does NOT match; R-LOW-PRIO matches!
        assert body["decision"] == "HOLD"
        assert body["matched_rules"] == ["R-LOW-PRIO"]
        assert body["facts"] == {"counterparty.is_new": True, "txn.hour": 22}


@pytest.mark.asyncio
async def test_dim3_concurrency_30_burst_no_overdraft() -> None:
    """Dimension 3 (12m): 30 concurrent 5000 Taka bills on 50000 Taka balance -> 10 APPROVE, 20 INSUFFICIENT_FUNDS."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post(
            "/decide",
            json=make_start(
                "S-d3",
                [],
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}],
                gap_timeout_ms=500,
            ),
        )

        seqs = list(range(2, 32))
        random.Random(7).shuffle(seqs)
        responses = await asyncio.gather(
            *[
                client.post(
                    "/decide",
                    json=make_bill("S-d3", s, f"2026-12-10T22:10:{s:02d}+06:00", amount=5000),
                )
                for s in seqs
            ]
        )
        assert all(r.status_code == 200 for r in responses)
        bodies = [r.json() for r in responses]
        approves = [b for b in bodies if b["decision"] == "APPROVE"]
        declines = [b for b in bodies if b["decision"] == "DECLINE"]
        assert len(approves) == 10
        assert len(declines) == 20
        assert all(b["reason_codes"] == ["INSUFFICIENT_FUNDS"] for b in declines)
        assert app.state.session_manager.sessions["S-d3"].accounts["A-1"] == 0


@pytest.mark.asyncio
async def test_dim4_ooo_and_dropped_event_stale_seq() -> None:
    """Dimension 4 (12m): OOO wave + dropped event gap timeout + 409 STALE_SEQ."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post("/decide", json=make_start("S-d4", [], gap_timeout_ms=100))
        # Drop seq=2, send seq=4 and seq=3 out of order -> gap skips 2, processes 3 then 4
        t4 = asyncio.create_task(
            client.post("/decide", json=make_bill("S-d4", 4, "2026-12-10T22:04:00+06:00", amount=100))
        )
        await asyncio.sleep(0.02)
        t3 = asyncio.create_task(
            client.post("/decide", json=make_bill("S-d4", 3, "2026-12-10T22:03:00+06:00", amount=100))
        )
        r3, r4 = await asyncio.gather(t3, t4)
        assert r3.status_code == 200 and r4.status_code == 200
        # Late seq=2 -> 409 STALE_SEQ
        r2_late = await client.post(
            "/decide", json=make_bill("S-d4", 2, "2026-12-10T22:02:00+06:00", amount=100)
        )
        assert r2_late.status_code == 409 and r2_late.json() == {"error": "STALE_SEQ"}


@pytest.mark.asyncio
async def test_dim5_6_consequences_and_ledger() -> None:
    """Dimensions 5 & 6 (12m + 10m): freeze, analyst verdict, INTERNAL credit, hold capacity."""
    rules = [
        {
            "id": "R-FRAUD-PAYEE",
            "priority": 5,
            "enabled": True,
            "when": {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
            "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": True},
            "stop": True,
        },
        {
            "id": "R-HOLD-NEW",
            "priority": 10,
            "enabled": True,
            "when": {"fact": "counterparty.is_new", "op": "eq", "value": True},
            "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER"},
            "stop": True,
        },
    ]
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post(
            "/decide", json=make_start("S-d56", rules, hold_capacity_per_hour=1)
        )
        tr = lambda seq, ts, amt, rail="INTERNAL", cp="A-2", fs=None: {
            "session_id": "S-d56",
            "seq": seq,
            "type": "TRANSFER",
            "ts": ts,
            "received_at": ts,
            "customer": make_customer("C-1"),
            "account_id": "A-1",
            "amount": amt,
            "rail": rail,
            "device_id": "D-1",
            "geo": "Dhaka",
            "counterparty": {"account_id": cp, "bank": "Byte", "name": "B", "first_seen": fs},
        }
        # seq 2: HOLD 10000 to A-2 -> balance_after=90000, A-2 still 20000
        r2 = (await client.post("/decide", json=tr(2, "2026-12-10T22:05:00+06:00", 10000))).json()
        assert r2["decision"] == "HOLD" and r2["balance_after"] == 90000
        assert app.state.session_manager.sessions["S-d56"].accounts["A-2"] == 20000

        # seq 3: FRAUD verdict releases 10000 -> A-1 back to 100000, A-2 marked confirmed_fraud
        await client.post(
            "/decide",
            json={
                "session_id": "S-d56",
                "seq": 3,
                "type": "ANALYST_VERDICT",
                "ts": "2026-12-10T22:06:00+06:00",
                "received_at": "2026-12-10T22:06:00+06:00",
                "ref_seq": 2,
                "verdict": "FRAUD",
            },
        )
        assert app.state.session_manager.sessions["S-d56"].accounts["A-1"] == 100000

        # seq 4: Repeat transfer to A-2 -> DECLINE + FREEZE
        r4 = (await client.post("/decide", json=tr(4, "2026-12-10T22:10:00+06:00", 5000))).json()
        assert r4["decision"] == "DECLINE"
        assert r4["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]

        # seq 5: Next money-out -> ACCOUNT_FROZEN
        r5 = (await client.post("/decide", json=make_bill("S-d56", 5, "2026-12-10T22:12:00+06:00", amount=100))).json()
        assert r5["reason_codes"] == ["ACCOUNT_FROZEN"]

        # seq 6: Salary credit STILL credits frozen account (100000 -> 105000)
        r6 = (
            await client.post(
                "/decide",
                json={
                    "session_id": "S-d56",
                    "seq": 6,
                    "type": "SALARY_CREDIT",
                    "ts": "2026-12-10T22:15:00+06:00",
                    "received_at": "2026-12-10T22:15:00+06:00",
                    "customer": make_customer("C-1"),
                    "account_id": "A-1",
                    "amount": 5000,
                    "source": "Employer",
                },
            )
        ).json()
        assert r6["decision"] == "APPROVE" and r6["balance_after"] == 105000


@pytest.mark.asyncio
async def test_dim7_8_9_idempotency_validation_and_isolation() -> None:
    """Dimensions 7, 8 & 9 (9m + 7m + 6m): dup across RULES_UPDATE, 400 non-seq-consuming, multi-session isolation."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 3 isolated sessions sharing A-1 and seq=1..3
        await asyncio.gather(
            client.post("/decide", json=make_start("S-iso-1", [])),
            client.post(
                "/decide",
                json=make_start(
                    "S-iso-2",
                    [
                        {
                            "id": "R-DECLINE",
                            "priority": 1,
                            "enabled": True,
                            "when": {"fact": "event.amount", "op": "gte", "value": 100},
                            "then": {"decision": "DECLINE", "reason": "CARD_TESTING", "freeze": True},
                            "stop": True,
                        }
                    ],
                ),
            ),
            client.post(
                "/decide",
                json=make_start(
                    "S-iso-3",
                    [],
                    accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 1000}],
                ),
            ),
        )

        # Bad 400 on S-iso-1 does not consume seq=2
        r_bad = await client.post("/decide", json=make_bill("S-iso-1", 2, "2026-12-10T22:05:00+06:00", amount=0))
        assert r_bad.status_code == 400 and r_bad.json() == {"error": "INVALID_FIELD"}

        bill2 = make_bill("S-iso-1", 2, "2026-12-10T22:05:00+06:00", amount=5000)
        r_ok1 = (await client.post("/decide", json=bill2)).json()
        assert r_ok1["decision"] == "APPROVE" and r_ok1["balance_after"] == 95000

        # RULES_UPDATE changes rules to DECLINE everything
        await client.post(
            "/decide",
            json={
                "session_id": "S-iso-1",
                "seq": 3,
                "type": "RULES_UPDATE",
                "ts": "2026-12-10T22:06:00+06:00",
                "received_at": "2026-12-10T22:06:00+06:00",
                "rules": {
                    "version": "R-2",
                    "default": {"decision": "DECLINE", "reason": "CARD_TESTING"},
                    "rules": [],
                },
            },
        )
        # Duplicate of seq=2 AFTER RULES_UPDATE MUST still return first APPROVE response!
        r_dup = (await client.post("/decide", json=bill2)).json()
        assert r_dup == r_ok1

        # Payload mismatch on seq=2
        bill2_diff = copy.deepcopy(bill2)
        bill2_diff["amount"] = 5001
        r_pm = await client.post("/decide", json=bill2_diff)
        assert r_pm.status_code == 409 and r_pm.json() == {"error": "PAYLOAD_MISMATCH"}

        # S-iso-2 freezes A-1 while S-iso-3 hits INSUFFICIENT_FUNDS (isolation!)
        r_iso2 = (await client.post("/decide", json=make_bill("S-iso-2", 2, "2026-12-10T22:05:00+06:00", amount=5000))).json()
        r_iso3 = (await client.post("/decide", json=make_bill("S-iso-3", 2, "2026-12-10T22:05:00+06:00", amount=5000))).json()
        assert r_iso2["decision"] == "DECLINE" and r_iso2["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
        assert r_iso3["decision"] == "DECLINE" and r_iso3["reason_codes"] == ["INSUFFICIENT_FUNDS"]
        assert "A-1" not in app.state.session_manager.sessions["S-iso-1"].frozen_accounts
        assert "A-1" in app.state.session_manager.sessions["S-iso-2"].frozen_accounts
        assert "A-1" not in app.state.session_manager.sessions["S-iso-3"].frozen_accounts
