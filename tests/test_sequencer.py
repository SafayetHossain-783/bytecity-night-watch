"""Tests for per-session sequencing, OOO buffering, idempotency, and concurrency."""

import asyncio
import copy
import random

import httpx
import pytest

from app.main import app
from app.services.engine import NightWatchEngine
from app.services.sequencer import SessionManager, default_event_processor


@pytest.fixture(autouse=True)
def reset_sessions() -> None:
    app.state.session_manager = SessionManager(processor=NightWatchEngine().process_event)
    yield
    app.state.session_manager.reset()


def make_start(session_id: str = "S-1", gap_timeout_ms: int = 120) -> dict:
    return {
        "session_id": session_id,
        "seq": 1,
        "type": "SESSION_START",
        "ts": "2026-12-10T22:30:00+06:00",
        "received_at": "2026-12-10T22:30:00+06:00",
        "config": {
            "night_start": "2026-12-10T22:30:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": 5,
            "gap_timeout_ms": gap_timeout_ms,
            "accounts": [
                {"account_id": "A-1", "customer_id": "C-1", "balance": 50000},
                {"account_id": "A-2", "customer_id": "C-2", "balance": 20000},
            ],
            "rules": {
                "version": "R-1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [],
            },
        },
    }


def make_login(session_id: str = "S-1", seq: int = 2, success: bool = False) -> dict:
    sec = f"{seq % 60:02d}"
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "LOGIN",
        "ts": f"2026-12-10T22:31:{sec}+06:00",
        "received_at": f"2026-12-10T22:31:{sec}+06:00",
        "customer": {
            "id": "C-1",
            "segment": "SALARIED",
            "age_band": "26-35",
            "account_age_days": 100,
            "last_active_days": 1,
            "avg_monthly_out": 10000,
            "home_geo": "Dhaka",
        },
        "device_id": "D-1",
        "geo": "Dhaka",
        "success": success,
    }


def make_bill_pay(
    session_id: str = "S-1", seq: int = 2, account_id: str = "A-1", amount: int = 1000
) -> dict:
    sec = f"{seq % 60:02d}"
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "BILL_PAY",
        "ts": f"2026-12-10T22:32:{sec}+06:00",
        "received_at": f"2026-12-10T22:32:{sec}+06:00",
        "customer": {
            "id": "C-1",
            "segment": "SALARIED",
            "age_band": "26-35",
            "account_age_days": 100,
            "last_active_days": 1,
            "avg_monthly_out": 10000,
            "home_geo": "Dhaka",
        },
        "account_id": account_id,
        "amount": amount,
        "biller_category": "ELECTRICITY",
    }


def make_end(session_id: str = "S-1", seq: int = 3) -> dict:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "SESSION_END",
        "ts": "2026-12-10T23:59:00+06:00",
        "received_at": "2026-12-10T23:59:00+06:00",
    }


@pytest.mark.asyncio
async def test_inorder_and_400_does_not_consume_seq() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Unknown session -> 400 UNKNOWN_SESSION
        r_unknown = await client.post("/decide", json=make_login("NO-SUCH", seq=2))
        assert r_unknown.status_code == 400
        assert r_unknown.json() == {"error": "UNKNOWN_SESSION"}

        # Start session
        r_start = await client.post("/decide", json=make_start("S-1"))
        assert r_start.status_code == 200
        assert r_start.json()["decision"] == "ACK"

        # Unknown account at seq=2 -> 400 UNKNOWN_ACCOUNT, must NOT consume seq=2
        r_bad_acct = await client.post(
            "/decide", json=make_bill_pay("S-1", seq=2, account_id="A-999")
        )
        assert r_bad_acct.status_code == 400
        assert r_bad_acct.json() == {"error": "UNKNOWN_ACCOUNT"}

        # Valid event at seq=2 succeeds afterward
        r_ok = await client.post("/decide", json=make_bill_pay("S-1", seq=2, account_id="A-1"))
        assert r_ok.status_code == 200
        assert r_ok.json()["decision"] == "APPROVE"
        assert r_ok.json()["balance_after"] == 49000

        r_end = await client.post("/decide", json=make_end("S-1", seq=3))
        assert r_end.status_code == 200
        assert [e["seq"] for e in app.state.session_manager.sessions["S-1"].history] == [1, 2, 3]


@pytest.mark.asyncio
async def test_duplicate_idempotency_and_422_caching() -> None:
    async def custom_proc(session, event):
        if event["type"] == "RULES_UPDATE":
            return (422, {"error": "COMPILATION_FAILED"})
        return await default_event_processor(session, event)

    app.state.session_manager = SessionManager(processor=custom_proc)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        start = make_start("S-dup")
        assert (await client.post("/decide", json=start)).status_code == 200

        # Mutate balance manually to verify duplicate SESSION_START does not reset state
        app.state.session_manager.sessions["S-dup"].accounts["A-1"] = 12345

        r_start_dup = await client.post("/decide", json=start)
        assert r_start_dup.status_code == 200
        assert r_start_dup.json()["decision"] == "ACK"
        assert app.state.session_manager.sessions["S-dup"].accounts["A-1"] == 12345

        # 422 takes its seq turn and duplicates return the same 422
        ru = {
            "session_id": "S-dup",
            "seq": 2,
            "type": "RULES_UPDATE",
            "ts": "2026-12-10T22:40:00+06:00",
            "received_at": "2026-12-10T22:40:00+06:00",
            "rules": {
                "version": "R-2",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [],
            },
        }
        r1 = await client.post("/decide", json=ru)
        r2 = await client.post("/decide", json=ru)
        assert r1.status_code == 422
        assert r1.json() == {"error": "COMPILATION_FAILED"}
        assert r2.status_code == 422
        assert r2.json() == {"error": "COMPILATION_FAILED"}


@pytest.mark.asyncio
async def test_payload_mismatch_processed_pending_and_inflight() -> None:
    gate = asyncio.Event()

    async def gated_proc(session, event):
        if event["seq"] == 2:
            await gate.wait()
        return await default_event_processor(session, event)

    app.state.session_manager = SessionManager(processor=gated_proc)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post("/decide", json=make_start("S-pm"))

        # Mismatch on processed seq=1
        bad_start = make_start("S-pm")
        bad_start["config"]["hold_capacity_per_hour"] = 99
        r_pm1 = await client.post("/decide", json=bad_start)
        assert r_pm1.status_code == 409
        assert r_pm1.json() == {"error": "PAYLOAD_MISMATCH"}

        # Launch seq=2 (will wait on gate -> in_flight), plus buffered seq=4 (pending)
        ev2 = make_login("S-pm", seq=2, success=False)
        ev2["extra"] = 1
        t2 = asyncio.create_task(client.post("/decide", json=ev2))
        await asyncio.sleep(0.02)

        # In-flight mismatch (extra: True vs 1!)
        ev2_diff = copy.deepcopy(ev2)
        ev2_diff["extra"] = True
        r_inflight_pm = await client.post("/decide", json=ev2_diff)
        assert r_inflight_pm.status_code == 409
        assert r_inflight_pm.json() == {"error": "PAYLOAD_MISMATCH"}

        # In-flight exact duplicate awaits same future
        t2_dup = asyncio.create_task(client.post("/decide", json=ev2))

        # Pending mismatch while seq=4 is buffered behind seq=2/3
        ev4 = make_login("S-pm", seq=4, success=False)
        t4 = asyncio.create_task(client.post("/decide", json=ev4))
        await asyncio.sleep(0.02)

        ev4_diff = make_login("S-pm", seq=4, success=True)
        r_pending_pm = await client.post("/decide", json=ev4_diff)
        assert r_pending_pm.status_code == 409
        assert r_pending_pm.json() == {"error": "PAYLOAD_MISMATCH"}

        # Unblock seq=2 and deliver seq=3
        gate.set()
        r2, r2_dup = await asyncio.gather(t2, t2_dup)
        assert r2.status_code == 200 and r2_dup.status_code == 200
        r3 = await client.post("/decide", json=make_login("S-pm", seq=3))
        assert r3.status_code == 200
        r4 = await t4
        assert r4.status_code == 200


@pytest.mark.asyncio
async def test_ooo_wave_4_before_3() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post("/decide", json=make_start("S-ooo", gap_timeout_ms=300))
        await client.post("/decide", json=make_login("S-ooo", seq=2))

        t4 = asyncio.create_task(client.post("/decide", json=make_login("S-ooo", seq=4)))
        await asyncio.sleep(0.03)
        t3 = asyncio.create_task(client.post("/decide", json=make_login("S-ooo", seq=3)))

        r3, r4 = await asyncio.gather(t3, t4)
        assert r3.status_code == 200 and r3.json()["decision"] == "ACK"
        assert r4.status_code == 200 and r4.json()["decision"] == "ACK"

        hist_seqs = [e["seq"] for e in app.state.session_manager.sessions["S-ooo"].history]
        assert hist_seqs == [1, 2, 3, 4]


@pytest.mark.asyncio
async def test_gap_timeout_and_stale_seq_single_and_double_drop() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post("/decide", json=make_start("S-gap", gap_timeout_ms=100))
        await client.post("/decide", json=make_login("S-gap", seq=2))

        # Drop seq=3, send seq=4 -> resolves after ~100ms
        r4 = await client.post("/decide", json=make_login("S-gap", seq=4))
        assert r4.status_code == 200

        # Late seq=3 -> 409 STALE_SEQ
        r3_late = await client.post("/decide", json=make_login("S-gap", seq=3))
        assert r3_late.status_code == 409
        assert r3_late.json() == {"error": "STALE_SEQ"}

        # Double consecutive drop: drop 5 and 6, send 7 and 8
        t7 = asyncio.create_task(client.post("/decide", json=make_login("S-gap", seq=7)))
        await asyncio.sleep(0.02)
        t8 = asyncio.create_task(client.post("/decide", json=make_login("S-gap", seq=8)))
        r7, r8 = await asyncio.gather(t7, t8)
        assert r7.status_code == 200 and r8.status_code == 200

        r5_late = await client.post("/decide", json=make_login("S-gap", seq=5))
        r6_late = await client.post("/decide", json=make_login("S-gap", seq=6))
        assert r5_late.status_code == 409 and r5_late.json() == {"error": "STALE_SEQ"}
        assert r6_late.status_code == 409 and r6_late.json() == {"error": "STALE_SEQ"}

        hist_seqs = [e["seq"] for e in app.state.session_manager.sessions["S-gap"].history]
        assert hist_seqs == [1, 2, 4, 7, 8]


@pytest.mark.asyncio
async def test_slow_inflight_not_skipped_by_gap_timeout() -> None:
    async def slow_seq2_proc(session, event):
        if event["seq"] == 2:
            await asyncio.sleep(0.22)
        return await default_event_processor(session, event)

    app.state.session_manager = SessionManager(processor=slow_seq2_proc)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post("/decide", json=make_start("S-slow", gap_timeout_ms=80))

        t2 = asyncio.create_task(client.post("/decide", json=make_login("S-slow", seq=2)))
        await asyncio.sleep(0.02)
        t3 = asyncio.create_task(client.post("/decide", json=make_login("S-slow", seq=3)))

        r2, r3 = await asyncio.gather(t2, t3)
        assert r2.status_code == 200
        assert r3.status_code == 200
        hist_seqs = [e["seq"] for e in app.state.session_manager.sessions["S-slow"].history]
        assert hist_seqs == [1, 2, 3]


@pytest.mark.asyncio
async def test_rush_hour_30_concurrent_shuffled_requests() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post("/decide", json=make_start("S-rush", gap_timeout_ms=500))

        seqs = list(range(2, 32))
        random.Random(42).shuffle(seqs)
        responses = await asyncio.gather(
            *[client.post("/decide", json=make_login("S-rush", seq=s)) for s in seqs]
        )
        assert all(r.status_code == 200 for r in responses)
        hist_seqs = [e["seq"] for e in app.state.session_manager.sessions["S-rush"].history]
        assert hist_seqs == list(range(1, 32))


@pytest.mark.asyncio
async def test_multi_session_isolation() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await asyncio.gather(
            client.post("/decide", json=make_start("S-A")),
            client.post("/decide", json=make_start("S-B")),
        )
        results = await asyncio.gather(
            client.post("/decide", json=make_login("S-A", seq=2)),
            client.post("/decide", json=make_login("S-B", seq=2)),
            client.post("/decide", json=make_end("S-A", seq=3)),
            client.post("/decide", json=make_end("S-B", seq=3)),
        )
        assert all(r.status_code == 200 for r in results)
        assert [e["seq"] for e in app.state.session_manager.sessions["S-A"].history] == [1, 2, 3]
        assert [e["seq"] for e in app.state.session_manager.sessions["S-B"].history] == [1, 2, 3]
