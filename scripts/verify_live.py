"""Live deployment smoke-test script for Night Watch (/health + Night 0 P-03 replay)."""

import asyncio
import json
from pathlib import Path
import sys
import time

import httpx


NIGHT_0_EVENTS = [
    {
        "wave": "seq",
        "event": {
            "session_id": "S-014-LIVE",
            "seq": 1,
            "received_at": "2026-12-10T22:30:00+06:00",
            "ts": "2026-12-10T22:30:00+06:00",
            "type": "SESSION_START",
            "config": {
                "night_start": "2026-12-10T22:30:00+06:00",
                "night_end": "2026-12-11T04:00:00+06:00",
                "hold_capacity_per_hour": 5,
                "gap_timeout_ms": 1500,
                "accounts": [{"account_id": "A-113", "customer_id": "C-113", "balance": 80000}],
                "rules": {
                    "version": "R-1",
                    "default": {"decision": "APPROVE", "reason": "NONE"},
                    "rules": [
                        {
                            "id": "R-ATO-02",
                            "priority": 10,
                            "enabled": True,
                            "text": (
                                "If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer to a payee "
                                "they have never paid before, and on top of both of those either the amount is 50000 Taka "
                                "or more or the account has already sent 1 or more outgoing payments (transfers, MFS cash-outs, "
                                "card payments or bill payments) in the 10 minutes before this one, then decline it as an "
                                "account takeover, freeze the account, and don't check any further rules."
                            ),
                        }
                    ],
                },
            },
        },
        "expected": {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []},
    },
    {
        "wave": "seq",
        "event": {
            "session_id": "S-014-LIVE",
            "seq": 2,
            "received_at": "2026-12-10T22:40:02+06:00",
            "ts": "2026-12-10T22:40:00+06:00",
            "type": "LOGIN",
            "customer": {
                "id": "C-113",
                "segment": "SALARIED",
                "age_band": "26-35",
                "avg_monthly_out": 30000,
                "home_geo": "Rajshahi",
                "account_age_days": 1460,
                "last_active_days": 1,
            },
            "device_id": "D-ff02",
            "geo": "Dhaka",
            "success": False,
        },
        "expected": {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []},
    },
    {
        "wave": "ooo_3",
        "event": {
            "session_id": "S-014-LIVE",
            "seq": 3,
            "received_at": "2026-12-10T23:06:10+06:00",
            "ts": "2026-12-10T23:03:00+06:00",
            "type": "LOGIN",
            "customer": {
                "id": "C-113",
                "segment": "SALARIED",
                "age_band": "26-35",
                "avg_monthly_out": 30000,
                "home_geo": "Rajshahi",
                "account_age_days": 1460,
                "last_active_days": 1,
            },
            "device_id": "D-ff02",
            "geo": "Dhaka",
            "success": False,
        },
        "expected": {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []},
    },
    {
        "wave": "ooo_4",
        "event": {
            "session_id": "S-014-LIVE",
            "seq": 4,
            "received_at": "2026-12-10T23:05:04+06:00",
            "ts": "2026-12-10T23:05:00+06:00",
            "type": "SIM_SWAP",
            "customer": {
                "id": "C-113",
                "segment": "SALARIED",
                "age_band": "26-35",
                "avg_monthly_out": 30000,
                "home_geo": "Rajshahi",
                "account_age_days": 1460,
                "last_active_days": 1,
            },
        },
        "expected": {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []},
    },
    {
        "wave": "seq",
        "event": {
            "session_id": "S-014-LIVE",
            "seq": 5,
            "received_at": "2026-12-10T23:10:00+06:00",
            "ts": "2026-12-10T23:10:00+06:00",
            "type": "RULES_UPDATE",
            "rules": {
                "version": "R-2",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [
                    {
                        "id": "R-ATO-02",
                        "priority": 10,
                        "enabled": True,
                        "text": (
                            "Decline it as an account takeover and freeze the account when three things come together: "
                            "the customer's latest SIM swap was 60 minutes ago or less, it's a transfer to a payee this "
                            "customer has never paid before, and either the amount is at least 50000 Taka or this account "
                            "already made at least 1 outgoing payment (a transfer, MFS cash-out, card payment or bill payment) "
                            "in the 10 minutes before this one. Once that matches, don't check any further rules."
                        ),
                    },
                    {
                        "id": "R-ATO-03",
                        "priority": 20,
                        "enabled": True,
                        "text": (
                            "If the customer has failed to log in 2 or more times in the 45 minutes before this event, "
                            "and their SIM was swapped 60 minutes ago or less, hold it for the analysts as an account "
                            "takeover, and keep checking the rest."
                        ),
                    },
                ],
            },
        },
        "expected": {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []},
    },
    {
        "wave": "seq",
        "event": {
            "session_id": "S-014-LIVE",
            "seq": 6,
            "received_at": "2026-12-10T23:20:03+06:00",
            "ts": "2026-12-10T23:20:00+06:00",
            "type": "TRANSFER",
            "customer": {
                "id": "C-113",
                "segment": "SALARIED",
                "age_band": "26-35",
                "avg_monthly_out": 30000,
                "home_geo": "Rajshahi",
                "account_age_days": 1460,
                "last_active_days": 1,
            },
            "account_id": "A-113",
            "rail": "NPSB",
            "device_id": "D-ff02",
            "geo": "Dhaka",
            "counterparty": {
                "account_id": "X-771",
                "bank": "Eastern Bank",
                "name": "Rakib Traders",
                "first_seen": None,
            },
            "amount": 15000,
            "memo": "invest bonus",
        },
        "expected": {
            "decision": "HOLD",
            "reason_codes": ["ACCOUNT_TAKEOVER"],
            "matched_rules": ["R-ATO-03"],
            "actions": [],
            "balance_after": 65000,
            "facts": {
                "f.mins_since_sim_swap": 15,
                "counterparty.is_new": True,
                "f.out_count_10m": 0,
                "f.failed_logins_45m": 2,
            },
        },
    },
    {
        "wave": "seq",
        "event": {
            "session_id": "S-014-LIVE",
            "seq": 7,
            "received_at": "2026-12-10T23:30:00+06:00",
            "ts": "2026-12-10T23:30:00+06:00",
            "type": "SESSION_END",
        },
        "expected": {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []},
    },
]


def _check_body(seq: int, actual: dict, expected: dict) -> None:
    for k, v in expected.items():
        if actual.get(k) != v:
            raise AssertionError(f"seq={seq} mismatch on '{k}': expected {v!r}, got {actual.get(k)!r}")


async def verify(base_url: str) -> None:
    base = base_url.rstrip("/")
    suffix = str(int(time.time()))
    events = json.loads(json.dumps(NIGHT_0_EVENTS))
    for item in events:
        item["event"]["session_id"] = f"S-014-LIVE-{suffix}"

    async with httpx.AsyncClient(timeout=30.0) as client:
        t0 = time.monotonic()
        r_health = await client.get(f"{base}/health")
        assert r_health.status_code == 200, f"/health status={r_health.status_code}"
        assert r_health.json() == {"status": "ok"}, f"/health body={r_health.json()}"
        print(f"GET /health -> 200 OK ({(time.monotonic() - t0)*1000:.0f} ms)")

        by_seq = {item["event"]["seq"]: item for item in events}

        for seq in (1, 2):
            t = time.monotonic()
            resp = await client.post(f"{base}/decide", json=by_seq[seq]["event"])
            assert resp.status_code == 200, f"seq={seq} status={resp.status_code} {resp.text}"
            _check_body(seq, resp.json(), by_seq[seq]["expected"])
            print(f"POST /decide seq={seq} -> 200 OK ({(time.monotonic() - t)*1000:.0f} ms)")

        # OOO wave [4, 3]
        t = time.monotonic()
        t4 = asyncio.create_task(client.post(f"{base}/decide", json=by_seq[4]["event"]))
        await asyncio.sleep(0.05)
        t3 = asyncio.create_task(client.post(f"{base}/decide", json=by_seq[3]["event"]))
        r4, r3 = await asyncio.gather(t4, t3)
        assert r4.status_code == 200 and r3.status_code == 200
        _check_body(4, r4.json(), by_seq[4]["expected"])
        _check_body(3, r3.json(), by_seq[3]["expected"])
        print(f"POST /decide OOO [4, 3] -> 200 OK ({(time.monotonic() - t)*1000:.0f} ms)")

        for seq in (5, 6, 7):
            t = time.monotonic()
            resp = await client.post(f"{base}/decide", json=by_seq[seq]["event"])
            assert resp.status_code == 200, f"seq={seq} status={resp.status_code} {resp.text}"
            _check_body(seq, resp.json(), by_seq[seq]["expected"])
            print(f"POST /decide seq={seq} -> 200 OK ({(time.monotonic() - t)*1000:.0f} ms)")

    print("ALL LIVE CHECKS PASSED!")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/verify_live.py <BASE_URL>")
        sys.exit(1)
    asyncio.run(verify(sys.argv[1]))
