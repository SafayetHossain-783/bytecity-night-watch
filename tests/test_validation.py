"""Tests for strict request validation and schemas across all 15 event types."""

import copy
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.main import app
from app.schemas.events import ALL_EVENT_TYPES, ValidationError
from app.services.validator import validate_event_payload, validate_session_and_accounts

BASE_CUSTOMER = {
    "id": "C-113",
    "segment": "SALARIED",
    "age_band": "26-35",
    "account_age_days": 1460,
    "last_active_days": 1,
    "avg_monthly_out": 30000,
    "home_geo": "Rajshahi",
}

BASE_RULES = {
    "version": "R-1",
    "default": {"decision": "APPROVE", "reason": "NONE"},
    "rules": [],
}


def make_envelope(event_type: str, seq: int = 2) -> dict:
    return {
        "session_id": "S-014",
        "seq": seq,
        "type": event_type,
        "ts": "2026-12-10T23:20:00+06:00",
        "received_at": "2026-12-10T23:20:03+06:00",
    }


def make_valid_events() -> dict[str, dict]:
    return {
        "SESSION_START": {
            **make_envelope("SESSION_START", seq=1),
            "config": {
                "night_start": "2026-12-10T22:30:00+06:00",
                "night_end": "2026-12-11T04:00:00+06:00",
                "hold_capacity_per_hour": 5,
                "gap_timeout_ms": 1500,
                "accounts": [
                    {"account_id": "A-113", "customer_id": "C-113", "balance": 80000},
                    {"account_id": "A-114", "customer_id": "C-114", "balance": 0},
                ],
                "rules": copy.deepcopy(BASE_RULES),
            },
        },
        "SESSION_END": make_envelope("SESSION_END", seq=15),
        "RULES_UPDATE": {
            **make_envelope("RULES_UPDATE", seq=3),
            "rules": copy.deepcopy(BASE_RULES),
        },
        "ANALYST_VERDICT": {
            **make_envelope("ANALYST_VERDICT", seq=4),
            "ref_seq": 2,
            "verdict": "FRAUD",
        },
        "BENEFICIARY_ADD": {
            **make_envelope("BENEFICIARY_ADD", seq=5),
            "customer": copy.deepcopy(BASE_CUSTOMER),
            "beneficiary": {
                "account_id": "X-901",
                "bank": "City Bank",
                "name": "Karim Store",
            },
        },
        "BILL_PAY": {
            **make_envelope("BILL_PAY", seq=6),
            "customer": copy.deepcopy(BASE_CUSTOMER),
            "account_id": "A-113",
            "amount": 1200,
            "biller_category": "ELECTRICITY",
        },
        "CARD_TXN": {
            **make_envelope("CARD_TXN", seq=7),
            "customer": copy.deepcopy(BASE_CUSTOMER),
            "account_id": "A-113",
            "amount": 2500,
            "card_id": "CARD-1",
            "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
            "entry_mode": "POS",
        },
        "DEVICE_CHANGE": {
            **make_envelope("DEVICE_CHANGE", seq=8),
            "customer": copy.deepcopy(BASE_CUSTOMER),
            "old_device_id": "D-old",
            "new_device_id": "D-new",
        },
        "LOGIN": {
            **make_envelope("LOGIN", seq=9),
            "customer": copy.deepcopy(BASE_CUSTOMER),
            "device_id": "D-1",
            "geo": "Dhaka",
            "success": False,
        },
        "MFS_CASHOUT": {
            **make_envelope("MFS_CASHOUT", seq=10),
            "customer": copy.deepcopy(BASE_CUSTOMER),
            "account_id": "A-113",
            "amount": 5000,
            "agent_id": "AG-10",
            "geo": "Dhaka",
        },
        "PASSWORD_RESET": {
            **make_envelope("PASSWORD_RESET", seq=11),
            "customer": copy.deepcopy(BASE_CUSTOMER),
            "device_id": "D-1",
            "method": "SMS_OTP",
        },
        "REMITTANCE_IN": {
            **make_envelope("REMITTANCE_IN", seq=12),
            "customer": copy.deepcopy(BASE_CUSTOMER),
            "account_id": "A-113",
            "amount": 40000,
            "source_country": "MY",
        },
        "SALARY_CREDIT": {
            **make_envelope("SALARY_CREDIT", seq=13),
            "customer": copy.deepcopy(BASE_CUSTOMER),
            "account_id": "A-113",
            "amount": 60000,
            "source": "Acme Ltd",
        },
        "SIM_SWAP": {
            **make_envelope("SIM_SWAP", seq=14),
            "customer": copy.deepcopy(BASE_CUSTOMER),
        },
        "TRANSFER": {
            **make_envelope("TRANSFER", seq=16),
            "customer": copy.deepcopy(BASE_CUSTOMER),
            "account_id": "A-113",
            "amount": 15000,
            "rail": "NPSB",
            "device_id": "D-ff02",
            "geo": "Dhaka",
            "counterparty": {
                "account_id": "X-771",
                "bank": "Eastern Bank",
                "name": "Rakib Traders",
                "first_seen": None,
            },
            "memo": "invest bonus",
        },
    }


def test_all_15_valid_event_types_pass_validation() -> None:
    events = make_valid_events()
    assert set(events.keys()) == ALL_EVENT_TYPES
    for event_type, payload in events.items():
        validate_event_payload(payload)
        # Unknown extra fields must be ignored everywhere
        with_extra = copy.deepcopy(payload)
        with_extra["extra_unknown"] = {"nested": 123}
        if "customer" in with_extra:
            with_extra["customer"]["extra_field"] = "ignored"
        validate_event_payload(with_extra)


def test_optional_memo_and_edge_valid_values() -> None:
    events = make_valid_events()

    # avg_monthly_out == 0 is allowed
    t0 = copy.deepcopy(events["TRANSFER"])
    t0["customer"]["avg_monthly_out"] = 0
    validate_event_payload(t0)

    # memo omitted, null, empty string, and Bangla text are all valid
    del t0["memo"]
    validate_event_payload(t0)

    t0["memo"] = None
    validate_event_payload(t0)

    t0["memo"] = ""
    validate_event_payload(t0)

    t0["memo"] = "জরুরি টাকা"
    validate_event_payload(t0)

    # first_seen valid calendar date
    t0["counterparty"]["first_seen"] = "2026-01-15"
    validate_event_payload(t0)

    # MFS_CASHOUT with null and string memo
    mfs = copy.deepcopy(events["MFS_CASHOUT"])
    mfs["memo"] = None
    validate_event_payload(mfs)
    mfs["memo"] = "cash"
    validate_event_payload(mfs)


@pytest.mark.parametrize(
    "raw_body",
    [
        b"",
        b"{not valid json",
        b"[]",
        b'"just a string"',
        b"123",
        b"null",
        b"\xff\xfe",
    ],
)
def test_malformed_json_returns_400(raw_body: bytes) -> None:
    with TestClient(app) as client:
        resp = client.post(
            "/decide",
            content=raw_body,
            headers={"Content-Type": "application/json"},
        )
    assert resp.status_code == 400
    assert resp.json() == {"error": "MALFORMED_JSON"}


def test_missing_field_cases() -> None:
    events = make_valid_events()

    # Missing envelope field
    for field in ("session_id", "seq", "type", "ts", "received_at"):
        p = copy.deepcopy(events["SESSION_END"])
        del p[field]
        with pytest.raises(ValidationError) as exc:
            validate_event_payload(p)
        assert (exc.value.status_code, exc.value.error_code) == (400, "MISSING_FIELD")

        # Null envelope field
        p_null = copy.deepcopy(events["SESSION_END"])
        p_null[field] = None
        with pytest.raises(ValidationError) as exc2:
            validate_event_payload(p_null)
        assert (exc2.value.status_code, exc2.value.error_code) == (400, "MISSING_FIELD")

    # Missing type-specific field
    p_bp = copy.deepcopy(events["BILL_PAY"])
    del p_bp["biller_category"]
    with pytest.raises(ValidationError) as exc:
        validate_event_payload(p_bp)
    assert exc.value.error_code == "MISSING_FIELD"

    # Null required field
    p_bp_null = copy.deepcopy(events["BILL_PAY"])
    p_bp_null["amount"] = None
    with pytest.raises(ValidationError) as exc:
        validate_event_payload(p_bp_null)
    assert exc.value.error_code == "MISSING_FIELD"

    # Missing counterparty.first_seen key (even though null is allowed)
    p_tr = copy.deepcopy(events["TRANSFER"])
    del p_tr["counterparty"]["first_seen"]
    with pytest.raises(ValidationError) as exc:
        validate_event_payload(p_tr)
    assert exc.value.error_code == "MISSING_FIELD"

    # Missing nested customer.home_geo
    p_sim = copy.deepcopy(events["SIM_SWAP"])
    del p_sim["customer"]["home_geo"]
    with pytest.raises(ValidationError) as exc:
        validate_event_payload(p_sim)
    assert exc.value.error_code == "MISSING_FIELD"

    # Missing config.accounts
    p_start = copy.deepcopy(events["SESSION_START"])
    del p_start["config"]["accounts"]
    with pytest.raises(ValidationError) as exc:
        validate_event_payload(p_start)
    assert exc.value.error_code == "MISSING_FIELD"


def test_unknown_type_returns_400() -> None:
    payload = make_envelope("CRYPTO_BUY", seq=2)
    with TestClient(app) as client:
        resp = client.post("/decide", json=payload)
    assert resp.status_code == 400
    assert resp.json() == {"error": "UNKNOWN_TYPE"}


def test_invalid_field_cases() -> None:
    events = make_valid_events()

    invalid_mutations = [
        ("SESSION_END", lambda p: p.__setitem__("seq", True)),
        ("SESSION_END", lambda p: p.__setitem__("seq", 0)),
        ("SESSION_END", lambda p: p.__setitem__("seq", -1)),
        ("SESSION_END", lambda p: p.__setitem__("type", 123)),
        ("SESSION_END", lambda p: p.__setitem__("ts", "2026-12-10 23:20:00")),
        ("SESSION_END", lambda p: p.__setitem__("ts", "2026-12-10T23:20:00")),
        ("SESSION_END", lambda p: p.__setitem__("received_at", "not-a-ts")),
        ("TRANSFER", lambda p: p.__setitem__("amount", True)),
        ("TRANSFER", lambda p: p.__setitem__("amount", 0)),
        ("TRANSFER", lambda p: p.__setitem__("amount", -500)),
        ("TRANSFER", lambda p: p.__setitem__("amount", 50.5)),
        ("TRANSFER", lambda p: p.__setitem__("rail", "SWIFT")),
        ("TRANSFER", lambda p: p.__setitem__("memo", 123)),
        ("TRANSFER", lambda p: p["counterparty"].__setitem__("first_seen", "2026-02-30")),
        ("TRANSFER", lambda p: p["counterparty"].__setitem__("first_seen", "15-01-2026")),
        ("CARD_TXN", lambda p: p.__setitem__("entry_mode", "ATM")),
        ("ANALYST_VERDICT", lambda p: p.__setitem__("verdict", "UNKNOWN")),
        ("ANALYST_VERDICT", lambda p: p.__setitem__("ref_seq", 0)),
        ("LOGIN", lambda p: p.__setitem__("success", "true")),
        ("SIM_SWAP", lambda p: p["customer"].__setitem__("segment", "VIP")),
        ("SIM_SWAP", lambda p: p["customer"].__setitem__("age_band", "10-17")),
        ("SIM_SWAP", lambda p: p["customer"].__setitem__("avg_monthly_out", -1)),
        ("SIM_SWAP", lambda p: p["customer"].__setitem__("account_age_days", False)),
    ]

    for event_type, mutate in invalid_mutations:
        p = copy.deepcopy(events[event_type])
        mutate(p)
        with pytest.raises(ValidationError) as exc:
            validate_event_payload(p)
        assert (exc.value.status_code, exc.value.error_code) == (400, "INVALID_FIELD")


def test_decide_endpoint_returns_400_via_http() -> None:
    events = make_valid_events()
    bad = copy.deepcopy(events["TRANSFER"])
    bad["amount"] = -10
    with TestClient(app) as client:
        resp = client.post("/decide", json=bad)
    assert resp.status_code == 400
    assert resp.json() == {"error": "INVALID_FIELD"}


def test_session_and_account_validation() -> None:
    events = make_valid_events()
    known = {"A-113", "A-114"}

    # SESSION_START allowed even when known_accounts is None
    validate_session_and_accounts(events["SESSION_START"], None)

    # Non-SESSION_START without session -> UNKNOWN_SESSION
    with pytest.raises(ValidationError) as exc:
        validate_session_and_accounts(events["LOGIN"], None)
    assert (exc.value.status_code, exc.value.error_code) == (400, "UNKNOWN_SESSION")

    # Unknown source account on money event -> UNKNOWN_ACCOUNT
    bad_acct = copy.deepcopy(events["MFS_CASHOUT"])
    bad_acct["account_id"] = "A-999"
    with pytest.raises(ValidationError) as exc:
        validate_session_and_accounts(bad_acct, known)
    assert (exc.value.status_code, exc.value.error_code) == (400, "UNKNOWN_ACCOUNT")

    # External counterparty X-771 on NPSB transfer is valid
    validate_session_and_accounts(events["TRANSFER"], known)

    # INTERNAL transfer to unknown counterparty -> UNKNOWN_ACCOUNT
    bad_internal = copy.deepcopy(events["TRANSFER"])
    bad_internal["rail"] = "INTERNAL"
    bad_internal["counterparty"]["account_id"] = "X-771"
    with pytest.raises(ValidationError) as exc:
        validate_session_and_accounts(bad_internal, known)
    assert (exc.value.status_code, exc.value.error_code) == (400, "UNKNOWN_ACCOUNT")

    # INTERNAL transfer to known A-114 succeeds
    ok_internal = copy.deepcopy(events["TRANSFER"])
    ok_internal["rail"] = "INTERNAL"
    ok_internal["counterparty"]["account_id"] = "A-114"
    validate_session_and_accounts(ok_internal, known)


def test_night_0_deliveries_pass_validation() -> None:
    night0_path = Path(
        r"C:\Users\Safay\.gemini\antigravity\brain\c27af8a1-3f19-45f9-b803-29649aec35cc\scratch\spec\problem_set\Night_Watch_Night_0.json"
    )
    if not night0_path.exists():
        pytest.skip("Night_Watch_Night_0.json scratch file not present")
    data = json.loads(night0_path.read_text(encoding="utf-8"))
    known = {"A-113"}
    for delivery in data["deliveries"]:
        ev = delivery["event"]
        validate_event_payload(ev)
        validate_session_and_accounts(ev, None if ev["type"] == "SESSION_START" else known)
