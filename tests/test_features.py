"""Comprehensive tests for all 8 built-in facts and 49 §2 keyword-table features."""

import json
from pathlib import Path

from app.services.features import (
    BUILTIN_FACTS,
    FEATURE_SPECS,
    compute_feature,
    compute_response_facts,
    resolve_builtin_fact,
    resolve_event_field,
    resolve_fact,
)
from app.services.sequencer import SessionState
from app.services.validator import parse_iso_timestamp


def make_session() -> SessionState:
    return SessionState(
        session_id="S-feat",
        config={},
        gap_timeout_ms=1500,
        hold_capacity_per_hour=5,
        accounts={"A-1": 80000, "A-2": 10000},
        account_customer={"A-1": "C-1", "A-2": "C-2"},
    )


def add_hist(session: SessionState, event: dict) -> None:
    session.history.append(event)
    session.history_ts.append(parse_iso_timestamp(event["ts"]))
    session.events_by_seq[event["seq"]] = event


def make_customer(
    cust_id: str = "C-1",
    avg_monthly_out: int = 30000,
    home_geo: str = "Rajshahi",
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


def make_transfer(
    seq: int,
    ts: str,
    *,
    account_id: str = "A-1",
    cust_id: str = "C-1",
    amount: int = 15000,
    cp_id: str = "X-771",
    first_seen: str | None = None,
    device_id: str = "D-1",
    geo: str = "Dhaka",
    memo: str | None = "hi",
    avg_monthly_out: int = 30000,
    home_geo: str = "Rajshahi",
) -> dict:
    ev = {
        "session_id": "S-feat",
        "seq": seq,
        "type": "TRANSFER",
        "ts": ts,
        "received_at": ts,
        "customer": make_customer(cust_id, avg_monthly_out, home_geo),
        "account_id": account_id,
        "amount": amount,
        "rail": "NPSB",
        "device_id": device_id,
        "geo": geo,
        "counterparty": {
            "account_id": cp_id,
            "bank": "Eastern Bank",
            "name": "Payee",
            "first_seen": first_seen,
        },
    }
    if memo is not None:
        ev["memo"] = memo
    return ev


def make_login(
    seq: int,
    ts: str,
    *,
    cust_id: str = "C-1",
    device_id: str = "D-1",
    success: bool = False,
) -> dict:
    return {
        "session_id": "S-feat",
        "seq": seq,
        "type": "LOGIN",
        "ts": ts,
        "received_at": ts,
        "customer": make_customer(cust_id),
        "device_id": device_id,
        "geo": "Dhaka",
        "success": success,
    }


def test_exact_keyword_counts() -> None:
    assert len(BUILTIN_FACTS) == 8
    assert len(FEATURE_SPECS) == 49


def test_event_field_resolution() -> None:
    ev = make_transfer(2, "2026-12-10T23:00:00+06:00", memo="", first_seen=None)
    ev["tags"] = ["a", "b"]
    assert resolve_event_field(ev, "event.amount") == 15000
    assert resolve_event_field(ev, "event.customer.segment") == "SALARIED"
    assert resolve_event_field(ev, "event.memo") == ""  # empty string is present
    assert resolve_event_field(ev, "event.counterparty.first_seen") is None
    assert resolve_event_field(ev, "event.nonexistent") is None
    assert resolve_event_field(ev, "event.tags.0") is None  # arrays cannot be addressed


def test_all_8_builtin_facts() -> None:
    session = make_session()
    session.confirmed_fraud_payees.add("X-FRAUD")
    add_hist(
        session,
        {
            "session_id": "S-feat",
            "seq": 1,
            "type": "BENEFICIARY_ADD",
            "ts": "2026-12-10T22:00:00+06:00",
            "received_at": "2026-12-10T22:00:00+06:00",
            "customer": make_customer("C-1"),
            "beneficiary": {"account_id": "X-771", "bank": "EBL", "name": "R"},
        },
    )
    add_hist(
        session,
        {
            "session_id": "S-feat",
            "seq": 2,
            "type": "BENEFICIARY_ADD",
            "ts": "2026-12-10T22:45:00+06:00",
            "received_at": "2026-12-10T22:45:00+06:00",
            "customer": make_customer("C-1"),
            "beneficiary": {"account_id": "X-771", "bank": "EBL", "name": "R"},
        },
    )

    # Transfer at 2026-12-10T18:05:30Z == 2026-12-11T00:05:30+06:00 (Dhaka midnight hour 0)
    tr = make_transfer(
        3,
        "2026-12-10T18:05:30Z",
        amount=5000000000,
        avg_monthly_out=0,
        cp_id="X-771",
        first_seen="2026-12-10",
        geo="Rajshahi",
        home_geo="Rajshahi",
    )
    tr_ts = parse_iso_timestamp(tr["ts"])

    assert resolve_builtin_fact(session, tr, tr_ts, "account.balance") == 80000
    assert resolve_builtin_fact(session, tr, tr_ts, "txn.hour") == 0
    assert resolve_builtin_fact(session, tr, tr_ts, "txn.geo_is_home") is True
    assert (
        resolve_builtin_fact(session, tr, tr_ts, "txn.amount_pct_of_monthly_avg")
        == 500000000000
    )
    assert resolve_builtin_fact(session, tr, tr_ts, "counterparty.is_new") is False
    assert resolve_builtin_fact(session, tr, tr_ts, "counterparty.first_seen_days") == 1
    assert resolve_builtin_fact(session, tr, tr_ts, "counterparty.confirmed_fraud") is False
    # 2026-12-11T00:05:30+06:00 - 2026-12-10T22:45:00+06:00 = 80m 30s -> 80
    assert (
        resolve_builtin_fact(
            session, tr, tr_ts, "counterparty.mins_since_beneficiary_add"
        )
        == 80
    )

    # Confirmed fraud payee check
    tr_fraud = make_transfer(4, "2026-12-11T00:10:00+06:00", cp_id="X-FRAUD")
    assert (
        resolve_builtin_fact(
            session,
            tr_fraud,
            parse_iso_timestamp(tr_fraud["ts"]),
            "counterparty.confirmed_fraud",
        )
        is True
    )

    # BILL_PAY has no geo and no counterparty
    bp = {
        "session_id": "S-feat",
        "seq": 5,
        "type": "BILL_PAY",
        "ts": "2026-12-11T01:00:00+06:00",
        "received_at": "2026-12-11T01:00:00+06:00",
        "customer": make_customer("C-1"),
        "account_id": "A-1",
        "amount": 35,
        "biller_category": "GAS",
    }
    bp_ts = parse_iso_timestamp(bp["ts"])
    assert resolve_builtin_fact(session, bp, bp_ts, "account.balance") == 80000
    assert resolve_builtin_fact(session, bp, bp_ts, "txn.hour") == 1
    assert resolve_builtin_fact(session, bp, bp_ts, "txn.geo_is_home") is None
    assert resolve_builtin_fact(session, bp, bp_ts, "txn.amount_pct_of_monthly_avg") == 0
    assert resolve_builtin_fact(session, bp, bp_ts, "counterparty.is_new") is None
    assert resolve_builtin_fact(session, bp, bp_ts, "counterparty.first_seen_days") is None
    assert resolve_builtin_fact(session, bp, bp_ts, "counterparty.confirmed_fraud") is None
    assert (
        resolve_builtin_fact(
            session, bp, bp_ts, "counterparty.mins_since_beneficiary_add"
        )
        is None
    )


def test_window_boundaries_and_missing_key_on_current_event() -> None:
    session = make_session()
    # Exact boundary: current t = 23:20:00, W = 10m -> [23:10:00, 23:20:00]
    add_hist(
        session,
        make_transfer(1, "2026-12-10T23:09:59+06:00", amount=100),  # 1s outside -> excluded
    )
    add_hist(
        session,
        make_transfer(2, "2026-12-10T23:10:00+06:00", amount=200),  # exact t-W -> included
    )
    add_hist(
        session,
        make_transfer(3, "2026-12-10T23:20:00+06:00", amount=300),  # exact t -> included
    )

    cur = make_transfer(4, "2026-12-10T23:20:00+06:00", amount=400)
    cur_ts = parse_iso_timestamp(cur["ts"])
    assert compute_feature(session, cur, cur_ts, "f.out_count_10m") == 2
    assert compute_feature(session, cur, cur_ts, "f.out_sum_15m") == 600
    assert compute_feature(session, cur, cur_ts, "f.out_sum_30m") == 600
    # Inclusive variant includes current (400) -> 1000
    assert compute_feature(session, cur, cur_ts, "f.out_sum_30m_inc") == 1000

    # TRANSFER has no card_id -> card features MUST return None (not 0!)
    assert compute_feature(session, cur, cur_ts, "f.card_count_10m") is None
    assert compute_feature(session, cur, cur_ts, "f.small_card_10m") is None


def test_all_6_inclusive_and_distinct_typed_features() -> None:
    session = make_session()
    add_hist(
        session,
        {
            "session_id": "S-feat",
            "seq": 1,
            "type": "MFS_CASHOUT",
            "ts": "2026-12-10T22:10:00+06:00",
            "received_at": "2026-12-10T22:10:00+06:00",
            "customer": make_customer("C-1"),
            "account_id": "A-1",
            "amount": 1000,
            "agent_id": "AG-1",
            "geo": "Dhaka",
        },
    )
    cur_mfs = {
        "session_id": "S-feat",
        "seq": 2,
        "type": "MFS_CASHOUT",
        "ts": "2026-12-10T22:30:00+06:00",
        "received_at": "2026-12-10T22:30:00+06:00",
        "customer": make_customer("C-1"),
        "account_id": "A-1",
        "amount": 2500,
        "agent_id": "AG-2",
        "geo": "Dhaka",
    }
    ts_mfs = parse_iso_timestamp(cur_mfs["ts"])
    # f.agents_90m is inclusive -> AG-1 and AG-2 = 2
    assert compute_feature(session, cur_mfs, ts_mfs, "f.agents_90m") == 2
    # f.cash_count_60m is exclusive -> 1; f.cash_max_45m is exclusive -> 1000
    assert compute_feature(session, cur_mfs, ts_mfs, "f.cash_count_60m") == 1
    assert compute_feature(session, cur_mfs, ts_mfs, "f.cash_max_45m") == 1000

    # Card max inclusive vs exclusive
    add_hist(
        session,
        {
            "session_id": "S-feat",
            "seq": 3,
            "type": "CARD_TXN",
            "ts": "2026-12-10T22:20:00+06:00",
            "received_at": "2026-12-10T22:20:00+06:00",
            "customer": make_customer("C-1"),
            "account_id": "A-1",
            "amount": 50,
            "card_id": "CARD-1",
            "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
            "entry_mode": "ONLINE",
        },
    )
    cur_card = {
        "session_id": "S-feat",
        "seq": 4,
        "type": "CARD_TXN",
        "ts": "2026-12-10T22:25:00+06:00",
        "received_at": "2026-12-10T22:25:00+06:00",
        "customer": make_customer("C-1"),
        "account_id": "A-1",
        "amount": 900,
        "card_id": "CARD-1",
        "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
        "entry_mode": "ONLINE",
    }
    ts_card = parse_iso_timestamp(cur_card["ts"])
    assert compute_feature(session, cur_card, ts_card, "f.card_max_120m") == 900
    assert compute_feature(session, cur_card, ts_card, "f.card_max_30m") == 50
    assert compute_feature(session, cur_card, ts_card, "f.small_card_10m") == 1
    assert compute_feature(session, cur_card, ts_card, "f.card_cnt_5m") == 1

    # Payee sender distinctness (inclusive vs exclusive + typed values 1 vs True)
    t_prev1 = make_transfer(5, "2026-12-10T22:50:00+06:00", account_id="A-1", cp_id="X-MULE")
    t_prev2 = make_transfer(6, "2026-12-10T22:52:00+06:00", account_id="A-1", cp_id="X-MULE")
    add_hist(session, t_prev1)
    add_hist(session, t_prev2)
    cur_tr = make_transfer(7, "2026-12-10T22:55:00+06:00", account_id="A-2", cp_id="X-MULE")
    ts_tr = parse_iso_timestamp(cur_tr["ts"])
    assert compute_feature(session, cur_tr, ts_tr, "f.payers_60m") == 1
    assert compute_feature(session, cur_tr, ts_tr, "f.senders_15m") == 2
    assert compute_feature(session, cur_tr, ts_tr, "f.senders_to_cp_60m") == 2
    assert compute_feature(session, cur_tr, ts_tr, "f.cp_senders_30m") == 2


def test_last_memo_does_not_fall_back_if_latest_has_no_memo() -> None:
    session = make_session()
    add_hist(session, make_transfer(1, "2026-12-10T22:00:00+06:00", memo="old secret"))
    add_hist(session, make_transfer(2, "2026-12-10T22:10:00+06:00", memo=None))

    cur = make_transfer(3, "2026-12-10T22:15:00+06:00", memo="now")
    cur_ts = parse_iso_timestamp(cur["ts"])
    assert compute_feature(session, cur, cur_ts, "f.last_memo") is None
    assert compute_feature(session, cur, cur_ts, "f.last_out_memo") is None

    # Now add MFS_CASHOUT with memo -> f.last_out_memo sees it, f.last_memo stays None
    add_hist(
        session,
        {
            "session_id": "S-feat",
            "seq": 4,
            "type": "MFS_CASHOUT",
            "ts": "2026-12-10T22:20:00+06:00",
            "received_at": "2026-12-10T22:20:00+06:00",
            "customer": make_customer("C-1"),
            "account_id": "A-1",
            "amount": 500,
            "agent_id": "AG-1",
            "geo": "Dhaka",
            "memo": "cash memo",
        },
    )
    cur2 = make_transfer(5, "2026-12-10T22:25:00+06:00", memo="later")
    cur2_ts = parse_iso_timestamp(cur2["ts"])
    assert compute_feature(session, cur2, cur2_ts, "f.last_out_memo") == "cash memo"
    assert compute_feature(session, cur2, cur2_ts, "f.last_memo") is None


def test_mins_since_and_filtered_features() -> None:
    session = make_session()
    add_hist(session, make_login(1, "2026-12-10T22:00:00+06:00", device_id="D-1", success=False))
    add_hist(session, make_login(2, "2026-12-10T22:05:00+06:00", device_id="D-2", success=True))
    add_hist(
        session,
        {
            "session_id": "S-feat",
            "seq": 3,
            "type": "DEVICE_CHANGE",
            "ts": "2026-12-10T22:10:00+06:00",
            "received_at": "2026-12-10T22:10:00+06:00",
            "customer": make_customer("C-1"),
            "old_device_id": "D-1",
            "new_device_id": "D-3",
        },
    )
    add_hist(
        session,
        {
            "session_id": "S-feat",
            "seq": 4,
            "type": "PASSWORD_RESET",
            "ts": "2026-12-10T22:12:00+06:00",
            "received_at": "2026-12-10T22:12:00+06:00",
            "customer": make_customer("C-1"),
            "device_id": "D-3",
            "method": "CALL_CENTER",
        },
    )
    add_hist(
        session,
        make_transfer(5, "2026-12-10T22:15:00+06:00", device_id="D-1", amount=10000, first_seen=None),
    )
    add_hist(
        session,
        make_transfer(
            6, "2026-12-10T22:18:00+06:00", device_id="D-1", amount=5000, first_seen="2026-10-01"
        ),
    )

    cur = make_transfer(7, "2026-12-10T22:30:59+06:00", device_id="D-1")
    ts = parse_iso_timestamp(cur["ts"])

    assert compute_feature(session, cur, ts, "f.mins_since_fail") == 30
    assert compute_feature(session, cur, ts, "f.mins_since_login") == 25
    assert compute_feature(session, cur, ts, "f.mins_since_device_change") == 20
    assert compute_feature(session, cur, ts, "f.mins_since_reset") == 18
    assert compute_feature(session, cur, ts, "f.mins_since_out") == 12
    assert compute_feature(session, cur, ts, "f.new_device") == "D-3"
    assert compute_feature(session, cur, ts, "f.last_reset_method") == "CALL_CENTER"
    assert compute_feature(session, cur, ts, "f.dev_big_60m") == 1
    assert compute_feature(session, cur, ts, "f.dev_fail_30m") == 0  # seq 1 was 30m59s ago
    assert compute_feature(session, cur, ts, "f.devices_60m") == 2
    assert compute_feature(session, cur, ts, "f.dev_people_60m") == 1
    assert compute_feature(session, cur, ts, "f.cust_amt_60m") == 15000
    assert compute_feature(session, cur, ts, "f.out_new_sum_90m") == 10000
    assert compute_feature(session, cur, ts, "f.tr_max_60m") == 10000


def test_undefined_features_are_missing_and_omitted_from_response_facts() -> None:
    session = make_session()
    cur = make_transfer(1, "2026-12-10T23:00:00+06:00")
    ts = parse_iso_timestamp(cur["ts"])

    assert resolve_fact(session, cur, ts, "f.risk_score") is None
    assert resolve_fact(session, cur, ts, "f.out_count_45m") is None
    assert resolve_fact(session, cur, ts, "f.failed_logins_10m") is None

    facts = compute_response_facts(
        session,
        cur,
        ts,
        [
            "event.amount",
            "f.risk_score",
            "f.out_count_45m",
            "counterparty.is_new",
            "f.out_count_10m",
            "counterparty.is_new",
        ],
    )
    assert facts == {
        "counterparty.is_new": True,
        "f.out_count_10m": 0,
    }


def test_night_0_exact_facts_at_seq_6() -> None:
    night0_path = Path(
        r"C:\Users\Safay\.gemini\antigravity\brain\c27af8a1-3f19-45f9-b803-29649aec35cc\scratch\spec\problem_set\Night_Watch_Night_0.json"
    )
    if not night0_path.exists():
        import pytest

        pytest.skip("Night_Watch_Night_0.json scratch file not present")

    data = json.loads(night0_path.read_text(encoding="utf-8"))
    by_seq = {d["event"]["seq"]: d["event"] for d in data["deliveries"]}

    session = make_session()
    for seq in (1, 2, 3, 4, 5):
        add_hist(session, by_seq[seq])

    ev6 = by_seq[6]
    ts6 = parse_iso_timestamp(ev6["ts"])
    facts = compute_response_facts(
        session,
        ev6,
        ts6,
        [
            "f.mins_since_sim_swap",
            "counterparty.is_new",
            "event.amount",
            "f.out_count_10m",
            "f.failed_logins_45m",
        ],
    )
    assert facts == data["deliveries"][5]["body"]["facts"]
