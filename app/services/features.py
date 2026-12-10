"""Built-in facts and history features defined in Night Watch Rule Language §2."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import json
from typing import Any, Literal

from app.schemas.events import MONEY_OUT_TYPES
from app.services.sequencer import SessionState
from app.services.validator import is_strict_int

DHAKA_TZ = timezone(timedelta(hours=6))

MONEY_OUT_LIST = ("TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY")

BUILTIN_FACTS = frozenset(
    {
        "account.balance",
        "txn.hour",
        "txn.geo_is_home",
        "txn.amount_pct_of_monthly_avg",
        "counterparty.is_new",
        "counterparty.first_seen_days",
        "counterparty.confirmed_fraud",
        "counterparty.mins_since_beneficiary_add",
    }
)


def get_dotted_path(obj: dict[str, Any], path: str) -> Any:
    """Resolve a dotted path through dicts only; return None if missing or null."""
    cur: Any = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
        if cur is None:
            return None
    return cur


def resolve_event_field(event: dict[str, Any], fact_name: str) -> Any:
    """Resolve an `event.<path>` reference on the current event."""
    if not fact_name.startswith("event."):
        return None
    path = fact_name[len("event.") :]
    if not path:
        return None
    return get_dotted_path(event, path)


def _typed_key_equal(a: Any, b: Any) -> bool:
    """Strict JSON equality so bool and int (True == 1) never match."""
    return type(a) is type(b) and a == b


def _hashable_typed_value(val: Any) -> Any:
    """Return a hashable key preserving JSON type distinction."""
    if isinstance(val, (str, int, float, bool)):
        return (type(val), val)
    return (type(val), json.dumps(val, sort_keys=True, ensure_ascii=False))


def resolve_builtin_fact(
    session: SessionState,
    event: dict[str, Any],
    event_ts: datetime,
    fact_name: str,
) -> Any:
    """Compute one of the 8 built-in facts from §1.5 / §2."""
    event_type = event.get("type")

    if fact_name == "account.balance":
        if event_type not in MONEY_OUT_TYPES:
            return None
        return session.accounts.get(event.get("account_id"))

    if fact_name == "txn.hour":
        if event_type not in MONEY_OUT_TYPES:
            return None
        return event_ts.astimezone(DHAKA_TZ).hour

    if fact_name == "txn.geo_is_home":
        if event_type not in MONEY_OUT_TYPES:
            return None
        geo = event.get("geo")
        home_geo = get_dotted_path(event, "customer.home_geo")
        if geo is None or home_geo is None:
            return None
        return _typed_key_equal(geo, home_geo)

    if fact_name == "txn.amount_pct_of_monthly_avg":
        if event_type not in MONEY_OUT_TYPES:
            return None
        amount = event.get("amount")
        avg = get_dotted_path(event, "customer.avg_monthly_out")
        if not is_strict_int(amount) or not is_strict_int(avg):
            return None
        return (amount * 100) // max(1, avg)

    if fact_name == "counterparty.is_new":
        if event_type != "TRANSFER":
            return None
        cp = event.get("counterparty")
        if not isinstance(cp, dict) or "first_seen" not in cp:
            return None
        return cp["first_seen"] is None

    if fact_name == "counterparty.first_seen_days":
        if event_type != "TRANSFER":
            return None
        fs = get_dotted_path(event, "counterparty.first_seen")
        if fs is None or not isinstance(fs, str):
            return None
        try:
            fs_date = date.fromisoformat(fs)
        except ValueError:
            return None
        return (event_ts.astimezone(DHAKA_TZ).date() - fs_date).days

    if fact_name == "counterparty.confirmed_fraud":
        if event_type != "TRANSFER":
            return None
        cp_id = get_dotted_path(event, "counterparty.account_id")
        if cp_id is None:
            return None
        return cp_id in session.confirmed_fraud_payees

    if fact_name == "counterparty.mins_since_beneficiary_add":
        if event_type != "TRANSFER":
            return None
        cust_id = get_dotted_path(event, "customer.id")
        cp_id = get_dotted_path(event, "counterparty.account_id")
        if cust_id is None or cp_id is None:
            return None
        for past, past_ts in zip(reversed(session.history), reversed(session.history_ts)):
            if past.get("type") != "BENEFICIARY_ADD":
                continue
            past_cust = get_dotted_path(past, "customer.id")
            past_ben = get_dotted_path(past, "beneficiary.account_id")
            if (
                past_cust is not None
                and past_ben is not None
                and _typed_key_equal(past_cust, cust_id)
                and _typed_key_equal(past_ben, cp_id)
            ):
                return (event_ts - past_ts) // timedelta(minutes=1)
        return None

    return None


@dataclass(frozen=True)
class FeatureSpec:
    """Declarative specification for a single §2 Keyword-Table history feature."""

    kind: Literal["count", "sum", "max", "distinct", "mins_since", "latest_field"]
    event_types: frozenset[str]
    key_path: str
    window_minutes: int | None = None
    include_current: bool = False
    target_path: str | None = None
    filter_fn: Callable[[dict[str, Any]], bool] | None = None


def _is_failed_login(event: dict[str, Any]) -> bool:
    return event.get("success") is False


def _is_successful_login(event: dict[str, Any]) -> bool:
    return event.get("success") is True


def _is_big_amount(event: dict[str, Any]) -> bool:
    amt = event.get("amount")
    return is_strict_int(amt) and amt >= 10000


def _is_small_card_amount(event: dict[str, Any]) -> bool:
    amt = event.get("amount")
    return is_strict_int(amt) and amt <= 100


def _is_new_counterparty_transfer(event: dict[str, Any]) -> bool:
    return get_dotted_path(event, "counterparty.first_seen") is None


_TRANSFER_ONLY = frozenset({"TRANSFER"})
_MFS_ONLY = frozenset({"MFS_CASHOUT"})
_CARD_ONLY = frozenset({"CARD_TXN"})
_BILL_ONLY = frozenset({"BILL_PAY"})
_LOGIN_ONLY = frozenset({"LOGIN"})
_DEVICE_CHANGE_ONLY = frozenset({"DEVICE_CHANGE"})
_PASSWORD_RESET_ONLY = frozenset({"PASSWORD_RESET"})
_SIM_SWAP_ONLY = frozenset({"SIM_SWAP"})
_TRANSFER_OR_MFS = frozenset({"TRANSFER", "MFS_CASHOUT"})
_TRANSFER_OR_LOGIN = frozenset({"TRANSFER", "LOGIN"})


FEATURE_SPECS: dict[str, FeatureSpec] = {
    "f.agents_90m": FeatureSpec(
        kind="distinct",
        event_types=_MFS_ONLY,
        key_path="account_id",
        window_minutes=90,
        include_current=True,
        target_path="agent_id",
    ),
    "f.bills_20m": FeatureSpec(
        kind="count",
        event_types=_BILL_ONLY,
        key_path="account_id",
        window_minutes=20,
    ),
    "f.card_30m": FeatureSpec(
        kind="count",
        event_types=_CARD_ONLY,
        key_path="card_id",
        window_minutes=30,
    ),
    "f.card_cnt_5m": FeatureSpec(
        kind="count",
        event_types=_CARD_ONLY,
        key_path="card_id",
        window_minutes=5,
    ),
    "f.card_count_10m": FeatureSpec(
        kind="count",
        event_types=_CARD_ONLY,
        key_path="card_id",
        window_minutes=10,
    ),
    "f.card_max_120m": FeatureSpec(
        kind="max",
        event_types=_CARD_ONLY,
        key_path="card_id",
        window_minutes=120,
        include_current=True,
        target_path="amount",
    ),
    "f.card_max_30m": FeatureSpec(
        kind="max",
        event_types=_CARD_ONLY,
        key_path="card_id",
        window_minutes=30,
        target_path="amount",
    ),
    "f.card_txn_15m": FeatureSpec(
        kind="count",
        event_types=_CARD_ONLY,
        key_path="card_id",
        window_minutes=15,
    ),
    "f.cash_count_60m": FeatureSpec(
        kind="count",
        event_types=_MFS_ONLY,
        key_path="customer.id",
        window_minutes=60,
    ),
    "f.cash_max_45m": FeatureSpec(
        kind="max",
        event_types=_MFS_ONLY,
        key_path="account_id",
        window_minutes=45,
        target_path="amount",
    ),
    "f.cashouts_10m": FeatureSpec(
        kind="count",
        event_types=_MFS_ONLY,
        key_path="account_id",
        window_minutes=10,
    ),
    "f.cp_senders_30m": FeatureSpec(
        kind="distinct",
        event_types=_TRANSFER_ONLY,
        key_path="counterparty.account_id",
        window_minutes=30,
        include_current=True,
        target_path="account_id",
    ),
    "f.cust_amt_60m": FeatureSpec(
        kind="sum",
        event_types=_TRANSFER_OR_LOGIN,
        key_path="customer.id",
        window_minutes=60,
        target_path="amount",
    ),
    "f.dev_big_60m": FeatureSpec(
        kind="count",
        event_types=_TRANSFER_OR_MFS,
        key_path="device_id",
        window_minutes=60,
        filter_fn=_is_big_amount,
    ),
    "f.dev_fail_30m": FeatureSpec(
        kind="count",
        event_types=_LOGIN_ONLY,
        key_path="device_id",
        window_minutes=30,
        filter_fn=_is_failed_login,
    ),
    "f.dev_people_60m": FeatureSpec(
        kind="distinct",
        event_types=_TRANSFER_OR_LOGIN,
        key_path="device_id",
        window_minutes=60,
        target_path="customer.id",
    ),
    "f.devices_60m": FeatureSpec(
        kind="distinct",
        event_types=_LOGIN_ONLY,
        key_path="customer.id",
        window_minutes=60,
        target_path="device_id",
    ),
    "f.failed_25m": FeatureSpec(
        kind="count",
        event_types=_LOGIN_ONLY,
        key_path="customer.id",
        window_minutes=25,
        filter_fn=_is_failed_login,
    ),
    **{
        f"f.failed_logins_{w}m": FeatureSpec(
            kind="count",
            event_types=_LOGIN_ONLY,
            key_path="customer.id",
            window_minutes=w,
            filter_fn=_is_failed_login,
        )
        for w in (20, 30, 45, 60)
    },
    "f.last_memo": FeatureSpec(
        kind="latest_field",
        event_types=_TRANSFER_ONLY,
        key_path="account_id",
        target_path="memo",
    ),
    "f.last_out_memo": FeatureSpec(
        kind="latest_field",
        event_types=_TRANSFER_OR_MFS,
        key_path="account_id",
        target_path="memo",
    ),
    "f.last_reset_method": FeatureSpec(
        kind="latest_field",
        event_types=_PASSWORD_RESET_ONLY,
        key_path="customer.id",
        target_path="method",
    ),
    "f.mins_since_device_change": FeatureSpec(
        kind="mins_since",
        event_types=_DEVICE_CHANGE_ONLY,
        key_path="customer.id",
    ),
    "f.mins_since_fail": FeatureSpec(
        kind="mins_since",
        event_types=_LOGIN_ONLY,
        key_path="customer.id",
        filter_fn=_is_failed_login,
    ),
    "f.mins_since_login": FeatureSpec(
        kind="mins_since",
        event_types=_LOGIN_ONLY,
        key_path="customer.id",
        filter_fn=_is_successful_login,
    ),
    "f.mins_since_out": FeatureSpec(
        kind="mins_since",
        event_types=MONEY_OUT_TYPES,
        key_path="account_id",
    ),
    "f.mins_since_reset": FeatureSpec(
        kind="mins_since",
        event_types=_PASSWORD_RESET_ONLY,
        key_path="customer.id",
    ),
    "f.mins_since_sim_swap": FeatureSpec(
        kind="mins_since",
        event_types=_SIM_SWAP_ONLY,
        key_path="customer.id",
    ),
    "f.new_device": FeatureSpec(
        kind="latest_field",
        event_types=_DEVICE_CHANGE_ONLY,
        key_path="customer.id",
        target_path="new_device_id",
    ),
    "f.out_cnt_60m": FeatureSpec(
        kind="count",
        event_types=MONEY_OUT_TYPES,
        key_path="account_id",
        window_minutes=60,
    ),
    **{
        f"f.out_count_{w}m": FeatureSpec(
            kind="count",
            event_types=MONEY_OUT_TYPES,
            key_path="account_id",
            window_minutes=w,
        )
        for w in (10, 15, 20, 25, 30)
    },
    "f.out_new_sum_90m": FeatureSpec(
        kind="sum",
        event_types=_TRANSFER_ONLY,
        key_path="account_id",
        window_minutes=90,
        target_path="amount",
        filter_fn=_is_new_counterparty_transfer,
    ),
    "f.out_sum_30m_inc": FeatureSpec(
        kind="sum",
        event_types=MONEY_OUT_TYPES,
        key_path="account_id",
        window_minutes=30,
        include_current=True,
        target_path="amount",
    ),
    **{
        f"f.out_sum_{w}m": FeatureSpec(
            kind="sum",
            event_types=MONEY_OUT_TYPES,
            key_path="account_id",
            window_minutes=w,
            target_path="amount",
        )
        for w in (15, 30, 60, 90)
    },
    "f.payers_60m": FeatureSpec(
        kind="distinct",
        event_types=_TRANSFER_ONLY,
        key_path="counterparty.account_id",
        window_minutes=60,
        target_path="account_id",
    ),
    "f.senders_15m": FeatureSpec(
        kind="distinct",
        event_types=_TRANSFER_ONLY,
        key_path="counterparty.account_id",
        window_minutes=15,
        include_current=True,
        target_path="account_id",
    ),
    "f.senders_to_cp_60m": FeatureSpec(
        kind="distinct",
        event_types=_TRANSFER_ONLY,
        key_path="counterparty.account_id",
        window_minutes=60,
        include_current=True,
        target_path="account_id",
    ),
    "f.small_card_10m": FeatureSpec(
        kind="count",
        event_types=_CARD_ONLY,
        key_path="card_id",
        window_minutes=10,
        filter_fn=_is_small_card_amount,
    ),
    "f.tr_max_60m": FeatureSpec(
        kind="max",
        event_types=_TRANSFER_ONLY,
        key_path="account_id",
        window_minutes=60,
        target_path="amount",
    ),
}


def compute_feature(
    session: SessionState,
    event: dict[str, Any],
    event_ts: datetime,
    feature_name: str,
) -> Any:
    """Compute a single §2 Keyword-Table history feature for the current event."""
    spec = FEATURE_SPECS.get(feature_name)
    if spec is None:
        return None

    current_key = get_dotted_path(event, spec.key_path)
    if current_key is None:
        return None

    if spec.kind in ("latest_field", "mins_since"):
        for past, past_ts in zip(reversed(session.history), reversed(session.history_ts)):
            if past.get("type") not in spec.event_types:
                continue
            past_key = get_dotted_path(past, spec.key_path)
            if past_key is None or not _typed_key_equal(past_key, current_key):
                continue
            if spec.filter_fn is not None and not spec.filter_fn(past):
                continue
            if spec.kind == "latest_field":
                assert spec.target_path is not None
                return get_dotted_path(past, spec.target_path)
            return (event_ts - past_ts) // timedelta(minutes=1)
        return None

    assert spec.window_minutes is not None
    window_start = event_ts - timedelta(minutes=spec.window_minutes)

    candidates: list[dict[str, Any]] = []
    for past, past_ts in zip(session.history, session.history_ts):
        if past_ts < window_start or past_ts > event_ts:
            continue
        if past.get("type") not in spec.event_types:
            continue
        past_key = get_dotted_path(past, spec.key_path)
        if past_key is None or not _typed_key_equal(past_key, current_key):
            continue
        if spec.filter_fn is not None and not spec.filter_fn(past):
            continue
        candidates.append(past)

    if spec.include_current and event.get("type") in spec.event_types:
        if spec.filter_fn is None or spec.filter_fn(event):
            candidates.append(event)

    if spec.kind == "count":
        return len(candidates)

    if spec.kind == "sum":
        assert spec.target_path is not None
        total = 0
        for item in candidates:
            val = get_dotted_path(item, spec.target_path)
            if is_strict_int(val):
                total += val
        return total

    if spec.kind == "max":
        assert spec.target_path is not None
        best: int | None = None
        for item in candidates:
            val = get_dotted_path(item, spec.target_path)
            if is_strict_int(val):
                if best is None or val > best:
                    best = val
        return best

    if spec.kind == "distinct":
        assert spec.target_path is not None
        seen: set[Any] = set()
        for item in candidates:
            val = get_dotted_path(item, spec.target_path)
            if val is not None:
                seen.add(_hashable_typed_value(val))
        return len(seen)

    return None


def is_response_fact(fact_name: str) -> bool:
    """Return True if fact_name belongs in the response `facts` object."""
    return fact_name in BUILTIN_FACTS or fact_name in FEATURE_SPECS


def resolve_fact(
    session: SessionState,
    event: dict[str, Any],
    event_ts: datetime,
    fact_name: str,
) -> Any:
    """Resolve any fact keyword (event.*, built-in, or f.*) or return None."""
    if fact_name.startswith("event."):
        return resolve_event_field(event, fact_name)
    if fact_name in BUILTIN_FACTS:
        return resolve_builtin_fact(session, event, event_ts, fact_name)
    if fact_name in FEATURE_SPECS:
        return compute_feature(session, event, event_ts, fact_name)
    return None


def compute_response_facts(
    session: SessionState,
    event: dict[str, Any],
    event_ts: datetime,
    fact_names: Iterable[str],
) -> dict[str, Any]:
    """Compute all unique valid response facts (built-ins and f.*) in order."""
    result: dict[str, Any] = {}
    for name in fact_names:
        if name in result or not is_response_fact(name):
            continue
        result[name] = resolve_fact(session, event, event_ts, name)
    return result
