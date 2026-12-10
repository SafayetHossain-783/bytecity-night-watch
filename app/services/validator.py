"""Strict request parsing and schema validation for Night Watch /decide."""

from datetime import date, datetime
import json
import re
from typing import Any

from app.schemas.events import (
    ALL_EVENT_TYPES,
    MONEY_EVENT_TYPES,
    VALID_AGE_BANDS,
    VALID_ENTRY_MODES,
    VALID_RAILS,
    VALID_SEGMENTS,
    VALID_VERDICTS,
    ValidationError,
)

_ISO_TS_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$"
)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def is_strict_int(value: Any) -> bool:
    """Return True only for ints, explicitly excluding bools."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_strict_bool(value: Any) -> bool:
    """Return True only for booleans."""
    return isinstance(value, bool)


def is_strict_str(value: Any) -> bool:
    """Return True only for strings."""
    return isinstance(value, str)


def is_non_empty_str(value: Any) -> bool:
    """Return True only for non-empty strings."""
    return isinstance(value, str) and len(value) > 0


def parse_iso_timestamp(value: Any) -> datetime:
    """Parse a timezone-aware ISO-8601 timestamp or raise INVALID_FIELD."""
    if not isinstance(value, str) or not _ISO_TS_RE.match(value):
        raise ValidationError(400, "INVALID_FIELD")
    normalized = f"{value[:-1]}+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValidationError(400, "INVALID_FIELD") from exc
    if parsed.tzinfo is None:
        raise ValidationError(400, "INVALID_FIELD")
    return parsed


def parse_iso_date(value: Any) -> date:
    """Parse a YYYY-MM-DD calendar date or raise INVALID_FIELD."""
    if not isinstance(value, str) or not _ISO_DATE_RE.match(value):
        raise ValidationError(400, "INVALID_FIELD")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValidationError(400, "INVALID_FIELD") from exc


def parse_json_object(raw_body: bytes) -> dict[str, Any]:
    """Decode raw request body as a JSON object or raise 400 MALFORMED_JSON."""
    try:
        text = raw_body.decode("utf-8")
        data = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError(400, "MALFORMED_JSON") from exc
    if not isinstance(data, dict):
        raise ValidationError(400, "MALFORMED_JSON")
    return data


def _require_field(obj: dict[str, Any], key: str) -> Any:
    """Return obj[key] if present and non-null, else raise 400 MISSING_FIELD."""
    if key not in obj or obj[key] is None:
        raise ValidationError(400, "MISSING_FIELD")
    return obj[key]


def _require_non_empty_str(obj: dict[str, Any], key: str) -> str:
    val = _require_field(obj, key)
    if not is_non_empty_str(val):
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_strict_int(
    obj: dict[str, Any], key: str, *, min_value: int | None = None
) -> int:
    val = _require_field(obj, key)
    if not is_strict_int(val):
        raise ValidationError(400, "INVALID_FIELD")
    if min_value is not None and val < min_value:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_enum(obj: dict[str, Any], key: str, allowed: frozenset[str]) -> str:
    val = _require_field(obj, key)
    if not isinstance(val, str) or val not in allowed:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_dict(obj: dict[str, Any], key: str) -> dict[str, Any]:
    val = _require_field(obj, key)
    if not isinstance(val, dict):
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _validate_customer(obj: Any) -> None:
    if not isinstance(obj, dict):
        raise ValidationError(400, "INVALID_FIELD")
    _require_non_empty_str(obj, "id")
    _require_enum(obj, "segment", VALID_SEGMENTS)
    _require_enum(obj, "age_band", VALID_AGE_BANDS)
    _require_strict_int(obj, "account_age_days", min_value=0)
    _require_strict_int(obj, "last_active_days", min_value=0)
    _require_strict_int(obj, "avg_monthly_out", min_value=0)
    _require_non_empty_str(obj, "home_geo")


def _validate_counterparty(obj: Any) -> None:
    if not isinstance(obj, dict):
        raise ValidationError(400, "INVALID_FIELD")
    _require_non_empty_str(obj, "account_id")
    _require_non_empty_str(obj, "bank")
    _require_non_empty_str(obj, "name")
    if "first_seen" not in obj:
        raise ValidationError(400, "MISSING_FIELD")
    first_seen = obj["first_seen"]
    if first_seen is not None:
        parse_iso_date(first_seen)


def _validate_beneficiary(obj: Any) -> None:
    if not isinstance(obj, dict):
        raise ValidationError(400, "INVALID_FIELD")
    _require_non_empty_str(obj, "account_id")
    _require_non_empty_str(obj, "bank")
    _require_non_empty_str(obj, "name")


def _validate_merchant(obj: Any) -> None:
    if not isinstance(obj, dict):
        raise ValidationError(400, "INVALID_FIELD")
    _require_non_empty_str(obj, "id")
    _require_non_empty_str(obj, "category")
    _require_non_empty_str(obj, "country")


def _validate_optional_memo(payload: dict[str, Any]) -> None:
    if "memo" in payload and payload["memo"] is not None:
        if not is_strict_str(payload["memo"]):
            raise ValidationError(400, "INVALID_FIELD")


def _validate_rules_container(obj: Any) -> None:
    if not isinstance(obj, dict):
        raise ValidationError(400, "INVALID_FIELD")
    version = _require_field(obj, "version")
    if not is_strict_str(version):
        raise ValidationError(400, "INVALID_FIELD")
    default = _require_field(obj, "default")
    if not isinstance(default, dict):
        raise ValidationError(400, "INVALID_FIELD")
    rules = _require_field(obj, "rules")
    if not isinstance(rules, list):
        raise ValidationError(400, "INVALID_FIELD")


def _validate_config(obj: Any) -> None:
    if not isinstance(obj, dict):
        raise ValidationError(400, "INVALID_FIELD")
    parse_iso_timestamp(_require_field(obj, "night_start"))
    parse_iso_timestamp(_require_field(obj, "night_end"))
    _require_strict_int(obj, "hold_capacity_per_hour", min_value=0)
    _require_strict_int(obj, "gap_timeout_ms", min_value=0)

    accounts = _require_field(obj, "accounts")
    if not isinstance(accounts, list):
        raise ValidationError(400, "INVALID_FIELD")
    for acct in accounts:
        if not isinstance(acct, dict):
            raise ValidationError(400, "INVALID_FIELD")
        _require_non_empty_str(acct, "account_id")
        _require_non_empty_str(acct, "customer_id")
        _require_strict_int(acct, "balance", min_value=0)

    _validate_rules_container(_require_field(obj, "rules"))


def validate_event_payload(payload: dict[str, Any]) -> None:
    """Validate envelope and type-specific fields for all 15 event types."""
    _require_non_empty_str(payload, "session_id")
    _require_strict_int(payload, "seq", min_value=1)

    event_type = _require_field(payload, "type")
    if not isinstance(event_type, str):
        raise ValidationError(400, "INVALID_FIELD")
    if event_type not in ALL_EVENT_TYPES:
        raise ValidationError(400, "UNKNOWN_TYPE")

    parse_iso_timestamp(_require_field(payload, "ts"))
    parse_iso_timestamp(_require_field(payload, "received_at"))

    if event_type == "SESSION_START":
        _validate_config(_require_field(payload, "config"))
        return

    if event_type == "SESSION_END":
        return

    if event_type == "RULES_UPDATE":
        _validate_rules_container(_require_field(payload, "rules"))
        return

    if event_type == "ANALYST_VERDICT":
        _require_strict_int(payload, "ref_seq", min_value=1)
        _require_enum(payload, "verdict", VALID_VERDICTS)
        return

    _validate_customer(_require_field(payload, "customer"))

    if event_type == "SIM_SWAP":
        return

    if event_type == "BENEFICIARY_ADD":
        _validate_beneficiary(_require_field(payload, "beneficiary"))
        return

    if event_type == "DEVICE_CHANGE":
        _require_non_empty_str(payload, "old_device_id")
        _require_non_empty_str(payload, "new_device_id")
        return

    if event_type == "LOGIN":
        _require_non_empty_str(payload, "device_id")
        _require_non_empty_str(payload, "geo")
        success = _require_field(payload, "success")
        if not is_strict_bool(success):
            raise ValidationError(400, "INVALID_FIELD")
        return

    if event_type == "PASSWORD_RESET":
        _require_non_empty_str(payload, "device_id")
        _require_non_empty_str(payload, "method")
        return

    # Remaining event types are all money events (require account_id and positive int amount).
    _require_non_empty_str(payload, "account_id")
    _require_strict_int(payload, "amount", min_value=1)

    if event_type == "BILL_PAY":
        _require_non_empty_str(payload, "biller_category")
        return

    if event_type == "CARD_TXN":
        _require_non_empty_str(payload, "card_id")
        _validate_merchant(_require_field(payload, "merchant"))
        _require_enum(payload, "entry_mode", VALID_ENTRY_MODES)
        return

    if event_type == "MFS_CASHOUT":
        _require_non_empty_str(payload, "agent_id")
        _require_non_empty_str(payload, "geo")
        _validate_optional_memo(payload)
        return

    if event_type == "REMITTANCE_IN":
        _require_non_empty_str(payload, "source_country")
        return

    if event_type == "SALARY_CREDIT":
        _require_non_empty_str(payload, "source")
        return

    if event_type == "TRANSFER":
        _require_enum(payload, "rail", VALID_RAILS)
        _require_non_empty_str(payload, "device_id")
        _require_non_empty_str(payload, "geo")
        _validate_counterparty(_require_field(payload, "counterparty"))
        _validate_optional_memo(payload)
        return


def validate_session_and_accounts(
    payload: dict[str, Any], known_accounts: set[str] | None
) -> None:
    """Verify session existence and account membership for money events."""
    if payload["type"] == "SESSION_START":
        return

    if known_accounts is None:
        raise ValidationError(400, "UNKNOWN_SESSION")

    if payload["type"] in MONEY_EVENT_TYPES:
        if payload["account_id"] not in known_accounts:
            raise ValidationError(400, "UNKNOWN_ACCOUNT")
        if (
            payload["type"] == "TRANSFER"
            and payload["rail"] == "INTERNAL"
            and payload["counterparty"]["account_id"] not in known_accounts
        ):
            raise ValidationError(400, "UNKNOWN_ACCOUNT")
