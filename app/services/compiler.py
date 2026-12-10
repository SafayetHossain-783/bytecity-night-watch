"""Hybrid LLM + deterministic rule compiler for Night Watch English rules."""

import asyncio
import json
import logging
import re
import time
from typing import Any

import httpx

from app.core.config import Settings, settings as default_settings
from app.schemas.events import VALID_RULE_REASONS
from app.services.engine import CompiledRule, CompiledRuleset
from app.services.validator import is_strict_int

logger = logging.getLogger(__name__)

_VALID_AST_OPS = frozenset(
    {
        "eq",
        "neq",
        "gt",
        "gte",
        "lt",
        "lte",
        "in",
        "not_in",
        "contains_any",
        "is_missing",
    }
)
_NUMERIC_OPS = frozenset({"gt", "gte", "lt", "lte"})
_LIST_OPS = frozenset({"in", "not_in"})
_ALLOWED_DECISIONS = frozenset({"APPROVE", "HOLD", "DECLINE"})

SYSTEM_PROMPT = """You are the compiler for Byte City Bank's Night Watch fraud rule language.
Convert each English rule text into an exact JSON rule AST.

Return ONLY a JSON object of this exact shape:
{
  "rules": [
    {
      "index": 0,
      "when": <condition>,
      "then": {
        "decision": "APPROVE" | "HOLD" | "DECLINE",
        "reason": "ACCOUNT_TAKEOVER" | "MULE_ACTIVITY" | "SOCIAL_ENGINEERING_SCAM" | "CARD_TESTING" | "DORMANT_REACTIVATION" | "NONE",
        "freeze": true | false
      },
      "stop": true | false
    }
  ]
}

## 1. Condition AST Format
Every <condition> MUST be one of:
- {"fact": "<keyword>", "op": "<operator>", "value": <value>}
- {"all": [<condition>, ...]}   // empty [] is always true
- {"any": [<condition>, ...]}   // empty [] is always false
- {"not": <condition>}

Operators:
- "eq", "neq": exact equality/inequality (same JSON type; case-sensitive strings, no trimming).
- "gt", "gte", "lt", "lte": integer comparison.
  - "more than X" -> "gt"
  - "X or more" / "at least X" -> "gte"
  - "less than X" -> "lt"
  - "X or less" / "no more than X" -> "lte"
- "in", "not_in": "value" is a JSON array (use even for 1 element: "is none of these: \"BD\"" -> not_in ["BD"]).
  - "one of an empty list of values" -> in []
  - "none of an empty list of values" -> not_in []
- "contains_any": "value" is an array of strings ("contains any of these, ignoring case: ...").
- "is_missing": "value" is null ("is missing or null").

## 2. §1.7 Conventions
- Types are strict (true != 1). If the rule explicitly says "the number 1" or "the string \"7000\"", use that exact JSON type in "value".
- Numbers in digits are copied verbatim (50000, 60, -5).
- Quoted strings are copied verbatim with exact case, spacing, and Bangla characters.
- Plain-word enums map to exact enum values:
  - Rails: NPSB, BEFTN, RTGS, INTERNAL
  - Segments: STUDENT, SALARIED, BUSINESS, ELDERLY, EXPAT_FAMILY, GENERAL
  - Age bands: 18-25, 26-35, 36-45, 46-59, 60+
  - Entry modes: ONLINE, POS
  - Verdicts: FRAUD, LEGIT
- Outcome words:
  - "approve" -> APPROVE, "hold" -> HOLD, "decline" -> DECLINE
  - "as an account takeover" -> ACCOUNT_TAKEOVER
  - "as mule activity" -> MULE_ACTIVITY
  - "as a social engineering scam" -> SOCIAL_ENGINEERING_SCAM
  - "as card testing" -> CARD_TESTING
  - "as a dormant reactivation" -> DORMANT_REACTIVATION
  - "with no fraud reason" -> NONE
  - "and freeze the account" -> freeze: true (ONLY on DECLINE rules; otherwise freeze: false)
  - "don't check any further rules" -> stop: true; "keep checking the rest" -> stop: false
- IMPORTANT: Never invent features or windows not in the Keyword Table below! If a rule mentions an undefined concept (like a "risk score" or an unsupported window like "45-minute outgoing count"), use {"fact": "unknown.undefined", ...} so the engine treats it as missing.
- IMPORTANT: Do NOT add extra conditions (such as event.type == "TRANSFER") unless explicitly stated as its own condition; e.g., "it's a transfer to a payee they have never paid before" is solely {"fact": "counterparty.is_new", "op": "eq", "value": true}.

## 3. Complete Keyword Table (§2)

### Event Types (for event.type)
LOGIN, DEVICE_CHANGE, SIM_SWAP, PASSWORD_RESET, BENEFICIARY_ADD, TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY, SALARY_CREDIT, REMITTANCE_IN, ANALYST_VERDICT

### Event Fields (event.<path>)
- event.type (event type)
- event.amount (whole Taka)
- event.account_id (customer's own account)
- event.customer.id
- event.customer.segment (STUDENT, SALARIED, BUSINESS, ELDERLY, EXPAT_FAMILY, GENERAL)
- event.customer.age_band (18-25, 26-35, 36-45, 46-59, 60+)
- event.customer.account_age_days
- event.customer.last_active_days
- event.customer.avg_monthly_out
- event.customer.home_geo
- event.geo (where event was made: transfer, MFS cash-out, login)
- event.device_id (transfer, login, password reset)
- event.rail (NPSB, BEFTN, RTGS, INTERNAL)
- event.memo (transfer or MFS cash-out)
- event.counterparty.account_id
- event.counterparty.bank
- event.counterparty.name
- event.counterparty.first_seen (YYYY-MM-DD or null)
- event.agent_id (MFS cash-out)
- event.card_id (card payment)
- event.merchant.id (card payment)
- event.merchant.category (card payment)
- event.merchant.country (card payment)
- event.entry_mode (ONLINE or POS)
- event.biller_category (bill payment)
- event.source (salary credit)
- event.source_country (incoming remittance)
- event.success (login boolean)
- event.old_device_id (device change)
- event.new_device_id (device change)
- event.method (password reset method)
- event.beneficiary.account_id (beneficiary add)
- event.beneficiary.bank (beneficiary add)
- event.beneficiary.name (beneficiary add)
- event.ref_seq (analyst verdict)
- event.verdict (analyst verdict: FRAUD or LEGIT)

### Built-in Facts (8)
- account.balance: available balance of account_id just before this event (money-out only)
- txn.hour: Dhaka hour 0-23 (money-out only)
- txn.geo_is_home: geo == customer.home_geo (money-out with geo only)
- txn.amount_pct_of_monthly_avg: floor(amount * 100 / max(1, avg_monthly_out)) (money-out only)
- counterparty.is_new: transfer to a payee customer has never paid before (first_seen is null; TRANSFER only)
- counterparty.first_seen_days: days ago on Dhaka calendar customer first paid this payee (TRANSFER only)
- counterparty.confirmed_fraud: analysts confirmed this payee as a fraudster (TRANSFER only)
- counterparty.mins_since_beneficiary_add: full minutes since customer last added this payee as beneficiary (TRANSFER only)

### Features (49)
- f.agents_90m: distinct event.agent_id among MFS_CASHOUT of same account_id in 90m [current counts]
- f.bills_20m: count of earlier BILL_PAY of same account_id in 20m
- f.card_30m: count of earlier CARD_TXN of same card_id in 30m
- f.card_cnt_5m: count of earlier CARD_TXN of same card_id in 5m
- f.card_count_10m: count of earlier CARD_TXN of same card_id in 10m
- f.card_max_120m: max event.amount among CARD_TXN of same card_id in 120m [current counts]
- f.card_max_30m: max event.amount among earlier CARD_TXN of same card_id in 30m
- f.card_txn_15m: count of earlier CARD_TXN of same card_id in 15m
- f.cash_count_60m: count of earlier MFS_CASHOUT of same customer.id in 60m
- f.cash_max_45m: max event.amount among earlier MFS_CASHOUT of same account_id in 45m
- f.cashouts_10m: count of earlier MFS_CASHOUT of same account_id in 10m
- f.cp_senders_30m: distinct event.account_id among TRANSFER to same counterparty.account_id in 30m [current counts]
- f.cust_amt_60m: sum of event.amount over earlier TRANSFER or LOGIN of same customer.id in 60m
- f.dev_big_60m: count of earlier TRANSFER or MFS_CASHOUT of same device_id with amount >= 10000 in 60m
- f.dev_fail_30m: count of earlier failed LOGIN (success == false) of same device_id in 30m
- f.dev_people_60m: distinct event.customer.id among earlier LOGIN or TRANSFER of same device_id in 60m
- f.devices_60m: distinct event.device_id among earlier LOGIN of same customer.id in 60m
- f.failed_25m: count of earlier failed LOGIN of same customer.id in 25m
- f.failed_logins_20m: count of earlier failed LOGIN of same customer.id in 20m
- f.failed_logins_30m: count of earlier failed LOGIN of same customer.id in 30m
- f.failed_logins_45m: count of earlier failed LOGIN of same customer.id in 45m
- f.failed_logins_60m: count of earlier failed LOGIN of same customer.id in 60m
- f.last_memo: event.memo of latest earlier TRANSFER of same account_id
- f.last_out_memo: event.memo of latest earlier TRANSFER or MFS_CASHOUT of same account_id
- f.last_reset_method: event.method of latest earlier PASSWORD_RESET of same customer.id
- f.mins_since_device_change: full minutes since latest earlier DEVICE_CHANGE of same customer.id
- f.mins_since_fail: full minutes since latest earlier failed LOGIN of same customer.id
- f.mins_since_login: full minutes since latest earlier successful LOGIN of same customer.id
- f.mins_since_out: full minutes since latest earlier outgoing payment (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of same account_id
- f.mins_since_reset: full minutes since latest earlier PASSWORD_RESET of same customer.id
- f.mins_since_sim_swap: full minutes since latest earlier SIM_SWAP of same customer.id
- f.new_device: event.new_device_id of latest earlier DEVICE_CHANGE of same customer.id
- f.out_cnt_60m: count of earlier outgoing payments (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of same account_id in 60m
- f.out_count_10m: count of earlier outgoing payments of same account_id in 10m
- f.out_count_15m: count of earlier outgoing payments of same account_id in 15m
- f.out_count_20m: count of earlier outgoing payments of same account_id in 20m
- f.out_count_25m: count of earlier outgoing payments of same account_id in 25m
- f.out_count_30m: count of earlier outgoing payments of same account_id in 30m
- f.out_new_sum_90m: sum of event.amount over earlier TRANSFER of same account_id where counterparty.first_seen is missing/null in 90m
- f.out_sum_30m_inc: sum of event.amount over outgoing payments of same account_id in 30m [current counts]
- f.out_sum_15m: sum of event.amount over earlier outgoing payments of same account_id in 15m
- f.out_sum_30m: sum of event.amount over earlier outgoing payments of same account_id in 30m
- f.out_sum_60m: sum of event.amount over earlier outgoing payments of same account_id in 60m
- f.out_sum_90m: sum of event.amount over earlier outgoing payments of same account_id in 90m
- f.payers_60m: distinct event.account_id among earlier TRANSFER to same counterparty.account_id in 60m
- f.senders_15m: distinct event.account_id among TRANSFER to same counterparty.account_id in 15m [current counts]
- f.senders_to_cp_60m: distinct event.account_id among TRANSFER to same counterparty.account_id in 60m [current counts]
- f.small_card_10m: count of earlier CARD_TXN of same card_id with amount <= 100 in 10m
- f.tr_max_60m: max event.amount among earlier TRANSFER of same account_id in 60m

## 4. Examples
Rule A: "If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer to a payee they have never paid before, and on top of both of those either the amount is 50000 Taka or more or the account has already sent 1 or more outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 10 minutes before this one, then decline it as an account takeover, freeze the account, and don't check any further rules."
-> {"when": {"all": [{"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60}, {"fact": "counterparty.is_new", "op": "eq", "value": true}, {"any": [{"fact": "event.amount", "op": "gte", "value": 50000}, {"fact": "f.out_count_10m", "op": "gte", "value": 1}]}]}, "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": true}, "stop": true}

Rule B: "If the customer has failed to log in 2 or more times in the 45 minutes before this event, and their SIM was swapped 60 minutes ago or less, hold it for the analysts as an account takeover, and keep checking the rest."
-> {"when": {"all": [{"fact": "f.failed_logins_45m", "op": "gte", "value": 2}, {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60}]}, "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": false}, "stop": false}

Rule C: "Hold it for the analysts as a social engineering scam when all of these hold: the customer is an elderly customer, it is not the case that the payee's country is one of \"BD\", and the memo contains any of these, ignoring case: \"invest\", \"lottery\". Keep checking the rest."
-> {"when": {"all": [{"fact": "event.customer.segment", "op": "eq", "value": "ELDERLY"}, {"not": {"fact": "event.merchant.country", "op": "in", "value": ["BD"]}}, {"fact": "event.memo", "op": "contains_any", "value": ["invest", "lottery"]}]}, "then": {"decision": "HOLD", "reason": "SOCIAL_ENGINEERING_SCAM", "freeze": false}, "stop": false}
"""


def _validate_condition_ast(node: Any, depth: int = 0) -> dict[str, Any] | None:
    if depth > 12 or not isinstance(node, dict):
        return None

    if set(node.keys()) == {"all"}:
        children = node["all"]
        if not isinstance(children, list):
            return None
        validated_children = []
        for child in children:
            vc = _validate_condition_ast(child, depth + 1)
            if vc is None:
                return None
            validated_children.append(vc)
        return {"all": validated_children}

    if set(node.keys()) == {"any"}:
        children = node["any"]
        if not isinstance(children, list):
            return None
        validated_children = []
        for child in children:
            vc = _validate_condition_ast(child, depth + 1)
            if vc is None:
                return None
            validated_children.append(vc)
        return {"any": validated_children}

    if set(node.keys()) == {"not"}:
        vc = _validate_condition_ast(node["not"], depth + 1)
        if vc is None:
            return None
        return {"not": vc}

    fact = node.get("fact")
    op = node.get("op")
    if not isinstance(fact, str) or not fact or not isinstance(op, str) or op not in _VALID_AST_OPS:
        return None

    val = node.get("value")
    if op == "is_missing":
        return {"fact": fact, "op": op, "value": None}

    if op in _NUMERIC_OPS:
        if not is_strict_int(val):
            return None
        return {"fact": fact, "op": op, "value": val}

    if op in _LIST_OPS:
        if not isinstance(val, list):
            return None
        for el in val:
            if not (isinstance(el, (str, bool)) or is_strict_int(el)):
                return None
        return {"fact": fact, "op": op, "value": list(val)}

    if op == "contains_any":
        if not isinstance(val, list) or not all(isinstance(el, str) for el in val):
            return None
        return {"fact": fact, "op": op, "value": list(val)}

    # eq / neq
    if not (isinstance(val, (str, bool)) or is_strict_int(val)):
        return None
    return {"fact": fact, "op": op, "value": val}


def validate_compiled_rule_ast(raw: Any) -> dict[str, Any] | None:
    """Validate and normalize a single compiled rule AST dict."""
    if not isinstance(raw, dict):
        return None
    when = _validate_condition_ast(raw.get("when"))
    if when is None:
        return None

    then = raw.get("then")
    if not isinstance(then, dict):
        return None
    decision = then.get("decision")
    reason = then.get("reason")
    if (
        not isinstance(decision, str)
        or decision not in _ALLOWED_DECISIONS
        or not isinstance(reason, str)
        or reason not in VALID_RULE_REASONS
    ):
        return None

    raw_freeze = then.get("freeze", False)
    if not isinstance(raw_freeze, bool):
        return None
    freeze = raw_freeze if decision == "DECLINE" else False

    stop = raw.get("stop")
    if not isinstance(stop, bool):
        return None

    return {
        "when": when,
        "then": {
            "decision": decision,
            "reason": reason,
            "freeze": freeze,
        },
        "stop": stop,
    }


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Strip <think> tags and code fences, then parse a JSON object."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


# ---------------------------------------------------------------------------
# Deterministic §1.7 fallback parser
# ---------------------------------------------------------------------------

_QUOTED_RE = re.compile(r'"([^"]*)"')

_SEGMENT_PHRASES = {
    "elderly": "ELDERLY",
    "student": "STUDENT",
    "salaried": "SALARIED",
    "business": "BUSINESS",
    "expat family": "EXPAT_FAMILY",
    "expat_family": "EXPAT_FAMILY",
    "general": "GENERAL",
}

_AGE_BAND_PHRASES = {
    "60 or more": "60+",
    "60+": "60+",
    "46-59": "46-59",
    "46 to 59": "46-59",
    "36-45": "36-45",
    "36 to 45": "36-45",
    "26-35": "26-35",
    "26 to 35": "26-35",
    "18-25": "18-25",
    "18 to 25": "18-25",
}


def _extract_outcome_and_condition_text(text: str) -> tuple[dict[str, Any], str] | None:
    """Extract outcome fields and return (outcome_dict, condition_text)."""
    low = text.lower()

    if "don't check any further rules" in low or "do not check any further rules" in low:
        stop = True
    elif "keep checking the rest" in low or "continue checking" in low:
        stop = False
    else:
        return None

    # Decision
    decision: str | None = None
    for kw, dec in (("decline", "DECLINE"), ("hold", "HOLD"), ("approve", "APPROVE")):
        if re.search(rf"\b{kw}\b", low):
            decision = dec
            break
    if decision is None:
        return None

    # Reason
    reason: str | None = None
    for phrase, code in (
        ("account takeover", "ACCOUNT_TAKEOVER"),
        ("mule activity", "MULE_ACTIVITY"),
        ("social engineering scam", "SOCIAL_ENGINEERING_SCAM"),
        ("card testing", "CARD_TESTING"),
        ("dormant reactivation", "DORMANT_REACTIVATION"),
        ("no fraud reason", "NONE"),
    ):
        if phrase in low:
            reason = code
            break
    if reason is None:
        return None

    freeze = decision == "DECLINE" and "freeze the account" in low

    # Isolate condition text
    cond_text = text.strip()
    # Strip trailing stop sentence if present
    cond_text = re.sub(
        r"(?:once that matches,?\s*)?(?:and\s+)?(?:don't check any further rules|do not check any further rules|keep checking the rest)\.?\s*$",
        "",
        cond_text,
        flags=re.IGNORECASE,
    ).strip()

    # Case 1: Condition-first: "If <cond>, then <outcome>..."
    m_then = re.search(
        r",?\s*(?:then\s+)?(?:approve|hold|decline)\s+it\b.*$",
        cond_text,
        flags=re.IGNORECASE,
    )
    if m_then and cond_text.lower().startswith("if "):
        cond_text = cond_text[3 : m_then.start()].strip(" ,.")
    else:
        # Case 2: Outcome-first: "<Outcome> when/if <cond>"
        m_when = re.search(
            r"^(?:approve|hold|decline)\s+it\b.*?\b(?:when|if)\b\s*(.+)$",
            cond_text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if m_when:
            cond_text = m_when.group(1).strip(" .")
        else:
            # Strip standalone outcome prefix if sentences split by period
            cond_text = re.sub(
                r"^(?:approve|hold|decline)\s+it\b[^.]*\.\s*",
                "",
                cond_text,
                flags=re.IGNORECASE,
            ).strip(" .")

    return (
        {
            "then": {"decision": decision, "reason": reason, "freeze": freeze},
            "stop": stop,
        },
        cond_text,
    )


_LIST_EXPR_RE = re.compile(
    r'(?:contains\s+any\s+of(?:\s+these)?(?:,\s*ignoring\s+case)?\s*:|'
    r'is\s+(?:one|none)\s+of(?:\s+these)?\s*:?)\s*'
    r'"[^"]*"(?:\s*,\s*"[^"]*")*',
    flags=re.IGNORECASE,
)


def _protect_quotes_and_parens(s: str) -> tuple[str, list[str]]:
    """Mask quoted strings and comma-separated value lists before splitting."""
    masked_vals: list[str] = []

    def _repl(match: re.Match[str]) -> str:
        idx = len(masked_vals)
        masked_vals.append(match.group(0))
        return f"__Q{idx}__"

    masked = _LIST_EXPR_RE.sub(_repl, s)
    masked = _QUOTED_RE.sub(_repl, masked)
    return masked, masked_vals


def _restore_quotes(s: str, masked_vals: list[str]) -> str:
    for idx, val in enumerate(masked_vals):
        s = s.replace(f"__Q{idx}__", val)
    return s


def _split_top_level(s: str, sep_pattern: str) -> list[str]:
    """Split s on sep_pattern outside quotes and parentheses."""
    masked, vals = _protect_quotes_and_parens(s)
    parts: list[str] = []
    depth = 0
    last = 0
    i = 0
    regex = re.compile(sep_pattern, flags=re.IGNORECASE)
    while i < len(masked):
        ch = masked[i]
        if ch == "(":
            depth += 1
            i += 1
        elif ch == ")":
            depth = max(0, depth - 1)
            i += 1
        elif depth == 0:
            m = regex.match(masked, i)
            if m:
                parts.append(_restore_quotes(masked[last:i], vals).strip(" ,.;"))
                last = m.end()
                i = last
                continue
            i += 1
        else:
            i += 1
    parts.append(_restore_quotes(masked[last:], vals).strip(" ,.;"))
    return [p for p in parts if p]


def _extract_quoted_list(clause: str) -> list[str]:
    return [m.group(1) for m in _QUOTED_RE.finditer(clause)]


def _parse_typed_value(clause: str) -> tuple[Any, bool]:
    """Extract typed literal value from clause; returns (value, found)."""
    low = clause.lower()
    m_num = re.search(r"the number\s+(-?\d+)", low)
    if m_num:
        return int(m_num.group(1)), True

    m_str = re.search(r'the string\s+"([^"]*)"', clause, flags=re.IGNORECASE)
    if m_str:
        return m_str.group(1), True

    quoted = _extract_quoted_list(clause)
    if quoted:
        return quoted[-1], True

    if re.search(r"\btrue\b", low):
        return True, True
    if re.search(r"\bfalse\b", low):
        return False, True

    # Look for comparison number (ignore window numbers like "in the 45 minutes")
    cleaned = re.sub(
        r"\bin the\s+\d+\s+minutes?\b|\b\d+\s+minutes?\s+before\b",
        "",
        low,
    )
    nums = re.findall(r"-?\d+", cleaned)
    if nums:
        return int(nums[-1]), True
    return None, False


def _parse_boundary_op_and_val(clause: str) -> tuple[str | None, Any]:
    low = clause.lower()

    if "is missing or null" in low:
        return "is_missing", None

    if "contains any of these" in low or "contains any of" in low:
        return "contains_any", _extract_quoted_list(clause)

    if "empty list of values" in low:
        if "none of" in low:
            return "not_in", []
        return "in", []

    if "is none of" in low:
        vals = _extract_quoted_list(clause)
        if not vals:
            nums = [int(n) for n in re.findall(r"-?\d+", clause)]
            return "not_in", nums
        return "not_in", vals

    if "is one of" in low:
        vals = _extract_quoted_list(clause)
        if not vals:
            nums = [int(n) for n in re.findall(r"-?\d+", clause)]
            return "in", nums
        return "in", vals

    if "is not equal to" in low or "is something other than" in low:
        val, ok = _parse_typed_value(clause)
        if ok:
            return "neq", val

    if "is equal to" in low or "equals" in low:
        val, ok = _parse_typed_value(clause)
        if ok:
            return "eq", val

    # Numeric boundaries (§1.7 exact words)
    val, ok = _parse_typed_value(clause)
    if ok and is_strict_int(val):
        if "or more" in low or "at least" in low:
            return "gte", val
        if "or less" in low or "no more than" in low:
            return "lte", val
        if "more than" in low:
            return "gt", val
        if "less than" in low:
            return "lt", val

    return None, None


def _strip_window_phrases(s: str) -> str:
    return re.sub(
        r"\bin the\s+\d+\s+minutes?(?:\s+before(?:\s+this\s+(?:event|one))?)?|\b\d+\s+minutes?\s+(?:ago|before)\b",
        "",
        s,
        flags=re.IGNORECASE,
    )


def _extract_num_for_op(clause: str) -> int | None:
    stripped = _strip_window_phrases(clause)
    nums = re.findall(r"-?\d+", stripped)
    if not nums:
        return None
    return int(nums[0])


def _extract_window(clause: str, valid_windows: tuple[int, ...]) -> int | None:
    m = re.search(r"(\d+)\s+minutes?", clause.lower())
    if m:
        w = int(m.group(1))
        if w in valid_windows:
            return w
    return None


def _parse_leaf(clause: str) -> dict[str, Any] | None:
    low = clause.lower().strip(" ,.;")

    # 1. SIM swap
    if "sim" in low and "swap" in low:
        op, val = _parse_boundary_op_and_val(clause)
        if op == "is_missing":
            return {"fact": "f.mins_since_sim_swap", "op": "is_missing", "value": None}
        if op in ("lt", "lte", "gt", "gte", "eq", "neq") and is_strict_int(val):
            return {"fact": "f.mins_since_sim_swap", "op": op, "value": val}
        # e.g. "SIM was swapped 60 minutes ago or less"
        m = re.search(r"(\d+)\s+minutes?\s+ago\s+or\s+less", low)
        if m:
            return {"fact": "f.mins_since_sim_swap", "op": "lte", "value": int(m.group(1))}

    # 2. Failed logins
    if "failed to log in" in low or "failed login" in low:
        w = _extract_window(clause, (20, 25, 30, 45, 60))
        if w is None:
            return {"fact": "unknown.failed_logins", "op": "gte", "value": 1}
        fact = "f.failed_25m" if w == 25 else f"f.failed_logins_{w}m"
        if "same device" in low and w == 30:
            fact = "f.dev_fail_30m"
        op, _ = _parse_boundary_op_and_val(clause)
        num = _extract_num_for_op(clause)
        if op in _NUMERIC_OPS and num is not None:
            return {"fact": fact, "op": op, "value": num}
        if ("or more" in low or "at least" in low) and num is not None:
            return {"fact": fact, "op": "gte", "value": num}

    # 3. Outgoing payments count / sum
    if "outgoing payment" in low:
        if "sum" in low or "total" in low or "taka" in low:
            w = _extract_window(clause, (15, 30, 60, 90))
            if w is None:
                return None
            fact = (
                "f.out_sum_30m_inc"
                if (w == 30 and ("including this" in low or "including the current" in low))
                else f"f.out_sum_{w}m"
            )
            num = _extract_num_for_op(clause)
            op, _ = _parse_boundary_op_and_val(clause)
            if op in _NUMERIC_OPS and num is not None:
                return {"fact": fact, "op": op, "value": num}
        else:
            w = _extract_window(clause, (10, 15, 20, 25, 30, 60))
            if w is None:
                return None
            fact = "f.out_cnt_60m" if w == 60 else f"f.out_count_{w}m"
            num = _extract_num_for_op(clause)
            op, _ = _parse_boundary_op_and_val(clause)
            if op in _NUMERIC_OPS and num is not None:
                return {"fact": fact, "op": op, "value": num}
            if ("or more" in low or "at least" in low) and num is not None:
                return {"fact": fact, "op": "gte", "value": num}

    # 4. Small card payments
    if "card payment" in low and ("at most 100" in low or "100 or less" in low):
        if "10 minutes" in low:
            m = re.search(r"(\d+)\s+or\s+more|at least\s+(\d+)", low)
            if m:
                val = int(m.group(1) or m.group(2))
                return {"fact": "f.small_card_10m", "op": "gte", "value": val}

    # 5. Counterparty built-in facts
    if "never paid before" in low or "payee is new" in low:
        op, val = _parse_boundary_op_and_val(clause)
        if op in ("eq", "neq") and val is not None:
            return {"fact": "counterparty.is_new", "op": op, "value": val}
        return {"fact": "counterparty.is_new", "op": "eq", "value": True}

    if "confirmed" in low and "fraud" in low:
        return {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True}

    # 6. Built-in txn facts
    if "usual city" in low or "home city" in low or "home_geo" in low or "home location" in low:
        if "not" in low or "outside" in low or "differs" in low:
            return {"fact": "txn.geo_is_home", "op": "eq", "value": False}
        return {"fact": "txn.geo_is_home", "op": "eq", "value": True}

    if "hour" in low and ("dhaka" in low or "clock" in low):
        op, val = _parse_boundary_op_and_val(clause)
        if op and val is not None:
            return {"fact": "txn.hour", "op": op, "value": val}

    if "monthly average" in low or "average monthly outgoing" in low:
        op, val = _parse_boundary_op_and_val(clause)
        if op and val is not None:
            return {"fact": "txn.amount_pct_of_monthly_avg", "op": op, "value": val}

    # 7. Event fields & enums
    if "memo" in low:
        fact = "event.memo"
        if "latest earlier" in low or "last" in low:
            fact = "f.last_out_memo" if "cash-out" in low else "f.last_memo"
        op, val = _parse_boundary_op_and_val(clause)
        if op is not None:
            return {"fact": fact, "op": op, "value": val}

    if "rail" in low or any(r in clause for r in ("NPSB", "BEFTN", "RTGS", "INTERNAL")):
        for rail in ("NPSB", "BEFTN", "RTGS", "INTERNAL"):
            if rail in clause:
                if "not equal" in low or "other than" in low:
                    return {"fact": "event.rail", "op": "neq", "value": rail}
                return {"fact": "event.rail", "op": "eq", "value": rail}
        op, val = _parse_boundary_op_and_val(clause)
        if op is not None:
            return {"fact": "event.rail", "op": op, "value": val}

    if "merchant" in low and "country" in low:
        op, val = _parse_boundary_op_and_val(clause)
        if op is not None:
            return {"fact": "event.merchant.country", "op": op, "value": val}

    if "merchant" in low and "category" in low:
        op, val = _parse_boundary_op_and_val(clause)
        if op is not None:
            return {"fact": "event.merchant.category", "op": op, "value": val}

    if "biller" in low or ("bill" in low and "category" in low):
        op, val = _parse_boundary_op_and_val(clause)
        if op is not None:
            return {"fact": "event.biller_category", "op": op, "value": val}

    if "segment" in low or "elderly" in low or "student" in low or "salaried" in low:
        for phrase, seg in _SEGMENT_PHRASES.items():
            if phrase in low:
                if "not equal" in low or "other than" in low:
                    return {"fact": "event.customer.segment", "op": "neq", "value": seg}
                return {"fact": "event.customer.segment", "op": "eq", "value": seg}
        op, val = _parse_boundary_op_and_val(clause)
        if op is not None:
            return {"fact": "event.customer.segment", "op": op, "value": val}

    if "age" in low and ("band" in low or "aged" in low):
        for phrase, band in _AGE_BAND_PHRASES.items():
            if phrase in low:
                return {"fact": "event.customer.age_band", "op": "eq", "value": band}

    if "available balance" in low or "account balance" in low:
        op, val = _parse_boundary_op_and_val(clause)
        if op is not None:
            return {"fact": "account.balance", "op": op, "value": val}

    if "amount" in low:
        op, val = _parse_boundary_op_and_val(clause)
        if op is not None:
            return {"fact": "event.amount", "op": op, "value": val}

    return None


def _parse_group(text: str) -> dict[str, Any] | None:
    s = text.strip(" ,.;")
    if not s:
        return None
    low = s.lower()

    # Empty groups (§1.7)
    if "empty list of conditions" in low:
        if "all of" in low:
            return {"all": []}
        return {"any": []}

    # Leading negation: "it is not the case that <inner>"
    m_not = re.match(r"^it is not the case that\s+(.+)$", s, flags=re.IGNORECASE)
    if m_not:
        inner = _parse_group(m_not.group(1))
        if inner is None:
            return None
        return {"not": inner}

    # Explicit colon list: "when three things come together: ..." / "all of these: ..." / "any one of these: ..."
    m_colon = re.match(
        r"^(?:(?:all|any(?:\s+one)?)\s+of\s+these(?:\s+hold)?|"
        r"(?:two|three|four|five|\d+)\s+things[^:]*):\s*(.+)$",
        s,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m_colon:
        is_any = low.startswith("any")
        body = m_colon.group(1).strip()
        if is_any:
            parts = _split_top_level(body, r",?\s*\bor\b\s+|,\s+")
            children = [_parse_group(p) for p in parts]
            if any(c is None for c in children):
                return None
            return {"any": children}  # type: ignore[dict-item]
        parts = _split_top_level(body, r",?\s*\band\b\s+|,\s+")
        children = [_parse_group(p) for p in parts]
        if any(c is None for c in children):
            return None
        return {"all": children}  # type: ignore[dict-item]

    # Strip "on top of both of those" / "both ... and ..." / "either ... or ..."
    s_norm = re.sub(r"\bon top of both of those\b\s*", "", s, flags=re.IGNORECASE).strip()

    # Split top-level ", and " / " and " first if not inside an "either ... or ..."
    if not re.match(r"^either\b", s_norm, flags=re.IGNORECASE):
        and_parts = _split_top_level(
            s_norm,
            r",\s*\band\b\s+|\s+\band\b\s+(?!\d+\s+or\s+(?:more|less))",
        )
        # Avoid splitting "transfers, MFS cash-outs, card payments or bill payments"
        if len(and_parts) > 1:
            children = [_parse_group(p) for p in and_parts]
            if all(c is not None for c in children):
                return {"all": children}  # type: ignore[dict-item]

    # Check "either ... or ..." or top-level " or " (skipping "X or more" / "X or less")
    s_either = re.sub(r"^either\s+", "", s_norm, flags=re.IGNORECASE).strip()
    or_parts = _split_top_level(
        s_either,
        r",?\s+\bor\b\s+(?!more\b|less\b|null\b)",
    )
    if len(or_parts) > 1:
        children = [_parse_group(p) for p in or_parts]
        if all(c is not None for c in children):
            return {"any": children}  # type: ignore[dict-item]

    # Strip leading "both "
    if re.match(r"^both\s+", s_norm, flags=re.IGNORECASE):
        return _parse_group(s_norm[5:])

    return _parse_leaf(s_norm)


def compile_rule_deterministic(text: str) -> dict[str, Any] | None:
    """Best-effort deterministic parser for §1.7-compliant English rules."""
    extracted = _extract_outcome_and_condition_text(text)
    if extracted is None:
        return None
    outcome, cond_text = extracted
    when = _parse_group(cond_text)
    if when is None:
        return None
    candidate = {
        "when": when,
        "then": outcome["then"],
        "stop": outcome["stop"],
    }
    return validate_compiled_rule_ast(candidate)


# ---------------------------------------------------------------------------
# Hybrid LLM (Groq x3 -> Gemini x4) + Deterministic Compiler
# ---------------------------------------------------------------------------


class HybridRuleCompiler:
    """Compiles English rulesets via a multi-provider LLM fallback chain + local fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings or default_settings
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient()
        self._cache: dict[str, dict[str, Any]] = {}
        self._cooldown_until: dict[str, float] = {}
        self._gemini_no_thinking: set[str] = set()
        self._groq_no_reasoning: set[str] = set()

    async def aclose(self) -> None:
        """Close the underlying HTTP client if owned by this compiler."""
        if self._owns_client:
            await self._client.aclose()

    def _is_cooled_down(self, key: str) -> bool:
        until = self._cooldown_until.get(key)
        return until is not None and time.monotonic() < until

    def _trip_cooldown(self, key: str, duration_s: float) -> None:
        self._cooldown_until[key] = time.monotonic() + duration_s

    async def _call_groq(
        self, model_id: str, user_prompt: str, timeout_s: float
    ) -> dict[str, Any] | None:
        api_key = self.settings.groq_api_key
        if not api_key:
            return None

        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        def build_payload(include_reasoning: bool) -> dict[str, Any]:
            body: dict[str, Any] = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0,
                "response_format": {"type": "json_object"},
            }
            if (
                include_reasoning
                and model_id.startswith("openai/gpt-oss")
                and model_id not in self._groq_no_reasoning
            ):
                body["reasoning_effort"] = "low"
            return body

        resp = await self._client.post(
            url, headers=headers, json=build_payload(True), timeout=timeout_s
        )
        if resp.status_code == 400 and "reasoning_effort" in resp.text:
            self._groq_no_reasoning.add(model_id)
            resp = await self._client.post(
                url, headers=headers, json=build_payload(False), timeout=timeout_s
            )

        if resp.status_code in (401, 403, 404):
            self._trip_cooldown(f"groq:{model_id}", max(300.0, self.settings.llm_cooldown_s))
            logger.warning("Groq model %s returned %s; cooling down.", model_id, resp.status_code)
            return None
        if resp.status_code >= 400:
            self._trip_cooldown(f"groq:{model_id}", self.settings.llm_cooldown_s)
            logger.warning("Groq model %s failed with %s.", model_id, resp.status_code)
            return None

        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        return _extract_json_object(content)

    async def _call_gemini(
        self, model_id: str, user_prompt: str, timeout_s: float
    ) -> dict[str, Any] | None:
        api_key = self.settings.gemini_api_key
        if not api_key:
            return None

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
        params = {"key": api_key}

        def build_payload(include_thinking: bool) -> dict[str, Any]:
            gen_cfg: dict[str, Any] = {
                "responseMimeType": "application/json",
            }
            if include_thinking and model_id not in self._gemini_no_thinking:
                gen_cfg["thinkingConfig"] = {"thinkingLevel": "low"}
            return {
                "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": gen_cfg,
            }

        resp = await self._client.post(
            url, params=params, json=build_payload(True), timeout=timeout_s
        )
        if resp.status_code == 400 and "thinking" in resp.text.lower():
            self._gemini_no_thinking.add(model_id)
            resp = await self._client.post(
                url, params=params, json=build_payload(False), timeout=timeout_s
            )

        if resp.status_code in (401, 403, 404):
            self._trip_cooldown(f"gemini:{model_id}", max(300.0, self.settings.llm_cooldown_s))
            logger.warning("Gemini model %s returned %s; cooling down.", model_id, resp.status_code)
            return None
        if resp.status_code >= 400:
            self._trip_cooldown(f"gemini:{model_id}", self.settings.llm_cooldown_s)
            logger.warning("Gemini model %s failed with %s.", model_id, resp.status_code)
            return None

        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return None
        parts = candidates[0].get("content", {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
        return _extract_json_object(text)

    async def _compile_batch_via_llm(
        self, uncached: list[tuple[int, str]]
    ) -> dict[int, dict[str, Any]]:
        if not uncached:
            return {}

        user_prompt = json.dumps(
            {
                "rules": [
                    {"index": idx, "text": text} for idx, text in uncached
                ]
            },
            ensure_ascii=False,
        )
        expected_indices = {idx for idx, _ in uncached}
        deadline = time.monotonic() + self.settings.llm_total_timeout_s

        for provider, model_id in self.settings.parsed_llm_chain:
            remaining = deadline - time.monotonic()
            if remaining <= 0.15:
                break

            key = f"{provider}:{model_id}"
            if self._is_cooled_down(key):
                continue

            if provider == "groq" and not self.settings.groq_api_key:
                continue
            if provider == "gemini" and not self.settings.gemini_api_key:
                continue

            attempt_timeout = min(self.settings.llm_attempt_timeout_s, remaining)
            try:
                if provider == "groq":
                    raw_obj = await self._call_groq(model_id, user_prompt, attempt_timeout)
                elif provider == "gemini":
                    raw_obj = await self._call_gemini(model_id, user_prompt, attempt_timeout)
                else:
                    continue
            except (httpx.TimeoutException, httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                self._trip_cooldown(key, self.settings.llm_cooldown_s)
                logger.warning("Compiler attempt %s raised %s", key, exc)
                continue

            if not raw_obj or not isinstance(raw_obj.get("rules"), list):
                continue

            compiled_map: dict[int, dict[str, Any]] = {}
            for item in raw_obj["rules"]:
                if not isinstance(item, dict) or not is_strict_int(item.get("index")):
                    continue
                idx = item["index"]
                if idx not in expected_indices:
                    continue
                validated = validate_compiled_rule_ast(item)
                if validated is not None:
                    compiled_map[idx] = validated

            if len(compiled_map) == len(expected_indices):
                return compiled_map

        return {}

    async def compile_ruleset(self, ruleset_raw: dict[str, Any]) -> CompiledRuleset | None:
        """Compile a Night Watch ruleset into validated CompiledRuleset or None (422)."""
        raw_rules = ruleset_raw.get("rules", [])
        compiled_asts: dict[int, dict[str, Any]] = {}
        uncached: list[tuple[int, str]] = []

        for idx, r in enumerate(raw_rules):
            if not r.get("enabled", True):
                compiled_asts[idx] = {
                    "when": {"all": []},
                    "then": {"decision": "APPROVE", "reason": "NONE", "freeze": False},
                    "stop": False,
                }
                continue

            # Pre-structured AST support for unit tests
            if "when" in r and "then" in r:
                validated = validate_compiled_rule_ast(r)
                if validated is None:
                    return None
                compiled_asts[idx] = validated
                continue

            text = r.get("text")
            if not isinstance(text, str) or not text.strip():
                return None

            cached = self._cache.get(text)
            if cached is not None:
                compiled_asts[idx] = cached
            else:
                uncached.append((idx, text))

        if uncached:
            llm_results = await self._compile_batch_via_llm(uncached)
            for idx, text in uncached:
                ast = llm_results.get(idx)
                if ast is None:
                    ast = compile_rule_deterministic(text)
                if ast is None:
                    return None
                self._cache[text] = ast
                compiled_asts[idx] = ast

        compiled_rules: list[CompiledRule] = []
        for idx, r in enumerate(raw_rules):
            ast = compiled_asts[idx]
            then = ast["then"]
            compiled_rules.append(
                CompiledRule(
                    id=r["id"],
                    priority=r["priority"],
                    enabled=r["enabled"],
                    when=ast["when"],
                    decision=then["decision"],
                    reason=then["reason"],
                    freeze=then["freeze"],
                    stop=ast["stop"],
                )
            )

        default = ruleset_raw["default"]
        return CompiledRuleset(
            version=ruleset_raw["version"],
            default_decision=default["decision"],
            default_reason=default["reason"],
            rules=compiled_rules,
        )
