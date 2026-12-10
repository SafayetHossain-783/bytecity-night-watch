"""Rule evaluation engine, 7-step decision pipeline, and Night Watch bank mechanics."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any
import unicodedata

from app.schemas.events import MONEY_IN_TYPES, MONEY_OUT_TYPES
from app.services.features import (
    DHAKA_TZ,
    compute_response_facts,
    resolve_fact,
)
from app.services.sequencer import SessionState
from app.services.validator import is_strict_int, parse_iso_timestamp

_SEVERITY: dict[str, int] = {"APPROVE": 0, "HOLD": 1, "DECLINE": 2}


@dataclass(frozen=True)
class CompiledRule:
    """Compiled representation of a single Night Watch rule."""

    id: str
    priority: int
    enabled: bool
    when: dict[str, Any]
    decision: str
    reason: str
    freeze: bool = False
    stop: bool = False


@dataclass(frozen=True)
class CompiledRuleset:
    """Compiled ruleset active for a night."""

    version: str
    default_decision: str
    default_reason: str
    rules: list[CompiledRule]


RuleCompiler = Callable[[dict[str, Any]], Awaitable[CompiledRuleset | None]]


def _json_type(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, int):
        return "int"
    if isinstance(val, float):
        return "float"
    if isinstance(val, str):
        return "str"
    if isinstance(val, list):
        return "list"
    if isinstance(val, dict):
        return "dict"
    return type(val).__name__


def collect_condition_facts(node: dict[str, Any], out: list[str]) -> None:
    """Collect all leaf fact names referenced inside a condition AST in order."""
    if "all" in node:
        for child in node["all"]:
            collect_condition_facts(child, out)
        return
    if "any" in node:
        for child in node["any"]:
            collect_condition_facts(child, out)
        return
    if "not" in node:
        collect_condition_facts(node["not"], out)
        return
    if "fact" in node:
        out.append(node["fact"])


def eval_condition(node: dict[str, Any], fact_getter: Callable[[str], Any]) -> bool:
    """Evaluate a compiled condition AST strictly per Rule Language §1.3–§1.4."""
    if "all" in node:
        return all(eval_condition(child, fact_getter) for child in node["all"])
    if "any" in node:
        return any(eval_condition(child, fact_getter) for child in node["any"])
    if "not" in node:
        return not eval_condition(node["not"], fact_getter)

    fact_val = fact_getter(node["fact"])
    op = node["op"]
    val = node.get("value")

    if op == "is_missing":
        return fact_val is None

    if fact_val is None:
        return False

    if op == "eq":
        return (
            val is not None
            and _json_type(fact_val) == _json_type(val)
            and fact_val == val
        )

    if op == "neq":
        return (
            val is not None
            and _json_type(fact_val) == _json_type(val)
            and fact_val != val
        )

    if op in ("gt", "gte", "lt", "lte"):
        if not is_strict_int(fact_val) or not is_strict_int(val):
            return False
        if op == "gt":
            return fact_val > val
        if op == "gte":
            return fact_val >= val
        if op == "lt":
            return fact_val < val
        return fact_val <= val

    if op == "in":
        if not isinstance(val, list):
            return False
        fact_t = _json_type(fact_val)
        return any(
            el is not None and fact_t == _json_type(el) and fact_val == el
            for el in val
        )

    if op == "not_in":
        if not isinstance(val, list):
            return False
        fact_t = _json_type(fact_val)
        return not any(
            el is not None and fact_t == _json_type(el) and fact_val == el
            for el in val
        )

    if op == "contains_any":
        if not isinstance(fact_val, str) or not isinstance(val, list):
            return False
        norm_fact = unicodedata.normalize("NFC", fact_val).lower()
        for el in val:
            if isinstance(el, str):
                if unicodedata.normalize("NFC", el).lower() in norm_fact:
                    return True
        return False

    return False


def evaluate_ruleset(
    session: SessionState,
    event: dict[str, Any],
    event_ts: datetime,
    ruleset: CompiledRuleset,
) -> tuple[str, list[str], list[str], bool, dict[str, Any]]:
    """Evaluate enabled rules by priority/id and return decision + response facts."""
    enabled_rules = sorted(
        (r for r in ruleset.rules if r.enabled),
        key=lambda r: (r.priority, r.id),
    )

    referenced_facts: list[str] = []
    for rule in enabled_rules:
        collect_condition_facts(rule.when, referenced_facts)

    response_facts = compute_response_facts(
        session, event, event_ts, referenced_facts
    )

    memo: dict[str, Any] = dict(response_facts)

    def fact_getter(name: str) -> Any:
        if name not in memo:
            memo[name] = resolve_fact(session, event, event_ts, name)
        return memo[name]

    matched_objs: list[CompiledRule] = []
    matched_rules: list[str] = []
    for rule in enabled_rules:
        if eval_condition(rule.when, fact_getter):
            matched_objs.append(rule)
            matched_rules.append(rule.id)
            if rule.stop:
                break

    if not matched_objs:
        return (
            ruleset.default_decision,
            [ruleset.default_reason],
            [],
            False,
            response_facts,
        )

    decision = max(
        (r.decision for r in matched_objs),
        key=lambda d: _SEVERITY.get(d, 0),
    )

    reason_codes: list[str] = []
    seen_reasons: set[str] = set()
    for r in matched_objs:
        if r.reason != "NONE" and r.reason not in seen_reasons:
            seen_reasons.add(r.reason)
            reason_codes.append(r.reason)
    if not reason_codes:
        reason_codes = ["NONE"]

    should_freeze = any(
        r.decision == "DECLINE" and r.freeze for r in matched_objs
    )
    return (decision, reason_codes, matched_rules, should_freeze, response_facts)


async def passthrough_rule_compiler(
    ruleset_raw: dict[str, Any],
) -> CompiledRuleset | None:
    """Placeholder compiler accepting empty or pre-structured rules before Step 6."""
    compiled_rules: list[CompiledRule] = []
    for r in ruleset_raw.get("rules", []):
        if "when" not in r or "then" not in r:
            return None
        then = r["then"]
        compiled_rules.append(
            CompiledRule(
                id=r["id"],
                priority=r["priority"],
                enabled=r["enabled"],
                when=r["when"],
                decision=then["decision"],
                reason=then["reason"],
                freeze=bool(then.get("freeze", False)),
                stop=bool(r.get("stop", False)),
            )
        )
    default = ruleset_raw["default"]
    return CompiledRuleset(
        version=ruleset_raw["version"],
        default_decision=default["decision"],
        default_reason=default["reason"],
        rules=compiled_rules,
    )


def _ack_response() -> tuple[int, dict[str, Any]]:
    return (
        200,
        {
            "decision": "ACK",
            "reason_codes": ["NONE"],
            "matched_rules": [],
            "actions": [],
        },
    )


def _record_event(
    session: SessionState, event: dict[str, Any], event_ts: datetime
) -> None:
    session.history.append(event)
    session.history_ts.append(event_ts)
    session.events_by_seq[event["seq"]] = event


def _build_explanation(
    decision: str,
    reason_codes: list[str],
    matched_rules: list[str],
    facts: dict[str, Any] | None,
    system_note: str | None = None,
) -> str:
    if system_note:
        return system_note
    if not matched_rules:
        base = f"{decision} by default ({','.join(reason_codes)})"
    else:
        base = f"{decision} by {', '.join(matched_rules)} ({', '.join(reason_codes)})"
    if facts:
        fact_str = ", ".join(
            f"{k}={'null' if v is None else ('true' if v is True else ('false' if v is False else v))}"
            for k, v in facts.items()
        )
        return f"{base}; facts: {fact_str}."
    return f"{base}."


class NightWatchEngine:
    """Executes Night Watch rule compilation, bank state updates, and 7-step pipeline."""

    def __init__(self, compiler: RuleCompiler | None = None) -> None:
        self.compiler: RuleCompiler = compiler or passthrough_rule_compiler

    async def process_event(
        self, session: SessionState, event: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        """Process one valid, in-order event within an isolated session."""
        event_type = event["type"]
        event_ts = parse_iso_timestamp(event["ts"])

        if event_type == "SESSION_START":
            raw_rules = event["config"]["rules"]
            compiled = await self.compiler(raw_rules)
            _record_event(session, event, event_ts)
            if compiled is None:
                default = raw_rules["default"]
                session.compiled_ruleset = CompiledRuleset(
                    version=raw_rules["version"],
                    default_decision=default["decision"],
                    default_reason=default["reason"],
                    rules=[],
                )
                return (422, {"error": "COMPILATION_FAILED"})
            session.compiled_ruleset = compiled
            return _ack_response()

        if event_type == "RULES_UPDATE":
            raw_rules = event["rules"]
            compiled = await self.compiler(raw_rules)
            _record_event(session, event, event_ts)
            if compiled is None:
                return (422, {"error": "COMPILATION_FAILED"})
            session.compiled_ruleset = compiled
            return _ack_response()

        if event_type == "ANALYST_VERDICT":
            ref_seq = event["ref_seq"]
            verdict = event["verdict"]
            if ref_seq in session.open_holds:
                hold = session.open_holds.pop(ref_seq)
                if verdict == "FRAUD":
                    session.accounts[hold["account_id"]] += hold["amount"]
                elif (
                    verdict == "LEGIT"
                    and hold["type"] == "TRANSFER"
                    and hold["rail"] == "INTERNAL"
                ):
                    session.accounts[hold["counterparty_account_id"]] += hold["amount"]

            ref_ev = session.events_by_seq.get(ref_seq)
            if (
                verdict == "FRAUD"
                and ref_ev is not None
                and ref_ev.get("type") == "TRANSFER"
            ):
                session.confirmed_fraud_payees.add(
                    ref_ev["counterparty"]["account_id"]
                )

            _record_event(session, event, event_ts)
            return _ack_response()

        if event_type not in MONEY_IN_TYPES and event_type not in MONEY_OUT_TYPES:
            _record_event(session, event, event_ts)
            return _ack_response()

        account_id = event["account_id"]
        amount = event["amount"]

        # Step 1: Money coming in -> credit immediately (even into frozen account)
        if event_type in MONEY_IN_TYPES:
            session.accounts[account_id] += amount
            _record_event(session, event, event_ts)
            return (
                200,
                {
                    "decision": "APPROVE",
                    "reason_codes": ["NONE"],
                    "matched_rules": [],
                    "actions": [],
                    "balance_after": session.accounts[account_id],
                    "explanation": f"APPROVE incoming credit of {amount} to {account_id}.",
                },
            )

        # Step 2: Frozen account
        if account_id in session.frozen_accounts:
            _record_event(session, event, event_ts)
            return (
                200,
                {
                    "decision": "DECLINE",
                    "reason_codes": ["ACCOUNT_FROZEN"],
                    "matched_rules": [],
                    "actions": [],
                    "balance_after": session.accounts[account_id],
                    "explanation": f"DECLINE because account {account_id} is frozen (ACCOUNT_FROZEN).",
                },
            )

        # Step 3: Insufficient funds
        if session.accounts[account_id] < amount:
            _record_event(session, event, event_ts)
            return (
                200,
                {
                    "decision": "DECLINE",
                    "reason_codes": ["INSUFFICIENT_FUNDS"],
                    "matched_rules": [],
                    "actions": [],
                    "balance_after": session.accounts[account_id],
                    "explanation": (
                        f"DECLINE due to insufficient funds on {account_id} "
                        f"(balance {session.accounts[account_id]} < amount {amount})."
                    ),
                },
            )

        # Step 4: Rule engine (current event is NOT in session.history yet)
        assert session.compiled_ruleset is not None
        decision, reason_codes, matched_rules, should_freeze, response_facts = (
            evaluate_ruleset(session, event, event_ts, session.compiled_ruleset)
        )

        # Step 5: Hold capacity (Dhaka hour)
        if decision == "HOLD":
            dhaka_dt = event_ts.astimezone(DHAKA_TZ)
            hour_key = (dhaka_dt.date(), dhaka_dt.hour)
            if session.holds_by_hour.get(hour_key, 0) >= session.hold_capacity_per_hour:
                decision = "APPROVE"
                reason_codes = ["HOLD_CAPACITY_EXCEEDED"]
            else:
                session.holds_by_hour[hour_key] = (
                    session.holds_by_hour.get(hour_key, 0) + 1
                )

        # Step 6: Freeze
        actions: list[dict[str, str]] = []
        if decision == "DECLINE" and should_freeze:
            actions = [{"type": "FREEZE", "account_id": account_id}]
            session.frozen_accounts.add(account_id)

        # Step 7: Apply and store
        if decision == "APPROVE":
            session.accounts[account_id] -= amount
            if event_type == "TRANSFER" and event["rail"] == "INTERNAL":
                session.accounts[event["counterparty"]["account_id"]] += amount
        elif decision == "HOLD":
            session.accounts[account_id] -= amount
            session.open_holds[event["seq"]] = {
                "account_id": account_id,
                "amount": amount,
                "type": event_type,
                "rail": event.get("rail"),
                "counterparty_account_id": event.get("counterparty", {}).get("account_id"),
            }

        balance_after = session.accounts[account_id]
        _record_event(session, event, event_ts)
        explanation = _build_explanation(
            decision, reason_codes, matched_rules, response_facts
        )
        return (
            200,
            {
                "decision": decision,
                "reason_codes": reason_codes,
                "matched_rules": matched_rules,
                "actions": actions,
                "balance_after": balance_after,
                "facts": response_facts,
                "explanation": explanation,
            },
        )
