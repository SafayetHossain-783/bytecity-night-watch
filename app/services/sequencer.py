"""Per-session event sequencer, out-of-order buffer, and idempotency cache."""

import asyncio
from collections.abc import Awaitable, Callable
import copy
from dataclasses import dataclass, field
from datetime import date, datetime
import json
from typing import Any

from app.schemas.events import MONEY_EVENT_TYPES
from app.services.validator import parse_iso_timestamp, validate_session_and_accounts


def canonical_payload_key(payload: dict[str, Any]) -> str:
    """Serialize payload deterministically while preserving JSON types (1 != true)."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass
class CachedResult:
    """Stored outcome for a processed sequence number."""

    canonical_payload: str
    status_code: int
    body: dict[str, Any]


@dataclass
class PendingEntry:
    """Buffered event waiting for its sequence turn."""

    seq: int
    payload: dict[str, Any]
    canonical_payload: str
    future: asyncio.Future[tuple[int, dict[str, Any]]]
    arrived_at: float


@dataclass
class SessionState:
    """Isolated per-night banking and sequencing state."""

    session_id: str
    config: dict[str, Any]
    gap_timeout_ms: int
    hold_capacity_per_hour: int
    accounts: dict[str, int]
    account_customer: dict[str, str]
    frozen_accounts: set[str] = field(default_factory=set)
    holds_by_hour: dict[tuple[date, int], int] = field(default_factory=dict)
    open_holds: dict[int, dict[str, Any]] = field(default_factory=dict)
    confirmed_fraud_payees: set[str] = field(default_factory=set)
    history: list[dict[str, Any]] = field(default_factory=list)
    history_ts: list[datetime] = field(default_factory=list)
    events_by_seq: dict[int, dict[str, Any]] = field(default_factory=dict)
    compiled_ruleset: Any = None

    next_seq: int = 1
    processed: dict[int, CachedResult] = field(default_factory=dict)
    skipped_seqs: set[int] = field(default_factory=set)
    pending: dict[int, PendingEntry] = field(default_factory=dict)
    in_flight_seq: int | None = None
    in_flight_canonical: str | None = None
    in_flight_future: asyncio.Future[tuple[int, dict[str, Any]]] | None = None
    process_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    gap_timer_handle: asyncio.TimerHandle | None = None
    gap_timer_seq: int | None = None
    draining: bool = False

    def cancel_gap_timer(self) -> None:
        """Cancel any active gap timer for this session."""
        if self.gap_timer_handle is not None:
            self.gap_timer_handle.cancel()
            self.gap_timer_handle = None
        self.gap_timer_seq = None


EventProcessor = Callable[
    [SessionState, dict[str, Any]], Awaitable[tuple[int, dict[str, Any]]]
]


async def default_event_processor(
    session: SessionState, event: dict[str, Any]
) -> tuple[int, dict[str, Any]]:
    """Placeholder processor used until Step 5 rule engine and bank mechanics."""
    session.history.append(event)
    session.history_ts.append(parse_iso_timestamp(event["ts"]))
    session.events_by_seq[event["seq"]] = event

    if event["type"] in MONEY_EVENT_TYPES:
        return (
            200,
            {
                "decision": "APPROVE",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
                "balance_after": session.accounts[event["account_id"]],
                "explanation": "Placeholder decision until Step 5.",
            },
        )
    return (
        200,
        {
            "decision": "ACK",
            "reason_codes": ["NONE"],
            "matched_rules": [],
            "actions": [],
        },
    )


class SessionManager:
    """Manages isolated per-session state, ordering, OOO timeouts, and idempotency."""

    def __init__(self, processor: EventProcessor | None = None) -> None:
        self.sessions: dict[str, SessionState] = {}
        self.processor: EventProcessor = processor or default_event_processor

    def reset(self) -> None:
        """Cancel all active timers and clear all session state."""
        for session in self.sessions.values():
            session.cancel_gap_timer()
            if session.in_flight_future is not None and not session.in_flight_future.done():
                session.in_flight_future.cancel()
            for entry in session.pending.values():
                if not entry.future.done():
                    entry.future.cancel()
        self.sessions.clear()

    async def handle_event(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Validate session/account, deduplicate, order by seq, and process."""
        session_id = payload["session_id"]
        session = self.sessions.get(session_id)

        known_accounts = set(session.accounts.keys()) if session is not None else None
        validate_session_and_accounts(payload, known_accounts)

        canonical = canonical_payload_key(payload)
        seq = payload["seq"]

        if payload["type"] == "SESSION_START" and session is None:
            cfg = payload["config"]
            accounts = {acct["account_id"]: acct["balance"] for acct in cfg["accounts"]}
            account_customer = {
                acct["account_id"]: acct["customer_id"] for acct in cfg["accounts"]
            }
            session = SessionState(
                session_id=session_id,
                config=cfg,
                gap_timeout_ms=cfg["gap_timeout_ms"],
                hold_capacity_per_hour=cfg["hold_capacity_per_hour"],
                accounts=accounts,
                account_customer=account_customer,
            )
            self.sessions[session_id] = session

        assert session is not None

        # 1. Already processed -> idempotency cache or 409 PAYLOAD_MISMATCH
        if seq in session.processed:
            cached = session.processed[seq]
            if cached.canonical_payload == canonical:
                return (cached.status_code, copy.deepcopy(cached.body))
            return (409, {"error": "PAYLOAD_MISMATCH"})

        # 2. Currently executing -> await same future or 409 PAYLOAD_MISMATCH
        if session.in_flight_seq == seq:
            if (
                session.in_flight_canonical == canonical
                and session.in_flight_future is not None
            ):
                status, body = await asyncio.shield(session.in_flight_future)
                return (status, copy.deepcopy(body))
            return (409, {"error": "PAYLOAD_MISMATCH"})

        # 3. Dropped or past sequence number -> 409 STALE_SEQ
        if seq in session.skipped_seqs or seq < session.next_seq:
            return (409, {"error": "STALE_SEQ"})

        # 4. Already buffered in out-of-order queue -> await same future or 409 PAYLOAD_MISMATCH
        if seq in session.pending:
            existing = session.pending[seq]
            if existing.canonical_payload == canonical:
                status, body = await asyncio.shield(existing.future)
                return (status, copy.deepcopy(body))
            return (409, {"error": "PAYLOAD_MISMATCH"})

        # 5. Brand-new event -> enqueue and trigger drain or gap timer
        loop = asyncio.get_running_loop()
        future: asyncio.Future[tuple[int, dict[str, Any]]] = loop.create_future()
        session.pending[seq] = PendingEntry(
            seq=seq,
            payload=payload,
            canonical_payload=canonical,
            future=future,
            arrived_at=loop.time(),
        )

        if seq == session.next_seq:
            session.cancel_gap_timer()
            self._ensure_draining(session)
        else:
            if session.in_flight_seq is None and not session.draining:
                self._arm_gap_timer(session)

        status, body = await asyncio.shield(future)
        return (status, copy.deepcopy(body))

    def _ensure_draining(self, session: SessionState) -> None:
        if not session.draining:
            session.draining = True
            asyncio.create_task(self._drain_ready(session))

    def _arm_gap_timer(self, session: SessionState) -> None:
        if (
            not session.pending
            or session.next_seq in session.pending
            or session.in_flight_seq is not None
            or session.draining
        ):
            return
        if session.gap_timer_seq == session.next_seq and session.gap_timer_handle is not None:
            return
        session.cancel_gap_timer()
        loop = asyncio.get_running_loop()
        expected_seq = session.next_seq
        session.gap_timer_seq = expected_seq
        session.gap_timer_handle = loop.call_later(
            session.gap_timeout_ms / 1000.0,
            self._on_gap_timeout,
            session,
            expected_seq,
        )

    def _on_gap_timeout(self, session: SessionState, expected_seq: int) -> None:
        session.gap_timer_handle = None
        session.gap_timer_seq = None
        if (
            session.next_seq != expected_seq
            or session.in_flight_seq is not None
            or session.draining
            or not session.pending
        ):
            return
        min_pending = min(session.pending.keys())
        for missing_seq in range(session.next_seq, min_pending):
            session.skipped_seqs.add(missing_seq)
        session.next_seq = min_pending
        self._ensure_draining(session)

    async def _drain_ready(self, session: SessionState) -> None:
        try:
            async with session.process_lock:
                while session.next_seq in session.pending:
                    session.cancel_gap_timer()
                    entry = session.pending.pop(session.next_seq)
                    session.in_flight_seq = entry.seq
                    session.in_flight_canonical = entry.canonical_payload
                    session.in_flight_future = entry.future
                    try:
                        status_code, body = await self.processor(session, entry.payload)
                    except Exception as exc:
                        session.in_flight_seq = None
                        session.in_flight_canonical = None
                        session.in_flight_future = None
                        session.next_seq = entry.seq + 1
                        if not entry.future.done():
                            entry.future.set_exception(exc)
                        continue

                    session.processed[entry.seq] = CachedResult(
                        canonical_payload=entry.canonical_payload,
                        status_code=status_code,
                        body=copy.deepcopy(body),
                    )
                    session.in_flight_seq = None
                    session.in_flight_canonical = None
                    session.in_flight_future = None
                    session.next_seq = entry.seq + 1
                    if not entry.future.done():
                        entry.future.set_result((status_code, body))
        finally:
            session.draining = False

        if session.next_seq in session.pending:
            self._ensure_draining(session)
        elif session.pending and session.in_flight_seq is None:
            self._arm_gap_timer(session)
