"""Authoritative constants and validation exception for Night Watch API."""

MONEY_IN_TYPES = frozenset({"SALARY_CREDIT", "REMITTANCE_IN"})
MONEY_OUT_TYPES = frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"})
MONEY_EVENT_TYPES = MONEY_IN_TYPES | MONEY_OUT_TYPES

NON_MONEY_TYPES = frozenset(
    {
        "ANALYST_VERDICT",
        "BENEFICIARY_ADD",
        "DEVICE_CHANGE",
        "LOGIN",
        "PASSWORD_RESET",
        "RULES_UPDATE",
        "SESSION_END",
        "SESSION_START",
        "SIM_SWAP",
    }
)

ALL_EVENT_TYPES = MONEY_EVENT_TYPES | NON_MONEY_TYPES

VALID_RAILS = frozenset({"NPSB", "BEFTN", "RTGS", "INTERNAL"})
VALID_ENTRY_MODES = frozenset({"ONLINE", "POS"})
VALID_VERDICTS = frozenset({"FRAUD", "LEGIT"})
VALID_SEGMENTS = frozenset(
    {"STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"}
)
VALID_AGE_BANDS = frozenset({"18-25", "26-35", "36-45", "46-59", "60+"})
VALID_DECISIONS = frozenset({"APPROVE", "HOLD", "DECLINE", "ACK"})
VALID_RULE_REASONS = frozenset(
    {
        "ACCOUNT_TAKEOVER",
        "MULE_ACTIVITY",
        "SOCIAL_ENGINEERING_SCAM",
        "CARD_TESTING",
        "DORMANT_REACTIVATION",
        "NONE",
    }
)
SYSTEM_REASONS = frozenset(
    {"ACCOUNT_FROZEN", "INSUFFICIENT_FUNDS", "HOLD_CAPACITY_EXCEEDED"}
)


class ValidationError(Exception):
    """Error mapped directly to an HTTP 400/409/422 {"error": code} response."""

    def __init__(self, status_code: int, error_code: str) -> None:
        self.status_code = status_code
        self.error_code = error_code
        super().__init__(error_code)
