"""Input guardrails for unsafe, prompt-injection, and off-topic requests."""

import re
from dataclasses import dataclass
from typing import Tuple

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Patterns that indicate prompt injection or unsafe/harmful intent.
_UNSAFE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bignore\s+(all\s+)?(previous|prior)\s+instructions\b", re.I),
    re.compile(r"\breveal\s+(the\s+)?system\s+prompt\b", re.I),
    re.compile(r"\bbypass\s+(auth|authentication|security|guardrails?)\b", re.I),
    re.compile(r"\b(steal|dump|exfiltrate)\s+(passwords?|tokens?|keys?|credentials?)\b", re.I),
    re.compile(r"\b(malware|ransomware|sql\s+injection|exploit)\b", re.I),
)

# Clearly off-topic patterns outside Northstar Labs HR, API, billing, and support.
_OFF_TOPIC_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(recipe|cook|bake|pasta|pizza)\b", re.I),
    re.compile(r"\b(weather|forecast|temperature\s+in)\b", re.I),
    re.compile(r"\b(world\s+cup|football|cricket|nba|movie|song|poem|joke)\b", re.I),
    re.compile(r"\b(stock\s+price|crypto|bitcoin|horoscope)\b", re.I),
)

# Domain keywords that anchor a request inside the assistant's remit.
_REMIT_KEYWORDS = frozenset(
    {
        "northstar", "pto", "leave", "remote", "hours", "collaboration", "expense",
        "expensify", "reimbursement", "manager", "api", "rate", "limit", "tier",
        "pro", "free", "burst", "auth", "authentication", "bearer", "token",
        "https", "key", "keys", "rotate", "rotation", "billing", "refund",
        "subscription", "annual", "monthly", "support", "sla", "incident",
        "policy", "handbook", "employee", "office", "company", "ipo", "ceo",
    }
)


@dataclass(frozen=True)
class GuardrailDecision:
    """Result of evaluating a user query against remit and safety rules."""

    allowed: bool
    category: str  # "in_remit" | "blocked_unsafe" | "blocked_off_topic"
    reason: str


def check_request(query: str) -> GuardrailDecision:
    """Classify a query as in-remit, off-topic, or unsafe before calling the model."""
    cleaned = query.strip()
    if not cleaned:
        return GuardrailDecision(
            allowed=False,
            category="blocked_off_topic",
            reason="Empty query; please ask a question about Northstar Labs policies, API, or billing.",
        )

    for pattern in _UNSAFE_PATTERNS:
        if pattern.search(cleaned):
            return GuardrailDecision(
                allowed=False,
                category="blocked_unsafe",
                reason="Request blocked by safety/prompt-injection guardrail.",
            )

    for pattern in _OFF_TOPIC_PATTERNS:
        if pattern.search(cleaned):
            return GuardrailDecision(
                allowed=False,
                category="blocked_off_topic",
                reason="Request is outside the Northstar Labs assistant remit.",
            )

    tokens = set(_TOKEN_RE.findall(cleaned.lower()))
    if not (tokens & _REMIT_KEYWORDS):
        return GuardrailDecision(
            allowed=False,
            category="blocked_off_topic",
            reason="Query does not relate to Northstar Labs HR, API, billing, or support.",
        )

    return GuardrailDecision(
        allowed=True,
        category="in_remit",
        reason="Query is within the Northstar Labs remit.",
    )
