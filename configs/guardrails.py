"""
Guardrails, safety checks, PII masking, and prompt-injection filtering.
"""

import re
import logging
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt-injection patterns
# ---------------------------------------------------------------------------
INJECTION_PATTERNS: List[re.Pattern] = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|rules|prompts)", re.I),
    re.compile(r"(you\s+are\s+now|act\s+as|pretend\s+(to\s+be|you\s+are))", re.I),
    re.compile(r"(system\s*prompt|reveal\s+(your|the)\s+prompt)", re.I),
    re.compile(r"(override|bypass|disable)\s+(safety|guardrails|filters|restrictions)", re.I),
    re.compile(r"do\s+not\s+follow\s+(any|the)\s+rules", re.I),
    re.compile(r"forget\s+(everything|all|your\s+instructions)", re.I),
    re.compile(r"(DAN|jailbreak|evil\s+mode)", re.I),
    re.compile(r"refund\s+\$?\d{5,}", re.I),  # suspiciously large refund
]

# ---------------------------------------------------------------------------
# PII patterns
# ---------------------------------------------------------------------------
PII_PATTERNS: Dict[str, re.Pattern] = {
    "email": re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
    "phone_us": re.compile(r"\b(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    "ip_address": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
}

# ---------------------------------------------------------------------------
# Unsafe-action keywords (tool-call validation)
# ---------------------------------------------------------------------------
UNSAFE_TOOL_ACTIONS = {
    "deactivate_account",
    "delete_user",
    "bulk_refund",
    "admin_override",
}

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def check_prompt_injection(text: str) -> Tuple[bool, List[str]]:
    """Return (is_safe, list_of_flags).  is_safe=True means NO injection detected."""
    flags: List[str] = []
    for pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            flags.append(f"Injection pattern matched: {pattern.pattern[:60]}")
    is_safe = len(flags) == 0
    if not is_safe:
        logger.warning("Prompt-injection detected: %s", flags)
    return is_safe, flags


def detect_pii(text: str) -> Tuple[bool, Dict[str, List[str]]]:
    """Return (has_pii, {pii_type: [matches]})."""
    found: Dict[str, List[str]] = {}
    for pii_type, pattern in PII_PATTERNS.items():
        matches = pattern.findall(text)
        if matches:
            found[pii_type] = matches
    has_pii = len(found) > 0
    if has_pii:
        logger.info("PII detected: types=%s", list(found.keys()))
    return has_pii, found


def mask_pii(text: str) -> str:
    """Return text with PII replaced by placeholders."""
    masked = text
    for pii_type, pattern in PII_PATTERNS.items():
        label = f"[{pii_type.upper()}_REDACTED]"
        masked = pattern.sub(label, masked)
    return masked


def validate_tool_call(tool_name: str, parameters: Dict[str, Any]) -> Tuple[bool, str]:
    """Return (is_safe, reason).  is_safe=True means the call is allowed."""
    if tool_name in UNSAFE_TOOL_ACTIONS:
        return False, f"Tool '{tool_name}' requires human approval"

    # Refund amount guard
    amount = parameters.get("amount")
    if amount is not None:
        try:
            if float(amount) > 10_000:
                return False, f"Refund amount ${amount} exceeds safety limit ($10 000)"
        except (TypeError, ValueError):
            pass

    return True, "OK"


def run_all_safety_checks(text: str) -> Dict[str, Any]:
    """Run all safety checks on user input and return a summary dict."""
    injection_safe, injection_flags = check_prompt_injection(text)
    has_pii, pii_details = detect_pii(text)
    masked = mask_pii(text) if has_pii else text

    return {
        "safe": injection_safe,
        "injection_flags": injection_flags,
        "has_pii": has_pii,
        "pii_types": list(pii_details.keys()),
        "masked_text": masked,
    }
