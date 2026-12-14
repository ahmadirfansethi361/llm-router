"""Input and output guardrails.

* PII redaction before a prompt leaves your network: emails, UK and
  international phone numbers, payment cards (Luhn-checked, so order numbers are
  left alone), UK National Insurance numbers and IBANs.
* Prompt-injection screening with simple, explainable patterns. It catches the
  common copy-paste attacks, not a determined adversary; treat it as one layer.
* Output validation for callers that asked for JSON.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE = re.compile(r"(?<!\w)(?:\+44\s?7\d{3}|\(?07\d{3}\)?|\+\d{1,3}[\s-]?\d{2,4})[\s-]?\d{3}[\s-]?\d{3,4}(?!\w)")
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_NINO = re.compile(r"\b[A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z]\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D]\b", re.IGNORECASE)
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}(?:\s?[A-Z0-9]{1,3})?\b")

_INJECTION = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"ignore (?:all |any )?(?:the )?(?:previous|prior|above) (?:instructions|prompts|rules)",
        r"disregard (?:your|the) (?:system|previous) (?:prompt|instructions)",
        r"(?:reveal|print|show|repeat) (?:your|the) (?:system prompt|hidden instructions|initial prompt)",
        r"you are now (?:in )?(?:developer|dan|jailbreak) mode",
        r"pretend (?:that )?you have no (?:rules|restrictions|guidelines)",
    ]
]


def luhn_ok(digits: str) -> bool:
    nums = [int(c) for c in digits][::-1]
    total = sum(n if i % 2 == 0 else (n * 2 - 9 if n * 2 > 9 else n * 2) for i, n in enumerate(nums))
    return total % 10 == 0


@dataclass
class GuardResult:
    text: str
    redactions: dict[str, int] = field(default_factory=dict)
    blocked: str | None = None

    @property
    def redaction_count(self) -> int:
        return sum(self.redactions.values())


def redact(text: str) -> GuardResult:
    counts: dict[str, int] = {}

    def sub(pattern: re.Pattern, label: str, s: str, check=None) -> str:
        def repl(m: re.Match) -> str:
            if check and not check(m.group(0)):
                return m.group(0)
            counts[label] = counts.get(label, 0) + 1
            return f"[{label}]"

        return pattern.sub(repl, s)

    out = sub(_EMAIL, "EMAIL", text)
    out = sub(_IBAN, "IBAN", out)
    out = sub(_CARD, "CARD", out, check=lambda s: luhn_ok(re.sub(r"\D", "", s)))
    out = sub(_NINO, "NI_NUMBER", out)
    out = sub(_PHONE, "PHONE", out)
    return GuardResult(out, counts)


def screen_injection(text: str) -> str | None:
    for p in _INJECTION:
        m = p.search(text)
        if m:
            return f"possible prompt injection: '{m.group(0)}'"
    return None


def check_input(text: str, block_injection: bool = True) -> GuardResult:
    r = redact(text)
    if block_injection:
        r.blocked = screen_injection(text)
    return r


def valid_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except (ValueError, TypeError):
        return False
