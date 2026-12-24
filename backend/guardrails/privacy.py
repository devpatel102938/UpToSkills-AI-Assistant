"""
PII / secret detection and redaction used on user queries (before retrieval and LLM calls),
on generated answers (before they reach the user) and on escalation summaries.

Standalone on purpose: depends only on the standard library so it can be unit-tested and
reused without loading the ingestion or vector-store stack.
"""

from __future__ import annotations

import re
from typing import Dict, FrozenSet, Iterable, List, Optional, Pattern, Tuple

# The public UpToSkills contact addresses that may legitimately appear in answers.
OFFICIAL_PUBLIC_EMAILS: FrozenSet[str] = frozenset({"info@uptoskills.com", "partner-desk@uptoskills.com"})

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
_BEARER = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{12,}", re.IGNORECASE)
_API_KEY = re.compile(
    r"\b(?:sk|pk|rk|ghp|gho|xox[abps]|AIza)[-_A-Za-z0-9]{16,}\b|\b(?:api|secret|access)[-_]?key\s*[:=]\s*\S{8,}",
    re.IGNORECASE,
)
_CREDENTIAL = re.compile(
    r"\b(?:password|passwd|passcode|otp|pin|cvv|auth[_\s-]*token|access[_\s-]*token|refresh[_\s-]*token)"
    r"\s*(?:is|=|:)\s*\S{3,}",
    re.IGNORECASE,
)
_BANK_ACCOUNT = re.compile(
    r"\b(?:account\s+(?:number|no\.?)|bank\s+account(?:\s+number)?|iban|routing\s+number)\s*(?:is|[:=#])\s*[A-Za-z0-9][A-Za-z0-9-]{5,24}\b",
    re.IGNORECASE,
)
_IFSC = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
_CARD = re.compile(r"(?<!\d)(?:\d{4}[-\s]?){3}\d{1,4}(?!\d)")
_AADHAAR = re.compile(r"(?<!\d)\d{4}\s\d{4}\s\d{4}(?!\d)")
_PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_PHONE = re.compile(r"(?<![\d-])(?:\+?91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?![\d-])|\+\d{1,3}[\s-]?\d{8,12}(?!\d)")
_IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
_INTERN_CODE = re.compile(
    r"\b(?:INT|INTERN|UPS[-_]?INT|UPT[-_]?INT|EMP|STU)[-_]?(?:20\d{2}[-_]?)?\d{3,8}[A-Z0-9-]*\b"
)

SECRET_KINDS: FrozenSet[str] = frozenset({"jwt_or_token", "api_key", "credential", "bank_account", "card_number"})


def _luhn_ok(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


# (kind, regex, replacement). Order matters: structured secrets first, bare numbers last.
_RULES: Tuple[Tuple[str, Pattern[str], str], ...] = (
    ("jwt_or_token", _JWT, "[token removed]"),
    ("jwt_or_token", _BEARER, "[token removed]"),
    ("api_key", _API_KEY, "[secret removed]"),
    ("credential", _CREDENTIAL, "[credential removed]"),
    ("bank_account", _BANK_ACCOUNT, "[account data removed]"),
    ("bank_account", _IFSC, "[account data removed]"),
    ("card_number", _CARD, "[card removed]"),
    ("government_id", _AADHAAR, "[id removed]"),
    ("government_id", _PAN, "[id removed]"),
    ("intern_code", _INTERN_CODE, "[intern code removed]"),
    ("email", _EMAIL, "[email removed]"),
    ("phone", _PHONE, "[phone removed]"),
    ("ip_address", _IPV4, "[ip removed]"),
)


def _is_allowed_email(match_text: str) -> bool:
    return match_text.strip().lower() in OFFICIAL_PUBLIC_EMAILS


def find_pii(text: str) -> List[str]:
    """Return the sorted, de-duplicated kinds of sensitive data found in `text`."""
    _, kinds = redact_pii(text or "")
    return sorted(set(kinds))


def redact_pii(
    text: str,
    *,
    keep: Optional[Iterable[str]] = None,
) -> Tuple[str, List[str]]:
    """
    Replace sensitive data with placeholders.

    `keep` lists kinds to leave untouched (e.g. {"email", "phone"} for HR ticket summaries).
    Official public UpToSkills emails are never redacted. Returns (clean_text, kinds_found).
    """
    if not text:
        return text or "", []
    keep_set = {k.lower() for k in (keep or [])}
    found: List[str] = []
    out = text

    for kind, rx, repl in _RULES:
        if kind in keep_set:
            continue

        def _sub(m: "re.Match[str]", _kind: str = kind, _repl: str = repl) -> str:
            raw = m.group(0)
            if _kind == "email" and _is_allowed_email(raw):
                return raw
            if _kind == "card_number" and not _luhn_ok(raw):
                return raw
            found.append(_kind)
            return _repl

        out = rx.sub(_sub, out)
    return out, found


def normalize_for_matching(text: str) -> str:
    """Lowercase, NFKC-normalise, drop zero-width/control chars and collapse whitespace."""
    import unicodedata

    t = unicodedata.normalize("NFKC", text or "")
    t = "".join(ch for ch in t if ch.isprintable() or ch in "\n\t ")
    t = re.sub(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]", "", t)
    return re.sub(r"\s+", " ", t).strip().lower()


def kinds_summary(kinds: Iterable[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for k in kinds:
        out[k] = out.get(k, 0) + 1
    return out
