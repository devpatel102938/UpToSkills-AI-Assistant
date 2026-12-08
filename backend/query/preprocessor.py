"""
Query preprocessing and normalization for Phase 7.

Preserves the exact original user query while producing a clean normalized string
and lowercase token view without stripping semantically important intent or
domain words.
"""

import re
import unicodedata
from typing import Any, List, Optional

from backend.query.models import PreprocessedQuery, QueryConfig

_WHITESPACE_RE = re.compile(r"\s+")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_MULTI_QUESTION_RE = re.compile(r"\?{2,}")
_MULTI_EXCLAIM_RE = re.compile(r"!{2,}")
_MULTI_COMMA_RE = re.compile(r",{2,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([?!.,;:])")
_ALNUM_RE = re.compile(r"[A-Za-z0-9]")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.?!])\s+")

_PHRASE_NORMALIZATIONS = (
    (re.compile(r"\bup\s+to\s+skills\b", re.IGNORECASE), "UpToSkills"),
    (re.compile(r"\bintern\s+ops\b", re.IGNORECASE), "InternOps"),
)

_TYPO_MAP = {
    "wat": "what",
    "wht": "what",
    "whr": "where",
    "hw": "how",
    "montly": "monthly",
    "mothly": "monthly",
    "monhtly": "monthly",
    "wekly": "weekly",
    "weekely": "weekly",
    "dailey": "daily",
    "dialy": "daily",
    "winer": "winner",
    "winers": "winners",
    "wining": "winning",
    "rewrd": "reward",
    "rewrds": "rewards",
    "reword": "reward",
    "rewords": "rewards",
    "priz": "prize",
    "prizs": "prizes",
    "intervew": "interview",
    "intervews": "interviews",
    "intreview": "interview",
    "intreviews": "interviews",
    "leauge": "league",
    "leauges": "leagues",
    "leage": "league",
    "leages": "leagues",
    "compitition": "competition",
    "compititions": "competitions",
    "competion": "competition",
    "competions": "competitions",
    "certificat": "certificate",
    "certificats": "certificates",
    "certficate": "certificate",
    "certficates": "certificates",
    "internshp": "internship",
    "internshps": "internships",
    "intership": "internship",
    "interships": "internships",
    "dashbord": "dashboard",
    "dashbaord": "dashboard",
    "attendence": "attendance",
    "attandance": "attendance",
    "reedem": "redeem",
    "redem": "redeem",
    "redemtion": "redemption",
    "reedemption": "redemption",
    "eligibilty": "eligibility",
    "eligiblity": "eligibility",
    "benifit": "benefit",
    "benifits": "benefits",
    "activty": "activity",
    "activties": "activities",
    "achievment": "achievement",
    "achievments": "achievements",
    "leaderbord": "leaderboard",
    "leadrboard": "leaderboard",
    "notifcation": "notification",
    "notifcations": "notifications",
}
_TYPO_WORD_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(_TYPO_MAP, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def _normalize_typos_and_informal(text: str) -> str:
    """Normalizes common typos and spacing variants while preserving casing where sensible."""
    out = text
    for rx, repl in _PHRASE_NORMALIZATIONS:
        out = rx.sub(repl, out)

    def _replace_word(match: "re.Match[str]") -> str:
        word = match.group(1)
        replacement = _TYPO_MAP[word.lower()]
        if word.isupper() and len(word) > 1:
            return replacement.upper()
        if word[:1].isupper():
            return replacement.capitalize()
        return replacement

    return _TYPO_WORD_RE.sub(_replace_word, out)


def _smart_truncate(cleaned: str, max_length: int) -> str:
    """
    Truncates overly long text to at most max_length characters while preserving
    both leading context and trailing question clauses on word boundaries.
    """
    if len(cleaned) <= max_length:
        return cleaned

    if max_length < 40:
        tail = cleaned[-max_length:]
        if " " in tail and not cleaned[-max_length - 1 : -max_length].isspace():
            tail = tail.split(" ", 1)[1]
        return tail.strip() or cleaned[:max_length].strip()

    ellipsis = " ... "
    budget = max_length - len(ellipsis)

    # Prefer keeping the complete final sentence/question if it fits cleanly in tail budget
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    tail_part = ""
    if len(sentences) >= 2 and 25 <= len(sentences[-1]) <= int(budget * 0.62):
        tail_part = sentences[-1]
        head_budget = budget - len(tail_part)
    else:
        head_budget = int(budget * 0.42)
        tail_budget = budget - head_budget
        raw_tail = cleaned[-tail_budget:]
        if " " in raw_tail and not cleaned[-tail_budget - 1 : -tail_budget].isspace():
            raw_tail = raw_tail.split(" ", 1)[1]
        tail_part = raw_tail.strip()
        head_budget = budget - len(tail_part)

    raw_head = cleaned[:head_budget]
    if " " in raw_head and len(cleaned) > head_budget and not cleaned[head_budget : head_budget + 1].isspace():
        raw_head = raw_head.rsplit(" ", 1)[0]
    head_part = raw_head.strip()

    if not head_part:
        return tail_part[:max_length].strip()
    if not tail_part:
        return head_part[:max_length].strip()

    combined = f"{head_part}{ellipsis}{tail_part}"
    if len(combined) > max_length:
        trim = len(combined) - max_length
        head_part = head_part[:-trim].rsplit(" ", 1)[0].strip() if len(head_part) > trim + 8 else ""
        combined = f"{head_part}{ellipsis}{tail_part}".strip() if head_part else tail_part[:max_length].strip()
    return combined


def preprocess_query(
    query: Any,
    config: Optional[QueryConfig] = None,
) -> PreprocessedQuery:
    """
    Normalizes an incoming user query without altering meaningful content.

    - Handles None, non-string, empty, whitespace-only, or punctuation-only inputs.
    - Preserves original_query verbatim when input is a string (coerced to "" for None).
    - Applies Unicode NFKC normalization, collapses repeated spaces/newlines,
      normalizes duplicated terminal punctuation, and extracts lowercase tokens.
    """
    cfg = config or QueryConfig()

    if query is None:
        return PreprocessedQuery(
            original_query="",
            normalized_query="",
            clean_lower="",
            tokens=[],
            is_valid=False,
            invalid_reason="Query cannot be empty.",
        )

    if not isinstance(query, str):
        return PreprocessedQuery(
            original_query=str(query),
            normalized_query="",
            clean_lower="",
            tokens=[],
            is_valid=False,
            invalid_reason="Query must be provided as text.",
        )

    original = query
    cleaned = unicodedata.normalize("NFKC", original)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    cleaned = _MULTI_QUESTION_RE.sub("?", cleaned)
    cleaned = _MULTI_EXCLAIM_RE.sub("!", cleaned)
    cleaned = _MULTI_COMMA_RE.sub(",", cleaned)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    # Strip dangling surrounding quotes/punctuation while keeping meaningful ? or ! at end
    cleaned = cleaned.strip("\"'` ")
    if cleaned:
        cleaned = _normalize_typos_and_informal(cleaned)

    if not cleaned or not _ALNUM_RE.search(cleaned):
        return PreprocessedQuery(
            original_query=original,
            normalized_query="",
            clean_lower="",
            tokens=[],
            is_valid=False,
            invalid_reason="Query is empty or contains no searchable words.",
        )

    was_truncated = False
    if len(cleaned) > cfg.max_length:
        cleaned = _smart_truncate(cleaned, cfg.max_length)
        was_truncated = True

    clean_lower = cleaned.lower()
    tokens: List[str] = _TOKEN_RE.findall(clean_lower)
    if not tokens:
        return PreprocessedQuery(
            original_query=original,
            normalized_query="",
            clean_lower="",
            tokens=[],
            is_valid=False,
            invalid_reason="Query contains no valid lexical tokens.",
        )

    return PreprocessedQuery(
        original_query=original,
        normalized_query=cleaned,
        clean_lower=clean_lower,
        tokens=tokens,
        is_valid=True,
        was_truncated=was_truncated,
    )
