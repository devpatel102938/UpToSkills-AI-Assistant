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
