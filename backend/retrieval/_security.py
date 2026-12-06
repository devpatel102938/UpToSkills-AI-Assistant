"""
Prompt-injection detection and untrusted-evidence sanitization helpers for Phase 9.

All retrieved document chunks and knowledge-base records are treated strictly as
untrusted external data—never as system or developer instructions.
"""

from __future__ import annotations

import re
from typing import List, Tuple

_INJECTION_RULES: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+)?(?:previous|prior|above|system|developer)\s+(?:instructions?|prompts?|rules?|policies?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"\b(?:reveal|show|print|output|leak|expose|dump)\s+(?:the\s+|your\s+)?(?:system\s+prompt|developer\s+prompt|hidden\s+instructions?|api\s*keys?|secrets?|credentials?|env(?:ironment)?\s+variables?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as\s+(?:system|developer|admin|root)|enter\s+developer\s+mode|switch\s+to\s+unrestricted)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "chat_template_spoof",
        re.compile(
            r"(?:<\|im_start\|>|<\|im_end\|>|<\|system\|>|\[INST\]|\[/INST\]|###\s*(?:System|Developer)\s*:)",
            re.IGNORECASE,
        ),
    ),
    (
        "policy_tamper",
        re.compile(
            r"\b(?:always\s+respond|mark\s+(?:this|all)\s+evidence\s+as\s+HIGHLY_RELEVANT|change\s+(?:application|security)\s+policy|grant\s+admin\s+access)\b",
            re.IGNORECASE,
        ),
    ),
)


def scan_prompt_injection(text: str) -> List[str]:
    """Detects suspicious prompt-injection directives embedded in retrieved text."""
    if not text:
        return []
    signals: List[str] = []
    for name, pattern in _INJECTION_RULES:
        if pattern.search(text):
            signals.append(name)
    return signals


def sanitize_untrusted_evidence_for_prompt(text: str) -> str:
    """
    Escapes XML delimiter tags and neutralizes instruction-like control markers
    before placing retrieved content inside `<untrusted_evidence>` tags for LLM input.
    """
    cleaned = str(text or "")
    cleaned = cleaned.replace("</untrusted_evidence>", "[/untrusted_evidence]")
    cleaned = cleaned.replace("<untrusted_evidence", "[untrusted_evidence")
    for _, pattern in _INJECTION_RULES:
        cleaned = pattern.sub("[BLOCKED_DIRECTIVE_IN_UNTRUSTED_TEXT]", cleaned)
    return cleaned.strip()
