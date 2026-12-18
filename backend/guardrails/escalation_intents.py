"""Rule-based detection of 'a human should handle this' intents (HR escalation triggers)."""

from __future__ import annotations

import re
from typing import List, Optional, Pattern, Tuple

from backend.guardrails.models import PRIORITY_BY_CATEGORY, EscalationIntent

# (category, rule_id, regex) evaluated in order; first match wins, so most severe come first.
_RULES: List[Tuple[str, str, Pattern[str]]] = [
    (
        "wellbeing_or_safety",
        "wellbeing.self_harm",
        re.compile(
            r"\b(?:kill(?:ing)?\s+myself|end(?:ing)?\s+my\s+life|want\s+to\s+die|suicid\w*|self[\s-]?harm|"
            r"hurt(?:ing)?\s+myself|no\s+reason\s+to\s+live)\b"
        ),
    ),
    (
        "harassment_or_safety",
        "safety.harassment",
        re.compile(
            r"\b(?:harass\w*|bully\w*|bullied|discriminat\w*|stalk\w*|sexual(?:ly)?\s+(?:harass|abus|assault)\w*|"
            r"abus(?:e|ed|ive)\b|threat(?:en|ened|ening)\w*|blackmail\w*|unsafe\s+(?:at|in|with)\b|"
            r"inappropriate\s+(?:behaviou?r|messages?|comments?|touch\w*))"
        ),
    ),
    (
        "account_or_data_request",
        "data.account_or_data_request",
        re.compile(
            r"\b(?:delete|remove|erase|deactivate|close)\s+(?:my\s+)?(?:account|profile|personal\s+data|data)\b|"
            r"\b(?:data\s+(?:deletion|erasure|removal)|right\s+to\s+be\s+forgotten|gdpr)\b"
        ),
    ),
    (
        "payment_issue",
        "payment.not_received_or_double",
        re.compile(
            r"\b(?:stipend|payment|refund|salary|fees?|amount|money)\b[^.?!]{0,40}\b(?:not|hasn'?t|haven'?t|wasn'?t|isn'?t|never|still\s+not)\b"
            r"[^.?!]{0,20}\b(?:received|credited|paid|processed|refunded|came|arrived)\b|"
            r"\b(?:charged|debited|deducted)\s+(?:me\s+)?(?:twice|two\s+times|double|extra|wrongly|incorrectly)\b|"
            r"\bdouble\s+(?:charge|charged|payment|debit)\b|\bwrong(?:ly)?\s+(?:charged|deducted)\b"
        ),
    ),
    (
        "certificate_or_document_issue",
        "document.not_issued",
        re.compile(
            r"\b(?:certificate|offer\s+letter|completion\s+letter|experience\s+letter|lor|document)s?\b[^.?!]{0,40}"
            r"\b(?:not|hasn'?t|haven'?t|wasn'?t|isn'?t|never|still\s+not)\b[^.?!]{0,20}"
            r"\b(?:received|issued|generated|sent|delivered|available|showing|updated)\b"
        ),
    ),
    (
        "complaint",
        "complaint.explicit",
        re.compile(
            r"\b(?:complain\w*|grievance|file\s+a\s+(?:complaint|report)|report\s+(?:my|a|the)\s+(?:mentor|team\s*lead|manager|hr|supervisor)|"
            r"(?:mentor|team\s*lead|manager|supervisor)\s+(?:is|was|has\s+been)\s+(?:rude|unfair|abusive|ignoring|biased)|"
            r"treated\s+unfairly|not\s+satisfied\s+with)\b"
        ),
    ),
    (
        "human_request",
        "human.explicit",
        re.compile(
            r"\b(?:talk|speak|chat|connect|escalate|transfer|forward|contact|reach)\b[^.?!]{0,25}"
            r"\b(?:human|real\s+person|a\s+person|someone|hr|h\.r\.|human\s+resources|support\s+team|support\s+agent|agent|representative|your\s+team|manager)\b|"
            r"\b(?:i\s+(?:want|need)|let\s+me\s+(?:talk|speak))\b[^.?!]{0,20}\b(?:human|hr|real\s+person|agent)\b|"
            r"\bescalate\s+(?:this|my|the)\b"
        ),
    ),
]


def detect_escalation_intent(normalized_text: str) -> Optional[EscalationIntent]:
    """Return the first matching escalation intent for already-normalised (lowercase) text."""
    if not normalized_text:
        return None
    for category, rule_id, rx in _RULES:
        if rx.search(normalized_text):
            return EscalationIntent(
                category=category,  # type: ignore[arg-type]
                priority=PRIORITY_BY_CATEGORY[category],  # type: ignore[arg-type]
                rule_id=rule_id,
            )
    return None
