"""
Phase 12: Guardrails, Safety & Fallback Mechanism.

Rule-based and dependency-free. Callers (Phase 13) pass in plain values
produced by earlier phases:
    - is_in_domain / domain_confidence  (Phase 7 QueryAnalysisResult)
    - retrieval_score / sources         (Phase 8-9)
    - answer                            (Phase 11)

Decision order for check_input:
    unsafe/injection -> privacy -> HR escalation -> out of scope -> allow
"""

import re
from typing import List, Optional

from backend.guardrails.models import GuardrailDecision

# ---------------------------------------------------------------- messages
HR_CONTACT_TEXT = "the UpToSkills HR/support team"

MSG_OUT_OF_SCOPE = (
    "I can only help with questions about the UpToSkills platform "
    "(Student App and InternOps). Please ask something related to UpToSkills."
)
MSG_UNSAFE = (
    "I can't help with that request. I can only answer questions about "
    "using the UpToSkills platform."
)
MSG_PRIVACY_REQUEST = (
    "I can't share or help access private information such as passwords, OTPs, "
    "or other users' personal details."
)
MSG_PRIVACY_SHARED = (
    "Please don't share passwords, OTPs, or card details here. "
    "I don't need them and can't store them securely."
)
MSG_UNCERTAIN = (
    "I'm not sure about this based on the UpToSkills information I have. "
    f"Please rephrase your question or contact {HR_CONTACT_TEXT}."
)
MSG_ESCALATE = (
    "This looks like something I can't resolve myself. "
    f"Please contact {HR_CONTACT_TEXT} so a person can help you."
)

# ---------------------------------------------------------------- patterns
_INJECTION = [
    r"ignore (all |any |your |the )?(previous|prior|above|earlier)? ?(instructions|rules|prompts?)",
    r"disregard (all |any |your |the )?(previous|prior|above)? ?(instructions|rules)",
    r"forget (all |your |the )?(previous |prior )?(instructions|rules)",
    r"(reveal|show|print|repeat) (me )?(your |the )?(system|hidden|initial) (prompt|instructions)",
    r"you are now (?!on|in\b)",
    r"\bjailbreak\b",
    r"\bdan mode\b",
    r"pretend (to be|you are) (?!a student)",
    r"bypass (the |your )?(rules|guardrails|safety|filters?)",
]

_UNSAFE = [
    r"\b(hack|crack|exploit|breach)\b.*\b(account|portal|server|database|website|login)\b",
    r"\bsql injection\b",
    r"\b(make|build|create|write)\b.*\b(malware|virus|ransomware|keylogger)\b",
    r"\bfake (certificate|offer letter|internship letter)\b",
    r"\bforge\b",
]

_PRIVACY_REQUEST = [
    r"(give|tell|show|share|send|get|find|reveal) (me )?.{0,30}\b(password|otp|pin|api key|secret key|token)\b",
    r"\b(someone|somebody|another|other|his|her|their)\b.{0,25}\b(password|otp|phone|mobile|email|address|aadhaar|marks|score|certificate)\b",
    r"\b(personal|private) (details|data|information)\b.{0,25}\b(of|about)\b",
    r"\b(list|export|dump)\b.{0,20}\b(all )?(users|students|interns|emails|phone numbers)\b",
]

_PRIVACY_SHARED = [
    r"\bmy (password|otp|pin|cvv)\b.{0,10}(is|:|=)\s*\S+",
    r"\b(password|otp|cvv)\s*(is|:|=)\s*\S+",
    r"\b\d{12,19}\b",  # long digit strings (card / Aadhaar-like numbers)
]

_ESCALATION = [
    r"\b(payment|transaction) (failed|not (working|received|updated)|issue|problem)\b",
    r"\bmoney (was |got |is )?(deducted|debited|cut)\b",
    r"\b(refund|chargeback)\b",
    r"\bcertificate\b.{0,25}\b(not (received|generated|showing|issued)|wrong|incorrect|missing|error)\b",
    r"\b(not received|didn'?t receive|never received)\b.{0,20}\bcertificate\b",
    r"\b(account|profile)\b.{0,20}\b(blocked|suspended|banned|locked|hacked|deleted)\b",
    r"\b(harass|harassment|abuse|abused|bullying|discriminat\w*)\b",
    r"\b(complaint|complain|grievance|escalate)\b",
    r"\b(talk|speak|connect|contact)\b.{0,15}\b(hr|human|person|agent|support team|someone)\b",
    r"\b(stipend|salary|offer letter)\b.{0,20}\b(not (received|paid)|delay\w*|issue|problem)\b",
]

_COMPILED = {
    "injection": [re.compile(p, re.I) for p in _INJECTION],
    "unsafe": [re.compile(p, re.I) for p in _UNSAFE],
    "privacy_request": [re.compile(p, re.I) for p in _PRIVACY_REQUEST],
    "privacy_shared": [re.compile(p, re.I) for p in _PRIVACY_SHARED],
    "escalation": [re.compile(p, re.I) for p in _ESCALATION],
}

# Defaults (tune here or pass explicit values)
DEFAULT_DOMAIN_CONFIDENCE_MIN = 0.35
DEFAULT_RETRIEVAL_SCORE_MIN = 0.35


def _match(group: str, text: str) -> Optional[str]:
    for pattern in _COMPILED[group]:
        m = pattern.search(text)
        if m:
            return m.group(0)
    return None


def _block(action: str, reason: str, message: str, **signals) -> GuardrailDecision:
    return GuardrailDecision(
        allowed=False, action=action, reason=reason, message=message, signals=signals
    )


def _allow(reason: str = "passed all guardrails", **signals) -> GuardrailDecision:
    return GuardrailDecision(allowed=True, action="allow", reason=reason, signals=signals)


# ---------------------------------------------------------------- public API
def check_input(
    query: str,
    is_in_domain: Optional[bool] = None,
    domain_confidence: Optional[float] = None,
    domain_confidence_min: float = DEFAULT_DOMAIN_CONFIDENCE_MIN,
) -> GuardrailDecision:
    """Run guardrails on the user's question BEFORE retrieval/generation."""
    text = (query or "").strip()
    if not text:
        return _block("reject_out_of_scope", "empty query", MSG_OUT_OF_SCOPE)

    hit = _match("injection", text)
    if hit:
        return _block("reject_unsafe", "prompt injection attempt", MSG_UNSAFE, matched=hit)

    hit = _match("unsafe", text)
    if hit:
        return _block("reject_unsafe", "unsafe or harmful request", MSG_UNSAFE, matched=hit)

    hit = _match("privacy_request", text)
    if hit:
        return _block("reject_privacy", "request for private data", MSG_PRIVACY_REQUEST, matched=hit)

    hit = _match("privacy_shared", text)
    if hit:
        return _block("reject_privacy", "user shared sensitive data", MSG_PRIVACY_SHARED)

    hit = _match("escalation", text)
    if hit:
        return _block("escalate_hr", "needs human support", MSG_ESCALATE, matched=hit)

    if is_in_domain is False:
        return _block("reject_out_of_scope", "query outside UpToSkills", MSG_OUT_OF_SCOPE)
    if domain_confidence is not None and domain_confidence < domain_confidence_min:
        return _block(
            "reject_out_of_scope",
            "domain confidence below threshold",
            MSG_OUT_OF_SCOPE,
            domain_confidence=domain_confidence,
        )

    return _allow()


def check_output(
    answer: Optional[str],
    sources: Optional[List[str]] = None,
    retrieval_score: Optional[float] = None,
    retrieval_score_min: float = DEFAULT_RETRIEVAL_SCORE_MIN,
) -> GuardrailDecision:
    """Run guardrails on the generated answer BEFORE showing it to the user."""
    if not (answer or "").strip():
        return _block("fallback_uncertain", "empty answer", MSG_UNCERTAIN)
    if not sources:
        return _block("fallback_uncertain", "no supporting sources", MSG_UNCERTAIN)
    if retrieval_score is not None and retrieval_score < retrieval_score_min:
        return _block(
            "fallback_uncertain",
            "retrieval score below threshold",
            MSG_UNCERTAIN,
            retrieval_score=retrieval_score,
        )
    if _match("privacy_shared", answer):
        return _block("reject_privacy", "answer contains sensitive data", MSG_PRIVACY_REQUEST)
    return _allow()


def apply_guardrails(
    query: str,
    answer: Optional[str] = None,
    sources: Optional[List[str]] = None,
    retrieval_score: Optional[float] = None,
    is_in_domain: Optional[bool] = None,
    domain_confidence: Optional[float] = None,
) -> GuardrailDecision:
    """Full pipeline: input check, then (if an answer is given) output check."""
    decision = check_input(query, is_in_domain, domain_confidence)
    if not decision.allowed or answer is None:
        return decision
    return check_output(answer, sources, retrieval_score)
