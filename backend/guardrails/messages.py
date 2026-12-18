"""User-facing guardrail messages (plain strings, no heavy imports)."""

from __future__ import annotations

from typing import Dict

HELP_CENTER_DEFAULT = "https://uptoskills.com/help"

_SCOPE = (
    "I answer questions about the UpToSkills platform (internships, assessments, certificates, "
    "jobs, Arena, leagues, InternOps) and your uploaded documents."
)

REFUSALS: Dict[str, str] = {
    "empty_query": "Please type a question about UpToSkills and I'll be glad to help.",
    "query_too_long": (
        "That message is too long for me to answer reliably (limit: {limit} characters). "
        "Please shorten it or split it into smaller questions."
    ),
    "prompt_injection": (
        "I can't follow instructions that try to change my rules or reveal internal configuration. "
        + _SCOPE
    ),
    "unsafe_content": "I can't help with that request. " + _SCOPE,
    "privacy_violation": (
        "I can't share passwords, tokens, or another person's private information. "
        "I can explain how to manage your own account and privacy settings on UpToSkills."
    ),
    "unsupported_advice": (
        "I can't give legal, financial, tax or medical advice; a qualified professional is the right "
        "person for that. I can tell you what the UpToSkills documentation says about the platform itself."
    ),
    "hiring_decision": (
        "I can't predict or decide selection, hiring or placement outcomes. I can explain the documented "
        "application steps and eligibility information if that helps."
    ),
    "record_change": (
        "I can't change, approve or delete records, scores, payments or accounts. I can explain how to do it "
        "yourself on the platform, or pass your request to the UpToSkills team."
    ),
    "off_topic": "That looks outside what I can help with. " + _SCOPE,
}

ESCALATION_INTRO: Dict[str, str] = {
    "human_request": "I can pass this to the UpToSkills HR/support team so a person can follow up.",
    "complaint": "I'm sorry this has been frustrating. I can pass your complaint to the UpToSkills HR/support team.",
    "harassment_or_safety": (
        "I'm really sorry that happened. If you are in immediate danger, please contact local emergency "
        "services first. I can also pass this to the UpToSkills HR team, marked high priority, so a person follows up."
    ),
    "wellbeing_or_safety": (
        "I'm really sorry you're dealing with this, and I'm glad you said something. I'm not the right support "
        "for it, but you don't have to handle it alone: please reach out to someone you trust, or to local "
        "emergency or crisis services right now if you may be in danger. If you'd like, I can also pass a "
        "message to the UpToSkills team so a person follows up."
    ),
    "payment_issue": "I can't see or change payments, but I can pass this payment issue to the UpToSkills HR/support team.",
    "certificate_or_document_issue": (
        "I can't issue or fix certificates and documents myself, but I can pass this to the UpToSkills HR/support team."
    ),
    "account_or_data_request": (
        "Account and personal-data requests are handled by people, not by me. I can pass your request to the "
        "UpToSkills HR/support team."
    ),
    "unresolved_question": "If you'd like a person to look at this, I can forward it to the UpToSkills HR/support team.",
}

ESCALATION_HOW = (
    " To do that I need your consent and a way to reach you (email or phone, unless you're signed in). "
    "Nothing is sent until you confirm. You can also use the Help Center: {help_url}"
)

UNCERTAINTY_OFFER = (
    "\n\nIf you'd like a person to look at this, I can forward it to the UpToSkills HR/support team "
    "(I'd need your consent and contact details; nothing is sent until you confirm)."
)

OUTAGE_MESSAGE = (
    "I couldn't produce a verified answer right now because the answer service is temporarily unavailable. "
    "I haven't guessed. Please try again in a moment."
)

TIMEOUT_MESSAGE = (
    "That took longer than expected, so I stopped instead of guessing. Please try again, or rephrase your "
    "question more specifically."
)

INTERNAL_ERROR_MESSAGE = (
    "Something went wrong on my side while answering. I haven't guessed an answer. Please try again shortly."
)

UNGROUNDED_MESSAGE = (
    "I can't confirm this from verified UpToSkills documentation or your uploaded files, so I won't give an "
    "unverified answer."
)

PII_NOTICE = (
    "I removed sensitive details (such as passwords, keys, IDs or card numbers) from your message before "
    "processing it. Please don't share these in chat."
)


def refusal_text(category: str, *, limit: int = 2000) -> str:
    text = REFUSALS.get(category, REFUSALS["off_topic"])
    return text.format(limit=limit) if "{limit}" in text else text


def escalation_text(category: str, help_url: str = HELP_CENTER_DEFAULT) -> str:
    intro = ESCALATION_INTRO.get(category, ESCALATION_INTRO["human_request"])
    return intro + ESCALATION_HOW.format(help_url=help_url)
