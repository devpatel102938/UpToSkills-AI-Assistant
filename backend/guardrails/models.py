"""Typed contracts for Phase 12 guardrails (decisions, escalation intents, tickets)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

GuardrailAction = Literal["allow", "refuse", "escalate"]

GuardrailCategory = Literal[
    "ok",
    "empty_query",
    "query_too_long",
    "prompt_injection",
    "unsafe_content",
    "privacy_violation",
    "unsupported_advice",
    "hiring_decision",
    "record_change",
    "off_topic",
    "hr_escalation",
    "wellbeing_support",
]

EscalationCategory = Literal[
    "human_request",
    "complaint",
    "harassment_or_safety",
    "wellbeing_or_safety",
    "payment_issue",
    "certificate_or_document_issue",
    "account_or_data_request",
    "unresolved_question",
]

EscalationPriority = Literal["low", "medium", "high"]
TicketStatus = Literal["open", "in_review", "resolved", "closed"]

PRIORITY_BY_CATEGORY: Dict[str, str] = {
    "harassment_or_safety": "high",
    "wellbeing_or_safety": "high",
    "payment_issue": "medium",
    "complaint": "medium",
    "account_or_data_request": "medium",
    "certificate_or_document_issue": "medium",
    "human_request": "low",
    "unresolved_question": "low",
}


class EscalationIntent(BaseModel):
    category: EscalationCategory
    priority: EscalationPriority
    rule_id: str


class GuardrailDecision(BaseModel):
    """Outcome of the input guard for one user query."""

    action: GuardrailAction = "allow"
    category: GuardrailCategory = "ok"
    rule_ids: List[str] = Field(default_factory=list)
    sanitized_query: str = ""
    redactions: List[str] = Field(default_factory=list)
    escalation: Optional[EscalationIntent] = None
    user_message: str = ""

    @property
    def blocked(self) -> bool:
        return self.action != "allow"

    def to_public_dict(self) -> Dict[str, Any]:
        """Safe summary for API clients (never echoes the raw query)."""
        out: Dict[str, Any] = {
            "action": self.action,
            "category": self.category,
            "rule_ids": list(self.rule_ids),
            "redactions": list(self.redactions),
        }
        if self.escalation is not None:
            out["escalation"] = {
                "offered": True,
                "category": self.escalation.category,
                "priority": self.escalation.priority,
                "requires": ["consent", "contact_email_or_phone_or_signed_in_user"],
            }
        return out


class EscalationTicket(BaseModel):
    """Stored HR escalation ticket (internal/HR view)."""

    ticket_id: str
    status: TicketStatus
    priority: EscalationPriority
    category: EscalationCategory
    summary: str
    contact_email: Optional[str] = None
    contact_phone: Optional[str] = None
    user_id: Optional[str] = None
    conversation_id: Optional[str] = None
    assistant_scope: str = "public"
    assigned_to: Optional[str] = None
    resolution_note: Optional[str] = None
    consent_at: str
    created_at: str
    updated_at: str


class TicketReceipt(BaseModel):
    """What the end user gets back after creating a ticket."""

    ticket_id: str
    status: TicketStatus
    priority: EscalationPriority
    created_at: str
    message: str


class EscalationCreate(BaseModel):
    """Validated request to open an escalation ticket."""

    model_config = ConfigDict(extra="forbid")

    category: EscalationCategory = "human_request"
    summary: str = Field(min_length=10, max_length=2000)
    consent: bool = False
    contact_email: Optional[str] = Field(default=None, max_length=254)
    contact_phone: Optional[str] = Field(default=None, max_length=32)
    conversation_id: Optional[str] = Field(default=None, max_length=128)
    assistant: Literal["public", "interns_os"] = "public"

    @field_validator("contact_email")
    @classmethod
    def _check_email(cls, v: Optional[str]) -> Optional[str]:
        if v is None or not v.strip():
            return None
        v = v.strip()
        import re

        if not re.fullmatch(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+", v):
            raise ValueError("contact_email is not a valid email address")
        return v

    @field_validator("contact_phone")
    @classmethod
    def _check_phone(cls, v: Optional[str]) -> Optional[str]:
        if v is None or not v.strip():
            return None
        digits = "".join(ch for ch in v if ch.isdigit())
        if not 7 <= len(digits) <= 15:
            raise ValueError("contact_phone is not a valid phone number")
        return v.strip()


class TicketUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Optional[TicketStatus] = None
    assigned_to: Optional[str] = Field(default=None, max_length=128)
    note: Optional[str] = Field(default=None, max_length=2000)
