"""
Typed data contracts for Phase 12: Guardrails, Safety & Fallback Mechanism.

Standalone: takes plain inputs only (no ChromaDB, embeddings, or LLM imports).
"""

from typing import Any, Dict, Literal

from pydantic import BaseModel, Field

GuardAction = Literal[
    "allow",
    "reject_out_of_scope",
    "reject_privacy",
    "reject_unsafe",
    "fallback_uncertain",
    "escalate_hr",
]


class GuardrailDecision(BaseModel):
    """Result returned by every guardrail check."""

    allowed: bool = Field(description="True if the assistant may answer normally.")
    action: GuardAction = "allow"
    reason: str = ""
    message: str = Field(default="", description="User-facing text when allowed is False.")
    signals: Dict[str, Any] = Field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()
