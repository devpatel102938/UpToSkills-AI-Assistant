"""Builders for guardrail-generated `AnswerGenerationResult` objects (refusals, escalations, failures)."""

from __future__ import annotations

from typing import Any, Dict, Optional

from backend.generation.models import (
    AnswerGenerationResult,
    EscalationRecommendation,
    EvidenceAssessment,
    GenerationErrorDetail,
)
from backend.guardrails.models import GuardrailDecision
from backend.query.models import ClarificationState


def _assessment(groundedness: str, *, insufficient: bool = False) -> EvidenceAssessment:
    return EvidenceAssessment(groundedness_status=groundedness, insufficient_evidence=insufficient)  # type: ignore[arg-type]


def from_decision(query: str, decision: GuardrailDecision) -> AnswerGenerationResult:
    """Result returned when the input guard stops the request before retrieval/LLM."""
    escalate = decision.action == "escalate"
    return AnswerGenerationResult(
        query=query,
        normalized_query=decision.sanitized_query,
        answer=decision.user_message,
        response_status="escalation_recommended" if escalate else "refused_by_policy",
        grounded=True,  # no factual claims are made, so nothing is ungrounded
        evidence_assessment=_assessment("out_of_domain" if not escalate else "insufficient", insufficient=escalate),
        escalation=EscalationRecommendation(
            recommended=escalate,
            reason=decision.escalation.category if decision.escalation else None,
            suggested_channel="hr_escalation" if escalate else None,
        ),
        limitations=[],
        original_query=query,
        effective_query=decision.sanitized_query,
        clarification_state=ClarificationState(pending=False),
        success=True,
        guardrail=decision.to_public_dict(),
    )


def failure(
    query: str,
    *,
    message: str,
    code: str,
    category: str,
    stage: str = "orchestration",
    extra_guardrail: Optional[Dict[str, Any]] = None,
) -> AnswerGenerationResult:
    """Safe 'no guess' result for timeouts and unexpected internal errors (no stack traces, no provider text)."""
    guard = {"action": "allow", "category": "ok", "fallback": code}
    if extra_guardrail:
        guard.update(extra_guardrail)
    return AnswerGenerationResult(
        query=query,
        answer=message,
        response_status="generation_failed",
        grounded=False,
        evidence_assessment=_assessment("unverified_due_to_failure", insufficient=True),
        escalation=EscalationRecommendation(recommended=True, reason=code, suggested_channel="uptoskills_support"),
        limitations=["No answer was produced; nothing was guessed."],
        degraded_mode=True,
        errors=[GenerationErrorDetail(code=code, stage=stage, category=category, message=message)],  # type: ignore[arg-type]
        success=False,
        guardrail=guard,
    )
