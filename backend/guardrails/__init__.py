"""Phase 12: Guardrails, Safety & Fallback Mechanism (see README.md in this folder)."""

from backend.guardrails.config import GuardrailConfig
from backend.guardrails.escalation import EscalationService, EscalationStore
from backend.guardrails.input_guard import InputGuard
from backend.guardrails.models import EscalationCreate, GuardrailDecision, TicketUpdate
from backend.guardrails.output_guard import OutputGuard

__all__ = [
    "EscalationCreate",
    "EscalationService",
    "EscalationStore",
    "GuardrailConfig",
    "GuardrailDecision",
    "GuardedRAGOrchestrator",
    "InputGuard",
    "OutputGuard",
    "TicketUpdate",
]


def __getattr__(name: str):  # lazy: avoids loading the whole RAG stack on `import backend.guardrails`
    if name == "GuardedRAGOrchestrator":
        from backend.guardrails.guarded_orchestrator import GuardedRAGOrchestrator

        return GuardedRAGOrchestrator
    raise AttributeError(name)
