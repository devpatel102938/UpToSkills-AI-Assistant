"""
Phase 10 Package: Grounded Answer Generation & Response Orchestration (`backend/generation`).
"""

from backend.generation.generator import AnswerGenerator
from backend.generation.models import (
    AnswerGenerationResult,
    EscalationRecommendation,
    EvidenceAssessment,
    GenerationErrorDetail,
    GroundednessStatus,
    ResponseStatus,
    RetrievedSourceReference,
    ValidatedCitation,
)
from backend.generation.orchestrator import RAGPipelineOrchestrator, generate_answer
from backend.generation.prompt_manager import BuiltPrompt, PromptManager
from backend.generation.validator import ResponseValidator

__all__ = [
    "AnswerGenerationResult",
    "AnswerGenerator",
    "BuiltPrompt",
    "EscalationRecommendation",
    "EvidenceAssessment",
    "GenerationErrorDetail",
    "GroundednessStatus",
    "PromptManager",
    "RAGPipelineOrchestrator",
    "ResponseStatus",
    "ResponseValidator",
    "RetrievedSourceReference",
    "ValidatedCitation",
    "generate_answer",
]
