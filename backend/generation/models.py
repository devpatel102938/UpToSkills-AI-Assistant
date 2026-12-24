"""
Typed Pydantic data contracts for Phase 10: Grounded Answer Generation & Response Orchestration.

Preserves compatibility with Phase 7 (`QueryAnalysisResult`), Phase 8 (`RetrievalResult`),
and Phase 9 (`EvidenceEvaluationResult`, `ContextBundle`, `RoutingMetadata`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from backend.llm.models import RoutingMetadata
from backend.query.models import ClarificationState
from backend.retrieval.models import SourceType

ResponseStatus = Literal[
    "answered",
    "answered_with_limitations",
    "contradictory_evidence",
    "clarification_required",
    "insufficient_evidence",
    "out_of_domain",
    "generation_failed",
    "refused_by_policy",
    "escalation_recommended",
]

GroundednessStatus = Literal[
    "grounded",
    "partially_grounded",
    "conflicting",
    "insufficient",
    "clarification_needed",
    "out_of_domain",
    "unverified_due_to_failure",
]


class _SourceReferenceBase(BaseModel):
    """Shared provenance contract across verified answer citations and retrieved source references."""

    citation_id: str
    evidence_id: str
    source_type: SourceType
    collection: str
    source_id: str
    document_id: Optional[str] = None
    chunk_id: str
    record_id: Optional[str] = None
    title: str = ""
    filename: str = ""
    page_number: Optional[int] = None
    section: str = ""
    source_url: Optional[str] = None
    verification_level: Optional[str] = None
    route_only: bool = False
    interactions_pending: bool = False
    limitations: List[str] = Field(default_factory=list)
    hostname: Optional[str] = None
    published_at: Optional[str] = None
    retrieved_at: Optional[str] = None
    cache_hit: Optional[bool] = None
    freshness_status: Optional[str] = None
    freshness_score: Optional[float] = None
    authority_tier: Optional[str] = None
    validation_status: Optional[str] = None
    supporting_sources: List[str] = Field(default_factory=list)
    supporting_evidence_refs: List[str] = Field(default_factory=list)


class ValidatedCitation(_SourceReferenceBase):
    """Citation verified strictly against Phase 9 `CitationReference` and supporting a generated answer."""


class RetrievedSourceReference(_SourceReferenceBase):
    """
    Retrieved and evaluated source preserved from Phase 9 `ContextBundle`, kept
    distinct from `ValidatedCitation` so failure fallbacks never pose as answer citations.
    """

    relevance_label: Optional[str] = None
    relevance_score: Optional[float] = None
    original_similarity: Optional[float] = None


class EvidenceAssessment(BaseModel):
    """
    Structured groundedness summary derived strictly from Phase 7-9 signals.

    Note: `phase7_routing_score` (if present) is the Phase 7 heuristic routing score,
    NOT a calibrated probability or hallucinated confidence value.
    """

    groundedness_status: GroundednessStatus
    evidence_count: int = 0
    source_distribution: Dict[str, int] = Field(default_factory=dict)
    quality_summary: Dict[str, int] = Field(default_factory=dict)
    phase7_routing_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Heuristic Phase 7 routing score when available; not a calibrated probability.",
    )
    route_only_present: bool = False
    interactions_pending_present: bool = False
    contradiction_present: bool = False
    insufficient_evidence: bool = False
    note: str = (
        "Assessment derived strictly from Phase 7-9 contracts; not a calibrated probability."
    )


class EscalationRecommendation(BaseModel):
    """Actionable escalation hint when evidence is conflicting, unverified, or degraded."""

    recommended: bool = False
    reason: Optional[str] = None
    suggested_channel: Optional[str] = None


class GenerationErrorDetail(BaseModel):
    """Sanitized diagnostic error recorded during Phase 10 prompting, generation, or validation."""

    code: str
    stage: Literal[
        "validation",
        "prompt_builder",
        "llm_generation",
        "citation_validation",
        "response_validation",
        "orchestration",
    ]
    category: Optional[str] = None
    message: str


class AnswerGenerationResult(BaseModel):
    """Final structured Phase 10 output produced for callers and downstream UI/API endpoints."""

    query: str
    normalized_query: str = ""
    answer: str
    response_status: ResponseStatus
    grounded: bool = False
    citations: List[ValidatedCitation] = Field(default_factory=list)
    retrieved_sources: List[RetrievedSourceReference] = Field(default_factory=list)
    rejected_citation_ids: List[str] = Field(default_factory=list)
    source_metadata: List[Dict[str, Any]] = Field(default_factory=list)
    evidence_assessment: EvidenceAssessment
    needs_clarification: bool = False
    clarification_reason: Optional[str] = None
    clarification_questions: List[str] = Field(default_factory=list)
    original_query: str = ""
    effective_query: str = ""
    resolved_from_context: bool = False
    clarification_state: Optional[ClarificationState] = None
    contradictions: List[Dict[str, Any]] = Field(default_factory=list)
    escalation: EscalationRecommendation = Field(default_factory=EscalationRecommendation)
    provider_metadata: Optional[RoutingMetadata] = None
    generation_provider: Optional[str] = None
    generation_model: Optional[str] = None
    limitations: List[str] = Field(default_factory=list)
    injection_warnings: List[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    stage_latencies_ms: Dict[str, float] = Field(default_factory=dict)
    token_estimate: int = 0
    token_usage: Dict[str, int] = Field(default_factory=dict)
    degraded_mode: bool = False
    errors: List[GenerationErrorDetail] = Field(default_factory=list)
    success: bool = True
    guardrail: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serializes the Phase 10 answer response into a JSON-compatible dictionary."""
        return self.model_dump()
