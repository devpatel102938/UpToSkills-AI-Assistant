"""
Structured Pydantic contracts for Phase 9: Evidence Evaluation & Context Building.

Preserves complete provenance from Phase 8 `RetrievalResult`, supports JSON
serialization via `.to_dict()`, and explicitly tracks contradictions,
duplicates, prompt-injection flags, degradation, and insufficient evidence.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from backend.llm.models import RoutingMetadata
from backend.retrieval.models import RetrievalScope, SourceType

RelevanceLabel = Literal[
    "HIGHLY_RELEVANT",
    "RELEVANT",
    "PARTIALLY_RELEVANT",
    "IRRELEVANT",
    "DUPLICATE",
    "CONTRADICTORY",
    "INSUFFICIENT",
]


class EvaluatedEvidence(BaseModel):
    """Single Phase 8 chunk evaluated with provenance and conflict/duplicate metadata."""

    evidence_id: str
    source_type: SourceType
    collection: str
    document_id: Optional[str] = None
    chunk_id: str
    record_id: Optional[str] = None
    owner_user_id: Optional[str] = None
    session_id: Optional[str] = None
    page_number: Optional[int] = None
    filename: str = ""
    title: str = ""
    product_key: Optional[str] = None
    product_name: Optional[str] = None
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
    content: str

    # Preserved Phase 8 scoring & rank provenance (never cross-collection distance compared)
    original_similarity: float = Field(ge=0.0, le=1.0)
    original_distance: float
    original_rank: int = Field(ge=1)
    fusion_score: Optional[float] = None
    fusion_rank: Optional[int] = None

    # Phase 9 evaluation classifications
    relevance_label: RelevanceLabel
    relevance_score: float = Field(ge=0.0, le=1.0)
    explanation: str = ""
    supporting_evidence_refs: List[str] = Field(default_factory=list)
    contradiction_refs: List[str] = Field(default_factory=list)
    contradiction_reason: Optional[str] = None
    duplicate_of_id: Optional[str] = None

    # Security & raw provenance
    injection_detected: bool = False
    injection_signals: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class EvaluationErrorDetail(BaseModel):
    """Sanitized diagnostic entry recorded during Phase 9 evaluation/context build."""

    code: str
    stage: Literal["validation", "evaluation", "llm_fallback", "context_builder"]
    category: Optional[str] = None
    message: str


class EvidenceEvaluationResult(BaseModel):
    """Complete output of Phase 9 EvidenceEvaluator over a Phase 8 RetrievalResult."""

    original_query: str
    normalized_query: str
    retrieval_scope: Optional[RetrievalScope] = None
    evaluation_success: bool
    degraded_mode: bool = False
    llm_used: bool = False
    llm_fallback_failed: bool = False
    insufficient_evidence: bool = False
    insufficient_reason: Optional[str] = None
    evaluation_provider: Optional[str] = None
    evaluation_model: Optional[str] = None
    evaluation_latency_ms: float = 0.0
    evaluated_items: List[EvaluatedEvidence] = Field(default_factory=list)
    label_counts: Dict[str, int] = Field(default_factory=dict)
    contradiction_pairs: List[Dict[str, str]] = Field(default_factory=list)
    duplicate_count: int = 0
    irrelevant_count: int = 0
    needs_clarification: bool = False
    clarification_reason: Optional[str] = None
    clarification_questions: List[str] = Field(default_factory=list)
    routing_metadata: Optional[RoutingMetadata] = None
    errors: List[EvaluationErrorDetail] = Field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class CitationReference(BaseModel):
    """Source-to-evidence citation mapping entry for grounded downstream generation."""

    citation_id: str
    evidence_id: str
    source_type: SourceType
    collection: str
    document_id: Optional[str] = None
    chunk_id: str
    record_id: Optional[str] = None
    filename: str = ""
    title: str = ""
    page_number: Optional[int] = None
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


class ContradictionIndicator(BaseModel):
    """Explicitly surfaces conflicting evidence pairs retained in ContextBundle."""

    evidence_id_a: str
    evidence_id_b: str
    source_a: SourceType
    source_b: SourceType
    reason: str


class ContextEvidence(BaseModel):
    """Selected evidence unit formatted cleanly inside ContextBundle."""

    citation_id: str
    evidence_id: str
    source_type: SourceType
    collection: str
    document_id: Optional[str] = None
    chunk_id: str
    record_id: Optional[str] = None
    page_number: Optional[int] = None
    filename: str = ""
    title: str = ""
    content: str
    truncated: bool = False
    relevance_label: RelevanceLabel
    relevance_score: float = Field(ge=0.0, le=1.0)
    original_similarity: float = Field(ge=0.0, le=1.0)
    original_distance: float
    original_rank: int = Field(ge=1)
    fusion_score: Optional[float] = None
    route_only: bool = False
    interactions_pending: bool = False
    limitations: List[str] = Field(default_factory=list)
    contradiction_refs: List[str] = Field(default_factory=list)
    injection_detected: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)
    source_url: Optional[str] = None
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


class ContextBuildMetrics(BaseModel):
    """Observability and budgeting metrics for ContextBuilder."""

    input_evidence_count: int = 0
    selected_evidence_count: int = 0
    filtered_irrelevant_count: int = 0
    removed_duplicate_count: int = 0
    excluded_insufficient_count: int = 0
    dropped_due_to_budget_count: int = 0
    estimated_tokens: int = 0
    max_token_budget: int = 0
    total_chars: int = 0
    evaluation_latency_ms: float = 0.0
    context_build_latency_ms: float = 0.0
    hybrid_balance_enforced: bool = False


class ContextBundle(BaseModel):
    """Structured Phase 9 handoff payload ready for downstream Phase 10 answer generation."""

    query: str
    normalized_query: str = ""
    retrieval_scope: Optional[RetrievalScope] = None
    selected_evidence: List[ContextEvidence] = Field(default_factory=list)
    evidence_count: int = 0
    source_distribution: Dict[str, int] = Field(default_factory=dict)
    evidence_quality_summary: Dict[str, int] = Field(default_factory=dict)
    contradiction_indicators: List[ContradictionIndicator] = Field(default_factory=list)
    insufficient_evidence: bool = False
    insufficient_reason: Optional[str] = None
    needs_clarification: bool = False
    clarification_reason: Optional[str] = None
    clarification_questions: List[str] = Field(default_factory=list)
    citation_map: List[CitationReference] = Field(default_factory=list)
    model_provider_metadata: Optional[RoutingMetadata] = None
    evaluation_provider: Optional[str] = None
    evaluation_model: Optional[str] = None
    token_estimate: int = 0
    budget_truncated: bool = False
    degraded_mode: bool = False
    metrics: ContextBuildMetrics = Field(default_factory=ContextBuildMetrics)
    errors: List[EvaluationErrorDetail] = Field(default_factory=list)
    success: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()
