"""
Typed data contracts for Phase 7: Query Understanding & Domain Classification.

All confidence fields represent explainable heuristic routing scores in [0.0, 1.0],
NOT calibrated statistical or probabilistic likelihoods.
Thresholds are sourced exclusively from backend.config (single source of truth).
"""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from backend import config as _cfg

ProductDomain = Literal["student_app", "internops"]
IntentType = Literal["navigation", "information", "procedural", "support", "unknown"]


class QueryConfig(BaseModel):
    """
    Runtime configuration view for Phase 7 query understanding.

    Defaults resolve dynamically from backend.config so configuration
    thresholds exist in a single canonical location.
    """

    max_length: int = Field(default_factory=lambda: _cfg.QUERY_MAX_LENGTH, ge=1)
    domain_confidence_threshold: float = Field(
        default_factory=lambda: _cfg.QUERY_DOMAIN_CONFIDENCE_THRESHOLD, ge=0.0, le=1.0
    )
    intent_confidence_threshold: float = Field(
        default_factory=lambda: _cfg.QUERY_INTENT_CONFIDENCE_THRESHOLD, ge=0.0, le=1.0
    )
    overall_confidence_threshold: float = Field(
        default_factory=lambda: _cfg.QUERY_OVERALL_CONFIDENCE_THRESHOLD, ge=0.0, le=1.0
    )
    ambiguity_margin: float = Field(
        default_factory=lambda: _cfg.QUERY_AMBIGUITY_MARGIN, ge=0.0, le=1.0
    )
    out_of_domain_threshold: float = Field(
        default_factory=lambda: _cfg.QUERY_OUT_OF_DOMAIN_THRESHOLD, ge=0.0, le=1.0
    )


class PreprocessedQuery(BaseModel):
    """Structured output of query preprocessing and normalization."""

    original_query: str
    normalized_query: str
    clean_lower: str
    tokens: List[str] = Field(default_factory=list)
    is_valid: bool = True
    was_truncated: bool = False
    invalid_reason: Optional[str] = None


class ConversationTurn(BaseModel):
    """Single server-managed conversation turn used for bounded M1 context resolution."""

    role: Literal["user", "assistant"]
    content: str


class ClarificationState(BaseModel):
    """Persistent server-side clarification tracking state across conversation turns."""

    pending: bool = False
    reason: Optional[str] = None
    candidate_domains: List[ProductDomain] = Field(default_factory=list)
    candidate_record_ids: List[str] = Field(default_factory=list)
    original_query: Optional[str] = None
    clarification_turns: int = Field(default=0, ge=0)


class CatalogEntry(BaseModel):
    """Canonical module/feature entry built read-only from the Phase 6 JSON collection."""

    module: str
    feature: Optional[str] = None
    domain: ProductDomain
    record_ids: List[str] = Field(default_factory=list)
    title: str
    route_only: bool = False
    interactions_pending: bool = False
    verification_level: str = "documented_ui"
    keywords: List[str] = Field(default_factory=list)


class QueryAnalysisResult(BaseModel):
    """
    Structured Phase 7 output consumed downstream by Phase 8 retrieval.

    Note: All confidence fields are heuristic routing scores in [0.0, 1.0],
    not calibrated probabilities.
    """

    original_query: str
    normalized_query: str
    domain: Optional[ProductDomain] = None
    product_name: Optional[str] = None
    module: Optional[str] = None
    feature: Optional[str] = None
    intent: IntentType = "unknown"
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Overall heuristic routing score in [0.0, 1.0] (not a calibrated probability).",
    )
    domain_confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Heuristic product-domain score in [0.0, 1.0] (not a calibrated probability).",
    )
    intent_confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Heuristic intent classification score in [0.0, 1.0] (not a calibrated probability).",
    )
    module_confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Heuristic module/feature matching score in [0.0, 1.0] (not a calibrated probability).",
    )
    is_in_domain: bool = True
    is_valid_query: bool = True
    needs_clarification: bool = False
    clarification_reason: Optional[str] = None
    clarification_questions: List[str] = Field(default_factory=list)
    candidate_domains: List[ProductDomain] = Field(default_factory=list)
    candidate_record_ids: List[str] = Field(default_factory=list)
    matched_record_route_only: Optional[bool] = None
    effective_query: str = ""
    resolved_from_context: bool = False
    clarification_state: Optional[ClarificationState] = None
    signals: Dict[str, Any] = Field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes the result to a JSON-compatible dictionary."""
        return self.model_dump()
