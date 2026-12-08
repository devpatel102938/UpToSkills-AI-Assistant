"""
Typed Pydantic contracts for Phase 8: Semantic Retrieval Engine & Phase 9 handoff.

Note: Client-bindable RetrievalRequest deliberately excludes `user_id` or
`auth_verified`; caller identity must arrive separately via server-sealed
TrustedAuthContext.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field

from backend import config as _cfg

RetrievalScope = Literal["uploaded_documents", "platform_knowledge_base", "hybrid"]
RequestedScope = Literal["auto", "uploaded_documents", "platform_knowledge_base", "hybrid"]
SourceType = Literal["uploaded_document", "platform_knowledge_base", "official_website"]
FreshnessStatus = Literal["live", "cached_fresh", "stale"]


class UploadedChunkEvidence(BaseModel):
    """Retrieved uploaded-document chunk with mandatory ownership & provenance."""

    source_type: Literal["uploaded_document"] = "uploaded_document"
    collection: str
    document_id: str
    chunk_id: str
    owner_user_id: str
    session_id: Optional[str] = None
    visibility: str = "private"
    chunk_index: int = 0
    filename: str = ""
    file_type: str = ""
    category: str = ""
    page_number: Optional[int] = None
    timestamp: Optional[str] = None
    content: str
    distance: float
    similarity: float = Field(ge=0.0, le=1.0)
    rank: int = Field(default=1, ge=1)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class PlatformChunkEvidence(BaseModel):
    """Retrieved curated platform KB chunk preserving Phase 6 verification bounds."""

    source_type: Literal["platform_knowledge_base"] = "platform_knowledge_base"
    collection: str
    record_id: str
    chunk_id: str
    title: str = ""
    product_key: Optional[str] = None
    product_name: Optional[str] = None
    section: str = ""
    section_type: str = ""
    source_url: Optional[str] = None
    verification_level: str = "route_only"
    route_only: bool = True
    interactions_pending: bool = True
    limitations: List[str] = Field(default_factory=list)
    lexical_overlap: float = Field(default=0.0, ge=0.0, le=1.0)
    priority_matched: bool = False
    content: str
    distance: float
    similarity: float = Field(ge=0.0, le=1.0)
    rank: int = Field(default=1, ge=1)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class LiveWebChunkEvidence(BaseModel):
    """Retrieved section chunk from an approved public official UpToSkills webpage."""

    chunk_id: str
    content: str
    source_type: Literal["official_website"] = "official_website"
    source_url: str
    source_title: str = ""
    hostname: str
    published_at: Optional[str] = None
    retrieved_at: str
    freshness_status: FreshnessStatus = "live"
    cache_hit: bool = False
    content_hash: str
    retrieval_metadata: Dict[str, Any] = Field(default_factory=dict)
    section: str = ""
    chunk_index: int = 0
    similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    distance: float = 1.0
    rank: int = Field(default=1, ge=1)


class MergedEvidenceRef(BaseModel):
    """
    Non-destructive hybrid provenance index referencing either source branch.
    Keeps raw per-collection distance and similarity intact while providing
    Reciprocal Rank Fusion (RRF) ordering for Phase 9 evaluation.
    """

    rank: int = Field(ge=1)
    source_type: SourceType
    collection: str
    item_id: str
    chunk_id: str
    similarity: float = Field(ge=0.0, le=1.0)
    distance: float
    fusion_score: float = Field(ge=0.0)


class RetrievalErrorDetail(BaseModel):
    """Structured diagnostic entry when retrieval fails or degrades partially."""

    code: str
    source: Literal[
        "validation",
        "auth",
        "scope",
        "embedding",
        "uploaded_documents",
        "platform_knowledge_base",
    ]
    message: str


class ScopeDecision(BaseModel):
    """Deterministic scope-routing plan built from query cues and Phase 7 analysis."""

    retrieval_scope: RetrievalScope
    selection_reason: str
    needs_clarification: bool = False
    clarification_reason: Optional[str] = None
    clarification_questions: List[str] = Field(default_factory=list)
    product_filters: List[str] = Field(default_factory=list)
    candidate_domains: List[str] = Field(default_factory=list)
    candidate_record_ids: List[str] = Field(default_factory=list)
    candidate_record_groups: List[List[str]] = Field(default_factory=list)
    relation_kind: Optional[str] = None


class RetrievalRequest(BaseModel):
    """
    Client/API retrieval parameters. Never accepts user/owner identity fields;
    supply caller identity separately via `TrustedAuthContext`.
    """

    model_config = ConfigDict(extra="forbid")

    query: Any
    top_k: int = Field(
        default_factory=lambda: _cfg.RETRIEVAL_DEFAULT_TOP_K,
        ge=1,
        le=50,
    )
    requested_scope: RequestedScope = "auto"
    document_ids: Optional[List[str]] = None
    session_id: Optional[str] = None
    min_similarity_uploaded: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    min_similarity_platform: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    phase7_analysis: Optional[Any] = None


class RetrievalResult(BaseModel):
    """
    Structured Phase 8 output handed off to Phase 9 Evidence Evaluation &
    Context Building without generating final answers.
    """

    query: str
    normalized_query: str = ""
    retrieval_scope: Optional[RetrievalScope] = None
    embedding_model: str = Field(default_factory=lambda: _cfg.EMBEDDING_MODEL_NAME)
    embedding_dimension: int = Field(default_factory=lambda: _cfg.EMBEDDING_DIMENSION)
    retrieval_success: bool
    partial_failure: bool = False
    needs_clarification: bool = False
    clarification_reason: Optional[str] = None
    clarification_questions: List[str] = Field(default_factory=list)
    product_domains: List[str] = Field(default_factory=list)
    candidate_record_ids: List[str] = Field(default_factory=list)
    relation_kind: Optional[str] = None
    route_only_records: List[str] = Field(default_factory=list)
    interactions_pending_records: List[str] = Field(default_factory=list)
    uploaded_document_results: List[UploadedChunkEvidence] = Field(default_factory=list)
    platform_results: List[PlatformChunkEvidence] = Field(default_factory=list)
    live_web_results: List[LiveWebChunkEvidence] = Field(default_factory=list)
    hybrid_merge_index: List[MergedEvidenceRef] = Field(default_factory=list)
    total_results: int = 0
    uploaded_search_executed: bool = False
    platform_search_executed: bool = False
    scope_reason: str = ""
    metrics: Dict[str, Any] = Field(default_factory=dict)
    errors: List[RetrievalErrorDetail] = Field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes the retrieval outcome into a JSON-compatible dictionary."""
        return self.model_dump()
