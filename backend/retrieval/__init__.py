"""
Phase 8 Package: Multi-Source Semantic Retrieval & Access-Controlled RAG Engine.
"""

from backend.retrieval.auth import (
    AuthenticationError,
    AuthenticationNotConfiguredError,
    AuthProvider,
    AuthorizationError,
    TestingAuthProvider,
    TrustedAuthContext,
    UnconfiguredAuthProvider,
    validate_trusted_auth,
)
from backend.retrieval.embeddings import (
    EmbeddingDimensionMismatchError,
    QueryEmbeddingError,
    QueryEmbeddingService,
)
from backend.retrieval.hybrid import (
    SemanticRetrievalEngine,
    build_rrf_merge_index,
    get_retrieval_engine,
    retrieve,
)
from backend.retrieval.models import (
    MergedEvidenceRef,
    PlatformChunkEvidence,
    RequestedScope,
    RetrievalErrorDetail,
    RetrievalRequest,
    RetrievalResult,
    RetrievalScope,
    ScopeDecision,
    SourceType,
    UploadedChunkEvidence,
)
from backend.retrieval.context_builder import ContextBuilder, estimate_tokens
from backend.retrieval.evidence_evaluator import EvidenceEvaluator
from backend.retrieval.phase9_models import (
    CitationReference,
    ContextBuildMetrics,
    ContextBundle,
    ContextEvidence,
    ContradictionIndicator,
    EvaluatedEvidence,
    EvaluationErrorDetail,
    EvidenceEvaluationResult,
    RelevanceLabel,
)
from backend.retrieval.platform_kb import (
    PlatformKBEmptyError,
    PlatformKBRetrievalError,
    PlatformKBRetriever,
)
from backend.retrieval.scope import resolve_retrieval_scope
from backend.retrieval.uploaded import UploadedDocumentRetriever, UploadedRetrievalError

__all__ = [
    "AuthProvider",
    "AuthenticationError",
    "AuthenticationNotConfiguredError",
    "AuthorizationError",
    "CitationReference",
    "ContextBuildMetrics",
    "ContextBuilder",
    "ContextBundle",
    "ContextEvidence",
    "ContradictionIndicator",
    "EmbeddingDimensionMismatchError",
    "EvaluatedEvidence",
    "EvaluationErrorDetail",
    "EvidenceEvaluationResult",
    "EvidenceEvaluator",
    "MergedEvidenceRef",
    "PlatformChunkEvidence",
    "PlatformKBEmptyError",
    "PlatformKBRetrievalError",
    "PlatformKBRetriever",
    "QueryEmbeddingError",
    "QueryEmbeddingService",
    "RelevanceLabel",
    "RequestedScope",
    "RetrievalErrorDetail",
    "RetrievalRequest",
    "RetrievalResult",
    "RetrievalScope",
    "ScopeDecision",
    "SemanticRetrievalEngine",
    "SourceType",
    "TestingAuthProvider",
    "TrustedAuthContext",
    "UnconfiguredAuthProvider",
    "UploadedChunkEvidence",
    "UploadedDocumentRetriever",
    "UploadedRetrievalError",
    "build_rrf_merge_index",
    "estimate_tokens",
    "get_retrieval_engine",
    "resolve_retrieval_scope",
    "retrieve",
    "validate_trusted_auth",
]
