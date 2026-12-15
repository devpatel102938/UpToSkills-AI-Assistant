"""
Hybrid Retrieval Coordinator & Unified SemanticRetrievalEngine for Phase 8.

Coordinates:
- Input validation and Phase 7 QueryUnderstanding integration
- Explicit & automatic retrieval-scope selection
- Query embedding via shared Phase 4 model (`all-MiniLM-L6-v2`, 384-d)
- Fail-closed authorization for `uploaded_documents` and `hybrid` modes
- Independent execution of `uptoskills_rag` and `uptoskills_kb_v0_4`
- Reciprocal Rank Fusion (RRF) index preserving provenance without comparing
  raw cross-collection distance scores directly
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from backend import config as _cfg
from backend.ingestion.metadata import MetadataManager
from backend.query import QueryAnalysisResult, QueryUnderstandingEngine
from backend.retrieval.auth import (
    AuthenticationError,
    AuthorizationError,
    TrustedAuthContext,
    has_valid_trusted_auth,
    is_private_internops_evidence,
    validate_trusted_auth,
)
from backend.retrieval.embeddings import (
    EmbeddingDimensionMismatchError,
    QueryEmbeddingError,
    QueryEmbeddingService,
)
from backend.retrieval.models import (
    LiveWebChunkEvidence,
    MergedEvidenceRef,
    PlatformChunkEvidence,
    RequestedScope,
    RetrievalErrorDetail,
    RetrievalRequest,
    RetrievalResult,
    ScopeDecision,
    UploadedChunkEvidence,
)
from backend.retrieval.platform_kb import (
    PlatformKBEmptyError,
    PlatformKBRetrievalError,
    PlatformKBRetriever,
)
from backend.retrieval.scope import resolve_retrieval_scope
from backend.retrieval.uploaded import UploadedDocumentRetriever, UploadedRetrievalError


def build_rrf_merge_index(
    uploaded_results: Sequence[UploadedChunkEvidence],
    platform_results: Sequence[PlatformChunkEvidence],
    *,
    live_web_results: Sequence[LiveWebChunkEvidence] = (),
    rrf_k: int = 60,
) -> List[MergedEvidenceRef]:
    """
    Combines provenance references across active sources using Reciprocal Rank
    Fusion (`1 / (rrf_k + rank)`), never comparing raw distances across
    different collections directly and never mutating source evidence lists.
    """
    refs: List[MergedEvidenceRef] = []
    for hit in uploaded_results:
        refs.append(
            MergedEvidenceRef(
                rank=1,
                source_type="uploaded_document",
                collection=hit.collection,
                item_id=hit.document_id,
                chunk_id=hit.chunk_id,
                similarity=hit.similarity,
                distance=hit.distance,
                fusion_score=round(1.0 / (rrf_k + hit.rank), 6),
            )
        )
    for hit in platform_results:
        refs.append(
            MergedEvidenceRef(
                rank=1,
                source_type="platform_knowledge_base",
                collection=hit.collection,
                item_id=hit.record_id,
                chunk_id=hit.chunk_id,
                similarity=hit.similarity,
                distance=hit.distance,
                fusion_score=round(1.0 / (rrf_k + hit.rank), 6),
            )
        )
    for hit in live_web_results:
        collection_name = str(
            (hit.retrieval_metadata or {}).get("collection") or "official_website"
        )
        refs.append(
            MergedEvidenceRef(
                rank=1,
                source_type="official_website",
                collection=collection_name,
                item_id=hit.source_url or hit.hostname or hit.chunk_id,
                chunk_id=hit.chunk_id,
                similarity=hit.similarity,
                distance=hit.distance,
                fusion_score=round(1.0 / (rrf_k + hit.rank), 6),
            )
        )
    refs.sort(key=lambda r: (r.fusion_score, r.similarity), reverse=True)
    for idx, ref in enumerate(refs, start=1):
        ref.rank = idx
    return refs


def merge_web_evidence_into_retrieval_result(
    retrieval_result: RetrievalResult,
    web_evidence: Optional[Union[Sequence[LiveWebChunkEvidence], Any]],
    *,
    rrf_k: int = 60,
) -> RetrievalResult:
    """
    Safely merges approved live official-website evidence into a Phase 8
    `RetrievalResult` without mutating KB/uploaded evidence or bypassing
    `uploaded_documents` authorization boundaries.
    """
    if retrieval_result.retrieval_scope == "uploaded_documents":
        return retrieval_result

    raw_hits: Sequence[LiveWebChunkEvidence]
    decision_reason: Optional[str] = None
    if web_evidence is None:
        raw_hits = ()
    elif hasattr(web_evidence, "live_web_results"):
        raw_hits = list(getattr(web_evidence, "live_web_results") or ())
        decision = getattr(web_evidence, "decision", None)
        if decision is not None:
            decision_reason = getattr(decision, "reason", None)
    else:
        raw_hits = list(web_evidence)

    merged_web: List[LiveWebChunkEvidence] = []
    seen_keys: set[Tuple[str, str]] = set()
    for hit in list(retrieval_result.live_web_results) + list(raw_hits):
        if getattr(hit, "freshness_status", None) == "rejected":
            continue
        if not (hit.content or "").strip():
            continue
        key = (hit.source_url, hit.chunk_id)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        merged_web.append(hit)

    merge_index = build_rrf_merge_index(
        retrieval_result.uploaded_document_results,
        retrieval_result.platform_results,
        live_web_results=merged_web,
        rrf_k=rrf_k,
    )
    has_auth_error = any(e.source == "auth" for e in retrieval_result.errors)
    total_results = (
        len(retrieval_result.uploaded_document_results)
        + len(retrieval_result.platform_results)
        + len(merged_web)
    )
    metrics = dict(retrieval_result.metrics or {})
    metrics["live_web_result_count"] = len(merged_web)
    metrics["live_web_merged"] = bool(merged_web)
    if decision_reason is not None:
        metrics["live_web_decision_reason"] = str(decision_reason)

    return retrieval_result.model_copy(
        update={
            "live_web_results": merged_web,
            "hybrid_merge_index": merge_index,
            "total_results": total_results,
            "retrieval_success": bool(
                retrieval_result.retrieval_success
                or (len(merged_web) > 0 and not has_auth_error)
            ),
            "needs_clarification": (
                False if (len(merged_web) > 0 and not has_auth_error)
                else retrieval_result.needs_clarification
            ),
            "metrics": metrics,
        }
    )


class SemanticRetrievalEngine:
    """
    Unified Phase 8 retrieval engine supporting:
    - Mode A: `uploaded_documents`
    - Mode B: `platform_knowledge_base`
    - Mode C: `hybrid`
    """

    def __init__(
        self,
        *,
        query_engine: Optional[QueryUnderstandingEngine] = None,
        embedding_service: Optional[QueryEmbeddingService] = None,
        uploaded_retriever: Optional[UploadedDocumentRetriever] = None,
        platform_retriever: Optional[PlatformKBRetriever] = None,
        metadata_manager: Optional[MetadataManager] = None,
        persist_dir: Optional[Union[str, Path]] = None,
        uploaded_collection_name: Optional[str] = None,
        kb_collection_name: Optional[str] = None,
    ) -> None:
        self.query_engine = query_engine or QueryUnderstandingEngine()
        self.embedding_service = embedding_service or QueryEmbeddingService()
        resolved_meta = metadata_manager or (
            uploaded_retriever.metadata if uploaded_retriever is not None else MetadataManager()
        )
        self.uploaded_retriever = uploaded_retriever or UploadedDocumentRetriever(
            metadata_manager=resolved_meta,
            persist_dir=persist_dir,
            collection_name=uploaded_collection_name,
        )
        self.platform_retriever = platform_retriever or PlatformKBRetriever(
            persist_dir=persist_dir,
            collection_name=kb_collection_name,
        )

    def retrieve(
        self,
        request_or_query: Union[RetrievalRequest, str],
        *,
        auth_context: Optional[TrustedAuthContext] = None,
        top_k: Optional[int] = None,
        requested_scope: Optional[RequestedScope] = None,
        document_ids: Optional[List[str]] = None,
        session_id: Optional[str] = None,
        phase7_analysis: Optional[QueryAnalysisResult] = None,
        raise_on_security_error: bool = False,
    ) -> RetrievalResult:
        """
        Executes Phase 8 retrieval cleanly and returns a Phase-9-ready
        RetrievalResult. Rejects empty, ambiguous, unauthenticated, or
        unauthorized requests fail-closed.
        """
        t_total_start = time.perf_counter()

        if isinstance(request_or_query, RetrievalRequest):
            req = request_or_query
        else:
            req = RetrievalRequest(
                query=request_or_query,
                top_k=top_k or _cfg.RETRIEVAL_DEFAULT_TOP_K,
                requested_scope=requested_scope or "auto",
                document_ids=document_ids,
                session_id=session_id,
                phase7_analysis=phase7_analysis,
            )

        raw_query_str = "" if req.query is None else str(req.query)

        # 1. Validate non-empty string query before Phase 7 / embedding
        if not isinstance(req.query, str) or not req.query.strip():
            return RetrievalResult(
                query=raw_query_str,
                retrieval_success=False,
                needs_clarification=True,
                clarification_reason="Query cannot be empty.",
                clarification_questions=["Please enter a valid search question."],
                errors=[
                    RetrievalErrorDetail(
                        code="EMPTY_QUERY",
                        source="validation",
                        message="Query must be a non-empty string.",
                    )
                ],
                metrics={"total_latency_ms": round((time.perf_counter() - t_total_start) * 1000.0, 2)},
            )

        # 2. Obtain & validate Phase 7 analysis
        p7: QueryAnalysisResult
        if req.phase7_analysis is not None:
            if not isinstance(req.phase7_analysis, QueryAnalysisResult):
                return RetrievalResult(
                    query=raw_query_str,
                    retrieval_success=False,
                    errors=[
                        RetrievalErrorDetail(
                            code="INVALID_PHASE7_OUTPUT",
                            source="validation",
                            message="Expected valid QueryAnalysisResult from Phase 7.",
                        )
                    ],
                    metrics={"total_latency_ms": round((time.perf_counter() - t_total_start) * 1000.0, 2)},
                )
            p7 = req.phase7_analysis
        else:
            p7 = self.query_engine.analyze(req.query)

        if not p7.is_valid_query or not p7.normalized_query:
            return RetrievalResult(
                query=p7.original_query,
                normalized_query=p7.normalized_query,
                retrieval_success=False,
                needs_clarification=True,
                clarification_reason=p7.clarification_reason or "Query contains no valid words.",
                clarification_questions=list(p7.clarification_questions),
                errors=[
                    RetrievalErrorDetail(
                        code="EMPTY_QUERY",
                        source="validation",
                        message="Query contains no searchable tokens after normalization.",
                    )
                ],
                metrics={"total_latency_ms": round((time.perf_counter() - t_total_start) * 1000.0, 2)},
            )

        # 3. Resolve retrieval scope cleanly before any vector query
        decision: ScopeDecision = resolve_retrieval_scope(req, p7)
        if decision.needs_clarification:
            return RetrievalResult(
                query=p7.original_query,
                normalized_query=p7.normalized_query,
                retrieval_scope=decision.retrieval_scope,
                retrieval_success=False,
                needs_clarification=True,
                clarification_reason=decision.clarification_reason,
                clarification_questions=list(decision.clarification_questions),
                product_domains=list(decision.candidate_domains),
                candidate_record_ids=list(decision.candidate_record_ids),
                relation_kind=decision.relation_kind,
                scope_reason=decision.selection_reason,
                errors=[
                    RetrievalErrorDetail(
                        code="AMBIGUOUS_QUERY",
                        source="scope",
                        message=decision.clarification_reason or "Query requires clarification before retrieval.",
                    )
                ],
                metrics={"total_latency_ms": round((time.perf_counter() - t_total_start) * 1000.0, 2)},
            )

        # 4. Enforce fail-closed auth BEFORE embedding when uploaded data or private InternOps is in scope
        needs_upload_branch = decision.retrieval_scope in ("uploaded_documents", "hybrid")
        require_session = bool(isinstance(req.session_id, str) and req.session_id.strip())
        internops_auth_ok, internops_auth_err = has_valid_trusted_auth(
            auth_context,
            require_session=False,
            require_internops_scope=True,
        )
        targeted_private_internops_ids = [
            rid for rid in decision.candidate_record_ids if is_private_internops_evidence(record_id=rid)
        ]
        targets_private_internops_only = (
            bool(decision.candidate_record_ids)
            and len(targeted_private_internops_ids) == len(decision.candidate_record_ids)
        )
        effective_candidate_record_ids = [
            rid
            for rid in decision.candidate_record_ids
            if internops_auth_ok or not is_private_internops_evidence(record_id=rid)
        ]
        effective_candidate_record_groups = [
            grp
            for grp in (
                [
                    rid
                    for rid in group
                    if internops_auth_ok or not is_private_internops_evidence(record_id=rid)
                ]
                for group in decision.candidate_record_groups
            )
            if grp
        ]
        if needs_upload_branch:
            try:
                validate_trusted_auth(auth_context, require_session=require_session)
            except (AuthenticationError, AuthorizationError) as exc:
                if raise_on_security_error:
                    raise
                return RetrievalResult(
                    query=p7.original_query,
                    normalized_query=p7.normalized_query,
                    retrieval_scope=decision.retrieval_scope,
                    retrieval_success=False,
                    product_domains=list(decision.candidate_domains),
                    candidate_record_ids=effective_candidate_record_ids,
                    relation_kind=decision.relation_kind,
                    scope_reason=decision.selection_reason,
                    errors=[
                        RetrievalErrorDetail(
                            code="MISSING_AUTH_CONTEXT",
                            source="auth",
                            message=str(exc),
                        )
                    ],
                    metrics={"total_latency_ms": round((time.perf_counter() - t_total_start) * 1000.0, 2)},
                )
        if (p7.signals or {}).get("public_internops_scope_blocked") and not internops_auth_ok:
            return RetrievalResult(
                query=p7.original_query,
                normalized_query=p7.normalized_query,
                retrieval_scope=decision.retrieval_scope,
                retrieval_success=False,
                product_domains=[],
                candidate_record_ids=[],
                relation_kind=decision.relation_kind,
                scope_reason="Blocked public assistant clarification switch into InternOps scope.",
                metrics={"total_latency_ms": round((time.perf_counter() - t_total_start) * 1000.0, 2)},
            )
        if targets_private_internops_only and not internops_auth_ok:
            denied_msg = (
                internops_auth_err
                or "Verified authentication context is required to access private InternOps information."
            )
            if raise_on_security_error:
                raise AuthorizationError(denied_msg)
            return RetrievalResult(
                query=p7.original_query,
                normalized_query=p7.normalized_query,
                retrieval_scope=decision.retrieval_scope,
                retrieval_success=False,
                product_domains=list(decision.candidate_domains),
                candidate_record_ids=[],
                relation_kind=decision.relation_kind,
                scope_reason=decision.selection_reason,
                errors=[
                    RetrievalErrorDetail(
                        code="MISSING_AUTH_CONTEXT",
                        source="auth",
                        message=denied_msg,
                    )
                ],
                metrics={"total_latency_ms": round((time.perf_counter() - t_total_start) * 1000.0, 2)},
            )

        # 5. Compute shared normalized 384-d query embedding once
        try:
            query_vector, emb_latency_ms = self.embedding_service.embed_query_with_metrics(
                p7.normalized_query
            )
        except EmbeddingDimensionMismatchError as exc:
            return RetrievalResult(
                query=p7.original_query,
                normalized_query=p7.normalized_query,
                retrieval_scope=decision.retrieval_scope,
                embedding_model=self.embedding_service.model_name,
                embedding_dimension=self.embedding_service.dimension,
                retrieval_success=False,
                scope_reason=decision.selection_reason,
                errors=[
                    RetrievalErrorDetail(
                        code="EMBEDDING_DIMENSION_MISMATCH",
                        source="embedding",
                        message=str(exc),
                    )
                ],
                metrics={"total_latency_ms": round((time.perf_counter() - t_total_start) * 1000.0, 2)},
            )
        except QueryEmbeddingError as exc:
            return RetrievalResult(
                query=p7.original_query,
                normalized_query=p7.normalized_query,
                retrieval_scope=decision.retrieval_scope,
                embedding_model=self.embedding_service.model_name,
                embedding_dimension=self.embedding_service.dimension,
                retrieval_success=False,
                scope_reason=decision.selection_reason,
                errors=[
                    RetrievalErrorDetail(
                        code="EMBEDDING_ERROR",
                        source="embedding",
                        message=str(exc),
                    )
                ],
                metrics={"total_latency_ms": round((time.perf_counter() - t_total_start) * 1000.0, 2)},
            )

        # 6. Execute Mode A / Mode B / Mode C retrieval cleanly
        eff_top_k = min(req.top_k, _cfg.RETRIEVAL_MAX_TOP_K)
        uploaded_results: List[UploadedChunkEvidence] = []
        platform_results: List[PlatformChunkEvidence] = []
        errors: List[RetrievalErrorDetail] = []
        uploaded_ok = False
        platform_ok = False
        uploaded_metrics: Dict[str, Any] = {}
        platform_metrics: Dict[str, Any] = {}

        if decision.retrieval_scope in ("uploaded_documents", "hybrid"):
            branch_k = eff_top_k if decision.retrieval_scope == "uploaded_documents" else min(
                eff_top_k, _cfg.HYBRID_TOP_K_PER_SOURCE
            )
            try:
                uploaded_results, uploaded_metrics = self.uploaded_retriever.retrieve(
                    query_embedding=query_vector,
                    auth_context=auth_context,
                    top_k=branch_k,
                    document_ids=req.document_ids,
                    session_id=req.session_id,
                    min_similarity=req.min_similarity_uploaded,
                    require_session=require_session,
                )
                uploaded_ok = True
            except (AuthenticationError, AuthorizationError) as exc:
                if raise_on_security_error:
                    raise
                return RetrievalResult(
                    query=p7.original_query,
                    normalized_query=p7.normalized_query,
                    retrieval_scope=decision.retrieval_scope,
                    embedding_model=self.embedding_service.model_name,
                    embedding_dimension=self.embedding_service.dimension,
                    retrieval_success=False,
                    product_domains=list(decision.candidate_domains),
                    candidate_record_ids=list(decision.candidate_record_ids),
                    relation_kind=decision.relation_kind,
                    scope_reason=decision.selection_reason,
                    errors=[
                        RetrievalErrorDetail(
                            code="UNAUTHORIZED_DOCUMENT",
                            source="auth",
                            message=str(exc),
                        )
                    ],
                    metrics={
                        "embedding_latency_ms": emb_latency_ms,
                        "total_latency_ms": round((time.perf_counter() - t_total_start) * 1000.0, 2),
                    },
                )
            except UploadedRetrievalError as exc:
                errors.append(
                    RetrievalErrorDetail(
                        code="VECTOR_STORE_ERROR",
                        source="uploaded_documents",
                        message=str(exc),
                    )
                )

        if decision.retrieval_scope in ("platform_knowledge_base", "hybrid"):
            branch_k = eff_top_k if decision.retrieval_scope == "platform_knowledge_base" else min(
                eff_top_k, _cfg.HYBRID_TOP_K_PER_SOURCE
            )
            try:
                import inspect

                plat_kwargs: Dict[str, Any] = {
                    "query_text": p7.normalized_query,
                    "query_embedding": query_vector,
                    "top_k": branch_k,
                    "product_filters": decision.product_filters,
                    "candidate_record_ids": effective_candidate_record_ids,
                    "candidate_record_groups": effective_candidate_record_groups,
                    "relation_kind": decision.relation_kind,
                    "min_similarity": req.min_similarity_platform,
                }
                plat_sig = inspect.signature(self.platform_retriever.retrieve)
                if "auth_context" in plat_sig.parameters:
                    plat_kwargs["auth_context"] = auth_context if internops_auth_ok else None
                platform_results, platform_metrics = self.platform_retriever.retrieve(**plat_kwargs)
                platform_ok = True
                if not internops_auth_ok and platform_results:
                    filtered_platform: List[PlatformChunkEvidence] = []
                    blocked_private_hits = 0
                    for hit in platform_results:
                        if is_private_internops_evidence(
                            record_id=hit.record_id,
                            product_key=hit.product_key,
                            source_url=hit.source_url,
                            metadata=hit.metadata,
                        ):
                            blocked_private_hits += 1
                            continue
                        filtered_platform.append(hit)
                    if blocked_private_hits > 0:
                        platform_results = [
                            hit.model_copy(update={"rank": idx})
                            for idx, hit in enumerate(filtered_platform, start=1)
                        ]
                        if len(platform_results) == 0 or len(targeted_private_internops_ids) > 0:
                            denied_msg = (
                                internops_auth_err
                                or "Verified authentication context is required to access private InternOps information."
                            )
                            if raise_on_security_error:
                                raise AuthorizationError(denied_msg)
                            if len(platform_results) == 0:
                                platform_ok = False
                            errors.append(
                                RetrievalErrorDetail(
                                    code="MISSING_AUTH_CONTEXT",
                                    source="auth",
                                    message=denied_msg,
                                )
                            )
            except PlatformKBRetrievalError as exc:
                errors.append(
                    RetrievalErrorDetail(
                        code="KB_EMPTY" if isinstance(exc, PlatformKBEmptyError) else "VECTOR_STORE_ERROR",
                        source="platform_knowledge_base",
                        message=str(exc),
                    )
                )

        # 7. Determine overall success, partial failure, verification bounds, and hybrid index
        if decision.retrieval_scope == "uploaded_documents":
            retrieval_success = uploaded_ok
            partial_failure = False
        elif decision.retrieval_scope == "platform_knowledge_base":
            retrieval_success = platform_ok
            partial_failure = False
        else:
            retrieval_success = uploaded_ok or platform_ok
            partial_failure = (uploaded_ok != platform_ok) and len(errors) > 0

        merge_index: List[MergedEvidenceRef] = []
        if decision.retrieval_scope == "hybrid" and (uploaded_results or platform_results):
            merge_index = build_rrf_merge_index(uploaded_results, platform_results)

        route_only_records = list(
            dict.fromkeys(r.record_id for r in platform_results if r.route_only)
        )
        interactions_pending_records = list(
            dict.fromkeys(
                r.record_id
                for r in platform_results
                if not r.route_only and r.interactions_pending
            )
        )

        total_latency_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
        metrics: Dict[str, Any] = {
            "embedding_latency_ms": emb_latency_ms,
            "total_latency_ms": total_latency_ms,
        }
        if uploaded_metrics:
            metrics["uploaded"] = uploaded_metrics
        if platform_metrics:
            metrics["platform"] = platform_metrics
        if decision.retrieval_scope == "hybrid":
            metrics["merging_strategy"] = "independent_per_source_plus_rrf_k60"

        return RetrievalResult(
            query=p7.original_query,
            normalized_query=p7.normalized_query,
            retrieval_scope=decision.retrieval_scope,
            embedding_model=self.embedding_service.model_name,
            embedding_dimension=self.embedding_service.dimension,
            retrieval_success=retrieval_success,
            partial_failure=partial_failure,
            needs_clarification=False,
            product_domains=list(decision.candidate_domains),
            candidate_record_ids=effective_candidate_record_ids,
            relation_kind=decision.relation_kind,
            route_only_records=route_only_records,
            interactions_pending_records=interactions_pending_records,
            uploaded_document_results=uploaded_results,
            platform_results=platform_results,
            hybrid_merge_index=merge_index,
            total_results=len(uploaded_results) + len(platform_results),
            uploaded_search_executed=uploaded_ok,
            platform_search_executed=platform_ok,
            scope_reason=decision.selection_reason,
            metrics=metrics,
            errors=errors,
        )


_default_retrieval_engine: Optional[SemanticRetrievalEngine] = None


def get_retrieval_engine(**kwargs: Any) -> SemanticRetrievalEngine:
    """Returns a shared SemanticRetrievalEngine instance (or a fresh customized one)."""
    global _default_retrieval_engine
    if kwargs or _default_retrieval_engine is None:
        engine = SemanticRetrievalEngine(**kwargs)
        if not kwargs:
            _default_retrieval_engine = engine
        return engine
    return _default_retrieval_engine


def retrieve(
    query: Union[RetrievalRequest, str],
    *,
    auth_context: Optional[TrustedAuthContext] = None,
    top_k: Optional[int] = None,
    requested_scope: Optional[RequestedScope] = None,
    document_ids: Optional[List[str]] = None,
    session_id: Optional[str] = None,
    phase7_analysis: Optional[QueryAnalysisResult] = None,
) -> RetrievalResult:
    """One-call public Phase 8 semantic retrieval entry point."""
    return get_retrieval_engine().retrieve(
        query,
        auth_context=auth_context,
        top_k=top_k,
        requested_scope=requested_scope,
        document_ids=document_ids,
        session_id=session_id,
        phase7_analysis=phase7_analysis,
    )
