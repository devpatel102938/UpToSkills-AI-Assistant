"""
Phase 10 Answer Generation Engine (`backend/generation/generator.py`).

Consumes Phase 9 `ContextBundle` (and optional `EvidenceEvaluationResult` +
Phase 7 `QueryAnalysisResult`), calls the configured multi-slot `FallbackLLMRouter`
(OpenRouter 4-slot primary & fallback chain), validates citations &
limitations via `ResponseValidator`, and enforces honest abstention/conflict
policies across all fallback and failure modes.

Does NOT perform independent document retrieval or create unconfigured LLM providers.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend import config as _cfg
from backend.llm.config import load_llm_routing_config
from backend.llm.exceptions import sanitize_error_text
from backend.llm.fallback_router import FallbackLLMRouter
from backend.query.models import QueryAnalysisResult
from backend.retrieval.auth import (
    AUTH_DENIAL_ERROR_CODES,
    AuthenticationError,
    AuthorizationError,
    TrustedAuthContext,
    is_private_internops_evidence,
    resolve_auth_scope,
    validate_trusted_auth,
)
from backend.retrieval.phase9_models import (
    CitationReference,
    ContextBundle,
    ContextEvidence,
    EvidenceEvaluationResult,
)
from backend.generation.models import (
    AnswerGenerationResult,
    EscalationRecommendation,
    EvidenceAssessment,
    GenerationErrorDetail,
    ResponseStatus,
    RetrievedSourceReference,
    ValidatedCitation,
    _SourceReferenceBase,
)
from backend.generation.prompt_manager import PromptManager
from backend.generation.validator import (
    ResponseValidator,
    _source_id_for_ref,
    deduplicate_limitations,
    is_abstention_refusal_text,
)

logger = logging.getLogger("rag.generation.generator")


def _active_router_secrets(router: FallbackLLMRouter) -> Tuple[str, ...]:
    """Reads active secret values solely in-memory to redact accidental output echoes."""
    try:
        cfg = router._explicit_config or load_llm_routing_config()
    except Exception:
        return ()
    secrets: List[str] = []
    for slot in cfg.slots:
        if slot.api_key is not None:
            raw = slot.api_key.get_secret_value().strip()
            if raw:
                secrets.append(raw)
    return tuple(secrets)


def _summarize_provider_error(raw_msg: Optional[str], secrets: Sequence[str], *, max_chars: int = 400) -> str:
    """Sanitizes and compacts verbose provider JSON error strings for safe telemetry."""
    fallback = "Configured LLM providers failed to return a valid structured response."
    clean = sanitize_error_text(raw_msg or fallback, secrets)
    compact = " ".join(clean.split())
    if not compact:
        return fallback
    if len(compact) > max_chars:
        return f"{compact[: max_chars - 3].rstrip()}..."
    return compact


def _source_metadata_from_references(
    references: Sequence[_SourceReferenceBase],
    *,
    provenance_role: Optional[str] = None,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for ref in references:
        entry: Dict[str, Any] = {
            "citation_id": ref.citation_id,
            "source_id": ref.source_id,
            "source_type": ref.source_type,
            "collection": ref.collection,
            "chunk_id": ref.chunk_id,
            "route_only": ref.route_only,
            "interactions_pending": ref.interactions_pending,
        }
        if provenance_role:
            entry["provenance_role"] = provenance_role
        if ref.title:
            entry["title"] = ref.title
        if ref.filename:
            entry["filename"] = ref.filename
        if ref.page_number is not None:
            entry["page_number"] = ref.page_number
        if ref.section:
            entry["section"] = ref.section
        if ref.source_url is not None:
            entry["source_url"] = ref.source_url
        if ref.verification_level:
            entry["verification_level"] = ref.verification_level
        if ref.limitations:
            entry["limitations"] = list(ref.limitations)
        if ref.hostname:
            entry["hostname"] = ref.hostname
        if ref.published_at:
            entry["published_at"] = ref.published_at
        if ref.retrieved_at:
            entry["retrieved_at"] = ref.retrieved_at
        if ref.cache_hit is not None:
            entry["cache_hit"] = ref.cache_hit
        if ref.freshness_status:
            entry["freshness_status"] = ref.freshness_status
        if ref.freshness_score is not None:
            entry["freshness_score"] = ref.freshness_score
        if ref.authority_tier:
            entry["authority_tier"] = ref.authority_tier
        if ref.validation_status:
            entry["validation_status"] = ref.validation_status
        if ref.supporting_sources:
            entry["supporting_sources"] = list(ref.supporting_sources)
        if ref.supporting_evidence_refs:
            entry["supporting_evidence_refs"] = list(ref.supporting_evidence_refs)
        if isinstance(ref, RetrievedSourceReference):
            if ref.relevance_label:
                entry["relevance_label"] = ref.relevance_label
            if ref.relevance_score is not None:
                entry["relevance_score"] = ref.relevance_score
        rows.append(entry)
    return rows


def _is_uploaded_evidence_authorized(
    ev: Optional[ContextEvidence],
    *,
    exclude_uploaded: bool,
    allowed_owner_user_id: Optional[str],
    enforce_upload_ownership: bool,
) -> bool:
    if exclude_uploaded:
        return False
    meta_owner = (ev.metadata or {}).get("owner_user_id") if ev is not None else None
    if enforce_upload_ownership:
        if not allowed_owner_user_id:
            return False
        return isinstance(meta_owner, str) and meta_owner == allowed_owner_user_id
    if allowed_owner_user_id is not None and meta_owner is not None:
        return isinstance(meta_owner, str) and meta_owner == allowed_owner_user_id
    return True


def _is_internops_evidence_authorized(
    ev: Optional[ContextEvidence],
    *,
    ref: Optional[CitationReference] = None,
    exclude_private_internops: bool,
) -> bool:
    """
    Fail-closed authorization gate for authenticated InternOps KB entries.
    """
    if not exclude_private_internops:
        return True
    record_id = (
        (ev.record_id if ev is not None else None)
        or (ref.record_id if ref is not None else None)
    )
    source_url = (
        (ev.source_url if ev is not None else None)
        or (ref.source_url if ref is not None else None)
    )
    product_key = (
        getattr(ev, "product_key", None)
        or (ev.metadata.get("product_key") if ev is not None and ev.metadata else None)
    )
    metadata = ev.metadata if ev is not None else None
    return not is_private_internops_evidence(
        record_id=record_id,
        product_key=product_key,
        source_url=source_url,
        metadata=metadata,
    )


def _filter_authorized_context_bundle(
    context_bundle: ContextBundle,
    *,
    exclude_uploaded: bool,
    allowed_owner_user_id: Optional[str],
    enforce_upload_ownership: bool,
    exclude_private_internops: bool = False,
    out_blocked: Optional[Dict[str, int]] = None,
) -> Tuple[ContextBundle, int]:
    """
    Fail-closed defense-in-depth filter ensuring unauthorized private uploaded document
    or authenticated InternOps references never reach prompt assembly, generated citations,
    or failure-preserved sources.
    """
    blocked_uploads = 0
    blocked_internops = 0
    ev_by_id: Dict[str, ContextEvidence] = {ev.evidence_id: ev for ev in context_bundle.selected_evidence}
    kept_evidence: List[ContextEvidence] = []
    kept_eids: set[str] = set()

    for ev in context_bundle.selected_evidence:
        if ev.source_type == "uploaded_document" and not _is_uploaded_evidence_authorized(
            ev,
            exclude_uploaded=exclude_uploaded,
            allowed_owner_user_id=allowed_owner_user_id,
            enforce_upload_ownership=enforce_upload_ownership,
        ):
            blocked_uploads += 1
            continue
        if ev.source_type == "platform_knowledge_base" and not _is_internops_evidence_authorized(
            ev,
            exclude_private_internops=exclude_private_internops,
        ):
            blocked_internops += 1
            continue
        kept_evidence.append(ev)
        kept_eids.add(ev.evidence_id)

    kept_cits: List[CitationReference] = []
    for ref in context_bundle.citation_map:
        if ref.source_type == "uploaded_document":
            matched_ev = ev_by_id.get(ref.evidence_id)
            if matched_ev is not None:
                if ref.evidence_id not in kept_eids:
                    continue
            elif not _is_uploaded_evidence_authorized(
                None,
                exclude_uploaded=exclude_uploaded,
                allowed_owner_user_id=allowed_owner_user_id,
                enforce_upload_ownership=enforce_upload_ownership,
            ):
                blocked_uploads += 1
                continue
        elif ref.source_type == "platform_knowledge_base":
            matched_ev = ev_by_id.get(ref.evidence_id)
            if matched_ev is not None:
                if ref.evidence_id not in kept_eids:
                    continue
            elif not _is_internops_evidence_authorized(
                None,
                ref=ref,
                exclude_private_internops=exclude_private_internops,
            ):
                blocked_internops += 1
                continue
        kept_cits.append(ref)

    blocked = blocked_uploads + blocked_internops
    if out_blocked is not None:
        out_blocked["uploads"] = blocked_uploads
        out_blocked["internops"] = blocked_internops
    if blocked == 0:
        return context_bundle, 0

    src_dist = {"uploaded_document": 0, "platform_knowledge_base": 0}
    qual_sum: Dict[str, int] = {}
    for ev in kept_evidence:
        src_dist[ev.source_type] = src_dist.get(ev.source_type, 0) + 1
        qual_sum[ev.relevance_label] = qual_sum.get(ev.relevance_label, 0) + 1

    if blocked_internops > 0 and blocked_uploads == 0:
        deny_reason = "Authorization check blocked restricted authenticated InternOps evidence."
    elif blocked_uploads > 0 and blocked_internops == 0:
        deny_reason = "Authorization check blocked unauthorized uploaded document evidence."
    else:
        deny_reason = "Authorization check blocked unauthorized evidence."

    filtered = context_bundle.model_copy(
        update={
            "selected_evidence": kept_evidence,
            "evidence_count": len(kept_evidence),
            "citation_map": kept_cits,
            "source_distribution": src_dist,
            "evidence_quality_summary": qual_sum,
            "contradiction_indicators": [
                ind
                for ind in context_bundle.contradiction_indicators
                if ind.evidence_id_a in kept_eids and ind.evidence_id_b in kept_eids
            ],
            "insufficient_evidence": context_bundle.insufficient_evidence or len(kept_evidence) == 0,
            "insufficient_reason": (
                deny_reason
                if len(kept_evidence) == 0
                else context_bundle.insufficient_reason
            ),
        }
    )
    return filtered, blocked


def _build_retrieved_sources(context_bundle: ContextBundle) -> List[RetrievedSourceReference]:
    """Maps authorized Phase 9 `ContextBundle` citation/evidence entries into retrieved source DTOs."""
    ev_by_cit: Dict[str, ContextEvidence] = {
        e.citation_id: e for e in context_bundle.selected_evidence
    }
    sources: List[RetrievedSourceReference] = []
    seen_cits: set[str] = set()

    for ref in context_bundle.citation_map:
        ctx_ev = ev_by_cit.get(ref.citation_id)
        section = str((ctx_ev.metadata or {}).get("section") or "") if ctx_ev is not None else ""
        seen_cits.add(ref.citation_id)
        sources.append(
            RetrievedSourceReference(
                citation_id=ref.citation_id,
                evidence_id=ref.evidence_id,
                source_type=ref.source_type,
                collection=ref.collection,
                source_id=_source_id_for_ref(ref),
                document_id=ref.document_id,
                chunk_id=ref.chunk_id,
                record_id=ref.record_id,
                title=ref.title,
                filename=ref.filename,
                page_number=ref.page_number,
                section=section,
                source_url=(
                    ref.source_url
                    if ref.source_url is not None
                    else (ctx_ev.source_url if ctx_ev is not None else None)
                ),
                verification_level=ref.verification_level,
                route_only=ref.route_only,
                interactions_pending=ref.interactions_pending,
                limitations=list(ref.limitations),
                hostname=(
                    ref.hostname
                    if ref.hostname is not None
                    else (ctx_ev.hostname if ctx_ev is not None else None)
                ),
                published_at=(
                    ref.published_at
                    if ref.published_at is not None
                    else (ctx_ev.published_at if ctx_ev is not None else None)
                ),
                retrieved_at=(
                    ref.retrieved_at
                    if ref.retrieved_at is not None
                    else (ctx_ev.retrieved_at if ctx_ev is not None else None)
                ),
                cache_hit=(
                    ref.cache_hit
                    if ref.cache_hit is not None
                    else (ctx_ev.cache_hit if ctx_ev is not None else None)
                ),
                freshness_status=(
                    ref.freshness_status
                    if ref.freshness_status is not None
                    else (ctx_ev.freshness_status if ctx_ev is not None else None)
                ),
                freshness_score=(
                    ref.freshness_score
                    if ref.freshness_score is not None
                    else (ctx_ev.freshness_score if ctx_ev is not None else None)
                ),
                authority_tier=(
                    ref.authority_tier
                    if ref.authority_tier is not None
                    else (ctx_ev.authority_tier if ctx_ev is not None else None)
                ),
                validation_status=(
                    ref.validation_status
                    if ref.validation_status is not None
                    else (ctx_ev.validation_status if ctx_ev is not None else None)
                ),
                supporting_sources=list(
                    ref.supporting_sources
                    or (ctx_ev.supporting_sources if ctx_ev is not None else ())
                ),
                supporting_evidence_refs=list(
                    ref.supporting_evidence_refs
                    or (ctx_ev.supporting_evidence_refs if ctx_ev is not None else ())
                ),
                relevance_label=ctx_ev.relevance_label if ctx_ev is not None else None,
                relevance_score=ctx_ev.relevance_score if ctx_ev is not None else None,
                original_similarity=ctx_ev.original_similarity if ctx_ev is not None else None,
            )
        )

    # Preserve selected evidence even if caller supplied an empty citation_map
    for ev in context_bundle.selected_evidence:
        if ev.citation_id in seen_cits:
            continue
        meta = ev.metadata or {}
        sources.append(
            RetrievedSourceReference(
                citation_id=ev.citation_id,
                evidence_id=ev.evidence_id,
                source_type=ev.source_type,
                collection=ev.collection,
                source_id=ev.record_id or ev.document_id or ev.chunk_id,
                document_id=ev.document_id,
                chunk_id=ev.chunk_id,
                record_id=ev.record_id,
                title=ev.title,
                filename=ev.filename,
                page_number=ev.page_number,
                section=str(meta.get("section") or ""),
                source_url=(
                    ev.source_url
                    if ev.source_url is not None
                    else meta.get("source_url")
                ),
                verification_level=meta.get("verification_level"),
                route_only=ev.route_only,
                interactions_pending=ev.interactions_pending,
                limitations=list(ev.limitations),
                hostname=ev.hostname,
                published_at=ev.published_at,
                retrieved_at=ev.retrieved_at,
                cache_hit=ev.cache_hit,
                freshness_status=ev.freshness_status,
                freshness_score=ev.freshness_score,
                authority_tier=ev.authority_tier,
                validation_status=ev.validation_status,
                supporting_sources=list(ev.supporting_sources),
                supporting_evidence_refs=list(ev.supporting_evidence_refs),
                relevance_label=ev.relevance_label,
                relevance_score=ev.relevance_score,
                original_similarity=ev.original_similarity,
            )
        )

    return sources


class AnswerGenerator:
    """Grounded Phase 10 response generator built atop Phase 7-9 contracts."""

    def __init__(
        self,
        *,
        llm_router: Optional[FallbackLLMRouter] = None,
        prompt_manager: Optional[PromptManager] = None,
        validator: Optional[ResponseValidator] = None,
        enable_escalation_hints: Optional[bool] = None,
    ) -> None:
        self.llm_router = llm_router or FallbackLLMRouter()
        self.prompt_manager = prompt_manager or PromptManager()
        self.validator = validator or ResponseValidator()
        self.enable_escalation_hints = (
            _cfg.PHASE10_ENABLE_ESCALATION_HINTS
            if enable_escalation_hints is None
            else bool(enable_escalation_hints)
        )

    def _build_assessment(
        self,
        *,
        groundedness: str,
        context_bundle: ContextBundle,
        query_analysis: Optional[QueryAnalysisResult],
        citations: Sequence[ValidatedCitation],
    ) -> EvidenceAssessment:
        route_only_any = any(c.route_only for c in citations) or any(
            e.route_only for e in context_bundle.selected_evidence
        )
        pending_any = any(c.interactions_pending for c in citations) or any(
            e.interactions_pending for e in context_bundle.selected_evidence
        )
        return EvidenceAssessment(
            groundedness_status=groundedness,  # type: ignore[arg-type]
            evidence_count=context_bundle.evidence_count,
            source_distribution=dict(context_bundle.source_distribution),
            quality_summary=dict(context_bundle.evidence_quality_summary),
            phase7_routing_score=(
                query_analysis.confidence if query_analysis is not None else None
            ),
            route_only_present=route_only_any,
            interactions_pending_present=pending_any,
            contradiction_present=bool(context_bundle.contradiction_indicators),
            insufficient_evidence=context_bundle.insufficient_evidence,
        )

    def generate(
        self,
        context_bundle: ContextBundle,
        *,
        evaluation_result: Optional[EvidenceEvaluationResult] = None,
        query_analysis: Optional[QueryAnalysisResult] = None,
        auth_context: Optional[TrustedAuthContext] = None,
        enforce_upload_ownership: bool = False,
        enforce_internops_auth: Optional[bool] = None,
        max_prompt_tokens: Optional[int] = None,
        max_answer_tokens: Optional[int] = None,
    ) -> AnswerGenerationResult:
        """
        Generates a validated, citation-grounded response strictly from `context_bundle`.
        Never executes retrieval or falls back to speculative pretraining memory.
        """
        t0 = time.perf_counter()
        if not isinstance(context_bundle, ContextBundle):
            return AnswerGenerationResult(
                query="",
                answer="Cannot generate answer: valid Phase 9 ContextBundle is required.",
                response_status="generation_failed",
                grounded=False,
                evidence_assessment=EvidenceAssessment(
                    groundedness_status="unverified_due_to_failure",
                    insufficient_evidence=True,
                ),
                escalation=EscalationRecommendation(
                    recommended=self.enable_escalation_hints,
                    reason="Internal pipeline validation failure.",
                    suggested_channel="engineering_support",
                ),
                degraded_mode=True,
                errors=[
                    GenerationErrorDetail(
                        code="INVALID_CONTEXT_BUNDLE",
                        stage="validation",
                        message="AnswerGenerator expected a Phase 9 ContextBundle instance.",
                    )
                ],
                success=False,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        norm_query = context_bundle.normalized_query or context_bundle.query
        secrets = _active_router_secrets(self.llm_router)
        errors: List[GenerationErrorDetail] = [
            GenerationErrorDetail(
                code=e.code,
                stage="orchestration",
                category=e.category,
                message=sanitize_error_text(e.message, secrets),
            )
            for e in context_bundle.errors
        ]
        injection_warnings = [
            f"Prompt-injection directive neutralized in evidence {ev.evidence_id} ({ev.citation_id})."
            for ev in context_bundle.selected_evidence
            if ev.injection_detected
        ]
        contradictions_out = [ind.model_dump() for ind in context_bundle.contradiction_indicators]

        # E. Ambiguous query -> preserve Phase 7 / Phase 9 clarification flow directly
        if context_bundle.needs_clarification or (
            query_analysis is not None and query_analysis.needs_clarification
        ):
            clar_reason = (
                context_bundle.clarification_reason
                or (query_analysis.clarification_reason if query_analysis else None)
                or "Your question is ambiguous across UpToSkills products or modules."
            )
            clar_qs = list(
                context_bundle.clarification_questions
                or (query_analysis.clarification_questions if query_analysis else [])
            )
            q_hint = f" {' '.join(clar_qs)}" if clar_qs else ""
            ans = f"Clarification is needed before I can give an accurate answer: {clar_reason}{q_hint}".strip()
            return AnswerGenerationResult(
                query=context_bundle.query,
                normalized_query=norm_query,
                answer=ans,
                response_status="clarification_required",
                grounded=True,
                evidence_assessment=self._build_assessment(
                    groundedness="clarification_needed",
                    context_bundle=context_bundle,
                    query_analysis=query_analysis,
                    citations=[],
                ),
                needs_clarification=True,
                clarification_reason=clar_reason,
                clarification_questions=clar_qs,
                contradictions=contradictions_out,
                limitations=[clar_reason],
                injection_warnings=injection_warnings,
                degraded_mode=context_bundle.degraded_mode,
                errors=errors,
                success=True,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        has_auth_error = any(e.category == "auth" or e.code in AUTH_DENIAL_ERROR_CODES for e in errors)
        allowed_owner_user_id: Optional[str] = None
        internops_scope_authorized = False
        if auth_context is not None:
            try:
                verified_auth = validate_trusted_auth(auth_context)
                allowed_owner_user_id = verified_auth.user_id
                internops_scope_authorized = resolve_auth_scope(verified_auth) == "internops"
            except (AuthenticationError, AuthorizationError) as exc:
                has_auth_error = True
                errors.append(
                    GenerationErrorDetail(
                        code="MISSING_AUTH_CONTEXT",
                        stage="validation",
                        category="auth",
                        message=sanitize_error_text(str(exc), secrets),
                    )
                )

        effective_enforce_internops = (
            enforce_upload_ownership
            if enforce_internops_auth is None
            else bool(enforce_internops_auth)
        )
        exclude_private_internops = has_auth_error or (
            effective_enforce_internops and not internops_scope_authorized
        )
        blocked_counts: Dict[str, int] = {}
        context_bundle, blocked_total = _filter_authorized_context_bundle(
            context_bundle,
            exclude_uploaded=has_auth_error,
            allowed_owner_user_id=allowed_owner_user_id,
            enforce_upload_ownership=enforce_upload_ownership,
            exclude_private_internops=exclude_private_internops,
            out_blocked=blocked_counts,
        )
        blocked_uploads = blocked_counts.get("uploads", 0)
        blocked_internops = blocked_counts.get("internops", 0)
        if blocked_total > 0:
            has_auth_error = True
            if blocked_uploads > 0 and not any(
                e.code in ("MISSING_AUTH_CONTEXT", "UNAUTHORIZED_DOCUMENT") for e in errors
            ):
                errors.append(
                    GenerationErrorDetail(
                        code="UNAUTHORIZED_DOCUMENT",
                        stage="validation",
                        category="auth",
                        message="Unauthorized uploaded document evidence blocked by fail-closed ownership enforcement.",
                    )
                )
            if blocked_internops > 0 and not any(
                e.code in ("MISSING_AUTH_CONTEXT", "UNAUTHORIZED_INTERNOPS", "AUTH_REQUIRED") for e in errors
            ):
                errors.append(
                    GenerationErrorDetail(
                        code="UNAUTHORIZED_INTERNOPS",
                        stage="validation",
                        category="auth",
                        message="Restricted InternOps evidence requires verified authentication context.",
                    )
                )

        retrieved_sources = _build_retrieved_sources(context_bundle)
        contradictions_out = [ind.model_dump() for ind in context_bundle.contradiction_indicators]
        injection_warnings = [
            f"Prompt-injection directive neutralized in evidence {ev.evidence_id} ({ev.citation_id})."
            for ev in context_bundle.selected_evidence
            if ev.injection_detected
        ]

        # F. Out-of-domain query with zero retrieved uploaded/KB evidence -> explicit boundary refusal
        # Never mask an upload auth denial or explicit uploaded_documents query as out-of-domain.
        if (
            query_analysis is not None
            and not query_analysis.is_in_domain
            and context_bundle.evidence_count == 0
            and not has_auth_error
            and context_bundle.retrieval_scope != "uploaded_documents"
        ):
            msg = (
                "This question appears outside the UpToSkills platform scope and does not match "
                "any verified uploaded documents. I can only answer questions about UpToSkills "
                "features/documentation or your uploaded files."
            )
            return AnswerGenerationResult(
                query=context_bundle.query,
                normalized_query=norm_query,
                answer=msg,
                response_status="out_of_domain",
                grounded=True,
                evidence_assessment=self._build_assessment(
                    groundedness="out_of_domain",
                    context_bundle=context_bundle,
                    query_analysis=query_analysis,
                    citations=[],
                ),
                limitations=["Query classified out-of-domain with zero matching evidence."],
                injection_warnings=injection_warnings,
                degraded_mode=context_bundle.degraded_mode,
                errors=errors,
                success=True,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # B & D. Insufficient or empty evidence -> abstain honestly without guessing
        if context_bundle.evidence_count == 0 or context_bundle.insufficient_evidence:
            reason = (
                context_bundle.insufficient_reason
                or "No verified evidence was retrieved or retained to answer this question."
            )
            if has_auth_error:
                internops_denied = blocked_internops > 0 or (
                    blocked_uploads == 0
                    and (
                        any(e.code == "UNAUTHORIZED_INTERNOPS" for e in errors)
                        or context_bundle.retrieval_scope == "platform_knowledge_base"
                    )
                )
                if internops_denied:
                    ans = (
                        "I cannot access the requested authenticated InternOps information because "
                        "verified authorization is required, and no confirmed answer can be generated."
                    )
                else:
                    ans = (
                        "I cannot access the requested uploaded documents because verified authorization "
                        "is required, and no confirmed answer can be generated."
                    )
            else:
                ans = (
                    "I cannot confirm this from the available verified documentation or uploaded "
                    f"files. {reason}"
                ).strip()

            return AnswerGenerationResult(
                query=context_bundle.query,
                normalized_query=norm_query,
                answer=ans,
                response_status="insufficient_evidence",
                grounded=False,
                evidence_assessment=self._build_assessment(
                    groundedness="insufficient",
                    context_bundle=context_bundle,
                    query_analysis=query_analysis,
                    citations=[],
                ),
                contradictions=contradictions_out,
                escalation=EscalationRecommendation(
                    recommended=self.enable_escalation_hints and not has_auth_error,
                    reason=reason if self.enable_escalation_hints else None,
                    suggested_channel="uptoskills_support" if (self.enable_escalation_hints and not has_auth_error) else None,
                ),
                limitations=[reason],
                injection_warnings=injection_warnings,
                degraded_mode=context_bundle.degraded_mode,
                errors=errors,
                success=not context_bundle.degraded_mode,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # Assemble hardened prompt bounded by configured token budget
        built_prompt = self.prompt_manager.build_generation_prompt(
            context_bundle=context_bundle,
            evaluation_result=evaluation_result,
            query_analysis=query_analysis,
            max_prompt_tokens=max_prompt_tokens,
            max_answer_tokens=max_answer_tokens,
        )

        # G / H / I. Invoke configured FallbackLLMRouter (Primary -> Fallbacks)
        router_res = self.llm_router.generate(built_prompt.request)
        if not router_res.success or router_res.parsed_json is None:
            err_cat = router_res.routing.final_error_category or "llm_failure"
            err_msg = _summarize_provider_error(router_res.routing.final_error_message, secrets)
            errors.append(
                GenerationErrorDetail(
                    code="GENERATION_PROVIDERS_FAILED",
                    stage="llm_generation",
                    category=err_cat,
                    message=err_msg,
                )
            )
            return AnswerGenerationResult(
                query=context_bundle.query,
                normalized_query=norm_query,
                answer=(
                    "Answer generation is currently unavailable because the configured language model "
                    "providers did not succeed. Verified retrieved source references remain preserved "
                    "below without generating an unverified answer."
                ),
                response_status="generation_failed",
                grounded=False,
                citations=[],
                retrieved_sources=retrieved_sources,
                source_metadata=_source_metadata_from_references(
                    retrieved_sources,
                    provenance_role="retrieved_evidence_before_failure",
                ),
                evidence_assessment=self._build_assessment(
                    groundedness="unverified_due_to_failure",
                    context_bundle=context_bundle,
                    query_analysis=query_analysis,
                    citations=[],
                ),
                contradictions=contradictions_out,
                escalation=EscalationRecommendation(
                    recommended=self.enable_escalation_hints,
                    reason="Primary and fallback LLM providers unavailable.",
                    suggested_channel="engineering_support" if self.enable_escalation_hints else None,
                ),
                provider_metadata=router_res.routing,
                limitations=[
                    "LLM generation failed across configured providers; no speculative answer was produced."
                ],
                injection_warnings=injection_warnings,
                token_estimate=built_prompt.prompt_token_estimate,
                degraded_mode=True,
                errors=errors,
                success=False,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        try:
            clean_answer, validated_cits, rejected_ids, limitations, val_warnings = (
                self.validator.validate_and_ground(
                    raw_payload=router_res.parsed_json,
                    raw_text=router_res.content,
                    context_bundle=context_bundle,
                    included_citation_ids=built_prompt.included_citation_ids,
                    extra_secrets=secrets,
                    allow_private_internops=not exclude_private_internops,
                )
            )
        except ValueError as schema_exc:
            errors.append(
                GenerationErrorDetail(
                    code="INVALID_RESPONSE_SCHEMA",
                    stage="validation",
                    category="malformed_response",
                    message=sanitize_error_text(str(schema_exc), secrets),
                )
            )
            return AnswerGenerationResult(
                query=context_bundle.query,
                normalized_query=norm_query,
                answer=(
                    "Answer generation returned an invalid response structure and could not be verified. "
                    "Verified retrieved source references remain preserved below without generating an "
                    "unverified answer."
                ),
                response_status="generation_failed",
                grounded=False,
                citations=[],
                retrieved_sources=retrieved_sources,
                source_metadata=_source_metadata_from_references(
                    retrieved_sources,
                    provenance_role="retrieved_evidence_before_failure",
                ),
                evidence_assessment=self._build_assessment(
                    groundedness="unverified_due_to_failure",
                    context_bundle=context_bundle,
                    query_analysis=query_analysis,
                    citations=[],
                ),
                contradictions=contradictions_out,
                escalation=EscalationRecommendation(
                    recommended=self.enable_escalation_hints,
                    reason="LLM returned malformed or incomplete structured output.",
                    suggested_channel="engineering_support" if self.enable_escalation_hints else None,
                ),
                provider_metadata=router_res.routing,
                limitations=[
                    "LLM returned malformed or incomplete structured JSON; no speculative answer was produced."
                ],
                injection_warnings=injection_warnings,
                token_estimate=built_prompt.prompt_token_estimate,
                degraded_mode=True,
                errors=errors,
                success=False,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        for vw in val_warnings:
            errors.append(
                GenerationErrorDetail(
                    code="CITATION_REJECTED",
                    stage="citation_validation",
                    category="citation_validation",
                    message=vw,
                )
            )

        if built_prompt.budget_clipped and built_prompt.omitted_citation_ids:
            limitations.append(
                f"Prompt token budget omitted lower-ranked evidence unit(s): "
                f"{', '.join(built_prompt.omitted_citation_ids)}."
            )

        if context_bundle.degraded_mode and evaluation_result is not None and evaluation_result.llm_fallback_failed:
            limitations.append(
                "Upstream Phase 9 LLM evaluation degraded to deterministic scoring before answer generation."
            )

        limitations = deduplicate_limitations(limitations)

        usage = router_res.response.usage_tokens if router_res.response else {}
        completion_toks = int(usage.get("completion_tokens", 0) or 0)
        prompt_toks = int(usage.get("prompt_tokens", 0) or 0)
        total_toks = int(usage.get("total_tokens", 0) or (built_prompt.prompt_token_estimate + completion_toks))
        gen_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        token_usage_map = {
            "prompt_tokens": prompt_toks,
            "completion_tokens": completion_toks,
            "total_tokens": total_toks,
            "prompt_token_estimate": built_prompt.prompt_token_estimate,
        }
        stage_lats = {
            "generation_ms": gen_latency_ms,
            "provider_ms": round(float(router_res.routing.total_latency_ms or 0.0), 2),
        }

        # An explicit abstention/refusal with zero verified citations must remain an
        # insufficient_evidence outcome rather than converting into answered_with_limitations.
        if not validated_cits and is_abstention_refusal_text(clean_answer):
            abst_lims = limitations or [
                "Available retrieved evidence was insufficient to confirm an answer."
            ]
            return AnswerGenerationResult(
                query=context_bundle.query,
                normalized_query=norm_query,
                answer=clean_answer,
                response_status="insufficient_evidence",
                grounded=False,
                citations=[],
                retrieved_sources=retrieved_sources,
                rejected_citation_ids=rejected_ids,
                source_metadata=_source_metadata_from_references(
                    retrieved_sources,
                    provenance_role="retrieved_evidence_without_supporting_citation",
                ),
                evidence_assessment=self._build_assessment(
                    groundedness="insufficient",
                    context_bundle=context_bundle,
                    query_analysis=query_analysis,
                    citations=[],
                ),
                contradictions=contradictions_out,
                escalation=EscalationRecommendation(
                    recommended=self.enable_escalation_hints,
                    reason="Retrieved sources did not verify an answer to this question.",
                    suggested_channel="uptoskills_support" if self.enable_escalation_hints else None,
                ),
                provider_metadata=router_res.routing,
                generation_provider=router_res.routing.selected_provider,
                generation_model=router_res.routing.selected_model,
                limitations=abst_lims,
                injection_warnings=injection_warnings,
                token_estimate=total_toks,
                token_usage=token_usage_map,
                degraded_mode=context_bundle.degraded_mode,
                errors=errors,
                success=not context_bundle.degraded_mode,
                latency_ms=gen_latency_ms,
                stage_latencies_ms=stage_lats,
            )

        has_route_lim = any(c.route_only or c.interactions_pending for c in validated_cits)
        has_conflict = bool(context_bundle.contradiction_indicators)

        response_status: ResponseStatus
        groundedness: str
        escalation = EscalationRecommendation()

        if has_conflict:
            response_status = "contradictory_evidence"
            groundedness = "conflicting"
            escalation = EscalationRecommendation(
                recommended=self.enable_escalation_hints,
                reason="Retrieved sources contain conflicting statements requiring human or support verification.",
                suggested_channel="uptoskills_support" if self.enable_escalation_hints else None,
            )
        elif has_route_lim or context_bundle.degraded_mode or limitations:
            response_status = "answered_with_limitations"
            groundedness = "partially_grounded" if (has_route_lim or context_bundle.degraded_mode) else "grounded"
            if has_route_lim and self.enable_escalation_hints:
                escalation = EscalationRecommendation(
                    recommended=False,
                    reason=None,
                    suggested_channel=None,
                )
        else:
            response_status = "answered"
            groundedness = "grounded"

        return AnswerGenerationResult(
            query=context_bundle.query,
            normalized_query=norm_query,
            answer=clean_answer,
            response_status=response_status,
            grounded=True,
            citations=validated_cits,
            retrieved_sources=retrieved_sources,
            rejected_citation_ids=rejected_ids,
            source_metadata=_source_metadata_from_references(
                validated_cits,
                provenance_role="cited_in_answer",
            ),
            evidence_assessment=self._build_assessment(
                groundedness=groundedness,
                context_bundle=context_bundle,
                query_analysis=query_analysis,
                citations=validated_cits,
            ),
            contradictions=contradictions_out,
            escalation=escalation,
            provider_metadata=router_res.routing,
            generation_provider=router_res.routing.selected_provider,
            generation_model=router_res.routing.selected_model,
            limitations=limitations,
            injection_warnings=injection_warnings,
            token_estimate=total_toks,
            token_usage=token_usage_map,
            degraded_mode=context_bundle.degraded_mode,
            errors=errors,
            success=True,
            latency_ms=gen_latency_ms,
            stage_latencies_ms=stage_lats,
        )
