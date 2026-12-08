"""
Phase 9 Context Builder (`backend/retrieval/context_builder.py`).

Consumes `EvidenceEvaluationResult`, filters irrelevant/duplicate/insufficient
entries, preserves contradictory and hybrid cross-source evidence, applies
sentence-boundary-safe token budgets, builds citation provenance maps, and
produces a JSON-serializable `ContextBundle` for downstream generation.
"""

from __future__ import annotations

import math
import re
import time
from typing import Dict, List, Optional, Set, Tuple

from backend import config as _cfg
from backend.retrieval.phase9_models import (
    CitationReference,
    ContextBuildMetrics,
    ContextBundle,
    ContextEvidence,
    ContradictionIndicator,
    EvaluatedEvidence,
    EvaluationErrorDetail,
    EvidenceEvaluationResult,
)

_PRIORITY_ORDER: Dict[str, int] = {
    "HIGHLY_RELEVANT": 0,
    "CONTRADICTORY": 1,
    "RELEVANT": 2,
    "PARTIALLY_RELEVANT": 3,
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def estimate_tokens(text: str) -> int:
    """Conservative token estimator (~4 chars per token, bounded below by word count)."""
    if not text or not text.strip():
        return 0
    char_est = math.ceil(len(text.strip()) / 4.0)
    word_est = len(text.split())
    return max(1, char_est, word_est)


def _truncate_at_sentence_boundary(text: str, max_tokens: int) -> Tuple[str, bool]:
    """
    Truncates overly large evidence ONLY at complete sentence boundaries when possible,
    appending an explicit provenance marker so partial clipping never flips meaning silently.
    """
    if estimate_tokens(text) <= max_tokens:
        return text, False

    marker = " [... truncated at sentence boundary]"
    marker_tokens = estimate_tokens(marker)
    usable_budget = max_tokens - marker_tokens
    if usable_budget < 8:
        return "", False

    sentences = _SENTENCE_SPLIT_RE.split(text.strip())
    kept: List[str] = []
    for sent in sentences:
        candidate = " ".join(kept + [sent]).strip()
        if estimate_tokens(candidate) <= usable_budget:
            kept.append(sent)
        else:
            break

    if not kept:
        # Single long sentence without punctuation; keep word boundary cleanly
        words = text.strip().split()
        max_words = max(8, int(usable_budget * 0.75))
        clipped = " ".join(words[:max_words]).rstrip(",;:")
        if len(clipped) < 20:
            return "", False
        return f"{clipped}{marker}", True

    return f"{' '.join(kept)}{marker}", True


class ContextBuilder:
    """Builds a deterministic, citation-mapped `ContextBundle` from evaluated evidence."""

    def __init__(
        self,
        *,
        max_tokens: Optional[int] = None,
        max_items: Optional[int] = None,
        hybrid_min_per_source: Optional[int] = None,
    ) -> None:
        self.max_tokens = int(_cfg.PHASE9_CONTEXT_MAX_TOKENS if max_tokens is None else max_tokens)
        self.max_items = int(_cfg.PHASE9_CONTEXT_MAX_EVIDENCE_ITEMS if max_items is None else max_items)
        self.hybrid_min_per_source = int(
            _cfg.PHASE9_HYBRID_MIN_PER_SOURCE
            if hybrid_min_per_source is None
            else hybrid_min_per_source
        )

    def _sort_usable(self, items: List[EvaluatedEvidence]) -> List[EvaluatedEvidence]:
        return sorted(
            items,
            key=lambda it: (
                _PRIORITY_ORDER.get(it.relevance_label, 9),
                -it.relevance_score,
                -(it.fusion_score if it.fusion_score is not None else 0.0),
                it.route_only,
                -float(it.freshness_score or 0.0),
                it.original_rank,
            ),
        )

    def build(
        self,
        evaluation: EvidenceEvaluationResult,
        *,
        max_tokens: Optional[int] = None,
        max_items: Optional[int] = None,
    ) -> ContextBundle:
        """Filters, balances, budgets, and maps evaluated evidence into a `ContextBundle`."""
        t0 = time.perf_counter()
        if not isinstance(evaluation, EvidenceEvaluationResult):
            return ContextBundle(
                query="",
                insufficient_evidence=True,
                insufficient_reason="Invalid input: expected EvidenceEvaluationResult.",
                success=False,
                degraded_mode=True,
                errors=[
                    EvaluationErrorDetail(
                        code="INVALID_EVALUATION_RESULT",
                        stage="context_builder",
                        message="ContextBuilder requires an EvidenceEvaluationResult instance.",
                    )
                ],
            )

        token_budget = max(32, int(self.max_tokens if max_tokens is None else max_tokens))
        item_limit = max(1, int(self.max_items if max_items is None else max_items))
        errors = list(evaluation.errors)

        filtered_irrelevant = 0
        removed_duplicate = 0
        excluded_insufficient = 0
        usable: List[EvaluatedEvidence] = []

        for it in evaluation.evaluated_items:
            if it.validation_status in ("invalid_provenance", "unauthorized_internops"):
                excluded_insufficient += 1
            elif it.relevance_label == "IRRELEVANT":
                filtered_irrelevant += 1
            elif it.relevance_label == "DUPLICATE":
                removed_duplicate += 1
            elif it.relevance_label == "INSUFFICIENT":
                excluded_insufficient += 1
            else:
                usable.append(it)

        usable_sorted = self._sort_usable(usable)
        if not usable_sorted:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return ContextBundle(
                query=evaluation.original_query,
                normalized_query=evaluation.normalized_query,
                retrieval_scope=evaluation.retrieval_scope,
                insufficient_evidence=True,
                insufficient_reason=evaluation.insufficient_reason
                or evaluation.clarification_reason
                or "No relevant non-duplicate evidence available to construct context.",
                needs_clarification=evaluation.needs_clarification,
                clarification_reason=evaluation.clarification_reason,
                clarification_questions=list(evaluation.clarification_questions),
                model_provider_metadata=evaluation.routing_metadata,
                evaluation_provider=evaluation.evaluation_provider,
                evaluation_model=evaluation.evaluation_model,
                degraded_mode=evaluation.degraded_mode,
                metrics=ContextBuildMetrics(
                    input_evidence_count=len(evaluation.evaluated_items),
                    selected_evidence_count=0,
                    filtered_irrelevant_count=filtered_irrelevant,
                    removed_duplicate_count=removed_duplicate,
                    excluded_insufficient_count=excluded_insufficient,
                    max_token_budget=token_budget,
                    evaluation_latency_ms=evaluation.evaluation_latency_ms,
                    context_build_latency_ms=elapsed_ms,
                ),
                errors=errors,
                success=False if (evaluation.degraded_mode or evaluation.needs_clarification) else True,
            )

        # Build selection queue guaranteeing multi-source balance & paired contradictions
        ordered_candidates: List[EvaluatedEvidence] = []
        seen_eids: Set[str] = set()
        hybrid_balance_enforced = False

        if self.hybrid_min_per_source > 0:
            up_pool = [it for it in usable_sorted if it.source_type == "uploaded_document"]
            kb_pool = [it for it in usable_sorted if it.source_type == "platform_knowledge_base"]
            web_pool = [it for it in usable_sorted if it.source_type == "official_website"]

            def _is_strong_secondary(it: EvaluatedEvidence) -> bool:
                return (
                    it.relevance_label in ("HIGHLY_RELEVANT", "RELEVANT", "CONTRADICTORY")
                    or it.relevance_score >= 0.36
                )

            if evaluation.retrieval_scope == "hybrid" and up_pool and kb_pool:
                hybrid_balance_enforced = True
                pools: List[List[EvaluatedEvidence]] = [up_pool, kb_pool]
                strong_web = [it for it in web_pool if _is_strong_secondary(it)]
                if strong_web:
                    pools.append(strong_web)
                for pool in pools:
                    for it in pool[: self.hybrid_min_per_source]:
                        if it.evidence_id not in seen_eids:
                            seen_eids.add(it.evidence_id)
                            ordered_candidates.append(it)
            elif web_pool:
                strong_up = [it for it in up_pool if _is_strong_secondary(it)]
                strong_kb = [it for it in kb_pool if _is_strong_secondary(it)]
                strong_web = [it for it in web_pool if _is_strong_secondary(it)]
                active_pools = [p for p in (strong_up, strong_kb, strong_web) if p]
                if len(active_pools) >= 2:
                    hybrid_balance_enforced = True
                    # Reserve balanced slots led by highest-scoring source order first.
                    active_pools.sort(
                        key=lambda pool: (
                            _PRIORITY_ORDER.get(pool[0].relevance_label, 9),
                            -pool[0].relevance_score,
                            pool[0].route_only,
                        )
                    )
                    for pool in active_pools:
                        for it in pool[: self.hybrid_min_per_source]:
                            if it.evidence_id not in seen_eids:
                                seen_eids.add(it.evidence_id)
                                ordered_candidates.append(it)

        by_id = {it.evidence_id: it for it in usable_sorted}
        for it in usable_sorted:
            if it.evidence_id not in seen_eids:
                seen_eids.add(it.evidence_id)
                ordered_candidates.append(it)
            # Ensure contradictory partner sits right beside conflicting claim before cap cuts off
            for cid in it.contradiction_refs:
                if cid in by_id and cid not in seen_eids:
                    seen_eids.add(cid)
                    ordered_candidates.append(by_id[cid])

        selected_items: List[Tuple[EvaluatedEvidence, str, bool]] = []
        used_tokens = 0
        dropped_budget = 0
        any_truncated = False

        for it in ordered_candidates:
            if len(selected_items) >= item_limit:
                dropped_budget += 1
                continue

            item_tokens = estimate_tokens(it.content)
            remaining = token_budget - used_tokens
            if item_tokens <= remaining:
                selected_items.append((it, it.content, False))
                used_tokens += item_tokens
            else:
                clipped_text, did_clip = _truncate_at_sentence_boundary(it.content, remaining)
                if clipped_text:
                    selected_items.append((it, clipped_text, did_clip))
                    used_tokens += estimate_tokens(clipped_text)
                    any_truncated = any_truncated or did_clip
                else:
                    dropped_budget += 1

        context_evidence: List[ContextEvidence] = []
        citations: List[CitationReference] = []
        source_dist: Dict[str, int] = {"uploaded_document": 0, "platform_knowledge_base": 0}
        quality_summary: Dict[str, int] = {}
        selected_ids: Set[str] = {it.evidence_id for it, _, _ in selected_items}

        for idx, (it, text_out, was_truncated) in enumerate(selected_items, start=1):
            cit_id = f"C{idx}"
            source_dist[it.source_type] = source_dist.get(it.source_type, 0) + 1
            quality_summary[it.relevance_label] = quality_summary.get(it.relevance_label, 0) + 1

            context_evidence.append(
                ContextEvidence(
                    citation_id=cit_id,
                    evidence_id=it.evidence_id,
                    source_type=it.source_type,
                    collection=it.collection,
                    document_id=it.document_id,
                    chunk_id=it.chunk_id,
                    record_id=it.record_id,
                    page_number=it.page_number,
                    filename=it.filename,
                    title=it.title,
                    content=text_out,
                    truncated=was_truncated,
                    relevance_label=it.relevance_label,
                    relevance_score=it.relevance_score,
                    original_similarity=it.original_similarity,
                    original_distance=it.original_distance,
                    original_rank=it.original_rank,
                    fusion_score=it.fusion_score,
                    route_only=it.route_only,
                    interactions_pending=it.interactions_pending,
                    limitations=list(it.limitations),
                    contradiction_refs=[r for r in it.contradiction_refs if r in selected_ids],
                    injection_detected=it.injection_detected,
                    metadata=dict(it.metadata),
                    source_url=it.source_url,
                    hostname=it.hostname,
                    published_at=it.published_at,
                    retrieved_at=it.retrieved_at,
                    cache_hit=it.cache_hit,
                    freshness_status=it.freshness_status,
                    freshness_score=it.freshness_score,
                    authority_tier=it.authority_tier,
                    validation_status=it.validation_status,
                    supporting_sources=list(it.supporting_sources),
                    supporting_evidence_refs=list(it.supporting_evidence_refs),
                )
            )
            citations.append(
                CitationReference(
                    citation_id=cit_id,
                    evidence_id=it.evidence_id,
                    source_type=it.source_type,
                    collection=it.collection,
                    document_id=it.document_id,
                    chunk_id=it.chunk_id,
                    record_id=it.record_id,
                    filename=it.filename,
                    title=it.title,
                    page_number=it.page_number,
                    source_url=it.source_url,
                    verification_level=it.verification_level,
                    route_only=it.route_only,
                    interactions_pending=it.interactions_pending,
                    limitations=list(it.limitations),
                    hostname=it.hostname,
                    published_at=it.published_at,
                    retrieved_at=it.retrieved_at,
                    cache_hit=it.cache_hit,
                    freshness_status=it.freshness_status,
                    freshness_score=it.freshness_score,
                    authority_tier=it.authority_tier,
                    validation_status=it.validation_status,
                    supporting_sources=list(it.supporting_sources),
                    supporting_evidence_refs=list(it.supporting_evidence_refs),
                )
            )

        contradictions: List[ContradictionIndicator] = []
        for pair in evaluation.contradiction_pairs:
            a_id = pair.get("evidence_id_a", "")
            b_id = pair.get("evidence_id_b", "")
            if a_id in by_id and b_id in by_id:
                contradictions.append(
                    ContradictionIndicator(
                        evidence_id_a=a_id,
                        evidence_id_b=b_id,
                        source_a=by_id[a_id].source_type,
                        source_b=by_id[b_id].source_type,
                        reason=pair.get("reason", "Conflicting facts across evidence."),
                    )
                )

        total_chars = sum(len(ce.content) for ce in context_evidence)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        metrics = ContextBuildMetrics(
            input_evidence_count=len(evaluation.evaluated_items),
            selected_evidence_count=len(context_evidence),
            filtered_irrelevant_count=filtered_irrelevant,
            removed_duplicate_count=removed_duplicate,
            excluded_insufficient_count=excluded_insufficient,
            dropped_due_to_budget_count=dropped_budget,
            estimated_tokens=used_tokens,
            max_token_budget=token_budget,
            total_chars=total_chars,
            evaluation_latency_ms=evaluation.evaluation_latency_ms,
            context_build_latency_ms=elapsed_ms,
            hybrid_balance_enforced=hybrid_balance_enforced,
        )

        # Preserve degraded failure state explicitly if LLM fallback failed
        bundle_success = bool(evaluation.evaluation_success) and len(context_evidence) > 0
        insufficient = len(context_evidence) == 0 or evaluation.insufficient_evidence

        return ContextBundle(
            query=evaluation.original_query,
            normalized_query=evaluation.normalized_query,
            retrieval_scope=evaluation.retrieval_scope,
            selected_evidence=context_evidence,
            evidence_count=len(context_evidence),
            source_distribution=source_dist,
            evidence_quality_summary=quality_summary,
            contradiction_indicators=contradictions,
            insufficient_evidence=insufficient,
            insufficient_reason=evaluation.insufficient_reason if insufficient else None,
            needs_clarification=evaluation.needs_clarification,
            clarification_reason=evaluation.clarification_reason,
            clarification_questions=list(evaluation.clarification_questions),
            citation_map=citations,
            model_provider_metadata=evaluation.routing_metadata,
            evaluation_provider=evaluation.evaluation_provider,
            evaluation_model=evaluation.evaluation_model,
            token_estimate=used_tokens,
            budget_truncated=any_truncated or dropped_budget > 0,
            degraded_mode=evaluation.degraded_mode,
            metrics=metrics,
            errors=errors,
            success=bundle_success,
        )
