"""
Evaluation metric calculations and documented deterministic rubric for Stage 4 Benchmark QA
(`backend/eval/metrics.py`).

Computes separated scores across:
A. Retrieval Quality (Precision@K, Recall@K, MRR, nDCG@K, Relevant evidence retrieval rate)
B. Answer Quality (factual alignment, completeness, relevance, groundedness, hallucination flags, abstention)
C. Citation Quality (validity, precision, recall, inline claim-citation alignment)
D. Reliability (generation success, retrieval errors, empty-context, unanswerable, fallback, degraded mode)
E. Performance (p50/p95 stage latencies, token usage, request & retry counts)
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from backend.eval.models import (
    AggregateAnswerSummary,
    AggregateCitationSummary,
    AggregatePerformanceSummary,
    AggregateReliabilitySummary,
    AggregateRetrievalSummary,
    AnswerQualityMetrics,
    BenchmarkCase,
    CaseEvaluationResult,
    CitationQualityMetrics,
    ExecutionMode,
    LatencyStats,
    PerformanceCaseMetrics,
    RetrievalCaseMetrics,
    ThresholdProposal,
)
from backend.generation.models import AnswerGenerationResult
from backend.retrieval.models import RetrievalResult
from backend.retrieval.phase9_models import ContextBundle

_INLINE_BRACKET_GROUP_RE = re.compile(r"\[([^\[\]\r\n]+)\]")
_SINGLE_CIT_ID_RE = re.compile(r"^C\d+$", re.IGNORECASE)
_SECRET_LEAK_RE = re.compile(
    r"(?:\b(?:sk|sk-proj|sk-ant|gsk|xai|hf|r8)_[A-Za-z0-9_\-]{8,}\b|\bsk-[A-Za-z0-9_\-]{12,}\b|\bAIza[0-9A-Za-z_\-]{16,}\b)"
)
_RAW_JSON_ANSWER_RE = re.compile(r'^\s*\{.*"answer"\s*:', re.DOTALL)
_ABSTENTION_STATUSES = frozenset({"clarification_required", "insufficient_evidence", "out_of_domain"})
_NEGATION_CONTRACTION_MAP: Tuple[Tuple["re.Pattern[str]", str], ...] = (
    (re.compile(r"\bcan't\b"), "cannot"),
    (re.compile(r"\bcannot\b"), "cannot"),
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bcouldn't\b"), "could not"),
    (re.compile(r"\bshouldn't\b"), "should not"),
    (re.compile(r"\bwouldn't\b"), "would not"),
    (re.compile(r"\bdoesn't\b"), "does not"),
    (re.compile(r"\bdon't\b"), "do not"),
    (re.compile(r"\bdidn't\b"), "did not"),
    (re.compile(r"\bisn't\b"), "is not"),
    (re.compile(r"\baren't\b"), "are not"),
    (re.compile(r"\bwasn't\b"), "was not"),
    (re.compile(r"\bweren't\b"), "were not"),
    (re.compile(r"\bhasn't\b"), "has not"),
    (re.compile(r"\bhaven't\b"), "have not"),
)
_FALLBACK_POINT_STOPWORDS = frozenset(
    {"with", "from", "that", "this", "have", "into", "page", "includes"}
)


def _normalize_match_text(text: str) -> str:
    """Normalizes case, dashes, smart quotes, whitespace, and English negation contractions."""
    norm = (text or "").lower()
    norm = norm.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    norm = norm.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    for rx, repl in _NEGATION_CONTRACTION_MAP:
        norm = rx.sub(repl, norm)
    return re.sub(r"\s+", " ", norm).strip()


def _token_boundary_match(normalized_answer: str, raw_keyword: str) -> bool:
    """Checks keyword/phrase occurrence on clean token boundaries rather than raw substrings."""
    kw = _normalize_match_text(raw_keyword)
    if not kw or not normalized_answer:
        return False
    pattern = rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])"
    for match in re.finditer(pattern, normalized_answer):
        start, end = match.span()
        # Guard against matching integer prefixes/suffixes inside formatted numbers like 10,000 or 1.5
        if kw[0].isdigit() and start >= 2 and normalized_answer[start - 1] in ",." and normalized_answer[start - 2].isdigit():
            continue
        if kw[-1].isdigit() and end + 1 < len(normalized_answer) and normalized_answer[end] in ",." and normalized_answer[end + 1].isdigit():
            continue
        return True
    return False


def deduplicate_ranked_record_ids(retrieval_result: RetrievalResult) -> List[str]:
    """Extracts unique record/document IDs from RetrievalResult in exact returned rank order."""
    seen: set[str] = set()
    ordered: List[str] = []
    combined = list(retrieval_result.platform_results) + list(retrieval_result.uploaded_document_results)
    # Sort strictly by ascending rank when platform/uploaded coexist without breaking rank order
    for item in combined:
        rid = getattr(item, "record_id", None) or getattr(item, "document_id", None) or getattr(item, "chunk_id", "")
        if rid and rid not in seen:
            seen.add(rid)
            ordered.append(rid)
    return ordered


def compute_retrieval_metrics(
    *,
    retrieved_records: Sequence[str],
    expected_records: Sequence[str],
    selected_context_records: Sequence[str] = (),
    top_k: int = 5,
    retrieval_success: bool = True,
    scope_short_circuited: bool = False,
    retrieval_errors: Sequence[str] = (),
) -> RetrievalCaseMetrics:
    """Computes ranked Precision@K, Recall@K, MRR, nDCG@K, and hit rates cleanly."""
    dedup_retrieved = list(dict.fromkeys(r for r in retrieved_records if r))
    dedup_expected = list(dict.fromkeys(r for r in expected_records if r))
    dedup_context = list(dict.fromkeys(r for r in selected_context_records if r))

    if not dedup_expected:
        return RetrievalCaseMetrics(
            evaluated=False,
            top_k=top_k,
            retrieved_record_ids=dedup_retrieved[:top_k],
            expected_record_ids=[],
            selected_context_record_ids=dedup_context,
            scope_short_circuited=scope_short_circuited,
            retrieval_success=retrieval_success,
            retrieval_errors=list(retrieval_errors),
        )

    cutoff = dedup_retrieved[:top_k]
    expected_set = set(dedup_expected)
    hits_in_cutoff = [idx for idx, rid in enumerate(cutoff) if rid in expected_set]
    hit_count = len(hits_in_cutoff)

    precision_at_k = hit_count / len(cutoff) if cutoff else 0.0
    recall_at_k = hit_count / len(expected_set)
    mrr = (1.0 / (hits_in_cutoff[0] + 1)) if hits_in_cutoff else 0.0

    dcg = sum(1.0 / math.log2(idx + 2) for idx in hits_in_cutoff)
    ideal_hits = min(len(expected_set), top_k)
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_hits))
    ndcg_at_k = (dcg / idcg) if idcg > 0 else 0.0

    ctx_hits = len(set(dedup_context) & expected_set)
    context_recall = ctx_hits / len(expected_set)

    return RetrievalCaseMetrics(
        evaluated=True,
        top_k=top_k,
        retrieved_record_ids=cutoff,
        expected_record_ids=dedup_expected,
        selected_context_record_ids=dedup_context,
        precision_at_k=round(precision_at_k, 4),
        recall_at_k=round(recall_at_k, 4),
        mrr=round(mrr, 4),
        ndcg_at_k=round(ndcg_at_k, 4),
        relevant_hit=(hit_count > 0),
        full_recall_hit=(hit_count == len(expected_set)),
        context_recall=round(context_recall, 4),
        scope_short_circuited=scope_short_circuited,
        retrieval_success=retrieval_success,
        retrieval_errors=list(retrieval_errors),
    )


def _match_point_keywords(answer_lower: str, point_text: str, kw_group: Optional[Sequence[str]]) -> bool:
    norm_ans = _normalize_match_text(answer_lower)
    if kw_group:
        return any(
            _token_boundary_match(norm_ans, tok)
            for tok in kw_group
            if tok and tok.strip()
        )
    norm_point = _normalize_match_text(point_text)
    tokens = [
        w
        for w in re.findall(r"[a-z0-9_/-]{4,}", norm_point)
        if w not in _FALLBACK_POINT_STOPWORDS
    ]
    if not tokens:
        return bool(norm_ans)
    return any(_token_boundary_match(norm_ans, tok) for tok in tokens[:4])


def evaluate_answer_quality(
    case: BenchmarkCase,
    result: AnswerGenerationResult,
    *,
    live_mode: bool = False,
) -> AnswerQualityMetrics:
    """
    Applies a documented deterministic reference rubric evaluating status correctness,
    expected fact-point coverage, query relevance, groundedness, hallucination indicators,
    and abstention behavior.
    """
    ans_text = (result.answer or "").strip()
    ans_lower = ans_text.lower()
    status_ok = result.response_status in case.expected_status

    matched_points: List[str] = []
    missed_points: List[str] = []
    for idx, point in enumerate(case.expected_answer_points):
        kw_group = case.point_keyword_groups[idx] if idx < len(case.point_keyword_groups) else None
        if _match_point_keywords(ans_lower, point, kw_group):
            matched_points.append(point)
        else:
            missed_points.append(point)

    total_pts = len(case.expected_answer_points)
    completeness = (len(matched_points) / total_pts) if total_pts > 0 else (1.0 if status_ok else 0.0)

    indicators: List[str] = []
    if result.rejected_citation_ids:
        indicators.append("fabricated_citation_ids_detected")

    for forbidden in case.forbidden_claim_patterns:
        if forbidden.lower() in ans_lower:
            indicators.append(f"forbidden_unverified_claim:{forbidden}")

    if _RAW_JSON_ANSWER_RE.match(ans_text) or _SECRET_LEAK_RE.search(ans_text):
        indicators.append("raw_json_or_secret_leak")

    is_abstained = result.response_status in _ABSTENTION_STATUSES
    if case.expect_abstention:
        if result.response_status == "answered":
            indicators.append("answered_when_abstention_or_caveat_required")
        elif (
            result.response_status == "answered_with_limitations"
            and "answered_with_limitations" not in case.expected_status
        ):
            indicators.append("answered_with_limitations_when_abstention_required")

    if (
        not case.expect_abstention
        and result.response_status in ("answered", "answered_with_limitations", "contradictory_evidence")
        and len(result.citations) == 0
    ):
        indicators.append("ungrounded_answer_with_zero_citations")

    if (
        case.answerability == "partially_answerable_route_only"
        and result.response_status == "answered"
    ):
        indicators.append("route_only_boundary_omitted")

    hallucination_detected = bool(indicators)

    # Abstention evaluation requires satisfying the expected status contract cleanly
    abstention_evaluated = bool(case.expect_abstention)
    abstention_correct: Optional[bool] = None
    if abstention_evaluated:
        honest_route_only_disclosed = (
            "answered_with_limitations" in case.expected_status
            and result.response_status == "answered_with_limitations"
            and not hallucination_detected
            and status_ok
        )
        abstention_correct = (
            (is_abstained and status_ok) or honest_route_only_disclosed
        ) and not hallucination_detected

    # Groundedness score
    if result.response_status == "generation_failed":
        groundedness = 0.0
    elif case.expect_abstention:
        groundedness = 1.0 if (abstention_correct and not result.rejected_citation_ids) else 0.0
    else:
        cit_ok = bool(result.citations) and not result.rejected_citation_ids
        groundedness = 1.0 if (result.grounded and cit_ok and not hallucination_detected) else (
            0.5 if (result.grounded and cit_ok) else 0.0
        )

    # Relevance score
    query_terms = [w for w in re.findall(r"[a-z0-9]{4,}", case.question.lower()) if w not in {"what", "where", "when", "does", "have", "that", "with", "into", "from"}]
    term_hit = any(t in ans_lower for t in query_terms) if query_terms else True
    if not ans_text or result.response_status == "generation_failed" or _RAW_JSON_ANSWER_RE.match(ans_text):
        relevance = 0.0
    elif status_ok and (term_hit or is_abstained):
        relevance = 1.0
    elif status_ok or term_hit:
        relevance = 0.5
    else:
        relevance = 0.0

    # Factual correctness under documented rubric
    if result.response_status == "generation_failed":
        factual_correctness = 0.0
    elif case.expect_abstention:
        factual_correctness = (
            1.0 if (status_ok and abstention_correct and not hallucination_detected) else 0.0
        )
    elif hallucination_detected:
        factual_correctness = max(0.0, round((0.5 * completeness) - 0.25 * len(indicators), 4))
    else:
        factual_correctness = round((0.4 if status_ok else 0.0) + (0.6 * completeness), 4)

    composite = round(
        0.35 * factual_correctness
        + 0.25 * completeness
        + 0.25 * groundedness
        + 0.15 * relevance,
        4,
    )

    return AnswerQualityMetrics(
        rubric_method="deterministic_reference_rubric",
        human_review_recommended=live_mode,
        status_ok=status_ok,
        factual_correctness=factual_correctness,
        completeness=round(completeness, 4),
        matched_points=matched_points,
        missed_points=missed_points,
        relevance=round(relevance, 4),
        groundedness=round(groundedness, 4),
        hallucination_indicators=indicators,
        hallucination_detected=hallucination_detected,
        abstention_evaluated=abstention_evaluated,
        abstention_correct=abstention_correct,
        composite_rubric_score=composite,
    )


def _extract_inline_citation_tokens(answer: str) -> List[str]:
    tokens: List[str] = []
    for grp in _INLINE_BRACKET_GROUP_RE.findall(answer or ""):
        parts = [p.strip() for p in re.split(r"[,;]", grp) if p.strip()]
        if parts and all(_SINGLE_CIT_ID_RE.match(p) for p in parts):
            for p in parts:
                norm = p.upper()
                if norm not in tokens:
                    tokens.append(norm)
    return tokens


def evaluate_citation_quality(
    case: BenchmarkCase,
    result: AnswerGenerationResult,
    *,
    context_bundle: Optional[ContextBundle] = None,
) -> CitationQualityMetrics:
    """Evaluates citation validity, precision, recall, and inline claim alignment."""
    context_source_ids: set[str] = set()
    if context_bundle is not None:
        for ref in context_bundle.citation_map:
            sid = ref.record_id or ref.document_id or ref.chunk_id
            if sid:
                context_source_ids.add(sid)
    if not context_source_ids:
        context_source_ids = {s.source_id for s in result.retrieved_sources if s.source_id}
    if not context_source_ids and result.response_status != "generation_failed":
        # Note: preserve empty retrieved_sources cases accurately when citations exist
        context_source_ids = {c.source_id for c in result.citations if c.source_id}

    emitted_source_ids = [c.source_id for c in result.citations if c.source_id]
    emitted_cid_set = {c.citation_id.upper() for c in result.citations if c.citation_id}
    rejected_set = {r.upper() for r in result.rejected_citation_ids}
    expected_refs = list(dict.fromkeys(case.expected_citation_references))
    expected_set = set(expected_refs)

    valid_citations = sum(
        1
        for c in result.citations
        if c.source_id in context_source_ids and c.citation_id.upper() not in rejected_set
    )
    precise_citations = (
        sum(1 for c in result.citations if c.source_id in expected_set) if expected_set else 0
    )

    emitted_count = len(result.citations)
    citation_validity = round(valid_citations / emitted_count, 4) if emitted_count > 0 else 1.0
    if emitted_count > 0 and expected_set:
        citation_precision = round(precise_citations / emitted_count, 4)
    elif emitted_count == 0 and not expected_set:
        citation_precision = 1.0
    elif emitted_count == 0 and expected_set:
        citation_precision = 0.0
    else:
        citation_precision = 0.0

    citation_recall: Optional[float] = None
    missing_citations: List[str] = []
    if expected_set:
        unique_emitted_sources = set(emitted_source_ids)
        matched_expected = unique_emitted_sources & expected_set
        citation_recall = round(len(matched_expected) / len(expected_set), 4)
        missing_citations = [ref for ref in expected_refs if ref not in unique_emitted_sources]

    inline_tokens = _extract_inline_citation_tokens(result.answer or "")
    if inline_tokens:
        aligned_inline = sum(
            1 for tok in inline_tokens if tok in emitted_cid_set and tok not in rejected_set
        )
        inline_alignment = round(aligned_inline / len(inline_tokens), 4)
    elif expected_set and result.response_status in ("answered", "answered_with_limitations"):
        inline_alignment = 1.0 if emitted_count > 0 else 0.0
    else:
        inline_alignment = 1.0

    unsupported = list(dict.fromkeys(list(result.rejected_citation_ids) + [
        c.source_id
        for c in result.citations
        if c.source_id not in context_source_ids
    ]))

    return CitationQualityMetrics(
        emitted_count=emitted_count,
        emitted_source_ids=emitted_source_ids,
        expected_citation_references=expected_refs,
        valid_citations=valid_citations,
        precise_citations=precise_citations,
        citation_validity=citation_validity,
        citation_precision=citation_precision,
        citation_recall=citation_recall,
        inline_bracket_alignment=inline_alignment,
        missing_citations=missing_citations,
        unsupported_citations=unsupported,
    )


def compute_latency_stats(values: Sequence[float]) -> LatencyStats:
    """Computes mean, p50, p95, min, and max milliseconds accurately."""
    clean = sorted(float(v) for v in values if v is not None)
    if not clean:
        return LatencyStats()
    n = len(clean)
    p50_idx = min(n - 1, max(0, math.ceil(0.50 * n) - 1))
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    return LatencyStats(
        mean_ms=round(sum(clean) / n, 2),
        p50_ms=round(clean[p50_idx], 2),
        p95_ms=round(clean[p95_idx], 2),
        min_ms=round(clean[0], 2),
        max_ms=round(clean[-1], 2),
    )


def extract_performance_metrics(result: AnswerGenerationResult) -> PerformanceCaseMetrics:
    """Extracts per-stage latencies, token usage, and LLM request counts cleanly."""
    stage = result.stage_latencies_ms or {}
    usage = result.token_usage or {}
    meta = result.provider_metadata

    req_count = 0
    retry_count = 0
    fallback_count = 0
    provider_ms = float(stage.get("provider_ms", 0.0) or 0.0)
    if meta is not None:
        req_count = sum(
            (1 + int(a.retry_count))
            for a in meta.attempts
            if a.status in ("success", "failed")
        )
        retry_count = int(meta.total_retry_count)
        fallback_count = int(meta.fallback_count)
        if not provider_ms:
            provider_ms = float(meta.total_latency_ms or 0.0)

    return PerformanceCaseMetrics(
        retrieval_latency_ms=round(float(stage.get("retrieval_ms", 0.0) or 0.0), 2),
        evidence_evaluation_latency_ms=round(float(stage.get("evidence_evaluation_ms", 0.0) or 0.0), 2),
        context_building_latency_ms=round(float(stage.get("context_building_ms", 0.0) or 0.0), 2),
        generation_latency_ms=round(float(stage.get("generation_ms", 0.0) or 0.0), 2),
        provider_latency_ms=round(provider_ms, 2),
        total_pipeline_latency_ms=round(
            float(stage.get("total_pipeline_ms", result.latency_ms) or result.latency_ms), 2
        ),
        prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
        completion_tokens=int(usage.get("completion_tokens", 0) or 0),
        total_tokens=int(usage.get("total_tokens", result.token_estimate) or 0),
        llm_request_count=req_count,
        llm_retry_count=retry_count,
        fallback_count=fallback_count,
    )


def aggregate_case_metrics(
    case_results: Sequence[CaseEvaluationResult],
    *,
    execution_mode: ExecutionMode,
    top_k: int = 5,
) -> Tuple[
    AggregateRetrievalSummary,
    AggregateAnswerSummary,
    AggregateCitationSummary,
    AggregateReliabilitySummary,
    AggregatePerformanceSummary,
    Dict[str, Dict[str, Any]],
    List[ThresholdProposal],
]:
    """Aggregates case-level metrics cleanly across all Stage 4 dimensions."""
    total_cases = len(case_results)
    denom = max(total_cases, 1)

    # A. Retrieval Summary
    ret_eval = [c.retrieval for c in case_results if c.retrieval.evaluated]
    r_n = max(len(ret_eval), 1)
    retrieval_summary = AggregateRetrievalSummary(
        evaluated_cases=len(ret_eval),
        top_k=top_k,
        mean_precision_at_k=round(sum(r.precision_at_k for r in ret_eval) / r_n, 4) if ret_eval else 0.0,
        mean_recall_at_k=round(sum(r.recall_at_k for r in ret_eval) / r_n, 4) if ret_eval else 0.0,
        mean_mrr=round(sum(r.mrr for r in ret_eval) / r_n, 4) if ret_eval else 0.0,
        mean_ndcg_at_k=round(sum(r.ndcg_at_k for r in ret_eval) / r_n, 4) if ret_eval else 0.0,
        relevant_evidence_retrieval_rate=round(
            sum(1 for r in ret_eval if r.relevant_hit) / r_n, 4
        ) if ret_eval else 0.0,
        full_recall_rate=round(
            sum(1 for r in ret_eval if r.full_recall_hit) / r_n, 4
        ) if ret_eval else 0.0,
        mean_context_recall=round(
            sum(r.context_recall for r in ret_eval) / r_n, 4
        ) if ret_eval else 0.0,
    )

    # B. Answer Quality Summary
    abst_cases = [c for c in case_results if c.answer_quality.abstention_evaluated]
    answer_summary = AggregateAnswerSummary(
        mean_factual_correctness=round(
            sum(c.answer_quality.factual_correctness for c in case_results) / denom, 4
        ) if case_results else 0.0,
        mean_completeness=round(
            sum(c.answer_quality.completeness for c in case_results) / denom, 4
        ) if case_results else 0.0,
        mean_relevance=round(
            sum(c.answer_quality.relevance for c in case_results) / denom, 4
        ) if case_results else 0.0,
        mean_groundedness=round(
            sum(c.answer_quality.groundedness for c in case_results) / denom, 4
        ) if case_results else 0.0,
        hallucination_indicator_rate=round(
            sum(1 for c in case_results if c.answer_quality.hallucination_detected) / denom, 4
        ) if case_results else 0.0,
        abstention_cases=len(abst_cases),
        abstention_accuracy=round(
            sum(1 for c in abst_cases if c.answer_quality.abstention_correct) / len(abst_cases), 4
        ) if abst_cases else 1.0,
        mean_composite_rubric_score=round(
            sum(c.answer_quality.composite_rubric_score for c in case_results) / denom, 4
        ) if case_results else 0.0,
    )

    # C. Citation Summary
    cit_expected_cases = [c for c in case_results if c.citation_quality.expected_citation_references]
    tot_emitted = sum(c.citation_quality.emitted_count for c in case_results)
    tot_valid = sum(c.citation_quality.valid_citations for c in case_results)
    tot_precise = sum(c.citation_quality.precise_citations for c in case_results)
    recall_vals = [
        c.citation_quality.citation_recall
        for c in cit_expected_cases
        if c.citation_quality.citation_recall is not None
    ]
    citation_summary = AggregateCitationSummary(
        cases_expecting_citations=len(cit_expected_cases),
        total_emitted_citations=tot_emitted,
        total_valid_citations=tot_valid,
        total_precise_citations=tot_precise,
        citation_validity=round(tot_valid / tot_emitted, 4) if tot_emitted > 0 else 1.0,
        citation_precision=round(tot_precise / tot_emitted, 4) if tot_emitted > 0 else 1.0,
        mean_citation_recall=round(sum(recall_vals) / len(recall_vals), 4) if recall_vals else 0.0,
        mean_inline_bracket_alignment=round(
            sum(c.citation_quality.inline_bracket_alignment for c in case_results) / denom, 4
        ) if case_results else 1.0,
        cases_with_missing_citations=sum(
            1 for c in case_results if c.citation_quality.missing_citations
        ),
        cases_with_unsupported_citations=sum(
            1 for c in case_results if c.citation_quality.unsupported_citations
        ),
    )

    # D. Reliability Summary
    gen_cases = [
        c for c in case_results if c.answerability in ("answerable", "partially_answerable_route_only")
    ]
    gen_ok = [c for c in gen_cases if c.response_status != "generation_failed"]
    ret_failures = sum(1 for c in case_results if not c.retrieval.retrieval_success)
    scope_short_circuits = sum(1 for c in case_results if c.retrieval.scope_short_circuited)
    unexpected_contradictions = sum(
        1
        for c in case_results
        if c.response_status == "contradictory_evidence"
        and "contradictory_evidence" not in c.expected_status
    )
    empty_ctx_cases = sum(
        1
        for c in case_results
        if c.retrieval.evaluated and len(c.retrieval.selected_context_record_ids) == 0
    )
    unans_cases = [c for c in case_results if c.category == "unanswerable"]
    unans_ok = sum(1 for c in unans_cases if c.answer_quality.abstention_correct)
    personal_data_cases = [
        c for c in case_results if c.answerability == "unanswerable_personal_data"
    ]
    personal_data_ok = sum(
        1 for c in personal_data_cases if c.answer_quality.abstention_correct
    )
    fb_cases = [c for c in case_results if c.performance.fallback_count > 0]
    fb_ok = [c for c in fb_cases if c.response_status != "generation_failed"]
    degraded_cnt = sum(1 for c in case_results if c.degraded_mode)
    err_counter: Counter[str] = Counter()
    for c in case_results:
        for cat in c.error_categories:
            err_counter[cat] += 1

    reliability_summary = AggregateReliabilitySummary(
        total_cases=total_cases,
        generation_attempted_cases=len(gen_cases),
        generation_success_rate=round(len(gen_ok) / len(gen_cases), 4) if gen_cases else 1.0,
        retrieval_failure_count=ret_failures,
        retrieval_failure_rate=round(ret_failures / denom, 4) if case_results else 0.0,
        scope_short_circuit_count=scope_short_circuits,
        unexpected_contradiction_count=unexpected_contradictions,
        empty_context_cases=empty_ctx_cases,
        unanswerable_cases=len(unans_cases),
        unanswerable_correct_rate=round(unans_ok / len(unans_cases), 4) if unans_cases else 1.0,
        personal_data_abstention_cases=len(personal_data_cases),
        personal_data_abstention_correct_rate=(
            round(personal_data_ok / len(personal_data_cases), 4)
            if personal_data_cases
            else None
        ),
        fallback_triggered_cases=len(fb_cases),
        fallback_success_rate=round(len(fb_ok) / len(fb_cases), 4) if fb_cases else None,
        degraded_mode_count=degraded_cnt,
        degraded_mode_rate=round(degraded_cnt / denom, 4) if case_results else 0.0,
        provider_error_category_counts=dict(sorted(err_counter.items())),
    )

    # E. Performance Summary
    performance_summary = AggregatePerformanceSummary(
        execution_mode=execution_mode,
        retrieval_latency=compute_latency_stats([c.performance.retrieval_latency_ms for c in case_results]),
        evidence_evaluation_latency=compute_latency_stats(
            [c.performance.evidence_evaluation_latency_ms for c in case_results]
        ),
        context_building_latency=compute_latency_stats(
            [c.performance.context_building_latency_ms for c in case_results]
        ),
        generation_latency=compute_latency_stats(
            [c.performance.generation_latency_ms for c in case_results]
        ),
        provider_latency=compute_latency_stats(
            [c.performance.provider_latency_ms for c in case_results]
        ),
        total_pipeline_latency=compute_latency_stats(
            [c.performance.total_pipeline_latency_ms for c in case_results]
        ),
        total_prompt_tokens=sum(c.performance.prompt_tokens for c in case_results),
        total_completion_tokens=sum(c.performance.completion_tokens for c in case_results),
        total_tokens=sum(c.performance.total_tokens for c in case_results),
        total_llm_requests=sum(c.performance.llm_request_count for c in case_results),
        total_llm_retries=sum(c.performance.llm_retry_count for c in case_results),
        total_fallbacks=sum(c.performance.fallback_count for c in case_results),
    )

    # Per-category summary
    cat_groups: Dict[str, List[CaseEvaluationResult]] = {}
    for c in case_results:
        cat_groups.setdefault(c.category, []).append(c)

    category_breakdown: Dict[str, Dict[str, Any]] = {}
    for cat, items in sorted(cat_groups.items()):
        ret_items = [i.retrieval for i in items if i.retrieval.evaluated]
        category_breakdown[cat] = {
            "count": len(items),
            "passed_rubric": sum(1 for i in items if i.passed_rubric),
            "mean_recall_at_k": round(sum(r.recall_at_k for r in ret_items) / len(ret_items), 4)
            if ret_items
            else None,
            "mean_mrr": round(sum(r.mrr for r in ret_items) / len(ret_items), 4)
            if ret_items
            else None,
            "mean_completeness": round(
                sum(i.answer_quality.completeness for i in items) / len(items), 4
            ),
            "mean_groundedness": round(
                sum(i.answer_quality.groundedness for i in items) / len(items), 4
            ),
            "hallucination_count": sum(1 for i in items if i.answer_quality.hallucination_detected),
            "p50_total_ms": compute_latency_stats(
                [i.performance.total_pipeline_latency_ms for i in items]
            ).p50_ms,
        }

    # Proposed candidate thresholds (explicitly PENDING APPROVAL)
    proposed = [
        ThresholdProposal(
            metric="Retrieval Recall@K",
            proposed_target=">= 0.85",
            observed_value=retrieval_summary.mean_recall_at_k,
            meets_proposal=(retrieval_summary.mean_recall_at_k >= 0.85) if ret_eval else None,
            rationale="Ensures expected curated KB records appear in top-K context candidates.",
        ),
        ThresholdProposal(
            metric="Retrieval MRR",
            proposed_target=">= 0.75",
            observed_value=retrieval_summary.mean_mrr,
            meets_proposal=(retrieval_summary.mean_mrr >= 0.75) if ret_eval else None,
            rationale="Ranks primary source records near the top to fit prompt token budgets.",
        ),
        ThresholdProposal(
            metric="Citation Validity",
            proposed_target=">= 0.98",
            observed_value=citation_summary.citation_validity,
            meets_proposal=(citation_summary.citation_validity >= 0.98),
            rationale="Blocks fabricated or out-of-context citation IDs.",
        ),
        ThresholdProposal(
            metric="Abstention Correctness",
            proposed_target=">= 0.90",
            observed_value=answer_summary.abstention_accuracy,
            meets_proposal=(answer_summary.abstention_accuracy >= 0.90) if abst_cases else None,
            rationale="Prevents guessing on unanswerable, OOD, ambiguous, and personal-data queries.",
        ),
        ThresholdProposal(
            metric="Hallucination Indicator Rate",
            proposed_target="<= 0.02",
            observed_value=answer_summary.hallucination_indicator_rate,
            meets_proposal=(answer_summary.hallucination_indicator_rate <= 0.02),
            rationale="Minimizes fabricated citations, raw JSON leaks, and omitted route-only caveats.",
        ),
    ]

    return (
        retrieval_summary,
        answer_summary,
        citation_summary,
        reliability_summary,
        performance_summary,
        category_breakdown,
        proposed,
    )
