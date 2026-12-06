"""
Typed Pydantic data models for Stage 4 — Benchmark QA Evaluation (`backend/eval`).

Maintains strict separation between:
- offline deterministic benchmarking (`offline_mocked`)
- bounded opt-in live evaluation (`live_real_api`)
- retrieval quality vs provider generation performance
- proposed unapproved quality thresholds vs objective observations
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, model_validator

from backend.generation.models import ResponseStatus
from backend.retrieval.models import RequestedScope

QueryCategory = Literal[
    "direct_factual",
    "multi_step",
    "student_dashboard_internship",
    "internops",
    "faq_guidance",
    "ambiguous_incomplete",
    "unanswerable",
    "multi_evidence",
]

AnswerabilityStatus = Literal[
    "answerable",
    "partially_answerable_route_only",
    "ambiguous_clarification",
    "unanswerable_insufficient",
    "unanswerable_out_of_domain",
    "unanswerable_personal_data",
]

DifficultyLevel = Literal["easy", "medium", "hard"]

ExecutionMode = Literal["offline_mocked", "live_real_api"]


class BenchmarkCase(BaseModel):
    """Single versioned benchmark question backed by inspected KB records."""

    question_id: str = Field(min_length=3)
    question: str = Field(min_length=3)
    category: QueryCategory
    difficulty: DifficultyLevel = "medium"
    answerability: AnswerabilityStatus
    expected_status: List[ResponseStatus] = Field(min_length=1)
    expected_answer_points: List[str] = Field(default_factory=list)
    point_keyword_groups: List[List[str]] = Field(default_factory=list)
    forbidden_claim_patterns: List[str] = Field(default_factory=list)
    reference_answer: str = ""
    expected_record_ids: List[str] = Field(default_factory=list)
    expected_citation_references: List[str] = Field(default_factory=list)
    requested_scope: RequestedScope = "platform_knowledge_base"
    top_k: int = Field(default=5, ge=1, le=20)
    expect_abstention: bool = False
    requires_clarification: bool = False
    mock_llm_response: Optional[Dict[str, Any]] = None
    evaluation_notes: str = ""
    coverage_gaps: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_case_contract(self) -> "BenchmarkCase":
        if self.answerability in ("answerable", "partially_answerable_route_only"):
            if not self.expected_record_ids:
                raise ValueError(
                    f"Case {self.question_id} ({self.answerability}) requires expected_record_ids."
                )
            if not self.expected_answer_points:
                raise ValueError(
                    f"Case {self.question_id} ({self.answerability}) requires expected_answer_points."
                )
        if self.point_keyword_groups and len(self.point_keyword_groups) != len(
            self.expected_answer_points
        ):
            raise ValueError(
                f"Case {self.question_id}: point_keyword_groups length ({len(self.point_keyword_groups)}) "
                f"must match expected_answer_points length ({len(self.expected_answer_points)})."
            )
        return self


class BenchmarkDataset(BaseModel):
    """Versioned Stage 4 Benchmark Dataset container with structural integrity validation."""

    dataset_name: str
    version: str
    schema_version: str = "1.0.0"
    kb_source: str
    kb_version: str = "0.4.0"
    created_date: str
    methodology_note: str = ""
    coverage_gaps_summary: List[str] = Field(default_factory=list)
    cases: List[BenchmarkCase] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> "BenchmarkDataset":
        seen: set[str] = set()
        dups: List[str] = []
        for c in self.cases:
            if c.question_id in seen:
                dups.append(c.question_id)
            seen.add(c.question_id)
        if dups:
            raise ValueError(f"Duplicate benchmark question_id(s): {dups}")
        return self


class RetrievalCaseMetrics(BaseModel):
    """Retrieval quality scores evaluated at ranked unique record level."""

    evaluated: bool = False
    top_k: int = 5
    retrieved_record_ids: List[str] = Field(default_factory=list)
    expected_record_ids: List[str] = Field(default_factory=list)
    selected_context_record_ids: List[str] = Field(default_factory=list)
    precision_at_k: float = 0.0
    recall_at_k: float = 0.0
    mrr: float = 0.0
    ndcg_at_k: float = 0.0
    relevant_hit: bool = False
    full_recall_hit: bool = False
    context_recall: float = 0.0
    scope_short_circuited: bool = False
    retrieval_success: bool = True
    retrieval_errors: List[str] = Field(default_factory=list)


class AnswerQualityMetrics(BaseModel):
    """Deterministic rubric evaluation of answer correctness, completeness, and hallucinations."""

    rubric_method: str = "deterministic_reference_rubric"
    human_review_recommended: bool = False
    status_ok: bool = False
    factual_correctness: float = 0.0
    completeness: float = 0.0
    matched_points: List[str] = Field(default_factory=list)
    missed_points: List[str] = Field(default_factory=list)
    relevance: float = 0.0
    groundedness: float = 0.0
    hallucination_indicators: List[str] = Field(default_factory=list)
    hallucination_detected: bool = False
    abstention_evaluated: bool = False
    abstention_correct: Optional[bool] = None
    composite_rubric_score: float = 0.0


class CitationQualityMetrics(BaseModel):
    """Verification of emitted citations against retrieved evidence and ground-truth references."""

    emitted_count: int = 0
    emitted_source_ids: List[str] = Field(default_factory=list)
    expected_citation_references: List[str] = Field(default_factory=list)
    valid_citations: int = 0
    precise_citations: int = 0
    citation_validity: float = 1.0
    citation_precision: float = 1.0
    citation_recall: Optional[float] = None
    inline_bracket_alignment: float = 1.0
    missing_citations: List[str] = Field(default_factory=list)
    unsupported_citations: List[str] = Field(default_factory=list)


class PerformanceCaseMetrics(BaseModel):
    """Per-stage latency and token usage captured for a single benchmark execution."""

    retrieval_latency_ms: float = 0.0
    evidence_evaluation_latency_ms: float = 0.0
    context_building_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    provider_latency_ms: float = 0.0
    total_pipeline_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    llm_request_count: int = 0
    llm_retry_count: int = 0
    fallback_count: int = 0


class CaseEvaluationResult(BaseModel):
    """Complete per-question benchmark trace and scored evaluation breakdown."""

    question_id: str
    question: str
    category: QueryCategory
    difficulty: DifficultyLevel
    answerability: AnswerabilityStatus
    response_status: str
    expected_status: List[str]
    grounded: bool = False
    degraded_mode: bool = False
    answer_preview: str = ""
    limitations: List[str] = Field(default_factory=list)
    selected_provider: Optional[str] = None
    selected_model: Optional[str] = None
    error_categories: List[str] = Field(default_factory=list)
    error_codes: List[str] = Field(default_factory=list)
    retrieval: RetrievalCaseMetrics
    answer_quality: AnswerQualityMetrics
    citation_quality: CitationQualityMetrics
    performance: PerformanceCaseMetrics
    passed_rubric: bool = False


class LatencyStats(BaseModel):
    mean_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    min_ms: float = 0.0
    max_ms: float = 0.0


class AggregateRetrievalSummary(BaseModel):
    evaluated_cases: int = 0
    top_k: int = 5
    mean_precision_at_k: float = 0.0
    mean_recall_at_k: float = 0.0
    mean_mrr: float = 0.0
    mean_ndcg_at_k: float = 0.0
    relevant_evidence_retrieval_rate: float = 0.0
    full_recall_rate: float = 0.0
    mean_context_recall: float = 0.0


class AggregateAnswerSummary(BaseModel):
    rubric_method: str = "deterministic_reference_rubric"
    human_review_note: str = (
        "Deterministic reference rubric verifies expected fact points, status alignment, "
        "route-only honesty, and forbidden-claim absence. Automated scores do not replace "
        "human review on live free-form prose."
    )
    mean_factual_correctness: float = 0.0
    mean_completeness: float = 0.0
    mean_relevance: float = 0.0
    mean_groundedness: float = 0.0
    hallucination_indicator_rate: float = 0.0
    abstention_cases: int = 0
    abstention_accuracy: float = 0.0
    mean_composite_rubric_score: float = 0.0


class AggregateCitationSummary(BaseModel):
    cases_expecting_citations: int = 0
    total_emitted_citations: int = 0
    total_valid_citations: int = 0
    total_precise_citations: int = 0
    citation_validity: float = 1.0
    citation_precision: float = 1.0
    mean_citation_recall: float = 0.0
    mean_inline_bracket_alignment: float = 1.0
    cases_with_missing_citations: int = 0
    cases_with_unsupported_citations: int = 0


class AggregateReliabilitySummary(BaseModel):
    total_cases: int = 0
    generation_attempted_cases: int = 0
    generation_success_rate: float = 0.0
    retrieval_failure_count: int = 0
    retrieval_failure_rate: float = 0.0
    scope_short_circuit_count: int = 0
    unexpected_contradiction_count: int = 0
    empty_context_cases: int = 0
    unanswerable_cases: int = 0
    unanswerable_correct_rate: float = 0.0
    personal_data_abstention_cases: int = 0
    personal_data_abstention_correct_rate: Optional[float] = None
    fallback_triggered_cases: int = 0
    fallback_success_rate: Optional[float] = None
    degraded_mode_count: int = 0
    degraded_mode_rate: float = 0.0
    provider_error_category_counts: Dict[str, int] = Field(default_factory=dict)


class AggregatePerformanceSummary(BaseModel):
    execution_mode: ExecutionMode
    retrieval_latency: LatencyStats
    evidence_evaluation_latency: LatencyStats
    context_building_latency: LatencyStats
    generation_latency: LatencyStats
    provider_latency: LatencyStats
    total_pipeline_latency: LatencyStats
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_llm_requests: int = 0
    total_llm_retries: int = 0
    total_fallbacks: int = 0


class ThresholdProposal(BaseModel):
    """Candidate quality threshold explicitly marked as pending lead approval."""

    metric: str
    proposed_target: str
    observed_value: Any
    meets_proposal: Optional[bool] = None
    approval_status: Literal["PROPOSED_PENDING_APPROVAL"] = "PROPOSED_PENDING_APPROVAL"
    rationale: str = ""


class FaultScenarioResult(BaseModel):
    """Deterministic reliability fault-injection check result."""

    scenario_id: str
    description: str
    passed: bool
    expected_behavior: str
    observed_status: str
    observed_grounded: Optional[bool] = None
    selected_slot: Optional[int] = None
    fallback_count: int = 0
    error_categories: List[str] = Field(default_factory=list)
    notes: str = ""


class ProviderSlotEvalResult(BaseModel):
    """Provider generation evaluation isolated on fixed ContextBundles."""

    slot: int
    provider: str
    model: str
    execution_mode: ExecutionMode
    sample_count: int = 0
    success_count: int = 0
    error_count: int = 0
    error_rate: float = 0.0
    error_categories: Dict[str, int] = Field(default_factory=dict)
    mean_completeness: float = 0.0
    mean_groundedness: float = 0.0
    citation_validity: float = 1.0
    mean_citation_recall: float = 0.0
    latency: LatencyStats = Field(default_factory=LatencyStats)
    total_tokens: int = 0
    total_retries: int = 0
    evaluation_note: str = ""


class BenchmarkReport(BaseModel):
    """Top-level reproducible Stage 4 benchmark QA report."""

    report_version: str = "1.0.0"
    generated_at_utc: str
    dataset_name: str
    dataset_version: str
    execution_mode: ExecutionMode
    kb_source: str
    kb_records_indexed_isolated: int = 0
    kb_chunks_indexed_isolated: int = 0
    top_k: int = 5
    production_readiness_declared: bool = False
    production_readiness_note: str = (
        "Benchmark results establish initial empirical evidence; numerical thresholds remain "
        "PROPOSED_PENDING_APPROVAL and do not declare production readiness."
    )
    retrieval_summary: AggregateRetrievalSummary
    answer_summary: AggregateAnswerSummary
    citation_summary: AggregateCitationSummary
    reliability_summary: AggregateReliabilitySummary
    performance_summary: AggregatePerformanceSummary
    category_breakdown: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    proposed_thresholds: List[ThresholdProposal] = Field(default_factory=list)
    fault_injection_results: List[FaultScenarioResult] = Field(default_factory=list)
    provider_evaluations: List[ProviderSlotEvalResult] = Field(default_factory=list)
    coverage_gaps: List[str] = Field(default_factory=list)
    cases: List[CaseEvaluationResult] = Field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()
