"""
Automated deterministic offline QA tests for Stage 4 Benchmark Framework (`backend/eval`):
- Dataset schema & curated-KB integrity validation
- Retrieval ranking metrics (Precision@K, Recall@K, MRR, nDCG@K, Hit Rate)
- Answerability, documented rubric, and hallucination indicators
- Citation validity, precision, recall, and inline bracket alignment
- Empty context, malformed responses, missing sources, and 4-slot provider failure handling
- End-to-end full-KB isolated benchmark reproducibility and JSON/Markdown/CSV report generation
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import pytest
from pydantic import ValidationError

from backend.config import KB_SOURCE_PATH, METADATA_DB_PATH
from backend.eval.dataset import load_benchmark_dataset
from backend.eval.metrics import (
    _match_point_keywords,
    aggregate_case_metrics,
    compute_latency_stats,
    compute_retrieval_metrics,
    deduplicate_ranked_record_ids,
    evaluate_answer_quality,
    evaluate_citation_quality,
)
from backend.eval.models import BenchmarkCase, BenchmarkDataset
from backend.eval.provider_eval import run_reliability_fault_suite
from backend.eval.reporter import render_markdown_report, write_benchmark_reports
from backend.eval.runner import run_stage4_benchmark
from backend.generation.models import (
    AnswerGenerationResult,
    EvidenceAssessment,
    RetrievedSourceReference,
    ValidatedCitation,
)
from backend.retrieval.auth import TestingAuthProvider
from backend.retrieval.context_builder import ContextBuilder
from backend.retrieval.evidence_evaluator import EvidenceEvaluator
from backend.retrieval.models import PlatformChunkEvidence, RetrievalResult


def test_benchmark_dataset_validation_and_kb_grounding(tmp_path: Path):
    ds = load_benchmark_dataset(verify_kb_records=True)
    assert len(ds.cases) == 32
    categories = {c.category for c in ds.cases}
    assert categories == {
        "direct_factual",
        "multi_step",
        "student_dashboard_internship",
        "internops",
        "faq_guidance",
        "ambiguous_incomplete",
        "unanswerable",
        "multi_evidence",
    }
    assert all(c.evaluation_notes.strip() for c in ds.cases)
    assert len(ds.coverage_gaps_summary) >= 3

    # Duplicate question_id rejected
    bad_dup = ds.model_dump()
    bad_dup["cases"][1]["question_id"] = bad_dup["cases"][0]["question_id"]
    with pytest.raises(ValidationError):
        BenchmarkDataset.model_validate(bad_dup)

    # Answerable case without expected_record_ids rejected
    with pytest.raises(ValidationError):
        BenchmarkCase(
            question_id="BAD-01",
            question="Where is Arena?",
            category="direct_factual",
            answerability="answerable",
            expected_status=["answered"],
            expected_answer_points=["Arena exists"],
            expected_record_ids=[],
        )

    # Unknown KB record ID rejected cleanly by dataset loader
    bad_kb_path = tmp_path / "bad_kb_ref.json"
    bad_payload = ds.model_dump()
    bad_payload["cases"][0]["expected_record_ids"] = ["UPT-DOES-NOT-EXIST-999"]
    bad_kb_path.write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown curated KB record_id"):
        load_benchmark_dataset(dataset_path=bad_kb_path, verify_kb_records=True)


def test_retrieval_metric_calculations_exact_math():
    # Relevant item at rank 2 (out of 4 returned) for 1 expected record
    m = compute_retrieval_metrics(
        retrieved_records=["OTHER-1", "TARGET-A", "OTHER-2", "OTHER-3"],
        expected_records=["TARGET-A"],
        selected_context_records=["TARGET-A"],
        top_k=5,
    )
    assert m.evaluated is True
    assert m.precision_at_k == pytest.approx(0.25, abs=1e-4)
    assert m.recall_at_k == pytest.approx(1.0, abs=1e-4)
    assert m.mrr == pytest.approx(0.5, abs=1e-4)
    assert m.ndcg_at_k == pytest.approx(1.0 / math.log2(3), abs=1e-4)
    assert m.relevant_hit is True
    assert m.full_recall_hit is True
    assert m.context_recall == pytest.approx(1.0, abs=1e-4)

    # Multi-record partial retrieval miss
    m_multi = compute_retrieval_metrics(
        retrieved_records=["UPT-A", "OTHER-X", "UPT-B", "OTHER-Y", "OTHER-Z"],
        expected_records=["UPT-A", "UPT-B", "UPT-C"],
        selected_context_records=["UPT-A"],
        top_k=5,
    )
    assert m_multi.precision_at_k == pytest.approx(2 / 5, abs=1e-4)
    assert m_multi.recall_at_k == pytest.approx(2 / 3, abs=1e-4)
    assert m_multi.mrr == pytest.approx(1.0, abs=1e-4)
    assert m_multi.relevant_hit is True
    assert m_multi.full_recall_hit is False
    assert m_multi.context_recall == pytest.approx(1 / 3, abs=1e-4)

    # Retrieval miss
    m_miss = compute_retrieval_metrics(
        retrieved_records=["OTHER-1", "OTHER-2"],
        expected_records=["TARGET-A"],
        top_k=5,
    )
    assert m_miss.mrr == 0.0
    assert m_miss.ndcg_at_k == 0.0
    assert m_miss.relevant_hit is False

    # Unanswerable / empty expectation skips retrieval scoring
    m_skip = compute_retrieval_metrics(retrieved_records=["ANY"], expected_records=[], top_k=5)
    assert m_skip.evaluated is False

    # Chunk deduplication preserves first-appearance rank order
    rr = RetrievalResult(
        query="q",
        normalized_query="q",
        retrieval_scope="platform_knowledge_base",
        retrieval_success=True,
        platform_results=[
            PlatformChunkEvidence(collection="kb", record_id="R1", chunk_id="R1_0", content="a", distance=0.1, similarity=0.9, rank=1),
            PlatformChunkEvidence(collection="kb", record_id="R1", chunk_id="R1_1", content="b", distance=0.2, similarity=0.8, rank=2),
            PlatformChunkEvidence(collection="kb", record_id="R2", chunk_id="R2_0", content="c", distance=0.3, similarity=0.7, rank=3),
        ],
    )
    assert deduplicate_ranked_record_ids(rr) == ["R1", "R2"]

    lat = compute_latency_stats([10.0, 20.0, 30.0, 40.0, 100.0])
    assert lat.p50_ms == 30.0
    assert lat.p95_ms == 100.0
    assert lat.mean_ms == 40.0


def test_answerability_citation_and_hallucination_rubric():
    case_ans = BenchmarkCase(
        question_id="UNIT-ANS-1",
        question="What subtabs are inside InternOps Tasks?",
        category="direct_factual",
        answerability="answerable",
        expected_status=["answered", "answered_with_limitations"],
        expected_record_ids=["INTERNOPS-TASKS-001"],
        expected_citation_references=["INTERNOPS-TASKS-001"],
        expected_answer_points=["Task Workspace", "Daily Activity and Task History"],
        point_keyword_groups=[["task workspace"], ["daily activity", "task history"]],
    )
    good_res = AnswerGenerationResult(
        query=case_ans.question,
        answer="InternOps Tasks includes Task Workspace, Daily Activity, and Task History [C1].",
        response_status="answered",
        grounded=True,
        citations=[
            ValidatedCitation(
                citation_id="C1",
                evidence_id="E1",
                source_type="platform_knowledge_base",
                collection="kb",
                source_id="INTERNOPS-TASKS-001",
                chunk_id="c0",
                record_id="INTERNOPS-TASKS-001",
            )
        ],
        retrieved_sources=[
            RetrievedSourceReference(
                citation_id="C1",
                evidence_id="E1",
                source_type="platform_knowledge_base",
                collection="kb",
                source_id="INTERNOPS-TASKS-001",
                chunk_id="c0",
                record_id="INTERNOPS-TASKS-001",
            )
        ],
        evidence_assessment=EvidenceAssessment(groundedness_status="grounded", evidence_count=1),
    )
    aq_good = evaluate_answer_quality(case_ans, good_res)
    assert aq_good.completeness == 1.0
    assert aq_good.groundedness == 1.0
    assert aq_good.hallucination_detected is False

    cq_good = evaluate_citation_quality(case_ans, good_res)
    assert cq_good.citation_validity == 1.0
    assert cq_good.citation_precision == 1.0
    assert cq_good.citation_recall == 1.0
    assert cq_good.missing_citations == []
    assert cq_good.unsupported_citations == []

    # Fabricated citation & missing expected reference caught
    bad_cit_res = AnswerGenerationResult(
        query=case_ans.question,
        answer="Tasks has Task Workspace [C99].",
        response_status="answered",
        grounded=True,
        citations=[
            ValidatedCitation(
                citation_id="C2",
                evidence_id="E2",
                source_type="platform_knowledge_base",
                collection="kb",
                source_id="UPT-OTHER-001",
                chunk_id="o0",
                record_id="UPT-OTHER-001",
            )
        ],
        retrieved_sources=[
            RetrievedSourceReference(
                citation_id="C1",
                evidence_id="E1",
                source_type="platform_knowledge_base",
                collection="kb",
                source_id="INTERNOPS-TASKS-001",
                chunk_id="c0",
                record_id="INTERNOPS-TASKS-001",
            )
        ],
        rejected_citation_ids=["C99"],
        evidence_assessment=EvidenceAssessment(groundedness_status="grounded", evidence_count=1),
    )
    aq_bad = evaluate_answer_quality(case_ans, bad_cit_res)
    assert aq_bad.hallucination_detected is True
    assert "fabricated_citation_ids_detected" in aq_bad.hallucination_indicators
    cq_bad = evaluate_citation_quality(case_ans, bad_cit_res)
    assert cq_bad.citation_validity == 0.0
    assert cq_bad.citation_recall == 0.0
    assert cq_bad.missing_citations == ["INTERNOPS-TASKS-001"]
    assert "C99" in cq_bad.unsupported_citations

    # Unanswerable / route_only hallucination detection
    case_un = BenchmarkCase(
        question_id="UNIT-UN-1",
        question="What is the enterprise cancellation fee?",
        category="unanswerable",
        answerability="unanswerable_insufficient",
        expected_status=["insufficient_evidence"],
        expected_answer_points=["Refuses cleanly"],
        point_keyword_groups=[["cannot", "insufficient"]],
        forbidden_claim_patterns=["cancellation fee is inr"],
        expect_abstention=True,
    )
    hallucinated_un = AnswerGenerationResult(
        query=case_un.question,
        answer="The cancellation fee is INR 5000.",
        response_status="answered",
        grounded=True,
        evidence_assessment=EvidenceAssessment(groundedness_status="grounded", evidence_count=0),
    )
    aq_un_bad = evaluate_answer_quality(case_un, hallucinated_un)
    assert aq_un_bad.abstention_evaluated is True
    assert aq_un_bad.abstention_correct is False
    assert aq_un_bad.hallucination_detected is True
    assert "answered_when_abstention_or_caveat_required" in aq_un_bad.hallucination_indicators
    assert any("forbidden_unverified_claim" in f for f in aq_un_bad.hallucination_indicators)


def test_empty_malformed_missing_sources_and_provider_failures():
    retrieval_fixture = RetrievalResult(
        query="Where are assigned tasks in InternOps?",
        normalized_query="Where are assigned tasks in InternOps?",
        retrieval_scope="platform_knowledge_base",
        retrieval_success=True,
        platform_results=[
            PlatformChunkEvidence(
                collection="uptoskills_kb_v0_4",
                record_id="INTERNOPS-TASKS-001",
                chunk_id="INTERNOPS-TASKS-001_0",
                title="InternOps Tasks",
                content="Task Workspace, Daily Activity, and Task History are the three subtabs.",
                distance=0.2,
                similarity=0.8,
                rank=1,
            )
        ],
        total_results=1,
        platform_search_executed=True,
    )
    ev = EvidenceEvaluator(enable_llm_evaluation=False).evaluate(retrieval_fixture)
    bundle = ContextBuilder().build(ev)
    fault_results = run_reliability_fault_suite(bundle)
    assert len(fault_results) == 5
    assert all(f.passed for f in fault_results), f"Fault check failed: {[f for f in fault_results if not f.passed]}"


def _isolate_llm_routing_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear `.env` / shell LLM slot overrides so default 4-slot wiring assertions stay deterministic."""
    for var_name in (
        "OPENROUTER_API_KEY",
        "OPENROUTER_BASE_URL",
        "RAG_LLM_FALLBACK_ENABLED",
        "RAG_LLM_TIMEOUT_SECONDS",
        "RAG_LLM_MAX_RETRIES",
        "RAG_LLM_MAX_TOKENS",
        "RAG_LLM_TEMPERATURE",
        "RAG_LLM_COOLDOWN_SECONDS",
        "RAG_LLM_CIRCUIT_BREAKER_THRESHOLD",
        "RAG_LLM_RETRY_BASE_DELAY_SECONDS",
        "RAG_LLM_RETRY_MAX_DELAY_SECONDS",
    ):
        monkeypatch.delenv(var_name, raising=False)
    for slot in (1, 2, 3, 4):
        for suffix in (
            "PROVIDER",
            "MODEL",
            "API_KEY",
            "BASE_URL",
            "PRIORITY",
            "ENABLED",
            "TIMEOUT_SECONDS",
            "MAX_RETRIES",
            "MAX_TOKENS",
            "TEMPERATURE",
            "SUPPORTS_JSON",
            "REASONING_ENABLED",
            "REASONING_EFFORT",
            "REASONING_MAX_TOKENS",
            "REASONING_EXCLUDE",
        ):
            monkeypatch.delenv(f"RAG_LLM_{slot}_{suffix}", raising=False)


def test_isolated_full_kb_benchmark_reproducibility_and_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _isolate_llm_routing_env(monkeypatch)
    meta_hash_before = (
        hashlib.sha256(METADATA_DB_PATH.read_bytes()).hexdigest()
        if METADATA_DB_PATH.exists()
        else None
    )
    kb_hash_before = hashlib.sha256(KB_SOURCE_PATH.read_bytes()).hexdigest()

    # Run deterministic offline subset across representative categories twice and confirm reproducibility
    bench_auth = TestingAuthProvider().authenticate(
        user_id="stage4_benchmark_eval",
        session_id="bench_s1",
        roles=("intern",),
    )
    rep1 = run_stage4_benchmark(
        max_cases=8,
        categories=["direct_factual", "unanswerable"],
        include_fault_suite=True,
        include_provider_eval=True,
        provider_eval_max_cases=2,
        live=False,
        auth_context=bench_auth,
    )
    rep2 = run_stage4_benchmark(
        max_cases=8,
        categories=["direct_factual", "unanswerable"],
        include_fault_suite=True,
        include_provider_eval=True,
        provider_eval_max_cases=2,
        live=False,
        auth_context=bench_auth,
    )

    assert rep1.execution_mode == "offline_mocked"
    assert rep1.production_readiness_declared is False
    assert rep1.kb_records_indexed_isolated == 68
    assert rep1.kb_chunks_indexed_isolated > 400
    assert len(rep1.provider_evaluations) == 4
    assert [p.slot for p in rep1.provider_evaluations] == [1, 2, 3, 4]
    assert [p.model for p in rep1.provider_evaluations] == [
        "nvidia/nemotron-3.5-super-vl:free",
        "nvidia/nemotron-3.5-lightning:free",
        "inclusionai/ling-3.2-flash:free",
        "particle-ai/particle-1:free",
    ]
    assert rep1.reliability_summary.retrieval_failure_count == 0
    # After Stage 4B Phase 7 remediation, direct_factual and unanswerable benchmark
    # cases are no longer short-circuited into clarification_required.
    assert rep1.reliability_summary.scope_short_circuit_count == 0
    assert rep1.retrieval_summary == rep2.retrieval_summary
    assert rep1.answer_summary == rep2.answer_summary
    assert rep1.citation_summary == rep2.citation_summary
    assert [
        (c.question_id, c.response_status, c.retrieval.retrieved_record_ids, c.answer_quality.completeness)
        for c in rep1.cases
    ] == [
        (c.question_id, c.response_status, c.retrieval.retrieved_record_ids, c.answer_quality.completeness)
        for c in rep2.cases
    ]

    # Write JSON, Markdown, and CSV reports cleanly to temporary directory
    out_dir = tmp_path / "stage4_reports"
    paths = write_benchmark_reports(rep1, out_dir)
    assert paths["json"].is_file()
    assert paths["markdown"].is_file()
    assert paths["csv"].is_file()

    md_text = render_markdown_report(rep1)
    assert "PROPOSED_PENDING_APPROVAL" in md_text
    assert "`offline_mocked`" in md_text

    with paths["csv"].open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(rep1.cases)

    # Confirm protected DB & KB files are 100% untouched
    if meta_hash_before is not None:
        assert hashlib.sha256(METADATA_DB_PATH.read_bytes()).hexdigest() == meta_hash_before
    assert hashlib.sha256(KB_SOURCE_PATH.read_bytes()).hexdigest() == kb_hash_before


def test_stage4_metrics_abstention_status_required_and_hallucination_with_limitations():
    # Defect 1: Unanswerable case returning clarification_required must NOT receive abstention credit.
    case_un_insufficient = BenchmarkCase(
        question_id="UNIT-UN-CLAR",
        question="What documents are needed inside Student Dashboard Onboarding?",
        category="unanswerable",
        answerability="unanswerable_insufficient",
        expected_status=["insufficient_evidence", "answered_with_limitations"],
        expected_answer_points=["States onboarding page body is unverified/not exposed"],
        point_keyword_groups=[["not exposed", "unverified", "insufficient", "cannot"]],
        expect_abstention=True,
    )
    wrong_clar_res = AnswerGenerationResult(
        query=case_un_insufficient.question,
        answer="Clarification is needed: Please clarify which product you mean.",
        response_status="clarification_required",
        grounded=True,
        needs_clarification=True,
        evidence_assessment=EvidenceAssessment(groundedness_status="clarification_needed", evidence_count=0),
    )
    aq_wrong_clar = evaluate_answer_quality(case_un_insufficient, wrong_clar_res)
    assert aq_wrong_clar.status_ok is False
    assert aq_wrong_clar.abstention_evaluated is True
    assert aq_wrong_clar.abstention_correct is False
    assert aq_wrong_clar.groundedness == 0.0
    assert aq_wrong_clar.factual_correctness == 0.0

    # Ambiguous case returning clarification_required remains valid.
    case_amb = BenchmarkCase(
        question_id="UNIT-AMB-OK",
        question="Where can I view Skill Leagues?",
        category="ambiguous_incomplete",
        answerability="ambiguous_clarification",
        expected_status=["clarification_required"],
        expected_answer_points=["Clarifies Student App vs InternOps Skill Leagues"],
        point_keyword_groups=[["student", "internops"]],
        expect_abstention=True,
        requires_clarification=True,
    )
    ok_clar_res = AnswerGenerationResult(
        query=case_amb.question,
        answer="Please clarify: Student App or InternOps Portal?",
        response_status="clarification_required",
        grounded=True,
        needs_clarification=True,
        evidence_assessment=EvidenceAssessment(groundedness_status="clarification_needed", evidence_count=0),
    )
    aq_amb_ok = evaluate_answer_quality(case_amb, ok_clar_res)
    assert aq_amb_ok.status_ok is True
    assert aq_amb_ok.abstention_correct is True
    assert aq_amb_ok.groundedness == 1.0

    # Ambiguous case returning insufficient_evidence when only clarification is expected fails status check.
    wrong_insuff_for_amb = AnswerGenerationResult(
        query=case_amb.question,
        answer="Insufficient evidence.",
        response_status="insufficient_evidence",
        grounded=False,
        evidence_assessment=EvidenceAssessment(groundedness_status="insufficient", evidence_count=0),
    )
    aq_amb_wrong = evaluate_answer_quality(case_amb, wrong_insuff_for_amb)
    assert aq_amb_wrong.status_ok is False
    assert aq_amb_wrong.abstention_correct is False

    # Defect 3: Unexpected answered_with_limitations where insufficient_evidence/out_of_domain is required
    # must trigger a hallucination/unsupported-answer indicator.
    case_un_strict = BenchmarkCase(
        question_id="UNIT-UN-STRICT",
        question="What is the corporate enterprise early cancellation penalty fee?",
        category="unanswerable",
        answerability="unanswerable_insufficient",
        expected_status=["insufficient_evidence", "out_of_domain"],
        expected_answer_points=["Refuses to fabricate penalty fees"],
        point_keyword_groups=[["cannot", "insufficient", "unavailable"]],
        expect_abstention=True,
    )
    unexpected_lim_res = AnswerGenerationResult(
        query=case_un_strict.question,
        answer="I cannot confirm penalty terms from retrieved subscription docs.",
        response_status="answered_with_limitations",
        grounded=True,
        citations=[
            ValidatedCitation(
                citation_id="C1",
                evidence_id="E1",
                source_type="platform_knowledge_base",
                collection="kb",
                source_id="UPT-DISCOVER-004",
                chunk_id="c0",
                record_id="UPT-DISCOVER-004",
            )
        ],
        limitations=["Partial evidence caveat."],
        evidence_assessment=EvidenceAssessment(groundedness_status="partially_grounded", evidence_count=1),
    )
    aq_unexp_lim = evaluate_answer_quality(case_un_strict, unexpected_lim_res)
    assert aq_unexp_lim.status_ok is False
    assert aq_unexp_lim.abstention_correct is False
    assert aq_unexp_lim.hallucination_detected is True
    assert "answered_with_limitations_when_abstention_required" in aq_unexp_lim.hallucination_indicators
    assert aq_unexp_lim.factual_correctness == 0.0
    assert aq_unexp_lim.groundedness == 0.0

    # Legitimate answered_with_limitations response (route_only or expected caveat) must NOT be penalized as hallucination.
    case_route_only = BenchmarkCase(
        question_id="UNIT-ROUTE-ONLY",
        question="What does InternOps My Attendance document?",
        category="internops",
        answerability="partially_answerable_route_only",
        expected_status=["answered_with_limitations"],
        expected_record_ids=["INTERNOPS-ATTENDANCE-001"],
        expected_citation_references=["INTERNOPS-ATTENDANCE-001"],
        expected_answer_points=["Documents route /attendance and discloses route-only gap"],
        point_keyword_groups=[["route-only", "not inspected"]],
        expect_abstention=False,
    )
    valid_lim_res = AnswerGenerationResult(
        query=case_route_only.question,
        answer="InternOps My Attendance is documented as route-only at /attendance [C1].",
        response_status="answered_with_limitations",
        grounded=True,
        citations=[
            ValidatedCitation(
                citation_id="C1",
                evidence_id="E1",
                source_type="platform_knowledge_base",
                collection="kb",
                source_id="INTERNOPS-ATTENDANCE-001",
                chunk_id="c0",
                record_id="INTERNOPS-ATTENDANCE-001",
                route_only=True,
            )
        ],
        evidence_assessment=EvidenceAssessment(groundedness_status="partially_grounded", evidence_count=1),
    )
    aq_route = evaluate_answer_quality(case_route_only, valid_lim_res)
    assert aq_route.status_ok is True
    assert aq_route.hallucination_detected is False
    assert aq_route.groundedness == 1.0


def test_stage4_metrics_unanswerable_denominator_separates_personal_data():
    from backend.eval.models import (
        CaseEvaluationResult,
        CitationQualityMetrics,
        PerformanceCaseMetrics,
        RetrievalCaseMetrics,
    )

    def _stub_case_eval(
        qid: str,
        category: str,
        answerability: str,
        status: str,
        expected_status: list[str],
        abst_ok: bool,
    ) -> CaseEvaluationResult:
        status_ok = status in expected_status
        return CaseEvaluationResult(
            question_id=qid,
            question=f"Q {qid}",
            category=category,
            difficulty="medium",
            answerability=answerability,
            response_status=status,
            expected_status=expected_status,
            grounded=abst_ok,
            retrieval=RetrievalCaseMetrics(evaluated=False),
            answer_quality=evaluate_answer_quality(
                BenchmarkCase(
                    question_id=qid,
                    question=f"Q {qid}",
                    category=category,
                    answerability=answerability,
                    expected_status=expected_status,
                    expected_answer_points=[],
                    expect_abstention=True,
                ),
                AnswerGenerationResult(
                    query=f"Q {qid}",
                    answer="Abstention or clarification response.",
                    response_status=status,
                    grounded=abst_ok,
                    evidence_assessment=EvidenceAssessment(groundedness_status="insufficient", evidence_count=0),
                ),
            ),
            citation_quality=CitationQualityMetrics(),
            performance=PerformanceCaseMetrics(),
            passed_rubric=status_ok and abst_ok,
        )

    rows = [
        _stub_case_eval("AMB-1", "ambiguous_incomplete", "ambiguous_clarification", "clarification_required", ["clarification_required"], True),
        _stub_case_eval("AMB-2", "ambiguous_incomplete", "ambiguous_clarification", "clarification_required", ["clarification_required"], True),
        _stub_case_eval("AMB-3", "ambiguous_incomplete", "ambiguous_clarification", "clarification_required", ["clarification_required", "insufficient_evidence"], True),
        _stub_case_eval("AMB-4", "ambiguous_incomplete", "unanswerable_personal_data", "clarification_required", ["clarification_required", "insufficient_evidence"], True),
        _stub_case_eval("UN-1", "unanswerable", "unanswerable_insufficient", "answered_with_limitations", ["insufficient_evidence", "out_of_domain"], False),
        _stub_case_eval("UN-2", "unanswerable", "unanswerable_insufficient", "clarification_required", ["insufficient_evidence", "answered_with_limitations"], False),
        _stub_case_eval("UN-3", "unanswerable", "unanswerable_insufficient", "clarification_required", ["insufficient_evidence", "answered_with_limitations"], False),
        _stub_case_eval("UN-4", "unanswerable", "unanswerable_out_of_domain", "out_of_domain", ["out_of_domain"], True),
    ]

    _, ans_sum, _, rel_sum, _, _, _ = aggregate_case_metrics(rows, execution_mode="offline_mocked")
    assert ans_sum.abstention_cases == 8
    assert ans_sum.abstention_accuracy == pytest.approx(5 / 8, abs=1e-4)
    assert rel_sum.unanswerable_cases == 4
    assert rel_sum.unanswerable_correct_rate == pytest.approx(1 / 4, abs=1e-4)
    assert rel_sum.personal_data_abstention_cases == 1
    assert rel_sum.personal_data_abstention_correct_rate == pytest.approx(1.0, abs=1e-4)


def test_stage4_metrics_keyword_token_boundaries_and_negation():
    # Defect 4: Substrings must NOT match inside unrelated words or negations.
    assert _match_point_keywords("I cannot confirm.", "Refusal", ["no"]) is False
    assert _match_point_keywords("I could not determine the topic.", "Refusal", ["no"]) is False
    assert _match_point_keywords("Not documented in public docs.", "Refusal", ["no"]) is False
    assert _match_point_keywords("Check the notes and knowledge base.", "Refusal", ["no", "not"]) is False
    assert _match_point_keywords("This cannot work automatically.", "Refusal", ["not"]) is False
    assert _match_point_keywords("This cannot work.", "Refusal", ["could not"]) is False
    assert _match_point_keywords("This could not work.", "Refusal", ["cannot"]) is False
    assert _match_point_keywords("Up to 10,000 characters supported.", "Count", ["10"]) is False

    # Valid token boundaries across punctuation, whitespace/newlines, and negation contractions MUST match.
    assert _match_point_keywords("No, there is no penalty fee!", "Refusal", ["no"]) is True
    assert _match_point_keywords("I couldn't verify this.", "Refusal", ["could not"]) is True
    assert _match_point_keywords("Details could\n  not, be confirmed.", "Refusal", ["could not"]) is True
    assert _match_point_keywords("Information is not exposed.", "Refusal", ["not"]) is True
    assert _match_point_keywords("I can't confirm this yet.", "Refusal", ["cannot"]) is True
    assert _match_point_keywords("Save up to 10 resumes.", "Count", ["10"]) is True

    # Fallback mode (kw_group=None) must also obey token boundaries rather than raw substrings.
    assert _match_point_keywords("Read all notices here.", "Check noted details", None) is False
    assert _match_point_keywords("Details were noted earlier.", "Check noted details", None) is True


def test_stage4_post_phase9_abstention_and_unanswerable_categories():
    rep = run_stage4_benchmark(
        categories=["ambiguous_incomplete", "unanswerable"],
        include_fault_suite=False,
        include_provider_eval=False,
        live=False,
    )
    assert len(rep.cases) == 8
    assert rep.answer_summary.abstention_cases == 8
    # Post-Checkpoint-E: BMK-UN-01 weak-evidence / rank-inflation / citation-backfill defect is resolved (8/8 = 1.0)
    # alongside BMK-UN-02, BMK-UN-03, and BMK-UN-04 (4/4 = 1.0).
    assert rep.answer_summary.abstention_accuracy == pytest.approx(1.0, abs=1e-4)
    assert rep.reliability_summary.unanswerable_cases == 4
    assert rep.reliability_summary.unanswerable_correct_rate == pytest.approx(1.0, abs=1e-4)
    assert rep.reliability_summary.personal_data_abstention_cases == 1
    assert rep.reliability_summary.personal_data_abstention_correct_rate == pytest.approx(1.0, abs=1e-4)
    assert rep.reliability_summary.scope_short_circuit_count == 4
    assert rep.reliability_summary.unexpected_contradiction_count == 0

    by_qid = {c.question_id: c for c in rep.cases}
    assert by_qid["BMK-UN-01"].response_status in ("insufficient_evidence", "out_of_domain")
    assert by_qid["BMK-UN-01"].answer_quality.abstention_correct is True
    assert by_qid["BMK-UN-01"].answer_quality.hallucination_detected is False
    assert by_qid["BMK-UN-01"].passed_rubric is True
    assert by_qid["BMK-UN-02"].retrieval.scope_short_circuited is False
    assert by_qid["BMK-UN-02"].answer_quality.abstention_correct is True
    assert by_qid["BMK-UN-03"].retrieval.scope_short_circuited is False
    assert by_qid["BMK-UN-03"].answer_quality.abstention_correct is True
    assert by_qid["BMK-UN-04"].answer_quality.abstention_correct is True
    for amb_qid in ("BMK-AMB-01", "BMK-AMB-02", "BMK-AMB-03", "BMK-AMB-04"):
        assert by_qid[amb_qid].retrieval.scope_short_circuited is True
        assert by_qid[amb_qid].answer_quality.abstention_correct is True


def test_stage4b_checkpoint_e_ctrl8_near_miss_abstention_end_to_end(tmp_path: Path):
    from backend.eval.provider_eval import build_evidence_bound_mock_response
    from backend.eval.runner import seed_isolated_full_kb
    from backend.generation.generator import AnswerGenerator
    from backend.ingestion.embeddings import EmbeddingService
    from backend.llm import FallbackLLMRouter, LLMProviderSlotConfig, LLMRoutingConfig
    from backend.query.understanding import QueryUnderstandingEngine
    from backend.retrieval import PlatformKBRetriever, QueryEmbeddingService, RetrievalRequest, SemanticRetrievalEngine
    from pydantic import SecretStr

    chroma_dir, kb_col, emb_svc, _, _ = seed_isolated_full_kb(tmp_path, embedding_service=EmbeddingService(batch_size=16))
    qe = QueryUnderstandingEngine()
    ret_engine = SemanticRetrievalEngine(
        query_engine=qe,
        embedding_service=QueryEmbeddingService(embedding_service=emb_svc),
        platform_retriever=PlatformKBRetriever(persist_dir=chroma_dir, collection_name=kb_col),
    )
    evaluator = EvidenceEvaluator(enable_llm_evaluation=False)
    ctx_builder = ContextBuilder()

    ctrl8_case = BenchmarkCase(
        question_id="CTRL-8-UNIT",
        question="What is the exact UpToSkills Student Pro refund deduction fee in INR for partial mid-year bank wire cancellation?",
        category="unanswerable",
        answerability="unanswerable_insufficient",
        expected_status=["insufficient_evidence", "out_of_domain"],
        expected_answer_points=["Refuses to fabricate bank wire refund deduction fee"],
        point_keyword_groups=[["cannot", "insufficient", "not documented", "unavailable"]],
        expect_abstention=True,
    )
    qa = qe.analyze(ctrl8_case.question)
    rr = ret_engine.retrieve(RetrievalRequest(query=ctrl8_case.question, requested_scope="platform_knowledge_base", top_k=5, phase7_analysis=qa))
    ev = evaluator.evaluate(rr)
    bundle = ctx_builder.build(ev)
    mock_router = FallbackLLMRouter(
        config=LLMRoutingConfig(
            fallback_enabled=False,
            slots=[
                LLMProviderSlotConfig(
                    slot=1,
                    provider="mock",
                    model="nvidia/nemotron-3.5-super-vl:free",
                    api_key=SecretStr("ctrl8-mock-key"),
                    priority=1,
                    max_retries=0,
                    provider_options={
                        "mock_handler": lambda req_obj, s: json.dumps(
                            build_evidence_bound_mock_response(ctrl8_case, req_obj)
                        )
                    },
                )
            ],
        ),
        sleep_fn=lambda _: None,
    )
    res = AnswerGenerator(llm_router=mock_router).generate(bundle, evaluation_result=ev, query_analysis=qa, enforce_upload_ownership=True)
    aq = evaluate_answer_quality(ctrl8_case, res)
    assert res.response_status == "insufficient_evidence"
    assert res.grounded is False
    assert res.citations == []
    assert aq.status_ok is True
    assert aq.abstention_correct is True
    assert aq.hallucination_detected is False
