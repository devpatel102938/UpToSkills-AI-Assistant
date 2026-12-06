"""
Benchmark report serialization in JSON, Markdown, and CSV formats (`backend/eval/reporter.py`).

All outputs record execution mode (`offline_mocked` vs `live_real_api`), keep numerical
thresholds explicitly marked `PROPOSED_PENDING_APPROVAL`, and never expose secrets.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict

from backend.eval.models import BenchmarkReport


def render_markdown_report(report: BenchmarkReport) -> str:
    """Renders a clean human-readable Markdown QA benchmark summary."""
    ret = report.retrieval_summary
    ans = report.answer_summary
    cit = report.citation_summary
    rel = report.reliability_summary
    perf = report.performance_summary

    lines = [
        "# UpToSkills AI Assistant — Stage 4 RAG Benchmark Report",
        "",
        f"- **Dataset:** `{report.dataset_name}` (`v{report.dataset_version}`)",
        f"- **Generated (UTC):** {report.generated_at_utc}",
        f"- **Execution Mode:** `{report.execution_mode}`",
        f"- **Isolated KB Indexed:** `{report.kb_records_indexed_isolated}` records / `{report.kb_chunks_indexed_isolated}` chunks (`top_k={report.top_k}`)",
        f"- **Production Readiness Declared:** `{report.production_readiness_declared}` — *{report.production_readiness_note}*",
        "",
        "---",
        "",
        "## 1. Executive Metric Summary",
        "",
        "### A. Retrieval Quality",
        "| Metric | Observed Value |",
        "|---|---:|",
        f"| Evaluated Cases (Answerable / Route-Only) | {ret.evaluated_cases} |",
        f"| Precision@{ret.top_k} | {ret.mean_precision_at_k:.4f} |",
        f"| Recall@{ret.top_k} | {ret.mean_recall_at_k:.4f} |",
        f"| Mean Reciprocal Rank (MRR@{ret.top_k}) | {ret.mean_mrr:.4f} |",
        f"| nDCG@{ret.top_k} | {ret.mean_ndcg_at_k:.4f} |",
        f"| Relevant Evidence Retrieval Rate (Any Expected Hit) | {ret.relevant_evidence_retrieval_rate:.4f} |",
        f"| Full Recall Rate (All Expected Hits) | {ret.full_recall_rate:.4f} |",
        f"| Selected Context Recall (Post-Phase 9) | {ret.mean_context_recall:.4f} |",
        "",
        "### B. Answer Quality & Groundedness (Documented Rubric)",
        f"> **{ans.rubric_method}:** {ans.human_review_note}",
        "",
        "| Metric | Observed Value |",
        "|---|---:|",
        f"| Mean Factual Correctness (Rubric Alignment) | {ans.mean_factual_correctness:.4f} |",
        f"| Mean Answer Completeness | {ans.mean_completeness:.4f} |",
        f"| Mean Query Relevance | {ans.mean_relevance:.4f} |",
        f"| Mean Groundedness | {ans.mean_groundedness:.4f} |",
        f"| Hallucination Indicator Rate | {ans.hallucination_indicator_rate:.4f} |",
        f"| Abstention Accuracy ({ans.abstention_cases} cases) | {ans.abstention_accuracy:.4f} |",
        f"| Composite Rubric Score | {ans.mean_composite_rubric_score:.4f} |",
        "",
        "### C. Citation Quality",
        "| Metric | Observed Value |",
        "|---|---:|",
        f"| Emitted Citations (Valid / Precise / Total) | {cit.total_valid_citations} / {cit.total_precise_citations} / {cit.total_emitted_citations} |",
        f"| Citation Validity | {cit.citation_validity:.4f} |",
        f"| Citation Precision | {cit.citation_precision:.4f} |",
        f"| Mean Citation Recall | {cit.mean_citation_recall:.4f} |",
        f"| Mean Inline Bracket Alignment | {cit.mean_inline_bracket_alignment:.4f} |",
        f"| Cases Missing Expected Citations | {cit.cases_with_missing_citations} |",
        f"| Cases With Unsupported Citations | {cit.cases_with_unsupported_citations} |",
        "",
        "### D. Pipeline Reliability",
        "| Metric | Observed Value |",
        "|---|---:|",
        f"| Generation Success Rate ({rel.generation_attempted_cases} target cases) | {rel.generation_success_rate:.4f} |",
        f"| Retrieval Vector/Engine Failures | {rel.retrieval_failure_count} ({rel.retrieval_failure_rate:.4f}) |",
        f"| Phase 7 Scope Short-Circuits (Clarification/OOD) | {rel.scope_short_circuit_count} |",
        f"| Unexpected False Contradiction Statuses | {rel.unexpected_contradiction_count} |",
        f"| Unanswerable Category Accuracy ({rel.unanswerable_cases} cases) | {rel.unanswerable_correct_rate:.4f} |",
        f"| Personal-Data Abstention Accuracy ({rel.personal_data_abstention_cases} cases) | {f'{rel.personal_data_abstention_correct_rate:.4f}' if rel.personal_data_abstention_correct_rate is not None else 'N/A'} |",
        f"| Degraded Mode Count / Rate | {rel.degraded_mode_count} ({rel.degraded_mode_rate:.4f}) |",
        f"| Fallback Triggered Cases | {rel.fallback_triggered_cases} |",
        "",
        "### E. Performance & Token Usage",
        "| Stage | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) |",
        "|---|---:|---:|---:|---:|",
        f"| Retrieval | {perf.retrieval_latency.mean_ms:.2f} | {perf.retrieval_latency.p50_ms:.2f} | {perf.retrieval_latency.p95_ms:.2f} | {perf.retrieval_latency.max_ms:.2f} |",
        f"| Evidence Evaluation | {perf.evidence_evaluation_latency.mean_ms:.2f} | {perf.evidence_evaluation_latency.p50_ms:.2f} | {perf.evidence_evaluation_latency.p95_ms:.2f} | {perf.evidence_evaluation_latency.max_ms:.2f} |",
        f"| Answer Generation | {perf.generation_latency.mean_ms:.2f} | {perf.generation_latency.p50_ms:.2f} | {perf.generation_latency.p95_ms:.2f} | {perf.generation_latency.max_ms:.2f} |",
        f"| LLM Provider Calls | {perf.provider_latency.mean_ms:.2f} | {perf.provider_latency.p50_ms:.2f} | {perf.provider_latency.p95_ms:.2f} | {perf.provider_latency.max_ms:.2f} |",
        f"| **Total End-to-End Pipeline** | **{perf.total_pipeline_latency.mean_ms:.2f}** | **{perf.total_pipeline_latency.p50_ms:.2f}** | **{perf.total_pipeline_latency.p95_ms:.2f}** | **{perf.total_pipeline_latency.max_ms:.2f}** |",
        "",
        f"- **Token Usage Summary (`{perf.execution_mode}`):** Prompt={perf.total_prompt_tokens}, Completion={perf.total_completion_tokens}, Total={perf.total_tokens}; LLM Requests={perf.total_llm_requests}, Retries={perf.total_llm_retries}, Fallbacks={perf.total_fallbacks}",
        "",
        "---",
        "",
        "## 2. Proposed Thresholds (Pending Lead Approval — Not Final Gates)",
        "",
        "| Metric | Proposed Target | Observed | Meets Proposal | Status |",
        "|---|---|---|---|---|",
    ]

    for th in report.proposed_thresholds:
        meets_str = "N/A" if th.meets_proposal is None else ("Yes" if th.meets_proposal else "No")
        lines.append(
            f"| {th.metric} | `{th.proposed_target}` | {th.observed_value} | {meets_str} | `{th.approval_status}` |"
        )

    lines.extend(["", "---", "", "## 3. Breakdown by Query Category", ""])
    lines.extend(
        [
            "| Category | Cases | Rubric Passed | Recall@K | MRR | Completeness | Groundedness | Hallucinations | p50 ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for cat, stats in report.category_breakdown.items():
        rec_s = f"{stats['mean_recall_at_k']:.4f}" if stats["mean_recall_at_k"] is not None else "N/A"
        mrr_s = f"{stats['mean_mrr']:.4f}" if stats["mean_mrr"] is not None else "N/A"
        lines.append(
            f"| {cat} | {stats['count']} | {stats['passed_rubric']}/{stats['count']} | {rec_s} | {mrr_s} | {stats['mean_completeness']:.4f} | {stats['mean_groundedness']:.4f} | {stats['hallucination_count']} | {stats['p50_total_ms']:.2f} |"
        )

    if report.provider_evaluations:
        lines.extend(["", "---", "", "## 4. Isolated Provider Evaluation (Fixed ContextBundles)", ""])
        lines.extend(
            [
                "| Slot | Provider | Model | Mode | Samples | Error Rate | Completeness | Groundedness | Cit Validity | Cit Recall | p50 ms |",
                "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for pv in report.provider_evaluations:
            lines.append(
                f"| {pv.slot} | `{pv.provider}` | `{pv.model}` | `{pv.execution_mode}` | {pv.sample_count} | {pv.error_rate:.4f} | {pv.mean_completeness:.4f} | {pv.mean_groundedness:.4f} | {pv.citation_validity:.4f} | {pv.mean_citation_recall:.4f} | {pv.latency.p50_ms:.2f} |"
            )

    if report.fault_injection_results:
        lines.extend(["", "---", "", "## 5. Fault-Injection & Resilience Verification", ""])
        lines.extend(
            [
                "| Scenario ID | Result | Observed Status | Description |",
                "|---|---|---|---|",
            ]
        )
        for f in report.fault_injection_results:
            res_tag = "PASS" if f.passed else "FAIL"
            lines.append(f"| `{f.scenario_id}` | **{res_tag}** | `{f.observed_status}` | {f.description} |")

    weak_cases = [c for c in report.cases if not c.passed_rubric or c.retrieval.evaluated and not c.retrieval.full_recall_hit]
    if weak_cases:
        lines.extend(["", "---", "", "## 6. Observed Gaps & Sub-Optimal Cases", ""])
        lines.extend(
            [
                "| Question ID | Category | Status | Recall@K | Missed Points / Missing Citations / Indicators |",
                "|---|---|---|---:|---|",
            ]
        )
        for wc in weak_cases:
            notes = []
            if wc.retrieval.evaluated and not wc.retrieval.full_recall_hit:
                missing_ret = [r for r in wc.retrieval.expected_record_ids if r not in wc.retrieval.retrieved_record_ids]
                if missing_ret:
                    notes.append(f"Missed retrieval: {missing_ret}")
            if not wc.answer_quality.status_ok:
                notes.append(f"Status {wc.response_status} not in {wc.expected_status}")
            if wc.answer_quality.missed_points:
                notes.append(f"Missed {len(wc.answer_quality.missed_points)} answer pt(s)")
            if wc.citation_quality.missing_citations:
                notes.append(f"Missing citations: {wc.citation_quality.missing_citations}")
            if wc.answer_quality.hallucination_indicators:
                notes.append(f"Flags: {wc.answer_quality.hallucination_indicators}")
            lines.append(
                f"| `{wc.question_id}` | {wc.category} | `{wc.response_status}` | {wc.retrieval.recall_at_k:.4f} | {'; '.join(notes)} |"
            )

    if report.coverage_gaps:
        lines.extend(["", "---", "", "## 7. Explicit Curated KB Coverage Gaps", ""])
        for gap in report.coverage_gaps:
            lines.append(f"- {gap}")

    lines.append("")
    return "\n".join(lines)


def write_benchmark_reports(
    report: BenchmarkReport,
    output_dir: Path,
    *,
    prefix: str = "stage4_benchmark",
) -> Dict[str, Path]:
    """Writes JSON, Markdown, and CSV benchmark reports cleanly to `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{prefix}_report.json"
    md_path = output_dir / f"{prefix}_report.md"
    csv_path = output_dir / f"{prefix}_cases.csv"

    json_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "question_id",
                "category",
                "difficulty",
                "answerability",
                "response_status",
                "expected_status",
                "status_ok",
                "passed_rubric",
                "precision_at_k",
                "recall_at_k",
                "mrr",
                "ndcg_at_k",
                "completeness",
                "factual_correctness",
                "groundedness",
                "hallucination_detected",
                "citation_validity",
                "citation_precision",
                "citation_recall",
                "missing_citations",
                "unsupported_citations",
                "retrieval_ms",
                "evidence_evaluation_ms",
                "generation_ms",
                "provider_ms",
                "total_pipeline_ms",
                "selected_model",
                "error_categories",
            ],
        )
        writer.writeheader()
        for c in report.cases:
            writer.writerow(
                {
                    "question_id": c.question_id,
                    "category": c.category,
                    "difficulty": c.difficulty,
                    "answerability": c.answerability,
                    "response_status": c.response_status,
                    "expected_status": ";".join(c.expected_status),
                    "status_ok": c.answer_quality.status_ok,
                    "passed_rubric": c.passed_rubric,
                    "precision_at_k": c.retrieval.precision_at_k,
                    "recall_at_k": c.retrieval.recall_at_k,
                    "mrr": c.retrieval.mrr,
                    "ndcg_at_k": c.retrieval.ndcg_at_k,
                    "completeness": c.answer_quality.completeness,
                    "factual_correctness": c.answer_quality.factual_correctness,
                    "groundedness": c.answer_quality.groundedness,
                    "hallucination_detected": c.answer_quality.hallucination_detected,
                    "citation_validity": c.citation_quality.citation_validity,
                    "citation_precision": c.citation_quality.citation_precision,
                    "citation_recall": ""
                    if c.citation_quality.citation_recall is None
                    else c.citation_quality.citation_recall,
                    "missing_citations": ";".join(c.citation_quality.missing_citations),
                    "unsupported_citations": ";".join(c.citation_quality.unsupported_citations),
                    "retrieval_ms": c.performance.retrieval_latency_ms,
                    "evidence_evaluation_ms": c.performance.evidence_evaluation_latency_ms,
                    "generation_ms": c.performance.generation_latency_ms,
                    "provider_ms": c.performance.provider_latency_ms,
                    "total_pipeline_ms": c.performance.total_pipeline_latency_ms,
                    "selected_model": c.selected_model or "",
                    "error_categories": ";".join(c.error_categories),
                }
            )

    return {"json": json_path, "markdown": md_path, "csv": csv_path}
