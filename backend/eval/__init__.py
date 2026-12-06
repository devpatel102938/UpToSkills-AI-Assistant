"""
Stage 4 — Benchmark QA & Evaluation Framework (`backend/eval`).

Provides:
- Versioned curated-KB benchmark dataset (`benchmark_dataset.json`) + integrity validation
- Retrieval ranking metrics (`Precision@K`, `Recall@K`, `MRR`, `nDCG@K`, retrieval hit rate)
- Documented answer & citation evaluation rubrics
- Isolated full-KB benchmark runner supporting offline deterministic and opt-in live runs
- Separate provider & fault-injection reliability evaluation
- JSON, Markdown, and CSV benchmark report exports
"""

from backend.eval.models import (
    AggregateAnswerSummary,
    AggregateCitationSummary,
    AggregatePerformanceSummary,
    AggregateReliabilitySummary,
    AggregateRetrievalSummary,
    AnswerQualityMetrics,
    AnswerabilityStatus,
    BenchmarkCase,
    BenchmarkDataset,
    BenchmarkReport,
    CaseEvaluationResult,
    CitationQualityMetrics,
    DifficultyLevel,
    ExecutionMode,
    FaultScenarioResult,
    LatencyStats,
    PerformanceCaseMetrics,
    ProviderSlotEvalResult,
    QueryCategory,
    RetrievalCaseMetrics,
    ThresholdProposal,
)

__all__ = [
    "AggregateAnswerSummary",
    "AggregateCitationSummary",
    "AggregatePerformanceSummary",
    "AggregateReliabilitySummary",
    "AggregateRetrievalSummary",
    "AnswerQualityMetrics",
    "AnswerabilityStatus",
    "BenchmarkCase",
    "BenchmarkDataset",
    "BenchmarkReport",
    "CaseEvaluationResult",
    "CitationQualityMetrics",
    "DifficultyLevel",
    "ExecutionMode",
    "FaultScenarioResult",
    "LatencyStats",
    "PerformanceCaseMetrics",
    "ProviderSlotEvalResult",
    "QueryCategory",
    "RetrievalCaseMetrics",
    "ThresholdProposal",
]
