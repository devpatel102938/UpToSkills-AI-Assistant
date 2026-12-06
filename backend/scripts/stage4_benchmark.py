"""
Stage 4 — Reproducible RAG Benchmark CLI (`backend/scripts/stage4_benchmark.py`).

Executes the full curated-KB benchmark offline using isolated ChromaDB storage
and deterministic prompt-bound mocks by default. Live LLM evaluation requires
explicit `--live` and bounded `--max-cases` / `--slot` flags.

Examples:
    python backend/scripts/stage4_benchmark.py
    python backend/scripts/stage4_benchmark.py --provider-eval --output-dir docs/benchmarks/latest
    python backend/scripts/stage4_benchmark.py --live --max-cases 4 --slot 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.eval.dataset import DEFAULT_BENCHMARK_DATASET_PATH
from backend.eval.reporter import write_benchmark_reports
from backend.eval.runner import run_stage4_benchmark


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Stage 4 UpToSkills RAG Benchmark (offline isolated by default)."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_BENCHMARK_DATASET_PATH,
        help="Path to versioned benchmark JSON dataset.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Retrieval Top-K cutoff (default: 5).",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Optional cap on number of benchmark cases evaluated.",
    )
    parser.add_argument(
        "--category",
        action="append",
        dest="categories",
        default=None,
        help="Filter benchmark run to specific category (repeatable).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write JSON, Markdown, and CSV benchmark artifacts.",
    )
    parser.add_argument(
        "--provider-eval",
        action="store_true",
        help="Also run isolated provider-slot evaluation over fixed ContextBundles.",
    )
    parser.add_argument(
        "--slot",
        type=int,
        action="append",
        dest="slots",
        choices=(1, 2, 3, 4),
        default=None,
        help="Restrict isolated provider evaluation to specific slot(s) 1-4.",
    )
    parser.add_argument(
        "--skip-fault-suite",
        action="store_true",
        help="Skip deterministic fault-injection resilience scenarios.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Opt-in live LLM API execution using `.env` credentials (disabled by default).",
    )
    parser.add_argument(
        "--use-llm-eval",
        action="store_true",
        help="Enable Phase 9 LLM evidence evaluation when `--live` is also active.",
    )
    args = parser.parse_args(argv)

    report = run_stage4_benchmark(
        dataset_path=args.dataset,
        top_k=args.top_k,
        live=args.live,
        max_cases=args.max_cases,
        categories=args.categories,
        include_fault_suite=not args.skip_fault_suite,
        include_provider_eval=args.provider_eval,
        provider_eval_slots=args.slots,
        use_llm_evaluation=args.use_llm_eval,
    )

    written = None
    if args.output_dir is not None:
        paths = write_benchmark_reports(report, args.output_dir)
        written = {k: str(v) for k, v in paths.items()}

    summary_out = {
        "execution_mode": report.execution_mode,
        "dataset": f"{report.dataset_name} v{report.dataset_version}",
        "kb_records_indexed_isolated": report.kb_records_indexed_isolated,
        "kb_chunks_indexed_isolated": report.kb_chunks_indexed_isolated,
        "cases_evaluated": len(report.cases),
        "retrieval_summary": report.retrieval_summary.model_dump(),
        "answer_summary": report.answer_summary.model_dump(),
        "citation_summary": report.citation_summary.model_dump(),
        "reliability_summary": report.reliability_summary.model_dump(),
        "performance_summary": report.performance_summary.model_dump(),
        "fault_injection_passed": sum(1 for f in report.fault_injection_results if f.passed),
        "fault_injection_total": len(report.fault_injection_results),
        "provider_evaluations_count": len(report.provider_evaluations),
        "artifacts_written": written,
    }
    print(json.dumps(summary_out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
