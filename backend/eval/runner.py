"""
Reproducible Stage 4 Benchmark Execution Runner (`backend/eval/runner.py`).

Runs Phases 7 -> 8 -> 9a -> 9b -> 10 end-to-end against an isolated ChromaDB copy of
the full curated KB (never touching live ChromaDB, SQLite metadata, `.env`, or raw JSON)
and produces structured `BenchmarkReport` outputs for offline or bounded opt-in live runs.
"""

from __future__ import annotations

import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import chromadb
from chromadb.config import Settings
from pydantic import SecretStr

from backend.config import KB_SOURCE_PATH, load_environment
from backend.eval.dataset import DEFAULT_BENCHMARK_DATASET_PATH, load_benchmark_dataset
from backend.eval.metrics import (
    aggregate_case_metrics,
    compute_retrieval_metrics,
    deduplicate_ranked_record_ids,
    evaluate_answer_quality,
    evaluate_citation_quality,
    extract_performance_metrics,
)
from backend.eval.models import (
    BenchmarkCase,
    BenchmarkReport,
    CaseEvaluationResult,
    ExecutionMode,
    FaultScenarioResult,
    ProviderSlotEvalResult,
)
from backend.eval.provider_eval import (
    build_evidence_bound_mock_response,
    evaluate_all_provider_slots,
    extract_prompt_citation_map,
    run_reliability_fault_suite,
)
from backend.generation.generator import AnswerGenerator
from backend.ingestion.embeddings import EmbeddingService
from backend.ingestion.knowledge_base import KnowledgeBaseManager
from backend.llm import (
    FallbackLLMRouter,
    LLMGenerationRequest,
    LLMProviderSlotConfig,
    LLMRoutingConfig,
    load_llm_routing_config,
)
from backend.query.understanding import QueryUnderstandingEngine
from backend.retrieval import (
    ContextBuilder,
    EvidenceEvaluator,
    PlatformKBRetriever,
    QueryEmbeddingService,
    RetrievalRequest,
    SemanticRetrievalEngine,
    TrustedAuthContext,
)
from backend.retrieval.phase9_models import ContextBundle


def seed_isolated_full_kb(
    work_dir: Path,
    *,
    kb_path: Optional[Path] = None,
    collection_name: str = "stage4_bench_kb",
    embedding_service: Optional[EmbeddingService] = None,
) -> Tuple[Path, str, EmbeddingService, int, int]:
    """
    Indexes ALL records from `uptoskills_collection.json` into a clean isolated ChromaDB
    directory without mutating live `backend/storage/chroma` or `metadata.db`.
    """
    src_path = kb_path or KB_SOURCE_PATH
    emb_svc = embedding_service or EmbeddingService(batch_size=16)
    kb_payload = json.loads(src_path.read_text(encoding="utf-8"))

    chroma_dir = work_dir / "stage4_chroma"
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(chroma_dir),
        settings=Settings(anonymized_telemetry=False, allow_reset=True),
    )
    kb_mgr = KnowledgeBaseManager(
        source_path=src_path,
        persist_dir=chroma_dir,
        collection_name=collection_name,
        embed_function=emb_svc.embed_texts,
    )

    chunks: List[Dict[str, Any]] = []
    record_ids: set[str] = set()
    for product_key, record in kb_mgr._iter_records(kb_payload):
        rid = str(record.get("record_id") or "")
        if rid:
            record_ids.add(rid)
        chunks.extend(kb_mgr.build_record_chunks(product_key, record))

    col = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    if chunks:
        col.upsert(
            ids=[c["chunk_id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            embeddings=emb_svc.embed_texts([c["text"] for c in chunks]),
            metadatas=[c["metadata"] for c in chunks],
        )

    return chroma_dir, collection_name, emb_svc, len(record_ids), len(chunks)


def run_stage4_benchmark(
    *,
    dataset_path: Optional[Path] = None,
    kb_path: Optional[Path] = None,
    work_dir: Optional[Path] = None,
    top_k: int = 5,
    live: bool = False,
    max_cases: Optional[int] = None,
    categories: Optional[Sequence[str]] = None,
    include_fault_suite: bool = True,
    include_provider_eval: bool = False,
    provider_eval_slots: Optional[Sequence[int]] = None,
    provider_eval_max_cases: int = 4,
    use_llm_evaluation: bool = False,
    auth_context: Optional[TrustedAuthContext] = None,
) -> BenchmarkReport:
    """
    Executes the full Stage 4 benchmark across isolated curated KB storage and returns
    a complete `BenchmarkReport`. Runs 100% offline unless `live=True` is explicitly passed.
    """
    dataset = load_benchmark_dataset(dataset_path=dataset_path, kb_path=kb_path)
    selected_cases = list(dataset.cases)
    if categories:
        allowed_cats = {c.strip() for c in categories if c.strip()}
        selected_cases = [c for c in selected_cases if c.category in allowed_cats]
    if max_cases is not None and max_cases > 0:
        selected_cases = selected_cases[:max_cases]

    mode: ExecutionMode = "live_real_api" if live else "offline_mocked"
    live_router: Optional[FallbackLLMRouter] = None
    if live:
        load_environment()
        live_router = FallbackLLMRouter(config=load_llm_routing_config())

    tmp_ctx = (
        None
        if work_dir is not None
        else tempfile.TemporaryDirectory(prefix="stage4_bench_", ignore_cleanup_errors=True)
    )
    try:
        root_dir = work_dir if work_dir is not None else Path(tmp_ctx.name)
        chroma_dir, col_name, emb_svc, rec_count, chunk_count = seed_isolated_full_kb(
            root_dir,
            kb_path=kb_path,
        )

        query_engine = QueryUnderstandingEngine()
        retrieval_engine = SemanticRetrievalEngine(
            query_engine=query_engine,
            embedding_service=QueryEmbeddingService(embedding_service=emb_svc),
            platform_retriever=PlatformKBRetriever(persist_dir=chroma_dir, collection_name=col_name),
        )
        evaluator = EvidenceEvaluator(
            llm_router=live_router,
            enable_llm_evaluation=(bool(use_llm_evaluation) and live),
        )
        context_builder = ContextBuilder()

        case_results: List[CaseEvaluationResult] = []
        fixed_bundles: Dict[str, ContextBundle] = {}
        first_answerable_bundle: Optional[ContextBundle] = None

        for case in selected_cases:
            t_total_0 = time.perf_counter()

            # Stage 7: Query Understanding
            t_q0 = time.perf_counter()
            q_analysis = query_engine.analyze(case.question)
            query_ms = round((time.perf_counter() - t_q0) * 1000.0, 2)

            # Stage 8: Semantic Retrieval
            eff_top_k = case.top_k if top_k == 5 else top_k
            req = RetrievalRequest(
                query=case.question,
                requested_scope=case.requested_scope,
                top_k=eff_top_k,
                phase7_analysis=q_analysis,
            )
            t_r0 = time.perf_counter()
            ret_res = retrieval_engine.retrieve(req, auth_context=auth_context)
            retrieval_ms = round((time.perf_counter() - t_r0) * 1000.0, 2)

            # Stage 9a & 9b: Evidence Evaluation & Context Building
            ev_res = evaluator.evaluate(ret_res, auth_context=auth_context)
            eval_ms = round(float(ev_res.evaluation_latency_ms or 0.0), 2)

            t_c0 = time.perf_counter()
            ctx_bundle = context_builder.build(ev_res)
            ctx_ms = round((time.perf_counter() - t_c0) * 1000.0, 2)

            if (
                case.answerability == "answerable"
                and ctx_bundle.evidence_count >= 1
                and not ctx_bundle.needs_clarification
            ):
                fixed_bundles[case.question_id] = ctx_bundle
                if first_answerable_bundle is None:
                    first_answerable_bundle = ctx_bundle

            # Stage 10: Answer Generation
            if live and live_router is not None:
                router = live_router
            else:
                router = FallbackLLMRouter(
                    config=LLMRoutingConfig(
                        fallback_enabled=False,
                        slots=[
                            LLMProviderSlotConfig(
                                slot=1,
                                provider="mock",
                                model="nvidia/nemotron-3.5-super-vl:free",
                                api_key=SecretStr("offline-benchmark-mock-key"),
                                priority=1,
                                max_retries=0,
                                provider_options={
                                    "mock_handler": lambda req_obj, s, c=case: json.dumps(
                                        build_evidence_bound_mock_response(c, req_obj)
                                    )
                                },
                            )
                        ],
                    ),
                    sleep_fn=lambda _: None,
                )

            generator = AnswerGenerator(llm_router=router)
            gen_res = generator.generate(
                ctx_bundle,
                evaluation_result=ev_res,
                query_analysis=q_analysis,
                auth_context=auth_context,
                enforce_upload_ownership=True,
            )
            gen_ms = round(float(gen_res.latency_ms or 0.0), 2)
            total_ms = round((time.perf_counter() - t_total_0) * 1000.0, 2)

            gen_res.latency_ms = total_ms
            gen_res.stage_latencies_ms = {
                "query_understanding_ms": query_ms,
                "retrieval_ms": retrieval_ms,
                "evidence_evaluation_ms": eval_ms,
                "context_building_ms": ctx_ms,
                "generation_ms": gen_ms,
                "provider_ms": round(
                    float(gen_res.provider_metadata.total_latency_ms)
                    if gen_res.provider_metadata is not None
                    else 0.0,
                    2,
                ),
                "total_pipeline_ms": total_ms,
            }

            ranked_retrieved = deduplicate_ranked_record_ids(ret_res)
            selected_ctx_ids = [
                ref.record_id or ref.document_id or ref.chunk_id
                for ref in ctx_bundle.citation_map
            ]
            non_scope_ret_errors = [
                e for e in ret_res.errors if getattr(e, "source", None) != "scope"
            ]
            scope_short = bool(
                not ret_res.retrieval_success
                and ret_res.errors
                and not non_scope_ret_errors
            )
            true_ret_success = ret_res.retrieval_success or scope_short
            ret_metrics = compute_retrieval_metrics(
                retrieved_records=ranked_retrieved,
                expected_records=case.expected_record_ids,
                selected_context_records=selected_ctx_ids,
                top_k=eff_top_k,
                retrieval_success=true_ret_success,
                scope_short_circuited=scope_short,
                retrieval_errors=[f"{e.code}: {e.message}" for e in non_scope_ret_errors],
            )
            ans_metrics = evaluate_answer_quality(case, gen_res, live_mode=live)
            cit_metrics = evaluate_citation_quality(
                case,
                gen_res,
                context_bundle=ctx_bundle,
            )
            perf_metrics = extract_performance_metrics(gen_res)

            err_cats: List[str] = []
            if gen_res.provider_metadata is not None:
                err_cats.extend(gen_res.provider_metadata.sanitized_error_categories)
            for err in gen_res.errors:
                if (
                    err.category
                    and err.category != "scope"
                    and err.category not in err_cats
                ):
                    err_cats.append(err.category)
            err_codes = [e.code for e in gen_res.errors]

            passed_rubric = bool(
                ans_metrics.status_ok
                and not ans_metrics.hallucination_detected
                and ans_metrics.completeness >= (0.5 if case.expected_answer_points else 0.0)
                and (not case.expected_citation_references or (cit_metrics.citation_validity == 1.0 and (cit_metrics.citation_recall or 0.0) >= 0.5))
                and (not ans_metrics.abstention_evaluated or ans_metrics.abstention_correct)
            )

            case_results.append(
                CaseEvaluationResult(
                    question_id=case.question_id,
                    question=case.question,
                    category=case.category,
                    difficulty=case.difficulty,
                    answerability=case.answerability,
                    response_status=gen_res.response_status,
                    expected_status=list(case.expected_status),
                    grounded=gen_res.grounded,
                    degraded_mode=gen_res.degraded_mode,
                    answer_preview=(gen_res.answer or "")[:240],
                    limitations=list(gen_res.limitations),
                    selected_provider=gen_res.generation_provider,
                    selected_model=gen_res.generation_model,
                    error_categories=list(dict.fromkeys(err_cats)),
                    error_codes=err_codes,
                    retrieval=ret_metrics,
                    answer_quality=ans_metrics,
                    citation_quality=cit_metrics,
                    performance=perf_metrics,
                    passed_rubric=passed_rubric,
                )
            )

        (
            ret_summary,
            ans_summary,
            cit_summary,
            rel_summary,
            perf_summary,
            cat_breakdown,
            proposed_thresholds,
        ) = aggregate_case_metrics(case_results, execution_mode=mode, top_k=top_k)

        fault_results: List[FaultScenarioResult] = []
        if include_fault_suite and first_answerable_bundle is not None:
            fault_results = run_reliability_fault_suite(first_answerable_bundle)

        provider_evals: List[ProviderSlotEvalResult] = []
        if include_provider_eval and fixed_bundles:
            subset_cases = [
                c for c in selected_cases if c.question_id in fixed_bundles
            ][: max(1, provider_eval_max_cases)]
            provider_evals = evaluate_all_provider_slots(
                cases=subset_cases,
                fixed_bundles=fixed_bundles,
                live=live,
                slot_filter=provider_eval_slots,
            )

        all_gaps = list(dataset.coverage_gaps_summary)
        for c in selected_cases:
            for g in c.coverage_gaps:
                if g not in all_gaps:
                    all_gaps.append(g)

        return BenchmarkReport(
            generated_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            dataset_name=dataset.dataset_name,
            dataset_version=dataset.version,
            execution_mode=mode,
            kb_source=dataset.kb_source,
            kb_records_indexed_isolated=rec_count,
            kb_chunks_indexed_isolated=chunk_count,
            top_k=top_k,
            retrieval_summary=ret_summary,
            answer_summary=ans_summary,
            citation_summary=cit_summary,
            reliability_summary=rel_summary,
            performance_summary=perf_summary,
            category_breakdown=cat_breakdown,
            proposed_thresholds=proposed_thresholds,
            fault_injection_results=fault_results,
            provider_evaluations=provider_evals,
            coverage_gaps=all_gaps,
            cases=case_results,
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
