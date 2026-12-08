"""
Controlled Phase 10 Evaluation Runner (`backend/scripts/phase10_eval.py`).

Evaluates the integrated Phase 7 -> 8 -> 9 -> 10 pipeline over canonical
UpToSkills Knowledge Base records and controlled fixtures defined in
`backend/generation/eval_dataset.json`, reporting:
- answer_correctness
- evidence_groundedness
- citation_precision
- citation_validity
- abstention_correctness
- latency metrics (avg_latency_ms, p95_latency_ms)

Runs offline with deterministic mocked LLM responses by default; pass `--live`
to execute opt-in live model evaluation via `FallbackLLMRouter`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import chromadb
from chromadb.config import Settings
from pydantic import SecretStr

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.config import KB_SOURCE_PATH, load_environment
from backend.generation import (
    AnswerGenerationResult,
    AnswerGenerator,
    RAGPipelineOrchestrator,
)
from backend.ingestion.embeddings import EmbeddingService
from backend.ingestion.knowledge_base import KnowledgeBaseManager
from backend.llm import (
    FallbackLLMRouter,
    LLMProviderSlotConfig,
    LLMRoutingConfig,
    load_llm_routing_config,
)
from backend.retrieval import (
    ContextBuilder,
    EvidenceEvaluator,
    PlatformChunkEvidence,
    PlatformKBRetriever,
    QueryEmbeddingService,
    RetrievalRequest,
    RetrievalResult,
    SemanticRetrievalEngine,
    TrustedAuthContext,
    UploadedChunkEvidence,
)

DEFAULT_EVAL_DATASET_PATH = _REPO_ROOT / "backend" / "generation" / "eval_dataset.json"


def _percentile_95(values: List[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return round(ordered[idx], 2)


def _seed_isolated_kb_for_eval(tmp_dir: Path, record_ids: set[str]) -> tuple[Path, str, EmbeddingService]:
    emb_svc = EmbeddingService(batch_size=8)
    full_kb = json.loads(KB_SOURCE_PATH.read_text(encoding="utf-8"))
    subset = dict(full_kb)
    subset["products"] = [
        {**prod, "records": [r for r in prod.get("records", []) if r.get("record_id") in record_ids]}
        for prod in full_kb.get("products", [])
    ]
    sub_json = tmp_dir / "eval_kb_subset.json"
    sub_json.write_text(json.dumps(subset), encoding="utf-8")

    chroma_dir = tmp_dir / "eval_chroma"
    chroma_dir.mkdir(parents=True, exist_ok=True)
    col_name = "eval_phase10_kb"
    client = chromadb.PersistentClient(
        path=str(chroma_dir),
        settings=Settings(anonymized_telemetry=False, allow_reset=True),
    )
    kb_mgr = KnowledgeBaseManager(
        source_path=sub_json,
        persist_dir=chroma_dir,
        collection_name=col_name,
        embed_function=emb_svc.embed_texts,
    )
    chunks = [c for pk, r in kb_mgr._iter_records(subset) for c in kb_mgr.build_record_chunks(pk, r)]
    col = client.get_or_create_collection(name=col_name, metadata={"hnsw:space": "cosine"})
    if chunks:
        col.upsert(
            ids=[c["chunk_id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            embeddings=emb_svc.embed_texts([c["text"] for c in chunks]),
            metadatas=[c["metadata"] for c in chunks],
        )
    return chroma_dir, col_name, emb_svc


def run_evaluation_suite(
    dataset_path: Optional[Path] = None,
    *,
    live: bool = False,
    work_dir: Optional[Path] = None,
    auth_context: Optional[TrustedAuthContext] = None,
) -> Dict[str, Any]:
    """Executes all controlled Phase 10 benchmark cases and computes structured metrics."""
    ds_path = dataset_path or DEFAULT_EVAL_DATASET_PATH
    dataset = json.loads(ds_path.read_text(encoding="utf-8"))
    cases = dataset.get("cases", [])

    all_record_ids: set[str] = set()
    for c in cases:
        for rid in c.get("expected_record_ids", []):
            if rid.startswith(("UPT-", "INTERNOPS-")):
                all_record_ids.add(rid)
    all_record_ids.update(
        {"INTERNOPS-TASKS-001", "UPT-JOBFLOW-001", "UPT-STUDENT-INTERNSHIPS-001", "INTERNOPS-ATTENDANCE-001", "UPT-LEAGUES-001", "INTERNOPS-DASHBOARD-001"}
    )

    if live:
        load_environment()
        live_router = FallbackLLMRouter(config=load_llm_routing_config())
    else:
        live_router = None

    tmp_ctx = (
        None
        if work_dir is not None
        else tempfile.TemporaryDirectory(prefix="p10_eval_", ignore_cleanup_errors=True)
    )
    try:
        tmp_path = work_dir if work_dir is not None else Path(tmp_ctx.name)
        chroma_dir, col_name, emb_svc = _seed_isolated_kb_for_eval(tmp_path, all_record_ids)

        kb_ret = PlatformKBRetriever(persist_dir=chroma_dir, collection_name=col_name)
        ret_engine = SemanticRetrievalEngine(
            embedding_service=QueryEmbeddingService(embedding_service=emb_svc),
            platform_retriever=kb_ret,
        )
        evaluator = EvidenceEvaluator(enable_llm_evaluation=False)
        builder = ContextBuilder()

        case_reports: List[Dict[str, Any]] = []
        latencies: List[float] = []

        total_correct = 0
        total_grounded = 0
        total_valid_citations = 0
        total_emitted_citations = 0
        total_precise_citations = 0
        abstention_cases = [c for c in cases if c.get("expect_abstention")]
        correct_abstentions = 0

        for case in cases:
            query = case["query"]
            mock_payload = case.get("mock_llm_response") or {
                "answer": "Verified answer unavailable.",
                "cited_ids": [],
                "limitations": [],
                "unverified_aspects": [],
            }
            if live and live_router is not None:
                router = live_router
            else:
                router = FallbackLLMRouter(
                    config=LLMRoutingConfig(
                        slots=[
                            LLMProviderSlotConfig(
                                slot=1,
                                provider="mock",
                                model="nvidia/nemotron-3.5-super-vl:free",
                                api_key=SecretStr("mock-eval-key"),
                                priority=1,
                                provider_options={
                                    "mock_handler": lambda req, s, p=mock_payload: json.dumps(p)
                                },
                            )
                        ]
                    )
                )

            generator = AnswerGenerator(llm_router=router)
            orch = RAGPipelineOrchestrator(
                retrieval_engine=ret_engine,
                evidence_evaluator=evaluator,
                context_builder=builder,
                answer_generator=generator,
            )

            t0 = time.perf_counter()
            if case.get("synthetic_conflict_fixture"):
                conflict_ret = RetrievalResult(
                    query=query,
                    normalized_query=query,
                    retrieval_scope="hybrid",
                    retrieval_success=True,
                    uploaded_document_results=[
                        UploadedChunkEvidence(
                            collection="uptoskills_rag",
                            document_id="doc_policy_conflict",
                            chunk_id="doc_policy_conflict_c0",
                            owner_user_id="eval_user",
                            filename="uploaded_agreement.pdf",
                            page_number=1,
                            content="Uploaded agreement specifies mentor review is mandatory and takes 30 days for notice.",
                            distance=0.22,
                            similarity=0.78,
                            rank=1,
                        )
                    ],
                    platform_results=[
                        PlatformChunkEvidence(
                            collection=col_name,
                            record_id="INTERNOPS-PORTAL-001",
                            chunk_id="INTERNOPS-PORTAL-001_0",
                            title="InternOps Portal",
                            product_key="internops",
                            product_name="InternOps Portal",
                            section="Policy",
                            verification_level="verified",
                            route_only=False,
                            interactions_pending=False,
                            content="InternOps Portal guidance states mentor review is optional and takes 90 days for notice.",
                            distance=0.26,
                            similarity=0.74,
                            rank=1,
                        )
                    ],
                    total_results=2,
                    uploaded_search_executed=True,
                    platform_search_executed=True,
                )
                ev_res = evaluator.evaluate(conflict_ret, auth_context=auth_context)
                ctx = builder.build(ev_res)
                res: AnswerGenerationResult = generator.generate(
                    ctx,
                    evaluation_result=ev_res,
                    auth_context=auth_context,
                )
                context_map_ids = {ref.source_id if hasattr(ref, "source_id") else (ref.record_id or ref.document_id or ref.chunk_id) for ref in ctx.citation_map}
            else:
                # For platform eval cases, force platform scope explicitly so KB retrieval runs cleanly
                req = RetrievalRequest(query=query, requested_scope="platform_knowledge_base", top_k=5)
                res = orch.run(req, auth_context=auth_context)
                # Separate context validity (retrieved sources) from expected-record precision
                context_map_ids = {s.source_id for s in res.retrieved_sources if s.source_id}
                if not context_map_ids:
                    context_map_ids = {c.source_id for c in res.citations if c.source_id}

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            latencies.append(elapsed_ms)

            status_ok = res.response_status in case["expected_status"]
            ans_lower = res.answer.lower()
            kw_ok = all(kw.lower() in ans_lower for kw in case.get("expected_answer_keywords", []))
            case_correct = status_ok and kw_ok
            if case_correct:
                total_correct += 1

            # Evidence groundedness: either valid citations exist without fabricated IDs, or abstained appropriately
            is_abstained = res.response_status in (
                "clarification_required",
                "insufficient_evidence",
                "out_of_domain",
            )
            grounded_ok = (not res.rejected_citation_ids) and (
                (is_abstained and case.get("expect_abstention"))
                or (not case.get("expect_abstention") and res.grounded and len(res.citations) >= 1)
            )
            if grounded_ok:
                total_grounded += 1

            if case.get("expect_abstention") and is_abstained:
                correct_abstentions += 1

            emitted = len(res.citations)
            total_emitted_citations += emitted
            expected_set = set(case.get("expected_record_ids") or [])
            rejected_set = set(res.rejected_citation_ids)
            valid_cits = sum(
                1
                for cit in res.citations
                if cit.source_id in context_map_ids and cit.citation_id not in rejected_set
            )
            precise_cits = sum(1 for cit in res.citations if cit.source_id in expected_set) if expected_set else 0
            total_valid_citations += valid_cits
            total_precise_citations += precise_cits

            case_reports.append(
                {
                    "case_id": case["case_id"],
                    "category": case["category"],
                    "response_status": res.response_status,
                    "status_ok": status_ok,
                    "keywords_ok": kw_ok,
                    "grounded_ok": grounded_ok,
                    "emitted_citations": [c.source_id for c in res.citations],
                    "rejected_citation_ids": res.rejected_citation_ids,
                    "latency_ms": elapsed_ms,
                }
            )

    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    n = max(len(cases), 1)
    cit_denom = total_emitted_citations if total_emitted_citations > 0 else 1
    metrics = {
        "dataset": dataset.get("dataset_name"),
        "mode": "live" if live else "mocked_deterministic",
        "case_count": len(cases),
        "answer_correctness": round(total_correct / n, 4),
        "evidence_groundedness": round(total_grounded / n, 4),
        "citation_validity": round(total_valid_citations / cit_denom, 4) if total_emitted_citations else 1.0,
        "citation_precision": round(total_precise_citations / cit_denom, 4) if total_emitted_citations else 1.0,
        "abstention_correctness": round(
            correct_abstentions / max(len(abstention_cases), 1), 4
        ),
        "avg_latency_ms": round(sum(latencies) / n, 2),
        "p95_latency_ms": _percentile_95(latencies),
        "cases": case_reports,
    }
    return metrics


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 10 controlled KB evaluation suite.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use live `.env` LLM providers via FallbackLLMRouter instead of mocked responses.",
    )
    args = parser.parse_args(argv)
    report = run_evaluation_suite(live=args.live)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
