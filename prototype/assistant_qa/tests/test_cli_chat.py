"""
Focused tests for `prototype/assistant_qa/cli_chat.py` and the `LocalAssistantAdapter`
provider latency vs total pipeline latency split.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import List

from pydantic import SecretStr

from backend.config import KB_SOURCE_PATH, METADATA_DB_PATH
from backend.generation import AnswerGenerator, RAGPipelineOrchestrator
from backend.ingestion.embeddings import EmbeddingService
from backend.ingestion.knowledge_base import KnowledgeBaseManager
from backend.llm import FallbackLLMRouter, LLMProviderSlotConfig, LLMRoutingConfig
from backend.query import QueryUnderstandingEngine
from backend.retrieval import (
    ContextBuilder,
    EvidenceEvaluator,
    PlatformKBRetriever,
    QueryEmbeddingService,
    SemanticRetrievalEngine,
    UploadedDocumentRetriever,
)
import chromadb
from chromadb.config import Settings

from prototype.assistant_qa.assistant_client import (
    AssistantCitation,
    AssistantClient,
    AssistantErrorInfo,
    AssistantEvidenceInfo,
    AssistantProviderInfo,
    AssistantQuery,
    AssistantResponse,
    AssistantSlotSummary,
    BackendStatusSnapshot,
    LocalAssistantAdapter,
    MockAssistantAdapter,
)
from prototype.assistant_qa import cli_chat

CLI_PATH = Path(__file__).resolve().parent.parent / "cli_chat.py"


def test_cli_detachability_no_backend_or_mock_imports():
    src = CLI_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename="cli_chat.py")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("backend")
                assert "MockAssistantAdapter" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("backend")
            for alias in node.names:
                assert alias.name != "MockAssistantAdapter"


def test_cli_loop_displays_all_fields_processes_independently_and_exits():
    seen_queries: List[AssistantQuery] = []

    class _StubRealLikeClient(AssistantClient):
        def get_status(self) -> BackendStatusSnapshot:
            return BackendStatusSnapshot(
                adapter_mode="local",
                backend_available=True,
                supports_upload_scopes=False,
                fallback_enabled=True,
                slots=[
                    AssistantSlotSummary(
                        slot=1,
                        provider="openai_compatible",
                        model="nvidia/nemotron-3.5-super-vl:free",
                        priority=1,
                        enabled=True,
                        has_api_key=True,
                        is_configured=True,
                    ),
                    AssistantSlotSummary(
                        slot=2,
                        provider="gemini",
                        model="gemini-3.8-flash",
                        priority=2,
                        enabled=True,
                        has_api_key=True,
                        is_configured=True,
                    ),
                ],
            )

        def ask(self, request: AssistantQuery) -> AssistantResponse:
            seen_queries.append(request)
            if "error" in request.query.lower():
                return AssistantResponse(
                    query=request.query,
                    normalized_query=request.query,
                    answer="Answer generation unavailable.",
                    response_status="generation_failed",
                    grounded=False,
                    success=False,
                    pipeline_latency_ms=1450.25,
                    provider_info=AssistantProviderInfo(
                        provider=None,
                        model=None,
                        latency_ms=1420.10,
                        fallback_count=1,
                        total_retry_count=2,
                        degraded_mode=True,
                        sanitized_error_categories=["transient_error", "quota_exhausted"],
                    ),
                    errors=[
                        AssistantErrorInfo(
                            code="GENERATION_PROVIDERS_FAILED",
                            stage="llm_generation",
                            category="quota_exhausted",
                            message="Providers exhausted.",
                        )
                    ],
                    retrieved_sources=[
                        AssistantCitation(
                            citation_id="C1",
                            source_id="INTERNOPS-TASKS-001",
                            title="Tasks — Task Workspace",
                            source_type="platform_knowledge_base",
                            collection="uptoskills_kb_v0_4",
                            section="subtabs",
                            source_url="https://internops.uptoskills.com/tasks",
                        )
                    ],
                )
            return AssistantResponse(
                query=request.query,
                normalized_query=request.query,
                answer="Find your assigned tasks in InternOps Task Workspace [C1].",
                response_status="answered_with_limitations",
                grounded=True,
                success=True,
                pipeline_latency_ms=3200.50,
                citations=[
                    AssistantCitation(
                        citation_id="C1",
                        source_id="INTERNOPS-TASKS-001",
                        title="Tasks — Task Workspace",
                        source_type="platform_knowledge_base",
                        collection="uptoskills_kb_v0_4",
                        section="subtabs",
                        source_url="https://internops.uptoskills.com/tasks",
                        interactions_pending=True,
                    )
                ],
                evidence=AssistantEvidenceInfo(groundedness_status="partially_grounded", evidence_count=1),
                provider_info=AssistantProviderInfo(
                    provider="openai_compatible",
                    model="nvidia/nemotron-3.5-super-vl:free",
                    latency_ms=2100.25,
                    fallback_count=0,
                    total_retry_count=0,
                ),
            )

    prompts = iter(["   ", "Where are my tasks?", "Trigger error case", "EXIT"])
    outputs: List[str] = []

    exit_code = cli_chat.main(
        ["--scope", "auto", "--top-k", "5"],
        client=_StubRealLikeClient(),
        input_fn=lambda _: next(prompts),
        output_fn=outputs.append,
    )

    assert exit_code == 0
    assert [q.query for q in seen_queries] == ["Where are my tasks?", "Trigger error case"]
    assert all(q.requested_scope == "auto" and q.top_k == 5 for q in seen_queries)

    full_output = "\n".join(outputs)
    assert "no conversation memory" in full_output.lower()
    assert "Where are my tasks?" in full_output
    assert "INTERNOPS-TASKS-001" in full_output
    assert "openai_compatible / nvidia/nemotron-3.5-super-vl:free" in full_output
    assert "Fallback Count        : 0" in full_output
    assert "Provider Latency      : 2100.25 ms" in full_output
    assert "Total Response Latency: 3200.50 ms" in full_output
    assert "GENERATION_PROVIDERS_FAILED" in full_output
    assert "Fallback Count        : 1" in full_output
    assert "Retrieved Evidence Sources (Not Answer Citations) (1):" in full_output
    assert "None (answer generation failed; no generated-answer citations verified)" in full_output
    assert "Provider Latency      : 1420.10 ms" in full_output
    assert "Total Response Latency: 1450.25 ms" in full_output


def test_cli_refuses_mock_adapter_and_handles_exceptions_safely():
    outputs: List[str] = []
    rc_mock = cli_chat.main([], client=MockAssistantAdapter(), input_fn=lambda _: "exit", output_fn=outputs.append)
    assert rc_mock == 1
    assert "MockAssistantAdapter is prohibited" in "\n".join(outputs)

    class _ExplodingClient(AssistantClient):
        def get_status(self) -> BackendStatusSnapshot:
            return BackendStatusSnapshot(adapter_mode="local", backend_available=True)

        def ask(self, request: AssistantQuery) -> AssistantResponse:
            raise RuntimeError("boom Authorization: Bearer sk-supersecretkey123456")

    err_outputs: List[str] = []
    prompts = iter(["Hello", "exit"])
    rc_err = cli_chat.main(
        [],
        client=_ExplodingClient(),
        input_fn=lambda _: next(prompts),
        output_fn=err_outputs.append,
    )
    assert rc_err == 0
    joined = "\n".join(err_outputs)
    assert "[CLI Error]" in joined
    assert "sk-supersecretkey123456" not in joined


def test_local_adapter_distinguishes_provider_latency_and_preserves_fail_closed_auth(tmp_path: Path):
    live_hash_before = hashlib.sha256(METADATA_DB_PATH.read_bytes()).hexdigest() if METADATA_DB_PATH.exists() else None

    emb_svc = EmbeddingService(batch_size=8)
    full_kb = json.loads(KB_SOURCE_PATH.read_text(encoding="utf-8"))
    subset = dict(full_kb)
    subset["products"] = [
        {
            **prod,
            "records": [
                r
                for r in prod.get("records", [])
                if r.get("record_id") in {"INTERNOPS-TASKS-001", "UPT-DISCOVER-001"}
            ],
        }
        for prod in full_kb.get("products", [])
    ]
    sub_json = tmp_path / "subset.json"
    sub_json.write_text(json.dumps(subset), encoding="utf-8")

    chroma_dir = tmp_path / "chroma"
    kb_mgr = KnowledgeBaseManager(
        source_path=sub_json,
        persist_dir=chroma_dir,
        collection_name="test_cli_kb",
        embed_function=emb_svc.embed_texts,
    )
    chunks = [c for pk, r in kb_mgr._iter_records(subset) for c in kb_mgr.build_record_chunks(pk, r)]
    client = chromadb.PersistentClient(path=str(chroma_dir), settings=Settings(anonymized_telemetry=False, allow_reset=True))
    col = client.get_or_create_collection(name="test_cli_kb", metadata={"hnsw:space": "cosine"})
    col.upsert(
        ids=[c["chunk_id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=emb_svc.embed_texts([c["text"] for c in chunks]),
        metadatas=[c["metadata"] for c in chunks],
    )

    ret_engine = SemanticRetrievalEngine(
        query_engine=QueryUnderstandingEngine(),
        embedding_service=QueryEmbeddingService(embedding_service=emb_svc),
        uploaded_retriever=UploadedDocumentRetriever(persist_dir=chroma_dir, collection_name="test_cli_rag"),
        platform_retriever=PlatformKBRetriever(persist_dir=chroma_dir, collection_name="test_cli_kb"),
    )
    router = FallbackLLMRouter(
        config=LLMRoutingConfig(
            slots=[
                LLMProviderSlotConfig(
                    slot=1,
                    provider="mock",
                    model="nvidia/nemotron-3.5-super-vl:free",
                    api_key=SecretStr("test-key-secret-value-1234"),
                    priority=1,
                    provider_options={
                        "mock_handler": lambda req, s: json.dumps(
                            {
                                "answer": "Explore internship tracks on UpToSkills Discover Internships [C1].",
                                "cited_ids": ["C1"],
                                "limitations": [],
                                "unverified_aspects": [],
                            }
                        )
                    },
                )
            ]
        ),
        sleep_fn=lambda _: None,
    )
    orch = RAGPipelineOrchestrator(
        query_engine=ret_engine.query_engine,
        retrieval_engine=ret_engine,
        evidence_evaluator=EvidenceEvaluator(enable_llm_evaluation=False),
        context_builder=ContextBuilder(),
        answer_generator=AnswerGenerator(llm_router=router),
    )
    adapter = LocalAssistantAdapter(orchestrator=orch)

    # 1. Valid public KB question distinguishes provider latency vs orchestrator pipeline latency
    res_kb, wall_kb = cli_chat.process_question(
        adapter,
        "How do I discover internships on UpToSkills?",
        scope="auto",
        top_k=5,
    )
    assert res_kb.success is True
    assert res_kb.pipeline_latency_ms >= res_kb.provider_info.latency_ms
    formatted_kb = cli_chat.format_cli_turn("How do I discover internships on UpToSkills?", res_kb, cli_wall_ms=wall_kb)
    assert "UPT-DISCOVER-001" in formatted_kb
    assert "Provider Latency" in formatted_kb
    assert "Total Response Latency" in formatted_kb

    # 1b. Unauthenticated private InternOps question fails closed with MISSING_AUTH_CONTEXT
    res_internops_denied, wall_internops_denied = cli_chat.process_question(
        adapter,
        "Where can I find my assigned tasks in InternOps?",
        scope="auto",
        top_k=5,
    )
    assert res_internops_denied.citations == []
    assert any(err.code == "MISSING_AUTH_CONTEXT" for err in res_internops_denied.errors)
    assert res_internops_denied.provider_info.provider is None
    assert res_internops_denied.provider_info.latency_ms == 0.0
    formatted_internops_denied = cli_chat.format_cli_turn(
        "Where can I find my assigned tasks in InternOps?",
        res_internops_denied,
        cli_wall_ms=wall_internops_denied,
    )
    assert "MISSING_AUTH_CONTEXT" in formatted_internops_denied
    assert "internops.uptoskills.com/tasks" not in formatted_internops_denied

    # 2. Private uploaded-doc cue under `auto` scope still enforces fail-closed MISSING_AUTH_CONTEXT
    res_auth, wall_auth = cli_chat.process_question(
        adapter,
        "Summarize my uploaded secret_plan document",
        scope="auto",
        top_k=5,
    )
    assert res_auth.citations == []
    assert any(err.code == "MISSING_AUTH_CONTEXT" for err in res_auth.errors)
    assert res_auth.provider_info.provider is None
    assert res_auth.provider_info.latency_ms == 0.0
    formatted_auth = cli_chat.format_cli_turn("Summarize my uploaded confidential_notes.pdf", res_auth, cli_wall_ms=wall_auth)
    assert "Not invoked (0.00 ms)" in formatted_auth
    assert "MISSING_AUTH_CONTEXT" in formatted_auth
    assert cli_chat.main(["--top-k", "0"], client=adapter, output_fn=lambda _: None) == 2

    if live_hash_before is not None:
        assert hashlib.sha256(METADATA_DB_PATH.read_bytes()).hexdigest() == live_hash_before
