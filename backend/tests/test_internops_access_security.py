"""
Offline security & access-control regression tests for Phase A:
- Classification of public vs authenticated/private InternOps records against uptoskills_collection.json
- Fail-closed blocking of private InternOps data when auth_context is None or invalid/forged
- Continuity of public UpToSkills content & public InternOps landing entry (INTERNOPS-PORTAL-001)
- Authorized TrustedAuthContext access preservation for InternOps workspaces
- Consistency across Web Allowlist, Retrieval, Live-Web Policy, EvidenceEvaluator, ContextBuilder,
  ResponseValidator, AnswerGenerator, LocalAssistantAdapter, and response_formatter.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import chromadb
from chromadb.config import Settings
from pydantic import SecretStr
import pytest

from backend.config import KB_SOURCE_PATH
from backend.generation.generator import AnswerGenerator
from backend.generation.orchestrator import RAGPipelineOrchestrator
from backend.generation.validator import ResponseValidator
from backend.ingestion.embeddings import EmbeddingService
from backend.ingestion.knowledge_base import KnowledgeBaseManager
from backend.ingestion.metadata import MetadataManager
from backend.llm import FallbackLLMRouter, LLMProviderSlotConfig, LLMRoutingConfig
from backend.query.models import QueryAnalysisResult
from backend.query.understanding import QueryUnderstandingEngine
from backend.retrieval import (
    PUBLIC_INTERNOPS_RECORD_IDS,
    AuthorizationError,
    ContextBuilder,
    EvidenceEvaluator,
    PlatformKBRetriever,
    QueryEmbeddingService,
    RetrievalRequest,
    SemanticRetrievalEngine,
    TestingAuthProvider,
    TrustedAuthContext,
    has_valid_trusted_auth,
    is_private_internops_evidence,
    is_protected_internops_url,
)
from backend.retrieval.live_web_policy import evaluate_live_web_decision
from backend.retrieval.models import PlatformChunkEvidence, RetrievalErrorDetail, RetrievalResult
from backend.retrieval.phase9_models import CitationReference, ContextBundle, ContextEvidence
from backend.retrieval.uploaded import UploadedDocumentRetriever
from backend.retrieval.web_sources import LiveWebSecurityError, WebsiteAllowlistPolicy
from prototype.assistant_qa.assistant_client import AssistantQuery, AssistantResponse, LocalAssistantAdapter
from prototype.assistant_qa.response_formatter import format_resource_line, resolve_display_status


def _build_isolated_internops_and_public_env(
    tmp_path: Path,
    *,
    llm_calls: Dict[str, int] | None = None,
) -> Dict[str, Any]:
    """Builds an isolated subset KB environment containing both public UpToSkills and InternOps records."""
    selected_ids = {
        "UPT-ARENA-001",
        "UPT-DISCOVER-001",
        "UPT-STUDENT-DASHBOARD-001",
        "INTERNOPS-PORTAL-001",
        "INTERNOPS-TASKS-001",
        "INTERNOPS-DASHBOARD-001",
        "INTERNOPS-ATTENDANCE-001",
        "INTERNOPS-CERTIFICATES-001",
    }
    full_kb = json.loads(KB_SOURCE_PATH.read_text(encoding="utf-8"))
    subset = dict(full_kb)
    subset["products"] = [
        {
            **prod,
            "records": [r for r in prod.get("records", []) if r.get("record_id") in selected_ids],
        }
        for prod in full_kb.get("products", [])
    ]
    sub_json = tmp_path / "subset_kb.json"
    sub_json.write_text(json.dumps(subset), encoding="utf-8")

    emb_svc = EmbeddingService(batch_size=8)
    chroma_dir = tmp_path / "chroma"
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(chroma_dir),
        settings=Settings(anonymized_telemetry=False, allow_reset=True),
    )
    kb_mgr = KnowledgeBaseManager(
        source_path=sub_json,
        persist_dir=chroma_dir,
        collection_name="sec_test_kb",
        embed_function=emb_svc.embed_texts,
    )
    kb_chunks = [c for pk, r in kb_mgr._iter_records(subset) for c in kb_mgr.build_record_chunks(pk, r)]
    kb_col = client.get_or_create_collection(name="sec_test_kb", metadata={"hnsw:space": "cosine"})
    kb_col.upsert(
        ids=[c["chunk_id"] for c in kb_chunks],
        documents=[c["text"] for c in kb_chunks],
        embeddings=emb_svc.embed_texts([c["text"] for c in kb_chunks]),
        metadatas=[c["metadata"] for c in kb_chunks],
    )

    meta = MetadataManager(db_path=tmp_path / "sec_meta.db")
    ret_engine = SemanticRetrievalEngine(
        query_engine=QueryUnderstandingEngine(),
        embedding_service=QueryEmbeddingService(embedding_service=emb_svc),
        uploaded_retriever=UploadedDocumentRetriever(
            metadata_manager=meta, persist_dir=chroma_dir, collection_name="sec_test_rag"
        ),
        platform_retriever=PlatformKBRetriever(persist_dir=chroma_dir, collection_name="sec_test_kb"),
        metadata_manager=meta,
    )

    call_tracker = llm_calls if llm_calls is not None else {"count": 0}

    def _mock_handler(req, _slot):
        call_tracker["count"] += 1
        user_msg = req.messages[-1].content if req.messages else ""
        if "INTERNOPS-TASKS-001" in user_msg or "Task Workspace" in user_msg:
            return json.dumps(
                {
                    "answer": "Open Tasks in InternOps to view Task Workspace, Daily Activity, and Task History [C1].",
                    "cited_ids": ["C1"],
                    "limitations": [],
                    "unverified_aspects": [],
                }
            )
        if "INTERNOPS-PORTAL-001" in user_msg:
            return json.dumps(
                {
                    "answer": "Visit the public UpToSkills internship portal or Intern Portal landing page [C1].",
                    "cited_ids": ["C1"],
                    "limitations": [],
                    "unverified_aspects": [],
                }
            )
        return json.dumps(
            {
                "answer": "Information is available from verified UpToSkills documentation [C1].",
                "cited_ids": ["C1"],
                "limitations": [],
                "unverified_aspects": [],
            }
        )

    router = FallbackLLMRouter(
        config=LLMRoutingConfig(
            fallback_enabled=False,
            slots=[
                LLMProviderSlotConfig(
                    slot=1,
                    provider="mock",
                    model="nvidia/nemotron-3.5-super-vl:free",
                    api_key=SecretStr("offline-security-mock-key"),
                    priority=1,
                    max_retries=0,
                    provider_options={"mock_handler": _mock_handler},
                )
            ],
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
    return {
        "engine": ret_engine,
        "orch": orch,
        "adapter": LocalAssistantAdapter(orchestrator=orch),
        "llm_calls": call_tracker,
    }


def test_internops_kb_catalog_classification_and_allowlist_consistency():
    kb_payload = json.loads(KB_SOURCE_PATH.read_text(encoding="utf-8"))
    internops_products = [p for p in kb_payload.get("products", []) if p.get("product_id") == "INTERNOPS-PORTAL"]
    assert len(internops_products) == 1
    records = internops_products[0]["records"]
    assert len(records) == 17

    public_ids = set()
    private_ids = set()
    for rec in records:
        rid = str(rec.get("record_id") or "")
        url = str(rec.get("url") or "")
        src_type = str((rec.get("source") or {}).get("type") or "")
        is_priv = is_private_internops_evidence(
            record_id=rid,
            product_key="internops",
            source_url=url,
            metadata={"source_provenance_type": src_type, "product_key": "internops", "url": url},
        )
        if src_type == "user_supplied_authenticated_screenshot":
            private_ids.add(rid)
            assert is_priv is True, f"Expected authenticated InternOps record {rid} to classify as private"
        else:
            public_ids.add(rid)
            assert is_priv is False, f"Expected public InternOps record {rid} to classify as public"

    assert public_ids == set(PUBLIC_INTERNOPS_RECORD_IDS) == {"INTERNOPS-PORTAL-001"}
    assert len(private_ids) == 16

    # Protected URL and web allowlist policy consistency
    assert is_protected_internops_url("https://internops.uptoskills.com/") is False
    assert is_protected_internops_url("https://internops.uptoskills.com") is False
    assert is_protected_internops_url("https://uptoskills.com/arena") is False
    for protected_url in (
        "https://internops.uptoskills.com/tasks",
        "https://internops.uptoskills.com/dashboard?tab=overview",
        "https://internops.uptoskills.com/my-certificates",
        "https://internops.uptoskills.com/completion-feedback",
        "https://internops.uptoskills.com/notices",
    ):
        assert is_protected_internops_url(protected_url) is True

    policy = WebsiteAllowlistPolicy()
    assert policy.validate_url("https://internops.uptoskills.com/").hostname == "internops.uptoskills.com"
    for blocked in (
        "https://internops.uptoskills.com/tasks",
        "https://internops.uptoskills.com/my-certificates",
        "https://internops.uptoskills.com/completion-feedback",
        "https://internops.uptoskills.com/notices",
        "https://uptoskills.com/internops/dashboard",
    ):
        with pytest.raises(LiveWebSecurityError):
            policy.validate_url(blocked)


def test_unauthenticated_test7_and_forged_auth_fail_closed_while_public_and_authorized_work(tmp_path: Path):
    env = _build_isolated_internops_and_public_env(tmp_path)
    engine: SemanticRetrievalEngine = env["engine"]
    orch: RAGPipelineOrchestrator = env["orch"]
    adapter: LocalAssistantAdapter = env["adapter"]
    llm_calls: Dict[str, int] = env["llm_calls"]
    valid_auth = TestingAuthProvider().authenticate(
        user_id="intern_user",
        session_id="sess_intern_1",
        roles=("intern",),
    )

    # 1. Exact Test 7 failure scenarios (auth_context=None) must return ZERO private evidence & zero protected URLs
    private_queries = [
        "Where can I find my assigned tasks in InternOps?",
        "What does InternOps Dashboard show?",
        "What does InternOps My Certificates document?",
    ]
    for q in private_queries:
        ret = engine.retrieve(q, auth_context=None)
        assert ret.retrieval_success is False
        assert ret.platform_results == []
        assert ret.route_only_records == []
        assert ret.interactions_pending_records == []
        assert any(err.code == "MISSING_AUTH_CONTEXT" for err in ret.errors)

        res = orch.run(q, auth_context=None, requested_scope="platform_knowledge_base")
        assert res.response_status == "insufficient_evidence"
        assert res.grounded is False
        assert res.citations == []
        assert res.retrieved_sources == []
        assert any(err.code == "MISSING_AUTH_CONTEXT" for err in res.errors)
        dumped = json.dumps(res.model_dump())
        assert "internops.uptoskills.com/" not in dumped

        ui_res = adapter.ask(AssistantQuery(query=q, requested_scope="platform_knowledge_base"))
        assert ui_res.citations == []
        assert ui_res.retrieved_sources == []
        assert format_resource_line(ui_res) == ""
        assert resolve_display_status(ui_res) == ("Authentication denied", "error")

    assert llm_calls["count"] == 0

    # 2. Forged / invalid auth contexts must also fail closed
    forged_plain = {"user_id": "forged_admin", "session_id": "forged"}
    forged_ctx = TrustedAuthContext.model_construct(user_id="forged_admin", session_id="s_forged")
    assert has_valid_trusted_auth(None)[0] is False
    assert has_valid_trusted_auth(forged_plain)[0] is False
    assert has_valid_trusted_auth(forged_ctx)[0] is False

    for bad_auth in (forged_plain, forged_ctx):
        bad_ret = engine.retrieve(
            "Where can I find my assigned tasks in InternOps?",
            auth_context=bad_auth,  # type: ignore[arg-type]
        )
        assert bad_ret.retrieval_success is False
        assert bad_ret.platform_results == []
        assert any(err.code == "MISSING_AUTH_CONTEXT" for err in bad_ret.errors)

    with pytest.raises(AuthorizationError):
        engine.retrieve(
            "Where can I find my assigned tasks in InternOps?",
            auth_context=None,
            raise_on_security_error=True,
        )

    # 3. Public InternOps landing entry (INTERNOPS-PORTAL-001) & public UpToSkills content continue working
    public_portal = engine.retrieve("How do I get to Intern Portal from the public website?", auth_context=None)
    assert public_portal.retrieval_success is True
    portal_ids = {h.record_id for h in public_portal.platform_results}
    assert "INTERNOPS-PORTAL-001" in portal_ids
    assert "INTERNOPS-DASHBOARD-001" not in portal_ids
    assert "INTERNOPS-TASKS-001" not in portal_ids

    public_arena = adapter.ask(AssistantQuery(query="How can I participate in Arena?", requested_scope="platform_knowledge_base"))
    assert public_arena.success is True
    assert public_arena.grounded is True
    assert any(c.source_id == "UPT-ARENA-001" for c in public_arena.citations)
    assert "Resource:" in format_resource_line(public_arena)

    # 4. Authorized TrustedAuthContext continues supporting authenticated InternOps queries
    auth_calls_before = llm_calls["count"]
    auth_res = orch.run(
        "Where can I find my assigned tasks in InternOps?",
        auth_context=valid_auth,
        requested_scope="platform_knowledge_base",
    )
    assert llm_calls["count"] == auth_calls_before + 1
    assert auth_res.response_status in ("answered", "answered_with_limitations")
    assert auth_res.grounded is True
    assert any(c.record_id == "INTERNOPS-TASKS-001" for c in auth_res.citations)
    assert any(c.source_url == "https://internops.uptoskills.com/tasks" for c in auth_res.citations)


def test_defense_in_depth_live_web_policy_eval_context_validator_generator_and_formatter():
    # 1. Live web decision engine must block whenever auth errors exist
    blocked_ret = RetrievalResult(
        query="Latest InternOps tasks workflow",
        normalized_query="Latest InternOps tasks workflow",
        retrieval_scope="platform_knowledge_base",
        retrieval_success=False,
        errors=[
            RetrievalErrorDetail(
                code="MISSING_AUTH_CONTEXT",
                source="auth",
                message="Verified authentication context required.",
            )
        ],
    )
    decision = evaluate_live_web_decision(
        query_text="Latest InternOps tasks workflow",
        query_analysis=QueryAnalysisResult(
            original_query="Latest InternOps tasks workflow",
            normalized_query="Latest InternOps tasks workflow",
            domain="internops",
            intent="information",
            confidence=0.9,
            is_in_domain=True,
            is_valid_query=True,
            candidate_domains=["internops"],
        ),
        retrieval_result=blocked_ret,
        enabled=True,
    )
    assert decision.should_fetch is False
    assert decision.reason == "AUTH_REQUIRED"

    # 2. EvidenceEvaluator + ContextBuilder reject synthetic private InternOps when enforce_internops_auth=True & auth=None
    synthetic_ret = RetrievalResult(
        query="Where can I find my assigned tasks in InternOps?",
        normalized_query="Where can I find my assigned tasks in InternOps?",
        retrieval_scope="platform_knowledge_base",
        retrieval_success=True,
        platform_search_executed=True,
        platform_results=[
            PlatformChunkEvidence(
                collection="uptoskills_kb_v0_4",
                chunk_id="INTERNOPS-TASKS-001_0",
                record_id="INTERNOPS-TASKS-001",
                product_key="internops",
                product_name="InternOps",
                title="InternOps Tasks",
                source_url="https://internops.uptoskills.com/tasks",
                content="Task Workspace tracks assigned intern tasks, Daily Activity, and Task History.",
                similarity=0.88,
                distance=0.12,
                rank=1,
                metadata={
                    "record_id": "INTERNOPS-TASKS-001",
                    "product_key": "internops",
                    "url": "https://internops.uptoskills.com/tasks",
                    "source_provenance_type": "user_supplied_authenticated_screenshot",
                },
            )
        ],
    )
    ev_denied = EvidenceEvaluator(enable_llm_evaluation=False).evaluate(
        synthetic_ret, auth_context=None, enforce_internops_auth=True
    )
    assert ev_denied.insufficient_evidence is True
    assert ev_denied.evaluated_items[0].validation_status == "unauthorized_internops"
    assert ev_denied.evaluated_items[0].relevance_label == "INSUFFICIENT"
    assert any(e.code == "UNAUTHORIZED_INTERNOPS" for e in ev_denied.errors)
    bundle_denied = ContextBuilder().build(ev_denied)
    assert bundle_denied.evidence_count == 0
    assert bundle_denied.citation_map == []

    # 3. AnswerGenerator defense-in-depth rejects direct ContextBundle injection without auth
    private_bundle = ContextBundle(
        query="Where can I find my assigned tasks in InternOps?",
        normalized_query="Where can I find my assigned tasks in InternOps?",
        retrieval_scope="platform_knowledge_base",
        evidence_count=1,
        selected_evidence=[
            ContextEvidence(
                citation_id="C1",
                evidence_id="EVID-KB-1-INTERNOPS-TASKS-001_0",
                source_type="platform_knowledge_base",
                collection="uptoskills_kb_v0_4",
                chunk_id="INTERNOPS-TASKS-001_0",
                record_id="INTERNOPS-TASKS-001",
                title="InternOps Tasks",
                content="Task Workspace tracks assigned intern tasks.",
                relevance_label="HIGHLY_RELEVANT",
                relevance_score=0.9,
                original_similarity=0.88,
                original_distance=0.12,
                original_rank=1,
                source_url="https://internops.uptoskills.com/tasks",
                metadata={
                    "record_id": "INTERNOPS-TASKS-001",
                    "product_key": "internops",
                    "source_provenance_type": "user_supplied_authenticated_screenshot",
                },
            )
        ],
        citation_map=[
            CitationReference(
                citation_id="C1",
                evidence_id="EVID-KB-1-INTERNOPS-TASKS-001_0",
                source_type="platform_knowledge_base",
                collection="uptoskills_kb_v0_4",
                chunk_id="INTERNOPS-TASKS-001_0",
                record_id="INTERNOPS-TASKS-001",
                title="InternOps Tasks",
                source_url="https://internops.uptoskills.com/tasks",
            )
        ],
    )
    gen_calls = {"count": 0}

    def _never_called(_req, _slot):
        gen_calls["count"] += 1
        return json.dumps({"answer": "Should never execute", "cited_ids": ["C1"]})

    gen = AnswerGenerator(
        llm_router=FallbackLLMRouter(
            config=LLMRoutingConfig(
                fallback_enabled=False,
                slots=[
                    LLMProviderSlotConfig(
                        slot=1,
                        provider="mock",
                        model="nvidia/nemotron-3.5-super-vl:free",
                        api_key=SecretStr("offline-gen-key"),
                        priority=1,
                        max_retries=0,
                        provider_options={"mock_handler": _never_called},
                    )
                ],
            ),
            sleep_fn=lambda _: None,
        )
    )
    gen_res = gen.generate(private_bundle, auth_context=None, enforce_upload_ownership=True)
    assert gen_calls["count"] == 0
    assert gen_res.response_status == "insufficient_evidence"
    assert gen_res.grounded is False
    assert gen_res.citations == []
    assert gen_res.retrieved_sources == []
    assert any(e.code == "UNAUTHORIZED_INTERNOPS" for e in gen_res.errors)

    # 3b. Stubbed retrieval bypassing SemanticRetrievalEngine still cannot leak private InternOps via RAGPipelineOrchestrator
    stub_calls = {"count": 0}

    def _stub_orch_llm(_req, _slot):
        stub_calls["count"] += 1
        return json.dumps({"answer": "InternOps Tasks workspace [C1].", "cited_ids": ["C1"]})

    class _StubP7:
        def analyze(self, q):
            return QueryAnalysisResult(
                original_query=str(q),
                normalized_query=str(q),
                domain="internops",
                module="tasks",
                intent="information",
                confidence=0.9,
                is_in_domain=True,
                needs_clarification=False,
            )

    class _StubRet:
        def retrieve(self, _req, **_kwargs):
            return synthetic_ret

    stub_orch = RAGPipelineOrchestrator(
        query_engine=_StubP7(),  # type: ignore[arg-type]
        retrieval_engine=_StubRet(),  # type: ignore[arg-type]
        evidence_evaluator=EvidenceEvaluator(enable_llm_evaluation=False),
        context_builder=ContextBuilder(),
        answer_generator=AnswerGenerator(
            llm_router=FallbackLLMRouter(
                config=LLMRoutingConfig(
                    fallback_enabled=False,
                    slots=[
                        LLMProviderSlotConfig(
                            slot=1,
                            provider="mock",
                            model="nvidia/nemotron-3.5-super-vl:free",
                            api_key=SecretStr("offline-stub-key"),
                            priority=1,
                            max_retries=0,
                            provider_options={"mock_handler": _stub_orch_llm},
                        )
                    ],
                ),
                sleep_fn=lambda _: None,
            )
        ),
    )
    stub_denied = stub_orch.run("Where can I find my assigned tasks in InternOps?", auth_context=None)
    assert stub_calls["count"] == 0
    assert stub_denied.response_status == "insufficient_evidence"
    assert stub_denied.grounded is False
    assert stub_denied.generation_model is None
    assert stub_denied.citations == []
    assert stub_denied.retrieved_sources == []
    assert any(e.code == "UNAUTHORIZED_INTERNOPS" for e in stub_denied.errors)
    assert "internops.uptoskills.com/" not in json.dumps(stub_denied.model_dump())

    stub_auth = TestingAuthProvider().authenticate(
        user_id="intern_stub",
        session_id="s_stub",
        roles=("intern",),
    )
    stub_allowed = stub_orch.run("Where can I find my assigned tasks in InternOps?", auth_context=stub_auth)
    assert stub_calls["count"] == 1
    assert stub_allowed.grounded is True
    assert any(c.record_id == "INTERNOPS-TASKS-001" for c in stub_allowed.citations)

    # 4. ResponseValidator blocks unauthorized InternOps citation promotion when allow_private_internops=False
    _, val_cits, rej_ids, _, val_warnings = ResponseValidator().validate_and_ground(
        raw_payload={"answer": "Check Tasks [C1].", "cited_ids": ["C1"]},
        raw_text='{"answer":"Check Tasks [C1].","cited_ids":["C1"]}',
        context_bundle=private_bundle,
        allow_private_internops=False,
    )
    assert val_cits == []
    assert "C1" in rej_ids
    assert len(val_warnings) >= 1

    # 5. response_formatter suppresses Resource lines for auth errors and ungrounded/non-answered states
    for code in ("MISSING_AUTH_CONTEXT", "UNAUTHORIZED_INTERNOPS", "AUTH_REQUIRED"):
        auth_resp = AssistantResponse(
            query="Where can I find my assigned tasks in InternOps?",
            answer="Denied.",
            response_status="answered",
            grounded=True,
            citations=[
                {
                    "citation_id": "C1",
                    "source_id": "INTERNOPS-TASKS-001",
                    "title": "InternOps Tasks",
                    "source_type": "platform_knowledge_base",
                    "source_url": "https://internops.uptoskills.com/tasks",
                }
            ],
            errors=[{"code": code, "stage": "auth", "category": "auth", "message": "Denied"}],
        )
        assert format_resource_line(auth_resp) == ""

    for bad_status in ("insufficient_evidence", "clarification_required", "out_of_domain", "generation_failed"):
        non_ans = AssistantResponse(
            query="Test",
            answer="No answer.",
            response_status=bad_status,
            grounded=False,
            citations=[
                {
                    "citation_id": "C1",
                    "source_id": "INTERNOPS-TASKS-001",
                    "title": "InternOps Tasks",
                    "source_type": "platform_knowledge_base",
                    "source_url": "https://internops.uptoskills.com/tasks",
                }
            ],
        )
        assert format_resource_line(non_ans) == ""
