"""
Focused QA tests for the standalone, detachable Streamlit chatbot prototype
(`prototype/assistant_qa/`).

Tests cover:
1. Detachability (zero `backend.*` imports in UI, formatter, or config modules)
2. Streamlit AppTest startup, welcome state, sample buttons, chat submission, citation display
3. Clearing chat resets local session history cleanly
4. UI history remains local display only (no fake backend conversation memory)
5. LocalAssistantAdapter invokes existing Phase 7-10 RAGPipelineOrchestrator
6. Out-of-domain, insufficient evidence, provider failure secret redaction
7. Phase 8 fail-closed authentication enforcement preserved (`MISSING_AUTH_CONTEXT`)
8. Live `metadata.db` untouched during tests
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import List
import chromadb
from chromadb.config import Settings
import pytest
from pydantic import SecretStr
from streamlit.testing.v1 import AppTest

from backend.config import KB_SOURCE_PATH, METADATA_DB_PATH
from backend.generation import AnswerGenerator, RAGPipelineOrchestrator
from backend.ingestion.embeddings import EmbeddingService
from backend.ingestion.knowledge_base import KnowledgeBaseManager
from backend.ingestion.metadata import MetadataManager
from backend.ingestion.pipeline import IngestionPipeline
from backend.ingestion.storage import StorageManager
from backend.ingestion.validator import FileValidator
from backend.ingestion.vector_store import VectorStoreManager
from backend.llm import FallbackLLMRouter, LLMProviderSlotConfig, LLMRoutingConfig, LLMTransientError
from backend.query import QueryUnderstandingEngine
from backend.retrieval import (
    ContextBuilder,
    EvidenceEvaluator,
    PlatformKBRetriever,
    QueryEmbeddingService,
    SemanticRetrievalEngine,
    TestingAuthProvider,
    UploadedDocumentRetriever,
)
from prototype.assistant_qa.assistant_client import (
    AssistantClient,
    AssistantProviderInfo,
    AssistantQuery,
    AssistantResponse,
    BackendStatusSnapshot,
    HttpAssistantAdapter,
    LocalAssistantAdapter,
    MockAssistantAdapter,
)
from prototype.assistant_qa.config import SAMPLE_QUESTIONS
from prototype.assistant_qa.response_formatter import (
    format_citation_fields,
    format_display_answer,
    format_error_lines,
    format_evidence_summary,
    format_provider_summary,
    format_resource_line,
    format_retrieved_source_fields,
    resolve_display_status,
)

PROTO_DIR = Path(__file__).resolve().parent.parent
APP_PATH = PROTO_DIR / "app.py"


def test_detachability_no_backend_imports_in_ui_formatter_or_config():
    for filename in ("app.py", "response_formatter.py", "config.py"):
        src = (PROTO_DIR / filename).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=filename)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("backend"), f"{filename} must not import {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("backend"), f"{filename} must not import from {mod}"

    assert len(SAMPLE_QUESTIONS) == 10


def test_streamlit_app_startup_chat_submission_citations_and_clear_chat():
    recorded_queries: List[str] = []

    class _StubClient(AssistantClient):
        def ask(self, request: AssistantQuery) -> AssistantResponse:
            recorded_queries.append(request.query)
            if "unsupported" in request.query.lower():
                return AssistantResponse(
                    query=request.query,
                    normalized_query=request.query,
                    answer="I cannot confirm this from available curated UpToSkills docs.",
                    response_status="insufficient_evidence",
                    grounded=False,
                    success=True,
                )
            return AssistantResponse(
                query=request.query,
                normalized_query=request.query,
                answer="InternOps Tasks tracks assigned tasks across Task Board, Daily Activity, and Task History [C1].",
                response_status="answered_with_limitations",
                grounded=True,
                success=True,
                citations=[
                    {
                        "citation_id": "C1",
                        "source_id": "INTERNOPS-TASKS-001",
                        "title": "Tasks — Task Workspace",
                        "source_type": "platform_knowledge_base",
                        "collection": "uptoskills_kb_v0_4",
                        "section": "Features",
                        "verification_level": "verified",
                        "source_url": None,
                        "route_only": False,
                        "interactions_pending": True,
                        "limitations": ["Action execution not tested"],
                    }
                ],
                evidence={
                    "groundedness_status": "partially_grounded",
                    "evidence_count": 1,
                    "source_distribution": {"platform_knowledge_base": 1},
                    "interactions_pending_present": True,
                    "limitations": ["Action execution not tested"],
                },
                provider_info={
                    "provider": "mock",
                    "model": "nvidia/nemotron-3.5-super-vl:free",
                    "latency_ms": 12.5,
                    "fallback_count": 0,
                },
            )

        def get_status(self) -> BackendStatusSnapshot:
            return BackendStatusSnapshot(adapter_mode="local", backend_available=True)

    at = AppTest.from_file(str(APP_PATH))
    at.session_state["_qa_test_client_override"] = _StubClient()
    at.run()

    assert len(at.exception) == 0
    titles = [t.value for t in at.title]
    assert "UpToSkills AI Assistant" in titles
    # Sample question buttons present on welcome screen
    button_labels = [b.label for b in at.button]
    assert any("InternOps Tasks" in lbl for lbl in button_labels)

    # Turn 1 submission via chat_input
    at.chat_input[0].set_value("Where do I find assigned tasks in InternOps?").run()
    assert len(at.exception) == 0
    assert len(at.session_state["qa_messages"]) == 1
    assert recorded_queries == ["Where do I find assigned tasks in InternOps?"]

    # Turn 2 proves UI displays local history while each backend ask runs independently
    at.chat_input[0].set_value("Unsupported custom fee check").run()
    assert len(at.exception) == 0
    assert len(at.session_state["qa_messages"]) == 2
    assert recorded_queries == [
        "Where do I find assigned tasks in InternOps?",
        "Unsupported custom fee check",
    ]

    # Verify normal chat display renders ONLY clean answer + Resource title (no internal IDs, badges, JSON, or telemetry)
    md_text = "\n".join(m.value for m in at.markdown)
    assert "InternOps Tasks tracks assigned tasks across Task Board, Daily Activity, and Task History." in md_text
    assert "Resource: Tasks — Task Workspace — InternOps" in md_text
    assert "I cannot confirm this from available curated UpToSkills docs." in md_text
    assert "[C1]" not in md_text
    assert "INTERNOPS-TASKS-001" not in md_text
    assert len(at.json) == 0
    assert len(at.success) == 0
    assert len(at.error) == 0
    assert len(at.info) == 1  # Sidebar banner only; no chat status/escalation info box
    assert [w.value for w in at.warning] == ["No provider slot details available."]  # Sidebar stub only
    expander_labels = [e.label for e in at.expander]
    for hidden_heading in (
        "Limitations & Unverified Aspects",
        "Verified Answer Citations",
        "Evidence Assessment & Provenance",
        "Provider & Routing Information",
        "Diagnostics / Errors",
    ):
        assert not any(hidden_heading in lbl for lbl in expander_labels)

    # Clear chat button resets session messages cleanly
    at.button(key="main_clear_chat").click().run()
    assert len(at.exception) == 0
    assert at.session_state["qa_messages"] == []


def test_local_adapter_real_kb_orchestration_fail_closed_auth_and_error_redaction(tmp_path: Path):
    live_hash_before = (
        hashlib.sha256(METADATA_DB_PATH.read_bytes()).hexdigest()
        if METADATA_DB_PATH.exists()
        else None
    )

    emb_svc = EmbeddingService(batch_size=8)
    full_kb = json.loads(KB_SOURCE_PATH.read_text(encoding="utf-8"))
    subset = dict(full_kb)
    subset["products"] = [
        {**prod, "records": [r for r in prod.get("records", []) if r.get("record_id") in {"INTERNOPS-TASKS-001", "UPT-DISCOVER-001"}]}
        for prod in full_kb.get("products", [])
    ]
    sub_json = tmp_path / "subset.json"
    sub_json.write_text(json.dumps(subset), encoding="utf-8")

    chroma_dir = tmp_path / "chroma"
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(chroma_dir),
        settings=Settings(anonymized_telemetry=False, allow_reset=True),
    )
    kb_mgr = KnowledgeBaseManager(
        source_path=sub_json,
        persist_dir=chroma_dir,
        collection_name="test_proto_kb",
        embed_function=emb_svc.embed_texts,
    )
    kb_chunks = [c for pk, r in kb_mgr._iter_records(subset) for c in kb_mgr.build_record_chunks(pk, r)]
    kb_col = client.get_or_create_collection(name="test_proto_kb", metadata={"hnsw:space": "cosine"})
    kb_col.upsert(
        ids=[c["chunk_id"] for c in kb_chunks],
        documents=[c["text"] for c in kb_chunks],
        embeddings=emb_svc.embed_texts([c["text"] for c in kb_chunks]),
        metadatas=[c["metadata"] for c in kb_chunks],
    )

    meta = MetadataManager(db_path=tmp_path / "meta.db")
    storage = StorageManager(base_dir=tmp_path / "uploads")
    vstore = VectorStoreManager(persist_dir=chroma_dir, collection_name="test_proto_rag", embedding_service=emb_svc)
    pipeline = IngestionPipeline(
        validator=FileValidator(),
        storage_manager=storage,
        metadata_manager=meta,
        embedding_service=emb_svc,
        vector_store=vstore,
        require_owner=True,
    )
    private_auth = TestingAuthProvider().authenticate(user_id="private_owner", session_id="s_priv")
    pipeline.process_authenticated_file(
        filename="secret_plan.txt",
        content=b"Private user confidential roadmap about UpToSkills Tasks.",
        auth_context=private_auth,
        session_id="s_priv",
    )

    ret_engine = SemanticRetrievalEngine(
        query_engine=QueryUnderstandingEngine(),
        embedding_service=QueryEmbeddingService(embedding_service=emb_svc),
        uploaded_retriever=UploadedDocumentRetriever(
            metadata_manager=meta, persist_dir=chroma_dir, collection_name="test_proto_rag"
        ),
        platform_retriever=PlatformKBRetriever(persist_dir=chroma_dir, collection_name="test_proto_kb"),
        metadata_manager=meta,
    )

    router = FallbackLLMRouter(
        config=LLMRoutingConfig(
            slots=[
                LLMProviderSlotConfig(
                    slot=1,
                    provider="mock",
                    model="nvidia/nemotron-3.5-super-vl:free",
                    api_key=SecretStr("secret-glm-key-never-expose-9999"),
                    priority=1,
                    provider_options={
                        "mock_handler": lambda req, s: json.dumps(
                            {
                                "answer": "You can explore internships on the public UpToSkills Discover Internships page [C1].",
                                "cited_ids": ["C1"],
                                "limitations": [],
                                "unverified_aspects": [],
                            }
                        )
                    },
                )
            ]
        )
    )
    orch = RAGPipelineOrchestrator(
        query_engine=ret_engine.query_engine,
        retrieval_engine=ret_engine,
        evidence_evaluator=EvidenceEvaluator(enable_llm_evaluation=False),
        context_builder=ContextBuilder(),
        answer_generator=AnswerGenerator(llm_router=router),
    )
    adapter = LocalAssistantAdapter(orchestrator=orch)

    # 1. Public platform KB question succeeds with grounded answer & formatted citation
    ok_res = adapter.ask(
        AssistantQuery(query="How do I discover internships on UpToSkills?", requested_scope="platform_knowledge_base")
    )
    assert ok_res.success is True
    assert ok_res.grounded is True
    assert len(ok_res.citations) >= 1
    cit_fields = format_citation_fields(ok_res.citations[0])
    assert cit_fields["Source ID"] == "UPT-DISCOVER-001"
    if ok_res.citations[0].source_url is not None:
        assert cit_fields["Source URL"] == ok_res.citations[0].source_url
    else:
        assert "Source URL" not in cit_fields
    assert "Source URL" not in format_citation_fields(
        MockAssistantAdapter().ask(AssistantQuery(query="hi")).citations[0]
    )
    assert resolve_display_status(ok_res)[0] in ("Answered", "Answered with limitations")

    # 1b. Unauthenticated private InternOps query fails closed cleanly without leaking private links or evidence
    internops_denied = adapter.ask(
        AssistantQuery(query="Where can I find my assigned tasks in InternOps?", requested_scope="platform_knowledge_base")
    )
    assert internops_denied.citations == []
    assert internops_denied.retrieved_sources == []
    assert any(err.code == "MISSING_AUTH_CONTEXT" for err in internops_denied.errors)
    assert format_resource_line(internops_denied) == ""
    assert resolve_display_status(internops_denied) == ("Authentication denied", "error")

    # 2. Out-of-domain query handled safely
    ood_res = adapter.ask(
        AssistantQuery(query="How do I configure Jira issue webhooks in Slack?", requested_scope="platform_knowledge_base")
    )
    assert ood_res.response_status == "out_of_domain"
    assert resolve_display_status(ood_res) == ("Out of domain", "warning")
    assert ood_res.citations == []

    # 3. Missing evidence query (in-domain UpToSkills query with no matching docs) abstains cleanly
    ins_res = adapter.ask(
        AssistantQuery(query="What is the exact cancellation fee for UpToSkills Elite Pro?", requested_scope="platform_knowledge_base")
    )
    assert ins_res.response_status == "insufficient_evidence"
    assert resolve_display_status(ins_res) == ("Insufficient evidence", "warning")

    # 4. Auto scope with uploaded-doc cue fails closed cleanly WITHOUT exposing private owner doc!
    upload_attempt = adapter.ask(
        AssistantQuery(query="Summarize my uploaded secret_plan document", requested_scope="auto")
    )
    assert upload_attempt.citations == []
    assert "private user" not in upload_attempt.answer.lower()
    assert resolve_display_status(upload_attempt) == ("Authentication denied", "error")

    # 5. Provider failure never exposes secret keys
    failing_router = FallbackLLMRouter(
        config=LLMRoutingConfig(
            slots=[
                LLMProviderSlotConfig(
                    slot=1,
                    provider="mock",
                    model="nvidia/nemotron-3.5-super-vl:free",
                    api_key=SecretStr("secret-glm-key-never-expose-9999"),
                    priority=1,
                    max_retries=0,
                    provider_options={
                        "mock_handler": lambda req, s: (_ for _ in ()).throw(
                            LLMTransientError("503 failed with key secret-glm-key-never-expose-9999", status_code=503)
                        )
                    },
                )
            ]
        ),
        sleep_fn=lambda _: None,
    )
    failing_orch = RAGPipelineOrchestrator(
        query_engine=ret_engine.query_engine,
        retrieval_engine=ret_engine,
        evidence_evaluator=EvidenceEvaluator(enable_llm_evaluation=False),
        context_builder=ContextBuilder(),
        answer_generator=AnswerGenerator(llm_router=failing_router),
    )
    fail_res = LocalAssistantAdapter(orchestrator=failing_orch).ask(
        AssistantQuery(query="How do I discover internships on UpToSkills?", requested_scope="platform_knowledge_base")
    )
    assert fail_res.response_status == "generation_failed"
    assert fail_res.citations == []
    assert len(fail_res.retrieved_sources) >= 1
    assert fail_res.retrieved_sources[0].source_id == "UPT-DISCOVER-001"
    assert "secret-plan" not in json.dumps(fail_res.model_dump()).lower()
    assert resolve_display_status(fail_res) == ("Generation failed", "error")
    assert "secret-glm-key-never-expose-9999" not in json.dumps(fail_res.model_dump())

    # Formatter helpers distinguish verified answer citations vs preserved retrieved evidence
    assert format_retrieved_source_fields(fail_res.retrieved_sources[0])["Provenance Role"] == (
        "Retrieved Evidence (Not a Verified Answer Citation)"
    )
    assert format_evidence_summary(fail_res)["Retrieved Sources Count"] == len(fail_res.retrieved_sources)
    assert format_evidence_summary(fail_res)["Verified Citations Count"] == 0

    # Formatter helpers & mock/http adapter contract sanity
    assert resolve_display_status(MockAssistantAdapter().ask(AssistantQuery(query="hi")))[0] == "MOCK MODE (Preview Only)"
    assert format_provider_summary(fail_res)["Degraded Mode"] is True
    assert format_evidence_summary(ok_res)["Evidence Count"] >= 1
    assert len(format_error_lines(fail_res)) >= 1
    with pytest.raises(ValueError):
        HttpAssistantAdapter(base_url="")

    # Streamlit AppTest fails closed cleanly on generation_failed without exposing raw telemetry/citations panels
    class _FailWithSourcesClient(AssistantClient):
        def get_status(self) -> BackendStatusSnapshot:
            return BackendStatusSnapshot(adapter_mode="local", backend_available=True)

        def ask(self, request: AssistantQuery) -> AssistantResponse:
            return fail_res

    at_fail = AppTest.from_file(str(APP_PATH))
    at_fail.session_state["_qa_test_client_override"] = _FailWithSourcesClient()
    at_fail.run()
    at_fail.chat_input[0].set_value("How do I discover internships on UpToSkills?").run()
    assert len(at_fail.exception) == 0
    fail_md = "\n".join(m.value for m in at_fail.markdown)
    assert "Answer generation is currently unavailable" in fail_md
    assert "Verified retrieved source references remain preserved below" not in fail_md
    assert "Resource:" not in fail_md
    assert "UPT-DISCOVER-001" not in fail_md
    assert len(at_fail.json) == 0
    fail_expanders = [e.label for e in at_fail.expander]
    assert not any("Verified Answer Citations" in lbl for lbl in fail_expanders)
    assert not any("Retrieved Evidence Sources" in lbl for lbl in fail_expanders)
    assert not any("Provider & Routing Information" in lbl for lbl in fail_expanders)
    assert not any("Evidence Assessment & Provenance" in lbl for lbl in fail_expanders)

    if live_hash_before is not None:
        assert hashlib.sha256(METADATA_DB_PATH.read_bytes()).hexdigest() == live_hash_before


def test_clean_answer_and_resource_line_formatting_and_abstention_safety():
    # 1. Exact Arena example with `[C1]` stripped cleanly at UI layer
    arena_res = AssistantResponse(
        query="How can I participate in Arena?",
        answer="Visit the Arena page on UpToSkills to explore available coding challenges and activities [C1].",
        response_status="answered_with_limitations",
        grounded=True,
        success=True,
        citations=[
            {
                "citation_id": "C1",
                "source_id": "UPT-ARENA-001",
                "title": "Arena",
                "source_type": "platform_knowledge_base",
                "collection": "uptoskills_kb_v0_4",
            }
        ],
    )
    assert format_display_answer(arena_res) == (
        "Visit the Arena page on UpToSkills to explore available coding challenges and activities."
    )
    assert format_resource_line(arena_res) == "Resource: Arena — UpToSkills"

    # 1b. Clickable verified source_url rendering for UpToSkills and InternOps + max 2 capping
    clickable_duo = AssistantResponse(
        query="Where can I find monthly winners and their rewards?",
        answer="Elite Pro members compete on the Monthly leaderboard [C1], and winners appear on Global Hall of Fame [C2].",
        response_status="answered",
        grounded=True,
        success=True,
        citations=[
            {
                "citation_id": "C1",
                "source_id": "UPT-LEAGUES-003",
                "title": "Elite Pro Rewards & Leaderboard",
                "source_type": "platform_knowledge_base",
                "source_url": "https://uptoskills.com/leagues/pro-rewards",
            },
            {
                "citation_id": "C2",
                "source_id": "UPT-LEAGUES-002",
                "title": "Global Hall of Fame",
                "source_type": "platform_knowledge_base",
                "source_url": "https://uptoskills.com/leagues/hall-of-fame",
            },
            {
                "citation_id": "C3",
                "source_id": "UPT-LEAGUES-001",
                "title": "Explore All Leagues",
                "source_type": "platform_knowledge_base",
                "source_url": "https://uptoskills.com/leagues/all",
            },
        ],
    )
    assert format_resource_line(clickable_duo) == (
        "Resource: "
        "[Elite Pro Rewards & Leaderboard](https://uptoskills.com/leagues/pro-rewards), "
        "[Global Hall of Fame](https://uptoskills.com/leagues/hall-of-fame) — UpToSkills"
    )

    internops_res = AssistantResponse(
        query="Where do I find assigned tasks in InternOps?",
        answer="Open the Tasks workspace in InternOps.",
        response_status="answered",
        grounded=True,
        success=True,
        citations=[
            {
                "citation_id": "C1",
                "source_id": "INTERNOPS-TASKS-001",
                "title": "Tasks — Task Workspace",
                "source_type": "platform_knowledge_base",
                "source_url": "https://internops.uptoskills.com/tasks",
            }
        ],
    )
    assert format_resource_line(internops_res) == (
        "Resource: [Tasks — Task Workspace](https://internops.uptoskills.com/tasks) — InternOps"
    )

    # 1c. Unsafe URL schemes or malformed markdown URLs must NEVER render clickable links
    for bad_url in (
        "javascript:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "file:///C:/secret.txt",
        "https://uptoskills.com/arena) [evil](https://evil.test",
    ):
        unsafe_res = AssistantResponse(
            query="Where is Notifications?",
            answer="Open Notifications from the navbar.",
            response_status="answered",
            grounded=True,
            success=True,
            citations=[
                {
                    "citation_id": "C1",
                    "source_id": "UPT-NOTIFICATIONS-001",
                    "title": "Homepage Notifications Panel",
                    "source_type": "platform_knowledge_base",
                    "source_url": bad_url,
                }
            ],
        )
        assert format_resource_line(unsafe_res) == "Resource: Homepage Notifications Panel — UpToSkills"

    # 2. Multi-document capping (max 2 deduplicated titles on one line), never inventing missing titles
    multi_res = AssistantResponse(
        query="Compare modules",
        answer="Multiple modules documented [C1, C2] plus [UPT-JOBFLOW-001].",
        response_status="answered",
        grounded=True,
        success=True,
        citations=[
            {"citation_id": "C1", "source_id": "S1", "title": "Arena", "source_type": "platform_knowledge_base"},
            {"citation_id": "C2", "source_id": "S2", "title": "", "source_type": "platform_knowledge_base"},
            {"citation_id": "C3", "source_id": "S3", "title": "Arena", "source_type": "platform_knowledge_base"},
            {"citation_id": "C4", "source_id": "S4", "title": "Global Hall of Fame", "source_type": "platform_knowledge_base"},
            {"citation_id": "C5", "source_id": "S5", "title": "Explore All Leagues", "source_type": "platform_knowledge_base"},
            {"citation_id": "C6", "source_id": "S6", "title": "Student Dashboard", "source_type": "platform_knowledge_base"},
        ],
    )
    assert format_display_answer(multi_res) == "Multiple modules documented plus."
    assert format_resource_line(multi_res) == "Resource: Arena, Global Hall of Fame — UpToSkills"

    # 3. Insufficient evidence with empty citations keeps safe abstention WITHOUT emitting unrelated links
    abst_with_source = AssistantResponse(
        query="What is the reward for becoming CTO?",
        answer="Current curated documentation does not confirm a CTO role or reward.",
        response_status="insufficient_evidence",
        grounded=False,
        success=True,
        citations=[],
        retrieved_sources=[
            {
                "citation_id": "C1",
                "source_id": "UPT-LEAGUES-001",
                "title": "Explore All Leagues",
                "source_type": "platform_knowledge_base",
                "source_url": "https://uptoskills.com/leagues/all",
            }
        ],
    )
    assert format_display_answer(abst_with_source) == "Current curated documentation does not confirm a CTO role or reward."
    assert format_resource_line(abst_with_source) == ""

    # 3b. Partial knowledge (Case B) preserves cited resource link alongside honest partial limitation
    partial_res = AssistantResponse(
        query="How do I redeem Aura or XP rewards?",
        answer=(
            "You can earn daily XP and Aura in Arena [C1] and view Aura Rewards / Quests in Student Dashboard [C2], "
            "but exact Aura redemption options are not confirmed in the current documentation."
        ),
        response_status="answered_with_limitations",
        grounded=True,
        success=True,
        citations=[
            {
                "citation_id": "C1",
                "source_id": "UPT-ARENA-001",
                "title": "Arena",
                "source_type": "platform_knowledge_base",
                "source_url": "https://uptoskills.com/arena",
            },
            {
                "citation_id": "C2",
                "source_id": "UPT-STUDENT-AURA-QUESTS-001",
                "title": "Student Dashboard — Aura Rewards / Quests",
                "source_type": "platform_knowledge_base",
                "source_url": "https://uptoskills.com/student-dashboard/aura/quests",
            },
        ],
    )
    assert "[C1]" not in format_display_answer(partial_res)
    assert "[C2]" not in format_display_answer(partial_res)
    assert format_resource_line(partial_res) == (
        "Resource: "
        "[Arena](https://uptoskills.com/arena), "
        "[Student Dashboard — Aura Rewards / Quests](https://uptoskills.com/student-dashboard/aura/quests) — UpToSkills"
    )

    # 4. Upload auth denial must NEVER surface retrieved titles
    assert format_resource_line(AssistantResponse(
        query="Summarize uploaded file",
        answer="Authorization required.",
        response_status="insufficient_evidence",
        grounded=False,
        success=False,
        retrieved_sources=[{"citation_id": "C1", "source_id": "doc_1", "title": "Private File", "source_type": "uploaded_document"}],
        errors=[{"code": "MISSING_AUTH_CONTEXT", "stage": "auth_gate", "category": "auth", "message": "Denied"}],
    )) == ""

    # 5. Render Arena + clickable resource URL cases through actual Streamlit AppTest without extra UI elements
    class _ArenaClient(AssistantClient):
        def get_status(self) -> BackendStatusSnapshot:
            return BackendStatusSnapshot(adapter_mode="local", backend_available=True)

        def ask(self, request: AssistantQuery) -> AssistantResponse:
            if "monthly winners" in request.query.lower():
                return clickable_duo
            return arena_res

    at_arena = AppTest.from_file(str(APP_PATH))
    at_arena.session_state["_qa_test_client_override"] = _ArenaClient()
    at_arena.run()
    at_arena.chat_input[0].set_value("How can I participate in Arena?").run()
    assert len(at_arena.exception) == 0
    md_vals = [m.value for m in at_arena.markdown]
    assert "Visit the Arena page on UpToSkills to explore available coding challenges and activities." in md_vals
    assert "Resource: Arena — UpToSkills" in md_vals
    assert "UPT-ARENA-001" not in "\n".join(md_vals)
    assert len(at_arena.json) == 0
    assert len(at_arena.code) == 0

    at_arena.chat_input[0].set_value("Where can I find monthly winners and their rewards?").run()
    assert len(at_arena.exception) == 0
    md_vals_2 = [m.value for m in at_arena.markdown]
    assert (
        "Resource: "
        "[Elite Pro Rewards & Leaderboard](https://uptoskills.com/leagues/pro-rewards), "
        "[Global Hall of Fame](https://uptoskills.com/leagues/hall-of-fame) — UpToSkills"
    ) in md_vals_2


def test_lazy_startup_defers_backend_init_until_first_query_and_reuses_cache():
    import prototype.assistant_qa.app as qa_app

    # 1. LocalAssistantAdapter with default prewarm_embeddings=False defers heavy init cleanly
    lazy_adapter = LocalAssistantAdapter()
    assert lazy_adapter.is_ready() is False
    status_snap = lazy_adapter.get_status()
    assert status_snap.backend_available is True
    assert len(status_snap.slots) == 4
    # Still NOT initialized after sidebar status lookup
    assert lazy_adapter.is_ready() is False

    # 2. AppTest startup & reruns do not initialize backend until first real query runs
    events = {"ensure_ready": 0, "ask": 0, "get_status": 0}

    class _LazySpyClient(AssistantClient):
        def __init__(self) -> None:
            self._ready = False

        def is_ready(self) -> bool:
            return self._ready

        def ensure_ready(self) -> dict:
            events["ensure_ready"] += 1
            self._ready = True
            return {"ready": True, "cached": False}

        def get_status(self) -> BackendStatusSnapshot:
            events["get_status"] += 1
            return BackendStatusSnapshot(adapter_mode="local", backend_available=True)

        def ask(self, request: AssistantQuery) -> AssistantResponse:
            events["ask"] += 1
            return AssistantResponse(
                query=request.query,
                answer="Arena hosts interactive coding challenges.",
                response_status="answered",
                grounded=True,
                success=True,
                citations=[
                    {
                        "citation_id": "C1",
                        "source_id": "UPT-ARENA-001",
                        "title": "Arena",
                        "source_type": "platform_knowledge_base",
                    }
                ],
            )

    spy = _LazySpyClient()
    at = AppTest.from_file(str(APP_PATH))
    at.session_state["_qa_test_client_override"] = spy
    at.run()
    assert len(at.exception) == 0
    assert events["ensure_ready"] == 0
    assert events["ask"] == 0
    assert events["get_status"] >= 1
    assert "UpToSkills AI Assistant" in [t.value for t in at.title]

    # Rerun without submitting query (e.g., slider change): still lazy!
    at.slider(key="qa_top_k").set_value(3).run()
    assert len(at.exception) == 0
    assert events["ensure_ready"] == 0
    assert events["ask"] == 0

    # First query initializes exactly once; second query reuses initialized state
    at.chat_input[0].set_value("How can I participate in Arena?").run()
    assert events["ensure_ready"] == 1
    assert events["ask"] == 1
    at.chat_input[0].set_value("Where do I see InternOps Tasks?").run()
    assert events["ensure_ready"] == 1
    assert events["ask"] == 2

    # 3. Real _get_cached_local_client in app.py creates a lazy non-prewarmed LocalAssistantAdapter
    qa_app._get_cached_local_client.clear()
    cached_a = qa_app._get_cached_local_client()
    cached_b = qa_app._get_cached_local_client()
    assert cached_a is cached_b
    assert cached_a.is_ready() is False

    # 4. ensure_ready() failure redacts any accidental bearer token from error message
    failing_real_adapter = LocalAssistantAdapter()
    failing_real_adapter._get_orchestrator = lambda: (_ for _ in ()).throw(
        RuntimeError("init boom Bearer sk-or-v1-neverexposeinit999")
    )
    with pytest.raises(RuntimeError) as exc_init:
        failing_real_adapter.ensure_ready()
    assert "sk-or-v1-neverexposeinit999" not in str(exc_init.value)
    assert failing_real_adapter.is_ready() is False


def test_init_failure_preserves_dashboard_and_recovers_on_retry():
    should_fail = {"flag": True}

    class _FailingInitClient(AssistantClient):
        def __init__(self) -> None:
            self._ready = False

        def is_ready(self) -> bool:
            return self._ready

        def ensure_ready(self) -> dict:
            if should_fail["flag"]:
                raise RuntimeError("ChromaDB unavailable (Bearer sk-or-v1-initsecret123)")
            self._ready = True
            return {"ready": True}

        def get_status(self) -> BackendStatusSnapshot:
            return BackendStatusSnapshot(adapter_mode="local", backend_available=True)

        def ask(self, request: AssistantQuery) -> AssistantResponse:
            return AssistantResponse(
                query=request.query,
                answer="Visit Arena to join challenges.",
                response_status="answered",
                grounded=True,
                success=True,
                citations=[
                    {
                        "citation_id": "C1",
                        "source_id": "UPT-ARENA-001",
                        "title": "Arena",
                        "source_type": "platform_knowledge_base",
                    }
                ],
            )

    at = AppTest.from_file(str(APP_PATH))
    at.session_state["_qa_test_client_override"] = _FailingInitClient()
    at.run()
    assert len(at.exception) == 0

    # First query hits initialization failure -> displays readable error without crashing
    at.chat_input[0].set_value("How can I participate in Arena?").run()
    assert len(at.exception) == 0
    assert len(at.error) >= 1
    err_text = "\n".join(e.value for e in at.error)
    assert "ChromaDB unavailable" in err_text
    assert "UpToSkills AI Assistant" in [t.value for t in at.title]
    assert at.session_state["qa_messages"] == []

    # Click Retry Initialization -> clears error cleanly on first click; next query succeeds
    should_fail["flag"] = False
    at.button(key="chat_retry_local_init").click().run()
    assert len(at.exception) == 0
    assert len(at.error) == 0

    at.chat_input[0].set_value("How can I participate in Arena?").run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert len(at.session_state["qa_messages"]) == 1
    assert "Resource: Arena — UpToSkills" in "\n".join(m.value for m in at.markdown)
