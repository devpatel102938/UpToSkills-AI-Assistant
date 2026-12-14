"""
Phase 8 Comprehensive Retrieval Tests (Modes A, B, C, Embeddings, Security, Metrics).

Uses isolated temporary ChromaDB collections and SQLite databases (`tmp_path`),
real `all-MiniLM-L6-v2` 384-d embeddings, real Phase 6 JSON records, and
`TestingAuthProvider` without touching live persistent collections or SQLite DBs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import MagicMock

import chromadb
import pytest
from chromadb.config import Settings

from backend.config import EMBEDDING_DIMENSION, EMBEDDING_MODEL_NAME, KB_SOURCE_PATH
from backend.ingestion.embeddings import EmbeddingModelManager, EmbeddingService
from backend.ingestion.knowledge_base import KnowledgeBaseManager
from backend.ingestion.metadata import MetadataManager
from backend.ingestion.models import DocumentMetadata
from backend.ingestion.pipeline import IngestionPipeline
from backend.ingestion.storage import StorageManager
from backend.ingestion.validator import FileValidator
from backend.ingestion.vector_store import VectorStoreManager
from backend.query import analyze_query
from backend.retrieval import (
    AuthorizationError,
    EmbeddingDimensionMismatchError,
    PlatformKBRetriever,
    QueryEmbeddingError,
    QueryEmbeddingService,
    RetrievalRequest,
    SemanticRetrievalEngine,
    TestingAuthProvider,
    TrustedAuthContext,
    UploadedDocumentRetriever,
)

# Subset of real canonical Phase 6 record IDs spanning both products, transitions,
# comparisons, route_only records, and interactions_pending records.
_SEEDED_KB_RECORD_IDS = {
    "INTERNOPS-TASKS-001",
    "INTERNOPS-ATTENDANCE-001",
    "INTERNOPS-DASHBOARD-001",
    "INTERNOPS-PORTAL-001",
    "UPT-DISCOVER-001",
    "UPT-JOBFLOW-001",
    "UPT-STUDENT-INTERNSHIPS-001",
    "UPT-STUDENT-DASHBOARD-001",
    "UPT-AI-INTERVIEW-001",
    "UPT-LEAGUES-001",
}


def _build_isolated_kb_subset(tmp_path: Path, emb_svc: EmbeddingService) -> tuple[Path, str]:
    """
    Indexes a real subset of Phase 6 canonical records from `uptoskills_collection.json`
    into an isolated `tmp_path` ChromaDB collection using `all-MiniLM-L6-v2`.
    """
    full_kb = json.loads(KB_SOURCE_PATH.read_text(encoding="utf-8"))
    subset = dict(full_kb)
    filtered_products = []
    for prod in full_kb.get("products", []):
        p_copy = dict(prod)
        p_copy["records"] = [
            r for r in prod.get("records", []) if r.get("record_id") in _SEEDED_KB_RECORD_IDS
        ]
        filtered_products.append(p_copy)
    subset["products"] = filtered_products

    sub_json = tmp_path / "subset_collection.json"
    sub_json.write_text(json.dumps(subset), encoding="utf-8")

    chroma_dir = tmp_path / "isolated_chroma"
    chroma_dir.mkdir(parents=True, exist_ok=True)
    col_name = "test_uptoskills_kb_v0_4"

    # Disable internal consistency count check on partial subset while using real chunk builder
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
    all_chunks = []
    for prod_key, rec in kb_mgr._iter_records(subset):
        all_chunks.extend(kb_mgr.build_record_chunks(prod_key, rec))

    vectors = emb_svc.embed_texts([c["text"] for c in all_chunks])
    col = client.get_or_create_collection(name=col_name, metadata={"hnsw:space": "cosine"})
    col.upsert(
        ids=[c["chunk_id"] for c in all_chunks],
        documents=[c["text"] for c in all_chunks],
        embeddings=vectors,
        metadatas=[c["metadata"] for c in all_chunks],
    )
    return chroma_dir, col_name


@pytest.fixture(scope="module")
def shared_emb_service() -> EmbeddingService:
    return EmbeddingService()


@pytest.fixture
def isolated_env(tmp_path: Path, shared_emb_service: EmbeddingService):
    """
    Sets up completely isolated temporary SQLite, File Storage, `uptoskills_rag`,
    and seeded `uptoskills_kb_v0_4` collections for Phase 8 tests.
    """
    chroma_dir, kb_col_name = _build_isolated_kb_subset(tmp_path, shared_emb_service)
    rag_col_name = "test_uptoskills_rag"

    meta = MetadataManager(db_path=tmp_path / "meta.db")
    storage = StorageManager(base_dir=tmp_path / "uploads")
    vstore = VectorStoreManager(
        persist_dir=chroma_dir,
        collection_name=rag_col_name,
        embedding_service=shared_emb_service,
    )
    pipeline = IngestionPipeline(
        validator=FileValidator(),
        storage_manager=storage,
        metadata_manager=meta,
        embedding_service=shared_emb_service,
        vector_store=vstore,
        require_owner=True,
    )
    q_emb = QueryEmbeddingService(embedding_service=shared_emb_service)
    uploaded_ret = UploadedDocumentRetriever(
        metadata_manager=meta,
        persist_dir=chroma_dir,
        collection_name=rag_col_name,
    )
    kb_ret = PlatformKBRetriever(
        persist_dir=chroma_dir,
        collection_name=kb_col_name,
    )
    engine = SemanticRetrievalEngine(
        embedding_service=q_emb,
        uploaded_retriever=uploaded_ret,
        platform_retriever=kb_ret,
        metadata_manager=meta,
    )
    provider = TestingAuthProvider()
    return {
        "tmp_path": tmp_path,
        "chroma_dir": chroma_dir,
        "rag_col_name": rag_col_name,
        "kb_col_name": kb_col_name,
        "meta": meta,
        "vstore": vstore,
        "pipeline": pipeline,
        "q_emb": q_emb,
        "uploaded_ret": uploaded_ret,
        "kb_ret": kb_ret,
        "engine": engine,
        "provider": provider,
    }


# ======================================================================
# A. Query Embedding Tests
# ======================================================================


def test_query_embedding_model_dimension_normalization_and_reuse(shared_emb_service):
    svc = QueryEmbeddingService(embedding_service=shared_emb_service)
    assert svc.model_name == EMBEDDING_MODEL_NAME
    assert svc.dimension == EMBEDDING_DIMENSION == 384
    assert svc.normalize_embeddings is True

    vec, latency_ms = svc.embed_query_with_metrics("Explain PCA from my uploaded notes.")
    assert len(vec) == 384
    assert latency_ms >= 0.0
    norm = math.sqrt(sum(x * x for x in vec))
    assert abs(norm - 1.0) < 1e-4

    # Singleton reuse across instantiations without loading duplicate models
    svc2 = QueryEmbeddingService()
    model_before = shared_emb_service.model
    model_after = svc2._service.model
    assert model_before is model_after
    assert EmbeddingModelManager.is_loaded() is True


def test_query_embedding_error_cases():
    svc = QueryEmbeddingService()
    with pytest.raises(QueryEmbeddingError):
        svc.embed_query("   ")

    # Wrong dimension rejection
    bad_mock = MagicMock(spec=EmbeddingService)
    bad_mock.normalize_embeddings = True
    bad_mock.model_name = "mock-bad-dim"
    bad_mock.embed_text.return_value = [0.1] * 128
    bad_dim_svc = QueryEmbeddingService(embedding_service=bad_mock, expected_dimension=384)
    with pytest.raises(EmbeddingDimensionMismatchError):
        bad_dim_svc.embed_query("valid text")

    # Model initialization/encode failure
    fail_mock = MagicMock(spec=EmbeddingService)
    fail_mock.normalize_embeddings = True
    fail_mock.model_name = "mock-fail"
    fail_mock.embed_text.side_effect = RuntimeError("model unavailable")
    fail_svc = QueryEmbeddingService(embedding_service=fail_mock)
    with pytest.raises(QueryEmbeddingError, match="failed"):
        fail_svc.embed_query("valid text")


def test_empirical_cosine_distance_matches_similarity_formula(isolated_env):
    engine: SemanticRetrievalEngine = isolated_env["engine"]
    pipe: IngestionPipeline = isolated_env["pipeline"]
    provider: TestingAuthProvider = isolated_env["provider"]
    alice = provider.authenticate(user_id="alice", session_id="s1", roles=("intern",))

    pipe.process_authenticated_file(
        "pca_notes.txt",
        b"Principal Component Analysis (PCA) reduces dimensionality using orthogonal eigenvectors.",
        alice,
    )
    res = engine.retrieve("Explain PCA dimensionality reduction from my uploaded notes.", auth_context=alice)
    assert res.retrieval_success is True
    hit = res.uploaded_document_results[0]
    assert hit.similarity == pytest.approx(round(max(0.0, 1.0 - hit.distance), 4), abs=1e-4)

    # Same empirical relationship verified on seeded KB collection (authorized private InternOps + unauth fail-closed check)
    kb_res = engine.retrieve("Where can I find my assigned tasks in InternOps?", auth_context=alice)
    assert kb_res.retrieval_success is True
    kb_hit = kb_res.platform_results[0]
    assert kb_hit.similarity == pytest.approx(round(max(0.0, 1.0 - kb_hit.distance), 4), abs=1e-4)

    unauth_kb_res = engine.retrieve("Where can I find my assigned tasks in InternOps?")
    assert unauth_kb_res.retrieval_success is False
    assert unauth_kb_res.platform_results == []
    assert any(err.code == "MISSING_AUTH_CONTEXT" for err in unauth_kb_res.errors)


# ======================================================================
# B. Uploaded-Document Retrieval, Isolation & Legacy Quarantine Tests
# ======================================================================


def test_uploaded_doc_isolation_session_auth_and_quarantine(isolated_env):
    engine: SemanticRetrievalEngine = isolated_env["engine"]
    pipe: IngestionPipeline = isolated_env["pipeline"]
    vstore: VectorStoreManager = isolated_env["vstore"]
    provider: TestingAuthProvider = isolated_env["provider"]

    alice_s1 = provider.authenticate(user_id="alice", session_id="sess_1")
    alice_s2 = provider.authenticate(user_id="alice", session_id="sess_2")
    bob = provider.authenticate(user_id="bob", session_id="sess_b")
    carol = provider.authenticate(user_id="carol", session_id="sess_c")

    doc_a1 = pipe.process_authenticated_file(
        "Machine_Learning_Notes.txt",
        b"Chapter 3 explains Principal Component Analysis (PCA) for unsupervised variance projection and classification.",
        alice_s1,
    )
    doc_a2 = pipe.process_authenticated_file(
        "chapter4.txt",
        b"Chapter 4 summarizes deep convolutional layers and diagram backpropagation.",
        alice_s2,
    )
    doc_b1 = pipe.process_authenticated_file(
        "bob_secret_pca.txt",
        b"Bob private confidential PCA notes and internal salary rubric.",
        bob,
    )

    # Inject ownerless legacy vectors directly into Chroma (both orphaned and SQLite-unowned)
    vstore.add_chunks(
        [
            {
                "chunk_id": "legacy_orphan_chunk_0",
                "document_id": "doc_legacy_orphan",
                "text": "Legacy unowned PCA text that must NEVER leak into user queries.",
                "chunk_index": 0,
                "filename": "legacy.txt",
                "source_type": "uploaded_document",
                # owner_user_id intentionally omitted
            }
        ]
    )

    # 1. User A retrieves User A's document only
    r_pca = engine.retrieve("Explain PCA from my uploaded notes.", auth_context=alice_s1)
    assert r_pca.retrieval_success is True
    assert r_pca.retrieval_scope == "uploaded_documents"
    assert len(r_pca.uploaded_document_results) >= 1
    assert all(h.owner_user_id == "alice" for h in r_pca.uploaded_document_results)
    assert all("Bob" not in h.content and "Legacy" not in h.content for h in r_pca.uploaded_document_results)

    # 2. User B cannot retrieve User A's documents even querying Alice's exact text
    r_bob = engine.retrieve(
        "Summarize Chapter 4 diagram backpropagation from my uploaded document.",
        auth_context=bob,
    )
    assert r_bob.retrieval_success is True
    assert all(h.owner_user_id == "bob" for h in r_bob.uploaded_document_results)
    assert all(h.document_id != doc_a2.document_id for h in r_bob.uploaded_document_results)

    # 3. Carol (0 uploaded docs) receives successful empty retrieval — zero legacy or other-user leakage
    r_carol = engine.retrieve("Explain PCA from my uploaded notes.", auth_context=carol)
    assert r_carol.retrieval_success is True
    assert r_carol.total_results == 0
    assert r_carol.uploaded_document_results == []

    # 4. Session restriction filters accurately & denies cross-session explicit doc requests
    r_s2 = engine.retrieve(
        "Summarize Chapter 4.",
        auth_context=alice_s2,
        session_id="sess_2",
        document_ids=[doc_a2.document_id],
    )
    assert r_s2.retrieval_success is True
    assert r_s2.retrieval_scope == "uploaded_documents"
    assert [h.document_id for h in r_s2.uploaded_document_results] == [doc_a2.document_id]

    r_wrong_sess = engine.retrieve(
        "Summarize Chapter 4.",
        auth_context=alice_s1,
        session_id="sess_1",
        document_ids=[doc_a2.document_id],  # belongs to sess_2, not sess_1
    )
    assert r_wrong_sess.retrieval_success is False
    assert r_wrong_sess.errors[0].code == "UNAUTHORIZED_DOCUMENT"

    # 5. Unauthorized explicit document_id access denied fail-closed (never empty success)
    r_cross = engine.retrieve(
        "What does my document say?",
        auth_context=alice_s1,
        document_ids=[doc_b1.document_id],
    )
    assert r_cross.retrieval_success is False
    assert r_cross.errors[0].code == "UNAUTHORIZED_DOCUMENT"

    r_legacy = engine.retrieve(
        "Explain PCA",
        auth_context=alice_s1,
        requested_scope="uploaded_documents",
        document_ids=["doc_legacy_orphan"],
    )
    assert r_legacy.retrieval_success is False
    assert r_legacy.errors[0].code == "UNAUTHORIZED_DOCUMENT"

    # Direct ChromaDB failure in uploaded_documents scope returns explicit VECTOR_STORE_ERROR
    failing_up = MagicMock(spec=UploadedDocumentRetriever)
    failing_up.metadata = isolated_env["meta"]
    from backend.retrieval.uploaded import UploadedRetrievalError
    failing_up.retrieve.side_effect = UploadedRetrievalError("simulated uploaded store outage")
    fail_up_engine = SemanticRetrievalEngine(
        embedding_service=isolated_env["q_emb"],
        uploaded_retriever=failing_up,
        platform_retriever=isolated_env["kb_ret"],
        metadata_manager=isolated_env["meta"],
    )
    up_err = fail_up_engine.retrieve("Explain PCA from my uploaded notes.", auth_context=alice_s1)
    assert up_err.retrieval_success is False
    assert up_err.partial_failure is False
    assert up_err.errors[0].code == "VECTOR_STORE_ERROR"
    assert up_err.errors[0].source == "uploaded_documents"

    # Direct retriever raises AuthorizationError directly
    with pytest.raises(AuthorizationError):
        isolated_env["uploaded_ret"].retrieve(
            query_embedding=isolated_env["q_emb"].embed_query("Explain PCA"),
            auth_context=None,
        )

    # Missing/forged auth rejected by engine
    r_no_auth = engine.retrieve("Explain PCA from my uploaded notes.", auth_context=None)
    assert r_no_auth.retrieval_success is False
    assert r_no_auth.errors[0].code == "MISSING_AUTH_CONTEXT"

    r_forged = engine.retrieve(
        "Explain PCA from my uploaded notes.",
        auth_context=TrustedAuthContext(user_id="alice", auth_verified=True),
    )
    assert r_forged.retrieval_success is False
    assert r_forged.errors[0].code == "MISSING_AUTH_CONTEXT"


# ======================================================================
# C. Platform Knowledge-Base Retrieval & Phase 7 Routing Fidelity
# ======================================================================


def test_platform_kb_retrieval_domains_transitions_comparisons_and_route_only(isolated_env):
    engine: SemanticRetrievalEngine = isolated_env["engine"]
    provider: TestingAuthProvider = isolated_env["provider"]
    alice = provider.authenticate(user_id="alice", session_id="s1", roles=("intern",))

    # Even if user has auth_context / uploads, pure platform query routes strictly to KB
    r_tasks = engine.retrieve("Where can I find my assigned tasks in InternOps?", auth_context=alice)
    assert r_tasks.retrieval_success is True
    assert r_tasks.retrieval_scope == "platform_knowledge_base"
    assert r_tasks.uploaded_search_executed is False
    assert r_tasks.platform_search_executed is True
    assert r_tasks.product_domains == ["internops"]
    assert any(h.record_id == "INTERNOPS-TASKS-001" for h in r_tasks.platform_results)
    assert all(h.product_key == "internops" for h in r_tasks.platform_results)

    # Route-only record keeps route_only=True & verification boundaries intact when authorized
    r_att = engine.retrieve("What does the InternOps attendance page document?", auth_context=alice)
    assert r_att.retrieval_success is True
    att_hits = [h for h in r_att.platform_results if h.record_id == "INTERNOPS-ATTENDANCE-001"]
    assert att_hits
    assert att_hits[0].route_only is True
    assert "INTERNOPS-ATTENDANCE-001" in r_att.route_only_records

    # Unauthenticated private InternOps attendance query fails closed
    r_att_unauth = engine.retrieve("What does the InternOps attendance page document?")
    assert r_att_unauth.retrieval_success is False
    assert r_att_unauth.platform_results == []
    assert any(err.code == "MISSING_AUTH_CONTEXT" for err in r_att_unauth.errors)

    # Student Application retrieval strictly filters to student_app & preserves interactions_pending
    r_student = engine.retrieve("What filters are visible on My Internships?")
    assert r_student.retrieval_success is True
    assert r_student.retrieval_scope == "platform_knowledge_base"
    assert r_student.product_domains == ["student_app"]
    assert all(h.product_key == "student_app" for h in r_student.platform_results)
    my_int_hits = [h for h in r_student.platform_results if h.record_id == "UPT-STUDENT-INTERNSHIPS-001"]
    assert my_int_hits
    assert my_int_hits[0].route_only is False
    assert my_int_hits[0].interactions_pending is True
    assert "UPT-STUDENT-INTERNSHIPS-001" in r_student.interactions_pending_records

    # Out-of-scope platform query returns successful empty result without inventing facts
    r_oos = engine.retrieve("Give me a recipe for chocolate cake")
    assert r_oos.retrieval_success is True
    assert r_oos.platform_search_executed is True
    assert r_oos.platform_results == []
    assert r_oos.total_results == 0

    # Cross-product transition preserves both UPT-DISCOVER-001 & INTERNOPS-PORTAL-001
    r_trans = engine.retrieve("How do I get to Intern Portal from the public website?")
    assert r_trans.retrieval_success is True
    assert r_trans.needs_clarification is False
    assert r_trans.relation_kind == "cross_product_transition"
    trans_ids = {h.record_id for h in r_trans.platform_results}
    assert "UPT-DISCOVER-001" in trans_ids
    assert "INTERNOPS-PORTAL-001" in trans_ids

    # Cross-product comparison preserves both products' dashboard records when authorized
    r_comp = engine.retrieve("Compare Student Dashboard and InternOps Dashboard", auth_context=alice)
    assert r_comp.retrieval_success is True
    assert r_comp.needs_clarification is False
    assert r_comp.relation_kind == "cross_product_comparison"
    comp_ids = {h.record_id for h in r_comp.platform_results}
    assert "UPT-STUDENT-DASHBOARD-001" in comp_ids
    assert "INTERNOPS-DASHBOARD-001" in comp_ids

    # Unauthenticated comparison retains public Student Dashboard and suppresses private InternOps Dashboard
    r_comp_unauth = engine.retrieve("Compare Student Dashboard and InternOps Dashboard")
    comp_unauth_ids = {h.record_id for h in r_comp_unauth.platform_results}
    assert "UPT-STUDENT-DASHBOARD-001" in comp_unauth_ids
    assert "INTERNOPS-DASHBOARD-001" not in comp_unauth_ids

    # Unresolved Phase 7 ambiguity MUST NOT execute unrestricted retrieval
    r_ambig = engine.retrieve("My dashboard is not loading.")
    assert r_ambig.retrieval_success is False
    assert r_ambig.needs_clarification is True
    assert r_ambig.platform_search_executed is False
    assert r_ambig.errors[0].code == "AMBIGUOUS_QUERY"


# ======================================================================
# D. Hybrid Retrieval, Partial Failure, and Error Handling
# ======================================================================


def test_hybrid_retrieval_preserves_provenance_and_isolated_sources(isolated_env):
    engine: SemanticRetrievalEngine = isolated_env["engine"]
    pipe: IngestionPipeline = isolated_env["pipeline"]
    provider: TestingAuthProvider = isolated_env["provider"]

    alice = provider.authenticate(user_id="alice", session_id="s_hyb")
    bob = provider.authenticate(user_id="bob", session_id="s_bob")

    pipe.process_authenticated_file(
        "alice_internship_agreement.txt",
        b"My uploaded internship agreement states a 6-month remote internship with weekly task submission and mentor evaluation.",
        alice,
    )
    pipe.process_authenticated_file(
        "bob_agreement.txt",
        b"Bob confidential internship stipend contract $99999.",
        bob,
    )

    q_hybrid = "Compare my uploaded internship agreement with UpToSkills internship requirements."
    res = engine.retrieve(q_hybrid, auth_context=alice)

    assert res.retrieval_success is True
    assert res.partial_failure is False
    assert res.retrieval_scope == "hybrid"
    assert res.uploaded_search_executed is True
    assert res.platform_search_executed is True
    assert len(res.uploaded_document_results) >= 1
    assert len(res.platform_results) >= 1
    assert res.total_results == len(res.uploaded_document_results) + len(res.platform_results)

    # Provenance separated and no cross-user leakage
    assert all(h.source_type == "uploaded_document" for h in res.uploaded_document_results)
    assert all(h.owner_user_id == "alice" for h in res.uploaded_document_results)
    assert all("Bob" not in h.content for h in res.uploaded_document_results)
    assert all(h.source_type == "platform_knowledge_base" for h in res.platform_results)
    assert all(r.record_id.startswith("UPT-") for r in res.platform_results)
    assert len(res.hybrid_merge_index) == res.total_results
    assert res.metrics["merging_strategy"] == "independent_per_source_plus_rrf_k60"

    # JSON serialization for Phase 9 handoff succeeds cleanly
    payload = res.to_dict()
    assert json.loads(json.dumps(payload))["retrieval_scope"] == "hybrid"

    # Missing auth fails closed on hybrid
    no_auth_hyb = engine.retrieve(q_hybrid, auth_context=None)
    assert no_auth_hyb.retrieval_success is False
    assert no_auth_hyb.errors[0].code == "MISSING_AUTH_CONTEXT"
    assert no_auth_hyb.platform_search_executed is False

    # Hybrid with authenticated user who has 0 uploads -> empty uploads + valid platform results
    carol = provider.authenticate(user_id="carol_empty", session_id="s_empty")
    hyb_empty_up = engine.retrieve(q_hybrid, auth_context=carol)
    assert hyb_empty_up.retrieval_success is True
    assert hyb_empty_up.partial_failure is False
    assert hyb_empty_up.uploaded_document_results == []
    assert len(hyb_empty_up.platform_results) >= 1

    # Hybrid with valid uploads + non-matching platform query -> upload results + empty KB
    pipe.process_authenticated_file(
        "quantum_notes.txt",
        b"Quantum computing uses qubits, superposition, and entanglement gates.",
        alice,
    )
    hyb_empty_kb = engine.retrieve(
        "Compare quantum computing qubits with chocolate cake recipes.",
        auth_context=alice,
        requested_scope="hybrid",
    )
    assert hyb_empty_kb.retrieval_success is True
    assert hyb_empty_kb.partial_failure is False
    assert len(hyb_empty_kb.uploaded_document_results) >= 1
    assert hyb_empty_kb.platform_results == []

    # Hybrid with uploaded branch unavailable -> preserves platform results & sets partial_failure
    broken_up_only = MagicMock(spec=UploadedDocumentRetriever)
    broken_up_only.metadata = isolated_env["meta"]
    from backend.retrieval.uploaded import UploadedRetrievalError
    broken_up_only.retrieve.side_effect = UploadedRetrievalError("uptoskills_rag offline")
    partial_up_engine = SemanticRetrievalEngine(
        embedding_service=isolated_env["q_emb"],
        uploaded_retriever=broken_up_only,
        platform_retriever=isolated_env["kb_ret"],
        metadata_manager=isolated_env["meta"],
    )
    hyb_partial_up = partial_up_engine.retrieve(q_hybrid, auth_context=alice)
    assert hyb_partial_up.retrieval_success is True
    assert hyb_partial_up.partial_failure is True
    assert hyb_partial_up.uploaded_document_results == []
    assert len(hyb_partial_up.platform_results) >= 1
    assert hyb_partial_up.errors[0].source == "uploaded_documents"


def test_hybrid_partial_and_total_failure_semantics(isolated_env):
    pipe: IngestionPipeline = isolated_env["pipeline"]
    provider: TestingAuthProvider = isolated_env["provider"]
    alice = provider.authenticate(user_id="alice", session_id="s_fail")

    pipe.process_authenticated_file(
        "alice_intern.txt",
        b"Alice uploaded internship handbook discussing remote internship eligibility.",
        alice,
    )

    # 1. Missing KB collection -> hybrid keeps Alice's upload results & reports partial_failure=True
    broken_kb_engine = SemanticRetrievalEngine(
        embedding_service=isolated_env["q_emb"],
        uploaded_retriever=isolated_env["uploaded_ret"],
        platform_retriever=PlatformKBRetriever(
            persist_dir=isolated_env["chroma_dir"],
            collection_name="nonexistent_kb_collection",
        ),
        metadata_manager=isolated_env["meta"],
    )
    partial_res = broken_kb_engine.retrieve(
        "Compare my uploaded internship agreement with UpToSkills internship requirements.",
        auth_context=alice,
    )
    assert partial_res.retrieval_success is True
    assert partial_res.partial_failure is True
    assert len(partial_res.uploaded_document_results) >= 1
    assert partial_res.platform_results == []
    assert partial_res.errors[0].code == "KB_EMPTY"
    assert partial_res.errors[0].source == "platform_knowledge_base"

    # 2. Both branches unavailable -> retrieval_success=False, both errors reported
    broken_up = MagicMock(spec=UploadedDocumentRetriever)
    broken_up.metadata = isolated_env["meta"]
    from backend.retrieval.uploaded import UploadedRetrievalError
    broken_up.retrieve.side_effect = UploadedRetrievalError("chromaRag down")

    both_broken = SemanticRetrievalEngine(
        embedding_service=isolated_env["q_emb"],
        uploaded_retriever=broken_up,
        platform_retriever=PlatformKBRetriever(
            persist_dir=isolated_env["chroma_dir"],
            collection_name="nonexistent_kb_collection",
        ),
        metadata_manager=isolated_env["meta"],
    )
    fail_res = both_broken.retrieve(
        "Compare my uploaded internship agreement with UpToSkills internship requirements.",
        auth_context=alice,
    )
    assert fail_res.retrieval_success is False
    assert fail_res.partial_failure is False
    assert len(fail_res.errors) == 2

    # 3. Empty query & invalid Phase 7 object rejected before embedding
    empty_res = isolated_env["engine"].retrieve("   ", auth_context=alice)
    assert empty_res.retrieval_success is False
    assert empty_res.errors[0].code == "EMPTY_QUERY"

    bad_p7 = isolated_env["engine"].retrieve(
        RetrievalRequest(query="Explain PCA", phase7_analysis={"invalid": True}),
        auth_context=alice,
    )
    assert bad_p7.retrieval_success is False
    assert bad_p7.errors[0].code == "INVALID_PHASE7_OUTPUT"


def test_def02_section_aware_ranking_and_legacy_fallback(tmp_path: Path, shared_emb_service: EmbeddingService):
    full_kb = json.loads(KB_SOURCE_PATH.read_text(encoding="utf-8"))
    target_ids = {
        "UPT-STUDENT-DASHBOARD-001",
        "UPT-STUDENT-ACADEMICS-001",
        "UPT-STUDENT-SUBSCRIPTION-001",
        "UPT-STUDENT-INTERNSHIPS-001",
        "UPT-DISCOVER-001",
        "UPT-JOBFLOW-001",
        "UPT-ARENA-001",
        "UPT-AI-ASSESSMENT-001",
        "INTERNOPS-TASKS-001",
        "INTERNOPS-ATTENDANCE-001",
        "INTERNOPS-DASHBOARD-001",
    }
    subset = dict(full_kb)
    subset["products"] = [
        {**prod, "records": [r for r in prod.get("records", []) if r.get("record_id") in target_ids]}
        for prod in full_kb.get("products", [])
    ]
    sub_json = tmp_path / "def02_subset.json"
    sub_json.write_text(json.dumps(subset), encoding="utf-8")

    chroma_dir = tmp_path / "def02_chroma"
    kb_mgr = KnowledgeBaseManager(
        source_path=sub_json,
        persist_dir=chroma_dir,
        collection_name="test_def02_kb",
        embed_function=shared_emb_service.embed_texts,
    )
    chunks = [c for pk, r in kb_mgr._iter_records(subset) for c in kb_mgr.build_record_chunks(pk, r)]
    client = chromadb.PersistentClient(
        path=str(chroma_dir),
        settings=Settings(anonymized_telemetry=False, allow_reset=True),
    )
    col = client.get_or_create_collection(name="test_def02_kb", metadata={"hnsw:space": "cosine"})
    col.upsert(
        ids=[c["chunk_id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=shared_emb_service.embed_texts([c["text"] for c in chunks]),
        metadatas=[c["metadata"] for c in chunks],
    )

    engine = SemanticRetrievalEngine(
        embedding_service=QueryEmbeddingService(embedding_service=shared_emb_service),
        uploaded_retriever=UploadedDocumentRetriever(
            metadata_manager=MetadataManager(db_path=tmp_path / "def02_meta.db"),
            persist_dir=chroma_dir,
            collection_name="test_def02_rag",
        ),
        platform_retriever=PlatformKBRetriever(
            persist_dir=chroma_dir,
            collection_name="test_def02_kb",
        ),
        metadata_manager=MetadataManager(db_path=tmp_path / "def02_meta.db"),
    )

    # 1. Student Dashboard feature query: substantive observations/overview outrank verification boilerplate
    r_dash = engine.retrieve("What features are available in the student dashboard?", top_k=5)
    assert r_dash.retrieval_success is True
    assert r_dash.platform_results[0].record_id == "UPT-STUDENT-DASHBOARD-001"
    assert r_dash.platform_results[0].section_type == "observations"
    verif_count = sum(1 for h in r_dash.platform_results if h.section_type == "verification")
    assert verif_count <= 1
    assert any(
        h.record_id == "UPT-STUDENT-DASHBOARD-001" and h.section_type in ("observations", "overview")
        for h in r_dash.platform_results
    )

    # 2. InternOps task navigation query (authorized user)
    alice_def02 = TestingAuthProvider().authenticate(user_id="alice_def02", session_id="s_def02", roles=("intern",))
    r_tasks = engine.retrieve(
        "Where can I find my assigned tasks in InternOps?",
        auth_context=alice_def02,
        top_k=5,
    )
    assert r_tasks.platform_results[0].record_id == "INTERNOPS-TASKS-001"
    assert r_tasks.platform_results[0].section_type in ("observations", "overview")

    # 3. Internship application & information query
    r_apply = engine.retrieve("How do I apply for an internship on UpToSkills?", top_k=5)
    apply_ids = {h.record_id for h in r_apply.platform_results}
    assert "UPT-JOBFLOW-001" in apply_ids
    assert "UPT-DISCOVER-001" in apply_ids
    assert all(h.section_type in ("observations", "overview") for h in r_apply.platform_results)

    # 4. Query where verification limitations ARE requested -> verification/notes surface cleanly (authorized)
    r_limits = engine.retrieve(
        "What is documented on the InternOps attendance page and its verification limitations?",
        auth_context=alice_def02,
        top_k=5,
    )
    assert any(h.section_type in ("verification", "notes") for h in r_limits.platform_results)
    assert any(h.record_id == "INTERNOPS-ATTENDANCE-001" and h.route_only for h in r_limits.platform_results)

    # 5. Query where relationships matter -> relationships chunk surfaces at rank 1
    r_rel = engine.retrieve("How do Arena and Student Dashboard relate to each other?", top_k=5)
    assert any(h.section_type == "relationships" for h in r_rel.platform_results[:2])

    # 6. Legacy chunks lacking `section_type` metadata work via metadata/neutral fallback
    legacy_col = client.get_or_create_collection(name="test_def02_legacy_kb", metadata={"hnsw:space": "cosine"})
    legacy_docs = [
        {
            "id": "UPT-STUDENT-DASHBOARD-001_legacy_obs",
            "text": "Student Dashboard shows My Competitions, My Jobs, My Internships, and Skill Leagues features.",
            "meta": {
                "record_id": "UPT-STUDENT-DASHBOARD-001",
                "record_title": "Student Dashboard",
                "product_key": "student_app",
                "product_name": "UpToSkills Student Application",
                "section": "visible menu items",
                "verification_level": "documented_ui",
                "route_only": False,
                "interactions_pending": True,
                # section_type intentionally absent
            },
        },
        {
            "id": "UPT-STUDENT-DASHBOARD-001_legacy_verif",
            "text": "Verification status: Student Dashboard sidebar actions and menu destinations are pending verification.",
            "meta": {
                "record_id": "UPT-STUDENT-DASHBOARD-001",
                "record_title": "Student Dashboard",
                "product_key": "student_app",
                "product_name": "UpToSkills Student Application",
                "section": "verification",
                "verification_level": "documented_ui",
                "route_only": False,
                "interactions_pending": True,
                # section_type intentionally absent
            },
        },
    ]
    legacy_col.upsert(
        ids=[d["id"] for d in legacy_docs],
        documents=[d["text"] for d in legacy_docs],
        embeddings=shared_emb_service.embed_texts([d["text"] for d in legacy_docs]),
        metadatas=[d["meta"] for d in legacy_docs],
    )
    legacy_ret = PlatformKBRetriever(persist_dir=chroma_dir, collection_name="test_def02_legacy_kb")
    q_vec = shared_emb_service.embed_text("What features are visible on the student dashboard?")
    legacy_hits, _ = legacy_ret.retrieve(
        query_text="What features are visible on the student dashboard?",
        query_embedding=q_vec,
        top_k=2,
        product_filters=["student_app"],
        candidate_record_ids=["UPT-STUDENT-DASHBOARD-001"],
    )
    assert len(legacy_hits) == 2
    assert legacy_hits[0].chunk_id == "UPT-STUDENT-DASHBOARD-001_legacy_obs"
    assert legacy_hits[0].section_type == "observations"
    assert legacy_hits[1].section_type == "verification"


def test_stage2b_def09_cross_session_hijack_rejected_fail_closed(isolated_env):
    engine: SemanticRetrievalEngine = isolated_env["engine"]
    pipe: IngestionPipeline = isolated_env["pipeline"]
    provider: TestingAuthProvider = isolated_env["provider"]
    alice_s1 = provider.authenticate(user_id="alice", session_id="sess_1")
    alice_s2 = provider.authenticate(user_id="alice", session_id="sess_2")

    doc_a2 = pipe.process_authenticated_file(
        "chapter4_sess2.txt",
        b"Chapter 4 summarizes deep convolutional layers and session isolation.",
        alice_s2,
    )

    # Alice holding a sess_1 token tries to query with req.session_id="sess_2" -> fail closed
    hijack = engine.retrieve(
        "Summarize Chapter 4.",
        auth_context=alice_s1,
        session_id="sess_2",
        document_ids=[doc_a2.document_id],
    )
    assert hijack.retrieval_success is False
    assert hijack.uploaded_document_results == []
    assert hijack.errors and hijack.errors[0].code in ("MISSING_AUTH_CONTEXT", "UNAUTHORIZED_DOCUMENT")


def test_stage4b_record_aware_ranking_diversity_and_single_record_precision():
    from backend.retrieval.platform_kb import _ScoredKBChunk, _select_ranked_results

    def _chunk(
        *,
        rank_score: float,
        sim: float,
        rec_id: str,
        cid: str,
        text: str,
        is_cand: bool = True,
        overlap: float = 0.35,
        route_only: bool = False,
        sec: str = "observations",
    ) -> _ScoredKBChunk:
        return _ScoredKBChunk(
            rank_score=rank_score,
            dist=round(1.0 - sim, 4),
            similarity=sim,
            overlap=overlap,
            is_cand=is_cand,
            section_type=sec,
            record_id=rec_id,
            chunk_id=cid,
            doc_text=text,
            meta={"record_id": rec_id, "route_only": route_only, "product_key": "student_app"},
        )

    # 1. Single-record strong query retains multiple distinct complementary chunks from that
    # strong record instead of pulling weak non-candidate distractors solely for diversity.
    single_pool = [
        _chunk(rank_score=1.02, sim=0.78, rec_id="REC-MAIN", cid="m1", text="Tasks Workspace shows active sprint items."),
        _chunk(rank_score=0.97, sim=0.73, rec_id="REC-MAIN", cid="m2", text="Daily Activity logs submissions by date."),
        _chunk(rank_score=0.93, sim=0.69, rec_id="REC-MAIN", cid="m3", text="Task History tracks completed milestones."),
        _chunk(rank_score=0.78, sim=0.52, rec_id="REC-OTHER", cid="o1", text="Unrelated event landing summary.", is_cand=False),
    ]
    picked_single = _select_ranked_results(
        scored=single_pool,
        top_k=3,
        focus="general",
        is_cross_product=False,
        candidate_record_ids=["REC-MAIN"],
        candidate_record_groups=[["REC-MAIN"]],
    )
    assert [c.chunk_id for c in picked_single] == ["m1", "m2", "m3"]

    # 2. Near-duplicate / heavily overlapping chunk in the same record yields to complementary info.
    dup_pool = [
        _chunk(rank_score=1.02, sim=0.78, rec_id="REC-MAIN", cid="d1", text="Alpha beta gamma delta epsilon zeta eta theta."),
        _chunk(rank_score=0.98, sim=0.75, rec_id="REC-MAIN", cid="d2", text="Alpha beta gamma delta epsilon zeta eta theta iota."),
        _chunk(rank_score=0.88, sim=0.66, rec_id="REC-MAIN", cid="d3", text="Kappa lambda mu nu xi omicron pi rho sigma."),
        _chunk(rank_score=0.80, sim=0.58, rec_id="REC-ALT", cid="a1", text="Tau upsilon phi chi psi omega complementary workflow.", is_cand=False),
    ]
    picked_dup = _select_ranked_results(
        scored=dup_pool,
        top_k=3,
        focus="general",
        is_cross_product=False,
        candidate_record_ids=["REC-MAIN"],
        candidate_record_groups=[["REC-MAIN"]],
    )
    dup_ids = [c.chunk_id for c in picked_dup]
    assert dup_ids == ["d1", "d3", "a1"]
    assert "d2" not in dup_ids

    # 3. Irrelevant weak noise in a secondary candidate group is NEVER forced into Top-k.
    irrel_pool = [
        _chunk(rank_score=1.01, sim=0.76, rec_id="REC-A", cid="ra1", text="Strong primary feature observations."),
        _chunk(rank_score=0.95, sim=0.72, rec_id="REC-A", cid="ra2", text="Detailed configuration steps and constraints."),
        _chunk(rank_score=0.22, sim=0.21, rec_id="REC-NOISE", cid="rn1", text="Off-topic footer stub.", overlap=0.04, route_only=True),
    ]
    picked_irrel = _select_ranked_results(
        scored=irrel_pool,
        top_k=2,
        focus="general",
        is_cross_product=False,
        candidate_record_ids=["REC-A", "REC-NOISE"],
        candidate_record_groups=[["REC-A"], ["REC-NOISE"]],
    )
    assert [c.chunk_id for c in picked_irrel] == ["ra1", "ra2"]


def test_stage4b_multi_record_full_kb_coverage_and_phase9_safety(tmp_path: Path, shared_emb_service: EmbeddingService):
    from backend.eval.runner import seed_isolated_full_kb
    from backend.retrieval import EvidenceEvaluator

    chroma_dir, kb_col, _, rec_count, _ = seed_isolated_full_kb(
        tmp_path, embedding_service=shared_emb_service
    )
    assert rec_count == 68
    engine = SemanticRetrievalEngine(
        embedding_service=QueryEmbeddingService(embedding_service=shared_emb_service),
        platform_retriever=PlatformKBRetriever(persist_dir=chroma_dir, collection_name=kb_col),
        metadata_manager=MetadataManager(db_path=tmp_path / "full_kb_meta.db"),
    )
    evaluator = EvidenceEvaluator(enable_llm_evaluation=False)
    alice_full = TestingAuthProvider().authenticate(user_id="alice_full_kb", session_id="s_full_kb", roles=("intern",))

    expectations = [
        (
            "How many guides and answers are in the Help Center Hub, and how can users contact UpToSkills Support?",
            {"UPT-SUPPORT-HUB-001", "UPT-SUPPORT-002"},
            None,
        ),
        (
            "Compare the public UpToSkills website navigation with the authenticated InternOps Portal workspace.",
            {"INTERNOPS-PORTAL-001", "UPT-HOME-001", "INTERNOPS-DASHBOARD-001"},
            alice_full,
        ),
        (
            "Compare Free/Rookie and Early Bird Pro benefits across AI Interviews, AI Resume Builder limits, and Arena access.",
            {"UPT-DISCOVER-004", "UPT-DISCOVER-005", "UPT-ARENA-001"},
            None,
        ),
        (
            "How do Intern with UptoSkills, Jobflow Interns tab, and Student Dashboard My Internships serve different stages of finding and tracking internships?",
            {"UPT-DISCOVER-001", "UPT-JOBFLOW-001", "UPT-STUDENT-INTERNSHIPS-001"},
            None,
        ),
    ]
    for query, required_ids, auth_ctx in expectations:
        ret = engine.retrieve(
            RetrievalRequest(query=query, requested_scope="platform_knowledge_base", top_k=5),
            auth_context=auth_ctx,
        )
        assert ret.retrieval_success is True
        retrieved_ids = {hit.record_id for hit in ret.platform_results}
        assert required_ids <= retrieved_ids, f"Missing {required_ids - retrieved_ids} for {query}"
        # Citation provenance matches chunks accurately and Phase 9 yields zero false conflicts
        assert all(hit.chunk_id.startswith(hit.record_id) for hit in ret.platform_results)
        eval_res = evaluator.evaluate(ret, auth_context=auth_ctx)
        assert eval_res.contradiction_pairs == []

    # High-relevance single-record lookup retains multiple substantive chunks and avoids distractors (authorized)
    df03 = engine.retrieve(
        RetrievalRequest(
            query="What are the three subtabs inside InternOps Tasks?",
            requested_scope="platform_knowledge_base",
            top_k=5,
        ),
        auth_context=alice_full,
    )
    assert df03.platform_results[0].record_id == "INTERNOPS-TASKS-001"
    assert sum(1 for h in df03.platform_results if h.record_id == "INTERNOPS-TASKS-001") >= 2

    # Unauthenticated single-record lookup on private InternOps Tasks fails closed
    df03_unauth = engine.retrieve(
        RetrievalRequest(
            query="What are the three subtabs inside InternOps Tasks?",
            requested_scope="platform_knowledge_base",
            top_k=5,
        )
    )
    assert df03_unauth.retrieval_success is False
    assert df03_unauth.platform_results == []
    assert any(err.code == "MISSING_AUTH_CONTEXT" for err in df03_unauth.errors)


def test_stage4b_checkpoint_e_weak_candidate_rejection_and_legitimate_retention(
    tmp_path: Path, shared_emb_service: EmbeddingService
):
    from backend.eval.runner import seed_isolated_full_kb

    chroma_dir, kb_col, _, _, _ = seed_isolated_full_kb(
        tmp_path, embedding_service=shared_emb_service
    )
    retriever = PlatformKBRetriever(persist_dir=chroma_dir, collection_name=kb_col)
    engine = SemanticRetrievalEngine(
        embedding_service=QueryEmbeddingService(embedding_service=shared_emb_service),
        platform_retriever=retriever,
        metadata_manager=MetadataManager(db_path=tmp_path / "chk_e_meta.db"),
    )

    # 1. Unanswerable in-domain gap (BMK-UN-01): Phase 7 candidate matches must NOT bypass
    # weak-evidence safeguards when similarity < strong_similarity and overlap is sparse.
    un01 = engine.retrieve(
        RetrievalRequest(
            query="What is the exact INR penalty fee for cancelling a corporate enterprise subscription early?",
            requested_scope="platform_knowledge_base",
            top_k=5,
        )
    )
    assert un01.retrieval_success is True
    assert un01.candidate_record_ids
    assert un01.platform_results == []

    # 2. Controlled synthetic distance/overlap admission matrix using isolated Chroma collection:
    # candidate status alone never promotes sub-floor or weak low-overlap chunks, while legitimate
    # keyword-supported candidates and strong-similarity chunks still pass cleanly.
    synth_col_name = "synth_cand_gate"
    client = chromadb.PersistentClient(
        path=str(tmp_path / "synth_chroma"),
        settings=Settings(anonymized_telemetry=False, allow_reset=True),
    )
    col = client.get_or_create_collection(name=synth_col_name, metadata={"hnsw:space": "cosine"})
    docs = [
        "UpToSkills subscription pricing page benefits and payment provider options",  # 1/9 query hit
        "Corporate enterprise early subscription cancellation penalty fee schedule rules",  # strong lexical overlap
        "Generic dashboard layout overview without fee details",  # sub-floor even if candidate
        "General platform guide for student accounts and profile navigation",  # strong cosine similarity
    ]
    col.upsert(
        ids=["c_weak_cand", "c_kw_cand", "c_subfloor_cand", "c_strong_noncand"],
        documents=docs,
        embeddings=[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
        metadatas=[
            {"record_id": "REC-WEAK-CAND", "product_key": "student_app", "route_only": False},
            {"record_id": "REC-KW-CAND", "product_key": "student_app", "route_only": False},
            {"record_id": "REC-SUB-CAND", "product_key": "student_app", "route_only": False},
            {"record_id": "REC-STRONG-OTHER", "product_key": "student_app", "route_only": False},
        ],
    )
    synth_ret = PlatformKBRetriever(
        persist_dir=tmp_path / "synth_chroma",
        collection_name=synth_col_name,
        min_similarity=0.25,
        strong_similarity=0.40,
    )
    # Patch _run_query cleanly with controlled cosine distances:
    # c_weak_cand -> sim=0.31 (weak, low overlap, single-target candidate -> MUST REJECT)
    # c_kw_cand -> sim=0.30 (legitimate high keyword overlap >= 0.34 -> MUST ADMIT)
    # c_subfloor_cand -> sim=0.22 (< 0.25 min_similarity -> MUST REJECT)
    # c_strong_noncand -> sim=0.52 (>= strong_similarity 0.40 -> MUST ADMIT)
    synth_ret._run_query = lambda collection, emb, n_results, where=None: (
        ["c_weak_cand", "c_kw_cand", "c_subfloor_cand", "c_strong_noncand"],
        docs,
        [
            {"record_id": "REC-WEAK-CAND", "product_key": "student_app", "route_only": False},
            {"record_id": "REC-KW-CAND", "product_key": "student_app", "route_only": False},
            {"record_id": "REC-SUB-CAND", "product_key": "student_app", "route_only": False},
            {"record_id": "REC-STRONG-OTHER", "product_key": "student_app", "route_only": False},
        ],
        [0.69, 0.70, 0.78, 0.48],
    )
    hits, _ = synth_ret.retrieve(
        query_text="exact INR penalty fee for cancelling corporate subscription early",
        query_embedding=[1.0, 0.0],
        top_k=5,
        candidate_record_ids=["REC-WEAK-CAND", "REC-KW-CAND", "REC-SUB-CAND"],
        candidate_record_groups=[["REC-WEAK-CAND", "REC-KW-CAND", "REC-SUB-CAND"]],
    )
    admitted_ids = {h.record_id for h in hits}
    assert "REC-WEAK-CAND" not in admitted_ids
    assert "REC-SUB-CAND" not in admitted_ids
    assert "REC-KW-CAND" in admitted_ids
    assert "REC-STRONG-OTHER" in admitted_ids
    assert engine.retrieve(
        RetrievalRequest(
            query="Compare Free/Rookie and Early Bird Pro benefits across AI Interviews, AI Resume Builder limits, and Arena access.",
            requested_scope="platform_knowledge_base",
            top_k=5,
        )
    ).platform_results
