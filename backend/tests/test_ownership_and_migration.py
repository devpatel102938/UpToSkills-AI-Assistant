"""
Phase 8 Ownership, SQLite Migration, Auth Security, and Concurrency Tests.

Covers:
- Pre-Phase-8 SQLite schema migration (idempotent) & isolated copy verification of populated v2 DB
- Legacy ownerless row preservation and quarantine (no automatic ownership assignment)
- Fail-closed TrustedAuthContext checks & rejection of forged client auth payloads
- Owner-scoped SHA-256 deduplication and partial unique index `uq_doc_owner_hash`
- Concurrent duplicate upload safety (ThreadPoolExecutor + no INSERT OR REPLACE loss)
- Authorization denial on cross-user or legacy unowned documents
"""

from __future__ import annotations

import gc
import hashlib
import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from backend.ingestion.embeddings import EmbeddingService
from backend.ingestion.metadata import MetadataManager
from backend.ingestion.models import DocumentMetadata
from backend.ingestion.pipeline import IngestionPipeline
from backend.ingestion.storage import StorageManager
from backend.ingestion.validator import FileValidator
from backend.ingestion.vector_store import VectorStoreManager
from backend.retrieval.auth import (
    AuthenticationError,
    AuthenticationNotConfiguredError,
    AuthorizationError,
    TestingAuthProvider,
    TrustedAuthContext,
    UnconfiguredAuthProvider,
    validate_trusted_auth,
)


def _create_pre_phase8_sqlite_db(db_path: Path) -> None:
    """Builds a legacy Phase 1-5 SQLite DB lacking owner_user_id/session_id/visibility."""
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE document_metadata (
                document_id TEXT PRIMARY KEY,
                original_filename TEXT NOT NULL,
                safe_filename TEXT NOT NULL,
                category TEXT NOT NULL,
                file_type TEXT NOT NULL,
                mime_type TEXT NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                sha256_hash TEXT NOT NULL,
                storage_path TEXT NOT NULL,
                upload_timestamp TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'stored',
                metadata_json TEXT
            );
            """
        )
        conn.execute("CREATE INDEX idx_doc_hash ON document_metadata(sha256_hash);")
        conn.execute(
            """
            CREATE TABLE document_extraction (
                document_id TEXT PRIMARY KEY,
                file_type TEXT NOT NULL DEFAULT '',
                raw_text TEXT NOT NULL DEFAULT '',
                char_count INTEGER NOT NULL DEFAULT 0,
                word_count INTEGER NOT NULL DEFAULT 0,
                page_count INTEGER NOT NULL DEFAULT 0,
                extraction_status TEXT NOT NULL DEFAULT 'success',
                extracted_at TEXT NOT NULL,
                payload_json TEXT
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE document_chunks (
                chunk_id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                page_number INTEGER DEFAULT 0,
                estimated_tokens INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                metadata_json TEXT
            );
            """
        )
        # Seed two legacy ownerless rows sharing the same hash
        for idx, doc_id in enumerate(("doc_legacy_1", "doc_legacy_2")):
            conn.execute(
                """
                INSERT INTO document_metadata VALUES (?, ?, ?, 'documents', '.txt', 'text/plain', 42, ?, ?, '2026-11-30T10:00:00Z', 'indexed', '{}');
                """,
                (doc_id, f"legacy_{idx}.txt", f"legacy_{idx}.txt", "a" * 64, f"documents/{doc_id}_legacy.txt"),
            )
            conn.execute(
                """
                INSERT INTO document_extraction VALUES (?, 'txt', 'Legacy extracted content', 24, 3, 1, 'success', '2026-11-30T10:00:01Z', '{}');
                """,
                (doc_id,),
            )
            conn.execute(
                """
                INSERT INTO document_chunks VALUES (?, ?, 0, 'Legacy extracted content', 1, 4, '2026-11-30T10:00:02Z', '{}');
                """,
                (f"{doc_id}_chunk_0", doc_id),
            )
        conn.commit()


def test_sqlite_migration_preserves_legacy_data_and_is_idempotent(tmp_path):
    db_path = tmp_path / "legacy_metadata.db"
    _create_pre_phase8_sqlite_db(db_path)

    # First migration pass
    mgr1 = MetadataManager(db_path=db_path)
    # Second migration pass (idempotent)
    mgr2 = MetadataManager(db_path=db_path)

    assert mgr2.get_schema_version() == 2
    assert mgr2.count_total() == 2
    assert mgr2.count_legacy_unowned() == 2

    # Legacy extractions and chunks remain intact without assigning an owner
    for doc_id in ("doc_legacy_1", "doc_legacy_2"):
        meta = mgr2.get_by_id(doc_id)
        assert meta is not None
        assert meta.owner_user_id is None
        assert meta.session_id is None
        assert meta.visibility == "private"
        assert mgr2.get_extraction(doc_id) is not None
        assert len(mgr2.get_chunks(doc_id)) == 1

    # Partial unique composite index exists
    with sqlite3.connect(str(db_path)) as conn:
        indexes = {row[1]: row for row in conn.execute("PRAGMA index_list(document_metadata);").fetchall()}
        assert "uq_doc_owner_hash" in indexes
        assert indexes["uq_doc_owner_hash"][2] == 1  # unique == 1


def test_sqlite_migration_against_isolated_copy_of_live_db(tmp_path):
    """Builds an isolated populated v2 metadata.db, copies it, and verifies copy & source integrity."""
    source_dir = tmp_path / "source_store"
    source_dir.mkdir(parents=True, exist_ok=True)
    source_db = source_dir / "metadata.db"

    src_mgr = MetadataManager(db_path=source_db, storage_backend="chroma_sqlite")

    legacy_doc_id = "doc_synthetic_legacy_v2"
    legacy_meta = DocumentMetadata(
        document_id=legacy_doc_id,
        original_filename="legacy_handbook.pdf",
        safe_filename="legacy_handbook.pdf",
        category="documents",
        file_type=".pdf",
        mime_type="application/pdf",
        file_size_bytes=4096,
        sha256_hash="c" * 64,
        storage_path="documents/legacy_handbook.pdf",
        upload_timestamp="2026-12-01T10:00:00+00:00",
        status="indexed",
        owner_user_id=None,
        session_id=None,
        visibility="private",
    )
    assert src_mgr.save(legacy_meta) is True
    legacy_chunks = [
        {
            "chunk_id": f"{legacy_doc_id}_chunk_{idx}",
            "document_id": legacy_doc_id,
            "chunk_index": idx,
            "text": f"Legacy handbook section {idx} describing UpToSkills workspace rules.",
            "page_number": (idx // 4) + 1,
            "estimated_tokens": 10,
            "category": "documents",
            "file_type": ".pdf",
            "filename": "legacy_handbook.pdf",
            "source_type": "uploaded_document",
            "visibility": "private",
        }
        for idx in range(12)
    ]
    assert (
        src_mgr.save_extraction(
            legacy_doc_id,
            {
                "file_type": ".pdf",
                "raw_text": "\n".join(c["text"] for c in legacy_chunks),
                "total_pages": 3,
            },
            extraction_status="success",
        )
        is True
    )
    assert src_mgr.save_chunks(legacy_doc_id, legacy_chunks) is True

    owned_doc_id = "doc_synthetic_owned_alice"
    owned_meta = DocumentMetadata(
        document_id=owned_doc_id,
        original_filename="alice_notes.txt",
        safe_filename="alice_notes.txt",
        category="documents",
        file_type=".txt",
        mime_type="text/plain",
        file_size_bytes=512,
        sha256_hash="d" * 64,
        storage_path="documents/alice_notes.txt",
        upload_timestamp="2026-12-02T10:00:00+00:00",
        status="indexed",
        owner_user_id="alice",
        session_id="sess_alice_v2",
        visibility="private",
    )
    assert src_mgr.save(owned_meta) is True
    owned_chunks = [
        {
            "chunk_id": f"{owned_doc_id}_chunk_{idx}",
            "document_id": owned_doc_id,
            "chunk_index": idx,
            "text": f"Alice private study note {idx}.",
            "page_number": 1,
            "estimated_tokens": 6,
            "category": "documents",
            "file_type": ".txt",
            "filename": "alice_notes.txt",
            "source_type": "uploaded_document",
            "owner_user_id": "alice",
            "visibility": "private",
        }
        for idx in range(2)
    ]
    assert (
        src_mgr.save_extraction(
            owned_doc_id,
            {
                "file_type": ".txt",
                "raw_text": "\n".join(c["text"] for c in owned_chunks),
                "total_pages": 1,
            },
            extraction_status="success",
        )
        is True
    )
    assert src_mgr.save_chunks(owned_doc_id, owned_chunks) is True

    # Close any lingering SQLite handles and flush WAL pages before shutil.copy2.
    del src_mgr
    gc.collect()
    chk_conn = sqlite3.connect(str(source_db))
    try:
        chk_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        chk_conn.commit()
    finally:
        chk_conn.close()

    source_sha_before = hashlib.sha256(source_db.read_bytes()).hexdigest()

    copy_db = tmp_path / "copied_live_metadata.db"
    shutil.copy2(source_db, copy_db)

    mgr = MetadataManager(db_path=copy_db, storage_backend="chroma_sqlite")
    assert mgr.get_schema_version() == 2
    assert mgr.count_total() == 2
    assert mgr.count_legacy_unowned() == 1

    legacy_doc = mgr.get_by_id(legacy_doc_id)
    assert legacy_doc is not None
    assert legacy_doc.owner_user_id is None
    assert legacy_doc.visibility == "private"
    assert mgr.get_extraction(legacy_doc_id) is not None
    assert mgr.count_chunks(legacy_doc_id) == 12
    assert mgr.list_authorized_document_ids("any_user") == []

    owned_doc = mgr.get_by_id(owned_doc_id)
    assert owned_doc is not None
    assert owned_doc.owner_user_id == "alice"
    assert mgr.get_extraction(owned_doc_id) is not None
    assert mgr.count_chunks(owned_doc_id) == 2
    assert mgr.list_authorized_document_ids("alice") == [owned_doc_id]
    assert mgr.list_authorized_document_ids("bob") == []

    # Confirm original fixture database remained completely unchanged
    assert hashlib.sha256(source_db.read_bytes()).hexdigest() == source_sha_before


def test_auth_provider_fail_closed_and_client_forgery_rejected(monkeypatch):
    # Unconfigured production auth provider fails closed
    with pytest.raises(AuthenticationNotConfiguredError):
        UnconfiguredAuthProvider().authenticate(token="dummy")

    # Naive direct construction or model_validate cannot forge server seal
    naive_ctx = TrustedAuthContext(user_id="victim", auth_verified=True)
    assert naive_ctx.is_server_sealed is False
    with pytest.raises(AuthorizationError):
        validate_trusted_auth(naive_ctx)

    forged = TrustedAuthContext.model_validate({"user_id": "victim", "auth_verified": True})
    assert forged.is_server_sealed is False
    with pytest.raises(AuthorizationError):
        validate_trusted_auth(forged)

    from_client = TrustedAuthContext.from_client_payload(
        {"user_id": "victim", "auth_verified": True, "roles": ["admin"]}
    )
    assert from_client.auth_verified is False
    assert from_client.is_server_sealed is False
    with pytest.raises(AuthorizationError):
        validate_trusted_auth(from_client)

    with pytest.raises(AuthorizationError):
        validate_trusted_auth(None)

    # TestingAuthProvider works in test env, blocks in production env
    auth_provider = TestingAuthProvider()
    valid = auth_provider.authenticate(user_id="alice", session_id="sess_1")
    assert valid.auth_verified is True
    assert valid.is_server_sealed is True
    assert validate_trusted_auth(valid, require_session=True).user_id == "alice"

    monkeypatch.setenv("RAG_ENV", "production")
    with pytest.raises(AuthenticationError):
        auth_provider.authenticate(user_id="alice")


def _build_strict_pipeline(tmp_path: Path, *, require_owner: bool = True) -> IngestionPipeline:
    storage_dir = tmp_path / "uploads"
    db_path = tmp_path / "meta.db"
    chroma_dir = tmp_path / "chroma"
    storage = StorageManager(base_dir=storage_dir)
    meta = MetadataManager(db_path=db_path)
    emb = EmbeddingService()
    vstore = VectorStoreManager(
        persist_dir=chroma_dir,
        collection_name="test_owned_rag",
        embedding_service=emb,
    )
    return IngestionPipeline(
        validator=FileValidator(),
        storage_manager=storage,
        metadata_manager=meta,
        embedding_service=emb,
        vector_store=vstore,
        require_owner=require_owner,
    )


def test_strict_pipeline_requires_ownership_and_scopes_dedup_per_user(tmp_path):
    pipe = _build_strict_pipeline(tmp_path, require_owner=True)
    content = b"UpToSkills confidential policy notes for ML classification and PCA."

    # Missing or unverified auth rejected fail-closed
    with pytest.raises(AuthorizationError):
        pipe.process_file("notes.txt", content)

    with pytest.raises(AuthorizationError):
        pipe.process_authenticated_file(
            "notes.txt",
            content,
            TrustedAuthContext(user_id="alice", auth_verified=True),
        )

    provider = TestingAuthProvider()
    alice_ctx = provider.authenticate(user_id="alice", session_id="sess_a1")
    bob_ctx = provider.authenticate(user_id="bob", session_id="sess_b1")

    res_a1 = pipe.process_authenticated_file("alice_notes.txt", content, alice_ctx)
    assert res_a1.success is True
    assert res_a1.upload_success is True
    assert res_a1.metadata.owner_user_id == "alice"
    assert res_a1.metadata.session_id == "sess_a1"
    assert res_a1.metadata.visibility == "private"

    # Bob uploading identical SHA-256 bytes creates Bob's own isolated doc (NOT dedup leak!)
    res_b1 = pipe.process_authenticated_file("bob_notes.txt", content, bob_ctx)
    assert res_b1.success is True
    assert res_b1.upload_success is True
    assert res_b1.document_id != res_a1.document_id
    assert res_b1.metadata.owner_user_id == "bob"

    # Alice uploading same bytes again (even under sess_a2) deduplicates strictly to Alice's doc
    alice_s2 = provider.authenticate(user_id="alice", session_id="sess_a2")
    res_a_dup = pipe.process_authenticated_file("alice_copy.txt", content, alice_s2)
    assert res_a_dup.upload_success is False
    assert res_a_dup.validation_result.is_duplicate is True
    assert res_a_dup.document_id == res_a1.document_id

    # Authorization helper verification
    allowed_a, denied_a = pipe.metadata.authorize_document_ids("alice", [res_a1.document_id, res_b1.document_id])
    assert allowed_a == [res_a1.document_id]
    assert denied_a == [res_b1.document_id]

    # Verify Chroma chunks include full ownership metadata
    chunks_a = pipe.vector_store.get_document_chunks(res_a1.document_id)
    assert len(chunks_a) >= 1
    assert all(c["owner_user_id"] == "alice" for c in chunks_a)
    assert all(c["source_type"] == "uploaded_document" for c in chunks_a)
    assert all(c["visibility"] == "private" for c in chunks_a)


def test_partial_unique_index_prevents_insert_or_replace_data_loss(tmp_path):
    db_path = tmp_path / "strict_meta.db"
    mgr = MetadataManager(db_path=db_path)

    m1 = DocumentMetadata(
        document_id="doc_win",
        original_filename="file.txt",
        safe_filename="file.txt",
        category="documents",
        file_type=".txt",
        mime_type="text/plain",
        file_size_bytes=50,
        sha256_hash="f" * 64,
        storage_path="documents/doc_win_file.txt",
        upload_timestamp="2026-12-03T10:00:00Z",
        status="indexed",
        owner_user_id="alice",
        session_id="sess_1",
        visibility="private",
    )
    assert mgr.save(m1) is True

    # Attempting to save a DIFFERENT doc_id with same (owner_user_id, sha256_hash) must raise IntegrityError
    # rather than silently deleting doc_win via INSERT OR REPLACE!
    m_conflict = m1.model_copy(update={"document_id": "doc_loser", "storage_path": "documents/doc_loser_file.txt"})
    with pytest.raises(sqlite3.IntegrityError):
        mgr.save(m_conflict)

    # Winning row & ownership stay completely intact
    still_there = mgr.get_by_id("doc_win")
    assert still_there is not None
    assert still_there.status == "indexed"
    assert mgr.get_by_id("doc_loser") is None


def test_concurrent_duplicate_uploads_same_owner_are_atomic_and_clean(tmp_path):
    pipe = _build_strict_pipeline(tmp_path, require_owner=True)
    provider = TestingAuthProvider()
    alice = provider.authenticate(user_id="alice", session_id="sess_concurrent")
    payload = (
        "PCA projects high-dimensional features onto orthogonal principal components "
        "maximizing retained variance across the uploaded study dataset."
    ).encode("utf-8")

    def _upload(i: int):
        return pipe.process_authenticated_file(f"concurrent_{i}.txt", payload, alice)

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_upload, range(6)))

    winners = [r for r in results if r.upload_success]
    dups = [r for r in results if r.validation_result.is_duplicate]
    assert len(winners) == 1
    assert len(dups) == 5
    winning_id = winners[0].document_id
    assert all(r.document_id == winning_id for r in results)

    # Exactly 1 row in SQLite, 1 file on disk, and consistent chunks/vectors
    assert pipe.metadata.count_total() == 1
    stored_files = list((tmp_path / "uploads" / "documents").glob("*"))
    assert len(stored_files) == 1
    assert pipe.vector_store.count_by_document(winning_id) == pipe.metadata.count_chunks(winning_id)


def test_stage2b_def09_lifecycle_methods_enforce_ownership_fail_closed(tmp_path):
    provider = TestingAuthProvider()
    alice = provider.authenticate(user_id="alice", session_id="sess_a")
    bob = provider.authenticate(user_id="bob", session_id="sess_b")
    forged_alice = TrustedAuthContext(user_id="alice", auth_verified=True)

    # Even if an instance was created with require_owner=False, owned docs MUST fail closed
    pipe_strict = _build_strict_pipeline(tmp_path / "strict", require_owner=True)
    res_alice = pipe_strict.process_authenticated_file(
        "alice_secret.txt",
        b"Confidential Alice notes covering ownership and deletion permissions.",
        alice,
    )
    res_bob = pipe_strict.process_authenticated_file(
        "bob_secret.txt",
        b"Bob notes covering neural networks and gradient descent optimization.",
        bob,
    )
    alice_doc = res_alice.document_id
    bob_doc = res_bob.document_id
    assert alice_doc and bob_doc

    # Unauthorized callers cannot inspect/reextract, reprocess, or delete Alice's doc
    for bad_auth in (None, forged_alice, bob):
        with pytest.raises(AuthorizationError):
            pipe_strict.get_or_reextract(alice_doc, auth_context=bad_auth)
        with pytest.raises(AuthorizationError):
            pipe_strict.reprocess_document(alice_doc, auth_context=bad_auth)
        with pytest.raises(AuthorizationError):
            pipe_strict.delete_document(alice_doc, auth_context=bad_auth)

    # Unowned/non-existent probe with require_owner=True also fails closed without valid auth
    with pytest.raises(AuthorizationError):
        pipe_strict.delete_document("doc_legacy_missing", auth_context=None)

    # Alice's document and vectors remain intact after rejected attempts
    assert pipe_strict.metadata.get_by_id(alice_doc) is not None
    assert pipe_strict.vector_store.count_by_document(alice_doc) >= 1

    # VectorStoreManager.query_by_text enforces owner scoping when auth_context supplied
    with pytest.raises(AuthorizationError):
        pipe_strict.vector_store.query_by_text("confidential Alice notes", auth_context=None, require_owner_filter=True)

    bob_hits = pipe_strict.vector_store.query_by_text("confidential Alice notes", top_k=5, auth_context=bob)
    assert all(h["document_id"] == bob_doc for h in bob_hits)

    # Legitimate owner Alice succeeds on extract, reprocess, and delete
    extracted, err = pipe_strict.get_or_reextract(alice_doc, auth_context=alice)
    assert err is None and extracted is not None
    rep = pipe_strict.reprocess_document(alice_doc, auth_context=alice)
    assert rep is not None and rep.success is True
    assert pipe_strict.delete_document(alice_doc, auth_context=alice) is True
    assert pipe_strict.metadata.get_by_id(alice_doc) is None


def test_stage2b_def09_streamlit_import_no_db_side_effects_and_auth_fail_closed(monkeypatch):
    import importlib
    import backend.ingestion.metadata as meta_mod

    def _forbid_live_db(*args, **kwargs):
        raise AssertionError("MetadataManager/SQLite must NOT run at backend.streamlit_app import time!")

    monkeypatch.setattr(meta_mod.MetadataManager, "__init__", _forbid_live_db)
    import backend.streamlit_app as app_mod

    importlib.reload(app_mod)
    assert callable(app_mod.render_extraction)
    assert callable(app_mod.resolve_streamlit_auth_context)

    # Fail-closed when dev UI opt-in env is absent or RAG_ENV=production or user_id blank
    monkeypatch.delenv("RAG_ENABLE_LEGACY_INGESTION_UI", raising=False)
    with pytest.raises(AuthorizationError):
        app_mod.resolve_streamlit_auth_context(user_id="alice")

    monkeypatch.setenv("RAG_ENABLE_LEGACY_INGESTION_UI", "true")
    monkeypatch.setenv("RAG_ENV", "production")
    with pytest.raises(AuthorizationError):
        app_mod.resolve_streamlit_auth_context(user_id="alice")

    monkeypatch.setenv("RAG_ENV", "development")
    with pytest.raises(AuthorizationError):
        app_mod.resolve_streamlit_auth_context(user_id="   ")

    sealed = app_mod.resolve_streamlit_auth_context(user_id="alice", session_id="s_dev")
    assert sealed.user_id == "alice"
    assert sealed.is_server_sealed is True
