"""
Comprehensive Offline Acceptance & Regression Tests for ChromaDB + SQLite -> PostgreSQL + pgvector Migration.

Covers:
1. PostgreSQL configuration, TLS verification policy, credential redaction, and explicit error propagation (never silent empty fallbacks)
2. PostgreSQL metadata repository contract (`PostgresMetadataManager` & `PostgresWebCacheManager`)
3. pgvector adapter (`PgVectorStoreManager`, `PgVectorPlatformKBStore`), cosine similarity parity, 384-d validation, and recursive Chroma `where` compiler
4. Controlled storage backend cutover (`chroma_sqlite` default preserved, fail-closed `postgres_pgvector` when PG/psycopg unavailable)
5. Step A–E Data Migration:
   - Real read-only Step A/B/C backup, export, and dry-run validation on an isolated ChromaDB (`426` KB + `36` RAG chunks) & SQLite (`metadata.db` + `web_cache.db`) source store in `tmp_path`
   - Offline idempotent Step D import, orphan vector quarantine (`rag.orphan_legacy_vectors`), checkpoint resumability, and Step E parity verification
6. Retrieval & Phase 7-10 + W1 preservation (`PlatformKBRetriever`, `UploadedDocumentRetriever`, `SemanticRetrievalEngine`, `RAGPipelineOrchestrator`, `merge_web_evidence_into_retrieval_result`) with `RAG_ENABLE_LIVE_WEB=false`
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

from backend import config as _cfg
from backend.generation.orchestrator import RAGPipelineOrchestrator
from backend.ingestion.knowledge_base import KnowledgeBaseManager
from backend.ingestion.metadata import MetadataManager
from backend.ingestion.models import DocumentMetadata
from backend.ingestion.vector_store import VectorStoreManager
from backend.llm.fallback_router import FallbackLLMRouter
from backend.retrieval._chroma import get_persistent_chroma_client
from backend.retrieval.auth import AuthorizationError, TestingAuthProvider, TrustedAuthContext
from backend.retrieval.hybrid import SemanticRetrievalEngine, merge_web_evidence_into_retrieval_result
from backend.retrieval.models import LiveWebChunkEvidence
from backend.retrieval.platform_kb import PlatformKBRetrievalError, PlatformKBRetriever
from backend.retrieval.uploaded import UploadedDocumentRetriever, UploadedRetrievalError
from backend.retrieval.web_cache import WebCacheManager
from backend.scripts.migrate_chroma_sqlite_to_postgres import (
    create_backup,
    compute_retrieval_parity,
    dry_run_validate,
    export_sources,
    import_to_postgres,
    verify_integrity,
)
from backend.storage.factory import resolve_storage_backend
from backend.storage.pgvector_store import (
    PgVectorPlatformKBStore,
    PgVectorStoreManager,
    compile_where_clause,
    format_pgvector_literal,
    validate_embedding_vector,
)
from backend.storage.postgres_db import (
    DatabaseConfigurationError,
    DatabaseIntegrityError,
    DatabaseQueryError,
    DatabaseUnavailableError,
    PostgresConfig,
    PostgresConnectionManager,
    resolve_tls_settings,
)
from backend.storage.postgres_metadata import PostgresMetadataManager, PostgresWebCacheManager


# ---------------------------------------------------------------------------
# Lightweight In-Memory PostgreSQL + pgvector Fake Engine (Tests Only)
# ---------------------------------------------------------------------------


def _cosine_distance(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 1.0
    sim = dot / (na * nb)
    return 1.0 - max(-1.0, min(1.0, sim))


def _parse_vector_lit(raw: str) -> List[float]:
    return [float(x) for x in raw.strip("[]").split(",") if x.strip()]


class _FakeResultCursor:
    def __init__(self, rows: Optional[List[Dict[str, Any]]] = None, rowcount: int = 0) -> None:
        self._rows = rows or []
        self.rowcount = rowcount

    def fetchone(self) -> Optional[Dict[str, Any]]:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> List[Dict[str, Any]]:
        return list(self._rows)


class _InMemoryPgState:
    def __init__(self) -> None:
        self.documents: Dict[str, Dict[str, Any]] = {}
        self.extractions: Dict[str, Dict[str, Any]] = {}
        self.document_chunks: Dict[str, Dict[str, Any]] = {}
        self.orphan_vectors: Dict[str, Dict[str, Any]] = {}
        self.kb_records: Dict[str, Dict[str, Any]] = {}
        self.kb_chunks: Dict[str, Dict[str, Any]] = {}
        self.kb_manifests: Dict[str, Dict[str, Any]] = {}
        self.web_cache: Dict[str, Dict[str, Any]] = {}
        self.checkpoints: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
        self.schema_migrations: Dict[int, str] = {1: "baseline"}
        self.fail_on_kb_batch: Optional[int] = None


class _FakePgConnection:
    """Deterministic fake PostgreSQL + pgvector connection honoring COMMIT/ROLLBACK."""

    def __init__(self, state: _InMemoryPgState) -> None:
        self.state = state
        self.committed = False
        self.rolled_back = False
        self.closed = False
        self._local_settings: Dict[str, str] = {}

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True

    def close(self) -> None:
        self.closed = True

    def execute(self, sql: str, params: Tuple[Any, ...] = ()) -> _FakeResultCursor:
        norm = " ".join(sql.split())

        if norm.startswith("SELECT set_config("):
            return _FakeResultCursor()
        if norm.startswith("SELECT pg_advisory_xact_lock("):
            return _FakeResultCursor()
        if "SELECT current_database()" in norm:
            return _FakeResultCursor([{"db": "uptoskills_test", "schema_name": "rag"}])
        if "FROM pg_extension WHERE extname = 'vector'" in norm:
            return _FakeResultCursor([{"extversion": "0.8.0"}])
        if "FROM rag.schema_migrations" in norm:
            return _FakeResultCursor([{"max_ver": max(self.state.schema_migrations or {0: ""})}])

        # ---- rag.documents ----
        if norm.startswith("INSERT INTO rag.documents"):
            is_standalone_chunk_stub = len(params) == 12 and "ON CONFLICT (document_id) DO NOTHING" in norm
            if is_standalone_chunk_stub:
                doc_id = str(params[0])
                if doc_id not in self.state.documents:
                    self.state.documents[doc_id] = {
                        "document_id": doc_id,
                        "original_filename": params[1],
                        "safe_filename": params[2],
                        "category": params[3],
                        "file_type": params[4],
                        "mime_type": params[5],
                        "file_size_bytes": 0,
                        "sha256_hash": params[6],
                        "storage_path": params[7],
                        "upload_timestamp": "2026-12-10T00:00:00+00:00",
                        "status": "indexed",
                        "metadata_json": "{}",
                        "source_type": params[8],
                        "owner_user_id": params[9],
                        "session_id": params[10],
                        "visibility": params[11],
                        "is_orphan": False,
                    }
                return _FakeResultCursor(rowcount=1)

            doc_id = str(params[0])
            owner = params[12]
            sha = params[7]
            if "ON CONFLICT" not in norm and owner is not None:
                for ex in self.state.documents.values():
                    if ex.get("owner_user_id") == owner and ex.get("sha256_hash") == sha and ex["document_id"] != doc_id:
                        raise RuntimeError("UniqueViolation uq_rag_doc_owner_hash")
            ex_row = self.state.documents.get(doc_id)
            self.state.documents[doc_id] = {
                "document_id": doc_id,
                "original_filename": params[1],
                "safe_filename": params[2],
                "category": params[3],
                "file_type": params[4],
                "mime_type": params[5],
                "file_size_bytes": params[6],
                "sha256_hash": params[7],
                "storage_path": params[8],
                "upload_timestamp": params[9],
                "status": params[10],
                "metadata_json": params[11],
                "owner_user_id": params[12] if params[12] is not None else (ex_row or {}).get("owner_user_id"),
                "session_id": params[13] if params[13] is not None else (ex_row or {}).get("session_id"),
                "visibility": params[14],
                "is_orphan": False,
            }
            return _FakeResultCursor(rowcount=1)

        if "SELECT * FROM rag.documents WHERE owner_user_id = %s AND sha256_hash = %s" in norm:
            uid, sha = params[0], params[1]
            matches = [d for d in self.state.documents.values() if d.get("owner_user_id") == uid and d.get("sha256_hash") == sha]
            return _FakeResultCursor(matches[:1])

        if "SELECT * FROM rag.documents WHERE owner_user_id IS NULL AND sha256_hash = %s" in norm:
            sha = params[0]
            matches = [d for d in self.state.documents.values() if d.get("owner_user_id") is None and d.get("sha256_hash") == sha]
            return _FakeResultCursor(matches[:1])

        if "SELECT * FROM rag.documents WHERE document_id = %s" in norm:
            row = self.state.documents.get(str(params[0]))
            return _FakeResultCursor([row] if row else [])

        if "SELECT document_id FROM rag.documents WHERE owner_user_id IS NOT NULL AND owner_user_id = %s" in norm:
            uid = params[0]
            idx = 1
            sess = None
            if "AND session_id = %s" in norm:
                sess = params[idx]
                idx += 1
            in_ids = set(params[idx:]) if "AND document_id IN" in norm else None
            out = []
            for d in self.state.documents.values():
                if d.get("owner_user_id") != uid or d.get("visibility") == "quarantined" or d.get("is_orphan"):
                    continue
                if sess is not None and d.get("session_id") != sess:
                    continue
                if in_ids is not None and d["document_id"] not in in_ids:
                    continue
                out.append({"document_id": d["document_id"]})
            return _FakeResultCursor(out)

        if norm == "SELECT document_id, sha256_hash, owner_user_id, visibility FROM rag.documents;":
            return _FakeResultCursor(list(self.state.documents.values()))

        if "DELETE FROM rag.documents WHERE document_id = %s" in norm:
            existed = self.state.documents.pop(str(params[0]), None) is not None
            return _FakeResultCursor(rowcount=1 if existed else 0)

        # ---- rag.document_extractions ----
        if norm.startswith("INSERT INTO rag.document_extractions"):
            doc_id = str(params[0])
            self.state.extractions[doc_id] = {
                "document_id": doc_id,
                "file_type": params[1],
                "raw_text": params[2],
                "char_count": params[3],
                "word_count": params[4],
                "page_count": params[5],
                "extraction_status": params[6],
                "extracted_at": params[7],
                "payload_json": params[8],
                "error_message": params[9],
            }
            return _FakeResultCursor(rowcount=1)
        if norm.startswith("UPDATE rag.documents SET extraction_status"):
            doc_id = str(params[2])
            if doc_id in self.state.documents:
                self.state.documents[doc_id]["extraction_status"] = params[0]
            return _FakeResultCursor(rowcount=1)
        if "SELECT payload_json, extraction_status FROM rag.document_extractions" in norm:
            r = self.state.extractions.get(str(params[0]))
            return _FakeResultCursor([r] if r else [])
        if norm == "SELECT document_id FROM rag.document_extractions;":
            return _FakeResultCursor([{"document_id": k} for k in self.state.extractions])
        if "DELETE FROM rag.document_extractions WHERE document_id = %s" in norm:
            existed = self.state.extractions.pop(str(params[0]), None) is not None
            return _FakeResultCursor(rowcount=1 if existed else 0)

        # ---- rag.document_chunks ----
        if norm.startswith("INSERT INTO rag.document_chunks"):
            if len(params) == 20:
                cid = str(params[0])
                vec_lit = params[17]
                self.state.document_chunks[cid] = {
                    "chunk_id": cid,
                    "document_id": params[1],
                    "collection_name": params[2],
                    "chunk_index": params[3],
                    "total_chunks": params[4],
                    "text": params[5],
                    "text_sha256": params[6],
                    "page_number": params[7],
                    "estimated_tokens": params[8],
                    "category": params[9],
                    "file_type": params[10],
                    "filename": params[11],
                    "source_type": params[12],
                    "owner_user_id": params[13],
                    "session_id": params[14],
                    "visibility": params[15],
                    "metadata_json": json.loads(params[16]),
                    "embedding": _parse_vector_lit(vec_lit),
                    "embedding_dimension": params[19],
                }
            elif len(params) == 18:
                cid = str(params[0])
                vec_lit = params[17]
                self.state.document_chunks[cid] = {
                    "chunk_id": cid,
                    "document_id": params[1],
                    "collection_name": params[2],
                    "chunk_index": params[3],
                    "total_chunks": params[4],
                    "text": params[5],
                    "text_sha256": params[6],
                    "page_number": params[7],
                    "estimated_tokens": params[8],
                    "category": params[9],
                    "file_type": params[10],
                    "filename": params[11],
                    "source_type": params[12],
                    "owner_user_id": params[13],
                    "session_id": params[14],
                    "visibility": params[15],
                    "metadata_json": json.loads(params[16]),
                    "embedding": _parse_vector_lit(vec_lit) if vec_lit is not None else None,
                    "embedding_dimension": 384,
                }
            else:
                cid = str(params[0])
                self.state.document_chunks[cid] = {
                    "chunk_id": cid,
                    "document_id": params[1],
                    "collection_name": params[2],
                    "chunk_index": params[3],
                    "total_chunks": params[4],
                    "text": params[5],
                    "text_sha256": params[6],
                    "page_number": params[7],
                    "estimated_tokens": params[8],
                    "category": params[9],
                    "file_type": params[10],
                    "filename": params[11],
                    "source_type": params[12],
                    "owner_user_id": params[13],
                    "session_id": params[14],
                    "visibility": params[15],
                    "metadata_json": json.loads(params[16]),
                    "embedding": None,
                    "embedding_dimension": 384,
                }
            return _FakeResultCursor(rowcount=1)

        if "DELETE FROM rag.document_chunks WHERE collection_name = %s AND document_id = %s" in norm:
            col, doc_id = params[0], params[1]
            rem = [k for k, v in self.state.document_chunks.items() if v["collection_name"] == col and v["document_id"] == doc_id]
            for k in rem:
                del self.state.document_chunks[k]
            return _FakeResultCursor(rowcount=len(rem))

        if "DELETE FROM rag.document_chunks WHERE document_id = %s" in norm:
            doc_id = params[0]
            rem = [k for k, v in self.state.document_chunks.items() if v["document_id"] == doc_id]
            for k in rem:
                del self.state.document_chunks[k]
            return _FakeResultCursor(rowcount=len(rem))

        if "SELECT COUNT(*) AS cnt FROM rag.document_chunks WHERE collection_name = %s AND embedding IS NOT NULL" in norm:
            col = params[0]
            cnt = sum(1 for v in self.state.document_chunks.values() if v["collection_name"] == col and v["embedding"] is not None)
            return _FakeResultCursor([{"cnt": cnt}])

        if "SELECT DISTINCT document_id FROM rag.document_chunks" in norm:
            col = params[0]
            docs = sorted({v["document_id"] for v in self.state.document_chunks.values() if v["collection_name"] == col and v["embedding"] is not None})
            return _FakeResultCursor([{"document_id": d} for d in docs])

        if "FROM rag.document_chunks WHERE collection_name = %s AND embedding IS NOT NULL" in norm:
            qvec = _parse_vector_lit(params[0])
            col = params[1]
            top_k = int(params[-1])
            mid_params = list(params[2:-2])
            rows_scored = []
            for v in self.state.document_chunks.values():
                if v["collection_name"] != col or v["embedding"] is None:
                    continue
                if "owner_user_id = %s" in norm and v.get("owner_user_id") != mid_params[0]:
                    continue
                if "source_type = %s" in norm and len(mid_params) > 1 and v.get("source_type") != mid_params[1]:
                    continue
                if "document_id IN" in norm and mid_params[2:] and v["document_id"] not in set(mid_params[2:]):
                    continue
                dist = _cosine_distance(qvec, v["embedding"])
                rows_scored.append({**v, "distance": dist})
            rows_scored.sort(key=lambda x: (x["distance"], x["chunk_id"]))
            return _FakeResultCursor(rows_scored[:top_k])

        if "SELECT chunk_id, document_id, text_sha256, embedding_dimension, owner_user_id FROM rag.document_chunks;" == norm:
            return _FakeResultCursor(list(self.state.document_chunks.values()))

        # ---- rag.orphan_legacy_vectors ----
        if norm.startswith("INSERT INTO rag.orphan_legacy_vectors"):
            cid = str(params[0])
            self.state.orphan_vectors[cid] = {
                "chunk_id": cid,
                "source_collection": params[1],
                "document_id": params[2],
                "text": params[6],
                "text_sha256": params[7],
                "embedding_dimension": 384,
            }
            return _FakeResultCursor(rowcount=1)
        if "SELECT chunk_id, text_sha256, embedding_dimension FROM rag.orphan_legacy_vectors;" == norm:
            return _FakeResultCursor(list(self.state.orphan_vectors.values()))

        # ---- rag.kb_records / kb_chunks / manifests ----
        if norm.startswith("INSERT INTO rag.kb_records"):
            rid = str(params[0])
            self.state.kb_records[rid] = {"record_id": rid, "collection_name": params[1], "product_key": params[3]}
            return _FakeResultCursor(rowcount=1)
        if norm.startswith("INSERT INTO rag.kb_chunks"):
            cid = str(params[0])
            self.state.kb_chunks[cid] = {
                "chunk_id": cid,
                "record_id": params[1],
                "collection_name": params[2],
                "chunk_index": params[3],
                "product_key": params[6],
                "text": params[21],
                "text_sha256": params[22],
                "metadata_json": json.loads(params[23]),
                "embedding": _parse_vector_lit(params[24]),
                "embedding_dimension": params[26],
            }
            return _FakeResultCursor(rowcount=1)
        if norm.startswith("INSERT INTO rag.kb_collection_manifests"):
            col = str(params[0])
            self.state.kb_manifests[col] = json.loads(params[10])
            return _FakeResultCursor(rowcount=1)
        if "SELECT COUNT(*) AS cnt FROM rag.kb_chunks WHERE collection_name = %s" in norm:
            col = params[0]
            cnt = sum(1 for v in self.state.kb_chunks.values() if v["collection_name"] == col)
            return _FakeResultCursor([{"cnt": cnt}])
        if "FROM rag.kb_chunks WHERE collection_name = %s AND" in norm and "embedding <=>" in norm:
            qvec = _parse_vector_lit(params[0])
            col = params[1]
            top_k = int(params[-1])
            where_part = norm.split("WHERE collection_name = %s AND (", 1)[1].rsplit(") ORDER BY", 1)[0]
            mid_params = list(params[2:-2])
            matched = []
            for v in self.state.kb_chunks.values():
                if v["collection_name"] != col:
                    continue
                if "product_key = %s" in where_part and "record_id IN" not in where_part:
                    if v["product_key"] != mid_params[0]:
                        continue
                elif "record_id IN" in where_part and "product_key = %s" not in where_part:
                    if v["record_id"] not in set(mid_params):
                        continue
                elif "product_key = %s" in where_part and "record_id IN" in where_part:
                    if v["product_key"] != mid_params[0] or v["record_id"] not in set(mid_params[1:]):
                        continue
                dist = _cosine_distance(qvec, v["embedding"])
                matched.append({**v, "distance": dist})
            matched.sort(key=lambda x: (x["distance"], x["chunk_id"]))
            return _FakeResultCursor(matched[:top_k])
        if "SELECT chunk_id, record_id, product_key, text_sha256, embedding_dimension FROM rag.kb_chunks;" == norm:
            return _FakeResultCursor(list(self.state.kb_chunks.values()))

        # ---- migration_checkpoints ----
        if norm.startswith("SELECT source_collection, batch_index FROM rag.migration_checkpoints"):
            rid = params[0]
            rows = [v for v in self.state.checkpoints.values() if v["migration_run_id"] == rid and v["status"] == "completed"]
            return _FakeResultCursor(rows)
        if norm.startswith("INSERT INTO rag.migration_checkpoints"):
            run_id, src_col, b_idx = params[0], str(params[1]), int(params[2])
            if src_col == "uptoskills_kb_v0_4" and self.state.fail_on_kb_batch == b_idx:
                raise RuntimeError(f"Simulated transient DB failure at KB batch {b_idx}")
            self.state.checkpoints[(run_id, src_col, b_idx)] = {
                "migration_run_id": run_id,
                "source_collection": src_col,
                "batch_index": b_idx,
                "status": "completed",
            }
            return _FakeResultCursor(rowcount=1)

        # ---- web_cache_entries ----
        if norm.startswith("INSERT INTO rag.web_cache_entries"):
            url = str(params[0])
            if "ON CONFLICT (canonical_url) DO NOTHING" in norm and url in self.state.web_cache:
                return _FakeResultCursor(rowcount=0)
            self.state.web_cache[url] = {
                "canonical_url": url,
                "hostname": params[1],
                "page_title": params[2],
                "extracted_text": params[3],
                "chunks_json": json.loads(params[4]) if isinstance(params[4], str) else params[4],
                "content_sha256": params[5],
                "published_at": params[6],
                "etag": params[7],
                "last_modified": params[8],
                "fetched_at": params[9],
                "expires_at": params[10],
                "http_status": params[11],
                "validation_status": "valid",
                "ttl_category": params[12],
                "source_metadata_json": json.loads(params[13]) if isinstance(params[13], str) else params[13],
            }
            return _FakeResultCursor(rowcount=1)
        if "SELECT * FROM rag.web_cache_entries WHERE canonical_url = %s" in norm:
            r = self.state.web_cache.get(str(params[0]))
            return _FakeResultCursor([r] if r else [])

        raise NotImplementedError(f"FakePg unhandled SQL: {norm}")


def _unit_vec(seed: int, dim: int = 384) -> List[float]:
    v = [0.0] * dim
    v[seed % dim] = 0.8
    v[(seed * 7 + 3) % dim] = 0.6
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v]


def _make_doc(doc_id: str, owner: Optional[str] = None, sha: str = "a" * 64) -> DocumentMetadata:
    return DocumentMetadata(
        document_id=doc_id,
        original_filename=f"{doc_id}.pdf",
        safe_filename=f"{doc_id}.pdf",
        category="documents",
        file_type=".pdf",
        mime_type="application/pdf",
        file_size_bytes=2048,
        sha256_hash=sha,
        storage_path=f"documents/{doc_id}.pdf",
        upload_timestamp="2026-12-10T00:00:00+00:00",
        status="stored",
        owner_user_id=owner,
        session_id="sess_1" if owner else None,
        visibility="private",
    )


# ---------------------------------------------------------------------------
# A. Configuration, TLS, Error Semantics & Cutover Boundary Tests
# ---------------------------------------------------------------------------


def test_postgres_tls_and_secret_redaction(monkeypatch):
    monkeypatch.setenv("RAG_ENV", "production")
    sslmode, _ = resolve_tls_settings(host="db.example.com", dsn="")
    assert sslmode == "verify-full"

    with pytest.raises(DatabaseConfigurationError):
        resolve_tls_settings(host="db.example.com", dsn="", explicit_sslmode="disable")

    cfg = PostgresConfig(
        dsn="postgresql://user:super_secret_pass@db.example.com:5432/appdb",
        password="super_secret_pass",
        sslmode="verify-full",
    )
    assert "super_secret_pass" not in repr(cfg)
    assert "super_secret_pass" not in json.dumps(cfg.sanitized_summary())


def test_cutover_fails_closed_when_postgres_selected_and_unavailable(monkeypatch):
    monkeypatch.setenv("RAG_STORAGE_BACKEND", "postgres_pgvector")
    for var_name in (
        "RAG_APP_DATABASE_URL",
        "RAG_ADMIN_DATABASE_URL",
        "RAG_MIGRATION_DATABASE_URL",
        "RAG_TEST_POSTGRES_URL",
        "RAG_DATABASE_URL",
        "DATABASE_URL",
        "POSTGRES_URL",
        "RAG_PGHOST",
        "PGHOST",
    ):
        monkeypatch.delenv(var_name, raising=False)

    assert resolve_storage_backend() == "postgres_pgvector"
    # Never silently falls back to SQLite or ChromaDB
    meta = MetadataManager()
    assert isinstance(meta, PostgresMetadataManager)
    with pytest.raises(DatabaseConfigurationError):
        meta.get_by_id("doc_any")

    kb_ret = PlatformKBRetriever()
    with pytest.raises(PlatformKBRetrievalError):
        kb_ret.retrieve(query_text="arena rewards", query_embedding=_unit_vec(1))

    auth = TestingAuthProvider().authenticate(user_id="user_1")
    up_ret = UploadedDocumentRetriever()
    with pytest.raises(UploadedRetrievalError):
        up_ret.retrieve(query_embedding=_unit_vec(1), auth_context=auth)


def test_default_backend_remains_chroma_sqlite_before_acceptance(monkeypatch):
    monkeypatch.delenv("RAG_STORAGE_BACKEND", raising=False)
    assert resolve_storage_backend() == "chroma_sqlite"
    assert _cfg.LIVE_WEB_ENABLED is False


# ---------------------------------------------------------------------------
# B. Metadata Repository & Rollback Tests
# ---------------------------------------------------------------------------


def test_postgres_metadata_claim_auth_and_transaction_rollback():
    state = _InMemoryPgState()
    db = PostgresConnectionManager(connection_factory=lambda: _FakePgConnection(state))
    mgr = PostgresMetadataManager(db=db)

    d1 = _make_doc("doc_u1", owner="user_a", sha="hash_1")
    claimed1, is_new1 = mgr.claim_document_atomic(d1)
    assert is_new1 is True
    assert claimed1.document_id == "doc_u1"

    # Same owner + same hash returns existing without duplicate insert
    d1_dup = _make_doc("doc_u1_dup", owner="user_a", sha="hash_1")
    claimed2, is_new2 = mgr.claim_document_atomic(d1_dup)
    assert is_new2 is False
    assert claimed2.document_id == "doc_u1"

    # Different owner + same hash allowed cleanly
    d_b = _make_doc("doc_u2", owner="user_b", sha="hash_1")
    claimed3, is_new3 = mgr.claim_document_atomic(d_b)
    assert is_new3 is True

    # Ownership check blocks cross-user access
    allowed_a, denied_a = mgr.authorize_document_ids("user_a", ["doc_u1", "doc_u2"])
    assert allowed_a == ["doc_u1"]
    assert denied_a == ["doc_u2"]

    # Explicit transaction error raises DatabaseQueryError (never returns empty)
    bad_db = PostgresConnectionManager(connection_factory=lambda: (_ for _ in ()).throw(ConnectionRefusedError("down")))
    bad_mgr = PostgresMetadataManager(db=bad_db)
    with pytest.raises(DatabaseUnavailableError):
        bad_mgr.list_authorized_document_ids("user_a")


# ---------------------------------------------------------------------------
# C. pgvector Filter Compiler, Distance & Search Parity Tests
# ---------------------------------------------------------------------------


def test_pgvector_filter_compiler_and_dimension_validation():
    with pytest.raises(ValueError):
        validate_embedding_vector([0.1, 0.2], expected_dim=384)
    with pytest.raises(ValueError):
        validate_embedding_vector([float("nan")] * 384, expected_dim=384)
    lit = format_pgvector_literal(_unit_vec(1))
    assert lit.startswith("[") and lit.endswith("]")

    sql, params = compile_where_clause(
        {
            "$and": [
                {"owner_user_id": {"$eq": "user_a"}},
                {"source_type": "uploaded_document"},
                {"document_id": {"$in": ["d1", "d2"]}},
                {"custom_tag": {"$ne": "blocked"}},
            ]
        },
        typed_columns={
            "owner_user_id": "owner_user_id",
            "source_type": "source_type",
            "document_id": "document_id",
        },
    )
    assert "owner_user_id = %s" in sql
    assert "document_id IN (%s, %s)" in sql
    assert "metadata_json ->> %s" in sql
    assert "user_a" in params and "d1" in params and "d2" in params

    # SQL injection attempt on metadata key blocked
    with pytest.raises(ValueError):
        compile_where_clause({"bad'; DROP TABLE rag.documents;--": "x"}, typed_columns={})


def test_pgvector_store_upsert_search_isolation_and_delete():
    state = _InMemoryPgState()
    db = PostgresConnectionManager(connection_factory=lambda: _FakePgConnection(state))
    store = PgVectorStoreManager(db=db, collection_name="uptoskills_rag")

    q_vec = _unit_vec(5)
    other_vec = _unit_vec(40)
    store.add_chunks(
        "doc_a",
        [{"chunk_index": 0, "text": "InternOps leave request form proof", "owner_user_id": "user_a"}],
        embeddings=[q_vec],
        owner_user_id="user_a",
        source_type="uploaded_document",
    )
    store.add_chunks(
        "doc_b",
        [{"chunk_index": 0, "text": "Confidential salary expectations", "owner_user_id": "user_b"}],
        embeddings=[q_vec],
        owner_user_id="user_b",
        source_type="uploaded_document",
    )
    assert store.count_vectors() == 2

    hits_a = store.similarity_search(
        q_vec,
        top_k=5,
        where={"$and": [{"owner_user_id": {"$eq": "user_a"}}, {"source_type": {"$eq": "uploaded_document"}}, {"document_id": {"$in": ["doc_a"]}}]},
    )
    assert len(hits_a) == 1
    assert hits_a[0]["document_id"] == "doc_a"
    assert hits_a[0]["similarity"] == pytest.approx(1.0, abs=1e-4)

    # Distance check with less similar vector
    hits_far = store.similarity_search(other_vec, top_k=5, where={"owner_user_id": "user_a"})
    assert len(hits_far) == 1
    assert hits_far[0]["similarity"] < 0.2

    assert store.delete_document("doc_a") == 1
    assert store.count_vectors() == 1


# ---------------------------------------------------------------------------
# D. Real Step A/B/C Storage Migration + Offline Import/Resume/Verify
# ---------------------------------------------------------------------------


def _deterministic_384d_embed(texts: List[str]) -> List[List[float]]:
    """Deterministic SHA-256 384-d unit vectors for offline CI/test KB seeding."""
    vectors: List[List[float]] = []
    for text in texts:
        vec = [0.0] * _cfg.EMBEDDING_DIMENSION
        digest = hashlib.sha256(str(text).encode("utf-8")).digest()
        for i in range(0, len(digest), 2):
            idx = ((digest[i] << 8) | digest[i + 1]) % _cfg.EMBEDDING_DIMENSION
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


def _snapshot_sqlite_tables(db_path: Path, tables: Tuple[str, ...]) -> Dict[str, List[Tuple[Any, ...]]]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        present = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
        }
        snapshot: Dict[str, List[Tuple[Any, ...]]] = {}
        for tbl in tables:
            if tbl in present:
                snapshot[tbl] = sorted(
                    tuple(row) for row in conn.execute(f'SELECT * FROM "{tbl}";').fetchall()
                )
        return snapshot
    finally:
        conn.close()


def _snapshot_chroma_collection(chroma_dir: Path, collection_name: str) -> Dict[str, Any]:
    """
    Deterministically snapshots a ChromaDB collection (collection metadata, IDs,
    documents, metadata dicts, and embeddings converted safely from NumPy arrays).
    """
    client = get_persistent_chroma_client(chroma_dir)
    col = client.get_collection(collection_name)
    got = col.get(include=["documents", "metadatas", "embeddings"])
    ids = list(got.get("ids") or [])
    raw_docs = got.get("documents")
    docs = list(raw_docs) if raw_docs is not None else []
    raw_metas = got.get("metadatas")
    metas = list(raw_metas) if raw_metas is not None else []
    raw_embs = got.get("embeddings")
    embs_list = (
        raw_embs.tolist()
        if raw_embs is not None and hasattr(raw_embs, "tolist")
        else ([] if raw_embs is None else list(raw_embs))
    )

    records: List[Tuple[str, Any, str, Tuple[float, ...]]] = []
    for idx, cid in enumerate(ids):
        doc = docs[idx] if idx < len(docs) else None
        meta = metas[idx] if idx < len(metas) else {}
        emb = embs_list[idx] if idx < len(embs_list) else []
        if hasattr(emb, "tolist"):
            emb = emb.tolist()
        emb_tuple = tuple(float(x) for x in ([] if emb is None else emb))
        meta_canon = json.dumps(meta or {}, sort_keys=True, ensure_ascii=False)
        records.append((str(cid), doc, meta_canon, emb_tuple))

    records.sort(key=lambda item: item[0])
    return {
        "count": int(col.count()),
        "collection_metadata": json.dumps(col.metadata or {}, sort_keys=True, ensure_ascii=False),
        "records": records,
    }


def _seed_isolated_migration_sources(source_root: Path) -> Dict[str, Path]:
    """
    Creates an isolated, CI-deterministic ChromaDB + SQLite fixture matching the
    legacy migration baseline: 68 KB records / 426 KB chunks + 1 uploaded document
    with 12 linked chunks + 24 legacy orphan vectors (36 total RAG vectors).
    """
    chroma_dir = source_root / "chroma"
    metadata_db_path = source_root / "metadata.db"
    web_cache_db_path = source_root / "web_cache.db"

    kb_mgr = KnowledgeBaseManager(
        source_path=_cfg.KB_SOURCE_PATH,
        persist_dir=chroma_dir,
        collection_name=_cfg.KB_COLLECTION_NAME,
        kb_version=_cfg.KB_VERSION,
        embed_function=_deterministic_384d_embed,
        storage_backend="chroma_sqlite",
    )
    kb_report = kb_mgr.build_knowledge_base(rebuild=True)
    assert kb_report.success is True, f"Isolated KB seed failed: {kb_report.errors}"
    assert kb_report.records_indexed == 68 and kb_report.chunks_indexed == 426

    doc_id = "doc_fixture_legacy_01"
    meta_mgr = MetadataManager(db_path=metadata_db_path, storage_backend="chroma_sqlite")
    assert meta_mgr.save(_make_doc(doc_id, owner=None, sha="b" * 64)) is True

    linked_chunks: List[Dict[str, Any]] = []
    full_parts: List[str] = []
    for idx in range(12):
        text = f"Fixture uploaded document section {idx}: UpToSkills project rubric and milestone checklist."
        full_parts.append(text)
        linked_chunks.append(
            {
                "chunk_id": VectorStoreManager.generate_chunk_id(doc_id, idx),
                "document_id": doc_id,
                "chunk_index": idx,
                "total_chunks": 12,
                "text": text,
                "page_number": (idx // 4) + 1,
                "estimated_tokens": len(text.split()),
                "category": "documents",
                "file_type": ".pdf",
                "filename": f"{doc_id}.pdf",
                "source_type": "uploaded_document",
                "visibility": "private",
            }
        )
    raw_text = "\n".join(full_parts)
    assert (
        meta_mgr.save_extraction(
            doc_id,
            {
                "file_type": ".pdf",
                "raw_text": raw_text,
                "char_count": len(raw_text),
                "word_count": len(raw_text.split()),
                "total_pages": 3,
            },
            extraction_status="success",
        )
        is True
    )
    assert meta_mgr.save_chunks(doc_id, linked_chunks) is True

    chroma_client = get_persistent_chroma_client(chroma_dir)
    rag_col = chroma_client.get_or_create_collection(
        name=_cfg.CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    linked_ids = [c["chunk_id"] for c in linked_chunks]
    linked_docs = [c["text"] for c in linked_chunks]
    linked_metas = [
        {
            "document_id": doc_id,
            "chunk_id": c["chunk_id"],
            "chunk_index": c["chunk_index"],
            "total_chunks": c["total_chunks"],
            "filename": c["filename"],
            "file_type": c["file_type"],
            "category": c["category"],
            "page_number": c["page_number"],
            "estimated_tokens": c["estimated_tokens"],
            "source_type": c["source_type"],
            "visibility": c["visibility"],
        }
        for c in linked_chunks
    ]
    rag_col.upsert(
        ids=linked_ids,
        documents=linked_docs,
        metadatas=linked_metas,
        embeddings=[_unit_vec(i + 1) for i in range(12)],
    )

    # 24 orphan vectors: 12 referencing an absent document_id + 12 missing document_id
    orphan_ids: List[str] = []
    orphan_docs: List[str] = []
    orphan_metas: List[Dict[str, Any]] = []
    orphan_embs: List[List[float]] = []
    for i in range(24):
        orphan_ids.append(f"legacy_orphan_vec_{i:02d}")
        orphan_docs.append(f"Legacy unlinked upload fragment {i} awaiting quarantine.")
        meta_entry: Dict[str, Any] = {
            "chunk_index": i,
            "category": "documents",
            "file_type": ".pdf",
            "filename": f"legacy_orphan_{i:02d}.pdf",
            "source_type": "uploaded_document",
        }
        if i < 12:
            meta_entry["document_id"] = "doc_missing_legacy_99"
        orphan_metas.append(meta_entry)
        orphan_embs.append(_unit_vec(100 + i))

    rag_col.upsert(
        ids=orphan_ids,
        documents=orphan_docs,
        metadatas=orphan_metas,
        embeddings=orphan_embs,
    )
    assert rag_col.count() == 36

    WebCacheManager(db_path=web_cache_db_path)

    # Flush SQLite WAL frames cleanly before read-only backup/export verification.
    for db_p in (metadata_db_path, web_cache_db_path):
        with sqlite3.connect(str(db_p)) as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")

    return {
        "chroma_dir": chroma_dir,
        "metadata_db_path": metadata_db_path,
        "web_cache_db_path": web_cache_db_path,
        "kb_source_path": _cfg.KB_SOURCE_PATH,
    }


def test_real_live_backup_export_and_dry_run_without_mutating_sources(tmp_path: Path):
    """
    Executes real read-only Step A/B/C backup, export, non-mutation checks, and
    dry-run validation against an isolated ChromaDB + SQLite source fixture in tmp_path,
    followed by simulated Step D/E checkpoint-resumption and parity verification.
    """
    sources = _seed_isolated_migration_sources(tmp_path / "sources")
    kb_source_sha_before = hashlib.sha256(sources["kb_source_path"].read_bytes()).hexdigest()
    meta_before = _snapshot_sqlite_tables(
        sources["metadata_db_path"],
        ("document_metadata", "document_extraction", "document_chunks", "schema_migrations"),
    )
    web_before = _snapshot_sqlite_tables(sources["web_cache_db_path"], ("web_cache_entries",))
    kb_chroma_before = _snapshot_chroma_collection(sources["chroma_dir"], _cfg.KB_COLLECTION_NAME)
    rag_chroma_before = _snapshot_chroma_collection(sources["chroma_dir"], _cfg.CHROMA_COLLECTION_NAME)
    assert kb_chroma_before["count"] == 426 and len(kb_chroma_before["records"]) == 426
    assert rag_chroma_before["count"] == 36 and len(rag_chroma_before["records"]) == 36
    assert all(len(rec[3]) == _cfg.EMBEDDING_DIMENSION for rec in kb_chroma_before["records"])
    assert all(len(rec[3]) == _cfg.EMBEDDING_DIMENSION for rec in rag_chroma_before["records"])

    backup_manifest = create_backup(
        tmp_path / "backups",
        chroma_dir=sources["chroma_dir"],
        metadata_db_path=sources["metadata_db_path"],
        web_cache_db_path=sources["web_cache_db_path"],
        kb_source_path=sources["kb_source_path"],
        timestamp_tag="audit_snapshot",
    )
    assert Path(backup_manifest["manifest_path"]).is_file()
    with pytest.raises(FileExistsError):
        create_backup(
            tmp_path / "backups",
            chroma_dir=sources["chroma_dir"],
            metadata_db_path=sources["metadata_db_path"],
            web_cache_db_path=sources["web_cache_db_path"],
            kb_source_path=sources["kb_source_path"],
            timestamp_tag="audit_snapshot",
        )

    export_file = tmp_path / "export_bundle.json"
    bundle = export_sources(
        chroma_dir=sources["chroma_dir"],
        metadata_db_path=sources["metadata_db_path"],
        web_cache_db_path=sources["web_cache_db_path"],
        export_out_path=export_file,
    )
    assert export_file.is_file()

    # Confirm Step A/B left all source stores completely unmutated
    assert hashlib.sha256(sources["kb_source_path"].read_bytes()).hexdigest() == kb_source_sha_before
    assert (
        _snapshot_sqlite_tables(
            sources["metadata_db_path"],
            ("document_metadata", "document_extraction", "document_chunks", "schema_migrations"),
        )
        == meta_before
    )
    assert _snapshot_sqlite_tables(sources["web_cache_db_path"], ("web_cache_entries",)) == web_before
    kb_chroma_after = _snapshot_chroma_collection(sources["chroma_dir"], _cfg.KB_COLLECTION_NAME)
    rag_chroma_after = _snapshot_chroma_collection(sources["chroma_dir"], _cfg.CHROMA_COLLECTION_NAME)
    assert kb_chroma_after == kb_chroma_before
    assert rag_chroma_after == rag_chroma_before

    dry = dry_run_validate(bundle)
    assert dry["valid"] is True, f"Dry-run failed on source fixture: {dry['issues']}"
    assert dry["kb_validation"]["count"] == 426
    assert dry["kb_validation"]["missing_embeddings"] == 0
    assert dry["kb_validation"]["bad_dimensions"] == 0
    assert dry["rag_validation"]["count"] == 36
    assert dry["expected_target_rows"]["rag.kb_records"] == 68
    assert dry["expected_target_rows"]["rag.kb_chunks"] == 426
    assert dry["expected_target_rows"]["rag.documents"] == 1
    assert dry["expected_target_rows"]["rag.orphan_legacy_vectors"] == 24
    assert dry["expected_target_rows"]["rag.document_chunks"] == 12

    # Offline simulated Step D + partial-failure checkpoint resume + Step E verify
    state = _InMemoryPgState()
    state.fail_on_kb_batch = 1
    db = PostgresConnectionManager(connection_factory=lambda: _FakePgConnection(state))

    with pytest.raises(DatabaseQueryError):
        import_to_postgres(bundle, db, batch_size=200, migration_run_id="run_test_1")
    # Batch 0 checkpointed before batch 1 failed
    assert ("run_test_1", "uptoskills_kb_v0_4", 0) in state.checkpoints

    state.fail_on_kb_batch = None
    resumed = import_to_postgres(bundle, db, batch_size=200, migration_run_id="run_test_1", resume=True)
    assert resumed["status"] == "completed"

    # Re-running import must stay idempotent without duplicating rows
    import_to_postgres(bundle, db, batch_size=200, migration_run_id="run_test_2")
    verified = verify_integrity(bundle, db)
    assert verified["verified"] is True, f"Verify discrepancies: {verified['discrepancies']}"
    assert verified["target_counts"]["rag.kb_chunks"] == 426
    assert verified["target_counts"]["rag.orphan_legacy_vectors"] == 24
    assert verified["target_counts"]["rag.document_chunks"] == 12


# ---------------------------------------------------------------------------
# E. End-to-End RAG + InternOps Fail-Closed + W1 Evidence Fusion on pgvector
# ---------------------------------------------------------------------------


def test_pgvector_end_to_end_rag_internops_and_w1_fusion(monkeypatch):
    monkeypatch.setenv("RAG_ENABLE_LIVE_WEB", "false")
    state = _InMemoryPgState()
    db = PostgresConnectionManager(connection_factory=lambda: _FakePgConnection(state))
    kb_store = PgVectorPlatformKBStore(db=db, collection_name="uptoskills_kb_v0_4")
    doc_store = PgVectorStoreManager(db=db, collection_name="uptoskills_rag")
    meta_mgr = PostgresMetadataManager(db=db)

    arena_vec = _unit_vec(11)
    intern_vec = _unit_vec(22)
    kb_store.upsert_kb_dataset(
        records=[
            {
                "record_id": "UPT-ARENA-001",
                "product_id": "UPT-STUDENT-APP",
                "product_key": "student_app",
                "product_name": "UpToSkills Student Application",
                "record_title": "Arena Rewards",
                "source_url": "https://uptoskills.com/arena",
                "status": "documented_ui",
                "verification_level": "documented_ui",
                "route_only": False,
                "interactions_pending": False,
                "chunk_count": 1,
            },
            {
                "record_id": "INTERNOPS-TASKS-001",
                "product_id": "INTERNOPS-PORTAL",
                "product_key": "internops",
                "product_name": "InternOps Portal",
                "record_title": "InternOps Tasks",
                "source_url": "https://internops.uptoskills.com/tasks",
                "status": "documented_ui",
                "verification_level": "documented_ui",
                "route_only": False,
                "interactions_pending": False,
                "chunk_count": 1,
            },
        ],
        chunks=[
            {
                "chunk_id": "UPT-ARENA-001::observations::0",
                "text": "Arena participants earn XP and leaderboard points on the Student App.",
                "embedding": arena_vec,
                "metadata": {
                    "record_id": "UPT-ARENA-001",
                    "product_id": "UPT-STUDENT-APP",
                    "product_key": "student_app",
                    "product_name": "UpToSkills Student Application",
                    "record_title": "Arena Rewards",
                    "source_url": "https://uptoskills.com/arena",
                    "section": "observations",
                    "section_type": "observations",
                    "route_only": False,
                    "interactions_pending": False,
                    "verification_level": "documented_ui",
                },
            },
            {
                "chunk_id": "INTERNOPS-TASKS-001::observations::0",
                "text": "InternOps tasks require submitting a GitHub repository proof URL.",
                "embedding": intern_vec,
                "metadata": {
                    "record_id": "INTERNOPS-TASKS-001",
                    "product_id": "INTERNOPS-PORTAL",
                    "product_key": "internops",
                    "product_name": "InternOps Portal",
                    "record_title": "InternOps Tasks",
                    "source_url": "https://internops.uptoskills.com/tasks",
                    "section": "observations",
                    "section_type": "observations",
                    "route_only": False,
                    "interactions_pending": False,
                    "verification_level": "documented_ui",
                },
            },
        ],
    )

    class _StubQueryEmbedder:
        model_name = "all-MiniLM-L6-v2"
        dimension = 384

        def embed_query(self, text: str) -> List[float]:
            if "internops" in text.lower() or "proof" in text.lower():
                return intern_vec
            return arena_vec

        def embed_query_with_metrics(self, text: str) -> Tuple[List[float], float]:
            return self.embed_query(text), 0.1

    engine = SemanticRetrievalEngine(
        embedding_service=_StubQueryEmbedder(),  # type: ignore[arg-type]
        metadata_manager=meta_mgr,  # type: ignore[arg-type]
        uploaded_retriever=UploadedDocumentRetriever(metadata_manager=meta_mgr, pg_store=doc_store),  # type: ignore[arg-type]
        platform_retriever=PlatformKBRetriever(pg_kb_store=kb_store),
    )

    # 1. Public KB retrieval + W1 web evidence fusion
    pub_res = engine.retrieve("What rewards do Arena participants earn?", requested_scope="platform_knowledge_base")
    assert pub_res.retrieval_success is True
    assert pub_res.platform_results[0].record_id == "UPT-ARENA-001"

    fused = merge_web_evidence_into_retrieval_result(
        pub_res,
        [
            LiveWebChunkEvidence(
                chunk_id="web_arena_0",
                content="Monthly leaderboard winners receive bonus certificate badges.",
                source_url="https://uptoskills.com/arena",
                source_title="UpToSkills Arena",
                hostname="uptoskills.com",
                retrieved_at="2026-12-10T00:00:00Z",
                freshness_status="live",
                content_hash="abc123",
                similarity=0.88,
                distance=0.12,
                rank=1,
            )
        ],
    )
    assert len(fused.live_web_results) == 1
    assert len(fused.hybrid_merge_index) >= 2

    # 2. InternOps access blocked cleanly without TrustedAuthContext (fail-closed)
    orch = RAGPipelineOrchestrator(retrieval_engine=engine)
    unauth_ans = orch.run("How do I submit InternOps task proof?", auth_context=None)
    assert unauth_ans.grounded is False
    assert all("INTERNOPS-TASKS-001" != c.record_id for c in unauth_ans.citations)

    # 3. TrustedAuthContext unlocks authorized InternOps grounding cleanly with mocked LLM
    class _StubRouter:
        def generate(self, req):
            from backend.llm.models import LLMProviderResponse, LLMRouterResult, RoutingMetadata

            payload = {
                "answer": "Submit a GitHub repository proof URL under InternOps Tasks [C1].",
                "cited_ids": ["C1"],
                "limitations": [],
                "unverified_aspects": [],
            }
            text = json.dumps(payload)
            return LLMRouterResult(
                success=True,
                content=text,
                parsed_json=payload,
                response=LLMProviderResponse(
                    provider="mock",
                    model="mock-model",
                    content=text,
                    parsed_json=payload,
                ),
                routing=RoutingMetadata(
                    selected_provider="mock",
                    selected_model="mock-model",
                    fallback_count=0,
                    success=True,
                    attempts=[],
                ),
            )

    auth_ctx = TestingAuthProvider().authenticate(user_id="intern_user_1", roles=("intern",))
    orch_auth = RAGPipelineOrchestrator(retrieval_engine=engine, llm_router=_StubRouter())  # type: ignore[arg-type]
    auth_ans = orch_auth.run("How do I submit InternOps task proof?", auth_context=auth_ctx)
    assert auth_ans.grounded is True
    assert auth_ans.citations and auth_ans.citations[0].record_id == "INTERNOPS-TASKS-001"


def test_chromadb_vs_pgvector_retrieval_parity(tmp_path: Path):
    """Verifies identical Top-K ordering and cosine similarity between ChromaDB and pgvector."""
    import chromadb
    from chromadb.config import Settings

    v1 = _unit_vec(3)
    v2 = _unit_vec(19)
    col_name = "parity_kb_test"
    client = chromadb.PersistentClient(
        path=str(tmp_path / "chroma_parity"),
        settings=Settings(anonymized_telemetry=False, allow_reset=True),
    )
    col = client.get_or_create_collection(name=col_name, metadata={"hnsw:space": "cosine"})
    docs = [
        "Arena monthly winners earn platform XP badges and leaderboard ranks.",
        "Submit InternOps daily task proof URL in the Tasks section.",
    ]
    metas = [
        {
            "record_id": "UPT-ARENA-001",
            "product_id": "UPT-STUDENT-APP",
            "product_key": "student_app",
            "product_name": "UpToSkills Student Application",
            "record_title": "Arena Rewards",
            "source_url": "https://uptoskills.com/arena",
            "section": "observations",
            "section_type": "observations",
            "route_only": False,
            "interactions_pending": False,
            "verification_level": "documented_ui",
        },
        {
            "record_id": "INTERNOPS-TASKS-001",
            "product_id": "INTERNOPS-PORTAL",
            "product_key": "internops",
            "product_name": "InternOps Portal",
            "record_title": "InternOps Tasks",
            "source_url": "https://internops.uptoskills.com/tasks",
            "section": "observations",
            "section_type": "observations",
            "route_only": False,
            "interactions_pending": False,
            "verification_level": "documented_ui",
        },
    ]
    cids = ["UPT-ARENA-001::observations::0", "INTERNOPS-TASKS-001::observations::0"]
    col.upsert(ids=cids, documents=docs, metadatas=metas, embeddings=[v1, v2])

    state = _InMemoryPgState()
    db = PostgresConnectionManager(connection_factory=lambda: _FakePgConnection(state))
    pg_kb = PgVectorPlatformKBStore(db=db, collection_name=col_name)
    pg_kb.upsert_kb_dataset(
        records=[
            {
                "record_id": m["record_id"],
                "product_id": m["product_id"],
                "product_key": m["product_key"],
                "product_name": m["product_name"],
                "record_title": m["record_title"],
                "source_url": m["source_url"],
                "chunk_count": 1,
            }
            for m in metas
        ],
        chunks=[
            {"chunk_id": cid, "text": doc, "metadata": m, "embedding": vec}
            for cid, doc, m, vec in zip(cids, docs, metas, [v1, v2])
        ],
    )

    chroma_ret = PlatformKBRetriever(collection_name=col_name, chroma_client=client)
    pg_ret = PlatformKBRetriever(collection_name=col_name, pg_kb_store=pg_kb)
    parity = compute_retrieval_parity(
        queries=[
            ("Arena monthly winners XP leaderboard", v1, ["student_app"]),
            ("InternOps task proof URL", v2, ["internops"]),
        ],
        chroma_retriever=chroma_ret,
        pg_retriever=pg_ret,
        top_k=5,
    )
    assert parity["exact_order_match_rate"] == 1.0
    assert parity["top1_match_rate"] == 1.0
    assert parity["mean_topk_overlap"] == 1.0
    assert parity["max_similarity_diff"] < 1e-4


def test_postgres_extraction_chunks_delete_and_web_cache():
    state = _InMemoryPgState()
    db = PostgresConnectionManager(connection_factory=lambda: _FakePgConnection(state))
    mgr = PostgresMetadataManager(db=db)
    doc = _make_doc("doc_full_life", owner="owner_1", sha="f" * 64)
    mgr.save(doc)

    assert mgr.save_extraction(
        "doc_full_life",
        "success",
        extracted_content={"file_type": ".pdf", "raw_text": "hello world sample", "total_pages": 2},
    )
    ext = mgr.get_extraction("doc_full_life")
    assert ext is not None and ext["raw_text"] == "hello world sample"

    assert mgr.save_chunks(
        "doc_full_life",
        [{"chunk_index": 0, "text": "hello world sample", "estimated_tokens": 3, "owner_user_id": "owner_1"}],
    )
    assert mgr.delete("doc_full_life") is True
    assert mgr.get_by_id("doc_full_life") is None

    cache = PostgresWebCacheManager(db=db)
    entry = cache.put_validated(
        canonical_url="https://uptoskills.com/arena",
        hostname="uptoskills.com",
        page_title="Arena",
        extracted_text="Arena info",
        chunks=[{"chunk_id": "w1", "text": "Arena info"}],
        content_sha256="deadbeef",
    )
    assert entry.canonical_url == "https://uptoskills.com/arena"
    lookup = cache.get("https://uptoskills.com/arena")
    assert lookup is not None and lookup.is_expired is False
