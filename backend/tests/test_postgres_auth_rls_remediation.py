"""
Offline Security Remediation Tests for SEC-PG-01 & SEC-PG-02.

Verifies Python-side fail-closed authorization, transaction-local PostgreSQL GUC
propagation, pool-reuse GUC cleanup, forged/unverified context rejection, role-scope
enforcement, and simulated DB-policy behavior across:
- `PostgresConnectionManager` (`backend/storage/postgres_db.py`)
- `PostgresMetadataManager` (`backend/storage/postgres_metadata.py`)
- `PgVectorStoreManager` & `PgVectorPlatformKBStore` (`backend/storage/pgvector_store.py`)
- `UploadedDocumentRetriever`, `PlatformKBRetriever`, `SemanticRetrievalEngine`
- `IngestionPipeline`

IMPORTANT BOUNDARY:
These offline tests verify Python application behavior and SQL GUC propagation via a
mock/simulated PostgreSQL connection harness. They are NOT substitutes for live
PostgreSQL `FORCE ROW LEVEL SECURITY` execution with a non-superuser role (prepared
separately in `test_live_postgres_rls_integration.py`).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import pytest

from backend import config as _cfg
from backend.ingestion.pipeline import IngestionPipeline
from backend.ingestion.embeddings import EmbeddingModelManager
from backend.ingestion.metadata import MetadataManager
from backend.ingestion.models import DocumentMetadata
from backend.ingestion.storage import StorageManager
from backend.ingestion.vector_store import VectorStoreManager
from backend.retrieval.auth import (
    AuthorizationError,
    TestingAuthProvider,
    TrustedAuthContext,
    has_valid_trusted_auth,
    resolve_auth_scope,
)
from backend.retrieval.hybrid import SemanticRetrievalEngine
from backend.retrieval.platform_kb import PlatformKBRetriever
from backend.retrieval.uploaded import UploadedDocumentRetriever
from backend.storage.pgvector_store import PgVectorPlatformKBStore, PgVectorStoreManager
from backend.storage.postgres_db import (
    RLS_SQL_PATH,
    ROLES_SQL_PATH,
    DatabaseQueryError,
    PostgresConnectionManager,
    resolve_pg_transaction_auth,
)
from backend.storage.postgres_metadata import PostgresMetadataManager


def _unit_vec(seed: int, dim: int = 384) -> List[float]:
    v = [0.0] * dim
    v[seed % dim] = 0.8
    v[(seed * 7 + 3) % dim] = 0.6
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


class _DeterministicOfflineEmbeddingService:
    """
    Deterministic offline test double matching EmbeddingService's vector contract
    without initializing SentenceTransformer or contacting Hugging Face.
    """

    def __init__(
        self,
        *,
        dimension: Optional[int] = None,
        batch_size: int = 8,
        normalize_embeddings: bool = True,
        sentence_transformer_calls: Optional[List[Tuple[Any, ...]]] = None,
    ) -> None:
        self.model_name = _cfg.EMBEDDING_MODEL_NAME
        self.device = "cpu"
        self.dimension = int(dimension or _cfg.EMBEDDING_DIMENSION)
        self.batch_size = int(batch_size)
        self.normalize_embeddings = bool(normalize_embeddings)
        self.sentence_transformer_calls = (
            sentence_transformer_calls if sentence_transformer_calls is not None else []
        )
        self.embed_text_calls: List[str] = []
        self.embed_texts_calls: List[List[str]] = []
        self.embed_chunks_calls: List[List[str]] = []

    @property
    def normalize(self) -> bool:
        return self.normalize_embeddings

    def _encode_one(self, text: str) -> List[float]:
        clean = text.strip() if isinstance(text, str) else ""
        if not clean:
            return [0.0] * self.dimension
        vec = [0.0] * self.dimension
        digest = hashlib.sha256(clean.encode("utf-8")).digest()
        for idx_byte in range(0, len(digest), 2):
            bucket = ((digest[idx_byte] << 8) | digest[idx_byte + 1]) % self.dimension
            sign = 1.0 if (digest[idx_byte] & 1) == 0 else -1.0
            vec[bucket] += sign
        if self.normalize_embeddings:
            norm = math.sqrt(sum(val * val for val in vec)) or 1.0
            vec = [val / norm for val in vec]
        return [float(val) for val in vec]

    def embed_text(self, text: str) -> List[float]:
        if not isinstance(text, str):
            raise TypeError("Text input must be a string.")
        self.embed_text_calls.append(text)
        return self._encode_one(text)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        self.embed_texts_calls.append(list(texts))
        out: List[List[float]] = []
        step = max(1, self.batch_size)
        for start in range(0, len(texts), step):
            batch = texts[start : start + step]
            out.extend(self._encode_one(item) for item in batch)
        return out

    def embed_chunks(
        self,
        chunks: List[Dict[str, Any]],
        text_key: str = "text",
    ) -> List[List[float]]:
        if not chunks:
            return []
        texts = [c.get(text_key, "") if isinstance(c, dict) else str(c) for c in chunks]
        self.embed_chunks_calls.append(texts)
        return self.embed_texts(texts)

    def attach_embeddings_to_chunks(
        self,
        chunks: List[Dict[str, Any]],
        text_key: str = "text",
        embedding_key: str = "embedding",
    ) -> List[Dict[str, Any]]:
        if not chunks:
            return []
        embeddings = self.embed_chunks(chunks, text_key=text_key)
        enriched: List[Dict[str, Any]] = []
        for chunk, vec in zip(chunks, embeddings):
            copy_chunk = dict(chunk)
            copy_chunk[embedding_key] = vec
            copy_chunk["embedding_model"] = self.model_name
            copy_chunk["embedding_dimension"] = len(vec)
            enriched.append(copy_chunk)
        return enriched

    def embed_query(self, text: str) -> List[float]:
        return self.embed_text(text)

    def embed_query_with_metrics(self, text: str) -> Tuple[List[float], float]:
        return self.embed_text(text), 0.1


@pytest.fixture(autouse=True)
def _block_huggingface_and_sentence_transformer(monkeypatch: pytest.MonkeyPatch) -> List[Tuple[Any, ...]]:
    """Fail immediately if any test in this module attempts to load SentenceTransformer."""
    calls: List[Tuple[Any, ...]] = []

    def _forbid_sentence_transformer(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        raise AssertionError(
            "Offline RLS remediation tests must not initialize SentenceTransformer or contact Hugging Face."
        )

    @classmethod  # type: ignore[misc]
    def _forbid_get_model(cls: Any, model_name: Optional[str] = None, device: Optional[str] = None) -> Any:
        calls.append(((model_name, device), {}))
        raise AssertionError(
            "Offline RLS remediation tests must not invoke EmbeddingModelManager.get_model()."
        )

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=_forbid_sentence_transformer),
    )
    monkeypatch.setattr(EmbeddingModelManager, "get_model", _forbid_get_model)
    return calls


@pytest.fixture
def offline_embeddings(
    _block_huggingface_and_sentence_transformer: List[Tuple[Any, ...]],
) -> _DeterministicOfflineEmbeddingService:
    return _DeterministicOfflineEmbeddingService(
        dimension=_cfg.EMBEDDING_DIMENSION,
        batch_size=8,
        sentence_transformer_calls=_block_huggingface_and_sentence_transformer,
    )


def _cosine_distance(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 1.0
    return 1.0 - max(-1.0, min(1.0, dot / (na * nb)))


def _parse_vec(lit: str) -> List[float]:
    return [float(x) for x in lit.strip("[]").split(",") if x.strip()]


class _Cursor:
    def __init__(self, rows: Optional[List[Dict[str, Any]]] = None, rowcount: int = 0) -> None:
        self._rows = rows or []
        self.rowcount = rowcount

    def fetchone(self) -> Optional[Dict[str, Any]]:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> List[Dict[str, Any]]:
        return list(self._rows)


class _PooledRlsSimState:
    def __init__(self) -> None:
        self.documents: Dict[str, Dict[str, Any]] = {}
        self.extractions: Dict[str, Dict[str, Any]] = {}
        self.document_chunks: Dict[str, Dict[str, Any]] = {}
        self.kb_chunks: Dict[str, Dict[str, Any]] = {}
        self.guc_history: List[Dict[str, str]] = []
        self.enforce_rls: bool = True
        self.fail_next_query: bool = False


class _PooledFakePgConnection:
    """
    Simulates a single REUSED pooled PostgreSQL connection enforcing transaction-local
    `set_config(..., ..., true)` lifecycle and RLS visibility rules.
    """

    def __init__(self, state: _PooledRlsSimState) -> None:
        self.state = state
        self.local_gucs: Dict[str, str] = {}
        self.commits = 0
        self.rollbacks = 0
        self.closes = 0

    def commit(self) -> None:
        self.commits += 1
        self.state.guc_history.append(dict(self.local_gucs))
        self.local_gucs.clear()

    def rollback(self) -> None:
        self.rollbacks += 1
        self.state.guc_history.append({**self.local_gucs, "__rolled_back__": "true"})
        self.local_gucs.clear()

    def close(self) -> None:
        # Pool returns connection without destroying socket
        self.closes += 1

    def _is_doc_visible(self, row: Dict[str, Any]) -> bool:
        if not self.state.enforce_rls:
            return True
        if self.local_gucs.get("app.auth_verified") != "true":
            return False
        uid = (self.local_gucs.get("app.current_user_id") or "").strip()
        return bool(
            uid
            and row.get("owner_user_id") == uid
            and row.get("visibility") != "quarantined"
            and not row.get("is_orphan")
        )

    def _is_kb_visible(self, row: Dict[str, Any]) -> bool:
        if not self.state.enforce_rls:
            return True
        uid = (self.local_gucs.get("app.current_user_id") or "").strip()
        if (
            self.local_gucs.get("app.auth_verified") == "true"
            and uid
            and self.local_gucs.get("app.auth_scope") == "internops"
        ):
            return True
        rid = str(row.get("record_id") or "").upper()
        pk = str(row.get("product_key") or "").lower()
        url = str(row.get("source_url") or "")
        meta = row.get("metadata_json") or {}
        if pk == "student_app" and not rid.startswith("INTERNOPS-") and "/tasks" not in url:
            return True
        if (
            pk == "internops"
            and rid == "INTERNOPS-PORTAL-001"
            and (not url or re.match(r"^https?://internops\.uptoskills\.com/?$", url, re.I))
            and meta.get("source_type") != "user_supplied_authenticated_screenshot"
            and meta.get("source_provenance_type") != "user_supplied_authenticated_screenshot"
        ):
            return True
        return False

    def execute(self, sql: str, params: Tuple[Any, ...] = ()) -> _Cursor:
        norm = " ".join(sql.split())
        m = re.match(r"SELECT set_config\('([^']+)', (?:'([^']*)'|%s), true\);", norm)
        if m:
            key = m.group(1)
            val = m.group(2) if m.group(2) is not None else str(params[0])
            self.local_gucs[key] = val
            return _Cursor()

        if norm.startswith("SELECT pg_advisory_xact_lock("):
            return _Cursor()

        if self.state.fail_next_query:
            self.state.fail_next_query = False
            raise RuntimeError("Simulated mid-transaction failure")

        # Simulated GUC introspection query
        if norm == "SELECT current_setting('app.current_user_id', true) AS uid, current_setting('app.auth_verified', true) AS av, current_setting('app.auth_scope', true) AS sc;":
            return _Cursor([
                {
                    "uid": self.local_gucs.get("app.current_user_id", ""),
                    "av": self.local_gucs.get("app.auth_verified", ""),
                    "sc": self.local_gucs.get("app.auth_scope", ""),
                }
            ])

        # ---- rag.documents ----
        if norm.startswith("INSERT INTO rag.documents"):
            if len(params) == 12 and "ON CONFLICT (document_id) DO NOTHING" in norm:
                did = str(params[0])
                owner = params[9]
                if self.state.enforce_rls and (
                    self.local_gucs.get("app.auth_verified") != "true"
                    or owner != self.local_gucs.get("app.current_user_id")
                ):
                    raise RuntimeError("RLS WITH CHECK violation on rag.documents")
                if did not in self.state.documents:
                    self.state.documents[did] = {
                        "document_id": did,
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
                        "owner_user_id": owner,
                        "session_id": params[10],
                        "visibility": params[11],
                        "is_orphan": False,
                    }
                return _Cursor(rowcount=1)

            did = str(params[0])
            owner = params[12]
            if self.state.enforce_rls and (
                self.local_gucs.get("app.auth_verified") != "true"
                or owner != self.local_gucs.get("app.current_user_id")
            ):
                raise RuntimeError("RLS WITH CHECK violation on rag.documents")
            self.state.documents[did] = {
                "document_id": did,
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
                "owner_user_id": owner,
                "session_id": params[13],
                "visibility": params[14],
                "is_orphan": False,
            }
            return _Cursor(rowcount=1)

        if "SELECT * FROM rag.documents WHERE owner_user_id = %s AND sha256_hash = %s" in norm:
            uid, sha = params[0], params[1]
            rows = [
                d for d in self.state.documents.values()
                if d.get("owner_user_id") == uid and d.get("sha256_hash") == sha and self._is_doc_visible(d)
            ]
            return _Cursor(rows[:1])

        if "SELECT * FROM rag.documents WHERE document_id = %s" in norm:
            d = self.state.documents.get(str(params[0]))
            return _Cursor([d] if d and self._is_doc_visible(d) else [])

        if "SELECT document_id FROM rag.documents WHERE owner_user_id IS NOT NULL AND owner_user_id = %s" in norm:
            uid = params[0]
            in_ids = set(params[1:]) if "AND document_id IN" in norm else None
            rows = []
            for d in self.state.documents.values():
                if not self._is_doc_visible(d) or d.get("owner_user_id") != uid:
                    continue
                if in_ids is not None and d["document_id"] not in in_ids:
                    continue
                rows.append({"document_id": d["document_id"]})
            return _Cursor(rows)

        if "DELETE FROM rag.documents WHERE document_id = %s" in norm:
            did = str(params[0])
            d = self.state.documents.get(did)
            if d and self._is_doc_visible(d):
                del self.state.documents[did]
                return _Cursor(rowcount=1)
            return _Cursor(rowcount=0)

        # ---- rag.document_extractions ----
        if norm.startswith("INSERT INTO rag.document_extractions"):
            did = str(params[0])
            d = self.state.documents.get(did)
            if self.state.enforce_rls and (not d or not self._is_doc_visible(d)):
                raise RuntimeError("RLS WITH CHECK violation on rag.document_extractions")
            self.state.extractions[did] = {"document_id": did, "payload_json": params[8], "extraction_status": params[6]}
            return _Cursor(rowcount=1)
        if norm.startswith("UPDATE rag.documents SET extraction_status"):
            return _Cursor(rowcount=1)
        if "SELECT payload_json, extraction_status FROM rag.document_extractions" in norm:
            did = str(params[0])
            d = self.state.documents.get(did)
            if self.state.enforce_rls and (not d or not self._is_doc_visible(d)):
                return _Cursor([])
            r = self.state.extractions.get(did)
            return _Cursor([r] if r else [])
        if "DELETE FROM rag.document_extractions WHERE document_id = %s" in norm:
            did = str(params[0])
            d = self.state.documents.get(did)
            if d and self._is_doc_visible(d) and did in self.state.extractions:
                del self.state.extractions[did]
                return _Cursor(rowcount=1)
            return _Cursor(rowcount=0)

        # ---- rag.document_chunks ----
        if norm.startswith("INSERT INTO rag.document_chunks"):
            cid = str(params[0])
            did = str(params[1])
            owner = params[13]
            if self.state.enforce_rls and (
                self.local_gucs.get("app.auth_verified") != "true"
                or owner != self.local_gucs.get("app.current_user_id")
            ):
                raise RuntimeError("RLS WITH CHECK violation on rag.document_chunks")
            vec_raw = params[17] if len(params) >= 18 else None
            self.state.document_chunks[cid] = {
                "chunk_id": cid,
                "document_id": did,
                "collection_name": params[2],
                "chunk_index": params[3],
                "text": params[5],
                "owner_user_id": owner,
                "visibility": params[15],
                "source_type": params[12],
                "metadata_json": json.loads(params[16]),
                "embedding": _parse_vec(vec_raw) if isinstance(vec_raw, str) else None,
            }
            return _Cursor(rowcount=1)

        if "DELETE FROM rag.document_chunks" in norm:
            col_param = params[0] if "collection_name = %s" in norm else None
            did = params[1] if col_param else params[0]
            removed = 0
            for cid in list(self.state.document_chunks.keys()):
                row = self.state.document_chunks[cid]
                if col_param and row["collection_name"] != col_param:
                    continue
                if row["document_id"] == did and self._is_doc_visible(row):
                    del self.state.document_chunks[cid]
                    removed += 1
            return _Cursor(rowcount=removed)

        if "SELECT COUNT(*) AS cnt FROM rag.document_chunks WHERE collection_name = %s AND embedding IS NOT NULL" in norm:
            col = params[0]
            cnt = sum(
                1 for row in self.state.document_chunks.values()
                if row["collection_name"] == col and row["embedding"] is not None and self._is_doc_visible(row)
            )
            return _Cursor([{"cnt": cnt}])

        if "FROM rag.document_chunks WHERE collection_name = %s AND embedding IS NOT NULL" in norm:
            qvec = _parse_vec(params[0])
            col = params[1]
            top_k = int(params[-1])
            out = []
            for row in self.state.document_chunks.values():
                if row["collection_name"] != col or row["embedding"] is None or not self._is_doc_visible(row):
                    continue
                out.append({**row, "distance": _cosine_distance(qvec, row["embedding"])})
            out.sort(key=lambda x: (x["distance"], x["chunk_id"]))
            return _Cursor(out[:top_k])

        # ---- rag.kb_chunks ----
        if "SELECT COUNT(*) AS cnt FROM rag.kb_chunks WHERE collection_name = %s" in norm:
            col = params[0]
            cnt = sum(
                1 for row in self.state.kb_chunks.values()
                if row["collection_name"] == col and self._is_kb_visible(row)
            )
            return _Cursor([{"cnt": cnt}])

        if "FROM rag.kb_chunks WHERE collection_name = %s" in norm and "embedding <=>" in norm:
            qvec = _parse_vec(params[0])
            col = params[1]
            top_k = int(params[-1])
            where_part = norm.split("WHERE collection_name = %s AND (", 1)[1].rsplit(") ORDER BY", 1)[0]
            mid_params = list(params[2:-2])
            matched = []
            for row in self.state.kb_chunks.values():
                if row["collection_name"] != col or not self._is_kb_visible(row):
                    continue
                if "product_key = %s" in where_part and "record_id IN" not in where_part:
                    if row["product_key"] != mid_params[0]:
                        continue
                elif "record_id IN" in where_part and "product_key = %s" not in where_part:
                    if row["record_id"] not in set(mid_params):
                        continue
                elif "product_key = %s" in where_part and "record_id IN" in where_part:
                    if row["product_key"] != mid_params[0] or row["record_id"] not in set(mid_params[1:]):
                        continue
                matched.append({**row, "distance": _cosine_distance(qvec, row["embedding"])})
            matched.sort(key=lambda x: (x["distance"], x["chunk_id"]))
            return _Cursor(matched[:top_k])

        if "FROM rag.kb_chunks WHERE collection_name = %s AND record_id = %s" in norm:
            col, rid = params[0], params[1]
            rows = [
                row for row in self.state.kb_chunks.values()
                if row["collection_name"] == col and row["record_id"] == rid and self._is_kb_visible(row)
            ]
            return _Cursor(rows)

        raise NotImplementedError(f"Unhandled SQL in test simulator: {norm}")


def _seed_kb(state: _PooledRlsSimState) -> Tuple[List[float], List[float], List[float]]:
    v_pub = _unit_vec(1)
    v_portal = _unit_vec(2)
    v_priv = _unit_vec(3)
    state.kb_chunks = {
        "UPT-ARENA-001::obs::0": {
            "chunk_id": "UPT-ARENA-001::obs::0",
            "record_id": "UPT-ARENA-001",
            "collection_name": "uptoskills_kb_v0_4",
            "chunk_index": 0,
            "product_key": "student_app",
            "source_url": "https://uptoskills.com/arena",
            "text": "Arena participants earn XP and monthly rewards.",
            "metadata_json": {
                "record_id": "UPT-ARENA-001",
                "product_key": "student_app",
                "record_title": "Arena Rewards",
                "source_url": "https://uptoskills.com/arena",
                "section": "observations",
                "section_type": "observations",
                "route_only": False,
                "interactions_pending": False,
                "verification_level": "documented_ui",
            },
            "embedding": v_pub,
        },
        "INTERNOPS-PORTAL-001::obs::0": {
            "chunk_id": "INTERNOPS-PORTAL-001::obs::0",
            "record_id": "INTERNOPS-PORTAL-001",
            "collection_name": "uptoskills_kb_v0_4",
            "chunk_index": 0,
            "product_key": "internops",
            "source_url": "https://internops.uptoskills.com/",
            "text": "Public InternOps landing entry point at internops.uptoskills.com.",
            "metadata_json": {
                "record_id": "INTERNOPS-PORTAL-001",
                "product_key": "internops",
                "record_title": "InternOps Portal",
                "source_url": "https://internops.uptoskills.com/",
                "source_provenance_type": "public_page_inspection_and_user_confirmed_navigation",
                "section": "observations",
                "section_type": "observations",
                "route_only": False,
                "interactions_pending": False,
                "verification_level": "documented_ui",
            },
            "embedding": v_portal,
        },
        "INTERNOPS-TASKS-001::obs::0": {
            "chunk_id": "INTERNOPS-TASKS-001::obs::0",
            "record_id": "INTERNOPS-TASKS-001",
            "collection_name": "uptoskills_kb_v0_4",
            "chunk_index": 0,
            "product_key": "internops",
            "source_url": "https://internops.uptoskills.com/tasks",
            "text": "Authenticated Task Workspace tracks daily intern tasks and GitHub proof URLs.",
            "metadata_json": {
                "record_id": "INTERNOPS-TASKS-001",
                "product_key": "internops",
                "record_title": "InternOps Tasks",
                "source_url": "https://internops.uptoskills.com/tasks",
                "source_provenance_type": "user_supplied_authenticated_screenshot",
                "section": "observations",
                "section_type": "observations",
                "route_only": False,
                "interactions_pending": False,
                "verification_level": "documented_ui",
            },
            "embedding": v_priv,
        },
    }
    return v_pub, v_portal, v_priv


# ---------------------------------------------------------------------------
# 1. SEC-PG-01: Transaction Auth Context Propagation & Rejections
# ---------------------------------------------------------------------------


def test_sec_pg_01_verified_vs_unverified_and_raw_flag_rejection():
    state = _PooledRlsSimState()
    pooled_conn = _PooledFakePgConnection(state)
    db = PostgresConnectionManager(connection_factory=lambda: pooled_conn)

    # 1. Verified server-sealed InternOps user sets all 5 transaction-local GUCs
    intern_auth = TestingAuthProvider().authenticate(
        user_id="intern_alice", session_id="sess_1", tenant_id="org_1", roles=("intern",)
    )
    with db.transaction(auth_context=intern_auth, require_auth=True, require_internops_scope=True) as conn:
        row = conn.execute(
            "SELECT current_setting('app.current_user_id', true) AS uid, "
            "current_setting('app.auth_verified', true) AS av, "
            "current_setting('app.auth_scope', true) AS sc;"
        ).fetchone()
        assert row == {"uid": "intern_alice", "av": "true", "sc": "internops"}
        assert pooled_conn.local_gucs["app.auth_roles"] == "intern"
        assert pooled_conn.local_gucs["app.tenant_id"] == "org_1"

    # 2. Pooled connection reuse clears prior context cleanly on unauthenticated call
    with db.transaction(auth_context=None) as conn:
        row = conn.execute(
            "SELECT current_setting('app.current_user_id', true) AS uid, "
            "current_setting('app.auth_verified', true) AS av, "
            "current_setting('app.auth_scope', true) AS sc;"
        ).fetchone()
        assert row == {"uid": "", "av": "false", "sc": "public"}

    # 3. Raw verified_user_id / auth_verified without server-sealed context MUST fail closed
    with pytest.raises(AuthorizationError):
        with db.transaction(verified_user_id="spoofed", auth_verified=True):
            pass

    # 4. Client payload claiming intern role & auth_verified=True MUST fail closed
    client_forged = TrustedAuthContext.from_client_payload(
        {"user_id": "pub_1", "roles": ["intern"], "auth_verified": True}
    )
    direct_forged = TrustedAuthContext(user_id="pub_1", roles=("intern",), auth_verified=True)
    constructed_forged = TrustedAuthContext.model_construct(
        user_id="pub_1", roles=("intern",), auth_verified=True
    )
    for bad in (client_forged, direct_forged, constructed_forged):
        assert resolve_auth_scope(bad) == "public"
        assert has_valid_trusted_auth(bad)[0] is False
        with pytest.raises(AuthorizationError):
            resolve_pg_transaction_auth(bad)
        with pytest.raises(AuthorizationError):
            with db.transaction(auth_context=bad):
                pass


def test_sec_pg_01_public_role_vs_internops_role_and_pool_rollback_cleanup():
    state = _PooledRlsSimState()
    pooled_conn = _PooledFakePgConnection(state)
    db = PostgresConnectionManager(connection_factory=lambda: pooled_conn)

    # Server-sealed public/guest user MUST stay scoped to 'public' (cannot elevate to 'internops')
    pub_auth = TestingAuthProvider().authenticate(user_id="pub_visitor", roles=("public",))
    assert resolve_auth_scope(pub_auth) == "public"
    assert has_valid_trusted_auth(pub_auth, require_internops_scope=True)[0] is False

    with db.transaction(auth_context=pub_auth) as conn:
        row = conn.execute(
            "SELECT current_setting('app.current_user_id', true) AS uid, "
            "current_setting('app.auth_verified', true) AS av, "
            "current_setting('app.auth_scope', true) AS sc;"
        ).fetchone()
        assert row == {"uid": "pub_visitor", "av": "true", "sc": "public"}

    with pytest.raises(AuthorizationError):
        with db.transaction(auth_context=pub_auth, require_internops_scope=True):
            pass

    # Mid-transaction error rolls back and leaves zero lingering GUCs on reused pooled conn
    intern_auth = TestingAuthProvider().authenticate(user_id="intern_bob", roles=("intern",))
    state.fail_next_query = True
    with pytest.raises(DatabaseQueryError):
        with db.transaction(auth_context=intern_auth) as conn:
            conn.execute("SELECT 1;")
    assert pooled_conn.rollbacks == 1
    assert pooled_conn.local_gucs == {}

    # Subsequent anonymous call sees only clean public defaults
    with db.transaction() as conn:
        assert pooled_conn.local_gucs["app.current_user_id"] == ""
        assert pooled_conn.local_gucs["app.auth_verified"] == "false"
        assert pooled_conn.local_gucs["app.auth_scope"] == "public"


# ---------------------------------------------------------------------------
# 2. SEC-PG-01 & SEC-PG-02: Metadata, Vector & KB Isolation Behavior
# ---------------------------------------------------------------------------


def test_metadata_and_vector_managers_enforce_auth_and_propagate_context(
    offline_embeddings: _DeterministicOfflineEmbeddingService,
):
    state = _PooledRlsSimState()
    pooled_conn = _PooledFakePgConnection(state)
    db = PostgresConnectionManager(connection_factory=lambda: pooled_conn)
    meta = PostgresMetadataManager(db=db)
    store = PgVectorStoreManager(
        db=db,
        collection_name="uptoskills_rag",
        embedding_service=offline_embeddings,  # type: ignore[arg-type]
    )

    alice_auth = TestingAuthProvider().authenticate(user_id="alice", session_id="sa")
    bob_auth = TestingAuthProvider().authenticate(user_id="bob", session_id="sb")
    forged = TrustedAuthContext(user_id="alice", auth_verified=True)

    doc_alice = DocumentMetadata(
        document_id="doc_alice_1",
        original_filename="alice.txt",
        safe_filename="alice.txt",
        category="documents",
        file_type=".txt",
        mime_type="text/plain",
        file_size_bytes=64,
        sha256_hash="1" * 64,
        storage_path="documents/doc_alice_1_alice.txt",
        upload_timestamp="2026-12-10T00:00:00+00:00",
        status="stored",
        owner_user_id="alice",
        session_id="sa",
        visibility="private",
    )

    # Forged auth rejected before SQL execution
    with pytest.raises(AuthorizationError):
        meta.save(doc_alice, auth_context=forged)
    with pytest.raises(AuthorizationError):
        store.add_chunks("doc_alice_1", [{"chunk_index": 0, "text": "secret"}], embeddings=[_unit_vec(1)], auth_context=forged)

    # Bob cannot write/authorize Alice's doc
    with pytest.raises(AuthorizationError):
        meta.save(doc_alice, auth_context=bob_auth)
    with pytest.raises(AuthorizationError):
        meta.authorize_document_ids("alice", ["doc_alice_1"], auth_context=bob_auth)

    # Alice saves, extracts, chunks, and indexes with verified context propagated
    assert meta.save(doc_alice, auth_context=alice_auth) is True
    assert meta.save_extraction("doc_alice_1", {"file_type": "txt", "raw_text": "alice private notes"}, auth_context=alice_auth) is True
    assert meta.save_chunks("doc_alice_1", [{"chunk_index": 0, "text": "alice private notes", "owner_user_id": "alice"}], auth_context=alice_auth) is True
    assert store.add_chunks(
        "doc_alice_1",
        [{"chunk_index": 0, "text": "alice private notes", "owner_user_id": "alice"}],
        embeddings=[_unit_vec(7)],
        owner_user_id="alice",
        auth_context=alice_auth,
    ) == 1

    # Bob queries PostgreSQL: sees ZERO of Alice's rows under simulated RLS + metadata check
    assert meta.get_by_id("doc_alice_1", auth_context=bob_auth) is None
    assert meta.get_extraction("doc_alice_1", auth_context=bob_auth) is None
    assert store.count_vectors(auth_context=bob_auth) == 0
    assert store.query_by_text("alice", where=None, auth_context=bob_auth, require_owner_filter=False) == []

    # Missing context also fails closed under simulated RLS
    assert meta.get_by_id("doc_alice_1", auth_context=None) is None
    with pytest.raises(AuthorizationError):
        meta.list_authorized_document_ids("alice", auth_context=None, require_trusted_auth=True)
    with pytest.raises(AuthorizationError):
        store.similarity_search(_unit_vec(7), auth_context=None, require_owner_filter=True)

    # UploadedDocumentRetriever passes auth_context through to both Postgres managers
    retriever = UploadedDocumentRetriever(metadata_manager=meta, pg_store=store)
    hits_alice, _ = retriever.retrieve(query_embedding=_unit_vec(7), auth_context=alice_auth, top_k=5)
    assert len(hits_alice) == 1 and hits_alice[0].document_id == "doc_alice_1"

    with pytest.raises(AuthorizationError):
        retriever.retrieve(query_embedding=_unit_vec(7), auth_context=bob_auth, document_ids=["doc_alice_1"])

    assert state.guc_history[-1]["app.current_user_id"] == "bob"
    assert state.guc_history[-1]["app.auth_verified"] == "true"
    assert offline_embeddings.embed_text_calls == ["alice"]
    assert offline_embeddings.sentence_transformer_calls == []


def test_kb_chunks_public_internops_and_role_isolation_end_to_end():
    state = _PooledRlsSimState()
    v_pub, _, v_priv = _seed_kb(state)
    pooled_conn = _PooledFakePgConnection(state)
    db = PostgresConnectionManager(connection_factory=lambda: pooled_conn)
    kb_store = PgVectorPlatformKBStore(db=db, collection_name="uptoskills_kb_v0_4")
    kb_ret = PlatformKBRetriever(pg_kb_store=kb_store)
    up_store = PgVectorStoreManager(db=db, collection_name="uptoskills_rag")
    meta = PostgresMetadataManager(db=db)

    class _DualEmbedder:
        model_name = "all-MiniLM-L6-v2"
        dimension = 384

        def embed_query(self, text: str) -> List[float]:
            return v_priv if "task" in text.lower() or "internops" in text.lower() else v_pub

        def embed_query_with_metrics(self, text: str) -> Tuple[List[float], float]:
            return self.embed_query(text), 0.1

    engine = SemanticRetrievalEngine(
        embedding_service=_DualEmbedder(),  # type: ignore[arg-type]
        metadata_manager=meta,  # type: ignore[arg-type]
        uploaded_retriever=UploadedDocumentRetriever(metadata_manager=meta, pg_store=up_store),
        platform_retriever=kb_ret,
    )

    # Test 1: Public user accesses public knowledge & INTERNOPS-PORTAL-001 only
    res_pub = engine.retrieve("Tell me about Arena rewards", auth_context=None, requested_scope="platform_knowledge_base")
    assert res_pub.retrieval_success is True
    assert {h.record_id for h in res_pub.platform_results} == {"UPT-ARENA-001"}

    # Test 3 & 5 & 7: Unauthenticated or public-role caller querying InternOps tasks sees zero private records
    res_unauth = engine.retrieve("Where are my InternOps tasks?", auth_context=None, requested_scope="platform_knowledge_base")
    assert all(h.record_id != "INTERNOPS-TASKS-001" for h in res_unauth.platform_results)

    # Test 4: Server-sealed 'public' user cannot access private InternOps either
    pub_role_user = TestingAuthProvider().authenticate(user_id="pub_only", roles=("public",))
    res_pub_role = engine.retrieve("Where are my InternOps tasks?", auth_context=pub_role_user, requested_scope="platform_knowledge_base")
    assert all(h.record_id != "INTERNOPS-TASKS-001" for h in res_pub_role.platform_results)
    assert any(e.code == "MISSING_AUTH_CONTEXT" for e in res_pub_role.errors)

    # Direct PlatformKBRetriever with forged context raises AuthorizationError
    forged_intern = TrustedAuthContext.model_construct(user_id="bad", roles=("intern",), auth_verified=True)
    with pytest.raises(AuthorizationError):
        kb_ret.retrieve(query_text="InternOps tasks", query_embedding=v_priv, auth_context=forged_intern)

    # Test 2: Verified InternOps user gets private InternOps chunks cleanly
    intern_auth = TestingAuthProvider().authenticate(user_id="intern_1", roles=("intern",))
    res_intern = engine.retrieve("Where are my InternOps tasks?", auth_context=intern_auth, requested_scope="platform_knowledge_base")
    assert res_intern.retrieval_success is True
    assert any(h.record_id == "INTERNOPS-TASKS-001" for h in res_intern.platform_results)
    assert state.guc_history[-1]["app.auth_scope"] == "internops"


def test_ingestion_pipeline_sqlite_non_regression_and_pg_auth_propagation(
    tmp_path: Path,
    offline_embeddings: _DeterministicOfflineEmbeddingService,
):
    # 1. PostgreSQL managers receive auth_context via IngestionPipeline._call_with_auth
    state = _PooledRlsSimState()
    pooled_conn = _PooledFakePgConnection(state)
    db = PostgresConnectionManager(connection_factory=lambda: pooled_conn)
    pg_meta = PostgresMetadataManager(db=db)
    pg_store = PgVectorStoreManager(
        db=db,
        collection_name="uptoskills_rag",
        embedding_service=offline_embeddings,  # type: ignore[arg-type]
    )
    pipe = IngestionPipeline(
        storage_manager=StorageManager(base_dir=tmp_path / "pg_files"),
        metadata_manager=pg_meta,  # type: ignore[arg-type]
        embedding_service=offline_embeddings,  # type: ignore[arg-type]
        vector_store=pg_store,  # type: ignore[arg-type]
        require_owner=True,
    )
    alice_auth = TestingAuthProvider().authenticate(user_id="alice_ing", session_id="s_ing")
    res = pipe.process_authenticated_file(
        "guide.txt",
        b"UpToSkills InternOps documentation onboarding checklist and verification notes.",
        auth_context=alice_auth,
    )
    assert res.success is True
    assert res.vector_count >= 1
    assert state.guc_history[-1]["app.current_user_id"] == "alice_ing"
    assert state.guc_history[-1]["app.auth_verified"] == "true"
    pg_embed_call_count = len(offline_embeddings.embed_chunks_calls)
    assert pg_embed_call_count >= 1

    # Cross-user delete denied before deleting anything
    bob_auth = TestingAuthProvider().authenticate(user_id="bob_ing", session_id="s_bob")
    assert pg_meta.get_by_id(res.document_id, auth_context=bob_auth) is None
    assert pipe.delete_document(res.document_id, auth_context=alice_auth) is True

    # 2. Existing SQLite + ChromaDB path continues operating cleanly (chroma_sqlite default)
    sqlite_pipe = IngestionPipeline(
        storage_manager=StorageManager(base_dir=tmp_path / "sq_files"),
        metadata_manager=MetadataManager(db_path=tmp_path / "sq_meta.db"),
        embedding_service=offline_embeddings,  # type: ignore[arg-type]
        vector_store=VectorStoreManager(
            persist_dir=tmp_path / "sq_chroma",
            collection_name="sq_col",
            embedding_service=offline_embeddings,  # type: ignore[arg-type]
        ),
        require_owner=True,
    )
    sq_res = sqlite_pipe.process_authenticated_file(
        "notes.txt",
        b"Public student application Arena leaderboard guide text for testing.",
        auth_context=alice_auth,
    )
    assert sq_res.success is True
    assert len(offline_embeddings.embed_chunks_calls) > pg_embed_call_count
    assert sqlite_pipe.delete_document(sq_res.document_id, auth_context=alice_auth) is True
    assert offline_embeddings.sentence_transformer_calls == []


def test_rls_and_roles_sql_static_contracts():
    rls_text = RLS_SQL_PATH.read_text(encoding="utf-8")
    roles_text = ROLES_SQL_PATH.read_text(encoding="utf-8")

    # Verify FORCE ROW LEVEL SECURITY and all sensitive tables are covered
    for tbl in (
        "rag.documents",
        "rag.document_extractions",
        "rag.document_chunks",
        "rag.orphan_legacy_vectors",
        "rag.kb_records",
        "rag.kb_chunks",
    ):
        assert f"ALTER TABLE {tbl} ENABLE ROW LEVEL SECURITY;" in rls_text
        assert f"ALTER TABLE {tbl} FORCE ROW LEVEL SECURITY;" in rls_text

    assert "app.auth_verified" in rls_text
    assert "app.current_user_id" in rls_text
    assert "app.auth_scope" in rls_text
    assert "INTERNOPS-PORTAL-001" in rls_text
    assert "pg_has_role(CURRENT_USER, r.oid, 'member')" in rls_text

    # Verify least-privilege app role does not bypass RLS or hold write privileges on KB tables
    assert "NOBYPASSRLS" in roles_text
    assert "GRANT SELECT ON\n--   rag.kb_records,\n--   rag.kb_chunks" in roles_text
