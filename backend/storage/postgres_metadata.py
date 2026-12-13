"""
PostgreSQL Relational Metadata & W1 Cache Persistence Adapters.

Replaces SQLite (`metadata.db` and `web_cache.db`) behind the exact public contracts
of `MetadataManager` and `WebCacheManager`:
- Strict parameterized SQL queries everywhere
- Explicit error propagation (`DatabaseUnavailableError`, `DatabaseIntegrityError`,
  `DatabaseQueryError`) — never silently returns empty results on DB failures
- Preserves atomic owner-scoped claim (`claim_document_atomic`), fail-closed
  `list_authorized_document_ids` / `authorize_document_ids`, dual-convention
  `save_extraction`, and chunk replacement semantics
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from backend import config as _cfg
from backend.ingestion.models import DocumentMetadata
from backend.retrieval.auth import AuthorizationError, TrustedAuthContext, validate_trusted_auth
from backend.retrieval.web_sources import TTLCategory, resolve_ttl_seconds
from backend.storage.postgres_db import (
    DatabaseIntegrityError,
    PostgresConnectionManager,
)

logger = logging.getLogger("rag.storage.postgres_metadata")


def _row_to_document_metadata(row: Dict[str, Any]) -> DocumentMetadata:
    ts = row.get("upload_timestamp")
    ts_str = ts.isoformat() if hasattr(ts, "isoformat") else str(ts or "")
    meta_raw = row.get("metadata_json")
    if isinstance(meta_raw, (dict, list)):
        meta_json = json.dumps(meta_raw, ensure_ascii=False)
    else:
        meta_json = meta_raw
    return DocumentMetadata(
        document_id=str(row["document_id"]),
        original_filename=str(row.get("original_filename") or ""),
        safe_filename=str(row.get("safe_filename") or ""),
        category=str(row.get("category") or "documents"),
        file_type=str(row.get("file_type") or ""),
        mime_type=str(row.get("mime_type") or "application/octet-stream"),
        file_size_bytes=int(row.get("file_size_bytes") or 0),
        sha256_hash=str(row.get("sha256_hash") or ""),
        storage_path=str(row.get("storage_path") or ""),
        upload_timestamp=ts_str,
        status=str(row.get("status") or "stored"),
        metadata_json=meta_json,
        owner_user_id=row.get("owner_user_id"),
        session_id=row.get("session_id"),
        visibility=str(row.get("visibility") or "private"),
    )


class PostgresMetadataManager:
    """PostgreSQL drop-in replacement for SQLite `MetadataManager`."""

    def __init__(
        self,
        *,
        db: Optional[PostgresConnectionManager] = None,
        collection_name: Optional[str] = None,
    ) -> None:
        self.db = db or PostgresConnectionManager()
        self.collection_name = collection_name or _cfg.CHROMA_COLLECTION_NAME

    def health_check(self) -> Dict[str, Any]:
        status = self.db.health_check()
        status["backend"] = "postgres_pgvector"
        return status

    @staticmethod
    def _validate_owner_auth(
        auth_context: Optional[TrustedAuthContext],
        expected_owner: Optional[str] = None,
    ) -> Optional[TrustedAuthContext]:
        if auth_context is None:
            return None
        validated = validate_trusted_auth(auth_context)
        if expected_owner is not None and expected_owner.strip() and validated.user_id != expected_owner.strip():
            raise AuthorizationError(
                f"Caller '{validated.user_id}' is not authorized to act on owner '{expected_owner}'."
            )
        return validated

    def get_schema_version(self) -> int:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_ver FROM rag.schema_migrations;"
            ).fetchone()
        return int((row["max_ver"] if isinstance(row, dict) else row[0]) or 0)

    # ------------------------------------------------------------------
    # Extraction persistence helpers
    # ------------------------------------------------------------------

    def save_extraction(
        self,
        document_id: str,
        extraction: Union[Dict[str, Any], str, None] = None,
        extraction_status: str = "success",
        extracted_content: Optional[Dict[str, Any]] = None,
        error_message: Optional[str] = None,
        extracted_at: Optional[str] = None,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> bool:
        validated_auth = self._validate_owner_auth(auth_context)
        if extraction is None:
            effective_status = extraction_status
            effective_dict = extracted_content or {}
        elif isinstance(extraction, str):
            effective_status = extraction
            effective_dict = extracted_content or {}
        else:
            effective_status = extraction_status
            effective_dict = extraction

        effective_dict = effective_dict or {}
        file_type = str(effective_dict.get("file_type", "") or "")
        raw_text = str(effective_dict.get("raw_text", "") or "")
        char_count = int(effective_dict.get("char_count", len(raw_text) if raw_text else 0))
        word_count = int(effective_dict.get("word_count", len(raw_text.split()) if raw_text else 0))
        page_count = int(
            effective_dict.get("total_pages", 1 if file_type not in ("pdf", "") else 0)
        )
        ts = extracted_at or datetime.now(timezone.utc).isoformat()
        payload = json.dumps(effective_dict, ensure_ascii=False) if effective_dict else None

        with self.db.transaction(auth_context=validated_auth) as conn:
            conn.execute(
                """
                INSERT INTO rag.document_extractions (
                    document_id, file_type, raw_text, char_count, word_count,
                    page_count, extraction_status, extracted_at, payload_json, error_message
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::timestamptz, %s::jsonb, %s)
                ON CONFLICT (document_id) DO UPDATE SET
                    file_type = EXCLUDED.file_type,
                    raw_text = EXCLUDED.raw_text,
                    char_count = EXCLUDED.char_count,
                    word_count = EXCLUDED.word_count,
                    page_count = EXCLUDED.page_count,
                    extraction_status = EXCLUDED.extraction_status,
                    extracted_at = EXCLUDED.extracted_at,
                    payload_json = EXCLUDED.payload_json,
                    error_message = EXCLUDED.error_message;
                """,
                (
                    document_id,
                    file_type,
                    raw_text,
                    max(0, char_count),
                    max(0, word_count),
                    max(0, page_count),
                    effective_status,
                    ts,
                    payload,
                    error_message,
                ),
            )
            conn.execute(
                """
                UPDATE rag.documents
                SET extraction_status = %s,
                    last_error = %s,
                    updated_at = NOW()
                WHERE document_id = %s;
                """,
                (effective_status, error_message, document_id),
            )
        return True

    def get_extraction(
        self,
        document_id: str,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> Optional[Dict[str, Any]]:
        validated_auth = self._validate_owner_auth(auth_context)
        with self.db.transaction(auth_context=validated_auth) as conn:
            row = conn.execute(
                """
                SELECT payload_json, extraction_status
                FROM rag.document_extractions
                WHERE document_id = %s
                LIMIT 1;
                """,
                (document_id,),
            ).fetchone()
        if not row or row.get("payload_json") is None:
            return None
        payload = row["payload_json"]
        if isinstance(payload, dict):
            return payload
        if isinstance(payload, str):
            try:
                return json.loads(payload)
            except ValueError:
                return None
        return None

    def extraction_exists(
        self,
        document_id: str,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> bool:
        validated_auth = self._validate_owner_auth(auth_context)
        with self.db.transaction(auth_context=validated_auth) as conn:
            row = conn.execute(
                """
                SELECT 1 AS ok
                FROM rag.document_extractions
                WHERE document_id = %s AND extraction_status = 'success'
                LIMIT 1;
                """,
                (document_id,),
            ).fetchone()
        return row is not None

    def get_extraction_stats(
        self,
        document_id: str,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> Optional[Dict[str, Any]]:
        validated_auth = self._validate_owner_auth(auth_context)
        with self.db.transaction(auth_context=validated_auth) as conn:
            row = conn.execute(
                """
                SELECT file_type, char_count, word_count, page_count,
                       extraction_status, extracted_at, error_message
                FROM rag.document_extractions
                WHERE document_id = %s
                LIMIT 1;
                """,
                (document_id,),
            ).fetchone()
        if not row:
            return None
        out = dict(row)
        if hasattr(out.get("extracted_at"), "isoformat"):
            out["extracted_at"] = out["extracted_at"].isoformat()
        return out

    def delete_extraction(
        self,
        document_id: str,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> bool:
        validated_auth = self._validate_owner_auth(auth_context)
        with self.db.transaction(auth_context=validated_auth) as conn:
            cur = conn.execute(
                "DELETE FROM rag.document_extractions WHERE document_id = %s;",
                (document_id,),
            )
            return int(getattr(cur, "rowcount", 0) or 0) > 0

    # ------------------------------------------------------------------
    # Document metadata & ownership helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _doc_insert_params(metadata: DocumentMetadata) -> Tuple[Any, ...]:
        meta_json = metadata.metadata_json or "{}"
        return (
            metadata.document_id,
            metadata.original_filename,
            metadata.safe_filename,
            metadata.category,
            metadata.file_type,
            metadata.mime_type,
            int(metadata.file_size_bytes),
            metadata.sha256_hash,
            metadata.storage_path,
            metadata.upload_timestamp,
            metadata.status,
            meta_json,
            metadata.owner_user_id,
            metadata.session_id,
            metadata.visibility or "private",
        )

    def save(
        self,
        metadata: DocumentMetadata,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> bool:
        validated_auth = self._validate_owner_auth(auth_context, metadata.owner_user_id)
        with self.db.transaction(auth_context=validated_auth) as conn:
            conn.execute(
                """
                INSERT INTO rag.documents (
                    document_id, original_filename, safe_filename, category,
                    file_type, mime_type, file_size_bytes, sha256_hash,
                    storage_path, upload_timestamp, status, metadata_json,
                    owner_user_id, session_id, visibility
                ) VALUES (
                    %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s::timestamptz, %s, %s::jsonb,
                    %s, %s, %s
                )
                ON CONFLICT (document_id) DO UPDATE SET
                    original_filename = EXCLUDED.original_filename,
                    safe_filename = EXCLUDED.safe_filename,
                    category = EXCLUDED.category,
                    file_type = EXCLUDED.file_type,
                    mime_type = EXCLUDED.mime_type,
                    file_size_bytes = EXCLUDED.file_size_bytes,
                    sha256_hash = EXCLUDED.sha256_hash,
                    storage_path = EXCLUDED.storage_path,
                    upload_timestamp = EXCLUDED.upload_timestamp,
                    status = EXCLUDED.status,
                    metadata_json = EXCLUDED.metadata_json,
                    owner_user_id = COALESCE(EXCLUDED.owner_user_id, rag.documents.owner_user_id),
                    session_id = COALESCE(EXCLUDED.session_id, rag.documents.session_id),
                    visibility = EXCLUDED.visibility,
                    updated_at = NOW();
                """,
                self._doc_insert_params(metadata),
            )
        return True

    def claim_document_atomic(
        self,
        metadata: DocumentMetadata,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> Tuple[DocumentMetadata, bool]:
        """
        Atomically claims ownership of a new (owner_user_id, sha256_hash) document
        using PostgreSQL advisory lock / conflict handling inside one transaction.
        """
        validated_auth = self._validate_owner_auth(auth_context, metadata.owner_user_id)
        lock_key = hashlib.sha256(
            f"{metadata.owner_user_id or '__legacy_unowned__'}::{metadata.sha256_hash}".encode(
                "utf-8"
            )
        ).digest()
        lock_int = int.from_bytes(lock_key[:8], byteorder="big", signed=True)

        with self.db.transaction(auth_context=validated_auth) as conn:
            conn.execute("SELECT pg_advisory_xact_lock(%s);", (lock_int,))
            if metadata.owner_user_id is not None:
                row = conn.execute(
                    """
                    SELECT * FROM rag.documents
                    WHERE owner_user_id = %s AND sha256_hash = %s
                    LIMIT 1;
                    """,
                    (metadata.owner_user_id, metadata.sha256_hash),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM rag.documents
                    WHERE owner_user_id IS NULL AND sha256_hash = %s
                    LIMIT 1;
                    """,
                    (metadata.sha256_hash,),
                ).fetchone()

            if row is not None:
                return _row_to_document_metadata(dict(row)), False

            try:
                conn.execute(
                    """
                    INSERT INTO rag.documents (
                        document_id, original_filename, safe_filename, category,
                        file_type, mime_type, file_size_bytes, sha256_hash,
                        storage_path, upload_timestamp, status, metadata_json,
                        owner_user_id, session_id, visibility
                    ) VALUES (
                        %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s::timestamptz, %s, %s::jsonb,
                        %s, %s, %s
                    );
                    """,
                    self._doc_insert_params(metadata),
                )
                return metadata, True
            except DatabaseIntegrityError:
                if metadata.owner_user_id is not None:
                    winner = conn.execute(
                        """
                        SELECT * FROM rag.documents
                        WHERE owner_user_id = %s AND sha256_hash = %s
                        LIMIT 1;
                        """,
                        (metadata.owner_user_id, metadata.sha256_hash),
                    ).fetchone()
                    if winner is not None:
                        return _row_to_document_metadata(dict(winner)), False
                raise

    def get_by_id(
        self,
        document_id: str,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> Optional[DocumentMetadata]:
        validated_auth = self._validate_owner_auth(auth_context)
        with self.db.transaction(auth_context=validated_auth) as conn:
            row = conn.execute(
                "SELECT * FROM rag.documents WHERE document_id = %s LIMIT 1;",
                (document_id,),
            ).fetchone()
        return _row_to_document_metadata(dict(row)) if row else None

    def get_by_hash(
        self,
        sha256_hash: str,
        owner_user_id: Optional[str] = None,
        legacy_unowned_only: bool = False,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> Optional[DocumentMetadata]:
        validated_auth = self._validate_owner_auth(auth_context, owner_user_id)
        with self.db.transaction(auth_context=validated_auth) as conn:
            if owner_user_id is not None:
                row = conn.execute(
                    """
                    SELECT * FROM rag.documents
                    WHERE owner_user_id = %s AND sha256_hash = %s
                    LIMIT 1;
                    """,
                    (owner_user_id, sha256_hash),
                ).fetchone()
            elif legacy_unowned_only:
                row = conn.execute(
                    """
                    SELECT * FROM rag.documents
                    WHERE owner_user_id IS NULL AND sha256_hash = %s
                    LIMIT 1;
                    """,
                    (sha256_hash,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM rag.documents WHERE sha256_hash = %s LIMIT 1;",
                    (sha256_hash,),
                ).fetchone()
        return _row_to_document_metadata(dict(row)) if row else None

    def list_authorized_document_ids(
        self,
        owner_user_id: str,
        session_id: Optional[str] = None,
        requested_document_ids: Optional[Sequence[str]] = None,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
        require_trusted_auth: bool = False,
    ) -> List[str]:
        clean_uid = (owner_user_id or "").strip()
        if not clean_uid:
            return []
        if require_trusted_auth and auth_context is None:
            raise AuthorizationError(
                "Verified server TrustedAuthContext is required to list authorized documents."
            )
        validated_auth = self._validate_owner_auth(auth_context, clean_uid)

        sql = (
            "SELECT document_id FROM rag.documents "
            "WHERE owner_user_id IS NOT NULL AND owner_user_id = %s "
            "AND visibility <> 'quarantined' AND is_orphan = FALSE"
        )
        params: List[Any] = [clean_uid]

        if session_id and session_id.strip():
            sql += " AND session_id = %s"
            params.append(session_id.strip())

        if requested_document_ids is not None:
            clean_ids = [d.strip() for d in requested_document_ids if d and d.strip()]
            if not clean_ids:
                return []
            placeholders = ", ".join("%s" for _ in clean_ids)
            sql += f" AND document_id IN ({placeholders})"
            params.extend(clean_ids)

        sql += " ORDER BY upload_timestamp DESC;"
        with self.db.transaction(auth_context=validated_auth, require_auth=require_trusted_auth) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [str(r["document_id"]) for r in rows]

    def authorize_document_ids(
        self,
        owner_user_id: str,
        requested_document_ids: Sequence[str],
        session_id: Optional[str] = None,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
        require_trusted_auth: bool = False,
    ) -> Tuple[List[str], List[str]]:
        unique_req = list(dict.fromkeys(d.strip() for d in requested_document_ids if d and d.strip()))
        if not unique_req:
            return [], []
        allowed = set(
            self.list_authorized_document_ids(
                owner_user_id=owner_user_id,
                session_id=session_id,
                requested_document_ids=unique_req,
                auth_context=auth_context,
                require_trusted_auth=require_trusted_auth,
            )
        )
        authorized = [d for d in unique_req if d in allowed]
        denied = [d for d in unique_req if d not in allowed]
        return authorized, denied

    def count_legacy_unowned(self) -> int:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM rag.documents WHERE owner_user_id IS NULL;"
            ).fetchone()
        return int(row["cnt"] if isinstance(row, dict) else row[0])

    def list_documents(
        self,
        category: Optional[str] = None,
        search: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
        owner_user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> List[DocumentMetadata]:
        validated_auth = self._validate_owner_auth(auth_context, owner_user_id)
        sql = "SELECT * FROM rag.documents WHERE is_orphan = FALSE"
        params: List[Any] = []

        if owner_user_id is not None:
            sql += " AND owner_user_id IS NOT NULL AND owner_user_id = %s"
            params.append(owner_user_id)
        if session_id is not None:
            sql += " AND session_id = %s"
            params.append(session_id)
        if category and category.lower() != "all":
            sql += " AND category = %s"
            params.append(category.lower())
        if search and search.strip():
            sql += " AND (original_filename ILIKE %s OR document_id ILIKE %s)"
            term = f"%{search.strip()}%"
            params.extend([term, term])

        sql += " ORDER BY upload_timestamp DESC LIMIT %s OFFSET %s;"
        params.extend([int(limit), int(offset)])
        with self.db.transaction(auth_context=validated_auth) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_document_metadata(dict(r)) for r in rows]

    def count_total(self, *, auth_context: Optional[TrustedAuthContext] = None) -> int:
        validated_auth = self._validate_owner_auth(auth_context)
        with self.db.transaction(auth_context=validated_auth) as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM rag.documents WHERE is_orphan = FALSE;"
            ).fetchone()
        return int(row["cnt"] if isinstance(row, dict) else row[0])

    def count_by_category(self, *, auth_context: Optional[TrustedAuthContext] = None) -> Dict[str, int]:
        validated_auth = self._validate_owner_auth(auth_context)
        counts = {"documents": 0, "images": 0, "videos": 0, "audio": 0}
        with self.db.transaction(auth_context=validated_auth) as conn:
            rows = conn.execute(
                """
                SELECT category, COUNT(*) AS cnt
                FROM rag.documents
                WHERE is_orphan = FALSE
                GROUP BY category;
                """
            ).fetchall()
        for row in rows:
            counts[str(row["category"])] = int(row["cnt"])
        return counts

    def get_total_storage_bytes(self, *, auth_context: Optional[TrustedAuthContext] = None) -> int:
        validated_auth = self._validate_owner_auth(auth_context)
        with self.db.transaction(auth_context=validated_auth) as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(file_size_bytes), 0) AS total FROM rag.documents WHERE is_orphan = FALSE;"
            ).fetchone()
        return int(row["total"] if isinstance(row, dict) else row[0])

    # ------------------------------------------------------------------
    # Chunk metadata persistence helpers
    # ------------------------------------------------------------------

    def save_chunks(
        self,
        document_id: str,
        chunks: List[Dict[str, Any]],
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> bool:
        if not chunks:
            return False
        validated_auth = self._validate_owner_auth(auth_context)
        if validated_auth is not None:
            for c in chunks:
                c_owner = c.get("owner_user_id")
                if c_owner is not None and str(c_owner) != validated_auth.user_id:
                    raise AuthorizationError(
                        f"Chunk owner '{c_owner}' does not match verified caller '{validated_auth.user_id}'."
                    )
        with self.db.transaction(auth_context=validated_auth) as conn:
            conn.execute(
                "DELETE FROM rag.document_chunks WHERE document_id = %s;",
                (document_id,),
            )
            sql = """
                INSERT INTO rag.document_chunks (
                    chunk_id, document_id, collection_name, chunk_index, total_chunks,
                    text, text_sha256, page_number, estimated_tokens, category,
                    file_type, filename, source_type, owner_user_id, session_id,
                    visibility, metadata_json, embedding
                ) VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s::jsonb, NULL
                )
                ON CONFLICT (chunk_id) DO UPDATE SET
                    chunk_index = EXCLUDED.chunk_index,
                    total_chunks = EXCLUDED.total_chunks,
                    text = EXCLUDED.text,
                    text_sha256 = EXCLUDED.text_sha256,
                    page_number = EXCLUDED.page_number,
                    estimated_tokens = EXCLUDED.estimated_tokens,
                    metadata_json = EXCLUDED.metadata_json;
            """
            for idx, c in enumerate(chunks):
                chunk_idx = int(c.get("chunk_index", idx))
                chunk_id = str(c.get("chunk_id") or f"{document_id}_chunk_{chunk_idx}")
                text = str(c.get("text", ""))
                text_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
                meta_copy = {k: v for k, v in c.items() if k not in ("text", "embedding")}
                cat = str(c.get("category") or "documents")
                if cat not in ("documents", "images", "videos", "audio", "other"):
                    cat = "other"
                conn.execute(
                    sql,
                    (
                        chunk_id,
                        document_id,
                        self.collection_name,
                        chunk_idx,
                        max(1, int(c.get("total_chunks", len(chunks)))),
                        text,
                        text_sha,
                        int(c.get("page_number") or 0),
                        max(0, int(c.get("estimated_tokens", 0) or 0)),
                        cat,
                        str(c.get("file_type") or ""),
                        str(c.get("filename") or ""),
                        str(c.get("source_type") or "uploaded_document"),
                        c.get("owner_user_id"),
                        c.get("session_id"),
                        str(c.get("visibility") or "private"),
                        json.dumps(meta_copy, ensure_ascii=False),
                    ),
                )
        return True

    def get_chunks(
        self,
        document_id: str,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> List[Dict[str, Any]]:
        validated_auth = self._validate_owner_auth(auth_context)
        with self.db.transaction(auth_context=validated_auth) as conn:
            rows = conn.execute(
                """
                SELECT chunk_id, document_id, chunk_index, text, page_number,
                       estimated_tokens, created_at, metadata_json
                FROM rag.document_chunks
                WHERE document_id = %s
                ORDER BY chunk_index ASC;
                """,
                (document_id,),
            ).fetchall()
        results: List[Dict[str, Any]] = []
        for r in rows:
            created = r.get("created_at")
            item: Dict[str, Any] = {
                "chunk_id": r["chunk_id"],
                "document_id": r["document_id"],
                "chunk_index": int(r["chunk_index"]),
                "text": r["text"],
                "page_number": int(r["page_number"]),
                "estimated_tokens": int(r["estimated_tokens"]),
                "created_at": created.isoformat() if hasattr(created, "isoformat") else str(created),
            }
            extra = r.get("metadata_json")
            if isinstance(extra, str):
                extra = json.loads(extra) if extra else {}
            if isinstance(extra, dict):
                item.update(extra)
            results.append(item)
        return results

    def delete_chunks(
        self,
        document_id: str,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> int:
        validated_auth = self._validate_owner_auth(auth_context)
        with self.db.transaction(auth_context=validated_auth) as conn:
            cur = conn.execute(
                "DELETE FROM rag.document_chunks WHERE document_id = %s;",
                (document_id,),
            )
            return int(getattr(cur, "rowcount", 0) or 0)

    def count_chunks(
        self,
        document_id: Optional[str] = None,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> int:
        validated_auth = self._validate_owner_auth(auth_context)
        with self.db.transaction(auth_context=validated_auth) as conn:
            if document_id:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM rag.document_chunks WHERE document_id = %s;",
                    (document_id,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM rag.document_chunks;"
                ).fetchone()
        return int(row["cnt"] if isinstance(row, dict) else row[0])

    def delete(
        self,
        document_id: str,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> bool:
        validated_auth = self._validate_owner_auth(auth_context)
        with self.db.transaction(auth_context=validated_auth) as conn:
            cur_chk = conn.execute(
                "DELETE FROM rag.document_chunks WHERE document_id = %s;",
                (document_id,),
            )
            cur_ext = conn.execute(
                "DELETE FROM rag.document_extractions WHERE document_id = %s;",
                (document_id,),
            )
            cur_doc = conn.execute(
                "DELETE FROM rag.documents WHERE document_id = %s;",
                (document_id,),
            )
            return (
                int(getattr(cur_doc, "rowcount", 0) or 0) > 0
                or int(getattr(cur_ext, "rowcount", 0) or 0) > 0
                or int(getattr(cur_chk, "rowcount", 0) or 0) > 0
            )


class PostgresWebCacheManager:
    """PostgreSQL drop-in persistence backend for W1.2a isolated `web_cache_entries`."""

    def __init__(self, *, db: Optional[PostgresConnectionManager] = None) -> None:
        self.db = db or PostgresConnectionManager()

    @staticmethod
    def _utc_now(now: Optional[datetime] = None) -> datetime:
        if now is None:
            return datetime.now(timezone.utc)
        if now.tzinfo is None:
            return now.replace(tzinfo=timezone.utc)
        return now.astimezone(timezone.utc)

    @staticmethod
    def _row_to_entry(row: Dict[str, Any]):
        from backend.retrieval.web_cache import CachedWebEntry

        chunks = row.get("chunks_json")
        if isinstance(chunks, str):
            chunks = json.loads(chunks or "[]")
        if not isinstance(chunks, list):
            chunks = []
        meta = row.get("source_metadata_json")
        if isinstance(meta, str):
            meta = json.loads(meta or "{}")
        if not isinstance(meta, dict):
            meta = {}
        raw_cat = str(row.get("ttl_category") or "static")
        ttl_cat: TTLCategory = raw_cat if raw_cat in ("static", "events", "latest") else "static"  # type: ignore[assignment]

        def _iso(v: Any) -> Optional[str]:
            if v is None:
                return None
            return v.isoformat() if hasattr(v, "isoformat") else str(v)

        return CachedWebEntry(
            canonical_url=str(row["canonical_url"]),
            hostname=str(row["hostname"]),
            page_title=str(row.get("page_title") or ""),
            extracted_text=str(row.get("extracted_text") or ""),
            chunks=chunks,
            content_sha256=str(row.get("content_sha256") or ""),
            published_at=_iso(row.get("published_at")),
            etag=row.get("etag"),
            last_modified=row.get("last_modified"),
            fetched_at=_iso(row.get("fetched_at")) or "",
            expires_at=_iso(row.get("expires_at")) or "",
            http_status=int(row["http_status"]),
            validation_status=str(row["validation_status"]),
            ttl_category=ttl_cat,
            source_metadata=meta,
        )

    def get(
        self,
        canonical_url: str,
        *,
        now: Optional[datetime] = None,
        ttl_override_seconds: Optional[int] = None,
    ):
        from backend.retrieval.web_cache import CacheLookupResult

        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM rag.web_cache_entries WHERE canonical_url = %s LIMIT 1;",
                (canonical_url,),
            ).fetchone()
        if not row:
            return None
        entry = self._row_to_entry(dict(row))
        if entry.validation_status != "valid" or not entry.chunks:
            return None

        ref_now = self._utc_now(now)
        fetched_dt = datetime.fromisoformat(entry.fetched_at)
        if fetched_dt.tzinfo is None:
            fetched_dt = fetched_dt.replace(tzinfo=timezone.utc)
        expires_dt = datetime.fromisoformat(entry.expires_at)
        if expires_dt.tzinfo is None:
            expires_dt = expires_dt.replace(tzinfo=timezone.utc)
        if ttl_override_seconds is not None:
            effective_exp = min(
                expires_dt, fetched_dt + timedelta(seconds=max(1, int(ttl_override_seconds)))
            )
        else:
            effective_exp = expires_dt
        return CacheLookupResult(entry=entry, is_expired=(ref_now >= effective_exp))

    def put_validated(
        self,
        *,
        canonical_url: str,
        hostname: str,
        page_title: str,
        extracted_text: str,
        chunks: List[Dict[str, Any]],
        content_sha256: str,
        published_at: Optional[str] = None,
        etag: Optional[str] = None,
        last_modified: Optional[str] = None,
        http_status: int = 200,
        ttl_category: TTLCategory = "static",
        ttl_seconds: Optional[int] = None,
        now: Optional[datetime] = None,
        source_metadata: Optional[Dict[str, Any]] = None,
    ):
        ref_now = self._utc_now(now)
        effective_ttl = (
            max(1, int(ttl_seconds))
            if ttl_seconds is not None
            else resolve_ttl_seconds(ttl_category)
        )
        fetched_iso = ref_now.isoformat()
        expires_iso = (ref_now + timedelta(seconds=effective_ttl)).isoformat()

        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO rag.web_cache_entries (
                    canonical_url, hostname, page_title, extracted_text, chunks_json,
                    content_sha256, published_at, etag, last_modified, fetched_at,
                    expires_at, http_status, validation_status, ttl_category, source_metadata_json
                ) VALUES (
                    %s, %s, %s, %s, %s::jsonb,
                    %s, %s::timestamptz, %s, %s, %s::timestamptz,
                    %s::timestamptz, %s, 'valid', %s, %s::jsonb
                )
                ON CONFLICT (canonical_url) DO UPDATE SET
                    hostname = EXCLUDED.hostname,
                    page_title = EXCLUDED.page_title,
                    extracted_text = EXCLUDED.extracted_text,
                    chunks_json = EXCLUDED.chunks_json,
                    content_sha256 = EXCLUDED.content_sha256,
                    published_at = EXCLUDED.published_at,
                    etag = EXCLUDED.etag,
                    last_modified = EXCLUDED.last_modified,
                    fetched_at = EXCLUDED.fetched_at,
                    expires_at = EXCLUDED.expires_at,
                    http_status = EXCLUDED.http_status,
                    validation_status = 'valid',
                    ttl_category = EXCLUDED.ttl_category,
                    source_metadata_json = EXCLUDED.source_metadata_json,
                    updated_at = NOW();
                """,
                (
                    canonical_url,
                    hostname,
                    page_title,
                    extracted_text,
                    json.dumps(chunks, ensure_ascii=False),
                    content_sha256,
                    published_at,
                    etag,
                    last_modified,
                    fetched_iso,
                    expires_iso,
                    int(http_status),
                    ttl_category,
                    json.dumps(source_metadata or {}, ensure_ascii=False),
                ),
            )
            row = conn.execute(
                "SELECT * FROM rag.web_cache_entries WHERE canonical_url = %s LIMIT 1;",
                (canonical_url,),
            ).fetchone()
        return self._row_to_entry(dict(row))

    def count(self) -> int:
        with self.db.transaction() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM rag.web_cache_entries;").fetchone()
        return int(row["cnt"] if isinstance(row, dict) else row[0])

    def delete(self, canonical_url: str) -> int:
        with self.db.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM rag.web_cache_entries WHERE canonical_url = %s;",
                (canonical_url,),
            )
            return int(getattr(cur, "rowcount", 0) or 0)

    def refresh_from_not_modified(
        self,
        canonical_url: str,
        *,
        ttl_category: Optional[TTLCategory] = None,
        ttl_seconds: Optional[int] = None,
        etag: Optional[str] = None,
        last_modified: Optional[str] = None,
        now: Optional[datetime] = None,
    ):
        from backend.retrieval.web_cache import CachedWebEntry

        existing = self.get(canonical_url, now=now)
        if existing is None:
            return None
        entry = existing.entry
        ref_now = self._utc_now(now)
        cat = ttl_category or entry.ttl_category
        eff_ttl = (
            max(1, int(ttl_seconds))
            if ttl_seconds is not None
            else resolve_ttl_seconds(cat)
        )
        new_fetched = ref_now.isoformat()
        new_expires = (ref_now + timedelta(seconds=eff_ttl)).isoformat()
        new_etag = etag if etag else entry.etag
        new_lm = last_modified if last_modified else entry.last_modified

        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE rag.web_cache_entries
                SET fetched_at = %s::timestamptz,
                    expires_at = %s::timestamptz,
                    etag = %s,
                    last_modified = %s,
                    ttl_category = %s,
                    http_status = 200,
                    updated_at = NOW()
                WHERE canonical_url = %s;
                """,
                (new_fetched, new_expires, new_etag, new_lm, cat, canonical_url),
            )
        return CachedWebEntry(
            canonical_url=entry.canonical_url,
            hostname=entry.hostname,
            page_title=entry.page_title,
            extracted_text=entry.extracted_text,
            chunks=entry.chunks,
            content_sha256=entry.content_sha256,
            published_at=entry.published_at,
            etag=new_etag,
            last_modified=new_lm,
            fetched_at=new_fetched,
            expires_at=new_expires,
            http_status=200,
            validation_status=entry.validation_status,
            ttl_category=cat,
            source_metadata=entry.source_metadata,
        )
