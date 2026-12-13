"""
Metadata management engine for the RAG document ingestion pipeline.
Provides persistent storage, retrieval, indexing, duplicate detection,
and aggregation using SQLite.

Two tables are managed here:
  - document_metadata : file-level record (upload status, hashes, paths).
  - document_extraction: extracted text payload persisted as JSON alongside
    summary statistics. Query modules access extraction via get_extraction().
"""

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from backend.config import METADATA_DB_PATH
from backend.ingestion.models import DocumentMetadata

logger = logging.getLogger("rag.metadata")


class MetadataManager:
    """Manages persistent metadata storage (SQLite legacy or PostgreSQL cutover)."""

    def __new__(
        cls,
        db_path: Optional[Union[str, Path]] = None,
        *,
        storage_backend: Optional[str] = None,
        pg_db: Optional[Any] = None,
        collection_name: Optional[str] = None,
    ):
        from backend.storage.factory import resolve_storage_backend

        backend = resolve_storage_backend(
            storage_backend,
            has_legacy_override=(db_path is not None),
            has_pg_override=(pg_db is not None),
        )
        if backend == "postgres_pgvector":
            from backend.storage.postgres_metadata import PostgresMetadataManager

            return PostgresMetadataManager(db=pg_db, collection_name=collection_name)
        return super().__new__(cls)

    def __init__(
        self,
        db_path: Optional[Union[str, Path]] = None,
        *,
        storage_backend: Optional[str] = None,
        pg_db: Optional[Any] = None,
        collection_name: Optional[str] = None,
    ):
        self.db_path = Path(db_path or METADATA_DB_PATH).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        """Returns a configured SQLite connection."""
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        # Enable WAL mode for better concurrency and integrity
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
        except Exception:
            pass
        return conn

    def _init_db(self) -> None:
        """Initializes tables and indexes if they do not exist."""
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS document_metadata (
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
                    metadata_json TEXT,
                    owner_user_id TEXT,
                    session_id TEXT,
                    visibility TEXT NOT NULL DEFAULT 'private'
                );
                """
            )
            # Create indexes for efficient querying and instant lookup
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_doc_hash ON document_metadata(sha256_hash);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_doc_cat ON document_metadata(category);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_doc_timestamp ON document_metadata(upload_timestamp DESC);"
            )

            # Schema version tracking table for idempotent Phase 8+ migrations
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    description TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                );
                """
            )

            # Extraction persistence table (created alongside document_metadata
            # so the same DB file covers both upload and extraction state).
            # Merged schema: HEAD columns + origin/main error_message column.
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS document_extraction (
                    document_id       TEXT PRIMARY KEY,
                    file_type         TEXT NOT NULL DEFAULT '',
                    raw_text          TEXT NOT NULL DEFAULT '',
                    char_count        INTEGER NOT NULL DEFAULT 0,
                    word_count        INTEGER NOT NULL DEFAULT 0,
                    page_count        INTEGER NOT NULL DEFAULT 0,
                    extraction_status TEXT NOT NULL DEFAULT 'success',
                    extracted_at      TEXT NOT NULL,
                    payload_json      TEXT,
                    error_message     TEXT
                );
                """
            )
            # Two indexes: one for fast ID look-up, one for status-based queries
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ext_id ON document_extraction(document_id);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ext_status ON document_extraction(extraction_status);"
            )

            # Processed chunks persistence table
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS document_chunks (
                    chunk_id          TEXT PRIMARY KEY,
                    document_id       TEXT NOT NULL,
                    chunk_index       INTEGER NOT NULL,
                    text              TEXT NOT NULL,
                    page_number       INTEGER DEFAULT 0,
                    estimated_tokens  INTEGER DEFAULT 0,
                    created_at        TEXT NOT NULL,
                    metadata_json     TEXT
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunk_doc_id ON document_chunks(document_id);"
            )
            conn.commit()

        self._migrate_schema()

    def _migrate_schema(self) -> None:
        """
        Applies non-destructive, idempotent schema migrations preserving all
        existing rows, extraction records, and chunks (legacy rows keep owner_user_id=NULL).
        """
        with self._get_connection() as conn:
            ext_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(document_extraction);").fetchall()
            }
            if "error_message" not in ext_cols:
                conn.execute(
                    "ALTER TABLE document_extraction ADD COLUMN error_message TEXT;"
                )
                logger.info("DB migration: added error_message column to document_extraction.")

            doc_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(document_metadata);").fetchall()
            }
            if "owner_user_id" not in doc_cols:
                conn.execute("ALTER TABLE document_metadata ADD COLUMN owner_user_id TEXT;")
                logger.info("DB migration: added owner_user_id column to document_metadata.")
            if "session_id" not in doc_cols:
                conn.execute("ALTER TABLE document_metadata ADD COLUMN session_id TEXT;")
                logger.info("DB migration: added session_id column to document_metadata.")
            if "visibility" not in doc_cols:
                conn.execute(
                    "ALTER TABLE document_metadata ADD COLUMN visibility TEXT NOT NULL DEFAULT 'private';"
                )
                logger.info("DB migration: added visibility column to document_metadata.")

            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_doc_owner ON document_metadata(owner_user_id);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_doc_owner_hash ON document_metadata(owner_user_id, sha256_hash);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_doc_owner_session ON document_metadata(owner_user_id, session_id);"
            )

            # Verify no conflicting owned duplicates exist before enforcing partial unique index.
            dup_owned = conn.execute(
                """
                SELECT owner_user_id, sha256_hash, COUNT(*) AS cnt
                FROM document_metadata
                WHERE owner_user_id IS NOT NULL
                GROUP BY owner_user_id, sha256_hash
                HAVING cnt > 1
                LIMIT 1;
                """
            ).fetchone()
            if dup_owned is not None:
                raise sqlite3.IntegrityError(
                    "Cannot create partial unique index uq_doc_owner_hash: duplicate "
                    f"(owner_user_id={dup_owned['owner_user_id']!r}, sha256_hash={dup_owned['sha256_hash']!r}) rows exist."
                )

            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS uq_doc_owner_hash
                ON document_metadata(owner_user_id, sha256_hash)
                WHERE owner_user_id IS NOT NULL;
                """
            )
            now_iso = datetime.now(timezone.utc).isoformat()
            conn.execute(
                """
                INSERT OR IGNORE INTO schema_migrations (version, description, applied_at)
                VALUES (?, ?, ?);
                """,
                (
                    1,
                    "Baseline Phase 1-5 document, extraction, and chunk schema",
                    now_iso,
                ),
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO schema_migrations (version, description, applied_at)
                VALUES (?, ?, ?);
                """,
                (
                    2,
                    "Phase 8 ownership columns (owner_user_id, session_id, visibility) and partial unique index uq_doc_owner_hash",
                    now_iso,
                ),
            )
            conn.commit()

    def get_schema_version(self) -> int:
        """Returns the highest applied schema migration version."""
        with self._get_connection() as conn:
            row = conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations;").fetchone()
            return int(row[0]) if row else 0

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
    ) -> bool:
        """
        Persist the full extraction payload for a document.

        Accepts two calling conventions to stay compatible with both pipeline
        versions that emerged from the merge:

          HEAD style   : save_extraction(doc_id, extraction_dict, extraction_status="success")
          origin/main  : save_extraction(doc_id, "success", extracted_content=res, error_message=err)

        The payload is stored as JSON in `payload_json`.  Key statistics
        (raw_text, char_count, word_count, page_count) are promoted to
        dedicated columns so they can be queried without deserialising JSON.

        Returns True on success.
        """
        # Detect calling convention:
        #   origin/main style : save_extraction(doc_id, "success", extracted_content=res)
        #                       second arg is the status string
        #   HEAD style        : save_extraction(doc_id, extraction_dict, extraction_status="success")
        #                       second arg is the dict
        #   keyword-only      : save_extraction(document_id=doc_id, extraction_status="success",
        #                                       extracted_content=res)
        #                       extraction is None; status comes from extraction_status kwarg
        if extraction is None:
            # Keyword-only call: use extraction_status kwarg + extracted_content kwarg
            effective_status = extraction_status
            effective_dict = extracted_content or {}
        elif isinstance(extraction, str):
            # origin/main style: second arg is the status string
            effective_status = extraction
            effective_dict = extracted_content or {}
        else:
            # HEAD style: second arg is the extraction dict
            effective_status = extraction_status
            effective_dict = extraction

        effective_dict = effective_dict or {}
        file_type   = effective_dict.get("file_type", "")
        raw_text    = effective_dict.get("raw_text", "")
        char_count  = effective_dict.get("char_count", len(raw_text) if raw_text else 0)
        word_count  = effective_dict.get("word_count", len(raw_text.split()) if raw_text else 0)
        page_count  = effective_dict.get("total_pages", 1 if file_type not in ("pdf", "") else 0)
        ts = extracted_at or datetime.now(timezone.utc).isoformat()

        try:
            payload = json.dumps(effective_dict, ensure_ascii=False) if effective_dict else None
        except Exception:
            payload = None

        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO document_extraction (
                    document_id, file_type, raw_text, char_count, word_count,
                    page_count, extraction_status, extracted_at, payload_json, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    document_id,
                    file_type,
                    raw_text,
                    char_count,
                    word_count,
                    page_count,
                    effective_status,
                    ts,
                    payload,
                    error_message,
                ),
            )
            conn.commit()
        logger.info(
            "Extraction saved: doc_id=%s file_type=%s status=%s chars=%d words=%d",
            document_id, file_type, effective_status, char_count, word_count,
        )
        return True

    def get_extraction(self, document_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve the persisted extraction payload for a document.

        Returns the full deserialized dict (as returned by extract_text())
        or None if no extraction record exists yet.
        """
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT payload_json, extraction_status FROM document_extraction "
                "WHERE document_id = ? LIMIT 1;",
                (document_id,),
            )
            row = cursor.fetchone()
            if row and row["payload_json"]:
                try:
                    return json.loads(row["payload_json"])
                except Exception:
                    return None
        return None

    def extraction_exists(self, document_id: str) -> bool:
        """Returns True when a successful extraction record is stored."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT 1 FROM document_extraction "
                "WHERE document_id = ? AND extraction_status = 'success' LIMIT 1;",
                (document_id,),
            )
            return cursor.fetchone() is not None

    def get_extraction_stats(self, document_id: str) -> Optional[Dict[str, Any]]:
        """
        Returns lightweight extraction statistics (no raw_text) for a document.
        Useful for dashboard display without loading full text into memory.
        """
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT file_type, char_count, word_count, page_count, "
                "extraction_status, extracted_at, error_message "
                "FROM document_extraction WHERE document_id = ? LIMIT 1;",
                (document_id,),
            )
            row = cursor.fetchone()
            if row:
                return dict(row)
        return None

    def delete_extraction(self, document_id: str) -> bool:
        """Deletes the extraction record for a document."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM document_extraction WHERE document_id = ?;",
                (document_id,),
            )
            conn.commit()
            return cursor.rowcount > 0

    def save(self, metadata: DocumentMetadata) -> bool:
        """
        Inserts or updates a document metadata record safely using
        ON CONFLICT(document_id) DO UPDATE (never silent INSERT OR REPLACE deletion).
        Returns True on success; raises sqlite3.IntegrityError if an owned
        (owner_user_id, sha256_hash) conflict occurs with a different document_id.
        """
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO document_metadata (
                    document_id,
                    original_filename,
                    safe_filename,
                    category,
                    file_type,
                    mime_type,
                    file_size_bytes,
                    sha256_hash,
                    storage_path,
                    upload_timestamp,
                    status,
                    metadata_json,
                    owner_user_id,
                    session_id,
                    visibility
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    original_filename = excluded.original_filename,
                    safe_filename = excluded.safe_filename,
                    category = excluded.category,
                    file_type = excluded.file_type,
                    mime_type = excluded.mime_type,
                    file_size_bytes = excluded.file_size_bytes,
                    sha256_hash = excluded.sha256_hash,
                    storage_path = excluded.storage_path,
                    upload_timestamp = excluded.upload_timestamp,
                    status = excluded.status,
                    metadata_json = excluded.metadata_json,
                    owner_user_id = COALESCE(excluded.owner_user_id, document_metadata.owner_user_id),
                    session_id = COALESCE(excluded.session_id, document_metadata.session_id),
                    visibility = excluded.visibility;
                """,
                (
                    metadata.document_id,
                    metadata.original_filename,
                    metadata.safe_filename,
                    metadata.category,
                    metadata.file_type,
                    metadata.mime_type,
                    metadata.file_size_bytes,
                    metadata.sha256_hash,
                    metadata.storage_path,
                    metadata.upload_timestamp,
                    metadata.status,
                    metadata.metadata_json or json.dumps({}),
                    metadata.owner_user_id,
                    metadata.session_id,
                    metadata.visibility or "private",
                ),
            )
            conn.commit()
            return True

    def claim_document_atomic(
        self, metadata: DocumentMetadata
    ) -> Tuple[DocumentMetadata, bool]:
        """
        Atomically claims ownership of a new (owner_user_id, sha256_hash) upload
        inside an explicit BEGIN IMMEDIATE transaction.

        Returns:
            (claimed_or_existing_metadata, is_new_claim)
            When is_new_claim is False, returns the already-persisted matching
            DocumentMetadata for that owner (or legacy unowned scope) without
            replacing existing document_id or orphaning chunks/vectors.
        """
        conn = self._get_connection()
        conn.isolation_level = None
        try:
            conn.execute("BEGIN IMMEDIATE;")
            if metadata.owner_user_id is not None:
                row = conn.execute(
                    """
                    SELECT * FROM document_metadata
                    WHERE owner_user_id = ? AND sha256_hash = ?
                    LIMIT 1;
                    """,
                    (metadata.owner_user_id, metadata.sha256_hash),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM document_metadata
                    WHERE owner_user_id IS NULL AND sha256_hash = ?
                    LIMIT 1;
                    """,
                    (metadata.sha256_hash,),
                ).fetchone()

            if row is not None:
                conn.execute("ROLLBACK;")
                return DocumentMetadata(**dict(row)), False

            try:
                conn.execute(
                    """
                    INSERT INTO document_metadata (
                        document_id,
                        original_filename,
                        safe_filename,
                        category,
                        file_type,
                        mime_type,
                        file_size_bytes,
                        sha256_hash,
                        storage_path,
                        upload_timestamp,
                        status,
                        metadata_json,
                        owner_user_id,
                        session_id,
                        visibility
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        metadata.document_id,
                        metadata.original_filename,
                        metadata.safe_filename,
                        metadata.category,
                        metadata.file_type,
                        metadata.mime_type,
                        metadata.file_size_bytes,
                        metadata.sha256_hash,
                        metadata.storage_path,
                        metadata.upload_timestamp,
                        metadata.status,
                        metadata.metadata_json or json.dumps({}),
                        metadata.owner_user_id,
                        metadata.session_id,
                        metadata.visibility or "private",
                    ),
                )
                conn.execute("COMMIT;")
                return metadata, True
            except sqlite3.IntegrityError:
                conn.execute("ROLLBACK;")
                if metadata.owner_user_id is not None:
                    winner = conn.execute(
                        """
                        SELECT * FROM document_metadata
                        WHERE owner_user_id = ? AND sha256_hash = ?
                        LIMIT 1;
                        """,
                        (metadata.owner_user_id, metadata.sha256_hash),
                    ).fetchone()
                    if winner is not None:
                        return DocumentMetadata(**dict(winner)), False
                raise
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def get_by_id(self, document_id: str) -> Optional[DocumentMetadata]:
        """Fetches metadata by document ID."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM document_metadata WHERE document_id = ? LIMIT 1;",
                (document_id,),
            )
            row = cursor.fetchone()
            if row:
                return DocumentMetadata(**dict(row))
        return None

    def get_by_hash(
        self,
        sha256_hash: str,
        owner_user_id: Optional[str] = None,
        legacy_unowned_only: bool = False,
    ) -> Optional[DocumentMetadata]:
        """
        Fetches an existing document record matching the provided SHA-256 hash.

        - When `owner_user_id` is supplied, deduplication is strictly scoped to
          that authenticated owner (`owner_user_id = ?`).
        - When `legacy_unowned_only=True`, restricts to unowned rows
          (`owner_user_id IS NULL`) so legacy checks never leak owned documents.
        - Otherwise falls back to legacy unfiltered hash lookup for direct unit checks.
        """
        with self._get_connection() as conn:
            if owner_user_id is not None:
                cursor = conn.execute(
                    """
                    SELECT * FROM document_metadata
                    WHERE owner_user_id = ? AND sha256_hash = ?
                    LIMIT 1;
                    """,
                    (owner_user_id, sha256_hash),
                )
            elif legacy_unowned_only:
                cursor = conn.execute(
                    """
                    SELECT * FROM document_metadata
                    WHERE owner_user_id IS NULL AND sha256_hash = ?
                    LIMIT 1;
                    """,
                    (sha256_hash,),
                )
            else:
                cursor = conn.execute(
                    "SELECT * FROM document_metadata WHERE sha256_hash = ? LIMIT 1;",
                    (sha256_hash,),
                )
            row = cursor.fetchone()
            if row:
                return DocumentMetadata(**dict(row))
        return None

    def list_authorized_document_ids(
        self,
        owner_user_id: str,
        session_id: Optional[str] = None,
        requested_document_ids: Optional[Sequence[str]] = None,
    ) -> List[str]:
        """
        Returns strictly owner-verified document_ids from SQLite.
        Legacy ownerless rows (owner_user_id IS NULL) are never returned.
        """
        clean_uid = (owner_user_id or "").strip()
        if not clean_uid:
            return []

        query = (
            "SELECT document_id FROM document_metadata "
            "WHERE owner_user_id IS NOT NULL AND owner_user_id = ?"
        )
        params: list = [clean_uid]

        if session_id and session_id.strip():
            query += " AND session_id = ?"
            params.append(session_id.strip())

        if requested_document_ids is not None:
            clean_ids = [d.strip() for d in requested_document_ids if d and d.strip()]
            if not clean_ids:
                return []
            placeholders = ",".join("?" for _ in clean_ids)
            query += f" AND document_id IN ({placeholders})"
            params.extend(clean_ids)

        query += " ORDER BY upload_timestamp DESC;"
        with self._get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [str(r["document_id"]) for r in rows]

    def authorize_document_ids(
        self,
        owner_user_id: str,
        requested_document_ids: Sequence[str],
        session_id: Optional[str] = None,
    ) -> Tuple[List[str], List[str]]:
        """
        Validates each requested document ID against SQLite ownership/session scope.
        Returns (authorized_ids, denied_ids). Missing or unowned IDs appear in denied_ids.
        """
        unique_req = list(dict.fromkeys(d.strip() for d in requested_document_ids if d and d.strip()))
        if not unique_req:
            return [], []
        allowed = set(
            self.list_authorized_document_ids(
                owner_user_id=owner_user_id,
                session_id=session_id,
                requested_document_ids=unique_req,
            )
        )
        authorized = [d for d in unique_req if d in allowed]
        denied = [d for d in unique_req if d not in allowed]
        return authorized, denied

    def count_legacy_unowned(self) -> int:
        """Returns count of quarantined legacy records with owner_user_id IS NULL."""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM document_metadata WHERE owner_user_id IS NULL;"
            ).fetchone()
            return int(row[0]) if row else 0

    def list_documents(
        self,
        category: Optional[str] = None,
        search: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
        owner_user_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> List[DocumentMetadata]:
        """
        Returns a paginated list of documents with optional filtering by
        category, search term, owner_user_id, and session_id.
        """
        query = "SELECT * FROM document_metadata WHERE 1=1"
        params: list = []

        if owner_user_id is not None:
            query += " AND owner_user_id IS NOT NULL AND owner_user_id = ?"
            params.append(owner_user_id)

        if session_id is not None:
            query += " AND session_id = ?"
            params.append(session_id)

        if category and category.lower() != "all":
            query += " AND category = ?"
            params.append(category.lower())

        if search and search.strip():
            query += " AND (original_filename LIKE ? OR document_id LIKE ?)"
            term = f"%{search.strip()}%"
            params.extend([term, term])

        query += " ORDER BY upload_timestamp DESC LIMIT ? OFFSET ?;"
        params.extend([limit, offset])

        with self._get_connection() as conn:
            cursor = conn.execute(query, params)
            rows = cursor.fetchall()
            return [DocumentMetadata(**dict(row)) for row in rows]

    def count_total(self) -> int:
        """Returns the total number of ingested documents."""
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM document_metadata;")
            return cursor.fetchone()[0]

    def count_by_category(self) -> Dict[str, int]:
        """Returns document counts broken down by category."""
        counts = {"documents": 0, "images": 0, "videos": 0, "audio": 0}
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT category, COUNT(*) as count FROM document_metadata GROUP BY category;"
            )
            for row in cursor.fetchall():
                cat = row["category"]
                counts[cat] = row["count"]
        return counts

    def get_total_storage_bytes(self) -> int:
        """Returns total size in bytes of all stored documents."""
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT COALESCE(SUM(file_size_bytes), 0) FROM document_metadata;")
            return cursor.fetchone()[0]

    # ------------------------------------------------------------------
    # Chunks persistence helpers (Phase 4)
    # ------------------------------------------------------------------

    def save_chunks(self, document_id: str, chunks: List[Dict[str, Any]]) -> bool:
        """
        Persists preprocessed chunks for a document in SQLite.
        Replaces any prior chunks for this document to ensure idempotency.
        """
        if not chunks:
            return False

        now_iso = datetime.now(timezone.utc).isoformat()
        with self._get_connection() as conn:
            # Delete any existing chunks for this document first
            conn.execute("DELETE FROM document_chunks WHERE document_id = ?;", (document_id,))

            insert_rows = []
            for idx, c in enumerate(chunks):
                chunk_idx = c.get("chunk_index", idx)
                chunk_id = c.get("chunk_id", f"{document_id}_chunk_{chunk_idx}")
                text = c.get("text", "")
                page_no = c.get("page_number") or 0
                tokens = c.get("estimated_tokens", 0)

                # Store metadata payload without the heavy raw text to avoid duplication
                meta_copy = {k: v for k, v in c.items() if k not in ("text", "embedding")}
                meta_json = json.dumps(meta_copy, ensure_ascii=False)

                insert_rows.append((
                    chunk_id,
                    document_id,
                    chunk_idx,
                    text,
                    page_no,
                    tokens,
                    now_iso,
                    meta_json,
                ))

            conn.executemany(
                """
                INSERT OR REPLACE INTO document_chunks (
                    chunk_id, document_id, chunk_index, text, page_number,
                    estimated_tokens, created_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                insert_rows,
            )
            conn.commit()

        logger.info("Persisted %d chunks for doc_id=%s in SQLite.", len(chunks), document_id)
        return True

    def get_chunks(self, document_id: str) -> List[Dict[str, Any]]:
        """Retrieves persisted chunks for a document sorted by chunk_index."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT chunk_id, document_id, chunk_index, text, page_number,
                       estimated_tokens, created_at, metadata_json
                FROM document_chunks
                WHERE document_id = ?
                ORDER BY chunk_index ASC;
                """,
                (document_id,),
            )
            rows = cursor.fetchall()
            results = []
            for r in rows:
                item = {
                    "chunk_id": r["chunk_id"],
                    "document_id": r["document_id"],
                    "chunk_index": r["chunk_index"],
                    "text": r["text"],
                    "page_number": r["page_number"],
                    "estimated_tokens": r["estimated_tokens"],
                    "created_at": r["created_at"],
                }
                if r["metadata_json"]:
                    try:
                        extra = json.loads(r["metadata_json"])
                        item.update(extra)
                    except Exception:
                        pass
                results.append(item)
            return results

    def delete_chunks(self, document_id: str) -> int:
        """Deletes all persisted chunks for a document."""
        with self._get_connection() as conn:
            cursor = conn.execute("DELETE FROM document_chunks WHERE document_id = ?;", (document_id,))
            conn.commit()
            return cursor.rowcount

    def count_chunks(self, document_id: Optional[str] = None) -> int:
        """Returns total chunk count across all documents, or for a specific document."""
        with self._get_connection() as conn:
            if document_id:
                cursor = conn.execute("SELECT COUNT(*) FROM document_chunks WHERE document_id = ?;", (document_id,))
            else:
                cursor = conn.execute("SELECT COUNT(*) FROM document_chunks;")
            return cursor.fetchone()[0]

    def delete(self, document_id: str) -> bool:
        """Deletes document metadata, extraction records, and chunks by ID."""
        with self._get_connection() as conn:
            cur_chk = conn.execute(
                "DELETE FROM document_chunks WHERE document_id = ?;",
                (document_id,),
            )
            cur_ext = conn.execute(
                "DELETE FROM document_extraction WHERE document_id = ?;",
                (document_id,),
            )
            cur_doc = conn.execute(
                "DELETE FROM document_metadata WHERE document_id = ?;",
                (document_id,),
            )
            conn.commit()
            return (cur_doc.rowcount > 0) or (cur_ext.rowcount > 0) or (cur_chk.rowcount > 0)
