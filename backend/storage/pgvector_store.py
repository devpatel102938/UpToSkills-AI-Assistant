"""
pgvector Storage Adapter and Recursive Chroma-Compatible Metadata Filter Compiler.

Supports:
- Exact-baseline & HNSW-tunable cosine similarity search (`<=>`, vector_cosine_ops)
- Explicit similarity conversion (`similarity = 1.0 - cosine_distance`) matching ChromaDB
- Strict 384-dimension finite float vector validation (`all-MiniLM-L6-v2`)
- Full recursive Chroma `where` clause translation (`$eq`, `$ne`, `$in`, `$nin`,
  `$gt`, `$gte`, `$lt`, `$lte`, `$and`, `$or`) with parameterized SQL values
- Standalone `VectorStoreManager`-compatible API (`rag.document_chunks`)
- Curated KB backend support (`rag.kb_records`, `rag.kb_chunks`, `rag.kb_collection_manifests`)
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from backend import config as _cfg
from backend.ingestion.embeddings import EmbeddingService
from backend.retrieval.auth import AuthorizationError, TrustedAuthContext, validate_trusted_auth
from backend.storage.postgres_db import (
    DatabaseQueryError,
    PersistenceError,
    PostgresConnectionManager,
    validate_sql_identifier,
)

logger = logging.getLogger("rag.storage.pgvector")

_SAFE_META_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:-]{0,127}$")
_UNARY_COMPARATORS = frozenset({"$eq", "$ne", "$in", "$nin", "$gt", "$gte", "$lt", "$lte"})
_LOGICAL_OPS = frozenset({"$and", "$or"})

_DOC_TYPED_COLUMNS: Dict[str, str] = {
    "chunk_id": "chunk_id",
    "document_id": "document_id",
    "collection_name": "collection_name",
    "chunk_index": "chunk_index",
    "total_chunks": "total_chunks",
    "page_number": "page_number",
    "estimated_tokens": "estimated_tokens",
    "category": "category",
    "file_type": "file_type",
    "filename": "filename",
    "source_type": "source_type",
    "owner_user_id": "owner_user_id",
    "session_id": "session_id",
    "visibility": "visibility",
}

_KB_TYPED_COLUMNS: Dict[str, str] = {
    "chunk_id": "chunk_id",
    "record_id": "record_id",
    "collection_name": "collection_name",
    "chunk_index": "chunk_index",
    "chunks_in_record": "chunks_in_record",
    "product_id": "product_id",
    "product_key": "product_key",
    "product_name": "product_name",
    "record_title": "record_title",
    "section": "section",
    "section_type": "section_type",
    "source_url": "source_url",
    "status": "status",
    "verification_level": "verification_level",
    "route_only": "route_only",
    "interactions_pending": "interactions_pending",
    "privacy_checked": "privacy_checked",
    "kb_version": "kb_version",
}

_BOOL_COLUMNS = frozenset({"route_only", "interactions_pending", "privacy_checked"})
_INT_COLUMNS = frozenset({"chunk_index", "total_chunks", "chunks_in_record", "page_number", "estimated_tokens"})


def validate_embedding_vector(
    vector: Sequence[Any],
    *,
    expected_dim: Optional[int] = None,
) -> List[float]:
    """Validates an embedding vector's dimensionality and finiteness."""
    dim = int(expected_dim if expected_dim is not None else _cfg.EMBEDDING_DIMENSION)
    if vector is None or isinstance(vector, (str, bytes)):
        raise ValueError("Embedding vector must be a numeric sequence.")
    if hasattr(vector, "tolist"):
        vector = vector.tolist()
    if not isinstance(vector, (list, tuple)):
        vector = list(vector)
    if len(vector) != dim:
        raise ValueError(f"Embedding dimension mismatch: expected {dim}, got {len(vector)}.")
    cleaned: List[float] = []
    for idx, val in enumerate(vector):
        try:
            f = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-numeric embedding component at index {idx}: {val!r}") from exc
        if not math.isfinite(f):
            raise ValueError(f"Non-finite embedding component at index {idx}: {f!r}")
        cleaned.append(f)
    return cleaned


def format_pgvector_literal(
    vector: Sequence[Any],
    *,
    expected_dim: Optional[int] = None,
) -> str:
    """Formats a validated vector into pgvector literal syntax `[v1,v2,...]`."""
    vals = validate_embedding_vector(vector, expected_dim=expected_dim)
    return "[" + ",".join(f"{v:.8f}" if abs(v) >= 1e-8 else "0.0" for v in vals) + "]"


def _jsonb_scalar_text(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    return str(val)


def _normalize_typed_value(field: str, val: Any) -> Any:
    if val is None:
        return None
    if field in _BOOL_COLUMNS:
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            return bool(val)
        return str(val).strip().lower() in ("true", "1", "yes", "on")
    if field in _INT_COLUMNS:
        return int(val)
    return str(val) if not isinstance(val, (str, int, float, bool)) else val


def compile_where_clause(
    where: Optional[Mapping[str, Any]],
    *,
    typed_columns: Mapping[str, str],
    metadata_column: str = "metadata_json",
    table_alias: str = "",
) -> Tuple[str, List[Any]]:
    """
    Compiles a ChromaDB-compatible `where` filter dict into a parameterized SQL
    predicate string and bound parameter list. Supports `$eq`, `$ne`, `$in`, `$nin`,
    `$gt`, `$gte`, `$lt`, `$lte`, `$and`, `$or`, and implicit field equality.
    """
    if not where:
        return "TRUE", []
    if not isinstance(where, Mapping):
        raise ValueError(f"Filter 'where' must be a dict/mapping, got {type(where).__name__}.")

    prefix = f"{validate_sql_identifier(table_alias, kind='alias')}." if table_alias else ""
    meta_ref = f"{prefix}{validate_sql_identifier(metadata_column, kind='column')}"
    params: List[Any] = []

    def _compile_field(field: str, expr: Any) -> str:
        if not isinstance(field, str) or not _SAFE_META_KEY_RE.match(field):
            raise ValueError(f"Unsupported metadata filter key: {field!r}")
        if not isinstance(expr, Mapping):
            expr = {"$eq": expr}
        if not expr:
            raise ValueError(f"Empty operator dict for filter field {field!r}.")

        col_name = typed_columns.get(field)
        sub_clauses: List[str] = []

        for op, raw_val in expr.items():
            if op not in _UNARY_COMPARATORS:
                raise ValueError(f"Unsupported filter operator {op!r} for field {field!r}.")

            if col_name is not None:
                col_ref = f"{prefix}{validate_sql_identifier(col_name, kind='column')}"
                if op == "$eq":
                    if raw_val is None:
                        sub_clauses.append(f"{col_ref} IS NULL")
                    else:
                        sub_clauses.append(f"{col_ref} = %s")
                        params.append(_normalize_typed_value(col_name, raw_val))
                elif op == "$ne":
                    if raw_val is None:
                        sub_clauses.append(f"{col_ref} IS NOT NULL")
                    else:
                        sub_clauses.append(f"({col_ref} IS NULL OR {col_ref} <> %s)")
                        params.append(_normalize_typed_value(col_name, raw_val))
                elif op in ("$in", "$nin"):
                    if not isinstance(raw_val, (list, tuple, set)):
                        raise ValueError(f"Operator {op!r} requires a sequence for field {field!r}.")
                    vals = [_normalize_typed_value(col_name, v) for v in raw_val if v is not None]
                    if not vals:
                        sub_clauses.append("FALSE" if op == "$in" else "TRUE")
                    else:
                        placeholders = ", ".join("%s" for _ in vals)
                        if op == "$in":
                            sub_clauses.append(f"{col_ref} IN ({placeholders})")
                        else:
                            sub_clauses.append(f"({col_ref} IS NULL OR {col_ref} NOT IN ({placeholders}))")
                        params.extend(vals)
                else:
                    sql_op = {"$gt": ">", "$gte": ">=", "$lt": "<", "$lte": "<="}[op]
                    sub_clauses.append(f"{col_ref} {sql_op} %s")
                    params.append(_normalize_typed_value(col_name, raw_val))
            else:
                json_text = f"({meta_ref} ->> %s)"
                if op == "$eq":
                    if raw_val is None:
                        sub_clauses.append(f"{json_text} IS NULL")
                        params.append(field)
                    else:
                        sub_clauses.append(f"{json_text} = %s")
                        params.extend([field, _jsonb_scalar_text(raw_val)])
                elif op == "$ne":
                    if raw_val is None:
                        sub_clauses.append(f"{json_text} IS NOT NULL")
                        params.append(field)
                    else:
                        sub_clauses.append(f"({json_text} IS NULL OR {json_text} <> %s)")
                        params.extend([field, _jsonb_scalar_text(raw_val)])
                elif op in ("$in", "$nin"):
                    if not isinstance(raw_val, (list, tuple, set)):
                        raise ValueError(f"Operator {op!r} requires a sequence for field {field!r}.")
                    vals = [_jsonb_scalar_text(v) for v in raw_val if v is not None]
                    if not vals:
                        sub_clauses.append("FALSE" if op == "$in" else "TRUE")
                    else:
                        placeholders = ", ".join("%s" for _ in vals)
                        if op == "$in":
                            sub_clauses.append(f"{json_text} IN ({placeholders})")
                        else:
                            sub_clauses.append(f"({json_text} IS NULL OR {json_text} NOT IN ({placeholders}))")
                        params.append(field)
                        params.extend(vals)
                else:
                    sql_op = {"$gt": ">", "$gte": ">=", "$lt": "<", "$lte": "<="}[op]
                    num_val = float(raw_val)
                    sub_clauses.append(
                        f"({json_text} ~ '^-?[0-9]+(\\.[0-9]+)?$' AND ({json_text})::double precision {sql_op} %s)"
                    )
                    params.extend([field, field, num_val])

        return "(" + " AND ".join(sub_clauses) + ")" if len(sub_clauses) > 1 else sub_clauses[0]

    def _compile_node(node: Mapping[str, Any]) -> str:
        clauses: List[str] = []
        for key, value in node.items():
            if key in _LOGICAL_OPS:
                if not isinstance(value, (list, tuple)) or not value:
                    raise ValueError(f"Logical filter {key!r} requires a non-empty list.")
                joiner = " AND " if key == "$and" else " OR "
                sub = [_compile_node(child) for child in value]
                clauses.append("(" + joiner.join(sub) + ")")
            else:
                clauses.append(_compile_field(key, value))
        if not clauses:
            return "TRUE"
        return "(" + " AND ".join(clauses) + ")" if len(clauses) > 1 else clauses[0]

    return _compile_node(where), params


class PgVectorStoreManager:
    """
    PostgreSQL + pgvector replacement for ChromaDB `VectorStoreManager` (`uptoskills_rag`).
    Preserves all public methods, cosine distance semantics, ownership metadata,
    and standalone test ergonomics.
    """

    def __init__(
        self,
        *,
        db: Optional[PostgresConnectionManager] = None,
        collection_name: Optional[str] = None,
        embedding_service: Optional[EmbeddingService] = None,
        expected_dimension: Optional[int] = None,
        ef_search: Optional[int] = None,
    ) -> None:
        self.db = db or PostgresConnectionManager()
        self.collection_name = collection_name or _cfg.CHROMA_COLLECTION_NAME
        self._embedding_service = embedding_service
        self.expected_dimension = int(expected_dimension or _cfg.EMBEDDING_DIMENSION)
        self.ef_search = int(ef_search if ef_search is not None else _cfg.PGVECTOR_HNSW_EF_SEARCH)
        self.persist_dir = f"postgres://{self.db.config.schema}.{self.collection_name}"

    @property
    def embedding_service(self) -> EmbeddingService:
        if self._embedding_service is None:
            self._embedding_service = EmbeddingService()
        return self._embedding_service

    @staticmethod
    def generate_chunk_id(document_id: str, chunk_index: int) -> str:
        return f"{document_id}_chunk_{chunk_index}"

    @staticmethod
    def sanitize_metadata(meta: Dict[str, Any]) -> Dict[str, Union[str, int, float, bool]]:
        sanitized: Dict[str, Union[str, int, float, bool]] = {}
        for k, v in meta.items():
            if v is None:
                continue
            if isinstance(v, (str, int, float, bool)):
                sanitized[k] = v
            elif isinstance(v, (list, dict)):
                sanitized[k] = json.dumps(v)
            else:
                sanitized[k] = str(v)
        return sanitized

    def health_check(self) -> Dict[str, Any]:
        status = self.db.health_check()
        status["collection_name"] = self.collection_name
        status["backend"] = "postgres_pgvector"
        return status

    def add_chunks(
        self,
        document_id: Union[str, List[Dict[str, Any]]],
        chunks: Optional[List[Dict[str, Any]]] = None,
        embeddings: Optional[List[List[float]]] = None,
        owner_user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        visibility: str = "private",
        source_type: str = "uploaded_document",
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> int:
        validated_auth: Optional[TrustedAuthContext] = None
        if auth_context is not None:
            validated_auth = validate_trusted_auth(auth_context)
            if owner_user_id is not None and owner_user_id.strip() != validated_auth.user_id:
                raise AuthorizationError(
                    f"Caller '{validated_auth.user_id}' cannot index chunks owned by '{owner_user_id}'."
                )
            if owner_user_id is None:
                owner_user_id = validated_auth.user_id
        if isinstance(document_id, list):
            target_chunks = document_id
            target_doc_id = (
                str(target_chunks[0].get("document_id", "default_doc"))
                if target_chunks
                else "default_doc"
            )
        else:
            target_doc_id = str(document_id)
            target_chunks = chunks or []

        if not target_chunks:
            return 0

        valid_pairs: List[Tuple[Dict[str, Any], Optional[Sequence[Any]]]] = []
        for idx, chunk in enumerate(target_chunks):
            txt = chunk.get("text", "")
            if isinstance(txt, str) and txt.strip():
                emb = (
                    embeddings[idx]
                    if (embeddings is not None and len(embeddings) == len(target_chunks))
                    else chunk.get("embedding")
                )
                valid_pairs.append((chunk, emb))

        if not valid_pairs:
            return 0

        filtered_chunks = [c for c, _ in valid_pairs]
        if all(e is not None for _, e in valid_pairs):
            raw_embeddings = [e for _, e in valid_pairs if e is not None]
        else:
            raw_embeddings = self.embedding_service.embed_chunks(filtered_chunks)

        validated_literals = [
            format_pgvector_literal(vec, expected_dim=self.expected_dimension)
            for vec in raw_embeddings
        ]

        rows_to_upsert: List[Tuple[Any, ...]] = []
        parent_docs: Dict[str, Dict[str, Any]] = {}

        for idx, (chunk, vec_lit) in enumerate(zip(filtered_chunks, validated_literals)):
            chunk_text = str(chunk.get("text", ""))
            chunk_idx = int(chunk.get("chunk_index", idx))
            chunk_doc_id = str(chunk.get("document_id") or target_doc_id)
            chunk_id = str(chunk.get("chunk_id") or self.generate_chunk_id(chunk_doc_id, chunk_idx))
            total_chunks = int(chunk.get("total_chunks", len(filtered_chunks)))
            filename = str(chunk.get("filename", ""))
            file_type = str(chunk.get("file_type", ""))
            category = str(chunk.get("category", "documents"))
            if category not in ("documents", "images", "videos", "audio", "other"):
                category = "other"
            page_number = int(chunk.get("page_number") or 0)
            est_tokens = int(chunk.get("estimated_tokens", 0) or 0)
            eff_source = str(chunk.get("source_type") or source_type)
            eff_vis = str(chunk.get("visibility") or visibility or "private")
            eff_owner = (
                chunk.get("owner_user_id")
                if chunk.get("owner_user_id") is not None
                else owner_user_id
            )
            if validated_auth is not None and eff_owner is not None and str(eff_owner) != validated_auth.user_id:
                raise AuthorizationError(
                    f"Chunk owner '{eff_owner}' does not match verified caller '{validated_auth.user_id}'."
                )
            eff_session = (
                chunk.get("session_id")
                if chunk.get("session_id") is not None
                else session_id
            )

            raw_meta = {
                "document_id": chunk_doc_id,
                "chunk_id": chunk_id,
                "chunk_index": chunk_idx,
                "total_chunks": total_chunks,
                "filename": filename,
                "file_type": file_type,
                "category": category,
                "page_number": page_number,
                "estimated_tokens": est_tokens,
                "source_type": eff_source,
                "visibility": eff_vis,
            }
            if eff_owner is not None:
                raw_meta["owner_user_id"] = eff_owner
            if eff_session:
                raw_meta["session_id"] = eff_session
            for extra_k, extra_v in chunk.items():
                if extra_k not in raw_meta and extra_k not in ("text", "embedding"):
                    raw_meta[extra_k] = extra_v
            sanitized = self.sanitize_metadata(raw_meta)
            text_sha = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()

            parent_docs.setdefault(
                chunk_doc_id,
                {
                    "filename": filename or chunk_doc_id,
                    "category": category,
                    "file_type": file_type,
                    "owner_user_id": eff_owner,
                    "session_id": eff_session,
                    "visibility": eff_vis,
                    "source_type": eff_source,
                },
            )
            rows_to_upsert.append(
                (
                    chunk_id,
                    chunk_doc_id,
                    self.collection_name,
                    chunk_idx,
                    max(1, total_chunks),
                    chunk_text,
                    text_sha,
                    page_number,
                    max(0, est_tokens),
                    category,
                    file_type,
                    filename,
                    eff_source,
                    eff_owner,
                    eff_session,
                    eff_vis,
                    json.dumps(sanitized, ensure_ascii=False),
                    vec_lit,
                    _cfg.EMBEDDING_MODEL_NAME,
                    self.expected_dimension,
                )
            )

        with self.db.transaction(
            auth_context=validated_auth,
            require_auth=(validated_auth is not None),
        ) as conn:
            # Ensure parent document rows exist when called standalone outside IngestionPipeline
            for doc_id_key, p in parent_docs.items():
                conn.execute(
                    """
                    INSERT INTO rag.documents (
                        document_id, original_filename, safe_filename, category,
                        file_type, mime_type, file_size_bytes, sha256_hash,
                        storage_path, status, source_type, owner_user_id,
                        session_id, visibility
                    ) VALUES (%s, %s, %s, %s, %s, %s, 0, %s, %s, 'indexed', %s, %s, %s, %s)
                    ON CONFLICT (document_id) DO NOTHING;
                    """,
                    (
                        doc_id_key,
                        p["filename"],
                        p["filename"],
                        p["category"],
                        p["file_type"],
                        "application/octet-stream",
                        hashlib.sha256(doc_id_key.encode("utf-8")).hexdigest(),
                        "",
                        p["source_type"],
                        p["owner_user_id"],
                        p["session_id"],
                        p["visibility"],
                    ),
                )

            sql = """
                INSERT INTO rag.document_chunks (
                    chunk_id, document_id, collection_name, chunk_index, total_chunks,
                    text, text_sha256, page_number, estimated_tokens, category,
                    file_type, filename, source_type, owner_user_id, session_id,
                    visibility, metadata_json, embedding, embedding_model,
                    embedding_dimension, distance_metric
                ) VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s::jsonb, %s::vector, %s,
                    %s, 'cosine'
                )
                ON CONFLICT (chunk_id) DO UPDATE SET
                    document_id = EXCLUDED.document_id,
                    collection_name = EXCLUDED.collection_name,
                    chunk_index = EXCLUDED.chunk_index,
                    total_chunks = EXCLUDED.total_chunks,
                    text = EXCLUDED.text,
                    text_sha256 = EXCLUDED.text_sha256,
                    page_number = EXCLUDED.page_number,
                    estimated_tokens = EXCLUDED.estimated_tokens,
                    category = EXCLUDED.category,
                    file_type = EXCLUDED.file_type,
                    filename = EXCLUDED.filename,
                    source_type = EXCLUDED.source_type,
                    owner_user_id = EXCLUDED.owner_user_id,
                    session_id = EXCLUDED.session_id,
                    visibility = EXCLUDED.visibility,
                    metadata_json = EXCLUDED.metadata_json,
                    embedding = EXCLUDED.embedding,
                    embedding_model = EXCLUDED.embedding_model,
                    embedding_dimension = EXCLUDED.embedding_dimension;
            """
            for row in rows_to_upsert:
                conn.execute(sql, row)

        logger.info(
            "Upserted %d pgvector chunks for document '%s' in collection '%s'.",
            len(rows_to_upsert),
            target_doc_id,
            self.collection_name,
        )
        return len(rows_to_upsert)

    def delete_document(
        self,
        document_id: str,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> int:
        validated_auth = validate_trusted_auth(auth_context) if auth_context is not None else None
        with self.db.transaction(auth_context=validated_auth) as conn:
            cur = conn.execute(
                "DELETE FROM rag.document_chunks WHERE collection_name = %s AND document_id = %s;",
                (self.collection_name, document_id),
            )
            return int(getattr(cur, "rowcount", 0) or 0)

    def update_document(
        self,
        document_id: str,
        chunks: List[Dict[str, Any]],
        embeddings: Optional[List[List[float]]] = None,
        owner_user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        visibility: str = "private",
        source_type: str = "uploaded_document",
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> int:
        self.delete_document(document_id, auth_context=auth_context)
        return self.add_chunks(
            document_id,
            chunks,
            embeddings,
            owner_user_id=owner_user_id,
            session_id=session_id,
            visibility=visibility,
            source_type=source_type,
            auth_context=auth_context,
        )

    def get_document_chunks(
        self,
        document_id: str,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> List[Dict[str, Any]]:
        validated_auth = validate_trusted_auth(auth_context) if auth_context is not None else None
        with self.db.transaction(auth_context=validated_auth) as conn:
            rows = conn.execute(
                """
                SELECT chunk_id, document_id, chunk_index, text, metadata_json
                FROM rag.document_chunks
                WHERE collection_name = %s AND document_id = %s
                ORDER BY chunk_index ASC;
                """,
                (self.collection_name, document_id),
            ).fetchall()
        chunks: List[Dict[str, Any]] = []
        for r in rows:
            meta = r["metadata_json"]
            if isinstance(meta, str):
                meta = json.loads(meta) if meta else {}
            item = dict(meta or {})
            item["chunk_id"] = r["chunk_id"]
            item["text"] = r["text"]
            chunks.append(item)
        return chunks

    def count_vectors(self, *, auth_context: Optional[TrustedAuthContext] = None) -> int:
        validated_auth = validate_trusted_auth(auth_context) if auth_context is not None else None
        with self.db.transaction(auth_context=validated_auth) as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM rag.document_chunks WHERE collection_name = %s AND embedding IS NOT NULL;",
                (self.collection_name,),
            ).fetchone()
        return int(row["cnt"] if isinstance(row, dict) else row[0])

    def count_by_document(
        self,
        document_id: str,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> int:
        validated_auth = validate_trusted_auth(auth_context) if auth_context is not None else None
        with self.db.transaction(auth_context=validated_auth) as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM rag.document_chunks WHERE collection_name = %s AND document_id = %s AND embedding IS NOT NULL;",
                (self.collection_name, document_id),
            ).fetchone()
        return int(row["cnt"] if isinstance(row, dict) else row[0])

    def list_indexed_document_ids(
        self,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> List[str]:
        validated_auth = validate_trusted_auth(auth_context) if auth_context is not None else None
        with self.db.transaction(auth_context=validated_auth) as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT document_id
                FROM rag.document_chunks
                WHERE collection_name = %s AND embedding IS NOT NULL
                ORDER BY document_id ASC;
                """,
                (self.collection_name,),
            ).fetchall()
        return [str(r["document_id"] if isinstance(r, dict) else r[0]) for r in rows]

    def similarity_search(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
        where: Optional[Dict[str, Any]] = None,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
        require_owner_filter: bool = False,
    ) -> List[Dict[str, Any]]:
        if top_k <= 0:
            return []
        validated_auth: Optional[TrustedAuthContext] = None
        eff_where = where
        if auth_context is not None or require_owner_filter:
            validated_auth = validate_trusted_auth(auth_context)
            owner_clause: Dict[str, Any] = {
                "$and": [
                    {"owner_user_id": {"$eq": validated_auth.user_id}},
                    {"source_type": {"$eq": "uploaded_document"}},
                ]
            }
            eff_where = {"$and": [owner_clause, eff_where]} if eff_where else owner_clause

        vec_lit = format_pgvector_literal(query_embedding, expected_dim=self.expected_dimension)
        where_sql, where_params = compile_where_clause(eff_where, typed_columns=_DOC_TYPED_COLUMNS)

        sql = f"""
            SELECT
                chunk_id,
                document_id,
                text,
                metadata_json,
                (embedding <=> %s::vector) AS distance
            FROM rag.document_chunks
            WHERE collection_name = %s
              AND embedding IS NOT NULL
              AND ({where_sql})
            ORDER BY (embedding <=> %s::vector) ASC, chunk_id ASC
            LIMIT %s;
        """
        params: List[Any] = [vec_lit, self.collection_name, *where_params, vec_lit, int(top_k)]

        use_ef = self.ef_search if _cfg.PGVECTOR_INDEX_TYPE == "hnsw" else None
        with self.db.transaction(
            auth_context=validated_auth,
            require_auth=require_owner_filter,
            ef_search=use_ef,
        ) as conn:
            rows = conn.execute(sql, params).fetchall()

        hits: List[Dict[str, Any]] = []
        for row in rows:
            dist = float(row["distance"])
            similarity = round(max(0.0, min(1.0, 1.0 - dist)), 4)
            meta = row["metadata_json"]
            if isinstance(meta, str):
                meta = json.loads(meta) if meta else {}
            hits.append(
                {
                    "chunk_id": row["chunk_id"],
                    "document_id": row["document_id"],
                    "text": row["text"],
                    "similarity": similarity,
                    "score": similarity,
                    "distance": round(dist, 4),
                    "metadata": dict(meta or {}),
                }
            )
        return hits

    def query_by_text(
        self,
        query_text: str = "",
        top_k: int = 5,
        where: Optional[Dict[str, Any]] = None,
        query: Optional[str] = None,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
        require_owner_filter: bool = False,
    ) -> List[Dict[str, Any]]:
        validated_auth: Optional[TrustedAuthContext] = None
        if auth_context is not None or require_owner_filter:
            validated_auth = validate_trusted_auth(auth_context)
        effective_query = query_text or query or ""
        query_vector = self.embedding_service.embed_text(effective_query)
        return self.similarity_search(
            query_vector,
            top_k=top_k,
            where=where,
            auth_context=validated_auth,
            require_owner_filter=require_owner_filter,
        )

    def reset_collection(self) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                "DELETE FROM rag.document_chunks WHERE collection_name = %s;",
                (self.collection_name,),
            )


class PgVectorPlatformKBStore:
    """pgvector store backing curated platform KB (`rag.kb_records` + `rag.kb_chunks`)."""

    def __init__(
        self,
        *,
        db: Optional[PostgresConnectionManager] = None,
        collection_name: Optional[str] = None,
        expected_dimension: Optional[int] = None,
        ef_search: Optional[int] = None,
    ) -> None:
        self.db = db or PostgresConnectionManager()
        self.collection_name = collection_name or _cfg.KB_COLLECTION_NAME
        self.expected_dimension = int(expected_dimension or _cfg.EMBEDDING_DIMENSION)
        self.ef_search = int(ef_search if ef_search is not None else _cfg.PGVECTOR_HNSW_EF_SEARCH)

    def count(self, *, auth_context: Optional[TrustedAuthContext] = None) -> int:
        validated_auth = validate_trusted_auth(auth_context) if auth_context is not None else None
        with self.db.transaction(auth_context=validated_auth) as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM rag.kb_chunks WHERE collection_name = %s;",
                (self.collection_name,),
            ).fetchone()
        return int(row["cnt"] if isinstance(row, dict) else row[0])

    def get_manifest(self) -> Optional[Dict[str, Any]]:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM rag.kb_collection_manifests WHERE collection_name = %s LIMIT 1;",
                (self.collection_name,),
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        mj = d.get("manifest_json")
        if isinstance(mj, str):
            mj = json.loads(mj or "{}")
        if isinstance(mj, dict) and mj:
            return mj
        return {
            "kb_version": d.get("kb_version"),
            "collection_name": d.get("collection_name"),
            "embedding_model": d.get("embedding_model"),
            "embedding_dimension": d.get("embedding_dimension"),
            "source_sha256": d.get("source_sha256"),
            "records_indexed": d.get("records_indexed"),
            "records_by_product": d.get("records_by_product") or {},
            "indexed_records_by_product": d.get("indexed_records_by_product") or {},
            "chunks_indexed": d.get("chunks_indexed"),
            "built_at": d["built_at"].isoformat() if hasattr(d.get("built_at"), "isoformat") else d.get("built_at"),
        }

    def summary_stats(self) -> Dict[str, Any]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT product_key,
                       COUNT(DISTINCT record_id) AS rec_cnt,
                       COUNT(*) AS chunk_cnt,
                       MIN(embedding_dimension) AS min_dim,
                       MAX(embedding_dimension) AS max_dim
                FROM rag.kb_chunks
                WHERE collection_name = %s
                GROUP BY product_key;
                """,
                (self.collection_name,),
            ).fetchall()
        by_product: Dict[str, int] = {}
        total_chunks = 0
        total_recs = 0
        dims: set[int] = set()
        for r in rows:
            pk = str(r["product_key"])
            by_product[pk] = int(r["rec_cnt"])
            total_recs += int(r["rec_cnt"])
            total_chunks += int(r["chunk_cnt"])
            if r.get("min_dim") is not None:
                dims.add(int(r["min_dim"]))
            if r.get("max_dim") is not None:
                dims.add(int(r["max_dim"]))
        return {
            "chunk_count": total_chunks,
            "verified_records_count": total_recs,
            "actual_by_product": by_product,
            "embedding_dimension": next(iter(dims)) if len(dims) == 1 else None,
        }

    def query_chunks(
        self,
        *,
        query_embedding: Sequence[float],
        n_results: int,
        where: Optional[Dict[str, Any]] = None,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> Tuple[List[str], List[str], List[Dict[str, Any]], List[float]]:
        validated_auth = validate_trusted_auth(auth_context) if auth_context is not None else None
        vec_lit = format_pgvector_literal(query_embedding, expected_dim=self.expected_dimension)
        where_sql, where_params = compile_where_clause(where, typed_columns=_KB_TYPED_COLUMNS)

        sql = f"""
            SELECT
                chunk_id,
                text,
                metadata_json,
                (embedding <=> %s::vector) AS distance
            FROM rag.kb_chunks
            WHERE collection_name = %s
              AND ({where_sql})
            ORDER BY (embedding <=> %s::vector) ASC, chunk_id ASC
            LIMIT %s;
        """
        params: List[Any] = [vec_lit, self.collection_name, *where_params, vec_lit, int(max(1, n_results))]
        use_ef = self.ef_search if _cfg.PGVECTOR_INDEX_TYPE == "hnsw" else None
        with self.db.transaction(auth_context=validated_auth, ef_search=use_ef) as conn:
            rows = conn.execute(sql, params).fetchall()

        ids: List[str] = []
        docs: List[str] = []
        metas: List[Dict[str, Any]] = []
        dists: List[float] = []
        for row in rows:
            ids.append(str(row["chunk_id"]))
            docs.append(str(row["text"] or ""))
            meta = row["metadata_json"]
            if isinstance(meta, str):
                meta = json.loads(meta) if meta else {}
            metas.append(dict(meta or {}))
            dists.append(float(row["distance"]))
        return ids, docs, metas, dists

    def get_record(
        self,
        record_id: str,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> List[Dict[str, Any]]:
        validated_auth = validate_trusted_auth(auth_context) if auth_context is not None else None
        with self.db.transaction(auth_context=validated_auth) as conn:
            rows = conn.execute(
                """
                SELECT chunk_id, text, metadata_json, chunk_index
                FROM rag.kb_chunks
                WHERE collection_name = %s AND record_id = %s
                ORDER BY chunk_index ASC;
                """,
                (self.collection_name, record_id),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            meta = r["metadata_json"]
            if isinstance(meta, str):
                meta = json.loads(meta) if meta else {}
            out.append({"chunk_id": r["chunk_id"], "text": r["text"], "metadata": dict(meta or {})})
        return out

    def upsert_kb_dataset(
        self,
        *,
        records: List[Dict[str, Any]],
        chunks: List[Dict[str, Any]],
        manifest: Optional[Dict[str, Any]] = None,
        replace_existing: bool = False,
    ) -> Dict[str, int]:
        with self.db.transaction() as conn:
            if replace_existing:
                conn.execute(
                    "DELETE FROM rag.kb_chunks WHERE collection_name = %s;",
                    (self.collection_name,),
                )
                conn.execute(
                    "DELETE FROM rag.kb_records WHERE collection_name = %s;",
                    (self.collection_name,),
                )

            for rec in records:
                conn.execute(
                    """
                    INSERT INTO rag.kb_records (
                        record_id, collection_name, product_id, product_key, product_name,
                        record_title, source_url, status, verification_level, route_only,
                        interactions_pending, privacy_checked, unverified_summary,
                        inspected_on, kb_version, source_sha256, chunk_count, metadata_json
                    ) VALUES (
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        %s, %s, %s,
                        %s, %s, %s, %s, %s::jsonb
                    )
                    ON CONFLICT (record_id) DO UPDATE SET
                        collection_name = EXCLUDED.collection_name,
                        product_id = EXCLUDED.product_id,
                        product_key = EXCLUDED.product_key,
                        product_name = EXCLUDED.product_name,
                        record_title = EXCLUDED.record_title,
                        source_url = EXCLUDED.source_url,
                        status = EXCLUDED.status,
                        verification_level = EXCLUDED.verification_level,
                        route_only = EXCLUDED.route_only,
                        interactions_pending = EXCLUDED.interactions_pending,
                        privacy_checked = EXCLUDED.privacy_checked,
                        unverified_summary = EXCLUDED.unverified_summary,
                        inspected_on = EXCLUDED.inspected_on,
                        kb_version = EXCLUDED.kb_version,
                        source_sha256 = EXCLUDED.source_sha256,
                        chunk_count = EXCLUDED.chunk_count,
                        metadata_json = EXCLUDED.metadata_json,
                        updated_at = NOW();
                    """,
                    (
                        rec["record_id"],
                        self.collection_name,
                        rec.get("product_id", ""),
                        rec["product_key"],
                        rec.get("product_name", ""),
                        rec.get("record_title", ""),
                        rec.get("source_url") or None,
                        rec.get("status", ""),
                        rec.get("verification_level", "route_only"),
                        bool(rec.get("route_only", True)),
                        bool(rec.get("interactions_pending", True)),
                        bool(rec.get("privacy_checked", False)),
                        rec.get("unverified_summary", ""),
                        rec.get("inspected_on", ""),
                        rec.get("kb_version", _cfg.KB_VERSION),
                        rec.get("source_sha256", ""),
                        int(rec.get("chunk_count", 0)),
                        json.dumps(rec.get("metadata_json", {}), ensure_ascii=False),
                    ),
                )

            for ch in chunks:
                vec_lit = format_pgvector_literal(ch["embedding"], expected_dim=self.expected_dimension)
                meta = dict(ch.get("metadata") or {})
                txt = str(ch["text"])
                text_sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
                conn.execute(
                    """
                    INSERT INTO rag.kb_chunks (
                        chunk_id, record_id, collection_name, chunk_index, chunks_in_record,
                        product_id, product_key, product_name, record_title, section,
                        section_type, source_url, status, verification_level, route_only,
                        interactions_pending, privacy_checked, kb_version, unverified_summary,
                        inspected_on, estimated_tokens, text, text_sha256, metadata_json,
                        embedding, embedding_model, embedding_dimension, distance_metric
                    ) VALUES (
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s, %s, %s, %s::jsonb,
                        %s::vector, %s, %s, 'cosine'
                    )
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        record_id = EXCLUDED.record_id,
                        collection_name = EXCLUDED.collection_name,
                        chunk_index = EXCLUDED.chunk_index,
                        chunks_in_record = EXCLUDED.chunks_in_record,
                        product_id = EXCLUDED.product_id,
                        product_key = EXCLUDED.product_key,
                        product_name = EXCLUDED.product_name,
                        record_title = EXCLUDED.record_title,
                        section = EXCLUDED.section,
                        section_type = EXCLUDED.section_type,
                        source_url = EXCLUDED.source_url,
                        status = EXCLUDED.status,
                        verification_level = EXCLUDED.verification_level,
                        route_only = EXCLUDED.route_only,
                        interactions_pending = EXCLUDED.interactions_pending,
                        privacy_checked = EXCLUDED.privacy_checked,
                        kb_version = EXCLUDED.kb_version,
                        unverified_summary = EXCLUDED.unverified_summary,
                        inspected_on = EXCLUDED.inspected_on,
                        estimated_tokens = EXCLUDED.estimated_tokens,
                        text = EXCLUDED.text,
                        text_sha256 = EXCLUDED.text_sha256,
                        metadata_json = EXCLUDED.metadata_json,
                        embedding = EXCLUDED.embedding,
                        embedding_model = EXCLUDED.embedding_model,
                        embedding_dimension = EXCLUDED.embedding_dimension;
                    """,
                    (
                        ch["chunk_id"],
                        meta["record_id"],
                        self.collection_name,
                        int(meta.get("chunk_index", 0)),
                        int(meta.get("chunks_in_record", 1)),
                        str(meta.get("product_id", "")),
                        str(meta["product_key"]),
                        str(meta.get("product_name", "")),
                        str(meta.get("record_title", "")),
                        str(meta.get("section", "")),
                        str(meta.get("section_type", "")),
                        meta.get("source_url") or None,
                        str(meta.get("status", "")),
                        str(meta.get("verification_level", "route_only")),
                        bool(meta.get("route_only", True)),
                        bool(meta.get("interactions_pending", True)),
                        bool(meta.get("privacy_checked", False)),
                        str(meta.get("kb_version", _cfg.KB_VERSION)),
                        str(meta.get("unverified_summary", "")),
                        str(meta.get("inspected_on", "")),
                        int(meta.get("estimated_tokens", 0) or 0),
                        txt,
                        text_sha,
                        json.dumps(meta, ensure_ascii=False),
                        vec_lit,
                        str(meta.get("embedding_model", _cfg.EMBEDDING_MODEL_NAME)),
                        self.expected_dimension,
                    ),
                )

            if manifest is not None:
                conn.execute(
                    """
                    INSERT INTO rag.kb_collection_manifests (
                        collection_name, kb_version, embedding_model, embedding_dimension,
                        source_sha256, records_indexed, records_by_product,
                        indexed_records_by_product, chunks_indexed, built_at, manifest_json
                    ) VALUES (
                        %s, %s, %s, %s,
                        %s, %s, %s::jsonb,
                        %s::jsonb, %s, %s::timestamptz, %s::jsonb
                    )
                    ON CONFLICT (collection_name) DO UPDATE SET
                        kb_version = EXCLUDED.kb_version,
                        embedding_model = EXCLUDED.embedding_model,
                        embedding_dimension = EXCLUDED.embedding_dimension,
                        source_sha256 = EXCLUDED.source_sha256,
                        records_indexed = EXCLUDED.records_indexed,
                        records_by_product = EXCLUDED.records_by_product,
                        indexed_records_by_product = EXCLUDED.indexed_records_by_product,
                        chunks_indexed = EXCLUDED.chunks_indexed,
                        built_at = EXCLUDED.built_at,
                        manifest_json = EXCLUDED.manifest_json;
                    """,
                    (
                        self.collection_name,
                        str(manifest.get("kb_version", _cfg.KB_VERSION)),
                        str(manifest.get("embedding_model", _cfg.EMBEDDING_MODEL_NAME)),
                        int(manifest.get("embedding_dimension", self.expected_dimension)),
                        str(manifest.get("source_sha256", "")),
                        int(manifest.get("records_indexed", len(records))),
                        json.dumps(manifest.get("records_by_product") or {}),
                        json.dumps(manifest.get("indexed_records_by_product") or {}),
                        int(manifest.get("chunks_indexed", len(chunks))),
                        str(manifest.get("built_at") or datetime.now(timezone.utc).isoformat()),
                        json.dumps(manifest, ensure_ascii=False),
                    ),
                )
        return {"records": len(records), "chunks": len(chunks)}
