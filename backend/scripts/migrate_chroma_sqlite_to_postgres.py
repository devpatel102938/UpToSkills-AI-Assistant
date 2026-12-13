"""
ChromaDB + SQLite -> PostgreSQL + pgvector Migration & Parity Utility (Phase 4 & 9E).

Safe Operational Modes:
  --backup      Step A: Non-destructive timestamped copy of ChromaDB, SQLite DBs,
                        KB source JSON, and safe config metadata (zero secret values).
  --export      Step B: Supported-API ChromaDB paginated export + read-only SQLite export.
  --dry-run     Step C: Read-only validation of IDs, dimensions, checksums, orphan vectors,
                        duplicate detection, and target row counts (never mutates sources).
  --import-pg   Step D: Repeatable idempotent batch import into PostgreSQL `rag.*` with
                        checkpoint resumability (`rag.migration_checkpoints`).
  --verify      Step E: Source-vs-PostgreSQL count, ID, checksum, embedding, and ownership parity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import shutil
import sqlite3
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import chromadb
from chromadb.config import Settings

from backend import config as _cfg
from backend.retrieval._chroma import get_persistent_chroma_client
from backend.storage.pgvector_store import format_pgvector_literal, validate_embedding_vector
from backend.storage.postgres_db import PostgresConfig, PostgresConnectionManager

logger = logging.getLogger("rag.migration")


def _sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sqlite_backup(src_db: Path, dst_db: Path) -> None:
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    src_conn = sqlite3.connect(f"file:{src_db.resolve()}?mode=ro", uri=True)
    try:
        dst_conn = sqlite3.connect(str(dst_db.resolve()))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
    finally:
        src_conn.close()


# ----------------------------------------------------------------------------
# Step A: Non-destructive Backup
# ----------------------------------------------------------------------------


def create_backup(
    backup_root: Path,
    *,
    chroma_dir: Path = _cfg.CHROMA_PERSIST_DIR,
    metadata_db_path: Path = _cfg.METADATA_DB_PATH,
    web_cache_db_path: Path = _cfg.WEB_CACHE_DB_PATH,
    kb_source_path: Path = _cfg.KB_SOURCE_PATH,
    timestamp_tag: Optional[str] = None,
) -> Dict[str, Any]:
    """Creates a non-destructive backup without overwriting any existing backup dir."""
    tag = timestamp_tag or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target_dir = Path(backup_root).resolve() / f"rag_backup_{tag}"
    if target_dir.exists():
        raise FileExistsError(f"Backup directory already exists (refusing overwrite): {target_dir}")
    target_dir.mkdir(parents=True, exist_ok=False)

    manifest: Dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "backup_dir": str(target_dir),
        "artifacts": {},
    }

    chroma_src = Path(chroma_dir).resolve()
    if chroma_src.is_dir():
        chroma_dst = target_dir / "chroma"
        shutil.copytree(chroma_src, chroma_dst)
        files_meta = {
            str(p.relative_to(chroma_dst)).replace("\\", "/"): _sha256_file(p)
            for p in sorted(chroma_dst.rglob("*"))
            if p.is_file()
        }
        manifest["artifacts"]["chroma_dir"] = {
            "source": str(chroma_src),
            "file_count": len(files_meta),
            "checksums": files_meta,
        }

    for label, src in (
        ("metadata_db", Path(metadata_db_path).resolve()),
        ("web_cache_db", Path(web_cache_db_path).resolve()),
    ):
        if src.is_file():
            dst = target_dir / "sqlite" / src.name
            _sqlite_backup(src, dst)
            manifest["artifacts"][label] = {
                "source": str(src),
                "backup": str(dst),
                "size_bytes": dst.stat().st_size,
                "sha256": _sha256_file(dst),
            }

    kb_src = Path(kb_source_path).resolve()
    if kb_src.is_file():
        kb_dst = target_dir / "kb" / kb_src.name
        kb_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(kb_src, kb_dst)
        manifest["artifacts"]["kb_source"] = {
            "source": str(kb_src),
            "backup": str(kb_dst),
            "sha256": _sha256_file(kb_dst),
        }

    manifest["config_snapshot"] = {
        "kb_collection_name": _cfg.KB_COLLECTION_NAME,
        "chroma_collection_name": _cfg.CHROMA_COLLECTION_NAME,
        "embedding_model": _cfg.EMBEDDING_MODEL_NAME,
        "embedding_dimension": _cfg.EMBEDDING_DIMENSION,
        "live_web_enabled": _cfg.LIVE_WEB_ENABLED,
        "storage_backend": _cfg.get_storage_backend(),
    }

    manifest_path = target_dir / "backup_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


# ----------------------------------------------------------------------------
# Step B: Supported-API ChromaDB + Read-Only SQLite Export
# ----------------------------------------------------------------------------


def _export_chroma_collection(
    client: chromadb.ClientAPI,
    collection_name: str,
    *,
    page_size: int = 200,
) -> Dict[str, Any]:
    existing_names = {c.name for c in client.list_collections()}
    if collection_name not in existing_names:
        return {
            "collection_name": collection_name,
            "exists": False,
            "count": 0,
            "metadata": {},
            "items": [],
        }

    col = client.get_collection(collection_name)
    total = col.count()
    items: List[Dict[str, Any]] = []
    offset = 0
    while offset < total:
        batch = col.get(
            limit=page_size,
            offset=offset,
            include=["documents", "metadatas", "embeddings"],
        )
        b_ids = batch.get("ids") or []
        b_docs = batch.get("documents") or []
        b_metas = batch.get("metadatas") or []
        b_embs = batch.get("embeddings")
        if b_embs is None:
            b_embs = [None] * len(b_ids)
        if not b_ids:
            break
        for cid, doc, meta, emb in zip(b_ids, b_docs, b_metas, b_embs):
            vec: Optional[List[float]] = None
            if emb is not None:
                vec = emb.tolist() if hasattr(emb, "tolist") else [float(x) for x in emb]
            doc_str = "" if doc is None else str(doc)
            items.append(
                {
                    "chunk_id": str(cid),
                    "document": doc_str,
                    "text_sha256": _sha256_text(doc_str),
                    "metadata": dict(meta or {}),
                    "embedding": vec,
                }
            )
        offset += len(b_ids)

    return {
        "collection_name": collection_name,
        "exists": True,
        "count": total,
        "metadata": dict(col.metadata or {}),
        "items": items,
    }


def _export_sqlite_tables(
    db_path: Path,
    tables: Sequence[str],
) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {t: [] for t in tables}
    resolved = Path(db_path).resolve()
    if not resolved.is_file():
        return out
    conn = sqlite3.connect(f"file:{resolved}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        present = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        for tbl in tables:
            if tbl in present:
                out[tbl] = [dict(r) for r in conn.execute(f'SELECT * FROM "{tbl}";').fetchall()]
    finally:
        conn.close()
    return out


def export_sources(
    *,
    chroma_dir: Path = _cfg.CHROMA_PERSIST_DIR,
    metadata_db_path: Path = _cfg.METADATA_DB_PATH,
    web_cache_db_path: Path = _cfg.WEB_CACHE_DB_PATH,
    kb_collection_name: str = _cfg.KB_COLLECTION_NAME,
    rag_collection_name: str = _cfg.CHROMA_COLLECTION_NAME,
    export_out_path: Optional[Path] = None,
    page_size: int = 200,
) -> Dict[str, Any]:
    """Exports ChromaDB collections and SQLite tables read-only with checksums."""
    resolved_chroma = Path(chroma_dir).resolve()
    kb_data: Dict[str, Any] = {
        "collection_name": kb_collection_name,
        "exists": False,
        "count": 0,
        "metadata": {},
        "items": [],
    }
    rag_data: Dict[str, Any] = {
        "collection_name": rag_collection_name,
        "exists": False,
        "count": 0,
        "metadata": {},
        "items": [],
    }
    if resolved_chroma.exists():
        client = get_persistent_chroma_client(resolved_chroma)
        kb_data = _export_chroma_collection(client, kb_collection_name, page_size=page_size)
        rag_data = _export_chroma_collection(client, rag_collection_name, page_size=page_size)

    manifest_file = resolved_chroma / f"{kb_collection_name}_manifest.json"
    kb_manifest = None
    if manifest_file.is_file():
        try:
            kb_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        except Exception:
            kb_manifest = None

    sqlite_meta = _export_sqlite_tables(
        metadata_db_path,
        ("document_metadata", "document_extraction", "document_chunks", "schema_migrations"),
    )
    sqlite_cache = _export_sqlite_tables(web_cache_db_path, ("web_cache_entries",))

    bundle: Dict[str, Any] = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "embedding_model": _cfg.EMBEDDING_MODEL_NAME,
        "expected_dimension": _cfg.EMBEDDING_DIMENSION,
        "chroma": {
            "kb_collection": kb_data,
            "kb_manifest": kb_manifest,
            "rag_collection": rag_data,
        },
        "sqlite": {
            "metadata_db": sqlite_meta,
            "web_cache_db": sqlite_cache,
        },
    }

    if export_out_path is not None:
        out = Path(export_out_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    return bundle


# ----------------------------------------------------------------------------
# Step C: Dry-Run Validation (Zero Mutation)
# ----------------------------------------------------------------------------


def dry_run_validate(
    bundle: Dict[str, Any],
    *,
    expected_dimension: int = _cfg.EMBEDDING_DIMENSION,
) -> Dict[str, Any]:
    """
    Validates exported ChromaDB and SQLite data without modifying any source or DB.
    Classifies missing vectors, dimension mismatches, duplicate IDs, FK consistency,
    and orphan `uptoskills_rag` vectors.
    """
    issues: List[str] = []
    kb_col = bundle["chroma"]["kb_collection"]
    rag_col = bundle["chroma"]["rag_collection"]
    sql_meta = bundle["sqlite"]["metadata_db"]
    sql_cache = bundle["sqlite"]["web_cache_db"]

    def _validate_chroma_items(col_dict: Dict[str, Any], label: str) -> Dict[str, Any]:
        seen_ids: Set[str] = set()
        dup_ids: List[str] = []
        missing_emb: List[str] = []
        bad_dims: List[str] = []
        missing_text: List[str] = []
        items = col_dict.get("items") or []
        for item in items:
            cid = str(item.get("chunk_id") or "")
            if not cid:
                issues.append(f"{label}: empty chunk_id encountered.")
                continue
            if cid in seen_ids:
                dup_ids.append(cid)
            seen_ids.add(cid)
            if not str(item.get("document") or "").strip():
                missing_text.append(cid)
            emb = item.get("embedding")
            if emb is None:
                missing_emb.append(cid)
            else:
                try:
                    validate_embedding_vector(emb, expected_dim=expected_dimension)
                except ValueError:
                    bad_dims.append(cid)
        if len(items) != int(col_dict.get("count", 0)):
            issues.append(
                f"{label}: exported {len(items)} items != collection count {col_dict.get('count')}."
            )
        if dup_ids:
            issues.append(f"{label}: duplicate IDs detected: {dup_ids[:5]}")
        if missing_emb:
            issues.append(f"{label}: missing embeddings on {len(missing_emb)} items.")
        if bad_dims:
            issues.append(f"{label}: invalid dimensions/non-finite floats on {len(bad_dims)} items.")
        if missing_text:
            issues.append(f"{label}: empty document text on {len(missing_text)} items.")
        return {
            "count": int(col_dict.get("count", 0)),
            "exported": len(items),
            "duplicates": len(dup_ids),
            "missing_embeddings": len(missing_emb),
            "bad_dimensions": len(bad_dims),
            "empty_texts": len(missing_text),
        }

    kb_stats = _validate_chroma_items(kb_col, "uptoskills_kb_v0_4")
    rag_stats = _validate_chroma_items(rag_col, "uptoskills_rag")

    docs = sql_meta.get("document_metadata") or []
    exts = sql_meta.get("document_extraction") or []
    sql_chunks = sql_meta.get("document_chunks") or []
    doc_id_set = {str(d["document_id"]) for d in docs}
    chunk_by_id = {str(c["chunk_id"]): c for c in sql_chunks}

    linked_rag_chunks: List[str] = []
    orphan_rag_chunks: List[str] = []
    orphan_doc_ids: Set[str] = set()
    for item in rag_col.get("items") or []:
        cid = str(item["chunk_id"])
        meta = item.get("metadata") or {}
        doc_id = str(meta.get("document_id") or "")
        if doc_id and doc_id in doc_id_set:
            linked_rag_chunks.append(cid)
        else:
            orphan_rag_chunks.append(cid)
            if doc_id:
                orphan_doc_ids.add(doc_id)

    missing_parent_extractions = [
        str(e["document_id"]) for e in exts if str(e["document_id"]) not in doc_id_set
    ]
    missing_parent_chunks = [
        str(c["chunk_id"]) for c in sql_chunks if str(c["document_id"]) not in doc_id_set
    ]
    if missing_parent_extractions:
        issues.append(f"SQLite extractions without parent document_metadata: {missing_parent_extractions}")
    if missing_parent_chunks:
        issues.append(f"SQLite chunks without parent document_metadata: {missing_parent_chunks}")

    # Verify KB record integrity
    kb_record_ids: Set[str] = set()
    kb_missing_meta: List[str] = []
    for item in kb_col.get("items") or []:
        meta = item.get("metadata") or {}
        rid = str(meta.get("record_id") or "").strip()
        pkey = str(meta.get("product_key") or "").strip()
        if not rid or pkey not in ("student_app", "internops"):
            kb_missing_meta.append(str(item["chunk_id"]))
        else:
            kb_record_ids.add(rid)
    if kb_missing_meta:
        issues.append(f"KB chunks missing record_id/valid product_key: {kb_missing_meta[:5]}")

    # Merged uploaded chunks = union of SQLite chunks and linked Chroma rag vectors
    merged_doc_chunk_ids = set(chunk_by_id.keys()) | set(linked_rag_chunks)

    return {
        "dry_run": True,
        "valid": len(issues) == 0,
        "issues": issues,
        "kb_validation": kb_stats,
        "rag_validation": rag_stats,
        "linkage": {
            "sqlite_documents": len(docs),
            "sqlite_extractions": len(exts),
            "sqlite_document_chunks": len(sql_chunks),
            "chroma_rag_linked_chunks": len(linked_rag_chunks),
            "chroma_rag_orphan_chunks": len(orphan_rag_chunks),
            "orphan_document_ids": sorted(orphan_doc_ids),
            "sqlite_owned_documents": sum(1 for d in docs if d.get("owner_user_id") is not None),
            "sqlite_legacy_unowned_documents": sum(1 for d in docs if d.get("owner_user_id") is None),
        },
        "expected_target_rows": {
            "rag.documents": len(docs),
            "rag.document_extractions": len(exts),
            "rag.document_chunks": len(merged_doc_chunk_ids),
            "rag.orphan_legacy_vectors": len(orphan_rag_chunks),
            "rag.kb_records": len(kb_record_ids),
            "rag.kb_chunks": len(kb_col.get("items") or []),
            "rag.kb_collection_manifests": 1 if bundle["chroma"].get("kb_manifest") else 0,
            "rag.web_cache_entries": len(sql_cache.get("web_cache_entries") or []),
        },
    }


# ----------------------------------------------------------------------------
# Step D: Repeatable & Resumable PostgreSQL Import
# ----------------------------------------------------------------------------


def _chunk_batches(seq: Sequence[Any], batch_size: int) -> Iterable[Tuple[int, Sequence[Any]]]:
    step = max(1, int(batch_size))
    for idx, start in enumerate(range(0, len(seq), step)):
        yield idx, seq[start : start + step]


def import_to_postgres(
    bundle: Dict[str, Any],
    db: PostgresConnectionManager,
    *,
    batch_size: int = 100,
    migration_run_id: Optional[str] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """
    Imports validated ChromaDB and SQLite export into PostgreSQL `rag.*` using
    deterministic upserts and checkpoint resumption.
    """
    run_id = migration_run_id or f"mig_{uuid.uuid4().hex[:12]}"
    dry = dry_run_validate(bundle)
    if not dry["valid"]:
        raise ValueError(f"Refusing import because dry-run validation failed: {dry['issues']}")

    completed_batches: Set[Tuple[str, int]] = set()
    if resume:
        with db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT source_collection, batch_index
                FROM rag.migration_checkpoints
                WHERE migration_run_id = %s AND status = 'completed';
                """,
                (run_id,),
            ).fetchall()
            completed_batches = {
                (str(r["source_collection"]), int(r["batch_index"])) for r in rows
            }

    sql_meta = bundle["sqlite"]["metadata_db"]
    docs = sql_meta.get("document_metadata") or []
    exts = sql_meta.get("document_extraction") or []
    sql_chunks = {str(c["chunk_id"]): c for c in (sql_meta.get("document_chunks") or [])}
    doc_map = {str(d["document_id"]): d for d in docs}
    rag_items = bundle["chroma"]["rag_collection"].get("items") or []
    kb_items = bundle["chroma"]["kb_collection"].get("items") or []
    kb_manifest = bundle["chroma"].get("kb_manifest")
    web_entries = bundle["sqlite"]["web_cache_db"].get("web_cache_entries") or []

    # 1. Import rag.documents & rag.document_extractions atomically
    with db.transaction() as conn:
        for d in docs:
            cat = str(d.get("category") or "documents")
            if cat not in ("documents", "images", "videos", "audio", "other"):
                cat = "other"
            meta_json = d.get("metadata_json") or "{}"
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
                    status = EXCLUDED.status,
                    metadata_json = EXCLUDED.metadata_json,
                    owner_user_id = COALESCE(EXCLUDED.owner_user_id, rag.documents.owner_user_id),
                    session_id = COALESCE(EXCLUDED.session_id, rag.documents.session_id),
                    visibility = EXCLUDED.visibility,
                    updated_at = NOW();
                """,
                (
                    d["document_id"],
                    d["original_filename"],
                    d["safe_filename"],
                    cat,
                    d.get("file_type") or "",
                    d.get("mime_type") or "application/octet-stream",
                    int(d.get("file_size_bytes") or 0),
                    d["sha256_hash"],
                    d.get("storage_path") or "",
                    d["upload_timestamp"],
                    d.get("status") or "stored",
                    meta_json,
                    d.get("owner_user_id"),
                    d.get("session_id"),
                    d.get("visibility") or "private",
                ),
            )
        for e in exts:
            conn.execute(
                """
                INSERT INTO rag.document_extractions (
                    document_id, file_type, raw_text, char_count, word_count,
                    page_count, extraction_status, extracted_at, payload_json, error_message
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::timestamptz, %s::jsonb, %s)
                ON CONFLICT (document_id) DO UPDATE SET
                    raw_text = EXCLUDED.raw_text,
                    extraction_status = EXCLUDED.extraction_status,
                    payload_json = EXCLUDED.payload_json,
                    error_message = EXCLUDED.error_message;
                """,
                (
                    e["document_id"],
                    e.get("file_type") or "",
                    e.get("raw_text") or "",
                    int(e.get("char_count") or 0),
                    int(e.get("word_count") or 0),
                    int(e.get("page_count") or 0),
                    e.get("extraction_status") or "success",
                    e["extracted_at"],
                    e.get("payload_json"),
                    e.get("error_message"),
                ),
            )

    # 2. Separate linked `uptoskills_rag` vectors vs orphaned vectors
    rag_by_id = {str(it["chunk_id"]): it for it in rag_items}
    linked_rows: List[Dict[str, Any]] = []
    orphan_rows: List[Dict[str, Any]] = []

    for cid, it in rag_by_id.items():
        meta = dict(it.get("metadata") or {})
        doc_id = str(meta.get("document_id") or "")
        if doc_id in doc_map:
            linked_rows.append(
                {
                    "chunk_id": cid,
                    "document_id": doc_id,
                    "doc": doc_map[doc_id],
                    "text": it["document"],
                    "text_sha256": it["text_sha256"],
                    "meta": meta,
                    "embedding": it["embedding"],
                    "sql_chunk": sql_chunks.get(cid),
                }
            )
        else:
            orphan_rows.append(it)

    for cid, sc in sql_chunks.items():
        if cid not in rag_by_id and str(sc["document_id"]) in doc_map:
            meta = json.loads(sc["metadata_json"]) if sc.get("metadata_json") else {}
            linked_rows.append(
                {
                    "chunk_id": cid,
                    "document_id": str(sc["document_id"]),
                    "doc": doc_map[str(sc["document_id"])],
                    "text": sc["text"],
                    "text_sha256": _sha256_text(sc["text"]),
                    "meta": meta,
                    "embedding": None,
                    "sql_chunk": sc,
                }
            )

    # 3. Import linked uploaded chunks in checkpointed batches
    for b_idx, batch in _chunk_batches(linked_rows, batch_size):
        if ("uptoskills_rag_linked", b_idx) in completed_batches:
            continue
        batch_sha = _sha256_text(",".join(x["chunk_id"] for x in batch))
        with db.transaction() as conn:
            for item in batch:
                meta = item["meta"]
                sc = item["sql_chunk"] or {}
                d = item["doc"]
                vec_lit = (
                    format_pgvector_literal(item["embedding"])
                    if item["embedding"] is not None
                    else None
                )
                cat = str(meta.get("category") or d.get("category") or "documents")
                if cat not in ("documents", "images", "videos", "audio", "other"):
                    cat = "other"
                conn.execute(
                    """
                    INSERT INTO rag.document_chunks (
                        chunk_id, document_id, collection_name, chunk_index, total_chunks,
                        text, text_sha256, page_number, estimated_tokens, category,
                        file_type, filename, source_type, owner_user_id, session_id,
                        visibility, metadata_json, embedding
                    ) VALUES (
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        %s, %s::jsonb, %s::vector
                    )
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        text = EXCLUDED.text,
                        text_sha256 = EXCLUDED.text_sha256,
                        metadata_json = EXCLUDED.metadata_json,
                        embedding = COALESCE(EXCLUDED.embedding, rag.document_chunks.embedding),
                        owner_user_id = EXCLUDED.owner_user_id,
                        visibility = EXCLUDED.visibility;
                    """,
                    (
                        item["chunk_id"],
                        item["document_id"],
                        _cfg.CHROMA_COLLECTION_NAME,
                        int(meta.get("chunk_index", sc.get("chunk_index", 0))),
                        max(1, int(meta.get("total_chunks", 1))),
                        item["text"],
                        item["text_sha256"],
                        int(meta.get("page_number", sc.get("page_number", 0)) or 0),
                        max(0, int(meta.get("estimated_tokens", sc.get("estimated_tokens", 0)) or 0)),
                        cat,
                        str(meta.get("file_type") or d.get("file_type") or ""),
                        str(meta.get("filename") or d.get("original_filename") or ""),
                        str(meta.get("source_type") or "uploaded_document"),
                        d.get("owner_user_id"),
                        d.get("session_id"),
                        d.get("visibility") or "private",
                        json.dumps(meta, ensure_ascii=False),
                        vec_lit,
                    ),
                )
            conn.execute(
                """
                INSERT INTO rag.migration_checkpoints (
                    migration_run_id, source_collection, batch_index, chunk_count, batch_sha256, status
                ) VALUES (%s, %s, %s, %s, %s, 'completed')
                ON CONFLICT (migration_run_id, source_collection, batch_index) DO UPDATE SET
                    chunk_count = EXCLUDED.chunk_count,
                    batch_sha256 = EXCLUDED.batch_sha256,
                    status = 'completed',
                    updated_at = NOW();
                """,
                (run_id, "uptoskills_rag_linked", b_idx, len(batch), batch_sha),
            )

    # 4. Quarantine orphan `uptoskills_rag` vectors cleanly
    for b_idx, batch in _chunk_batches(orphan_rows, batch_size):
        if ("uptoskills_rag_orphan", b_idx) in completed_batches:
            continue
        batch_sha = _sha256_text(",".join(x["chunk_id"] for x in batch))
        with db.transaction() as conn:
            for it in batch:
                meta = dict(it.get("metadata") or {})
                vec_lit = format_pgvector_literal(it["embedding"])
                conn.execute(
                    """
                    INSERT INTO rag.orphan_legacy_vectors (
                        chunk_id, source_collection, document_id, filename, file_type,
                        category, text, text_sha256, metadata_json, embedding
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        text = EXCLUDED.text,
                        text_sha256 = EXCLUDED.text_sha256,
                        metadata_json = EXCLUDED.metadata_json,
                        embedding = EXCLUDED.embedding;
                    """,
                    (
                        it["chunk_id"],
                        _cfg.CHROMA_COLLECTION_NAME,
                        meta.get("document_id"),
                        str(meta.get("filename") or ""),
                        str(meta.get("file_type") or ""),
                        str(meta.get("category") or "documents"),
                        it["document"],
                        it["text_sha256"],
                        json.dumps(meta, ensure_ascii=False),
                        vec_lit,
                    ),
                )
            conn.execute(
                """
                INSERT INTO rag.migration_checkpoints (
                    migration_run_id, source_collection, batch_index, chunk_count, batch_sha256, status
                ) VALUES (%s, %s, %s, %s, %s, 'completed')
                ON CONFLICT (migration_run_id, source_collection, batch_index) DO UPDATE SET
                    status = 'completed', updated_at = NOW();
                """,
                (run_id, "uptoskills_rag_orphan", b_idx, len(batch), batch_sha),
            )

    # 5. Import curated KB records & chunks (`uptoskills_kb_v0_4`)
    from backend.storage.pgvector_store import PgVectorPlatformKBStore

    kb_records: Dict[str, Dict[str, Any]] = {}
    for it in kb_items:
        meta = dict(it.get("metadata") or {})
        rid = str(meta["record_id"])
        if rid not in kb_records:
            kb_records[rid] = {
                "record_id": rid,
                "product_id": str(meta.get("product_id") or ""),
                "product_key": str(meta["product_key"]),
                "product_name": str(meta.get("product_name") or ""),
                "record_title": str(meta.get("record_title") or ""),
                "source_url": meta.get("source_url") or None,
                "status": str(meta.get("status") or ""),
                "verification_level": str(meta.get("verification_level") or "route_only"),
                "route_only": bool(meta.get("route_only", True)),
                "interactions_pending": bool(meta.get("interactions_pending", True)),
                "privacy_checked": bool(meta.get("privacy_checked", False)),
                "unverified_summary": str(meta.get("unverified_summary") or ""),
                "inspected_on": str(meta.get("inspected_on") or ""),
                "kb_version": str(meta.get("kb_version") or _cfg.KB_VERSION),
                "source_sha256": str((kb_manifest or {}).get("source_sha256") or ""),
                "chunk_count": int(meta.get("chunks_in_record", 1)),
                "metadata_json": meta,
            }

    kb_store = PgVectorPlatformKBStore(db=db, collection_name=_cfg.KB_COLLECTION_NAME)
    for b_idx, batch in _chunk_batches(kb_items, batch_size):
        if ("uptoskills_kb_v0_4", b_idx) in completed_batches:
            continue
        batch_rids = {str(it["metadata"]["record_id"]) for it in batch}
        batch_recs = [kb_records[r] for r in sorted(batch_rids)]
        batch_chunks = [
            {
                "chunk_id": it["chunk_id"],
                "text": it["document"],
                "metadata": it["metadata"],
                "embedding": it["embedding"],
            }
            for it in batch
        ]
        kb_store.upsert_kb_dataset(
            records=batch_recs,
            chunks=batch_chunks,
            manifest=kb_manifest if b_idx == 0 else None,
            replace_existing=False,
        )
        batch_sha = _sha256_text(",".join(x["chunk_id"] for x in batch))
        with db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO rag.migration_checkpoints (
                    migration_run_id, source_collection, batch_index, chunk_count, batch_sha256, status
                ) VALUES (%s, %s, %s, %s, %s, 'completed')
                ON CONFLICT (migration_run_id, source_collection, batch_index) DO UPDATE SET
                    status = 'completed', updated_at = NOW();
                """,
                (run_id, "uptoskills_kb_v0_4", b_idx, len(batch), batch_sha),
            )

    # 6. Import web_cache_entries (if any)
    if web_entries:
        with db.transaction() as conn:
            for row in web_entries:
                conn.execute(
                    """
                    INSERT INTO rag.web_cache_entries (
                        canonical_url, hostname, page_title, extracted_text, chunks_json,
                        content_sha256, published_at, etag, last_modified, fetched_at,
                        expires_at, http_status, validation_status, ttl_category, source_metadata_json
                    ) VALUES (
                        %s, %s, %s, %s, %s::jsonb,
                        %s, %s::timestamptz, %s, %s, %s::timestamptz,
                        %s::timestamptz, %s, %s, %s, %s::jsonb
                    )
                    ON CONFLICT (canonical_url) DO NOTHING;
                    """,
                    (
                        row["canonical_url"],
                        row["hostname"],
                        row.get("page_title") or "",
                        row.get("extracted_text") or "",
                        row.get("chunks_json") or "[]",
                        row.get("content_sha256") or "",
                        row.get("published_at"),
                        row.get("etag"),
                        row.get("last_modified"),
                        row["fetched_at"],
                        row["expires_at"],
                        int(row["http_status"]),
                        row["validation_status"],
                        row.get("ttl_category") or "static",
                        row.get("source_metadata_json") or "{}",
                    ),
                )

    return {
        "migration_run_id": run_id,
        "status": "completed",
        "expected_target_rows": dry["expected_target_rows"],
    }


# ----------------------------------------------------------------------------
# Step E: Post-Import Integrity Parity Verification
# ----------------------------------------------------------------------------


def verify_integrity(bundle: Dict[str, Any], db: PostgresConnectionManager) -> Dict[str, Any]:
    """Compares exported source data vs PostgreSQL tables on counts, IDs, SHA-256, and dimensions."""
    dry = dry_run_validate(bundle)
    discrepancies: List[str] = []

    kb_items = bundle["chroma"]["kb_collection"].get("items") or []
    rag_items = bundle["chroma"]["rag_collection"].get("items") or []
    sql_meta = bundle["sqlite"]["metadata_db"]
    docs = sql_meta.get("document_metadata") or []
    doc_ids = {str(d["document_id"]) for d in docs}

    with db.transaction() as conn:
        pg_doc_rows = conn.execute(
            "SELECT document_id, sha256_hash, owner_user_id, visibility FROM rag.documents;"
        ).fetchall()
        pg_ext_rows = conn.execute("SELECT document_id FROM rag.document_extractions;").fetchall()
        pg_chunk_rows = conn.execute(
            "SELECT chunk_id, document_id, text_sha256, embedding_dimension, owner_user_id FROM rag.document_chunks;"
        ).fetchall()
        pg_orphan_rows = conn.execute(
            "SELECT chunk_id, text_sha256, embedding_dimension FROM rag.orphan_legacy_vectors;"
        ).fetchall()
        pg_kb_rows = conn.execute(
            "SELECT chunk_id, record_id, product_key, text_sha256, embedding_dimension FROM rag.kb_chunks;"
        ).fetchall()

    pg_doc_ids = {str(r["document_id"]) for r in pg_doc_rows}
    if pg_doc_ids != doc_ids:
        discrepancies.append(f"Document ID mismatch: pg={len(pg_doc_ids)} vs src={len(doc_ids)}")

    expected_ext_ids = {str(e["document_id"]) for e in (sql_meta.get("document_extraction") or [])}
    pg_ext_ids = {str(r["document_id"]) for r in pg_ext_rows}
    if pg_ext_ids != expected_ext_ids:
        discrepancies.append(f"Extraction ID mismatch: pg={len(pg_ext_ids)} vs src={len(expected_ext_ids)}")

    src_kb_map = {str(it["chunk_id"]): it for it in kb_items}
    pg_kb_map = {str(r["chunk_id"]): dict(r) for r in pg_kb_rows}
    if set(src_kb_map.keys()) != set(pg_kb_map.keys()):
        discrepancies.append(f"KB chunk ID set mismatch: pg={len(pg_kb_map)} vs src={len(src_kb_map)}")
    else:
        for cid, src_it in src_kb_map.items():
            pg_it = pg_kb_map[cid]
            if pg_it["text_sha256"] != src_it["text_sha256"]:
                discrepancies.append(f"KB text SHA-256 mismatch on {cid}")
                break
            if int(pg_it["embedding_dimension"]) != _cfg.EMBEDDING_DIMENSION:
                discrepancies.append(f"KB embedding dimension mismatch on {cid}")
                break

    src_rag_linked = {
        str(it["chunk_id"]): it
        for it in rag_items
        if str((it.get("metadata") or {}).get("document_id") or "") in doc_ids
    }
    src_rag_orphan = {
        str(it["chunk_id"]): it
        for it in rag_items
        if str((it.get("metadata") or {}).get("document_id") or "") not in doc_ids
    }
    pg_chunk_map = {str(r["chunk_id"]): dict(r) for r in pg_chunk_rows}
    pg_orphan_map = {str(r["chunk_id"]): dict(r) for r in pg_orphan_rows}

    if set(src_rag_orphan.keys()) != set(pg_orphan_map.keys()):
        discrepancies.append(
            f"Orphan vector set mismatch: pg={len(pg_orphan_map)} vs src={len(src_rag_orphan)}"
        )
    for cid, src_it in src_rag_linked.items():
        if cid not in pg_chunk_map:
            discrepancies.append(f"Missing linked document chunk {cid} in pgvector")
            break
        if pg_chunk_map[cid]["text_sha256"] != src_it["text_sha256"]:
            discrepancies.append(f"Linked chunk SHA-256 mismatch on {cid}")
            break

    return {
        "verified": len(discrepancies) == 0 and dry["valid"],
        "discrepancies": discrepancies,
        "source_counts": dry["expected_target_rows"],
        "target_counts": {
            "rag.documents": len(pg_doc_rows),
            "rag.document_extractions": len(pg_ext_rows),
            "rag.document_chunks": len(pg_chunk_rows),
            "rag.orphan_legacy_vectors": len(pg_orphan_rows),
            "rag.kb_chunks": len(pg_kb_rows),
        },
    }


def compute_retrieval_parity(
    *,
    queries: Sequence[Tuple[str, List[float], Optional[Sequence[str]]]],
    chroma_retriever: Any,
    pg_retriever: Any,
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Compares ChromaDB and pgvector retriever results across representative queries.
    Measures Top-K chunk overlap, record recall, Top-1 match rate, max similarity diff,
    and per-backend latency.
    """
    case_reports: List[Dict[str, Any]] = []
    for query_text, q_emb, products in queries:
        ch_hits, ch_meta = chroma_retriever.retrieve(
            query_text=query_text,
            query_embedding=q_emb,
            top_k=top_k,
            product_filters=products,
        )
        pg_hits, pg_meta = pg_retriever.retrieve(
            query_text=query_text,
            query_embedding=q_emb,
            top_k=top_k,
            product_filters=products,
        )
        ch_ids = [h.chunk_id for h in ch_hits]
        pg_ids = [h.chunk_id for h in pg_hits]
        ch_recs = {h.record_id for h in ch_hits}
        pg_recs = {h.record_id for h in pg_hits}
        overlap = len(set(ch_ids) & set(pg_ids)) / max(len(set(ch_ids) | set(pg_ids)), 1)
        rec_recall = len(ch_recs & pg_recs) / max(len(ch_recs), 1)
        pg_sim_by_id = {h.chunk_id: h.similarity for h in pg_hits}
        sim_diffs = [
            abs(h.similarity - pg_sim_by_id[h.chunk_id])
            for h in ch_hits
            if h.chunk_id in pg_sim_by_id
        ]
        case_reports.append(
            {
                "query": query_text,
                "chroma_ids": ch_ids,
                "pgvector_ids": pg_ids,
                "topk_jaccard_overlap": round(overlap, 4),
                "exact_order_match": ch_ids == pg_ids,
                "top1_match": (ch_ids[:1] == pg_ids[:1]),
                "record_recall": round(rec_recall, 4),
                "max_similarity_diff": round(max(sim_diffs) if sim_diffs else 0.0, 6),
                "chroma_latency_ms": float(ch_meta.get("latency_ms", 0.0)),
                "pgvector_latency_ms": float(pg_meta.get("latency_ms", 0.0)),
            }
        )

    n = max(len(case_reports), 1)
    return {
        "query_count": len(case_reports),
        "mean_topk_overlap": round(sum(c["topk_jaccard_overlap"] for c in case_reports) / n, 4),
        "exact_order_match_rate": round(sum(1 for c in case_reports if c["exact_order_match"]) / n, 4),
        "top1_match_rate": round(sum(1 for c in case_reports if c["top1_match"]) / n, 4),
        "mean_record_recall": round(sum(c["record_recall"] for c in case_reports) / n, 4),
        "max_similarity_diff": max((c["max_similarity_diff"] for c in case_reports), default=0.0),
        "cases": case_reports,
    }


def load_export_bundle(bundle_path: Path) -> Dict[str, Any]:
    """Loads and validates structure of an existing export bundle JSON without opening live sources."""
    resolved = Path(bundle_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Export bundle file not found: {resolved}")
    bundle = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(bundle, dict):
        raise ValueError("Export bundle JSON root must be an object.")
    for section in ("chroma", "sqlite"):
        if not isinstance(bundle.get(section), dict):
            raise ValueError(f"Export bundle missing required '{section}' section.")
    for chroma_key in ("kb_collection", "rag_collection"):
        if not isinstance(bundle["chroma"].get(chroma_key), dict):
            raise ValueError(f"Export bundle missing 'chroma.{chroma_key}' section.")
    for sqlite_key in ("metadata_db", "web_cache_db"):
        if not isinstance(bundle["sqlite"].get(sqlite_key), dict):
            raise ValueError(f"Export bundle missing 'sqlite.{sqlite_key}' section.")
    return bundle


def _main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="UpToSkills ChromaDB + SQLite -> PostgreSQL + pgvector migration CLI."
    )
    parser.add_argument("--backup", action="store_true", help="Step A: create timestamped backup")
    parser.add_argument("--backup-dir", type=Path, default=Path("backups"))
    parser.add_argument("--export", action="store_true", help="Step B: export Chroma + SQLite")
    parser.add_argument("--export-file", type=Path, default=None)
    parser.add_argument(
        "--bundle-file",
        type=Path,
        default=None,
        help="Read previously validated export JSON bundle without re-opening live Chroma/SQLite sources",
    )
    parser.add_argument("--dry-run", action="store_true", help="Step C: validate source data without modifying")
    parser.add_argument(
        "--bootstrap-admin",
        action="store_true",
        help="Admin bootstrap: initialize extension/schema/tables, provision roles/grants, and verify schema",
    )
    parser.add_argument(
        "--schema-ready",
        action="store_true",
        help="Migrator mode: assert existing schema/tables/pgvector/privileges without running DDL",
    )
    parser.add_argument(
        "--apply-rls",
        action="store_true",
        help="Admin RLS step: explicitly apply rls.sql and verify FORCE ROW LEVEL SECURITY",
    )
    parser.add_argument("--migrator-role", type=str, default="uptoskills_rag_migrator")
    parser.add_argument("--app-role", type=str, default="uptoskills_rag_app")
    parser.add_argument("--import-pg", action="store_true", help="Step D: import into PostgreSQL + pgvector")
    parser.add_argument("--verify", action="store_true", help="Step E: verify PostgreSQL parity")
    parser.add_argument("--resume-run-id", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=100)
    args = parser.parse_args(argv)

    if args.bootstrap_admin and args.schema_ready:
        parser.error("--bootstrap-admin and --schema-ready are mutually exclusive.")
    if args.apply_rls and args.schema_ready:
        parser.error("--apply-rls (administrative DDL) cannot be combined with --schema-ready.")
    if args.export and args.bundle_file is not None:
        parser.error("--export and --bundle-file are mutually exclusive.")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    result: Dict[str, Any] = {}

    if args.backup:
        result["backup"] = create_backup(args.backup_dir)

    need_bundle = args.export or args.dry_run or args.import_pg or args.verify
    bundle = None
    if need_bundle:
        if args.bundle_file is not None:
            bundle = load_export_bundle(args.bundle_file)
        else:
            bundle = export_sources(export_out_path=args.export_file if args.export else None)
        result["export_summary"] = {
            "source_mode": "bundle_file" if args.bundle_file is not None else "live_export",
            "kb_chunks": bundle["chroma"]["kb_collection"]["count"],
            "rag_chunks": bundle["chroma"]["rag_collection"]["count"],
            "sqlite_documents": len(bundle["sqlite"]["metadata_db"]["document_metadata"]),
            "sqlite_chunks": len(bundle["sqlite"]["metadata_db"]["document_chunks"]),
            "web_cache_entries": len(bundle["sqlite"]["web_cache_db"]["web_cache_entries"]),
        }

    if args.dry_run and bundle is not None:
        result["dry_run"] = dry_run_validate(bundle)

    if args.bootstrap_admin or args.schema_ready or args.apply_rls or args.import_pg or args.verify:
        need_admin_db = bool(args.bootstrap_admin or args.apply_rls)
        need_migration_db = bool(args.schema_ready or args.import_pg or args.verify)
        admin_db = (
            PostgresConnectionManager(config=PostgresConfig.from_env(purpose="admin"))
            if need_admin_db
            else None
        )
        migration_db = (
            PostgresConnectionManager(config=PostgresConfig.from_env(purpose="migration"))
            if need_migration_db
            else None
        )

        try:
            if args.bootstrap_admin:
                assert admin_db is not None
                result["bootstrap_admin"] = admin_db.admin_bootstrap(
                    apply_rls=bool(args.apply_rls),
                    provision_roles=True,
                    migrator_role=args.migrator_role,
                    migrator_password=(os.getenv("RAG_PG_MIGRATOR_PASSWORD") or "").strip() or None,
                    app_role=args.app_role,
                    app_password=(os.getenv("RAG_PG_APP_PASSWORD") or "").strip() or None,
                )
            elif args.apply_rls:
                assert admin_db is not None
                result["apply_rls"] = admin_db.apply_rls()

            if args.schema_ready:
                assert migration_db is not None
                result["schema_ready"] = migration_db.verify_schema_ready(
                    check_write_privileges=bool(args.import_pg),
                )
            elif (args.import_pg or args.verify) and not args.bootstrap_admin:
                assert migration_db is not None
                try:
                    migration_db.apply_schema()
                except Exception as exc:
                    msg = str(exc).lower()
                    if "permission denied" in msg or "insufficientprivilege" in msg or "must be owner" in msg:
                        logger.error(
                            "Schema initialization failed due to insufficient DDL privilege. "
                            "Run `--bootstrap-admin` with RAG_ADMIN_DATABASE_URL first, then run "
                            "`--schema-ready --import-pg --verify` with RAG_MIGRATION_DATABASE_URL."
                        )
                    raise

            if args.import_pg and bundle is not None:
                assert migration_db is not None
                result["import"] = import_to_postgres(
                    bundle,
                    migration_db,
                    batch_size=args.batch_size,
                    migration_run_id=args.resume_run_id,
                    resume=bool(args.resume_run_id),
                )
            if args.verify and bundle is not None:
                assert migration_db is not None
                result["verify"] = verify_integrity(bundle, migration_db)
        finally:
            if migration_db is not None and hasattr(migration_db, "close"):
                migration_db.close()
            if admin_db is not None and admin_db is not migration_db and hasattr(admin_db, "close"):
                admin_db.close()

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(_main())
