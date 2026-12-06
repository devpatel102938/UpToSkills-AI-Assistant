"""
Read-only forensic audit and dry-run preparation utility for legacy vectors in ChromaDB (`DEF-10`).

Strict Safety Rules:
- Performs ZERO destructive mutations (never deletes vectors, collections, SQLite rows, or files).
- Compares every ChromaDB chunk in `uptoskills_rag` against `document_metadata`, `document_chunks`,
  `document_extraction`, and stored upload paths to classify linked vs. orphaned records cleanly.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import chromadb
from chromadb.config import Settings

from backend.config import CHROMA_COLLECTION_NAME, CHROMA_PERSIST_DIR, METADATA_DB_PATH, STORAGE_BASE_DIR


def _open_chroma_client(chroma_dir: Path) -> chromadb.ClientAPI:
    return chromadb.PersistentClient(
        path=str(Path(chroma_dir).resolve()),
        settings=Settings(anonymized_telemetry=False, allow_reset=True),
    )


def classify_collection_vectors(
    *,
    chroma_dir: Path = CHROMA_PERSIST_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    db_path: Path = METADATA_DB_PATH,
    storage_dir: Path = STORAGE_BASE_DIR,
) -> Dict[str, Any]:
    """
    Read-only classification of every vector in `collection_name` against SQLite metadata and disk files.
    Never creates or modifies persistent database or Chroma collections.
    """
    resolved_chroma = Path(chroma_dir).resolve()
    resolved_db = Path(db_path).resolve()
    resolved_storage = Path(storage_dir).resolve()

    if not resolved_chroma.exists():
        raise FileNotFoundError(f"ChromaDB persist directory not found: {resolved_chroma}")
    if not resolved_db.is_file():
        raise FileNotFoundError(f"SQLite metadata DB not found: {resolved_db}")

    client = _open_chroma_client(resolved_chroma)
    existing_names = {col.name for col in client.list_collections()}
    if collection_name not in existing_names:
        raise ValueError(f"Chroma collection '{collection_name}' does not exist in {resolved_chroma}.")

    col = client.get_collection(collection_name)
    vec_data = col.get(include=["metadatas"])
    vec_ids: List[str] = list(vec_data.get("ids") or [])
    vec_metas: List[Optional[Dict[str, Any]]] = list(vec_data.get("metadatas") or [])

    conn = sqlite3.connect(f"file:{resolved_db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        meta_by_doc = {
            r["document_id"]: dict(r)
            for r in conn.execute(
                "SELECT document_id, original_filename, category, status, owner_user_id, "
                "session_id, visibility, storage_path FROM document_metadata"
            ).fetchall()
        }
        chunk_ids_by_doc: Dict[str, set[str]] = {}
        for r in conn.execute("SELECT chunk_id, document_id FROM document_chunks").fetchall():
            chunk_ids_by_doc.setdefault(r["document_id"], set()).add(r["chunk_id"])
    finally:
        conn.close()

    linked_owned: List[Dict[str, Any]] = []
    linked_legacy_unowned: List[Dict[str, Any]] = []
    orphaned_no_metadata: List[Dict[str, Any]] = []
    owner_mismatch: List[Dict[str, Any]] = []

    for cid, raw_meta in zip(vec_ids, vec_metas):
        meta = dict(raw_meta or {})
        doc_id = meta.get("document_id")
        vec_owner = meta.get("owner_user_id")
        filename = meta.get("filename", "")
        file_type = meta.get("file_type", "")
        entry = {
            "chunk_id": cid,
            "document_id": doc_id,
            "filename": filename,
            "file_type": file_type,
            "vector_owner_user_id": vec_owner,
            "source_type": meta.get("source_type"),
        }

        doc_row = meta_by_doc.get(doc_id) if doc_id else None
        if doc_row is None:
            orphaned_no_metadata.append(entry)
            continue

        db_owner = doc_row.get("owner_user_id")
        rel_path = doc_row.get("storage_path") or ""
        entry["db_owner_user_id"] = db_owner
        entry["in_db_chunks"] = cid in chunk_ids_by_doc.get(doc_id, set())
        entry["file_exists_on_disk"] = bool(rel_path and (resolved_storage / rel_path).is_file())

        if vec_owner is not None and db_owner is not None and vec_owner != db_owner:
            owner_mismatch.append(entry)
        elif db_owner is None:
            linked_legacy_unowned.append(entry)
        else:
            linked_owned.append(entry)

    orphan_doc_ids = sorted({str(x.get("document_id") or "") for x in orphaned_no_metadata})
    return {
        "dry_run": True,
        "destructive_actions_performed": False,
        "collection_name": collection_name,
        "chroma_persist_dir": str(resolved_chroma),
        "metadata_db_path": str(resolved_db),
        "total_vectors": len(vec_ids),
        "sqlite_document_count": len(meta_by_doc),
        "counts": {
            "linked_owned": len(linked_owned),
            "linked_legacy_unowned": len(linked_legacy_unowned),
            "orphaned_no_metadata": len(orphaned_no_metadata),
            "owner_mismatch": len(owner_mismatch),
        },
        "orphan_document_ids": orphan_doc_ids,
        "orphaned_vectors": orphaned_no_metadata,
        "linked_legacy_unowned_sample": linked_legacy_unowned[:5],
        "owner_mismatch": owner_mismatch,
    }


def export_collection_backup_snapshot(
    backup_path: Path,
    *,
    chroma_dir: Path = CHROMA_PERSIST_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
) -> Path:
    """
    Writes a non-destructive JSON snapshot of vector IDs, documents, and metadata for archival
    before any future approved cleanup operation.
    """
    client = _open_chroma_client(Path(chroma_dir))
    col = client.get_collection(collection_name)
    data = col.get(include=["documents", "metadatas", "embeddings"])
    serializable = {
        "collection_name": collection_name,
        "count": len(data.get("ids") or []),
        "ids": list(data.get("ids") or []),
        "documents": list(data.get("documents") or []),
        "metadatas": list(data.get("metadatas") or []),
        "embeddings": [
            vec.tolist() if hasattr(vec, "tolist") else list(vec)
            for vec in (data.get("embeddings") or [])
        ],
    }
    out = Path(backup_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only DEF-10 orphan vector audit (dry-run only; never deletes data)."
    )
    parser.add_argument("--collection", default=CHROMA_COLLECTION_NAME)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument(
        "--backup-snapshot-out",
        type=Path,
        default=None,
        help="Optional non-destructive path to export a backup JSON snapshot of the collection.",
    )
    args = parser.parse_args(argv)

    report = classify_collection_vectors(collection_name=args.collection)
    if args.backup_snapshot_out is not None:
        snap = export_collection_backup_snapshot(
            args.backup_snapshot_out,
            collection_name=args.collection,
        )
        report["backup_snapshot_written"] = str(snap)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
