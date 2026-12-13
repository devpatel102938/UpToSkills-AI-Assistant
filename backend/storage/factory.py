"""
Controlled Storage Backend Resolution for Phase 5 Migration Cutover.

Keeps ChromaDB + SQLite isolated for legacy/test paths while providing a clean,
fail-closed switch to PostgreSQL + pgvector via `RAG_STORAGE_BACKEND=postgres_pgvector`.
Never falls back silently from PostgreSQL to SQLite when Postgres is selected.
"""

from __future__ import annotations

from typing import Any, Optional

from backend import config as _cfg


def resolve_storage_backend(
    explicit_backend: Optional[str] = None,
    *,
    has_legacy_override: bool = False,
    has_pg_override: bool = False,
) -> str:
    """
    Determines active persistence backend without mixing sources of truth.

    Precedence:
      1. Explicit `storage_backend` / `backend` parameter.
      2. Explicit PostgreSQL object injection (`db` / `pg_store` / `pg_kb_store`).
      3. Explicit local SQLite `db_path` / Chroma `persist_dir` / `chroma_client`
         (preserves isolated `tmp_path` unit/benchmark tests safely).
      4. `RAG_STORAGE_BACKEND` environment setting (default: `'chroma_sqlite'`).
    """
    if explicit_backend is not None:
        cleaned = str(explicit_backend).strip().lower()
        if cleaned not in _cfg.SUPPORTED_STORAGE_BACKENDS:
            raise ValueError(
                f"Unsupported storage_backend={explicit_backend!r}; expected one of {_cfg.SUPPORTED_STORAGE_BACKENDS}."
            )
        return cleaned
    if has_pg_override:
        return "postgres_pgvector"
    if has_legacy_override:
        return "chroma_sqlite"
    return _cfg.get_storage_backend()


def create_postgres_connection_manager(
    schema: Optional[str] = None,
    *,
    purpose: str = "app",
):
    from backend.storage.postgres_db import PostgresConfig, PostgresConnectionManager

    return PostgresConnectionManager(
        config=PostgresConfig.from_env(schema=schema, purpose=purpose)
    )
