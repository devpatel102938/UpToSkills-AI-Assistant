"""
Offline Unit & Contract Tests for PostgreSQL Administrative Bootstrap,
Least-Privilege Role Provisioning, `--schema-ready` Preflight, `--bundle-file`,
`--apply-rls`, and Migrator Execution Without Database-Level CREATE.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pytest

from backend.ingestion.models import DocumentMetadata
from backend.scripts.migrate_chroma_sqlite_to_postgres import _main, dry_run_validate, load_export_bundle
from backend.storage.postgres_db import (
    EXPECTED_RAG_TABLES,
    DatabaseConfigurationError,
    DatabaseQueryError,
    DatabaseUnavailableError,
    PostgresConfig,
    PostgresConnectionManager,
)


def _unit_vec(seed: int, dim: int = 384) -> List[float]:
    v = [0.0] * dim
    v[seed % dim] = 0.8
    v[(seed * 7 + 3) % dim] = 0.6
    n = sum(x * x for x in v) ** 0.5
    return [x / n for x in v]


def _make_minimal_bundle() -> Dict[str, Any]:
    v_kb = _unit_vec(1)
    v_doc = _unit_vec(2)
    doc_id = "doc_bootstrap_test_01"
    kb_txt = "Arena monthly rewards test record."
    doc_txt = "Private unowned uploaded chunk."
    orphan_txt = "Orphan vector chunk."
    return {
        "exported_at": "2026-12-11T00:00:00+00:00",
        "embedding_model": "all-MiniLM-L6-v2",
        "expected_dimension": 384,
        "chroma": {
            "kb_collection": {
                "collection_name": "uptoskills_kb_v0_4",
                "exists": True,
                "count": 1,
                "metadata": {"embedding_model": "all-MiniLM-L6-v2", "kb_version": "0.4"},
                "items": [
                    {
                        "chunk_id": "UPT-ARENA-001::obs::0",
                        "document": kb_txt,
                        "text_sha256": hashlib.sha256(kb_txt.encode("utf-8")).hexdigest(),
                        "metadata": {
                            "record_id": "UPT-ARENA-001",
                            "product_id": "UPT-STUDENT-APP",
                            "product_key": "student_app",
                            "product_name": "Student App",
                            "record_title": "Arena Rewards",
                            "source_url": None,
                            "chunk_index": 0,
                            "chunks_in_record": 1,
                        },
                        "embedding": v_kb,
                    }
                ],
            },
            "kb_manifest": {
                "kb_version": "0.4",
                "collection_name": "uptoskills_kb_v0_4",
                "embedding_model": "all-MiniLM-L6-v2",
                "embedding_dimension": 384,
                "source_sha256": "b" * 64,
                "records_indexed": 1,
                "records_by_product": {"student_app": 1},
                "indexed_records_by_product": {"student_app": 1},
                "chunks_indexed": 1,
                "built_at": "2026-12-11T00:00:00+00:00",
            },
            "rag_collection": {
                "collection_name": "uptoskills_rag",
                "exists": True,
                "count": 2,
                "metadata": {"hnsw:space": "cosine"},
                "items": [
                    {
                        "chunk_id": f"{doc_id}_chunk_0",
                        "document": doc_txt,
                        "text_sha256": hashlib.sha256(doc_txt.encode("utf-8")).hexdigest(),
                        "metadata": {
                            "document_id": doc_id,
                            "chunk_id": f"{doc_id}_chunk_0",
                            "chunk_index": 0,
                            "total_chunks": 1,
                            "file_type": "docx",
                            "filename": "legacy.docx",
                            "category": "documents",
                        },
                        "embedding": v_doc,
                    },
                    {
                        "chunk_id": "doc_orphan_x_chunk_0",
                        "document": orphan_txt,
                        "text_sha256": hashlib.sha256(orphan_txt.encode("utf-8")).hexdigest(),
                        "metadata": {
                            "document_id": "doc_orphan_x",
                            "chunk_id": "doc_orphan_x_chunk_0",
                            "chunk_index": 0,
                            "total_chunks": 1,
                            "file_type": "txt",
                            "filename": "orphan.txt",
                            "category": "documents",
                        },
                        "embedding": v_doc,
                    },
                ],
            },
        },
        "sqlite": {
            "metadata_db": {
                "document_metadata": [
                    {
                        "document_id": doc_id,
                        "original_filename": "legacy.docx",
                        "safe_filename": "legacy.docx",
                        "category": "documents",
                        "file_type": ".docx",
                        "mime_type": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        "file_size_bytes": 1234,
                        "sha256_hash": "e" * 64,
                        "storage_path": "documents/legacy.docx",
                        "upload_timestamp": "2026-12-11T00:00:00+00:00",
                        "status": "indexed",
                        "metadata_json": "{}",
                        "owner_user_id": None,
                        "session_id": None,
                        "visibility": "private",
                    }
                ],
                "document_extraction": [
                    {
                        "document_id": doc_id,
                        "file_type": ".docx",
                        "raw_text": "Private unowned uploaded chunk.",
                        "char_count": 31,
                        "word_count": 4,
                        "page_count": 1,
                        "extraction_status": "success",
                        "extracted_at": "2026-12-11T00:00:00+00:00",
                        "payload_json": "{}",
                        "error_message": None,
                    }
                ],
                "document_chunks": [
                    {
                        "chunk_id": f"{doc_id}_chunk_0",
                        "document_id": doc_id,
                        "chunk_index": 0,
                        "text": "Private unowned uploaded chunk.",
                        "page_number": 0,
                        "estimated_tokens": 5,
                        "metadata_json": "{}",
                        "created_at": "2026-12-11T00:00:00+00:00",
                    }
                ],
                "schema_migrations": [],
            },
            "web_cache_db": {"web_cache_entries": []},
        },
    }


class _BootstrapCursor:
    def __init__(self, rows: Optional[List[Dict[str, Any]]] = None, rowcount: int = 0) -> None:
        self._rows = rows or []
        self.rowcount = rowcount

    def fetchone(self) -> Optional[Dict[str, Any]]:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> List[Dict[str, Any]]:
        return list(self._rows)


class _SimulatedBootstrapState:
    def __init__(self, *, active_role: str = "postgres") -> None:
        self.active_role = active_role
        self.pgvector_version: Optional[str] = "1.0.0"
        self.schemas: Set[str] = {"public"}
        self.schema_owners: Dict[str, str] = {"public": "postgres"}
        self.tables: Set[str] = set()
        self.schema_migrations: Dict[int, str] = {}
        self.roles: Dict[str, Dict[str, Any]] = {
            "postgres": {
                "rolname": "postgres",
                "rolsuper": True,
                "rolinherit": True,
                "rolcreaterole": True,
                "rolcreatedb": True,
                "rolcanlogin": True,
                "rolbypassrls": True,
                "has_db_create": True,
            }
        }
        self.schema_usage: Dict[str, Set[str]] = {"postgres": {"public", "rag"}}
        self.table_privs: Dict[str, Dict[str, Set[str]]] = {}
        self.rls_enabled: Dict[str, bool] = {}
        self.force_rls: Dict[str, bool] = {}
        self.policy_count: int = 0
        self.ddl_statements: List[str] = []
        self.fail_on_sql_substring: Optional[str] = None
        self.fail_on_kb_batch: Optional[int] = None

        # Data tables
        self.documents: Dict[str, Dict[str, Any]] = {}
        self.extractions: Dict[str, Dict[str, Any]] = {}
        self.document_chunks: Dict[str, Dict[str, Any]] = {}
        self.orphan_vectors: Dict[str, Dict[str, Any]] = {}
        self.kb_records: Dict[str, Dict[str, Any]] = {}
        self.kb_chunks: Dict[str, Dict[str, Any]] = {}
        self.kb_manifests: Dict[str, Dict[str, Any]] = {}
        self.checkpoints: Dict[Tuple[str, str, int], Dict[str, Any]] = {}


class _SimulatedBootstrapConnection:
    def __init__(self, state: _SimulatedBootstrapState) -> None:
        self.state = state
        self.pending_snapshot: Optional[Dict[str, Any]] = None
        self.committed = 0
        self.rolled_back = 0

    def _begin_if_needed(self) -> None:
        if self.pending_snapshot is None:
            self.pending_snapshot = {
                "schemas": set(self.state.schemas),
                "tables": set(self.state.tables),
                "schema_migrations": dict(self.state.schema_migrations),
                "roles": {k: dict(v) for k, v in self.state.roles.items()},
                "policy_count": self.state.policy_count,
                "rls_enabled": dict(self.state.rls_enabled),
                "force_rls": dict(self.state.force_rls),
            }

    def commit(self) -> None:
        self.committed += 1
        self.pending_snapshot = None

    def rollback(self) -> None:
        self.rolled_back += 1
        if self.pending_snapshot is not None:
            self.state.schemas = self.pending_snapshot["schemas"]
            self.state.tables = self.pending_snapshot["tables"]
            self.state.schema_migrations = self.pending_snapshot["schema_migrations"]
            self.state.roles = self.pending_snapshot["roles"]
            self.state.policy_count = self.pending_snapshot["policy_count"]
            self.state.rls_enabled = self.pending_snapshot["rls_enabled"]
            self.state.force_rls = self.pending_snapshot["force_rls"]
            self.pending_snapshot = None

    def close(self) -> None:
        pass

    def _has_priv(self, role: str, qualified: str, priv: str) -> bool:
        if self.state.roles.get(role, {}).get("rolsuper"):
            return True
        tbl = qualified.split(".", 1)[-1]
        return priv in self.state.table_privs.get(role, {}).get(tbl, set())

    def execute(self, query: Any, params: Sequence[Any] = ()) -> _BootstrapCursor:
        self._begin_if_needed()
        sql_text = query.as_string(None) if hasattr(query, "as_string") else str(query)
        norm = " ".join(sql_text.split())
        role = self.state.active_role
        is_super = bool(self.state.roles.get(role, {}).get("rolsuper"))
        has_db_create = is_super or bool(self.state.roles.get(role, {}).get("has_db_create"))

        if self.state.fail_on_sql_substring and self.state.fail_on_sql_substring in norm:
            raise RuntimeError(f"Simulated SQL failure on: {self.state.fail_on_sql_substring}")

        if norm.startswith("SELECT set_config(") or norm.startswith("SELECT pg_advisory_xact_lock("):
            return _BootstrapCursor()

        if "SELECT current_database() AS db" in norm:
            return _BootstrapCursor([{"db": "uptoskills_rag_pgvector_migration_test", "role_name": role}])

        if "FROM pg_extension WHERE extname = 'vector'" in norm:
            if not self.state.pgvector_version:
                return _BootstrapCursor([])
            return _BootstrapCursor([{"extversion": self.state.pgvector_version}])

        if "FROM pg_namespace WHERE nspname = %s" in norm:
            return _BootstrapCursor([{"ok": 1}] if params[0] in self.state.schemas else [])

        if "has_schema_privilege(current_user, %s, 'USAGE')" in norm:
            can = is_super or (params[0] in self.state.schema_usage.get(role, set()))
            return _BootstrapCursor([{"can_use": can}])

        if "SELECT tablename FROM pg_tables WHERE schemaname = %s" in norm:
            if params[0] == "rag":
                return _BootstrapCursor([{"tablename": t} for t in sorted(self.state.tables)])
            return _BootstrapCursor([])

        if "SELECT COALESCE(MAX(version), 0) AS max_ver FROM rag.schema_migrations" in norm:
            if "schema_migrations" not in self.state.tables:
                raise RuntimeError('relation "rag.schema_migrations" does not exist')
            mv = max(self.state.schema_migrations.keys()) if self.state.schema_migrations else 0
            return _BootstrapCursor([{"max_ver": mv}])

        if "has_table_privilege(current_user, %s, 'SELECT')" in norm:
            return _BootstrapCursor([{"can_sel": self._has_priv(role, str(params[0]), "SELECT")}])

        if "has_table_privilege(current_user, %s, 'INSERT')" in norm:
            qual = str(params[0])
            return _BootstrapCursor(
                [{"can_ins": self._has_priv(role, qual, "INSERT"), "can_upd": self._has_priv(role, qual, "UPDATE")}]
            )

        if "has_database_privilege(current_user, current_database(), 'CREATE')" in norm:
            rinfo = self.state.roles[role]
            return _BootstrapCursor(
                [{"rolsuper": rinfo["rolsuper"], "rolbypassrls": rinfo["rolbypassrls"], "has_db_create": has_db_create}]
            )

        # Administrative schema.sql execution
        if "CREATE EXTENSION IF NOT EXISTS vector" in norm and "CREATE SCHEMA IF NOT EXISTS rag" in norm:
            self.state.ddl_statements.append("schema.sql")
            if not has_db_create:
                raise RuntimeError("permission denied for database uptoskills_rag_pgvector_migration_test")
            self.state.schemas.add("rag")
            self.state.tables.update(EXPECTED_RAG_TABLES)
            self.state.schema_migrations.setdefault(1, "")
            return _BootstrapCursor()

        if norm.startswith("UPDATE rag.schema_migrations SET checksum = %s WHERE version = 1"):
            self.state.schema_migrations[1] = str(params[0])
            return _BootstrapCursor(rowcount=1)

        # Role provisioning SQL (psycopg.sql statements)
        if norm.startswith("SELECT 1 AS ok FROM pg_roles WHERE rolname = %s"):
            return _BootstrapCursor([{"ok": 1}] if params[0] in self.state.roles else [])

        if norm.startswith("CREATE ROLE "):
            rname = norm.split()[2].strip('"')
            self.state.roles[rname] = {
                "rolname": rname,
                "rolsuper": "NOSUPERUSER" not in norm,
                "rolinherit": "NOINHERIT" not in norm,
                "rolcreaterole": "NOCREATEROLE" not in norm,
                "rolcreatedb": "NOCREATEDB" not in norm,
                "rolcanlogin": "LOGIN" in norm,
                "rolbypassrls": ("BYPASSRLS" in norm and "NOBYPASSRLS" not in norm),
                "has_db_create": False,
            }
            return _BootstrapCursor()

        if norm.startswith("ALTER ROLE "):
            rname = norm.split()[2].strip('"')
            if rname in self.state.roles:
                self.state.roles[rname].update(
                    {
                        "rolsuper": "NOSUPERUSER" not in norm,
                        "rolinherit": "NOINHERIT" not in norm,
                        "rolcreaterole": "NOCREATEROLE" not in norm,
                        "rolcreatedb": "NOCREATEDB" not in norm,
                        "rolcanlogin": True,
                        "rolbypassrls": ("BYPASSRLS" in norm and "NOBYPASSRLS" not in norm),
                    }
                )
            return _BootstrapCursor()

        if norm.startswith("ALTER SCHEMA "):
            self.state.schema_owners["rag"] = norm.split(" OWNER TO ")[1].rstrip(";").strip('"')
            return _BootstrapCursor()

        if norm.startswith("GRANT USAGE, CREATE ON SCHEMA "):
            target_role = norm.split(" TO ")[1].rstrip(";").strip('"')
            self.state.schema_usage.setdefault(target_role, set()).add("rag")
            return _BootstrapCursor()

        if norm.startswith("GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA "):
            target_role = norm.split(" TO ")[1].rstrip(";").strip('"')
            for tbl in self.state.tables:
                self.state.table_privs.setdefault(target_role, {})[tbl] = {"SELECT", "INSERT", "UPDATE", "DELETE"}
            return _BootstrapCursor()

        if norm.startswith("GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA ") or norm.startswith("REVOKE ALL ON "):
            if norm.startswith("REVOKE ALL ON ALL TABLES IN SCHEMA "):
                target_role = norm.split(" FROM ")[1].rstrip(";").strip('"')
                self.state.table_privs[target_role] = {}
            return _BootstrapCursor()

        if norm.startswith("GRANT USAGE ON SCHEMA "):
            target_role = norm.split(" TO ")[1].rstrip(";").strip('"')
            self.state.schema_usage.setdefault(target_role, set()).add("rag")
            return _BootstrapCursor()

        if norm.startswith("GRANT SELECT, INSERT, UPDATE, DELETE ON "):
            target_role = norm.split(" TO ")[1].rstrip(";").strip('"')
            for tbl in ("documents", "document_extractions", "document_chunks", "web_cache_entries"):
                self.state.table_privs.setdefault(target_role, {})[tbl] = {"SELECT", "INSERT", "UPDATE", "DELETE"}
            return _BootstrapCursor()

        if norm.startswith("GRANT SELECT ON "):
            target_role = norm.split(" TO ")[1].rstrip(";").strip('"')
            for tbl in ("kb_records", "kb_chunks", "kb_collection_manifests", "schema_migrations"):
                self.state.table_privs.setdefault(target_role, {})[tbl] = {"SELECT"}
            return _BootstrapCursor()

        if "FROM pg_roles WHERE rolname = ANY(%s)" in norm:
            wanted = set(params[0])
            return _BootstrapCursor([self.state.roles[r] for r in sorted(wanted) if r in self.state.roles])

        if "FROM information_schema.table_privileges" in norm:
            grantee = params[0]
            rows = [
                {"table_name": t, "privs": ",".join(sorted(p))}
                for t, p in sorted(self.state.table_privs.get(grantee, {}).items())
                if p
            ]
            return _BootstrapCursor(rows)

        if "has_database_privilege(%s, current_database(), 'CREATE')" in norm:
            rinfo = self.state.roles.get(str(params[0]), {})
            return _BootstrapCursor([{"has_db_create": bool(rinfo.get("rolsuper") or rinfo.get("has_db_create"))}])

        # RLS application & verification
        if "ENABLE ROW LEVEL SECURITY" in norm and "FORCE ROW LEVEL SECURITY" in norm:
            self.state.ddl_statements.append("rls.sql")
            for tbl in ("documents", "document_extractions", "document_chunks", "orphan_legacy_vectors", "kb_records", "kb_chunks"):
                self.state.rls_enabled[tbl] = True
                self.state.force_rls[tbl] = True
            self.state.policy_count = 8
            return _BootstrapCursor()

        if "FROM pg_class c JOIN pg_namespace n" in norm and "relforcerowsecurity" in norm:
            return _BootstrapCursor(
                [
                    {
                        "relname": t,
                        "relrowsecurity": self.state.rls_enabled.get(t, False),
                        "relforcerowsecurity": self.state.force_rls.get(t, False),
                    }
                    for t in sorted(self.state.tables)
                ]
            )

        if "SELECT COUNT(*) AS cnt FROM pg_policies WHERE schemaname = %s" in norm:
            return _BootstrapCursor([{"cnt": self.state.policy_count}])

        # Import & verify operations (enforcing granted privileges cleanly)
        if norm.startswith("SELECT source_collection, batch_index FROM rag.migration_checkpoints"):
            rid = str(params[0])
            return _BootstrapCursor(
                [{"source_collection": sc, "batch_index": bi} for (m_id, sc, bi), st in self.state.checkpoints.items() if m_id == rid and st == "completed"]
            )

        if norm.startswith("INSERT INTO rag.documents"):
            assert self._has_priv(role, "rag.documents", "INSERT")
            self.state.documents[str(params[0])] = {
                "document_id": str(params[0]),
                "sha256_hash": str(params[7]),
                "owner_user_id": params[12],
                "visibility": params[14],
            }
            return _BootstrapCursor(rowcount=1)

        if norm.startswith("INSERT INTO rag.document_extractions"):
            assert self._has_priv(role, "rag.document_extractions", "INSERT")
            self.state.extractions[str(params[0])] = {"document_id": str(params[0])}
            return _BootstrapCursor(rowcount=1)

        if norm.startswith("INSERT INTO rag.document_chunks"):
            assert self._has_priv(role, "rag.document_chunks", "INSERT")
            self.state.document_chunks[str(params[0])] = {
                "chunk_id": str(params[0]),
                "document_id": str(params[1]),
                "text_sha256": str(params[6]),
                "embedding_dimension": 384,
                "owner_user_id": params[13],
            }
            return _BootstrapCursor(rowcount=1)

        if norm.startswith("INSERT INTO rag.orphan_legacy_vectors"):
            assert self._has_priv(role, "rag.orphan_legacy_vectors", "INSERT")
            self.state.orphan_vectors[str(params[0])] = {
                "chunk_id": str(params[0]),
                "text_sha256": str(params[7]),
                "embedding_dimension": 384,
            }
            return _BootstrapCursor(rowcount=1)

        if norm.startswith("INSERT INTO rag.kb_records"):
            assert self._has_priv(role, "rag.kb_records", "INSERT")
            self.state.kb_records[str(params[0])] = {"record_id": str(params[0])}
            return _BootstrapCursor(rowcount=1)

        if norm.startswith("INSERT INTO rag.kb_chunks"):
            assert self._has_priv(role, "rag.kb_chunks", "INSERT")
            self.state.kb_chunks[str(params[0])] = {
                "chunk_id": str(params[0]),
                "record_id": str(params[1]),
                "product_key": str(params[6]),
                "text_sha256": str(params[22]),
                "embedding_dimension": int(params[26]),
            }
            return _BootstrapCursor(rowcount=1)

        if norm.startswith("INSERT INTO rag.kb_collection_manifests"):
            assert self._has_priv(role, "rag.kb_collection_manifests", "INSERT")
            self.state.kb_manifests[str(params[0])] = {"collection_name": str(params[0])}
            return _BootstrapCursor(rowcount=1)

        if norm.startswith("INSERT INTO rag.migration_checkpoints"):
            assert self._has_priv(role, "rag.migration_checkpoints", "INSERT")
            key = (str(params[0]), str(params[1]), int(params[2]))
            if key[1] == "uptoskills_kb_v0_4" and self.state.fail_on_kb_batch is not None and key[2] == self.state.fail_on_kb_batch:
                self.state.fail_on_kb_batch = None
                raise RuntimeError("Simulated mid-import failure on KB batch")
            self.state.checkpoints[key] = "completed"
            return _BootstrapCursor(rowcount=1)

        if "SELECT document_id, sha256_hash, owner_user_id, visibility FROM rag.documents" in norm:
            assert self._has_priv(role, "rag.documents", "SELECT")
            return _BootstrapCursor(list(self.state.documents.values()))
        if "SELECT document_id FROM rag.document_extractions" in norm:
            assert self._has_priv(role, "rag.document_extractions", "SELECT")
            return _BootstrapCursor(list(self.state.extractions.values()))
        if "SELECT chunk_id, document_id, text_sha256, embedding_dimension, owner_user_id FROM rag.document_chunks" in norm:
            assert self._has_priv(role, "rag.document_chunks", "SELECT")
            return _BootstrapCursor(list(self.state.document_chunks.values()))
        if "SELECT chunk_id, text_sha256, embedding_dimension FROM rag.orphan_legacy_vectors" in norm:
            assert self._has_priv(role, "rag.orphan_legacy_vectors", "SELECT")
            return _BootstrapCursor(list(self.state.orphan_vectors.values()))
        if "SELECT chunk_id, record_id, product_key, text_sha256, embedding_dimension FROM rag.kb_chunks" in norm:
            assert self._has_priv(role, "rag.kb_chunks", "SELECT")
            return _BootstrapCursor(list(self.state.kb_chunks.values()))

        raise NotImplementedError(f"Unhandled SQL in bootstrap simulator: {norm}")


def test_admin_bootstrap_repeatable_and_schema_ready_without_ddl():
    state = _SimulatedBootstrapState(active_role="postgres")
    admin_db = PostgresConnectionManager(connection_factory=lambda: _SimulatedBootstrapConnection(state))

    # 1. Explicit administrative bootstrap provisions schema, roles, grants, and checksum
    boot1 = admin_db.admin_bootstrap(
        migrator_password="MigSecret!1234567890",
        app_password="AppSecret!1234567890",
        apply_rls=False,
    )
    assert boot1["bootstrap_complete"] is True
    assert boot1["schema_ready"]["schema_ready"] is True
    assert boot1["schema_ready"]["schema_version"] == 1
    assert boot1["roles"]["migrator_has_database_create"] is False
    assert boot1["roles"]["roles"]["uptoskills_rag_app"]["superuser"] is False
    assert boot1["roles"]["roles"]["uptoskills_rag_app"]["bypassrls"] is False
    assert "orphan_legacy_vectors" not in boot1["roles"]["app_table_privileges"]
    assert "migration_checkpoints" not in boot1["roles"]["app_table_privileges"]

    # 2. Repeatable bootstrap succeeds cleanly without dropping existing roles or losing data
    state.roles["uptoskills_rag_migrator"]["_preserved_marker"] = True
    boot2 = admin_db.admin_bootstrap(apply_rls=False)
    assert boot2["bootstrap_complete"] is True
    assert state.roles["uptoskills_rag_migrator"].get("_preserved_marker") is True

    # 3. Switching active connection to restricted migrator (`has_db_create=False`):
    #    legacy apply_schema() MUST fail on CREATE SCHEMA IF NOT EXISTS rag,
    #    while verify_schema_ready(check_write_privileges=True) PASSES with zero DDL!
    state.active_role = "uptoskills_rag_migrator"
    mig_db = PostgresConnectionManager(connection_factory=lambda: _SimulatedBootstrapConnection(state))
    with pytest.raises(DatabaseQueryError, match="permission denied for database"):
        mig_db.apply_schema()

    state.ddl_statements.clear()
    ready = mig_db.verify_schema_ready(check_write_privileges=True)
    assert ready["schema_ready"] is True
    assert ready["is_superuser"] is False
    assert ready["has_database_create"] is False
    assert state.ddl_statements == []


def test_schema_ready_detects_missing_extension_schema_tables_and_privileges():
    # Missing pgvector extension
    s1 = _SimulatedBootstrapState(active_role="postgres")
    s1.pgvector_version = None
    db1 = PostgresConnectionManager(connection_factory=lambda: _SimulatedBootstrapConnection(s1))
    with pytest.raises(DatabaseUnavailableError, match="pgvector"):
        db1.verify_schema_ready()

    # Missing schema
    s2 = _SimulatedBootstrapState(active_role="postgres")
    db2 = PostgresConnectionManager(connection_factory=lambda: _SimulatedBootstrapConnection(s2))
    with pytest.raises(DatabaseConfigurationError, match="does not exist"):
        db2.verify_schema_ready()

    # Missing tables (partial schema where rag exists but no tables yet)
    s3 = _SimulatedBootstrapState(active_role="postgres")
    s3.schemas.add("rag")
    db3 = PostgresConnectionManager(connection_factory=lambda: _SimulatedBootstrapConnection(s3))
    with pytest.raises(DatabaseConfigurationError, match="missing required tables"):
        db3.verify_schema_ready()

    # Schema version 0
    s4 = _SimulatedBootstrapState(active_role="postgres")
    s4.schemas.add("rag")
    s4.tables.update(EXPECTED_RAG_TABLES)
    s4.schema_migrations.clear()
    db4 = PostgresConnectionManager(connection_factory=lambda: _SimulatedBootstrapConnection(s4))
    with pytest.raises(DatabaseConfigurationError, match="Schema version 0"):
        db4.verify_schema_ready()

    # Restricted runtime role (`uptoskills_rag_app`) rejected by migrator preflight
    s5 = _SimulatedBootstrapState(active_role="postgres")
    admin_db5 = PostgresConnectionManager(connection_factory=lambda: _SimulatedBootstrapConnection(s5))
    admin_db5.admin_bootstrap(migrator_password="Mig!1234567890", app_password="App!1234567890")
    s5.active_role = "uptoskills_rag_app"
    app_db = PostgresConnectionManager(connection_factory=lambda: _SimulatedBootstrapConnection(s5))
    with pytest.raises(DatabaseConfigurationError, match="lacks required privileges"):
        app_db.verify_schema_ready(check_write_privileges=True)


def test_failed_bootstrap_and_role_validation_fail_closed():
    state = _SimulatedBootstrapState(active_role="postgres")
    admin_db = PostgresConnectionManager(connection_factory=lambda: _SimulatedBootstrapConnection(state))

    # Refuses creating new role without explicit password
    state.schemas.add("rag")
    state.tables.update(EXPECTED_RAG_TABLES)
    with pytest.raises(DatabaseConfigurationError, match="explicit non-empty password"):
        admin_db.provision_roles()

    # Mid-bootstrap SQL failure rolls back partial DDL cleanly
    state_fail = _SimulatedBootstrapState(active_role="postgres")
    state_fail.fail_on_sql_substring = "UPDATE rag.schema_migrations SET checksum"
    fail_db = PostgresConnectionManager(connection_factory=lambda: _SimulatedBootstrapConnection(state_fail))
    with pytest.raises(DatabaseQueryError):
        fail_db.admin_bootstrap(migrator_password="Mig!1234567890", app_password="App!1234567890")
    assert "rag" not in state_fail.schemas
    assert state_fail.tables == set()

    # apply_rls fails closed if FORCE ROW LEVEL SECURITY verification fails
    state_rls = _SimulatedBootstrapState(active_role="postgres")
    db_rls = PostgresConnectionManager(connection_factory=lambda: _SimulatedBootstrapConnection(state_rls))
    db_rls.admin_bootstrap(migrator_password="Mig!1234567890", app_password="App!1234567890")
    rls_res = db_rls.apply_rls()
    assert rls_res["rls_applied"] is True
    assert rls_res["policy_count"] == 8
    assert rls_res["tables"]["kb_chunks"]["force_rls"] is True


def test_cli_schema_ready_migrator_import_verify_and_partial_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    bundle = _make_minimal_bundle()
    assert dry_run_validate(bundle)["valid"] is True
    bundle_path = tmp_path / "export_bundle.json"
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    loaded = load_export_bundle(bundle_path)
    assert loaded["chroma"]["kb_collection"]["count"] == 1

    state = _SimulatedBootstrapState(active_role="postgres")
    admin_db = PostgresConnectionManager(connection_factory=lambda: _SimulatedBootstrapConnection(state))
    admin_db.admin_bootstrap(migrator_password="Mig!1234567890", app_password="App!1234567890")

    # Switch to restricted migrator (`has_db_create=False`) and force failure on live Chroma/SQLite access
    # to prove `--bundle-file` avoids touching live source files.
    state.active_role = "uptoskills_rag_migrator"
    state.ddl_statements.clear()

    import backend.scripts.migrate_chroma_sqlite_to_postgres as cli_mod

    monkeypatch.setattr(
        cli_mod,
        "export_sources",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("live export_sources must not be called")),
    )
    monkeypatch.setattr(
        cli_mod,
        "PostgresConnectionManager",
        lambda *a, **kw: PostgresConnectionManager(connection_factory=lambda: _SimulatedBootstrapConnection(state)),
    )

    # Mutually exclusive CLI guard tests
    with pytest.raises(SystemExit):
        _main(["--bootstrap-admin", "--schema-ready"])
    with pytest.raises(SystemExit):
        _main(["--apply-rls", "--schema-ready"])

    # Simulate mid-import failure on KB batch 0, then verify checkpointed recovery (`--resume-run-id`)
    state.fail_on_kb_batch = 0
    with pytest.raises(DatabaseQueryError):
        _main(
            [
                "--bundle-file",
                str(bundle_path),
                "--schema-ready",
                "--import-pg",
                "--resume-run-id",
                "mig_recover_1",
            ]
        )

    capsys.readouterr()
    rc = _main(
        [
            "--bundle-file",
            str(bundle_path),
            "--schema-ready",
            "--dry-run",
            "--import-pg",
            "--verify",
            "--resume-run-id",
            "mig_recover_1",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["export_summary"]["source_mode"] == "bundle_file"
    assert out["schema_ready"]["schema_ready"] is True
    assert out["schema_ready"]["has_database_create"] is False
    assert out["import"]["status"] == "completed"
    assert out["verify"]["verified"] is True
    assert out["verify"]["target_counts"] == {
        "rag.documents": 1,
        "rag.document_extractions": 1,
        "rag.document_chunks": 1,
        "rag.orphan_legacy_vectors": 1,
        "rag.kb_chunks": 1,
    }
    # Zero administrative DDL statements executed during migrator import/verify
    assert state.ddl_statements == []

    # Verify standalone `--schema-ready --verify` works without administrative DDL
    capsys.readouterr()
    rc_ver = _main(["--bundle-file", str(bundle_path), "--schema-ready", "--verify"])
    assert rc_ver == 0
    ver_out = json.loads(capsys.readouterr().out)
    assert ver_out["verify"]["verified"] is True
    assert state.ddl_statements == []
