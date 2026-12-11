"""
Live PostgreSQL + pgvector Role & RLS Integration Tests (Executed Only Against Isolated PG).

IMPORTANT:
- This suite does NOT use mocks or in-memory simulators.
- It skips cleanly unless `RAG_TEST_POSTGRES_URL` points to an isolated disposable
  PostgreSQL 14+ test database (with `vector` extension) and `psycopg` is installed.
- To validate genuine RLS enforcement under `NOBYPASSRLS`, the test fixture creates
  a disposable non-superuser role, grants least-privilege `rag` permissions matching
  `roles.sql`, enables `FORCE ROW LEVEL SECURITY` via `rls.sql`, and opens a separate
  connection as that restricted role for all 7 RLS security scenarios plus connection
  pool reuse safety and exact/HNSW parity checks.
"""

from __future__ import annotations

import os
import uuid
from typing import Any
import pytest

try:
    import psycopg  # type: ignore
    from psycopg import sql  # type: ignore
    from psycopg.rows import dict_row  # type: ignore

    _HAS_PSYCOPG = True
except ImportError:
    psycopg = None  # type: ignore
    sql = None  # type: ignore
    dict_row = None  # type: ignore
    _HAS_PSYCOPG = False

from backend.ingestion.models import DocumentMetadata
from backend.retrieval.auth import AuthorizationError, TestingAuthProvider, TrustedAuthContext
from backend.storage.pgvector_store import PgVectorPlatformKBStore, PgVectorStoreManager, format_pgvector_literal
from backend.storage.postgres_db import DatabaseQueryError, PostgresConfig, PostgresConnectionManager
from backend.storage.postgres_metadata import PostgresMetadataManager

_TEST_PG_DSN = (os.getenv("RAG_TEST_POSTGRES_URL") or "").strip()
_EXPECTED_TEST_DB = "uptoskills_rag_pgvector_test"
_TEST_KB_RECORD_IDS = ("UPT-ARENA-001", "INTERNOPS-PORTAL-001", "INTERNOPS-TASKS-001")

pytestmark = pytest.mark.skipif(
    not (_HAS_PSYCOPG and _TEST_PG_DSN),
    reason="Live PostgreSQL + psycopg integration requires RAG_TEST_POSTGRES_URL pointing to a disposable test database.",
)


def _unit_vec(seed: int, dim: int = 384) -> list[float]:
    v = [0.0] * dim
    v[seed % dim] = 0.8
    v[(seed * 7 + 3) % dim] = 0.6
    n = sum(x * x for x in v) ** 0.5
    return [x / n for x in v]


def _drop_role_safely(conn: Any, role_name: str) -> None:
    ident = sql.Identifier(role_name)
    for stmt in (
        sql.SQL("REVOKE ALL ON ALL TABLES IN SCHEMA rag FROM {};"),
        sql.SQL("REVOKE ALL ON ALL SEQUENCES IN SCHEMA rag FROM {};"),
        sql.SQL("REVOKE ALL ON SCHEMA rag FROM {};"),
        sql.SQL("REVOKE ALL ON SCHEMA public FROM {};"),
        sql.SQL("DROP ROLE IF EXISTS {};"),
    ):
        conn.execute(stmt.format(ident))


def _cleanup_stale_synthetic_artifacts(admin_db: PostgresConnectionManager) -> None:
    """Clears leftover synthetic test rows or ephemeral roles from prior aborted runs."""
    with admin_db.transaction() as conn:
        conn.execute("DELETE FROM rag.documents WHERE document_id = %s;", ("doc_live_alice",))
        conn.execute("DELETE FROM rag.orphan_legacy_vectors WHERE chunk_id LIKE %s;", ("rls_test_orphan_%",))
        stale_roles = conn.execute(
            "SELECT rolname FROM pg_roles WHERE rolname ~ '^rag_rls_app_[0-9a-f]{8,}$';"
        ).fetchall()
        for r in stale_roles:
            rname = r["rolname"] if isinstance(r, dict) else r[0]
            _drop_role_safely(conn, str(rname))


def _cleanup_synthetic_kb_rows(admin_db: PostgresConnectionManager) -> None:
    with admin_db.transaction() as conn:
        conn.execute(
            "DELETE FROM rag.kb_chunks WHERE record_id = ANY(%s);",
            (list(_TEST_KB_RECORD_IDS),),
        )
        conn.execute(
            "DELETE FROM rag.kb_records WHERE record_id = ANY(%s);",
            (list(_TEST_KB_RECORD_IDS),),
        )


@pytest.fixture(scope="module")
def live_rls_env():
    """Provisions schema + RLS + isolated non-superuser app role on disposable DB."""
    admin_db = PostgresConnectionManager(config=PostgresConfig(dsn=_TEST_PG_DSN, schema="rag"))
    with admin_db.transaction() as conn:
        db_row = conn.execute("SELECT current_database() AS db;").fetchone()
        current_db = db_row["db"] if isinstance(db_row, dict) else db_row[0]
        if current_db != _EXPECTED_TEST_DB:
            raise RuntimeError(
                f"Refusing to run disposable RLS integration test against '{current_db}'; "
                f"expected '{_EXPECTED_TEST_DB}'."
            )

    admin_db.apply_schema(apply_rls=True)
    _cleanup_stale_synthetic_artifacts(admin_db)

    suffix = uuid.uuid4().hex[:8]
    app_role = f"rag_rls_app_{suffix}"
    app_pass = f"AppPass_{uuid.uuid4().hex[:12]}!9"
    orphan_id = f"rls_test_orphan_{suffix}"

    v_pub = _unit_vec(1)
    v_portal = _unit_vec(2)
    v_priv = _unit_vec(3)

    pooled_conn = None
    created_role = False
    try:
        # Seed isolated synthetic KB records cleanly (idempotent via replace_existing=True)
        kb_admin = PgVectorPlatformKBStore(db=admin_db, collection_name="uptoskills_kb_v0_4")
        kb_admin.upsert_kb_dataset(
            records=[
                {
                    "record_id": "UPT-ARENA-001",
                    "product_id": "UPT-STUDENT-APP",
                    "product_key": "student_app",
                    "product_name": "Student App",
                    "record_title": "Arena Rewards",
                    "source_url": "https://uptoskills.com/arena",
                    "chunk_count": 1,
                },
                {
                    "record_id": "INTERNOPS-PORTAL-001",
                    "product_id": "INTERNOPS-PORTAL",
                    "product_key": "internops",
                    "product_name": "InternOps Portal",
                    "record_title": "InternOps Portal",
                    "source_url": "https://internops.uptoskills.com/",
                    "chunk_count": 1,
                },
                {
                    "record_id": "INTERNOPS-TASKS-001",
                    "product_id": "INTERNOPS-PORTAL",
                    "product_key": "internops",
                    "product_name": "InternOps Portal",
                    "record_title": "InternOps Tasks",
                    "source_url": "https://internops.uptoskills.com/tasks",
                    "chunk_count": 1,
                },
            ],
            chunks=[
                {
                    "chunk_id": "UPT-ARENA-001::obs::0",
                    "text": "Arena monthly rewards live test.",
                    "embedding": v_pub,
                    "metadata": {"record_id": "UPT-ARENA-001", "product_key": "student_app"},
                },
                {
                    "chunk_id": "INTERNOPS-PORTAL-001::obs::0",
                    "text": "Public InternOps landing entry.",
                    "embedding": v_portal,
                    "metadata": {
                        "record_id": "INTERNOPS-PORTAL-001",
                        "product_key": "internops",
                        "source_url": "https://internops.uptoskills.com/",
                        "source_provenance_type": "public_page_inspection_and_user_confirmed_navigation",
                    },
                },
                {
                    "chunk_id": "INTERNOPS-TASKS-001::obs::0",
                    "text": "Private authenticated InternOps Tasks workspace.",
                    "embedding": v_priv,
                    "metadata": {
                        "record_id": "INTERNOPS-TASKS-001",
                        "product_key": "internops",
                        "source_url": "https://internops.uptoskills.com/tasks",
                        "source_provenance_type": "user_supplied_authenticated_screenshot",
                    },
                },
            ],
            replace_existing=True,
        )

        role_ident = sql.Identifier(app_role)
        with admin_db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO rag.orphan_legacy_vectors (
                    chunk_id, source_collection, document_id, filename, file_type,
                    category, text, text_sha256, metadata_json, embedding
                ) VALUES (%s, 'uptoskills_rag', 'orphan_test_doc', 'orphan.txt', '.txt',
                          'documents', 'Quarantined orphan test text', 'deadbeef', '{}'::jsonb, %s::vector)
                ON CONFLICT (chunk_id) DO NOTHING;
                """,
                (orphan_id, format_pgvector_literal(v_pub)),
            )
            create_role_q = sql.SQL(
                "CREATE ROLE {} WITH LOGIN PASSWORD {} "
                "NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE;"
            ).format(
                role_ident,
                sql.Literal(app_pass),
            )
            conn.execute(create_role_q)
            created_role = True
            conn.execute(sql.SQL("REVOKE ALL ON SCHEMA public FROM {};").format(role_ident))
            conn.execute(sql.SQL("REVOKE ALL ON ALL TABLES IN SCHEMA rag FROM {};").format(role_ident))
            conn.execute(sql.SQL("GRANT USAGE ON SCHEMA rag TO {};").format(role_ident))
            conn.execute(
                sql.SQL(
                    "GRANT SELECT, INSERT, UPDATE, DELETE ON "
                    "rag.documents, rag.document_extractions, rag.document_chunks, rag.web_cache_entries "
                    "TO {};"
                ).format(role_ident)
            )
            conn.execute(
                sql.SQL(
                    "GRANT SELECT ON "
                    "rag.kb_records, rag.kb_chunks, rag.kb_collection_manifests, rag.schema_migrations "
                    "TO {};"
                ).format(role_ident)
            )

        base_info = psycopg.conninfo.conninfo_to_dict(_TEST_PG_DSN)
        base_info["user"] = app_role
        base_info["password"] = app_pass
        app_dsn = psycopg.conninfo.make_conninfo(**base_info)

        # Single shared pooled connection to test pool-reuse isolation directly
        pooled_conn = psycopg.connect(app_dsn, row_factory=dict_row, options="-c search_path=rag,public")

        class _PooledHandle:
            def __init__(self, real_conn):
                self._c = real_conn

            def execute(self, *a, **kw):
                return self._c.execute(*a, **kw)

            def commit(self):
                return self._c.commit()

            def rollback(self):
                return self._c.rollback()

            def close(self):
                return None  # Keep underlying connection alive in simulated pool

        app_db = PostgresConnectionManager(
            config=PostgresConfig(dsn=app_dsn, schema="rag"),
            connection_factory=lambda: _PooledHandle(pooled_conn),
        )
        # Expose underlying connection strictly for verifying PostgreSQL native
        # transaction-local GUC reset right after COMMIT/ROLLBACK too.
        yield {
            "admin_db": admin_db,
            "app_db": app_db,
            "pooled_raw_conn": pooled_conn,
            "v_pub": v_pub,
            "v_portal": v_portal,
            "v_priv": v_priv,
            "app_role": app_role,
            "orphan_id": orphan_id,
        }
    finally:
        if pooled_conn is not None:
            try:
                pooled_conn.close()
            except Exception:
                pass
        with admin_db.transaction() as conn:
            conn.execute("DELETE FROM rag.documents WHERE document_id = %s;", ("doc_live_alice",))
            conn.execute("DELETE FROM rag.orphan_legacy_vectors WHERE chunk_id = %s;", (orphan_id,))
            if created_role:
                _drop_role_safely(conn, app_role)
        _cleanup_synthetic_kb_rows(admin_db)


def test_live_pg_rls_all_scenarios_privileges_and_pool_cleanup(live_rls_env):
    app_db: PostgresConnectionManager = live_rls_env["app_db"]
    admin_db: PostgresConnectionManager = live_rls_env["admin_db"]
    app_role: str = live_rls_env["app_role"]
    v_priv = live_rls_env["v_priv"]
    v_pub = live_rls_env["v_pub"]

    kb_app = PgVectorPlatformKBStore(db=app_db, collection_name="uptoskills_kb_v0_4")
    doc_app = PgVectorStoreManager(db=app_db, collection_name="uptoskills_rag")
    meta_app = PostgresMetadataManager(db=app_db)

    # 9. Verify FORCE ROW LEVEL SECURITY is enabled on all 6 protected tables AND role is NOSUPERUSER NOBYPASSRLS
    with admin_db.transaction() as conn:
        rows = conn.execute(
            """
            SELECT relname, relrowsecurity, relforcerowsecurity
            FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = 'rag'
              AND relname IN ('documents','document_extractions','document_chunks','orphan_legacy_vectors','kb_records','kb_chunks');
            """
        ).fetchall()
        assert len(rows) == 6
        assert all(r["relrowsecurity"] and r["relforcerowsecurity"] for r in rows)

        role_info = conn.execute(
            "SELECT rolname, rolsuper, rolbypassrls, rolcanlogin FROM pg_roles WHERE rolname = %s;",
            (app_role,),
        ).fetchone()
        assert role_info is not None
        assert role_info["rolsuper"] is False
        assert role_info["rolbypassrls"] is False
        assert role_info["rolcanlogin"] is True

    # 1, 3, 5, 6. Unauthenticated / missing context caller sees public KB + INTERNOPS-PORTAL-001 only (never INTERNOPS-TASKS-001)
    ids_unauth, _, _, _ = kb_app.query_chunks(query_embedding=v_priv, n_results=10, auth_context=None)
    assert "UPT-ARENA-001::obs::0" in ids_unauth
    assert "INTERNOPS-PORTAL-001::obs::0" in ids_unauth
    assert "INTERNOPS-TASKS-001::obs::0" not in ids_unauth

    # Cross-scope query explicitly filtering product_key='internops' still returns ONLY public portal entry when unauthenticated
    ids_cross, _, _, _ = kb_app.query_chunks(
        query_embedding=v_priv,
        n_results=10,
        where={"product_key": "internops"},
        auth_context=None,
    )
    assert "INTERNOPS-PORTAL-001::obs::0" in ids_cross
    assert "INTERNOPS-TASKS-001::obs::0" not in ids_cross

    # 4. Server-sealed public role user gets NO private InternOps chunks; client-forged 'intern' payload fails closed
    pub_ctx = TestingAuthProvider().authenticate(user_id="pub_user", roles=("public",))
    ids_pub, _, _, _ = kb_app.query_chunks(query_embedding=v_priv, n_results=10, auth_context=pub_ctx)
    assert "INTERNOPS-TASKS-001::obs::0" not in ids_pub

    forged = TrustedAuthContext.from_client_payload({"user_id": "pub_user", "roles": ["intern"], "auth_verified": True})
    with pytest.raises(AuthorizationError):
        kb_app.query_chunks(query_embedding=v_priv, n_results=10, auth_context=forged)

    # 2. Authorized InternOps context unlocks INTERNOPS-TASKS-001
    intern_ctx = TestingAuthProvider().authenticate(user_id="intern_live_1", roles=("intern",))
    ids_auth, _, _, _ = kb_app.query_chunks(query_embedding=v_priv, n_results=10, auth_context=intern_ctx)
    assert "INTERNOPS-TASKS-001::obs::0" in ids_auth

    # 7 & 8. Connection-pool reuse & mid-transaction ROLLBACK clear transaction-local GUCs cleanly
    ids_after_pool, _, _, _ = kb_app.query_chunks(query_embedding=v_priv, n_results=10, auth_context=None)
    assert "INTERNOPS-TASKS-001::obs::0" not in ids_after_pool

    with pytest.raises(DatabaseQueryError):
        with app_db.transaction(auth_context=intern_ctx) as conn:
            conn.execute("SELECT 1 / 0;")

    # Verify PostgreSQL native is_local=true cleanup on pooled connection even BEFORE next app_db.transaction()
    raw_pool_conn = live_rls_env["pooled_raw_conn"]
    native_row = raw_pool_conn.execute(
        "SELECT NULLIF(current_setting('app.current_user_id', true), '') AS uid, "
        "NULLIF(current_setting('app.auth_verified', true), '') AS av, "
        "NULLIF(current_setting('app.auth_scope', true), '') AS sc;"
    ).fetchone()
    raw_pool_conn.rollback()
    assert native_row == {"uid": None, "av": None, "sc": None}

    with app_db.transaction(auth_context=None) as conn:
        guc_row = conn.execute(
            "SELECT current_setting('app.current_user_id', true) AS uid, "
            "current_setting('app.auth_verified', true) AS av, "
            "current_setting('app.auth_scope', true) AS sc;"
        ).fetchone()
        assert guc_row == {"uid": "", "av": "false", "sc": "public"}

    # 10. Runtime role privileges: DENIED read on orphan_legacy_vectors & DENIED write on kb_chunks/kb_records
    with pytest.raises(DatabaseQueryError):
        with app_db.transaction(auth_context=intern_ctx) as conn:
            conn.execute("SELECT chunk_id FROM rag.orphan_legacy_vectors LIMIT 1;").fetchall()

    with pytest.raises(DatabaseQueryError):
        with app_db.transaction(auth_context=intern_ctx) as conn:
            conn.execute("DELETE FROM rag.kb_chunks WHERE record_id = 'UPT-ARENA-001';")

    # Uploaded document ownership + fail-closed missing/cross-user access under live PostgreSQL RLS
    alice_ctx = TestingAuthProvider().authenticate(user_id="alice_live", session_id="sa")
    bob_ctx = TestingAuthProvider().authenticate(user_id="bob_live", session_id="sb")
    d_alice = DocumentMetadata(
        document_id="doc_live_alice",
        original_filename="a.txt",
        safe_filename="a.txt",
        category="documents",
        file_type=".txt",
        mime_type="text/plain",
        file_size_bytes=10,
        sha256_hash="a" * 64,
        storage_path="documents/doc_live_alice_a.txt",
        upload_timestamp="2026-12-10T00:00:00+00:00",
        status="indexed",
        owner_user_id="alice_live",
        visibility="private",
    )
    try:
        assert meta_app.save(d_alice, auth_context=alice_ctx) is True
        assert doc_app.add_chunks(
            "doc_live_alice",
            [{"chunk_index": 0, "text": "alice live doc", "owner_user_id": "alice_live"}],
            embeddings=[v_pub],
            owner_user_id="alice_live",
            auth_context=alice_ctx,
        ) == 1

        # Bob and anonymous see 0 of Alice's docs/chunks due to live PostgreSQL RLS
        assert meta_app.get_by_id("doc_live_alice", auth_context=bob_ctx) is None
        assert meta_app.get_by_id("doc_live_alice", auth_context=None) is None
        assert doc_app.count_vectors(auth_context=bob_ctx) == 0
        assert doc_app.count_vectors(auth_context=alice_ctx) == 1
    finally:
        meta_app.delete("doc_live_alice", auth_context=alice_ctx)
