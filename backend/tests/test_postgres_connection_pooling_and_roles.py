"""
Tests for PostgreSQL Connection Separation (`RAG_APP_DATABASE_URL`,
`RAG_ADMIN_DATABASE_URL`, `RAG_MIGRATION_DATABASE_URL`), Runtime Role Validation,
`psycopg_pool.ConnectionPool` Lifecycle, Pool Size Validation, Password Redaction,
and Non-Fallback Safety.

Includes:
- Deterministic offline unit & pool-lifecycle tests (run unconditionally).
- Live PostgreSQL + `psycopg_pool.ConnectionPool` tests against disposable
  `uptoskills_rag_pgvector_test` when `RAG_TEST_POSTGRES_URL` is configured
  (never touches `.env`, `pgpass.conf`, existing role passwords, or
  `uptoskills_rag_pgvector_migration_test` imported data).
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

from backend import config as _cfg
from backend.ingestion.metadata import MetadataManager
from backend.ingestion.vector_store import VectorStoreManager
from backend.retrieval.auth import TestingAuthProvider
from backend.retrieval.platform_kb import PlatformKBRetrievalError, PlatformKBRetriever
from backend.retrieval.uploaded import UploadedDocumentRetriever, UploadedRetrievalError
from backend.retrieval.web_cache import WebCacheManager
from backend.storage.factory import create_postgres_connection_manager, resolve_storage_backend
from backend.storage.pgvector_store import PgVectorPlatformKBStore, PgVectorStoreManager
from backend.storage.postgres_db import (
    DatabaseConfigurationError,
    DatabaseQueryError,
    DatabaseUnavailableError,
    PostgresConfig,
    PostgresConnectionManager,
    sanitize_dsn,
)
from backend.storage.postgres_metadata import PostgresMetadataManager, PostgresWebCacheManager

_ALL_PG_ENV_VARS = (
    "RAG_APP_DATABASE_URL",
    "RAG_ADMIN_DATABASE_URL",
    "RAG_MIGRATION_DATABASE_URL",
    "RAG_DATABASE_URL",
    "DATABASE_URL",
    "POSTGRES_URL",
    "RAG_PGHOST",
    "PGHOST",
    "RAG_PGPORT",
    "PGPORT",
    "RAG_PGDATABASE",
    "PGDATABASE",
    "RAG_PGUSER",
    "PGUSER",
    "RAG_PGPASSWORD",
    "PGPASSWORD",
    "RAG_PG_POOL_MIN_SIZE",
    "RAG_PG_POOL_MAX_SIZE",
    "RAG_PG_POOL_TIMEOUT_SECONDS",
)


def _clear_pg_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _ALL_PG_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


# ---------------------------------------------------------------------------
# Offline Fake Pool Harness
# ---------------------------------------------------------------------------


class _FakePoolTimeout(TimeoutError):
    """Simulates `psycopg_pool.PoolTimeout` cleanly."""


class _FakePooledConnection:
    def __init__(self, conn_id: int, role_row: Dict[str, Any], state: Dict[str, Any]) -> None:
        self.conn_id = conn_id
        self.role_row = dict(role_row)
        self.state = state
        self.local_gucs: Dict[str, str] = {}
        self.commits = 0
        self.rollbacks = 0
        self.autocommit = False

    def execute(self, sql: str, params: Tuple[Any, ...] = ()) -> Any:
        norm = " ".join(sql.split())

        class _Cur:
            def __init__(self, rows: Optional[List[Dict[str, Any]]] = None) -> None:
                self._rows = rows or []

            def fetchone(self) -> Optional[Dict[str, Any]]:
                return self._rows[0] if self._rows else None

        if self.state.get("fail_next_query"):
            self.state["fail_next_query"] = False
            raise RuntimeError("Simulated mid-transaction SQL failure with SecretPass999")

        if "FROM pg_roles r WHERE r.rolname = current_user" in norm:
            return _Cur([self.role_row])

        if norm.startswith("SELECT set_config('"):
            # Capture GUC updates without requiring regex over SQL literals
            key = norm.split("'")[1]
            if params:
                self.local_gucs[key] = str(params[0])
            else:
                parts = norm.split("'")
                self.local_gucs[key] = parts[3] if len(parts) > 3 else ""
            return _Cur()

        if "SELECT current_setting('app.current_user_id'" in norm:
            return _Cur(
                [
                    {
                        "uid": self.local_gucs.get("app.current_user_id", ""),
                        "av": self.local_gucs.get("app.auth_verified", ""),
                        "sc": self.local_gucs.get("app.auth_scope", ""),
                        "rl": self.local_gucs.get("app.auth_roles", ""),
                        "conn_id": self.conn_id,
                    }
                ]
            )

        if "INSERT INTO scratch_tx" in norm:
            self.state.setdefault("uncommitted", []).append(params[0])
            return _Cur()

        return _Cur([{"ok": 1}])

    def commit(self) -> None:
        self.commits += 1
        uncommitted = self.state.pop("uncommitted", [])
        self.state.setdefault("committed", []).extend(uncommitted)
        self.state.setdefault("guc_snapshots", []).append(dict(self.local_gucs))
        self.local_gucs.clear()

    def rollback(self) -> None:
        self.rollbacks += 1
        self.state.pop("uncommitted", None)
        self.local_gucs.clear()


class _FakePool:
    def __init__(
        self,
        *,
        role_row: Dict[str, Any],
        max_size: int = 2,
        fail_exhaustion: bool = False,
        state: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.role_row = role_row
        self.max_size = max_size
        self.fail_exhaustion = fail_exhaustion
        self.state = state if state is not None else {}
        self.closed = False
        self.close_calls = 0
        self.checkouts = 0
        self._conn = _FakePooledConnection(conn_id=1, role_row=role_row, state=self.state)

    @contextmanager
    def connection(self, timeout: float = 5.0):
        if self.closed:
            raise RuntimeError("Pool already closed")
        if self.fail_exhaustion:
            raise _FakePoolTimeout(f"couldn't get a connection after {timeout} sec")
        self.checkouts += 1
        try:
            yield self._conn
        except Exception:
            self._conn.rollback()
            raise

    def close(self, timeout: float = 5.0) -> None:
        self.closed = True
        self.close_calls += 1

    def get_stats(self) -> Dict[str, int]:
        return {"pool_size": 1, "pool_available": 1, "requests_num": self.checkouts}


def _app_role_row(**overrides: Any) -> Dict[str, Any]:
    row = {
        "role_name": "uptoskills_rag_app",
        "is_superuser": False,
        "has_bypassrls": False,
        "can_createdb": False,
        "can_createrole": False,
        "is_migrator": False,
        "owns_schema": False,
    }
    row.update(overrides)
    return row


# ---------------------------------------------------------------------------
# 1. Separate Database Variables & Non-Fallback Tests
# ---------------------------------------------------------------------------


def test_runtime_never_falls_back_to_admin_migrator_or_legacy_urls(monkeypatch: pytest.MonkeyPatch):
    _clear_pg_env(monkeypatch)
    monkeypatch.setenv("RAG_STORAGE_BACKEND", "postgres_pgvector")
    # Provide every OTHER variable except RAG_APP_DATABASE_URL
    monkeypatch.setenv("RAG_DATABASE_URL", "postgresql://postgres:AdminPw123@localhost:5432/uptoskills")
    monkeypatch.setenv("DATABASE_URL", "postgresql://postgres:AdminPw123@localhost:5432/uptoskills")
    monkeypatch.setenv("POSTGRES_URL", "postgresql://postgres:AdminPw123@localhost:5432/uptoskills")
    monkeypatch.setenv("RAG_ADMIN_DATABASE_URL", "postgresql://postgres:AdminPw123@localhost:5432/uptoskills")
    monkeypatch.setenv("RAG_MIGRATION_DATABASE_URL", "postgresql://uptoskills_rag_migrator:MigPw123@localhost:5432/uptoskills")
    monkeypatch.setenv("RAG_PGHOST", "localhost")
    monkeypatch.setenv("PGHOST", "localhost")
    monkeypatch.setenv("RAG_PGDATABASE", "uptoskills")
    monkeypatch.setenv("PGDATABASE", "uptoskills")

    cfg = PostgresConfig.from_env()
    assert cfg.purpose == "app"
    assert cfg.dsn == ""
    assert cfg.is_configured is False

    # Direct connection manager and factory fail closed naming RAG_APP_DATABASE_URL
    mgr = create_postgres_connection_manager()
    with pytest.raises(DatabaseConfigurationError, match="RAG_APP_DATABASE_URL") as exc_info:
        with mgr.transaction():
            pass
    assert "AdminPw123" not in str(exc_info.value)
    assert "MigPw123" not in str(exc_info.value)

    # Application stores never fall back to legacy/admin/migration DSNs
    meta = MetadataManager()
    assert isinstance(meta, PostgresMetadataManager)
    with pytest.raises(DatabaseConfigurationError, match="RAG_APP_DATABASE_URL"):
        meta.get_by_id("doc_any")

    vec = VectorStoreManager()
    assert isinstance(vec, PgVectorStoreManager)
    with pytest.raises(DatabaseConfigurationError, match="RAG_APP_DATABASE_URL"):
        vec.count_vectors()

    kb = PlatformKBRetriever()
    with pytest.raises(PlatformKBRetrievalError, match="RAG_APP_DATABASE_URL"):
        kb.retrieve(query_text="arena", query_embedding=[0.1] * 384)

    auth = TestingAuthProvider().authenticate(user_id="student_1")
    up = UploadedDocumentRetriever()
    with pytest.raises(UploadedRetrievalError, match="RAG_APP_DATABASE_URL"):
        up.retrieve(query_embedding=[0.1] * 384, auth_context=auth)

    wc = WebCacheManager()
    assert isinstance(wc, PostgresWebCacheManager)
    with pytest.raises(DatabaseConfigurationError, match="RAG_APP_DATABASE_URL"):
        wc.count()


def test_purposes_strictly_isolated_across_app_admin_and_migration(monkeypatch: pytest.MonkeyPatch):
    _clear_pg_env(monkeypatch)
    monkeypatch.setenv("RAG_APP_DATABASE_URL", "postgresql://uptoskills_rag_app:AppSec111@localhost:5432/ragdb")
    monkeypatch.setenv("RAG_ADMIN_DATABASE_URL", "postgresql://postgres:AdmSec222@localhost:5432/ragdb")
    monkeypatch.setenv("RAG_MIGRATION_DATABASE_URL", "postgresql://uptoskills_rag_migrator:MigSec333@localhost:5432/ragdb")

    app_cfg = PostgresConfig.from_env(purpose="app")
    admin_cfg = PostgresConfig.from_env(purpose="admin")
    mig_cfg = PostgresConfig.from_env(purpose="migration")

    assert app_cfg.sanitized_summary()["user"] == "uptoskills_rag_app"
    assert app_cfg.enforce_restricted_role is True
    assert admin_cfg.sanitized_summary()["user"] == "postgres"
    assert admin_cfg.enforce_restricted_role is False
    assert mig_cfg.sanitized_summary()["user"] == "uptoskills_rag_migrator"

    # Admin and migration never fall back across each other or to RAG_DATABASE_URL
    monkeypatch.delenv("RAG_ADMIN_DATABASE_URL")
    monkeypatch.setenv("RAG_DATABASE_URL", "postgresql://postgres:LegacySec444@localhost:5432/ragdb")
    admin_missing = PostgresConnectionManager(config=PostgresConfig.from_env(purpose="admin"))
    with pytest.raises(DatabaseConfigurationError, match="RAG_ADMIN_DATABASE_URL"):
        with admin_missing.transaction():
            pass

    monkeypatch.delenv("RAG_MIGRATION_DATABASE_URL")
    mig_missing = PostgresConnectionManager(config=PostgresConfig.from_env(purpose="migration"))
    with pytest.raises(DatabaseConfigurationError, match="RAG_MIGRATION_DATABASE_URL"):
        with mig_missing.transaction():
            pass


# ---------------------------------------------------------------------------
# 2. Runtime Role Validation & Secret Redaction
# ---------------------------------------------------------------------------


def test_runtime_rejects_privileged_usernames_and_live_role_attributes(monkeypatch: pytest.MonkeyPatch):
    _clear_pg_env(monkeypatch)

    # Pre-connect rejections on DSN user before touching sockets
    for bad_dsn in (
        "postgresql://postgres:SuperSecretPw@localhost:5432/ragdb",
        "postgresql://uptoskills_rag_migrator:MigSecretPw@localhost:5432/ragdb",
        "postgresql://unexpected_user:SomeSecretPw@localhost:5432/ragdb",
    ):
        monkeypatch.setenv("RAG_APP_DATABASE_URL", bad_dsn)
        mgr = PostgresConnectionManager()
        with pytest.raises(DatabaseConfigurationError) as exc_info:
            with mgr.transaction():
                pass
        msg = str(exc_info.value)
        assert "SuperSecretPw" not in msg
        assert "MigSecretPw" not in msg
        assert "SomeSecretPw" not in msg

    # Live PostgreSQL pg_roles validation rejects privileged flags even if DSN user looks right
    monkeypatch.setenv("RAG_APP_DATABASE_URL", "postgresql://uptoskills_rag_app:AppSecret77@localhost:5432/ragdb")
    privileged_cases = [
        _app_role_row(is_superuser=True),
        _app_role_row(has_bypassrls=True),
        _app_role_row(can_createdb=True),
        _app_role_row(can_createrole=True),
        _app_role_row(is_migrator=True),
        _app_role_row(owns_schema=True),
        _app_role_row(role_name="other_role"),
    ]
    for bad_row in privileged_cases:
        pools: List[_FakePool] = []

        def _make_bad_pool(**kw):
            p = _FakePool(role_row=bad_row)
            pools.append(p)
            return p

        mgr = PostgresConnectionManager(pool_factory=_make_bad_pool)
        with pytest.raises(DatabaseConfigurationError) as exc_info:
            with mgr.transaction():
                pass
        assert "AppSecret77" not in str(exc_info.value)
        assert pools[0].closed is True


def test_password_redaction_in_config_errors_and_stats(monkeypatch: pytest.MonkeyPatch):
    _clear_pg_env(monkeypatch)
    dsn = "postgresql://uptoskills_rag_app:TopSecret!9876@localhost:5432/ragdb"
    monkeypatch.setenv("RAG_APP_DATABASE_URL", dsn)
    cfg = PostgresConfig.from_env()
    assert "TopSecret!9876" not in repr(cfg)
    assert "TopSecret!9876" not in json.dumps(cfg.sanitized_summary())
    assert "TopSecret!9876" not in sanitize_dsn(dsn)

    state: Dict[str, Any] = {}
    mgr = PostgresConnectionManager(
        config=cfg,
        pool_factory=lambda **kw: _FakePool(role_row=_app_role_row(), state=state),
    )
    mgr.open()
    assert "TopSecret!9876" not in json.dumps(mgr.pool_stats())
    state["fail_next_query"] = True
    with pytest.raises(DatabaseQueryError) as exc_info:
        with mgr.transaction() as conn:
            conn.execute("SELECT 1;")
    assert "TopSecret!9876" not in str(exc_info.value)
    mgr.close()


# ---------------------------------------------------------------------------
# 3. Migration CLI DSN Routing
# ---------------------------------------------------------------------------


def test_migration_cli_assigns_admin_vs_migration_dsns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import backend.scripts.migrate_chroma_sqlite_to_postgres as cli_mod
    from backend.tests.test_postgres_migration_bootstrap_and_cli import (
        _SimulatedBootstrapConnection,
        _SimulatedBootstrapState,
        _make_minimal_bundle,
    )

    _clear_pg_env(monkeypatch)
    monkeypatch.setenv("RAG_APP_DATABASE_URL", "postgresql://uptoskills_rag_app:AppSec@localhost:5432/ragdb")
    monkeypatch.setenv("RAG_ADMIN_DATABASE_URL", "postgresql://postgres:AdminSec@localhost:5432/ragdb")
    monkeypatch.setenv("RAG_MIGRATION_DATABASE_URL", "postgresql://uptoskills_rag_migrator:MigSec@localhost:5432/ragdb")
    monkeypatch.setenv("RAG_PG_MIGRATOR_PASSWORD", "MigInit!999")
    monkeypatch.setenv("RAG_PG_APP_PASSWORD", "AppInit!999")

    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_text(json.dumps(_make_minimal_bundle()), encoding="utf-8")

    state = _SimulatedBootstrapState(active_role="postgres")
    recorded_configs: List[PostgresConfig] = []
    closed_managers: List[str] = []

    class _TrackedMgr(PostgresConnectionManager):
        def close(self, timeout: float = 5.0) -> None:
            closed_managers.append(self.config.purpose)
            super().close(timeout=timeout)

    def _fake_mgr(*args, **kwargs):
        cfg = kwargs.get("config") or PostgresConfig.from_env(purpose="app")
        recorded_configs.append(cfg)
        state.active_role = "postgres" if cfg.purpose == "admin" else "uptoskills_rag_migrator"
        return _TrackedMgr(
            config=cfg,
            connection_factory=lambda: _SimulatedBootstrapConnection(state),
        )

    monkeypatch.setattr(cli_mod, "PostgresConnectionManager", _fake_mgr)

    # 1. --bootstrap-admin --apply-rls -> ONLY uses RAG_ADMIN_DATABASE_URL (`purpose='admin'`)
    assert cli_mod._main(["--bootstrap-admin", "--apply-rls"]) == 0
    assert [c.purpose for c in recorded_configs] == ["admin"]
    assert "AdminSec" in recorded_configs[0].dsn
    assert "admin" in closed_managers

    # 2. --schema-ready --import-pg --verify -> ONLY uses RAG_MIGRATION_DATABASE_URL (`purpose='migration'`)
    recorded_configs.clear()
    closed_managers.clear()
    assert (
        cli_mod._main(
            ["--bundle-file", str(bundle_path), "--schema-ready", "--import-pg", "--verify"]
        )
        == 0
    )
    assert [c.purpose for c in recorded_configs] == ["migration"]
    assert "MigSec" in recorded_configs[0].dsn
    assert "migration" in closed_managers

    # 3. Missing RAG_MIGRATION_DATABASE_URL fails --schema-ready even if admin & app DSNs exist
    monkeypatch.delenv("RAG_MIGRATION_DATABASE_URL")
    monkeypatch.setattr(cli_mod, "PostgresConnectionManager", PostgresConnectionManager)
    with pytest.raises(DatabaseConfigurationError, match="RAG_MIGRATION_DATABASE_URL"):
        cli_mod._main(["--bundle-file", str(bundle_path), "--schema-ready", "--verify"])


# ---------------------------------------------------------------------------
# 4, 5, 6, 7. Pool Lifecycle, Config Validation, Rollback & GUC Isolation (Offline)
# ---------------------------------------------------------------------------


def test_pool_size_validation(monkeypatch: pytest.MonkeyPatch):
    _clear_pg_env(monkeypatch)
    monkeypatch.setenv("RAG_APP_DATABASE_URL", "postgresql://uptoskills_rag_app:AppSec@localhost:5432/ragdb")

    for bad_env in (
        {"RAG_PG_POOL_MIN_SIZE": "-1", "RAG_PG_POOL_MAX_SIZE": "5"},
        {"RAG_PG_POOL_MIN_SIZE": "0", "RAG_PG_POOL_MAX_SIZE": "0"},
        {"RAG_PG_POOL_MIN_SIZE": "8", "RAG_PG_POOL_MAX_SIZE": "4"},
        {"RAG_PG_POOL_MIN_SIZE": "not_an_int", "RAG_PG_POOL_MAX_SIZE": "4"},
        {"RAG_PG_POOL_TIMEOUT_SECONDS": "0"},
    ):
        for k, v in bad_env.items():
            monkeypatch.setenv(k, v)
        with pytest.raises(DatabaseConfigurationError):
            PostgresConfig.from_env(purpose="app")
        for k in bad_env:
            monkeypatch.delenv(k, raising=False)

    monkeypatch.setenv("RAG_PG_POOL_MIN_SIZE", "2")
    monkeypatch.setenv("RAG_PG_POOL_MAX_SIZE", "6")
    monkeypatch.setenv("RAG_PG_POOL_TIMEOUT_SECONDS", "3.5")
    cfg = PostgresConfig.from_env(purpose="app")
    assert cfg.pool_min_size == 2
    assert cfg.pool_max_size == 6
    assert cfg.pool_timeout == 3.5


def test_offline_pool_reuse_rollback_exhaustion_shutdown_and_guc_isolation(
    monkeypatch: pytest.MonkeyPatch,
):
    _clear_pg_env(monkeypatch)
    monkeypatch.setenv("RAG_APP_DATABASE_URL", "postgresql://uptoskills_rag_app:AppSec@localhost:5432/ragdb")
    monkeypatch.setenv("RAG_PG_POOL_MIN_SIZE", "1")
    monkeypatch.setenv("RAG_PG_POOL_MAX_SIZE", "3")

    shared_state: Dict[str, Any] = {}
    created_pools: List[_FakePool] = []

    def _pool_builder(**kw):
        assert kw["min_size"] == 1
        assert kw["max_size"] == 3
        p = _FakePool(role_row=_app_role_row(), max_size=kw["max_size"], state=shared_state)
        created_pools.append(p)
        return p

    mgr = PostgresConnectionManager(pool_factory=_pool_builder)
    intern_auth = TestingAuthProvider().authenticate(
        user_id="intern_1", tenant_id="t1", roles=("intern",)
    )

    with mgr:
        assert len(created_pools) == 1
        stats_open = mgr.pool_stats()
        assert stats_open["initialized"] is True
        assert stats_open["role_verified"] is True

        # Tx 1 (authenticated intern)
        with mgr.transaction(auth_context=intern_auth) as conn:
            conn.execute("INSERT INTO scratch_tx VALUES (%s);", ("row_ok",))
            row1 = conn.execute("SELECT current_setting('app.current_user_id', true) ...").fetchone()
            assert row1["uid"] == "intern_1"
            assert row1["sc"] == "internops"

        # Tx 2 (unauthenticated reuse on same pooled connection: zero GUC leakage)
        with mgr.transaction(auth_context=None) as conn:
            row2 = conn.execute("SELECT current_setting('app.current_user_id', true) ...").fetchone()
            assert row2["uid"] == ""
            assert row2["av"] == "false"
            assert row2["sc"] == "public"
            assert row2["rl"] == ""

        # Tx 3 (mid-tx error triggers rollback, discards uncommitted row & clears GUCs)
        shared_state["fail_next_query"] = True
        with pytest.raises(DatabaseQueryError):
            with mgr.transaction(auth_context=intern_auth) as conn:
                conn.execute("INSERT INTO scratch_tx VALUES (%s);", ("row_rolled_back",))
                conn.execute("SELECT 1;")
        assert shared_state.get("committed") == ["row_ok"]
        assert created_pools[0]._conn.rollbacks >= 1
        assert created_pools[0]._conn.local_gucs == {}

    assert created_pools[0].closed is True
    assert created_pools[0].close_calls == 1
    assert mgr.pool_stats()["initialized"] is False

    # Pool exhaustion raises DatabaseUnavailableError cleanly
    mgr_exhausted = PostgresConnectionManager(
        pool_factory=lambda **kw: _FakePool(role_row=_app_role_row(), fail_exhaustion=True)
    )
    with pytest.raises(DatabaseUnavailableError, match="exhausted"):
        with mgr_exhausted.transaction():
            pass


# ---------------------------------------------------------------------------
# 8 & 9. Non-Regression: Existing ChromaDB Default Unaffected
# ---------------------------------------------------------------------------


def test_chromadb_default_mode_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("RAG_STORAGE_BACKEND", raising=False)
    monkeypatch.delenv("RAG_ENABLE_LIVE_WEB", raising=False)
    _clear_pg_env(monkeypatch)

    assert resolve_storage_backend() == "chroma_sqlite"
    assert _cfg.LIVE_WEB_ENABLED is False

    # Isolated Chroma + SQLite smoke using tmp_path passes cleanly with zero PG config
    meta = MetadataManager(db_path=tmp_path / "m.db")
    assert not isinstance(meta, PostgresMetadataManager)
    assert meta.count_total() == 0


# ---------------------------------------------------------------------------
# Live PostgreSQL + psycopg_pool Integration Tests (Disposable DB Only)
# ---------------------------------------------------------------------------

try:
    import psycopg  # type: ignore
    from psycopg import sql  # type: ignore
    import psycopg_pool  # noqa: F401

    _HAS_LIVE_PG_POOL = True
except ImportError:
    psycopg = None  # type: ignore
    sql = None  # type: ignore
    _HAS_LIVE_PG_POOL = False

_TEST_PG_DSN = (os.getenv("RAG_TEST_POSTGRES_URL") or "").strip()
_EXPECTED_TEST_DB = "uptoskills_rag_pgvector_test"


@pytest.mark.skipif(
    not (_HAS_LIVE_PG_POOL and _TEST_PG_DSN),
    reason="Requires live PostgreSQL + psycopg_pool + RAG_TEST_POSTGRES_URL on disposable DB.",
)
def test_live_psycopg_pool_role_enforcement_reuse_rollback_exhaustion_and_guc_isolation(
    monkeypatch: pytest.MonkeyPatch,
):
    """
    Executes real `psycopg_pool.ConnectionPool` tests strictly on disposable
    `uptoskills_rag_pgvector_test` without changing `.env`, `pgpass.conf`,
    existing `uptoskills_rag_app` passwords, or migration data.
    """
    admin_db = PostgresConnectionManager(config=PostgresConfig(dsn=_TEST_PG_DSN, schema="rag", purpose="admin"))
    with admin_db.transaction() as conn:
        db_row = conn.execute("SELECT current_database() AS db;").fetchone()
        assert db_row["db"] == _EXPECTED_TEST_DB

        # Confirm the cluster's existing `uptoskills_rag_app` role has safe attributes (read-only query)
        app_role_row = conn.execute(
            "SELECT rolsuper, rolbypassrls, rolcreatedb, rolcreaterole "
            "FROM pg_roles WHERE rolname = 'uptoskills_rag_app';"
        ).fetchone()
        if app_role_row is not None:
            assert app_role_row["rolsuper"] is False
            assert app_role_row["rolbypassrls"] is False
            assert app_role_row["rolcreatedb"] is False
            assert app_role_row["rolcreaterole"] is False
    admin_db.close()

    # 1. Setting RAG_APP_DATABASE_URL to superuser `_TEST_PG_DSN` MUST fail fail-closed
    _clear_pg_env(monkeypatch)
    monkeypatch.setenv("RAG_APP_DATABASE_URL", _TEST_PG_DSN)
    bad_runtime_mgr = PostgresConnectionManager()
    with pytest.raises(DatabaseConfigurationError, match="forbidden"):
        bad_runtime_mgr.open()
    bad_runtime_mgr.close()

    # 2. Create disposable restricted + BYPASSRLS test roles on disposable DB ONLY
    suffix = uuid.uuid4().hex[:8]
    bypass_role = f"rag_bypass_bad_{suffix}"
    bypass_pass = f"ByPass_{uuid.uuid4().hex[:10]}!9"
    pool_role = f"rag_pool_app_{suffix}"
    pool_pass = f"PoolApp_{uuid.uuid4().hex[:10]}!9"
    scratch_tbl = f"rag._pool_rollback_probe_{suffix}"

    admin_mgr = PostgresConnectionManager(config=PostgresConfig(dsn=_TEST_PG_DSN, schema="rag", purpose="admin"))
    try:
        admin_mgr.apply_schema(apply_rls=True)
        with admin_mgr.transaction() as conn:
            conn.execute(
                sql.SQL("CREATE ROLE {} WITH LOGIN PASSWORD {} NOSUPERUSER BYPASSRLS NOCREATEDB NOCREATEROLE;").format(
                    sql.Identifier(bypass_role), sql.Literal(bypass_pass)
                )
            )
            conn.execute(
                sql.SQL("CREATE ROLE {} WITH LOGIN PASSWORD {} NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE;").format(
                    sql.Identifier(pool_role), sql.Literal(pool_pass)
                )
            )
            conn.execute(sql.SQL("GRANT USAGE ON SCHEMA rag TO {};").format(sql.Identifier(pool_role)))
            conn.execute(
                sql.SQL("GRANT SELECT, INSERT, UPDATE, DELETE ON rag.documents, rag.document_chunks TO {};").format(
                    sql.Identifier(pool_role)
                )
            )
            conn.execute(sql.SQL("GRANT SELECT ON rag.kb_chunks, rag.kb_records TO {};").format(sql.Identifier(pool_role)))
            conn.execute(
                sql.SQL("CREATE TABLE IF NOT EXISTS {}.{} (val text);").format(
                    sql.Identifier("rag"), sql.Identifier(f"_pool_rollback_probe_{suffix}")
                )
            )
            conn.execute(
                sql.SQL("GRANT SELECT, INSERT ON {}.{} TO {};").format(
                    sql.Identifier("rag"),
                    sql.Identifier(f"_pool_rollback_probe_{suffix}"),
                    sql.Identifier(pool_role),
                )
            )

        base_info = psycopg.conninfo.conninfo_to_dict(_TEST_PG_DSN)
        bypass_dsn = psycopg.conninfo.make_conninfo(**{**base_info, "user": bypass_role, "password": bypass_pass})
        pool_app_dsn = psycopg.conninfo.make_conninfo(**{**base_info, "user": pool_role, "password": pool_pass})

        # Verify live pg_roles check rejects real BYPASSRLS connection through real ConnectionPool
        bypass_mgr = PostgresConnectionManager(
            config=PostgresConfig(
                dsn=bypass_dsn,
                schema="rag",
                purpose="app",
                expected_role="",
                pool_min_size=1,
                pool_max_size=1,
            )
        )
        with pytest.raises(DatabaseConfigurationError, match="rolbypassrls=true"):
            bypass_mgr.open()
        assert bypass_mgr.pool_stats()["initialized"] is False

        # Verify real ConnectionPool with restricted non-superuser role
        live_mgr = PostgresConnectionManager(
            config=PostgresConfig(
                dsn=pool_app_dsn,
                schema="rag",
                purpose="app",
                expected_role=pool_role,
                pool_min_size=1,
                pool_max_size=1,
                pool_timeout=0.3,
            )
        )
        with live_mgr:
            intern_auth = TestingAuthProvider().authenticate(user_id="pool_intern", roles=("intern",))

            # Sequential transactions reuse the same PostgreSQL backend PID & reset GUCs
            with live_mgr.transaction(auth_context=intern_auth) as conn:
                r1 = conn.execute(
                    "SELECT pg_backend_pid() AS pid, "
                    "current_setting('app.current_user_id', true) AS uid, "
                    "current_setting('app.auth_verified', true) AS av, "
                    "current_setting('app.auth_scope', true) AS sc;"
                ).fetchone()
                assert (r1["uid"], r1["av"], r1["sc"]) == ("pool_intern", "true", "internops")

            with live_mgr.transaction(auth_context=None) as conn:
                r2 = conn.execute(
                    "SELECT pg_backend_pid() AS pid, "
                    "current_setting('app.current_user_id', true) AS uid, "
                    "current_setting('app.auth_verified', true) AS av, "
                    "current_setting('app.auth_scope', true) AS sc;"
                ).fetchone()
                assert r2["pid"] == r1["pid"]
                assert (r2["uid"], r2["av"], r2["sc"]) == ("", "false", "public")

            # Rollback removes uncommitted writes & clears GUCs cleanly
            with pytest.raises(DatabaseQueryError):
                with live_mgr.transaction(auth_context=intern_auth) as conn:
                    conn.execute(f"INSERT INTO {scratch_tbl} (val) VALUES ('should_rollback');")
                    conn.execute("SELECT 1 / 0;")

            with live_mgr.transaction() as conn:
                cnt_row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {scratch_tbl};").fetchone()
                assert cnt_row["cnt"] == 0
                g_row = conn.execute(
                    "SELECT current_setting('app.auth_verified', true) AS av, "
                    "current_setting('app.auth_scope', true) AS sc;"
                ).fetchone()
                assert (g_row["av"], g_row["sc"]) == ("false", "public")

            # Pool exhaustion with max_size=1 raises DatabaseUnavailableError after timeout
            entered = threading.Event()
            release = threading.Event()
            holder_err: List[BaseException] = []

            def _hold_conn():
                try:
                    with live_mgr.transaction():
                        entered.set()
                        release.wait(timeout=2.0)
                except BaseException as exc:
                    holder_err.append(exc)

            t = threading.Thread(target=_hold_conn, daemon=True)
            t.start()
            assert entered.wait(timeout=3.0)
            try:
                with pytest.raises(DatabaseUnavailableError, match="exhausted"):
                    with live_mgr.transaction():
                        pass
            finally:
                release.set()
                t.join(timeout=3.0)
            assert not holder_err

        # Pool closed cleanly: verify zero active sessions remain for disposable role
        with admin_mgr.transaction() as conn:
            act = conn.execute(
                "SELECT COUNT(*) AS cnt FROM pg_stat_activity WHERE usename = %s;",
                (pool_role,),
            ).fetchone()
            assert act["cnt"] == 0

    finally:
        with admin_mgr.transaction() as conn:
            conn.execute(f"DROP TABLE IF EXISTS {scratch_tbl};")
            for role in (bypass_role, pool_role):
                ident = sql.Identifier(role)
                conn.execute(sql.SQL("REVOKE ALL ON ALL TABLES IN SCHEMA rag FROM {};").format(ident))
                conn.execute(sql.SQL("REVOKE ALL ON SCHEMA rag FROM {};").format(ident))
                conn.execute(sql.SQL("DROP ROLE IF EXISTS {};").format(ident))
        admin_mgr.close()
