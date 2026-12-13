"""
PostgreSQL & pgvector Connection, Transaction, Schema Migration, and Error Layer.

Security & Reliability Guarantees:
- Never silently swallows database errors or returns empty lists on outage.
- Masks credentials in logs and repr strings (`password='***'`).
- Enforces verified TLS (`verify-full`) for non-local / production connections.
- Lazy-imports `psycopg` so existing `chroma_sqlite` workflows continue cleanly
  when PostgreSQL Python drivers are not installed yet.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import time
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional, Sequence, Tuple
from urllib.parse import unquote, urlsplit, urlunsplit

from backend import config as _cfg
from backend.retrieval.auth import (
    AuthorizationError,
    TrustedAuthContext,
    resolve_auth_scope,
    validate_trusted_auth,
)

logger = logging.getLogger("rag.storage.postgres")

SCHEMA_SQL_PATH = Path(__file__).resolve().parent / "postgres" / "schema.sql"
HNSW_SQL_PATH = Path(__file__).resolve().parent / "postgres" / "indexes_hnsw.sql"
RLS_SQL_PATH = Path(__file__).resolve().parent / "postgres" / "rls.sql"
ROLES_SQL_PATH = Path(__file__).resolve().parent / "postgres" / "roles.sql"
_SCHEMA_LOCK_ID = 749201847  # deterministic bigint advisory lock for rag migrations
_SAFE_IDENT_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_SUPPORTED_PURPOSES = frozenset({"app", "admin", "migration", "custom"})
_PRIVILEGED_RUNTIME_ROLES = frozenset({"postgres", "uptoskills_rag_migrator"})
_URI_CREDS_RE = re.compile(r"(postgres(?:ql)?://[^:/@\s]+:)([^@/\s]+)(@)", re.IGNORECASE)
_KW_PASSWORD_RE = re.compile(r"(password\s*=\s*)(\S+)", re.IGNORECASE)

EXPECTED_SCHEMA_VERSION = 1
EXPECTED_RAG_TABLES: Tuple[str, ...] = (
    "schema_migrations",
    "documents",
    "document_extractions",
    "document_chunks",
    "orphan_legacy_vectors",
    "kb_records",
    "kb_chunks",
    "kb_collection_manifests",
    "web_cache_entries",
    "migration_checkpoints",
)
_MIGRATOR_WRITE_TABLES: Tuple[str, ...] = (
    "documents",
    "document_extractions",
    "document_chunks",
    "orphan_legacy_vectors",
    "kb_records",
    "kb_chunks",
    "kb_collection_manifests",
    "web_cache_entries",
    "migration_checkpoints",
)
_RLS_PROTECTED_TABLES: Tuple[str, ...] = (
    "documents",
    "document_extractions",
    "document_chunks",
    "orphan_legacy_vectors",
    "kb_records",
    "kb_chunks",
)
_APP_RW_TABLES: Tuple[str, ...] = (
    "documents",
    "document_extractions",
    "document_chunks",
    "web_cache_entries",
)
_APP_RO_TABLES: Tuple[str, ...] = (
    "kb_records",
    "kb_chunks",
    "kb_collection_manifests",
    "schema_migrations",
)


class PersistenceError(RuntimeError):
    """Base error for persistence storage failures."""


class DatabaseConfigurationError(PersistenceError):
    """Raised when PostgreSQL drivers or connection settings are invalid or missing."""


class DatabaseUnavailableError(PersistenceError):
    """Raised when PostgreSQL cannot be reached or lacks pgvector."""


class DatabaseQueryError(PersistenceError):
    """Raised when a SQL statement fails execution."""


class DatabaseIntegrityError(PersistenceError):
    """Raised on primary/unique/foreign-key/check constraint violations."""


def validate_sql_identifier(ident: str, *, kind: str = "identifier") -> str:
    clean = (ident or "").strip()
    if not _SAFE_IDENT_RE.match(clean):
        raise ValueError(f"Invalid SQL {kind}: {ident!r}")
    return clean


def _is_production_env() -> bool:
    env = (
        os.getenv("RAG_ENV")
        or os.getenv("APP_ENV")
        or os.getenv("ENVIRONMENT")
        or os.getenv("NODE_ENV")
        or ""
    ).strip().lower()
    return env in ("prod", "production")


def _extract_host_from_dsn(dsn: str) -> str:
    if not dsn:
        return ""
    if "://" in dsn:
        try:
            return (urlsplit(dsn).hostname or "").strip().lower()
        except ValueError:
            return ""
    match = re.search(r"\bhost=([^\s]+)", dsn)
    return match.group(1).strip("'\"").lower() if match else ""


def _extract_user_from_dsn(dsn: str) -> str:
    if not dsn:
        return ""
    if "://" in dsn:
        try:
            user = urlsplit(dsn).username or ""
            return unquote(user).strip()
        except ValueError:
            return ""
    match = re.search(r"\buser=(?:'([^']*)'|\"([^\"]*)\"|([^\s]+))", dsn)
    if not match:
        return ""
    return (match.group(1) or match.group(2) or match.group(3) or "").strip()


def sanitize_dsn(dsn: str) -> str:
    """Masks any password inside a URI or libpq keyword/value PostgreSQL DSN."""
    if not dsn:
        return ""
    if "://" in dsn:
        try:
            parsed = urlsplit(dsn)
            if parsed.password is not None:
                user_part = parsed.username or ""
                host = parsed.hostname or ""
                host_fmt = f"[{host}]" if ":" in host and not host.startswith("[") else host
                hp = f"{host_fmt}:{parsed.port}" if parsed.port else host_fmt
                auth = f"{user_part}:***@" if user_part else "***@"
                return urlunsplit((parsed.scheme, f"{auth}{hp}", parsed.path, parsed.query, parsed.fragment))
        except ValueError:
            pass
    masked = _URI_CREDS_RE.sub(r"\1***\3", dsn)
    return _KW_PASSWORD_RE.sub(r"\1***", masked)


def _redact_secrets(text: str, config: Optional["PostgresConfig"] = None) -> str:
    cleaned = str(text or "")
    if config is not None:
        if config.password:
            cleaned = cleaned.replace(config.password, "***")
        if config.dsn:
            cleaned = cleaned.replace(config.dsn, sanitize_dsn(config.dsn))
            if "://" in config.dsn:
                try:
                    raw_pw = urlsplit(config.dsn).password
                    if raw_pw:
                        cleaned = cleaned.replace(raw_pw, "***").replace(unquote(raw_pw), "***")
                except ValueError:
                    pass
    cleaned = _URI_CREDS_RE.sub(r"\1***\3", cleaned)
    cleaned = _KW_PASSWORD_RE.sub(r"\1***", cleaned)
    return cleaned


def resolve_tls_settings(
    *,
    host: str,
    dsn: str,
    explicit_sslmode: str = "",
    sslrootcert: str = "",
) -> Tuple[str, Optional[str]]:
    """
    Determines PostgreSQL TLS `sslmode` and optional CA root cert path.
    Production / non-local connections default to `verify-full` and refuse
    insecure TLS modes (`disable`, `allow`, `prefer`) unless explicitly loopback in non-prod.
    """
    effective_host = (host or _extract_host_from_dsn(dsn)).strip().lower()
    is_local = effective_host in _LOOPBACK_HOSTS
    is_prod = _is_production_env()
    requested = (explicit_sslmode or "").strip().lower()

    if requested in ("disable", "allow", "prefer"):
        if is_prod or not is_local:
            raise DatabaseConfigurationError(
                f"Insecure PostgreSQL sslmode={requested!r} is rejected for non-local/production connections."
            )
        return requested, sslrootcert or None

    if requested in ("require", "verify-ca", "verify-full"):
        if is_prod and requested != "verify-full":
            raise DatabaseConfigurationError(
                f"Production PostgreSQL connections require sslmode='verify-full' (got {requested!r})."
            )
        return requested, sslrootcert or None

    if is_prod or (effective_host and not is_local):
        return "verify-full", sslrootcert or None
    return "prefer", sslrootcert or None


@dataclass(frozen=True)
class PostgresConfig:
    """Validated PostgreSQL connection configuration (redacts credentials on repr)."""

    dsn: str = field(default="", repr=False)
    host: str = ""
    port: int = 5432
    dbname: str = ""
    user: str = ""
    password: str = field(default="", repr=False)
    schema: str = "rag"
    sslmode: str = ""
    sslrootcert: Optional[str] = None
    connect_timeout: int = 5
    statement_timeout_ms: int = 30000
    purpose: str = "custom"
    expected_role: Optional[str] = None
    enforce_restricted_role: bool = False
    pool_min_size: int = 1
    pool_max_size: int = 10
    pool_timeout: float = 5.0

    def __post_init__(self) -> None:
        validate_sql_identifier(self.schema, kind="schema")
        clean_purpose = (self.purpose or "custom").strip().lower()
        if clean_purpose not in _SUPPORTED_PURPOSES:
            raise DatabaseConfigurationError(
                f"Unsupported PostgreSQL connection purpose={self.purpose!r}; "
                f"expected one of {sorted(_SUPPORTED_PURPOSES)}."
            )
        object.__setattr__(self, "purpose", clean_purpose)

        try:
            c_timeout = int(self.connect_timeout)
            s_timeout = int(self.statement_timeout_ms)
            p_min = int(self.pool_min_size)
            p_max = int(self.pool_max_size)
            p_timeout = float(self.pool_timeout)
        except (TypeError, ValueError) as exc:
            raise DatabaseConfigurationError(
                f"Invalid numeric PostgreSQL pool or timeout setting: {exc}"
            ) from exc

        if c_timeout < 1:
            raise DatabaseConfigurationError(
                f"RAG_PG_CONNECT_TIMEOUT_SECONDS must be >= 1 (got {c_timeout})."
            )
        if s_timeout < 1000:
            raise DatabaseConfigurationError(
                f"RAG_PG_STATEMENT_TIMEOUT_MS must be >= 1000 (got {s_timeout})."
            )
        if p_min < 0:
            raise DatabaseConfigurationError(
                f"RAG_PG_POOL_MIN_SIZE must be >= 0 (got {p_min})."
            )
        if p_max < 1:
            raise DatabaseConfigurationError(
                f"RAG_PG_POOL_MAX_SIZE must be >= 1 (got {p_max})."
            )
        if p_min > p_max:
            raise DatabaseConfigurationError(
                f"Invalid PostgreSQL pool bounds: RAG_PG_POOL_MIN_SIZE ({p_min}) "
                f"cannot exceed RAG_PG_POOL_MAX_SIZE ({p_max})."
            )
        if p_timeout <= 0.0:
            raise DatabaseConfigurationError(
                f"RAG_PG_POOL_TIMEOUT_SECONDS must be > 0 (got {p_timeout})."
            )

        object.__setattr__(self, "connect_timeout", c_timeout)
        object.__setattr__(self, "statement_timeout_ms", s_timeout)
        object.__setattr__(self, "pool_min_size", p_min)
        object.__setattr__(self, "pool_max_size", p_max)
        object.__setattr__(self, "pool_timeout", p_timeout)

        if clean_purpose == "app":
            object.__setattr__(self, "enforce_restricted_role", True)
            if self.expected_role is None:
                object.__setattr__(self, "expected_role", "uptoskills_rag_app")

    @classmethod
    def from_env(
        cls,
        schema: Optional[str] = None,
        *,
        purpose: str = "app",
        expected_role: Optional[str] = None,
    ) -> "PostgresConfig":
        raw = _cfg.resolve_postgres_dsn_and_params(purpose=purpose)
        clean_purpose = str(raw.get("purpose") or purpose or "app").strip().lower()
        eff_schema = validate_sql_identifier(
            str(schema or raw.get("schema") or "rag"), kind="schema"
        )
        dsn = str(raw.get("dsn") or "")
        host = str(raw.get("host") or "")
        sslmode, rootcert = resolve_tls_settings(
            host=host,
            dsn=dsn,
            explicit_sslmode=str(raw.get("sslmode") or ""),
            sslrootcert=str(raw.get("sslrootcert") or ""),
        )
        try:
            connect_timeout = int(
                str(raw.get("connect_timeout_raw") or _cfg.POSTGRES_CONNECT_TIMEOUT_SECONDS)
            )
            statement_timeout_ms = int(
                str(raw.get("statement_timeout_ms_raw") or _cfg.POSTGRES_STATEMENT_TIMEOUT_MS)
            )
            pool_min_size = int(
                str(raw.get("pool_min_size_raw") or _cfg.POSTGRES_POOL_MIN_SIZE)
            )
            pool_max_size = int(
                str(raw.get("pool_max_size_raw") or _cfg.POSTGRES_POOL_MAX_SIZE)
            )
            raw_pool_timeout = str(raw.get("pool_timeout_raw") or "").strip()
            pool_timeout = (
                float(raw_pool_timeout) if raw_pool_timeout else float(max(1, connect_timeout))
            )
        except (TypeError, ValueError) as exc:
            raise DatabaseConfigurationError(
                f"Invalid PostgreSQL pool or timeout environment configuration: {exc}"
            ) from exc

        eff_expected_role = (
            ("uptoskills_rag_app" if expected_role is None else expected_role)
            if clean_purpose == "app"
            else expected_role
        )
        return cls(
            dsn=dsn,
            host=host,
            port=int(raw.get("port") or 5432),
            dbname=str(raw.get("dbname") or ""),
            user=str(raw.get("user") or ""),
            password=str(raw.get("password") or ""),
            schema=eff_schema,
            sslmode=sslmode,
            sslrootcert=rootcert,
            connect_timeout=connect_timeout,
            statement_timeout_ms=statement_timeout_ms,
            purpose=clean_purpose,
            expected_role=eff_expected_role,
            enforce_restricted_role=(clean_purpose == "app"),
            pool_min_size=pool_min_size,
            pool_max_size=pool_max_size,
            pool_timeout=pool_timeout,
        )

    @property
    def is_configured(self) -> bool:
        return bool(self.dsn or (self.host and self.dbname))

    def sanitized_summary(self) -> Dict[str, Any]:
        eff_host = self.host or _extract_host_from_dsn(self.dsn) or None
        eff_user = _extract_user_from_dsn(self.dsn) or self.user or None
        return {
            "configured": self.is_configured,
            "purpose": self.purpose,
            "dsn_set": bool(self.dsn),
            "host": eff_host,
            "port": self.port if self.host else None,
            "dbname": self.dbname or None,
            "user": eff_user,
            "expected_role": self.expected_role,
            "enforce_restricted_role": self.enforce_restricted_role,
            "schema": self.schema,
            "sslmode": self.sslmode,
            "has_sslrootcert": bool(self.sslrootcert),
            "has_password": bool(self.password),
            "pool_min_size": self.pool_min_size,
            "pool_max_size": self.pool_max_size,
            "pool_timeout": self.pool_timeout,
        }


def _import_psycopg():
    """Lazy-imports psycopg v3 (preferred) so Chroma/SQLite paths need no driver install."""
    try:
        import psycopg  # type: ignore
        from psycopg.rows import dict_row  # type: ignore

        return psycopg, dict_row
    except ImportError as exc:
        raise DatabaseConfigurationError(
            "PostgreSQL backend requires 'psycopg[binary]>=3.1', 'psycopg-pool>=3.2', "
            "and 'pgvector>=0.3'. Install them before enabling RAG_STORAGE_BACKEND=postgres_pgvector."
        ) from exc


def _import_psycopg_pool():
    """Lazy-imports psycopg_pool.ConnectionPool so Chroma/SQLite paths need no pool package."""
    try:
        from psycopg_pool import ConnectionPool, PoolTimeout  # type: ignore

        return ConnectionPool, PoolTimeout
    except ImportError as exc:
        raise DatabaseConfigurationError(
            "PostgreSQL connection pooling requires 'psycopg-pool>=3.2.0'. "
            "Install dependencies from backend/requirements.txt before enabling RAG_STORAGE_BACKEND=postgres_pgvector."
        ) from exc


def _quiet_close_pool(pool: Any) -> None:
    if pool is None:
        return
    try:
        pool.close(timeout=2.0)
    except Exception:
        pass


@dataclass(frozen=True)
class PgTransactionAuth:
    """Resolved server-verified PostgreSQL transaction-local authorization state."""

    user_id: Optional[str] = None
    auth_verified: bool = False
    auth_scope: str = "public"
    roles: Tuple[str, ...] = ()
    tenant_id: Optional[str] = None


def resolve_pg_transaction_auth(
    auth_context: Optional[TrustedAuthContext] = None,
    *,
    require_auth: bool = False,
    require_internops_scope: bool = False,
    verified_user_id: Optional[str] = None,
    auth_verified: bool = False,
) -> PgTransactionAuth:
    """
    Validates caller identity and resolves PostgreSQL transaction-local GUC bindings.

    Security guarantees:
    - Unsealed raw `verified_user_id` / `auth_verified` arguments are rejected fail-closed.
    - Forged or client-supplied `auth_context` values raise `AuthorizationError`.
    - Anonymous (`auth_context=None`) calls are permitted ONLY when neither `require_auth`
      nor `require_internops_scope` is set, pinning the transaction to `'public'`.
    """
    if auth_context is None:
        if verified_user_id is not None or auth_verified:
            raise AuthorizationError(
                "Unsealed raw identity flags cannot populate PostgreSQL authorization settings; "
                "supply a server-sealed TrustedAuthContext."
            )
        if require_auth or require_internops_scope:
            raise AuthorizationError(
                "Verified server TrustedAuthContext is required for protected PostgreSQL access."
            )
        return PgTransactionAuth(
            user_id=None,
            auth_verified=False,
            auth_scope="public",
            roles=(),
            tenant_id=None,
        )

    validated = validate_trusted_auth(auth_context)
    if verified_user_id is not None and verified_user_id.strip() != validated.user_id:
        raise AuthorizationError(
            "Supplied verified_user_id does not match the server-sealed TrustedAuthContext."
        )
    scope = resolve_auth_scope(validated)
    if require_internops_scope and scope != "internops":
        raise AuthorizationError(
            "Authenticated account role does not authorize private InternOps scope."
        )
    clean_roles = tuple(
        sorted({r.strip().lower() for r in validated.roles if isinstance(r, str) and r.strip()})
    )
    return PgTransactionAuth(
        user_id=validated.user_id,
        auth_verified=True,
        auth_scope=scope,
        roles=clean_roles,
        tenant_id=validated.tenant_id,
    )


class PostgresConnectionManager:
    """
    Manages PostgreSQL pooled connections (`psycopg_pool.ConnectionPool`), explicit
    transactions, runtime restricted-role verification, schema bootstrap, and safe
    error classification without falling back silently to empty data or privileged DSNs.
    """

    def __init__(
        self,
        config: Optional[PostgresConfig] = None,
        *,
        connection_factory: Optional[Callable[[], Any]] = None,
        pool_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.config = config or PostgresConfig.from_env(purpose="app")
        self._connection_factory = connection_factory
        self._pool_factory = pool_factory
        self._pool_lock = threading.Lock()
        self._role_lock = threading.Lock()
        self._pool: Optional[Any] = None
        self._pool_finalizer: Optional[weakref.finalize] = None
        self._role_verified: bool = False
        self._verified_role_summary: Optional[Dict[str, Any]] = None

    def _missing_config_error(self) -> DatabaseConfigurationError:
        if self.config.purpose == "app":
            return DatabaseConfigurationError(
                "PostgreSQL runtime connection is not configured: set RAG_APP_DATABASE_URL "
                "using the restricted 'uptoskills_rag_app' role (application runtime never "
                "falls back to RAG_DATABASE_URL, RAG_ADMIN_DATABASE_URL, or "
                "RAG_MIGRATION_DATABASE_URL)."
            )
        if self.config.purpose == "admin":
            return DatabaseConfigurationError(
                "PostgreSQL administrative connection is not configured: set "
                "RAG_ADMIN_DATABASE_URL (never falls back to RAG_APP_DATABASE_URL, "
                "RAG_MIGRATION_DATABASE_URL, or RAG_DATABASE_URL)."
            )
        if self.config.purpose == "migration":
            return DatabaseConfigurationError(
                "PostgreSQL migration connection is not configured: set "
                "RAG_MIGRATION_DATABASE_URL using 'uptoskills_rag_migrator' (never falls "
                "back to RAG_ADMIN_DATABASE_URL, RAG_APP_DATABASE_URL, or RAG_DATABASE_URL)."
            )
        return DatabaseConfigurationError(
            "PostgreSQL connection is not configured (set RAG_APP_DATABASE_URL or "
            "provide an explicit PostgresConfig DSN)."
        )

    def _validate_pre_connect_config(self) -> None:
        if not self.config.is_configured:
            raise self._missing_config_error()
        if not self.config.enforce_restricted_role:
            return
        dsn_user = (_extract_user_from_dsn(self.config.dsn) or self.config.user or "").strip()
        exp_role = (self.config.expected_role or "").strip()
        if dsn_user and dsn_user.lower() in _PRIVILEGED_RUNTIME_ROLES:
            raise DatabaseConfigurationError(
                f"Privileged PostgreSQL role '{dsn_user}' is forbidden for runtime "
                "application connections; configure RAG_APP_DATABASE_URL with restricted "
                "'uptoskills_rag_app'."
            )
        if exp_role and dsn_user and dsn_user != exp_role:
            raise DatabaseConfigurationError(
                f"Runtime PostgreSQL connection user '{dsn_user}' does not match "
                f"required restricted role '{exp_role}'."
            )

    def _build_conninfo_and_kwargs(self) -> Tuple[str, Dict[str, Any], Optional[Any]]:
        psycopg, dict_row = _import_psycopg()
        kwargs: Dict[str, Any] = {
            "connect_timeout": self.config.connect_timeout,
            "row_factory": dict_row,
            "options": (
                f"-c search_path={self.config.schema},public "
                f"-c statement_timeout={self.config.statement_timeout_ms}"
            ),
        }
        if self.config.sslmode:
            kwargs["sslmode"] = self.config.sslmode
        if self.config.sslrootcert:
            kwargs["sslrootcert"] = self.config.sslrootcert

        if self.config.dsn:
            conninfo = self.config.dsn
        else:
            conninfo = psycopg.conninfo.make_conninfo(
                host=self.config.host,
                port=self.config.port,
                dbname=self.config.dbname,
                user=self.config.user or "postgres",
                password=self.config.password,
            )
        return conninfo, kwargs, psycopg

    def _verify_runtime_role_on_connection(self, conn: Any) -> Dict[str, Any]:
        """
        Verifies on the live PostgreSQL connection that the authenticated role is
        non-superuser, has NOBYPASSRLS, has no DDL/role-creation privileges, does not
        own the `rag` schema or hold `uptoskills_rag_migrator` membership, and matches
        the expected restricted runtime role when configured.
        """
        if not self.config.enforce_restricted_role:
            return {}
        with self._role_lock:
            if self._role_verified and self._verified_role_summary is not None:
                return dict(self._verified_role_summary)

            try:
                row = conn.execute(
                    """
                    SELECT
                        current_user AS role_name,
                        r.rolsuper AS is_superuser,
                        r.rolbypassrls AS has_bypassrls,
                        r.rolcreatedb AS can_createdb,
                        r.rolcreaterole AS can_createrole,
                        pg_has_role(current_user, 'uptoskills_rag_migrator', 'MEMBER') AS is_migrator,
                        EXISTS (
                            SELECT 1
                            FROM pg_namespace n
                            WHERE n.nspname = %s AND n.nspowner = r.oid
                        ) AS owns_schema
                    FROM pg_roles r
                    WHERE r.rolname = current_user
                    LIMIT 1;
                    """,
                    (self.config.schema,),
                ).fetchone()
            finally:
                if not getattr(conn, "autocommit", False):
                    try:
                        conn.rollback()
                    except Exception:
                        pass

            if not row:
                raise DatabaseConfigurationError(
                    "Unable to verify runtime PostgreSQL role privileges in pg_roles."
                )

            if isinstance(row, dict):
                role_name = str(row.get("role_name") or "").strip()
                is_super = bool(row.get("is_superuser"))
                bypass_rls = bool(row.get("has_bypassrls"))
                can_createdb = bool(row.get("can_createdb"))
                can_createrole = bool(row.get("can_createrole"))
                is_migrator = bool(row.get("is_migrator"))
                owns_schema = bool(row.get("owns_schema"))
            else:
                role_name = str(row[0] or "").strip()
                is_super = bool(row[1])
                bypass_rls = bool(row[2])
                can_createdb = bool(row[3])
                can_createrole = bool(row[4])
                is_migrator = bool(row[5])
                owns_schema = bool(row[6])

            violations = []
            if is_super:
                violations.append("rolsuper=true")
            if bypass_rls:
                violations.append("rolbypassrls=true")
            if can_createdb:
                violations.append("rolcreatedb=true")
            if can_createrole:
                violations.append("rolcreaterole=true")
            if is_migrator or role_name.lower() in _PRIVILEGED_RUNTIME_ROLES:
                violations.append("privileged_or_migrator_role")
            if owns_schema:
                violations.append(f"owns_schema:{self.config.schema}")
            exp_role = (self.config.expected_role or "").strip()
            if exp_role and role_name != exp_role:
                violations.append(f"expected_role={exp_role}")

            if violations:
                raise DatabaseConfigurationError(
                    f"Runtime PostgreSQL role '{role_name}' rejected by security policy "
                    f"({', '.join(violations)}); configure RAG_APP_DATABASE_URL with "
                    "restricted 'uptoskills_rag_app'."
                )

            summary = {
                "role_name": role_name,
                "superuser": is_super,
                "bypassrls": bypass_rls,
                "createdb": can_createdb,
                "createrole": can_createrole,
                "is_migrator": is_migrator,
                "owns_schema": owns_schema,
            }
            self._role_verified = True
            self._verified_role_summary = summary
            return dict(summary)

    def _get_or_create_pool(self, *, wait: bool = True, timeout: Optional[float] = None) -> Any:
        if self._connection_factory is not None:
            return None
        with self._pool_lock:
            if self._pool is not None:
                return self._pool

            self._validate_pre_connect_config()
            conninfo, kwargs, _ = self._build_conninfo_and_kwargs()
            eff_wait_timeout = float(timeout if timeout is not None else self.config.pool_timeout)

            if self._pool_factory is not None:
                pool = self._pool_factory(
                    conninfo=conninfo,
                    kwargs=kwargs,
                    min_size=self.config.pool_min_size,
                    max_size=self.config.pool_max_size,
                    timeout=self.config.pool_timeout,
                    config=self.config,
                )
                self._pool = pool
                self._pool_finalizer = weakref.finalize(self, _quiet_close_pool, pool)
                return pool

            ConnectionPool, PoolTimeout = _import_psycopg_pool()
            pool = ConnectionPool(
                conninfo=conninfo,
                kwargs=kwargs,
                min_size=self.config.pool_min_size,
                max_size=self.config.pool_max_size,
                timeout=self.config.pool_timeout,
                open=False,
                check=ConnectionPool.check_connection,
            )
            try:
                should_wait = bool(wait and self.config.pool_min_size > 0)
                pool.open(wait=should_wait, timeout=eff_wait_timeout)
            except PoolTimeout as exc:
                _quiet_close_pool(pool)
                raise DatabaseUnavailableError(
                    f"Could not initialize PostgreSQL connection pool "
                    f"({self.config.sanitized_summary()['host']}) within {eff_wait_timeout:.1f}s: "
                    f"{_redact_secrets(str(exc), self.config)}"
                ) from exc
            except Exception as exc:
                _quiet_close_pool(pool)
                raise DatabaseUnavailableError(
                    f"Could not open PostgreSQL connection pool "
                    f"({self.config.sanitized_summary()['host']}): "
                    f"{type(exc).__name__}: {_redact_secrets(str(exc), self.config)}"
                ) from exc

            self._pool = pool
            self._pool_finalizer = weakref.finalize(self, _quiet_close_pool, pool)
            return pool

    def open(self, *, wait: bool = True, timeout: Optional[float] = None) -> None:
        """
        Initializes the connection pool (no-op when `connection_factory` is supplied)
        and synchronously verifies the restricted runtime role when enabled.
        """
        if self._connection_factory is not None:
            return
        pool = self._get_or_create_pool(wait=wait, timeout=timeout)
        if self.config.enforce_restricted_role and not self._role_verified:
            eff_timeout = float(timeout if timeout is not None else self.config.pool_timeout)
            verify_err: Optional[Exception] = None
            try:
                with pool.connection(timeout=eff_timeout) as conn:
                    self._verify_runtime_role_on_connection(conn)
            except DatabaseConfigurationError as exc:
                verify_err = exc
            except Exception as exc:
                if isinstance(exc, PersistenceError):
                    raise
                raise DatabaseUnavailableError(
                    f"PostgreSQL pool checkout failed ({self.config.sanitized_summary()['host']}): "
                    f"{type(exc).__name__}: {_redact_secrets(str(exc), self.config)}"
                ) from exc
            if verify_err is not None:
                # Close pool strictly AFTER returning `conn` cleanly so close() cannot block.
                self.close(timeout=2.0)
                raise verify_err

    def close(self, timeout: float = 5.0) -> None:
        """Shuts down the PostgreSQL connection pool cleanly (idempotent)."""
        with self._pool_lock:
            pool = self._pool
            self._pool = None
            fin = self._pool_finalizer
            self._pool_finalizer = None
            self._role_verified = False
            self._verified_role_summary = None

        if fin is not None:
            try:
                fin.detach()
            except Exception:
                pass
        if pool is not None:
            try:
                pool.close(timeout=timeout)
            except Exception:
                pass

    def __enter__(self) -> "PostgresConnectionManager":
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def pool_stats(self) -> Dict[str, Any]:
        """Returns sanitized pool telemetry without exposing credentials."""
        pool = self._pool
        raw_stats: Dict[str, Any] = {}
        if pool is not None and hasattr(pool, "get_stats"):
            try:
                raw_stats = dict(pool.get_stats() or {})
            except Exception:
                raw_stats = {}
        return {
            "pooled": self._connection_factory is None,
            "initialized": pool is not None,
            "purpose": self.config.purpose,
            "min_size": self.config.pool_min_size,
            "max_size": self.config.pool_max_size,
            "timeout_seconds": self.config.pool_timeout,
            "role_verified": self._role_verified,
            "stats": raw_stats,
        }

    def _open_raw_connection(self) -> Any:
        if self._connection_factory is not None:
            try:
                return self._connection_factory()
            except PersistenceError:
                raise
            except Exception as exc:
                raise DatabaseUnavailableError(
                    f"PostgreSQL connection factory failed: {_redact_secrets(str(exc), self.config)}"
                ) from exc

        self._validate_pre_connect_config()
        conninfo, kwargs, psycopg = self._build_conninfo_and_kwargs()
        try:
            return psycopg.connect(conninfo, **kwargs)
        except Exception as exc:
            raise DatabaseUnavailableError(
                f"Could not connect to PostgreSQL ({self.config.sanitized_summary()['host']}): "
                f"{type(exc).__name__}"
            ) from exc

    @staticmethod
    def _is_integrity_exception(exc: Exception) -> bool:
        name = type(exc).__name__.lower()
        sqlstate = str(getattr(exc, "sqlstate", "") or getattr(exc, "pgcode", "") or "")
        return (
            sqlstate.startswith("23")
            or "unique" in name
            or "integrity" in name
            or "foreignkey" in name
            or "checkviolation" in name
        )

    @staticmethod
    def _is_connection_exception(exc: Exception) -> bool:
        name = type(exc).__name__.lower()
        sqlstate = str(getattr(exc, "sqlstate", "") or getattr(exc, "pgcode", "") or "")
        return sqlstate.startswith("08") or "operationalerror" in name or "interfaceerror" in name

    @staticmethod
    def _apply_transaction_local_settings(
        conn: Any,
        tx_auth: PgTransactionAuth,
        *,
        ef_search: Optional[int] = None,
    ) -> None:
        if tx_auth.auth_verified and tx_auth.user_id:
            conn.execute("SELECT set_config('app.current_user_id', %s, true);", (tx_auth.user_id,))
            conn.execute("SELECT set_config('app.auth_verified', 'true', true);")
            conn.execute("SELECT set_config('app.auth_scope', %s, true);", (tx_auth.auth_scope,))
            conn.execute("SELECT set_config('app.auth_roles', %s, true);", (",".join(tx_auth.roles),))
            conn.execute("SELECT set_config('app.tenant_id', %s, true);", (tx_auth.tenant_id or "",))
        else:
            # Explicitly clear transaction-local identity settings at transaction entry
            # so pooled or reused connections never inherit stale authorization state.
            conn.execute("SELECT set_config('app.current_user_id', '', true);")
            conn.execute("SELECT set_config('app.auth_verified', 'false', true);")
            conn.execute("SELECT set_config('app.auth_scope', 'public', true);")
            conn.execute("SELECT set_config('app.auth_roles', '', true);")
            conn.execute("SELECT set_config('app.tenant_id', '', true);")
        if ef_search is not None and int(ef_search) > 0:
            conn.execute("SELECT set_config('hnsw.ef_search', %s, true);", (str(int(ef_search)),))

    @contextmanager
    def transaction(
        self,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
        require_auth: bool = False,
        require_internops_scope: bool = False,
        verified_user_id: Optional[str] = None,
        auth_verified: bool = False,
        ef_search: Optional[int] = None,
    ) -> Iterator[Any]:
        """
        Opens a PostgreSQL transaction using a pooled connection (or custom test
        `connection_factory`) with explicit BEGIN/COMMIT/ROLLBACK semantics and
        transaction-local (`is_local=true`) authorization GUCs.
        Never commits partial writes on error and never retains stale pooled context.
        """
        tx_auth = resolve_pg_transaction_auth(
            auth_context,
            require_auth=require_auth,
            require_internops_scope=require_internops_scope,
            verified_user_id=verified_user_id,
            auth_verified=auth_verified,
        )

        if self._connection_factory is not None:
            conn = self._open_raw_connection()
            try:
                self._apply_transaction_local_settings(conn, tx_auth, ef_search=ef_search)
                yield conn
                conn.commit()
            except (PersistenceError, AuthorizationError):
                try:
                    conn.rollback()
                except Exception:
                    pass
                raise
            except Exception as exc:
                try:
                    conn.rollback()
                except Exception:
                    pass
                safe_msg = _redact_secrets(str(exc), self.config)
                if self._is_integrity_exception(exc):
                    raise DatabaseIntegrityError(f"PostgreSQL integrity error: {safe_msg}") from exc
                if self._is_connection_exception(exc):
                    raise DatabaseUnavailableError(f"PostgreSQL connection error: {safe_msg}") from exc
                raise DatabaseQueryError(f"PostgreSQL query error: {safe_msg}") from exc
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
            return

        pool = self._get_or_create_pool()
        PoolTimeoutCls: Tuple[type, ...] = ()
        if self._pool_factory is None:
            _, p_timeout_cls = _import_psycopg_pool()
            PoolTimeoutCls = (p_timeout_cls,)

        role_rejection_err: Optional[DatabaseConfigurationError] = None
        try:
            with pool.connection(timeout=self.config.pool_timeout) as conn:
                if self.config.enforce_restricted_role and not self._role_verified:
                    try:
                        self._verify_runtime_role_on_connection(conn)
                    except DatabaseConfigurationError as exc:
                        # Defer pool shutdown until `with pool.connection()` returns `conn` cleanly.
                        role_rejection_err = exc

                if role_rejection_err is None:
                    try:
                        self._apply_transaction_local_settings(conn, tx_auth, ef_search=ef_search)
                        yield conn
                        conn.commit()
                    except (PersistenceError, AuthorizationError):
                        try:
                            conn.rollback()
                        except Exception:
                            pass
                        raise
                    except Exception as exc:
                        try:
                            conn.rollback()
                        except Exception:
                            pass
                        safe_msg = _redact_secrets(str(exc), self.config)
                        if self._is_integrity_exception(exc):
                            raise DatabaseIntegrityError(f"PostgreSQL integrity error: {safe_msg}") from exc
                        if self._is_connection_exception(exc):
                            raise DatabaseUnavailableError(f"PostgreSQL connection error: {safe_msg}") from exc
                        raise DatabaseQueryError(f"PostgreSQL query error: {safe_msg}") from exc
        except (PersistenceError, AuthorizationError):
            raise
        except Exception as exc:
            if (
                (PoolTimeoutCls and isinstance(exc, PoolTimeoutCls))
                or isinstance(exc, TimeoutError)
                or "pooltimeout" in type(exc).__name__.lower()
            ):
                raise DatabaseUnavailableError(
                    f"PostgreSQL connection pool exhausted after {self.config.pool_timeout:.1f}s "
                    f"({self.config.sanitized_summary()['host']}): {_redact_secrets(str(exc), self.config)}"
                ) from exc
            raise DatabaseUnavailableError(
                f"PostgreSQL connection pool error ({self.config.sanitized_summary()['host']}): "
                f"{type(exc).__name__}: {_redact_secrets(str(exc), self.config)}"
            ) from exc

        if role_rejection_err is not None:
            self.close(timeout=2.0)
            raise role_rejection_err

    def apply_schema(
        self,
        schema_sql_path: Optional[Path] = None,
        *,
        apply_hnsw_indexes: bool = False,
        apply_rls: bool = False,
    ) -> Dict[str, Any]:
        """
        Applies schema.sql safely inside a transaction guarded by a PostgreSQL advisory lock.
        Optionally applies indexes_hnsw.sql and/or rls.sql when requested.
        """
        target = Path(schema_sql_path or SCHEMA_SQL_PATH).resolve()
        if not target.is_file():
            raise FileNotFoundError(f"PostgreSQL schema SQL file not found: {target}")
        ddl = target.read_text(encoding="utf-8")
        checksum = hashlib.sha256(ddl.encode("utf-8")).hexdigest()

        with self.transaction() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(%s);", (_SCHEMA_LOCK_ID,))
            conn.execute(ddl)
            conn.execute(
                """
                UPDATE rag.schema_migrations
                SET checksum = %s
                WHERE version = 1;
                """,
                (checksum,),
            )
            if apply_hnsw_indexes:
                hnsw_ddl = HNSW_SQL_PATH.read_text(encoding="utf-8")
                conn.execute(hnsw_ddl)
            if apply_rls:
                rls_ddl = RLS_SQL_PATH.read_text(encoding="utf-8")
                conn.execute(rls_ddl)
        return {
            "success": True,
            "schema": self.config.schema,
            "schema_path": str(target),
            "checksum": checksum,
            "hnsw_applied": bool(apply_hnsw_indexes),
            "rls_applied": bool(apply_rls),
        }

    def apply_rls(self, rls_sql_path: Optional[Path] = None) -> Dict[str, Any]:
        """
        Applies Row-Level Security policies (`rls.sql`) explicitly inside a locked transaction
        and verifies `ENABLE` + `FORCE ROW LEVEL SECURITY` on protected tables.
        """
        target = Path(rls_sql_path or RLS_SQL_PATH).resolve()
        if not target.is_file():
            raise FileNotFoundError(f"PostgreSQL RLS SQL file not found: {target}")
        rls_ddl = target.read_text(encoding="utf-8")
        schema = validate_sql_identifier(self.config.schema, kind="schema")

        with self.transaction() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(%s);", (_SCHEMA_LOCK_ID,))
            conn.execute(rls_ddl)
            rows = conn.execute(
                """
                SELECT c.relname, c.relrowsecurity, c.relforcerowsecurity
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = %s AND c.relkind = 'r'
                ORDER BY c.relname;
                """,
                (schema,),
            ).fetchall()
            pol_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM pg_policies WHERE schemaname = %s;",
                (schema,),
            ).fetchone()

        rls_flags = {
            str(r["relname"] if isinstance(r, dict) else r[0]): {
                "rls_enabled": bool(r["relrowsecurity"] if isinstance(r, dict) else r[1]),
                "force_rls": bool(r["relforcerowsecurity"] if isinstance(r, dict) else r[2]),
            }
            for r in rows
        }
        missing_rls = [
            t
            for t in _RLS_PROTECTED_TABLES
            if not (rls_flags.get(t, {}).get("rls_enabled") and rls_flags.get(t, {}).get("force_rls"))
        ]
        if missing_rls:
            raise DatabaseConfigurationError(
                f"FORCE ROW LEVEL SECURITY verification failed for table(s): {missing_rls}"
            )
        pol_cnt = int((pol_row["cnt"] if isinstance(pol_row, dict) else pol_row[0]) or 0)
        return {
            "rls_applied": True,
            "schema": schema,
            "rls_path": str(target),
            "policy_count": pol_cnt,
            "tables": rls_flags,
        }

    def verify_schema_ready(
        self,
        *,
        expected_tables: Sequence[str] = EXPECTED_RAG_TABLES,
        min_schema_version: int = EXPECTED_SCHEMA_VERSION,
        check_write_privileges: bool = False,
    ) -> Dict[str, Any]:
        """
        Verifies an already-initialized PostgreSQL schema without running any DDL
        (`CREATE EXTENSION`, `CREATE SCHEMA`, or `CREATE TABLE`).
        """
        schema = validate_sql_identifier(self.config.schema, kind="schema")
        with self.transaction() as conn:
            db_row = conn.execute(
                "SELECT current_database() AS db, current_user AS role_name;"
            ).fetchone()
            ext_row = conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector' LIMIT 1;"
            ).fetchone()
            if not ext_row:
                raise DatabaseUnavailableError(
                    "pgvector extension ('vector') is not installed in target PostgreSQL database."
                )
            ext_ver = str(ext_row["extversion"] if isinstance(ext_row, dict) else ext_row[0])

            ns_row = conn.execute(
                "SELECT 1 AS ok FROM pg_namespace WHERE nspname = %s LIMIT 1;",
                (schema,),
            ).fetchone()
            if not ns_row:
                raise DatabaseConfigurationError(
                    f"PostgreSQL schema '{schema}' does not exist; execute administrative bootstrap first."
                )

            usage_row = conn.execute(
                "SELECT has_schema_privilege(current_user, %s, 'USAGE') AS can_use;",
                (schema,),
            ).fetchone()
            if not (usage_row and (usage_row["can_use"] if isinstance(usage_row, dict) else usage_row[0])):
                raise DatabaseConfigurationError(
                    f"Current PostgreSQL role lacks USAGE privilege on schema '{schema}'."
                )

            tbl_rows = conn.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = %s ORDER BY tablename;",
                (schema,),
            ).fetchall()
            present_tables = {
                str(r["tablename"] if isinstance(r, dict) else r[0]) for r in tbl_rows
            }
            missing_tables = [t for t in expected_tables if t not in present_tables]
            if missing_tables:
                raise DatabaseConfigurationError(
                    f"Schema '{schema}' is missing required tables: {missing_tables}; "
                    "execute administrative bootstrap before --schema-ready migration."
                )

            mig_row = conn.execute(
                f"SELECT COALESCE(MAX(version), 0) AS max_ver FROM {schema}.schema_migrations;"
            ).fetchone()
            max_ver = int((mig_row["max_ver"] if isinstance(mig_row, dict) else mig_row[0]) or 0)
            if max_ver < int(min_schema_version):
                raise DatabaseConfigurationError(
                    f"Schema version {max_ver} in '{schema}.schema_migrations' is below required "
                    f"version {min_schema_version}; execute administrative bootstrap first."
                )

            missing_privs: list[str] = []
            for tbl in expected_tables:
                clean_tbl = validate_sql_identifier(tbl, kind="table")
                qualified = f"{schema}.{clean_tbl}"
                priv_row = conn.execute(
                    "SELECT has_table_privilege(current_user, %s, 'SELECT') AS can_sel;",
                    (qualified,),
                ).fetchone()
                if not (priv_row and (priv_row["can_sel"] if isinstance(priv_row, dict) else priv_row[0])):
                    missing_privs.append(f"SELECT:{qualified}")

            if check_write_privileges:
                for tbl in _MIGRATOR_WRITE_TABLES:
                    if tbl not in expected_tables:
                        continue
                    clean_tbl = validate_sql_identifier(tbl, kind="table")
                    qualified = f"{schema}.{clean_tbl}"
                    w_row = conn.execute(
                        """
                        SELECT
                            has_table_privilege(current_user, %s, 'INSERT') AS can_ins,
                            has_table_privilege(current_user, %s, 'UPDATE') AS can_upd;
                        """,
                        (qualified, qualified),
                    ).fetchone()
                    can_ins = bool(w_row and (w_row["can_ins"] if isinstance(w_row, dict) else w_row[0]))
                    can_upd = bool(w_row and (w_row["can_upd"] if isinstance(w_row, dict) else w_row[1]))
                    if not can_ins:
                        missing_privs.append(f"INSERT:{qualified}")
                    if not can_upd:
                        missing_privs.append(f"UPDATE:{qualified}")

            if missing_privs:
                raise DatabaseConfigurationError(
                    f"Current PostgreSQL role lacks required privileges in schema '{schema}': {missing_privs}"
                )

            role_info = conn.execute(
                """
                SELECT
                    r.rolsuper,
                    r.rolbypassrls,
                    has_database_privilege(current_user, current_database(), 'CREATE') AS has_db_create
                FROM pg_roles r
                WHERE r.rolname = current_user
                LIMIT 1;
                """
            ).fetchone()

        db_name = str(db_row["db"] if isinstance(db_row, dict) else db_row[0])
        is_super = bool(role_info and (role_info["rolsuper"] if isinstance(role_info, dict) else role_info[0]))
        bypass_rls = bool(role_info and (role_info["rolbypassrls"] if isinstance(role_info, dict) else role_info[1]))
        has_db_create = bool(role_info and (role_info["has_db_create"] if isinstance(role_info, dict) else role_info[2]))
        return {
            "schema_ready": True,
            "database": db_name,
            "schema": schema,
            "pgvector_version": ext_ver,
            "schema_version": max_ver,
            "tables_verified": sorted(expected_tables),
            "privileges_verified": True,
            "write_privileges_checked": bool(check_write_privileges),
            "is_superuser": is_super,
            "bypassrls": bypass_rls,
            "has_database_create": has_db_create,
        }

    def provision_roles(
        self,
        *,
        migrator_role: str = "uptoskills_rag_migrator",
        migrator_password: Optional[str] = None,
        app_role: str = "uptoskills_rag_app",
        app_password: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Idempotently provisions `uptoskills_rag_migrator` and least-privilege `uptoskills_rag_app`
        matching `roles.sql` without dropping existing roles or granting database-level CREATE.
        Never prints or logs passwords.
        """
        schema = validate_sql_identifier(self.config.schema, kind="schema")
        clean_migrator = validate_sql_identifier(migrator_role, kind="role")
        clean_app = validate_sql_identifier(app_role, kind="role")
        if clean_migrator == clean_app:
            raise ValueError("Migration role and runtime role must be distinct.")

        from psycopg import sql as pg_sql  # type: ignore

        with self.transaction() as conn:
            for rname, rpass, attrs in (
                (clean_migrator, migrator_password, "LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT"),
                (clean_app, app_password, "LOGIN NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE"),
            ):
                exists = conn.execute(
                    "SELECT 1 AS ok FROM pg_roles WHERE rolname = %s LIMIT 1;",
                    (rname,),
                ).fetchone()
                ident = pg_sql.Identifier(rname)
                if exists:
                    if rpass:
                        conn.execute(
                            pg_sql.SQL(f"ALTER ROLE {{}} WITH {attrs} PASSWORD {{}};").format(
                                ident, pg_sql.Literal(rpass)
                            )
                        )
                    else:
                        conn.execute(pg_sql.SQL(f"ALTER ROLE {{}} WITH {attrs};").format(ident))
                else:
                    if not (rpass and rpass.strip()):
                        raise DatabaseConfigurationError(
                            f"Creating new PostgreSQL role '{rname}' requires an explicit non-empty password."
                        )
                    conn.execute(
                        pg_sql.SQL(f"CREATE ROLE {{}} WITH {attrs} PASSWORD {{}};").format(
                            ident, pg_sql.Literal(rpass)
                        )
                    )

            schema_ident = pg_sql.Identifier(schema)
            mig_ident = pg_sql.Identifier(clean_migrator)
            app_ident = pg_sql.Identifier(clean_app)

            conn.execute(pg_sql.SQL("ALTER SCHEMA {} OWNER TO {};").format(schema_ident, mig_ident))
            conn.execute(pg_sql.SQL("GRANT USAGE, CREATE ON SCHEMA {} TO {};").format(schema_ident, mig_ident))
            conn.execute(
                pg_sql.SQL("GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA {} TO {};").format(schema_ident, mig_ident)
            )
            conn.execute(
                pg_sql.SQL("GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA {} TO {};").format(schema_ident, mig_ident)
            )

            conn.execute(pg_sql.SQL("REVOKE ALL ON SCHEMA public FROM {};").format(app_ident))
            conn.execute(
                pg_sql.SQL("REVOKE ALL ON ALL TABLES IN SCHEMA {} FROM {};").format(schema_ident, app_ident)
            )
            conn.execute(
                pg_sql.SQL("REVOKE ALL ON ALL SEQUENCES IN SCHEMA {} FROM {};").format(schema_ident, app_ident)
            )
            conn.execute(pg_sql.SQL("GRANT USAGE ON SCHEMA {} TO {};").format(schema_ident, app_ident))

            rw_list = pg_sql.SQL(", ").join(
                pg_sql.SQL("{}.{}").format(schema_ident, pg_sql.Identifier(t)) for t in _APP_RW_TABLES
            )
            ro_list = pg_sql.SQL(", ").join(
                pg_sql.SQL("{}.{}").format(schema_ident, pg_sql.Identifier(t)) for t in _APP_RO_TABLES
            )
            conn.execute(pg_sql.SQL("GRANT SELECT, INSERT, UPDATE, DELETE ON {} TO {};").format(rw_list, app_ident))
            conn.execute(pg_sql.SQL("GRANT SELECT ON {} TO {};").format(ro_list, app_ident))

            role_rows = conn.execute(
                """
                SELECT rolname, rolsuper, rolinherit, rolcreaterole, rolcreatedb, rolcanlogin, rolbypassrls
                FROM pg_roles
                WHERE rolname = ANY(%s)
                ORDER BY rolname;
                """,
                ([clean_migrator, clean_app],),
            ).fetchall()
            priv_rows = conn.execute(
                """
                SELECT table_name, string_agg(privilege_type, ',' ORDER BY privilege_type) AS privs
                FROM information_schema.table_privileges
                WHERE grantee = %s AND table_schema = %s
                GROUP BY table_name
                ORDER BY table_name;
                """,
                (clean_app, schema),
            ).fetchall()
            mig_db_create_row = conn.execute(
                "SELECT has_database_privilege(%s, current_database(), 'CREATE') AS has_db_create;",
                (clean_migrator,),
            ).fetchone()

        role_summary = {
            str(r["rolname"] if isinstance(r, dict) else r[0]): {
                "superuser": bool(r["rolsuper"] if isinstance(r, dict) else r[1]),
                "inherit": bool(r["rolinherit"] if isinstance(r, dict) else r[2]),
                "createrole": bool(r["rolcreaterole"] if isinstance(r, dict) else r[3]),
                "createdb": bool(r["rolcreatedb"] if isinstance(r, dict) else r[4]),
                "canlogin": bool(r["rolcanlogin"] if isinstance(r, dict) else r[5]),
                "bypassrls": bool(r["rolbypassrls"] if isinstance(r, dict) else r[6]),
            }
            for r in role_rows
        }
        if role_summary.get(clean_app, {}).get("superuser") or role_summary.get(clean_app, {}).get("bypassrls"):
            raise DatabaseConfigurationError(
                f"Runtime role '{clean_app}' violates NOSUPERUSER NOBYPASSRLS constraint."
            )
        app_privs = {
            str(r["table_name"] if isinstance(r, dict) else r[0]): str(r["privs"] if isinstance(r, dict) else r[1])
            for r in priv_rows
        }
        return {
            "roles_provisioned": True,
            "schema": schema,
            "roles": role_summary,
            "migrator_has_database_create": bool(
                mig_db_create_row
                and (mig_db_create_row["has_db_create"] if isinstance(mig_db_create_row, dict) else mig_db_create_row[0])
            ),
            "app_table_privileges": app_privs,
        }

    def admin_bootstrap(
        self,
        *,
        schema_sql_path: Optional[Path] = None,
        apply_hnsw_indexes: bool = False,
        apply_rls: bool = False,
        provision_roles: bool = True,
        migrator_role: str = "uptoskills_rag_migrator",
        migrator_password: Optional[str] = None,
        app_role: str = "uptoskills_rag_app",
        app_password: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Explicit repeatable administrative bootstrap:
        1) Applies `schema.sql` (pgvector extension, `rag` schema, tables, version row),
        2) Optionally provisions `uptoskills_rag_migrator` & `uptoskills_rag_app` privileges,
        3) Optionally applies `rls.sql`,
        4) Verifies schema readiness.
        """
        schema_res = self.apply_schema(
            schema_sql_path=schema_sql_path,
            apply_hnsw_indexes=apply_hnsw_indexes,
            apply_rls=False,
        )
        roles_res = None
        if provision_roles:
            roles_res = self.provision_roles(
                migrator_role=migrator_role,
                migrator_password=migrator_password,
                app_role=app_role,
                app_password=app_password,
            )
        rls_res = self.apply_rls() if apply_rls else None
        ready_res = self.verify_schema_ready(check_write_privileges=False)
        return {
            "bootstrap_complete": True,
            "schema": schema_res,
            "roles": roles_res,
            "rls": rls_res,
            "schema_ready": ready_res,
        }

    def health_check(self) -> Dict[str, Any]:
        """Verifies PostgreSQL connectivity, `rag` schema presence, and `vector` extension."""
        t0 = time.perf_counter()
        try:
            with self.transaction() as conn:
                row = conn.execute(
                    "SELECT current_database() AS db, current_schema() AS schema_name;"
                ).fetchone()
                ext = conn.execute(
                    "SELECT extversion FROM pg_extension WHERE extname = 'vector' LIMIT 1;"
                ).fetchone()
                mig = conn.execute(
                    "SELECT COALESCE(MAX(version), 0) AS max_ver FROM rag.schema_migrations;"
                ).fetchone()
        except PersistenceError as exc:
            return {
                "healthy": False,
                "error": str(exc),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        db_name = row["db"] if isinstance(row, dict) else row[0]
        ext_ver = (ext["extversion"] if isinstance(ext, dict) else ext[0]) if ext else None
        max_ver = (mig["max_ver"] if isinstance(mig, dict) else mig[0]) if mig else 0
        return {
            "healthy": bool(ext_ver),
            "database": db_name,
            "pgvector_version": ext_ver,
            "schema_version": int(max_ver or 0),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "pool": self.pool_stats(),
        }
