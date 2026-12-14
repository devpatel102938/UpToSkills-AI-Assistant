"""
Trusted server-side authentication & authorization contracts for Phase 8 RAG.

Security invariants:
- No production identity/MongoDB auth provider exists yet in this repository.
- Clients must NEVER be permitted to self-assert `user_id`, `owner_user_id`, or
  `auth_verified=True`.
- Retrieval of uploaded documents and hybrid queries fail closed unless a
  server-sealed TrustedAuthContext is supplied.
- Only trusted server middleware / AuthProvider implementations (or explicit
  test-only providers inside automated test suites) may seal contexts.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import posixpath
import re
import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import Any, Mapping, Optional, Tuple
from urllib.parse import unquote, urlsplit

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

_RESERVED_SENTINELS = frozenset({
    "",
    "*",
    "all",
    "anonymous",
    "anon",
    "guest",
    "null",
    "none",
    "public",
    "__legacy_unowned__",
})


class AuthenticationError(PermissionError):
    """Raised when server authentication is missing, invalid, or unconfigured."""


class AuthenticationNotConfiguredError(AuthenticationError):
    """Raised when no production identity provider has been configured."""


class AuthorizationError(PermissionError):
    """Raised when a caller is unauthorized to access a document or scope."""


class TrustedAuthContext(BaseModel):
    """
    Immutable, server-sealed caller identity passed into Phase 8 retrieval
    and authenticated document ingestion.

    Security Note: Direct instantiation or JSON deserialization leaves the
    private `_server_sealed` flag False so client payloads cannot forge
    `auth_verified=True`. Only `AuthProvider._seal_context` (used by trusted
    server middleware or `TestingAuthProvider` in tests) sets `_server_sealed=True`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    user_id: str = Field(default="", description="Verified canonical application user ID.")
    session_id: Optional[str] = Field(
        default=None, description="Verified active session identifier."
    )
    tenant_id: Optional[str] = Field(
        default=None, description="Optional tenant/organization boundary."
    )
    auth_verified: bool = Field(
        default=False,
        description="Whether a trusted server provider verified the caller identity.",
    )
    auth_method: str = Field(
        default="unverified",
        description="Authentication mechanism recorded by the server provider.",
    )
    roles: Tuple[str, ...] = Field(
        default_factory=tuple,
        description="Server-resolved role claims (never trusted from client input).",
    )
    _server_sealed: bool = PrivateAttr(default=False)

    @property
    def is_server_sealed(self) -> bool:
        """True only when constructed by a trusted server AuthProvider."""
        return bool(self._server_sealed and self.auth_verified)

    @classmethod
    def from_client_payload(cls, payload: Mapping[str, Any]) -> "TrustedAuthContext":
        """
        Safely constructs an UNVERIFIED representation from raw client input.

        Explicitly ignores any client-supplied `auth_verified`, `owner_user_id`,
        `roles`, or seal flags so callers cannot escalate privileges. Passing
        this unverified object to uploaded-document retrieval will fail closed.
        """
        raw_user = str(payload.get("user_id") or "").strip() if isinstance(payload, Mapping) else ""
        raw_session = payload.get("session_id") if isinstance(payload, Mapping) else None
        raw_tenant = payload.get("tenant_id") if isinstance(payload, Mapping) else None
        return cls(
            user_id=raw_user,
            session_id=str(raw_session).strip() if raw_session else None,
            tenant_id=str(raw_tenant).strip() if raw_tenant else None,
            auth_verified=False,
            auth_method="untrusted_client_payload",
            roles=(),
        )


def _mint_server_context(
    *,
    user_id: str,
    session_id: Optional[str] = None,
    tenant_id: Optional[str] = None,
    auth_method: str = "server_session",
    roles: Tuple[str, ...] = (),
) -> TrustedAuthContext:
    """Internal helper used exclusively by AuthProvider implementations."""
    clean_uid = (user_id or "").strip()
    if clean_uid.lower() in _RESERVED_SENTINELS:
        raise AuthenticationError("Cannot issue TrustedAuthContext for empty or reserved user_id.")
    clean_sess = session_id.strip() if isinstance(session_id, str) and session_id.strip() else None
    clean_tenant = tenant_id.strip() if isinstance(tenant_id, str) and tenant_id.strip() else None
    ctx = TrustedAuthContext(
        user_id=clean_uid,
        session_id=clean_sess,
        tenant_id=clean_tenant,
        auth_verified=True,
        auth_method=auth_method,
        roles=tuple(roles),
    )
    object.__setattr__(ctx, "_server_sealed", True)
    return ctx


class AuthProvider(ABC):
    """
    Interface for integrating future MongoDB + JWT/session authentication
    middleware cleanly into Phase 8 without rewriting retrieval logic.
    """

    @abstractmethod
    def authenticate(
        self,
        *,
        token: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> TrustedAuthContext:
        """Verifies server credentials and returns a server-sealed TrustedAuthContext."""

    @staticmethod
    def _seal_context(
        *,
        user_id: str,
        session_id: Optional[str] = None,
        tenant_id: Optional[str] = None,
        auth_method: str = "server_session",
        roles: Tuple[str, ...] = (),
    ) -> TrustedAuthContext:
        return _mint_server_context(
            user_id=user_id,
            session_id=session_id,
            tenant_id=tenant_id,
            auth_method=auth_method,
            roles=roles,
        )


class UnconfiguredAuthProvider(AuthProvider):
    """
    Fail-closed default provider used when no production MongoDB / JWT
    authentication backend is connected.
    """

    def authenticate(
        self,
        *,
        token: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> TrustedAuthContext:
        raise AuthenticationNotConfiguredError(
            "Production user authentication is not configured yet: MongoDB session/JWT "
            "verification middleware must supply a server-sealed TrustedAuthContext."
        )


class TestingAuthProvider(AuthProvider):
    """
    Test-only AuthProvider for isolated automated tests and local verification.

    Refuses to run when APP_ENV/RAG_ENV/ENVIRONMENT indicates production.
    Never wire this directly into user-facing production endpoints.
    """

    def authenticate(
        self,
        *,
        token: Optional[str] = None,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        tenant_id: Optional[str] = None,
        roles: Tuple[str, ...] = ("candidate",),
    ) -> TrustedAuthContext:
        env = (
            os.getenv("RAG_ENV")
            or os.getenv("APP_ENV")
            or os.getenv("ENVIRONMENT")
            or ""
        ).strip().lower()
        if env in ("prod", "production"):
            raise AuthenticationError(
                "TestingAuthProvider is strictly disabled in production environments."
            )
        resolved_uid = (user_id or token or "").strip()
        if not resolved_uid:
            raise AuthenticationError("TestingAuthProvider requires a non-empty user_id.")
        return self._seal_context(
            user_id=resolved_uid,
            session_id=session_id,
            tenant_id=tenant_id,
            auth_method="testing_provider",
            roles=roles,
        )


def validate_trusted_auth(
    auth_context: Optional[TrustedAuthContext],
    *,
    require_session: bool = False,
) -> TrustedAuthContext:
    """
    Fail-closed gate verifying that caller identity is server-verified and
    server-sealed before any uploaded-document access is permitted.
    """
    if auth_context is None:
        raise AuthorizationError(
            "Authenticated server TrustedAuthContext is required for uploaded-document access."
        )
    if not isinstance(auth_context, TrustedAuthContext):
        raise AuthorizationError("Invalid auth_context type; expected TrustedAuthContext.")
    if not auth_context.auth_verified or not auth_context.is_server_sealed:
        raise AuthorizationError(
            "Unverified or client-forged auth context rejected: server-sealed verification required."
        )
    uid = (auth_context.user_id or "").strip()
    if not uid or uid.lower() in _RESERVED_SENTINELS:
        raise AuthorizationError("TrustedAuthContext does not contain a valid user_id.")
    if require_session and not (auth_context.session_id and auth_context.session_id.strip()):
        raise AuthorizationError("A verified session_id is required for session-scoped access.")
    return auth_context


CANONICAL_PLATFORM_ROLES = frozenset({"candidate", "intern", "team_lead", "admin"})
INTERNOPS_AUTHORIZED_ROLES = frozenset({"intern", "team_lead", "admin"})
PUBLIC_PLATFORM_ROLES = frozenset({"candidate", "public", "user", "student", "corporate", "campus", "guest"})

PUBLIC_INTERNOPS_RECORD_IDS = frozenset({"INTERNOPS-PORTAL-001"})
_INTERNOPS_ELIGIBLE_ROLES = frozenset({"intern", "team_lead", "admin", "internops"})


def _b64url_decode(segment: str) -> bytes:
    padded = segment + "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


class _ReplayJtiCache:
    """Thread-safe bounded TTL cache rejecting replayed S2S JWT IDs (`jti`)."""

    def __init__(self, max_entries: int = 8192) -> None:
        self._lock = threading.Lock()
        self._entries: "OrderedDict[str, float]" = OrderedDict()
        self._max_entries = max_entries

    def check_and_record(self, jti: str, exp: float, now: float) -> bool:
        with self._lock:
            expired_keys = [k for k, v in self._entries.items() if v <= now]
            for k in expired_keys:
                self._entries.pop(k, None)
            if jti in self._entries:
                return False
            self._entries[jti] = exp
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
            return True


_DEFAULT_S2S_REPLAY_CACHE = _ReplayJtiCache()


class NodeGatewayAuthProvider(AuthProvider):
    """
    Production server-to-server AuthProvider verifying short-lived HS256 assertions
    minted by the authoritative UpToSkills Node API backend.

    Fails closed when shared secret is absent, signature fails, claims are expired,
    `jti` is missing/replayed, role claims are uncanonical, or a privileged role lacks
    `email_verified=True`.
    """

    EXPECTED_ISSUER = "uptoskills-node-api"
    EXPECTED_AUDIENCE = "uptoskills-python-rag"
    MAX_TTL_SECONDS = 300
    MAX_CLOCK_SKEW_SECONDS = 15

    def __init__(
        self,
        *,
        shared_secret: Optional[str] = None,
        replay_cache: Optional[_ReplayJtiCache] = None,
    ) -> None:
        self._explicit_secret = shared_secret
        self._replay_cache = replay_cache or _DEFAULT_S2S_REPLAY_CACHE

    def _resolve_secret(self) -> str:
        secret = (
            self._explicit_secret
            if self._explicit_secret is not None
            else (
                os.getenv("RAG_INTERNAL_AUTH_SECRET")
                or os.getenv("NODE_PYTHON_AUTH_SECRET")
                or ""
            )
        ).strip()
        if len(secret) < 16:
            raise AuthenticationNotConfiguredError(
                "Internal Node-to-Python auth secret (RAG_INTERNAL_AUTH_SECRET) is not configured."
            )
        return secret

    def authenticate(
        self,
        *,
        token: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> TrustedAuthContext:
        ctx, _claims = self.authenticate_with_claims(token=token, session_id=session_id)
        return ctx

    def authenticate_with_claims(
        self,
        *,
        token: Optional[str] = None,
        session_id: Optional[str] = None,
        allow_anonymous: bool = False,
    ) -> Tuple[Optional[TrustedAuthContext], Mapping[str, Any]]:
        secret = self._resolve_secret()
        raw_token = (token or "").strip()
        if raw_token.lower().startswith("bearer "):
            raw_token = raw_token.split(" ", 1)[1].strip()
        if not raw_token:
            raise AuthenticationError("Missing internal Node-to-Python authentication token.")

        parts = raw_token.split(".")
        if len(parts) != 3:
            raise AuthenticationError("Malformed internal authentication JWT.")
        header_b64, payload_b64, sig_b64 = parts
        try:
            header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
            payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
            provided_sig = _b64url_decode(sig_b64)
        except Exception as exc:
            raise AuthenticationError("Invalid base64/JSON encoding in internal JWT.") from exc

        if not isinstance(header, dict) or not isinstance(payload, dict):
            raise AuthenticationError("Invalid JWT header or payload object.")
        if header.get("alg") != "HS256":
            raise AuthenticationError("Unsupported JWT algorithm; HS256 required.")

        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
        if not hmac.compare_digest(provided_sig, expected_sig):
            raise AuthenticationError("Invalid internal authentication token signature.")

        now = time.time()
        if payload.get("iss") != self.EXPECTED_ISSUER:
            raise AuthenticationError("Invalid internal token issuer.")
        if payload.get("aud") != self.EXPECTED_AUDIENCE:
            raise AuthenticationError("Invalid internal token audience.")

        iat = payload.get("iat")
        exp = payload.get("exp")
        if not isinstance(iat, (int, float)) or not isinstance(exp, (int, float)):
            raise AuthenticationError("Internal token missing numeric iat/exp claims.")
        if exp <= now - self.MAX_CLOCK_SKEW_SECONDS:
            raise AuthenticationError("Internal authentication token expired.")
        if iat > now + self.MAX_CLOCK_SKEW_SECONDS:
            raise AuthenticationError("Internal authentication token issued in the future.")
        if (exp - iat) > self.MAX_TTL_SECONDS:
            raise AuthenticationError("Internal authentication token TTL exceeds allowed maximum.")

        jti = str(payload.get("jti") or "").strip()
        if not jti:
            raise AuthenticationError("Internal authentication token missing jti.")
        if not self._replay_cache.check_and_record(jti, float(exp) + self.MAX_CLOCK_SKEW_SECONDS, now):
            raise AuthenticationError("Replayed internal authentication token rejected.")

        raw_roles = payload.get("roles")
        if isinstance(raw_roles, str):
            raw_roles = [raw_roles]
        if not isinstance(raw_roles, (list, tuple)) or not raw_roles:
            raise AuthorizationError("Internal authentication token missing canonical role claims.")
        norm_roles = tuple(str(r).strip().lower() for r in raw_roles if isinstance(r, str) and r.strip())
        if not norm_roles or any(r not in CANONICAL_PLATFORM_ROLES for r in norm_roles):
            raise AuthorizationError("Internal authentication token contains non-canonical role.")

        is_anonymous = bool(payload.get("anonymous") is True)
        sub = str(payload.get("sub") or "").strip()
        if is_anonymous:
            if any(r in INTERNOPS_AUTHORIZED_ROLES for r in norm_roles):
                raise AuthorizationError("Anonymous requests cannot hold privileged roles.")
            if not allow_anonymous:
                raise AuthenticationError("Anonymous service assertion cannot mint TrustedAuthContext.")
            return None, payload

        if not sub or sub.lower() in _RESERVED_SENTINELS:
            raise AuthenticationError("Internal authentication token missing valid subject.")

        if any(r in INTERNOPS_AUTHORIZED_ROLES for r in norm_roles):
            if payload.get("email_verified") is not True:
                raise AuthorizationError(
                    "Verified email is required for privileged InternOps or admin role access."
                )

        token_sid = str(payload.get("session_id") or "").strip() or None
        if session_id and token_sid and session_id.strip() != token_sid:
            raise AuthorizationError("Internal token session_id mismatch.")

        ctx = self._seal_context(
            user_id=sub,
            session_id=token_sid or session_id,
            tenant_id=str(payload.get("tenant_id") or "").strip() or None,
            auth_method="node_s2s_hs256",
            roles=norm_roles,
        )
        return ctx, payload
AUTH_DENIAL_ERROR_CODES = frozenset(
    {
        "MISSING_AUTH_CONTEXT",
        "UNAUTHORIZED_DOCUMENT",
        "UNAUTHORIZED_INTERNOPS",
        "AUTH_REQUIRED",
    }
)
_INTERNOPS_HOST = "internops.uptoskills.com"
_INTERNOPS_PUBLIC_ENTRY_PATHS = frozenset({"", "/"})


def resolve_auth_scope(auth_context: Optional[TrustedAuthContext]) -> str:
    """
    Resolves effective authorization scope (`'internops'` or `'public'`) strictly
    from a server-sealed `TrustedAuthContext`. Client-forged, empty, or public-only
    role contexts always resolve to `'public'`.
    """
    if (
        not isinstance(auth_context, TrustedAuthContext)
        or not auth_context.auth_verified
        or not auth_context.is_server_sealed
    ):
        return "public"
    uid = (auth_context.user_id or "").strip()
    if not uid or uid.lower() in _RESERVED_SENTINELS:
        return "public"
    norm_roles = {
        r.strip().lower()
        for r in auth_context.roles
        if isinstance(r, str) and r.strip()
    }
    if norm_roles & _INTERNOPS_ELIGIBLE_ROLES:
        return "internops"
    return "public"


def has_valid_trusted_auth(
    auth_context: Optional[TrustedAuthContext],
    *,
    require_session: bool = False,
    require_internops_scope: bool = False,
) -> Tuple[bool, Optional[str]]:
    """Non-throwing helper validating a server-sealed `TrustedAuthContext`."""
    try:
        validated = validate_trusted_auth(auth_context, require_session=require_session)
    except (AuthenticationError, AuthorizationError) as exc:
        return False, str(exc)
    if require_internops_scope and resolve_auth_scope(validated) != "internops":
        return (
            False,
            "Verified account role does not authorize access to private InternOps records.",
        )
    return True, None


def _normalize_internops_path(raw_path: str) -> str:
    decoded = unquote(raw_path or "/").replace("\\", "/")
    segments = [seg for seg in decoded.split("/") if seg not in ("", ".")]
    norm = posixpath.normpath("/" + "/".join(segments))
    if not norm.startswith("/"):
        norm = "/" + norm
    return "/" if norm == "/." else norm


def is_protected_internops_url(raw_url: Optional[str]) -> bool:
    """
    Returns True for authenticated InternOps workspace URLs or routes
    (`https://internops.uptoskills.com/<path != />` or `/internops/...`),
    while leaving the public entry shell `https://internops.uptoskills.com/` allowed.
    """
    if not raw_url or not isinstance(raw_url, str):
        return False
    cleaned = raw_url.strip()
    if not cleaned:
        return False
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return bool(re.search(r"internops\.uptoskills\.com/", cleaned, re.IGNORECASE))

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    norm_path = _normalize_internops_path(parsed.path).lower()
    if host == _INTERNOPS_HOST:
        return norm_path not in _INTERNOPS_PUBLIC_ENTRY_PATHS
    if not host and (norm_path == "/internops" or norm_path.startswith("/internops/")):
        return True
    return False


def is_private_internops_evidence(
    *,
    source_type: Optional[str] = None,
    record_id: Optional[str] = None,
    product_key: Optional[str] = None,
    source_url: Optional[str] = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> bool:
    """
    Identifies private/authenticated InternOps workspace evidence across KB chunks,
    citations, and URLs, keeping only the public entry record `INTERNOPS-PORTAL-001`
    and `https://internops.uptoskills.com/` unrestricted.
    """
    if source_type == "uploaded_document":
        return False

    if is_protected_internops_url(source_url):
        return True

    meta = metadata or {}
    meta_url = meta.get("source_url")
    if isinstance(meta_url, str) and is_protected_internops_url(meta_url):
        return True

    rid = (record_id or str(meta.get("record_id") or "")).strip().upper()
    if rid:
        if rid in PUBLIC_INTERNOPS_RECORD_IDS:
            return False
        if rid.startswith("INTERNOPS-"):
            return True

    pkey = (product_key or str(meta.get("product_key") or "")).strip().lower()
    if pkey == "internops" and rid not in PUBLIC_INTERNOPS_RECORD_IDS:
        return True

    access_ctx = str(meta.get("access_context") or "").lower()
    meta_src_type = str(meta.get("source_type") or "").lower()
    vis = str(meta.get("visibility") or meta.get("access_level") or "").strip().lower()
    if (
        "authenticated internops" in access_ctx
        or meta_src_type == "user_supplied_authenticated_screenshot"
        or (pkey == "internops" and vis in ("private", "authenticated"))
    ):
        return True

    return False
