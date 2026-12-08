"""
Approved Official Website Policy, Hostname Allowlisting, and Canonical URL Routing
for W1.2a Live Website Retrieval.

Security Invariants:
- Strict exact-hostname allowlist (zero suffix wildcards; unknown subdomains rejected).
- HTTPS-only with unexpected port rejection and IP-literal rejection.
- Explicit pending-verification tracking (e.g. `recruitus.uptoskills.com` remains disabled
  until public routes are confirmed).
- Authenticated dashboards, user portals, and private paths are blocked regardless of host.
"""

from __future__ import annotations

import ipaddress
import posixpath
import re
from dataclasses import dataclass
from typing import Dict, Iterable, Literal, Optional, Tuple
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

from backend import config as _cfg

HostStatus = Literal["approved", "pending_verification", "blocked"]
TTLCategory = Literal["static", "events", "latest"]

_DEFAULT_BLOCKED_PATH_PREFIXES: Tuple[str, ...] = (
    "/student-dashboard",
    "/dashboard",
    "/attendance",
    "/ratings",
    "/requests",
    "/notice-board",
    "/certificates",
    "/my-certificates",
    "/notifications",
    "/profile",
    "/sessions",
    "/meetings",
    "/completion-form",
    "/completion-feedback",
    "/social",
    "/tasks",
    "/notices",
    "/internops",
    "/admin",
    "/auth",
    "/login",
    "/signin",
    "/signup",
    "/register",
    "/oauth",
    "/callback",
    "/account",
    "/settings",
    "/wallet",
    "/billing",
    "/checkout",
    "/payment",
    "/api/private",
    "/internal",
)

_SENSITIVE_QUERY_KEYS = frozenset({
    "token",
    "access_token",
    "refresh_token",
    "auth",
    "session",
    "session_id",
    "sid",
    "jwt",
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "otp",
    "code",
})

_TRACKING_QUERY_PREFIXES = ("utm_",)
_TRACKING_QUERY_KEYS = frozenset({"fbclid", "gclid", "mc_cid", "mc_eid"})

_EVENT_PATH_PREFIXES: Tuple[str, ...] = (
    "/events",
    "/startupthon",
    "/hackathons",
    "/leagues",
    "/arena",
    "/blog-shorts",
    "/shorts",
)

_HOSTNAME_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_CONTROL_OR_WS_RE = re.compile(r"[\s\x00-\x1f\x7f]")


class LiveWebSecurityError(ValueError):
    """Base security validation failure for live official website URLs/fetches."""


class InvalidURLError(LiveWebSecurityError):
    """Raised when a URL fails HTTPS, port, format, or syntax checks."""


class UnapprovedHostError(LiveWebSecurityError):
    """Raised when a URL hostname is missing from the exact approved host allowlist."""


class PendingHostError(UnapprovedHostError):
    """Raised when a candidate hostname is still pending route verification (e.g. recruitus)."""


class BlockedPathError(LiveWebSecurityError):
    """Raised when a URL targets an authenticated, private, or unverified path."""


@dataclass(frozen=True)
class HostRule:
    """Explicit security policy for a single candidate hostname."""

    hostname: str
    status: HostStatus
    allow_all_public_paths: bool = False
    allowed_public_paths: Tuple[str, ...] = ("/",)
    blocked_path_prefixes: Tuple[str, ...] = _DEFAULT_BLOCKED_PATH_PREFIXES


@dataclass(frozen=True)
class ValidatedWebTarget:
    """Validated and canonicalized HTTPS target ready for SSRF-safe fetching."""

    original_url: str
    canonical_url: str
    hostname: str
    port: int
    path: str
    ttl_category: TTLCategory


def _is_ip_literal(host: str) -> bool:
    clean = (host or "").strip().strip("[]")
    if not clean:
        return False
    try:
        ipaddress.ip_address(clean)
        return True
    except ValueError:
        return False


def _is_valid_dns_hostname(host: str) -> bool:
    if not host or len(host) > 253 or _is_ip_literal(host):
        return False
    labels = host.split(".")
    if len(labels) < 2:
        return False
    return all(bool(_HOSTNAME_LABEL_RE.match(lbl)) for lbl in labels)


def _normalize_url_path(raw_path: str) -> str:
    decoded = unquote(raw_path or "/")
    if "\\" in decoded or "\x00" in decoded:
        raise BlockedPathError("Path contains disallowed backslash or null byte sequence.")
    segments = [seg for seg in decoded.split("/") if seg not in ("", ".")]
    if any(seg == ".." for seg in segments):
        raise BlockedPathError("Path traversal segments ('..') are not allowed.")
    norm = posixpath.normpath("/" + "/".join(segments))
    if not norm.startswith("/"):
        norm = "/" + norm
    return "/" if norm == "/." else norm


def _matches_path_prefix(norm_path: str, prefix: str) -> bool:
    clean_prefix = prefix.rstrip("/") or "/"
    if clean_prefix == "/":
        return True
    return norm_path == clean_prefix or norm_path.startswith(clean_prefix + "/")


def classify_ttl_category(path: str, *, explicit_latest: bool = False) -> TTLCategory:
    """Maps a normalized URL path (and recency override) to a cache TTL tier."""
    if explicit_latest:
        return "latest"
    lowered = (path or "/").lower()
    if any(_matches_path_prefix(lowered, p) for p in _EVENT_PATH_PREFIXES):
        return "events"
    return "static"


class WebsiteAllowlistPolicy:
    """
    Fail-closed URL policy enforcing exact approved hostnames, HTTPS, default port 443,
    and separation from authenticated dashboard/private routes.
    """

    def __init__(self, rules: Optional[Iterable[HostRule]] = None) -> None:
        if rules is None:
            default_rules = self._default_rules_from_config()
        else:
            default_rules = list(rules)
        self._rules: Dict[str, HostRule] = {
            r.hostname.lower().rstrip("."): r for r in default_rules
        }

    @staticmethod
    def _default_rules_from_config() -> Tuple[HostRule, ...]:
        approved = {h.lower().rstrip(".") for h in _cfg.LIVE_WEB_APPROVED_HOSTS}
        pending = {h.lower().rstrip(".") for h in _cfg.LIVE_WEB_PENDING_HOSTS}

        built: Dict[str, HostRule] = {}
        for host in approved:
            if host == "internops.uptoskills.com":
                # Verified public entry only; block authenticated workspace paths strictly.
                built[host] = HostRule(
                    hostname=host,
                    status="approved",
                    allow_all_public_paths=False,
                    allowed_public_paths=("/",),
                )
            else:
                built[host] = HostRule(
                    hostname=host,
                    status="approved",
                    allow_all_public_paths=True,
                )

        for host in pending:
            if host not in built:
                built[host] = HostRule(
                    hostname=host,
                    status="pending_verification",
                    allow_all_public_paths=False,
                    allowed_public_paths=("/",),
                )
        return tuple(built.values())

    @property
    def approved_hosts(self) -> Tuple[str, ...]:
        return tuple(
            sorted(h for h, r in self._rules.items() if r.status == "approved")
        )

    @property
    def pending_hosts(self) -> Tuple[str, ...]:
        return tuple(
            sorted(h for h, r in self._rules.items() if r.status == "pending_verification")
        )

    def get_rule(self, hostname: str) -> Optional[HostRule]:
        return self._rules.get((hostname or "").lower().rstrip("."))

    def validate_url(
        self,
        raw_url: str,
        *,
        explicit_latest: bool = False,
    ) -> ValidatedWebTarget:
        """
        Validates URL scheme, port, exact hostname, and public path constraints.
        Raises a subclass of `LiveWebSecurityError` if disallowed.
        """
        if not isinstance(raw_url, str) or not raw_url.strip():
            raise InvalidURLError("URL must be a non-empty string.")
        candidate = raw_url.strip()
        if len(candidate) > 2048 or _CONTROL_OR_WS_RE.search(candidate):
            raise InvalidURLError("URL exceeds size bound or contains control/whitespace characters.")

        try:
            parsed = urlsplit(candidate)
        except ValueError as exc:
            raise InvalidURLError(f"Malformed URL: {exc}") from exc

        if parsed.scheme.lower() != "https":
            raise InvalidURLError(f"Only HTTPS URLs are permitted, got scheme {parsed.scheme!r}.")

        if parsed.username is not None or parsed.password is not None:
            raise InvalidURLError("Embedded URL credentials are not permitted.")

        if not parsed.netloc:
            raise InvalidURLError("URL is missing network location / hostname.")

        # Explicitly reject unexpected ports (including explicit non-443 or invalid syntax).
        netloc = parsed.netloc
        if "]" in netloc:
            host_part, _, rest = netloc.rpartition("]")
            if ":" in rest:
                port_str = rest.lstrip(":")
                if not port_str.isdigit() or int(port_str) != 443:
                    raise InvalidURLError("Unexpected or invalid port in URL.")
            raw_host = (host_part + "]").strip()
        elif ":" in netloc:
            _, _, port_str = netloc.rpartition(":")
            if not port_str.isdigit() or int(port_str) != 443:
                raise InvalidURLError(f"Unexpected port {port_str!r}; only default HTTPS (443) is allowed.")
            raw_host = (parsed.hostname or "").strip()
        else:
            raw_host = (parsed.hostname or "").strip()

        hostname = raw_host.lower().rstrip(".")
        if _is_ip_literal(hostname):
            raise UnapprovedHostError(f"Direct IP literal hostnames are forbidden: {hostname!r}.")
        if not _is_valid_dns_hostname(hostname):
            raise InvalidURLError(f"Invalid DNS hostname: {hostname!r}.")

        rule = self._rules.get(hostname)
        if rule is None:
            raise UnapprovedHostError(
                f"Hostname '{hostname}' is not in the approved official UpToSkills allowlist."
            )
        if rule.status == "pending_verification":
            raise PendingHostError(
                f"Hostname '{hostname}' is pending public-route verification and currently disabled."
            )
        if rule.status != "approved":
            raise UnapprovedHostError(f"Hostname '{hostname}' is blocked by source policy.")

        norm_path = _normalize_url_path(parsed.path)
        lowered_path = norm_path.lower()

        for blocked in rule.blocked_path_prefixes:
            if _matches_path_prefix(lowered_path, blocked.lower()):
                raise BlockedPathError(
                    f"Path '{norm_path}' is blocked to protect authenticated/private endpoints."
                )

        if not rule.allow_all_public_paths:
            allowed_norm = {(_normalize_url_path(p)).lower() for p in rule.allowed_public_paths}
            if lowered_path not in allowed_norm:
                raise BlockedPathError(
                    f"Path '{norm_path}' on '{hostname}' is outside verified public routes."
                )

        kept_params = []
        for k, v in parse_qsl(parsed.query, keep_blank_values=False):
            k_low = k.lower().strip()
            if k_low in _SENSITIVE_QUERY_KEYS or any(
                k_low.startswith(pref) for pref in _TRACKING_QUERY_PREFIXES
            ) or k_low in _TRACKING_QUERY_KEYS:
                continue
            kept_params.append((k, v))
        kept_params.sort(key=lambda item: (item[0], item[1]))
        canonical_query = urlencode(kept_params, doseq=True)
        canonical_url = urlunsplit(("https", hostname, norm_path, canonical_query, ""))

        return ValidatedWebTarget(
            original_url=candidate,
            canonical_url=canonical_url,
            hostname=hostname,
            port=443,
            path=norm_path,
            ttl_category=classify_ttl_category(norm_path, explicit_latest=explicit_latest),
        )


def resolve_ttl_seconds(
    ttl_category: TTLCategory,
    *,
    static_ttl: Optional[int] = None,
    events_ttl: Optional[int] = None,
    latest_ttl: Optional[int] = None,
) -> int:
    """Returns bounded TTL duration in seconds from centralized configuration."""
    if ttl_category == "latest":
        return max(60, int(_cfg.LIVE_WEB_TTL_LATEST_SECONDS if latest_ttl is None else latest_ttl))
    if ttl_category == "events":
        return max(60, int(_cfg.LIVE_WEB_TTL_EVENTS_SECONDS if events_ttl is None else events_ttl))
    return max(60, int(_cfg.LIVE_WEB_TTL_STATIC_SECONDS if static_ttl is None else static_ttl))


def validate_official_url(
    raw_url: str,
    *,
    policy: Optional[WebsiteAllowlistPolicy] = None,
    explicit_latest: bool = False,
) -> ValidatedWebTarget:
    """Convenience entry point validating a URL against the default official allowlist."""
    active_policy = policy or WebsiteAllowlistPolicy()
    return active_policy.validate_url(raw_url, explicit_latest=explicit_latest)
