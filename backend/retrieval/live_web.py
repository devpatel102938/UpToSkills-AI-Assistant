"""
SSRF-Safe Allowlisted Live Official Website Fetcher, Safe HTML Extractor,
and Retrieval Interface (`backend/retrieval/live_web.py`, Stage W1.2a).

Security & Isolation Invariants:
- Disabled by default behind `RAG_ENABLE_LIVE_WEB` (`backend.config.LIVE_WEB_ENABLED`).
- Uses `WebsiteAllowlistPolicy` (HTTPS-only, exact hostname allowlist, port 443, blocked
  private/auth paths, `recruitus.uptoskills.com` kept disabled until route verification).
- Prevents DNS rebinding / TOCTOU by resolving and validating all IPv4/IPv6 addresses inside
  the custom `httpcore` network backend (`PinnedSSRFBackend`) at socket connect time and
  connecting TCP strictly to the validated IP while preserving TLS `server_hostname` checks.
- Disables automatic redirect following and revalidates every manual redirect hop (<= 3).
- Enforces streaming response size limits (<= 1 MB), strict HTML MIME validation, timeouts,
  and deterministic fail-closed detection for Cloudflare blocks, login pages, and empty SPAs.
- Neutralizes prompt injections (`_security.py`) and filters/redacts PII (`knowledge_base.py`).
- Persists valid snapshots strictly in separate `web_cache.db`, never modifying ChromaDB
  collections (`uptoskills_kb_v0_4`, `uptoskills_rag`) or `uptoskills_collection.json`.
"""

from __future__ import annotations

import hashlib
import ipaddress
import logging
import re
import socket
import ssl
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urljoin

import httpcore
import httpx
from bs4 import BeautifulSoup, Tag

from backend import config as _cfg
from backend.ingestion.knowledge_base import find_privacy_violations, redact_privacy
from backend.ingestion.preprocessing import preprocess_text
from backend.retrieval._security import (
    sanitize_untrusted_evidence_for_prompt,
    scan_prompt_injection,
)
from backend.retrieval.models import FreshnessStatus, LiveWebChunkEvidence
from backend.retrieval.web_cache import CachedWebEntry, WebCacheManager
from backend.retrieval.web_sources import (
    LiveWebSecurityError,
    TTLCategory,
    ValidatedWebTarget,
    WebsiteAllowlistPolicy,
    resolve_ttl_seconds,
)

logger = logging.getLogger("rag.retrieval.live_web")

DNSResolverFn = Callable[..., List[Tuple[Any, ...]]]

_ALLOWED_HTML_MIMES = frozenset({"text/html", "application/xhtml+xml"})
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})

_HIGH_SEVERITY_PRIVACY_KINDS = frozenset({
    "jwt / auth token",
    "bearer token",
    "secret / api key",
    "account credential",
    "bank / account data",
    "IFSC code",
    "private account balance",
    "private profile metric",
    "payment card number",
    "intern code",
    "aadhaar-style number",
    "PAN-style id",
})

_WAF_MARKERS = (
    "attention required! | cloudflare",
    "sorry, you have been blocked",
    "cf-browser-verification",
    "just a moment...",
    "checking your browser before accessing",
    "enable javascript and cookies to continue",
    "cf-error-details",
    "access denied | cloudflare",
)

_LOGIN_TITLE_MARKERS = (
    "sign in",
    "log in",
    "login",
    "signin",
    "sso login",
    "authentication required",
)
_LOGIN_BODY_MARKERS = (
    "sign in to continue",
    "log in to continue",
    "please log in to",
    "forgot password",
    "enter your password",
)

_BOILERPLATE_ATTR_RE = re.compile(
    r"\b(?:nav|navbar|sidebar|footer|cookie|consent|breadcrumb|menu-drawer|popup|modal|advertisement|ads)\b",
    re.IGNORECASE,
)


class SSRFProtectionError(LiveWebSecurityError):
    """Raised when DNS resolution yields a non-global/unsafe IP or DNS rebinding occurs."""


class RedirectSecurityError(LiveWebSecurityError):
    """Raised when HTTP redirects exceed max hops or point to a disallowed target."""


class ResponseValidationError(ValueError):
    """Raised when an HTTP response fails status, MIME, size, WAF, login, or SPA checks."""


def validate_ip_address(raw_ip: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """
    Validates that a resolved IPv4/IPv6 address is strictly globally routable.
    Rejects loopback, private, link-local, multicast, reserved, unspecified, and CGNAT ranges.
    """
    clean_ip = (raw_ip or "").split("%", 1)[0].strip()
    try:
        ip_obj = ipaddress.ip_address(clean_ip)
    except ValueError as exc:
        raise SSRFProtectionError(f"Malformed resolved IP address: {raw_ip!r}.") from exc

    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        validate_ip_address(str(ip_obj.ipv4_mapped))

    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    ):
        raise SSRFProtectionError(f"Blocked non-global IP address: {clean_ip}.")

    if isinstance(ip_obj, ipaddress.IPv4Address):
        # Carrier-Grade NAT 100.64.0.0/10 defense-in-depth
        cgnat = ipaddress.ip_network("100.64.0.0/10")
        if ip_obj in cgnat:
            raise SSRFProtectionError(f"Blocked non-public CGNAT IP address: {clean_ip}.")

    return ip_obj


def resolve_and_validate_ips(
    hostname: str,
    port: int = 443,
    *,
    dns_resolver: Optional[DNSResolverFn] = None,
) -> Tuple[str, ...]:
    """
    Resolves all A/AAAA addresses for `hostname` and ensures EVERY returned IP is global.
    Raises `SSRFProtectionError` if DNS fails or any single returned record is unsafe.
    """
    resolver = dns_resolver or socket.getaddrinfo
    try:
        infos = resolver(hostname, port, type=socket.SOCK_STREAM)
    except Exception as exc:
        raise SSRFProtectionError(f"DNS resolution failed for '{hostname}': {exc}") from exc

    if not infos:
        raise SSRFProtectionError(f"DNS resolution returned no addresses for '{hostname}'.")

    validated: List[str] = []
    seen = set()
    for entry in infos:
        sockaddr = entry[4] if len(entry) >= 5 else None
        if not sockaddr:
            continue
        ip_str = str(sockaddr[0])
        ip_obj = validate_ip_address(ip_str)
        norm_ip = str(ip_obj)
        if norm_ip not in seen:
            seen.add(norm_ip)
            validated.append(norm_ip)

    if not validated:
        raise SSRFProtectionError(f"No valid global IP addresses resolved for '{hostname}'.")
    return tuple(validated)


class PinnedSSRFBackend(httpcore._backends.sync.SyncBackend):
    """
    `httpcore` sync network backend preventing DNS rebinding / TOCTOU:
    - Enforces exact hostname allowlist at socket connect time.
    - Resolves & validates IPs inside `connect_tcp()` and connects directly to the
      validated IP literal so the OS performs zero duplicate hostname DNS lookups.
    - Leaves TLS SNI / certificate hostname verification intact via `start_tls(server_hostname=...)`.
    """

    def __init__(
        self,
        *,
        allowed_hosts: Iterable[str],
        dns_resolver: Optional[DNSResolverFn] = None,
    ) -> None:
        self._allowed_hosts = frozenset(h.lower().rstrip(".") for h in allowed_hosts if h)
        self._dns_resolver = dns_resolver or socket.getaddrinfo

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: Optional[float] = None,
        local_address: Optional[str] = None,
        socket_options: Optional[Iterable[Any]] = None,
    ) -> httpcore.NetworkStream:
        clean_host = (host or "").lower().rstrip(".")
        if int(port) != 443:
            raise SSRFProtectionError(f"Refused TCP connection to disallowed port {port}.")
        if clean_host not in self._allowed_hosts:
            raise SSRFProtectionError(
                f"Refused TCP connection to unapproved host {clean_host!r}."
            )

        validated_ips = resolve_and_validate_ips(
            clean_host,
            int(port),
            dns_resolver=self._dns_resolver,
        )
        pinned_ip = validated_ips[0]
        return super().connect_tcp(
            host=pinned_ip,
            port=int(port),
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )


class PinnedHTTPSHttpxTransport(httpx.BaseTransport):
    """`httpx` transport backed by `httpcore.ConnectionPool` + `PinnedSSRFBackend`."""

    def __init__(
        self,
        *,
        allowed_hosts: Iterable[str],
        dns_resolver: Optional[DNSResolverFn] = None,
        verify: bool | ssl.SSLContext = True,
    ) -> None:
        ssl_context = (
            verify
            if isinstance(verify, ssl.SSLContext)
            else httpx.create_ssl_context(verify=verify, trust_env=False)
        )
        self._backend = PinnedSSRFBackend(
            allowed_hosts=allowed_hosts,
            dns_resolver=dns_resolver,
        )
        self._pool = httpcore.ConnectionPool(
            ssl_context=ssl_context,
            max_connections=4,
            max_keepalive_connections=0,
            keepalive_expiry=0.0,
            http1=True,
            http2=False,
            retries=0,
            network_backend=self._backend,
        )

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        core_req = httpcore.Request(
            method=request.method,
            url=httpcore.URL(
                scheme=request.url.raw_scheme,
                host=request.url.raw_host,
                port=request.url.port,
                target=request.url.raw_path,
            ),
            headers=request.headers.raw,
            content=request.stream,
            extensions=request.extensions,
        )
        with httpx._transports.default.map_httpcore_exceptions():
            resp = self._pool.handle_request(core_req)
        return httpx.Response(
            status_code=resp.status,
            headers=resp.headers,
            stream=httpx._transports.default.ResponseStream(resp.stream),
            extensions=resp.extensions,
        )

    def close(self) -> None:
        self._pool.close()


def _detect_blocked_or_unusable_html(html_text: str) -> Optional[str]:
    """
    Detects Cloudflare blocks, login walls, or empty SPA shells before HTML extraction.
    Returns a descriptive rejection reason if unsafe/unusable, else None.
    """
    lower_raw = (html_text or "").lower()
    for marker in _WAF_MARKERS:
        if marker in lower_raw:
            return f"Blocked/challenge page detected ({marker})."

    soup = BeautifulSoup(html_text or "", "lxml")
    title_text = (soup.title.get_text(" ", strip=True) if soup.title else "").strip()
    title_lower = title_text.lower()
    if any(tok in title_lower for tok in _LOGIN_TITLE_MARKERS):
        return f"Authenticated login page rejected (title={title_text!r})."

    has_password_field = soup.find("input", attrs={"type": re.compile(r"^password$", re.I)}) is not None
    spa_root = any(soup.find(id=eid) is not None for eid in ("root", "__next", "app"))

    for tag in soup(["script", "style", "noscript", "template", "svg"]):
        tag.decompose()
    visible_text = " ".join(soup.get_text(" ").split())
    visible_lower = visible_text.lower()

    if any(marker in visible_lower for marker in _WAF_MARKERS):
        return "Cloudflare/WAF challenge text detected in page body."

    if has_password_field and len(visible_text) < 800:
        return "Login form / authenticated prompt detected."
    if any(marker in visible_lower for marker in _LOGIN_BODY_MARKERS) and len(visible_text) < 800:
        return "Authenticated login requirement text detected."

    if spa_root and len(visible_text) < 160:
        return "Empty client-side SPA shell detected with insufficient visible content."
    if len(visible_text) < 120:
        return "Insufficient visible text content extracted from webpage."

    return None


def _extract_published_date(soup: BeautifulSoup, headers: Mapping[str, str]) -> Optional[str]:
    meta_specs = (
        ("property", "article:published_time"),
        ("property", "article:modified_time"),
        ("property", "og:updated_time"),
        ("name", "last-modified"),
        ("name", "pubdate"),
        ("name", "date"),
    )
    for attr_name, attr_val in meta_specs:
        tag = soup.find("meta", attrs={attr_name: re.compile(f"^{re.escape(attr_val)}$", re.I)})
        if tag and tag.get("content"):
            val = str(tag.get("content")).strip()
            if val:
                return val
    time_tag = soup.find("time", attrs={"datetime": True})
    if time_tag and time_tag.get("datetime"):
        val = str(time_tag.get("datetime")).strip()
        if val:
            return val
    lm = headers.get("last-modified")
    return str(lm).strip() if lm and str(lm).strip() else None


def _is_hidden_or_boilerplate(tag: Tag) -> bool:
    if tag.name in ("script", "style", "noscript", "template", "iframe", "svg", "nav", "footer", "aside", "form"):
        return True
    if tag.has_attr("hidden"):
        return True
    aria_hidden = str(tag.get("aria-hidden") or "").strip().lower()
    if aria_hidden == "true":
        return True
    style = str(tag.get("style") or "").replace(" ", "").lower()
    if "display:none" in style or "visibility:hidden" in style:
        return True
    classes = " ".join(tag.get("class") or [])
    el_id = str(tag.get("id") or "")
    combined_attr = f"{classes} {el_id}".strip()
    if combined_attr and tag.name not in ("html", "body", "main", "article") and _BOILERPLATE_ATTR_RE.search(combined_attr):
        return True
    return False


def _sanitize_chunk_security(text: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """
    Runs existing prompt-injection neutralization (`_security.py`) and privacy gating
    (`knowledge_base.py`) before making an extracted web chunk retrieval-eligible.
    Returns `(safe_text, security_meta)` or None if chunk must be discarded.
    """
    raw = preprocess_text(text)
    if len(raw) < 40:
        return None

    injection_signals = scan_prompt_injection(raw)
    cleaned = sanitize_untrusted_evidence_for_prompt(raw) if injection_signals else raw

    privacy_violations = find_privacy_violations(cleaned)
    redaction_count = 0
    if privacy_violations:
        if set(privacy_violations) & _HIGH_SEVERITY_PRIVACY_KINDS:
            logger.warning("Rejected web chunk containing sensitive privacy data: %s", privacy_violations)
            return None
        cleaned, redaction_count = redact_privacy(cleaned)

    cleaned = preprocess_text(cleaned)
    non_marker = cleaned.replace("[BLOCKED_DIRECTIVE_IN_UNTRUSTED_TEXT]", "").strip()
    if len(non_marker) < 30:
        return None

    return cleaned, {
        "injection_detected": bool(injection_signals),
        "injection_signals": list(injection_signals),
        "privacy_violations": list(privacy_violations),
        "privacy_redacted_count": redaction_count,
    }


def extract_html_sections(
    html_text: str,
    *,
    source_url: str,
    headers: Optional[Mapping[str, str]] = None,
    max_chunk_chars: int = 800,
) -> Tuple[str, Optional[str], str, List[Dict[str, Any]]]:
    """
    Extracts structured sections from HTML after stripping scripts, styles, nav, footer,
    and hidden elements, then chunks and runs prompt-injection & privacy filters.
    Returns `(page_title, published_at, full_extracted_text, chunk_dicts)`.
    """
    rejection = _detect_blocked_or_unusable_html(html_text)
    if rejection is not None:
        raise ResponseValidationError(rejection)

    hdrs = {k.lower(): v for k, v in (headers or {}).items()}
    soup = BeautifulSoup(html_text, "lxml")
    page_title = (soup.title.get_text(" ", strip=True) if soup.title else "").strip()
    published_at = _extract_published_date(soup, hdrs)

    for candidate in list(soup.find_all(True)):
        if isinstance(candidate, Tag) and candidate.parent is not None and _is_hidden_or_boilerplate(candidate):
            candidate.decompose()

    root = soup.find("main") or soup.find("article") or soup.body or soup
    sections: List[Tuple[str, List[str]]] = []
    current_heading = page_title or "Overview"
    current_lines: List[str] = []
    seen_lines = set()

    def _flush_section() -> None:
        nonlocal current_lines
        if current_lines:
            sections.append((current_heading, current_lines))
            current_lines = []

    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "th", "dt", "dd"]):
        # Skip nested items handled by parent/paragraph deduplication nicely
        txt = " ".join(el.get_text(" ", strip=True).split())
        if not txt or len(txt) < 3:
            continue
        if el.name in ("h1", "h2", "h3", "h4"):
            _flush_section()
            current_heading = txt
            if not page_title and el.name == "h1":
                page_title = txt
            continue
        if el.name == "li":
            line = f"- {txt}"
        else:
            line = txt
        if line in seen_lines:
            continue
        seen_lines.add(line)
        current_lines.append(line)

    _flush_section()

    # Fallback: if structured tags produced too little text, inspect root visible blocks
    if not sections:
        fallback_txt = preprocess_text(root.get_text("\n"))
        if len(fallback_txt) >= 120:
            sections.append((page_title or "Page Content", [fallback_txt]))

    raw_chunks: List[Dict[str, Any]] = []
    chunk_limit = max(250, int(max_chunk_chars))
    for sec_title, lines in sections:
        buf: List[str] = []
        buf_len = 0
        for line in lines:
            add_len = len(line) + 1
            if buf and buf_len + add_len > chunk_limit:
                body = "\n".join(buf)
                sec_res = _sanitize_chunk_security(f"{sec_title}\n{body}")
                if sec_res is not None:
                    safe_text, sec_meta = sec_res
                    raw_chunks.append({"section": sec_title, "content": safe_text, "security": sec_meta})
                buf = [line]
                buf_len = len(line)
            else:
                buf.append(line)
                buf_len += add_len
        if buf:
            body = "\n".join(buf)
            sec_res = _sanitize_chunk_security(f"{sec_title}\n{body}")
            if sec_res is not None:
                safe_text, sec_meta = sec_res
                raw_chunks.append({"section": sec_title, "content": safe_text, "security": sec_meta})

    if not raw_chunks:
        raise ResponseValidationError("No safe, valid content sections remained after HTML extraction and filtering.")

    full_text = "\n\n".join(c["content"] for c in raw_chunks)
    return page_title, published_at, full_text, raw_chunks


@dataclass(frozen=True)
class LiveWebFetchResult:
    """Outcome of a single live website retrieval call."""

    url: str
    canonical_url: str = ""
    success: bool = False
    disabled: bool = False
    freshness_status: Optional[FreshnessStatus] = None
    cache_hit: bool = False
    chunks: List[LiveWebChunkEvidence] = field(default_factory=list)
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    redirect_chain: Tuple[str, ...] = ()


class AllowlistedWebFetcher:
    """
    SSRF-safe HTTP fetcher enforcing exact allowlists, DNS-pinned IP validation,
    manual redirect verification, streaming size bounds, and HTML validation.
    """

    def __init__(
        self,
        *,
        policy: Optional[WebsiteAllowlistPolicy] = None,
        timeout_seconds: Optional[float] = None,
        max_response_bytes: Optional[int] = None,
        max_redirects: Optional[int] = None,
        transport: Optional[httpx.BaseTransport] = None,
        dns_resolver: Optional[DNSResolverFn] = None,
        user_agent: str = "UpToSkills-Assistant-WebRetriever/1.0 (+https://uptoskills.com/)",
    ) -> None:
        self.policy = policy or WebsiteAllowlistPolicy()
        self.timeout_seconds = float(
            _cfg.LIVE_WEB_REQUEST_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
        )
        self.max_response_bytes = int(
            _cfg.LIVE_WEB_MAX_RESPONSE_BYTES if max_response_bytes is None else max_response_bytes
        )
        self.max_redirects = int(
            _cfg.LIVE_WEB_MAX_REDIRECTS if max_redirects is None else max_redirects
        )
        self._dns_resolver = dns_resolver or socket.getaddrinfo
        self._custom_transport = transport
        self.user_agent = user_agent

    def _build_client(self) -> httpx.Client:
        transport = self._custom_transport or PinnedHTTPSHttpxTransport(
            allowed_hosts=self.policy.approved_hosts,
            dns_resolver=self._dns_resolver,
            verify=True,
        )
        return httpx.Client(
            transport=transport,
            follow_redirects=False,
            timeout=httpx.Timeout(self.timeout_seconds),
            trust_env=False,
            headers={
                "User-Agent": self.user_agent,
                "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.1",
            },
        )

    def fetch(
        self,
        raw_url: str,
        *,
        explicit_latest: bool = False,
        etag: Optional[str] = None,
        last_modified: Optional[str] = None,
    ) -> Tuple[ValidatedWebTarget, int, str, Dict[str, str], Tuple[str, ...]]:
        """
        Fetches a validated HTML URL across at most `max_redirects` verified hops.
        Returns `(final_target, status_code, html_text, lower_headers, redirect_chain)`.
        Status 304 returns empty `html_text`.
        """
        current_url = raw_url
        redirect_chain: List[str] = []
        hops = 0

        with self._build_client() as client:
            while True:
                target = self.policy.validate_url(current_url, explicit_latest=explicit_latest)
                # Explicit pre-flight DNS+SSRF check even when using mocked transports
                resolve_and_validate_ips(
                    target.hostname,
                    target.port,
                    dns_resolver=self._dns_resolver,
                )

                req_headers: Dict[str, str] = {}
                if hops == 0:
                    if etag:
                        req_headers["If-None-Match"] = etag
                    if last_modified:
                        req_headers["If-Modified-Since"] = last_modified

                with client.stream("GET", target.canonical_url, headers=req_headers) as resp:
                    status = int(resp.status_code)
                    resp_headers = {k.lower(): v for k, v in resp.headers.items()}

                    if status in _REDIRECT_STATUSES:
                        location = resp_headers.get("location")
                        if not location:
                            raise RedirectSecurityError(
                                f"Redirect HTTP {status} returned without Location header."
                            )
                        hops += 1
                        if hops > self.max_redirects:
                            raise RedirectSecurityError(
                                f"Exceeded maximum redirect limit ({self.max_redirects})."
                            )
                        next_url = urljoin(target.canonical_url, location.strip())
                        redirect_chain.append(target.canonical_url)
                        # Revalidate destination URL immediately on redirect before looping
                        self.policy.validate_url(next_url, explicit_latest=explicit_latest)
                        current_url = next_url
                        continue

                    if status == 304:
                        return target, 304, "", resp_headers, tuple(redirect_chain)

                    if status in (401, 403):
                        raise ResponseValidationError(
                            f"Access denied or WAF-blocked HTTP {status} from '{target.hostname}'."
                        )
                    if status == 429 or status >= 500 or status != 200:
                        raise ResponseValidationError(
                            f"Unexpected HTTP status {status} from '{target.canonical_url}'."
                        )

                    raw_ctype = resp_headers.get("content-type", "")
                    base_mime = raw_ctype.split(";", 1)[0].strip().lower()
                    if base_mime not in _ALLOWED_HTML_MIMES:
                        raise ResponseValidationError(
                            f"Disallowed content-type {raw_ctype!r}; expected HTML."
                        )

                    declared_len = resp_headers.get("content-length")
                    if declared_len and declared_len.strip().isdigit():
                        if int(declared_len.strip()) > self.max_response_bytes:
                            raise ResponseValidationError(
                                f"Declared Content-Length exceeds limit ({self.max_response_bytes} bytes)."
                            )

                    buf = bytearray()
                    for chunk in resp.iter_bytes(chunk_size=16384):
                        buf.extend(chunk)
                        if len(buf) > self.max_response_bytes:
                            raise ResponseValidationError(
                                f"Streamed response exceeded {self.max_response_bytes} byte limit."
                            )

                    charset = resp.encoding or "utf-8"
                    try:
                        html_text = bytes(buf).decode(charset, errors="strict")
                    except UnicodeDecodeError:
                        html_text = bytes(buf).decode("utf-8", errors="replace")

                    return target, status, html_text, resp_headers, tuple(redirect_chain)


def _build_evidence_chunks(
    *,
    canonical_url: str,
    hostname: str,
    page_title: str,
    published_at: Optional[str],
    retrieved_at: str,
    freshness_status: FreshnessStatus,
    cache_hit: bool,
    chunks_data: Sequence[Dict[str, Any]],
    extra_meta: Optional[Dict[str, Any]] = None,
) -> List[LiveWebChunkEvidence]:
    url_hash = hashlib.sha256(canonical_url.encode("utf-8")).hexdigest()[:12]
    evidence: List[LiveWebChunkEvidence] = []
    for idx, ch in enumerate(chunks_data, start=1):
        content = str(ch.get("content") or "").strip()
        if not content:
            continue
        sec_title = str(ch.get("section") or page_title or "")
        sec_meta = dict(ch.get("security") or {})
        ch_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        evidence.append(
            LiveWebChunkEvidence(
                chunk_id=f"WEB-{url_hash}-{idx}",
                content=content,
                source_type="official_website",
                source_url=canonical_url,
                source_title=page_title,
                hostname=hostname,
                published_at=published_at,
                retrieved_at=retrieved_at,
                freshness_status=freshness_status,
                cache_hit=cache_hit,
                content_hash=ch_hash,
                retrieval_metadata={
                    **sec_meta,
                    **(extra_meta or {}),
                },
                section=sec_title,
                chunk_index=idx - 1,
                rank=idx,
            )
        )
    return evidence


class LiveWebsiteRetriever:
    """
    Coordinates policy validation, isolated SQLite TTL caching (`web_cache.db`),
    conditional ETag/Last-Modified refresh, SSRF-safe live fetching, HTML extraction,
    and stale cache fallback cleanly without touching ChromaDB KB collections.
    """

    def __init__(
        self,
        *,
        enabled: Optional[bool] = None,
        policy: Optional[WebsiteAllowlistPolicy] = None,
        cache: Optional[WebCacheManager] = None,
        fetcher: Optional[AllowlistedWebFetcher] = None,
    ) -> None:
        self.enabled = bool(_cfg.LIVE_WEB_ENABLED if enabled is None else enabled)
        self.policy = policy or WebsiteAllowlistPolicy()
        self.cache = cache or WebCacheManager()
        self.fetcher = fetcher or AllowlistedWebFetcher(policy=self.policy)

    def retrieve_url(
        self,
        raw_url: str,
        *,
        explicit_latest: bool = False,
        now: Optional[datetime] = None,
    ) -> LiveWebFetchResult:
        """
        Retrieves clean, security-filtered chunks from an approved public official URL.
        Fails closed when disabled, disallowed, SSRF-blocked, WAF-challenged, or invalid.
        """
        if not self.enabled:
            return LiveWebFetchResult(
                url=raw_url,
                success=False,
                disabled=True,
                error_code="LIVE_WEB_DISABLED",
                error_message="Live official website retrieval is disabled by configuration (RAG_ENABLE_LIVE_WEB=false).",
            )

        try:
            target = self.policy.validate_url(raw_url, explicit_latest=explicit_latest)
        except LiveWebSecurityError as sec_exc:
            return LiveWebFetchResult(
                url=raw_url,
                success=False,
                error_code=type(sec_exc).__name__.upper(),
                error_message=str(sec_exc),
            )

        ref_now = now if now is not None else datetime.now(timezone.utc)
        ttl_override = (
            resolve_ttl_seconds("latest") if explicit_latest else None
        )
        lookup = self.cache.get(
            target.canonical_url,
            now=ref_now,
            ttl_override_seconds=ttl_override,
        )
        if lookup is not None and not lookup.is_expired:
            entry = lookup.entry
            chunks = _build_evidence_chunks(
                canonical_url=entry.canonical_url,
                hostname=entry.hostname,
                page_title=entry.page_title,
                published_at=entry.published_at,
                retrieved_at=entry.fetched_at,
                freshness_status="cached_fresh",
                cache_hit=True,
                chunks_data=entry.chunks,
                extra_meta={"ttl_category": entry.ttl_category},
            )
            return LiveWebFetchResult(
                url=raw_url,
                canonical_url=target.canonical_url,
                success=bool(chunks),
                freshness_status="cached_fresh",
                cache_hit=True,
                chunks=chunks,
            )

        stale_entry: Optional[CachedWebEntry] = lookup.entry if lookup is not None else None
        try:
            final_target, status, html_text, headers, redirect_chain = self.fetcher.fetch(
                target.canonical_url,
                explicit_latest=explicit_latest,
                etag=stale_entry.etag if stale_entry else None,
                last_modified=stale_entry.last_modified if stale_entry else None,
            )

            if status == 304 and stale_entry is not None:
                refreshed = self.cache.refresh_from_not_modified(
                    target.canonical_url,
                    ttl_category=target.ttl_category,
                    etag=headers.get("etag"),
                    last_modified=headers.get("last-modified"),
                    now=ref_now,
                )
                if refreshed is not None:
                    chunks = _build_evidence_chunks(
                        canonical_url=refreshed.canonical_url,
                        hostname=refreshed.hostname,
                        page_title=refreshed.page_title,
                        published_at=refreshed.published_at,
                        retrieved_at=refreshed.fetched_at,
                        freshness_status="cached_fresh",
                        cache_hit=True,
                        chunks_data=refreshed.chunks,
                        extra_meta={"conditional_refresh_304": True, "ttl_category": refreshed.ttl_category},
                    )
                    return LiveWebFetchResult(
                        url=raw_url,
                        canonical_url=refreshed.canonical_url,
                        success=bool(chunks),
                        freshness_status="cached_fresh",
                        cache_hit=True,
                        chunks=chunks,
                        redirect_chain=redirect_chain,
                    )

            page_title, published_at, full_text, raw_chunks = extract_html_sections(
                html_text,
                source_url=final_target.canonical_url,
                headers=headers,
            )
            content_sha256 = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
            stored = self.cache.put_validated(
                canonical_url=final_target.canonical_url,
                hostname=final_target.hostname,
                page_title=page_title,
                extracted_text=full_text,
                chunks=raw_chunks,
                content_sha256=content_sha256,
                published_at=published_at,
                etag=headers.get("etag"),
                last_modified=headers.get("last-modified"),
                http_status=status,
                ttl_category=final_target.ttl_category,
                now=ref_now,
                source_metadata={"redirect_chain": list(redirect_chain)},
            )
            chunks = _build_evidence_chunks(
                canonical_url=stored.canonical_url,
                hostname=stored.hostname,
                page_title=stored.page_title,
                published_at=stored.published_at,
                retrieved_at=stored.fetched_at,
                freshness_status="live",
                cache_hit=False,
                chunks_data=stored.chunks,
                extra_meta={"ttl_category": stored.ttl_category},
            )
            return LiveWebFetchResult(
                url=raw_url,
                canonical_url=stored.canonical_url,
                success=bool(chunks),
                freshness_status="live",
                cache_hit=False,
                chunks=chunks,
                redirect_chain=redirect_chain,
            )

        except LiveWebSecurityError as sec_exc:
            # Security/SSRF/redirect violations fail closed — never degrade to cached fallback
            return LiveWebFetchResult(
                url=raw_url,
                canonical_url=target.canonical_url,
                success=False,
                error_code=type(sec_exc).__name__.upper(),
                error_message=str(sec_exc),
            )
        except (ResponseValidationError, httpx.HTTPError, OSError) as exc:
            if stale_entry is not None:
                # Preserve exact original fetched_at timestamp and explicitly mark stale
                chunks = _build_evidence_chunks(
                    canonical_url=stale_entry.canonical_url,
                    hostname=stale_entry.hostname,
                    page_title=stale_entry.page_title,
                    published_at=stale_entry.published_at,
                    retrieved_at=stale_entry.fetched_at,
                    freshness_status="stale",
                    cache_hit=True,
                    chunks_data=stale_entry.chunks,
                    extra_meta={"stale_fallback_reason": f"{type(exc).__name__}: {exc}"},
                )
                return LiveWebFetchResult(
                    url=raw_url,
                    canonical_url=stale_entry.canonical_url,
                    success=bool(chunks),
                    freshness_status="stale",
                    cache_hit=True,
                    chunks=chunks,
                    error_code="STALE_CACHE_FALLBACK",
                    error_message=str(exc),
                )
            return LiveWebFetchResult(
                url=raw_url,
                canonical_url=target.canonical_url,
                success=False,
                error_code=type(exc).__name__.upper(),
                error_message=str(exc),
            )
