"""
Normalized exception hierarchy for the Phase 9 Multi-Provider LLM Router.

All error messages are sanitized before storage or logging so API keys,
bearer tokens, or secret headers are never leaked.
"""

from __future__ import annotations

import re
from typing import Iterable, Optional

_SECRET_PATTERNS = (
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]{6,}", re.IGNORECASE),
    re.compile(r"((?:x-api-key|api[_-]?key|authorization)\s*[:=]\s*['\"]?)[A-Za-z0-9._\-+/=]{6,}", re.IGNORECASE),
    re.compile(r"([?&](?:key|api_key|token|access_token)=)[^&\s'\"]+", re.IGNORECASE),
    re.compile(r"\b(?:sk|sk-proj|sk-ant|gsk|xai|hf|r8)_[A-Za-z0-9_\-]{8,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{16,}\b"),
)


def sanitize_error_text(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Redacts token-like substrings and known secret values from strings before logging."""
    cleaned = str(text or "")
    for secret in extra_secrets:
        if secret and len(secret) >= 4 and secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub(
            lambda m: f"{m.group(1)}[REDACTED]" if m.lastindex else "[REDACTED]",
            cleaned,
        )
    return cleaned


class LLMRouterError(RuntimeError):
    """Base error raised by the multi-provider LLM routing layer."""

    default_code: str = "LLM_ERROR"
    category: str = "router_error"
    retryable: bool = False
    fallback_eligible: bool = False

    def __init__(
        self,
        message: str,
        *,
        code: Optional[str] = None,
        category: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        slot: Optional[int] = None,
        status_code: Optional[int] = None,
        retryable: Optional[bool] = None,
        fallback_eligible: Optional[bool] = None,
    ) -> None:
        clean_msg = sanitize_error_text(message)
        super().__init__(clean_msg)
        self.message = clean_msg
        self.code = code or self.default_code
        if category is not None:
            self.category = category
        self.provider = provider
        self.model = model
        self.slot = slot
        self.status_code = status_code
        if retryable is not None:
            self.retryable = retryable
        if fallback_eligible is not None:
            self.fallback_eligible = fallback_eligible


class LLMValidationError(LLMRouterError):
    """
    Invalid application/caller input (empty messages, illegal temperature, etc.).
    Never triggers silent model switching or retries.
    """

    default_code = "INVALID_REQUEST"
    category = "validation_error"
    retryable = False
    fallback_eligible = False

    def __init__(self, message: str, *, code: str = "INVALID_REQUEST") -> None:
        super().__init__(message, code=code, retryable=False, fallback_eligible=False)


class LLMConfigurationError(LLMRouterError):
    """
    Missing provider/model/API key/SDK or unsupported capability on a slot.
    Slot is not retried; router moves to the next configured slot when fallback is active.
    """

    default_code = "CONFIGURATION_ERROR"
    category = "configuration_error"
    retryable = False
    fallback_eligible = True


class LLMAuthError(LLMRouterError):
    """
    Authentication / authorization failure from a provider (401/403, invalid key).
    Distinctly classified; not retried blindly on the same failing credential.
    """

    default_code = "INVALID_CREDENTIALS"
    category = "authentication_error"
    retryable = False
    fallback_eligible = True


class LLMRateLimitError(LLMRouterError):
    """HTTP 429, rate limit, or capacity exceeded on a provider slot."""

    default_code = "RATE_LIMITED"
    category = "rate_limit_error"
    retryable = True
    fallback_eligible = True


class LLMQuotaExhaustedError(LLMRateLimitError):
    """Billing/quota exhaustion; triggers immediate fallback + cooldown without repeated retry spam."""

    default_code = "QUOTA_EXHAUSTED"
    category = "quota_exhausted"
    retryable = False
    fallback_eligible = True


class LLMTransientError(LLMRouterError):
    """Temporary 5xx response, timeout, network error, or provider unavailability."""

    default_code = "TRANSIENT_ERROR"
    category = "transient_error"
    retryable = True
    fallback_eligible = True


class LLMMalformedResponseError(LLMRouterError):
    """Provider returned empty or malformed/non-JSON response payload."""

    default_code = "MALFORMED_RESPONSE"

    category = "malformed_response"
    retryable = True
    fallback_eligible = True


class LLMAllProvidersFailedError(LLMRouterError):
    """Raised when no configured provider slot succeeded across the fallback chain."""

    category = "all_providers_failed"
    retryable = False
    fallback_eligible = False

    def __init__(self, message: str, *, routing_metadata: Optional[object] = None) -> None:
        super().__init__(message, code="ALL_PROVIDERS_FAILED")
        self.routing_metadata = routing_metadata
