"""
Provider abstraction base class, HTTP/SDK exception classifier, and extensible
registry mapping normalized provider names to concrete adapter classes.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Dict, Optional, Sequence, Type

import httpx

from backend.llm.exceptions import (
    LLMAuthError,
    LLMConfigurationError,
    LLMMalformedResponseError,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
    LLMRouterError,
    LLMTransientError,
)
from backend.llm.models import LLMGenerationRequest, LLMProviderResponse, LLMProviderSlotConfig
from backend.llm.response_parser import sanitize_error_text


class BaseLLMProviderAdapter(ABC):
    """Unified internal interface implemented by every model/provider adapter."""

    def __init__(self, slot_config: LLMProviderSlotConfig) -> None:
        self.slot_config = slot_config

    @property
    def provider_name(self) -> str:
        return self.slot_config.provider

    @property
    def model_name(self) -> str:
        return self.slot_config.model

    @property
    def supports_json_mode(self) -> bool:
        return self.slot_config.supports_json_mode

    @abstractmethod
    def generate(self, request: LLMGenerationRequest) -> LLMProviderResponse:
        """Executes a single model invocation with configured timeout & options."""


def classify_provider_exception(
    exc: Exception,
    *,
    provider: str,
    model: str,
    slot: int,
    extra_secrets: Sequence[str] = (),
) -> LLMRouterError:
    """
    Normalizes SDK/HTTP/network failures into typed Phase 9 router exceptions
    while stripping any sensitive credentials or headers from messages.
    """
    if isinstance(exc, LLMRouterError):
        exc.message = sanitize_error_text(exc.message, extra_secrets)
        exc.provider = exc.provider or provider
        exc.model = exc.model or model
        exc.slot = exc.slot or slot
        return exc

    status_code: Optional[int] = getattr(exc, "status_code", None)
    response_obj = getattr(exc, "response", None)
    body_snippet = ""
    if response_obj is not None:
        if status_code is None:
            status_code = getattr(response_obj, "status_code", None)
        raw_body = getattr(response_obj, "text", None)
        if isinstance(raw_body, str) and raw_body.strip():
            body_snippet = f" {raw_body[:600]}"

    raw_msg = sanitize_error_text(f"{exc or type(exc).__name__}{body_snippet}".strip(), extra_secrets)
    lowered = raw_msg.lower()
    exc_type_name = type(exc).__name__.lower()

    if (
        isinstance(exc, (httpx.TimeoutException, TimeoutError))
        or status_code == 408
        or "timeout" in exc_type_name
        or "timed out" in lowered
    ):
        return LLMTransientError(
            f"Provider request timed out: {raw_msg}",
            code="TIMEOUT",
            provider=provider,
            model=model,
            slot=slot,
            status_code=status_code,
        )

    if (
        isinstance(exc, (httpx.NetworkError, httpx.ConnectError, ConnectionError))
        or "connectionerror" in exc_type_name
    ):
        return LLMTransientError(
            f"Temporary network failure communicating with provider: {raw_msg}",
            code="NETWORK_ERROR",
            provider=provider,
            model=model,
            slot=slot,
        )

    if status_code in (401, 403) or any(
        tok in lowered for tok in ("invalid api key", "incorrect api key", "unauthorized", "authentication", "permission denied", "invalid x-api-key")
    ):
        return LLMAuthError(
            f"Provider rejected credentials: {raw_msg}",
            code="INVALID_CREDENTIALS",
            provider=provider,
            model=model,
            slot=slot,
            status_code=status_code,
        )

    quota_tokens = (
        "insufficient_quota",
        "quota exceeded",
        "quota has been exceeded",
        "exhausted your quota",
        "exceeded your current quota",
        "billing",
        "credit balance",
        "insufficient balance",
        "daily limit",
        "daily_limit",
        "generaterequestsperday",
        "free_tier",
        "free tier",
        "limit: 0",
    )
    resource_exhausted_quota = "resource_exhausted" in lowered and any(
        tok in lowered for tok in ("quota", "exceeded", "daily", "limit")
    )
    if status_code == 402 or resource_exhausted_quota or any(tok in lowered for tok in quota_tokens):
        return LLMQuotaExhaustedError(
            f"Provider quota exhausted: {raw_msg}",
            code="QUOTA_EXHAUSTED",
            provider=provider,
            model=model,
            slot=slot,
            status_code=status_code or 429,
        )

    if status_code == 429 or any(
        tok in lowered
        for tok in (
            "rate limit",
            "rate-limit",
            "rate_limit",
            "too many requests",
            "free-models-per-min",
            "capacity",
            "overloaded",
            "resource_exhausted",
        )
    ):
        return LLMRateLimitError(
            f"Provider rate limit / capacity reached: {raw_msg}",
            code="RATE_LIMITED",
            provider=provider,
            model=model,
            slot=slot,
            status_code=status_code or 429,
        )

    if (status_code is not None and 500 <= status_code < 600) or any(
        tok in lowered for tok in ("service unavailable", "bad gateway", "gateway timeout", "internal server error", "temporarily unavailable")
    ):
        return LLMTransientError(
            f"Provider temporary server failure ({status_code or '5xx'}): {raw_msg}",
            code="SERVER_ERROR",
            provider=provider,
            model=model,
            slot=slot,
            status_code=status_code,
        )

    unavailable_model_tokens = (
        "no endpoints found",
        "model not found",
        "not a valid model",
        "model does not exist",
        "does not exist or you do not have access",
        "unknown model",
    )
    if (status_code is not None and 400 <= status_code < 500) or any(
        tok in lowered for tok in unavailable_model_tokens
    ):
        return LLMConfigurationError(
            f"Provider rejected slot configuration/model ({status_code or 'unavailable'}): {raw_msg}",
            code="PROVIDER_CONFIG_REJECTED",
            provider=provider,
            model=model,
            slot=slot,
            status_code=status_code,
        )

    if isinstance(exc, json.JSONDecodeError) or (
        isinstance(exc, (ValueError, KeyError, IndexError, TypeError, AttributeError))
        and any(
            tok in lowered
            for tok in ("json", "malformed", "expecting value", "unterminated", "choices", "decode", "non-empty")
        )
    ):
        return LLMMalformedResponseError(
            f"Provider response parsing failed: {raw_msg}",
            code="MALFORMED_RESPONSE",
            provider=provider,
            model=model,
            slot=slot,
            status_code=status_code,
        )

    return LLMTransientError(
        f"Provider call failed ({type(exc).__name__}): {raw_msg}",
        code="PROVIDER_UNAVAILABLE",
        provider=provider,
        model=model,
        slot=slot,
        status_code=status_code,
    )


class ProviderRegistry:
    """Thread-safe name -> adapter class registry for supported LLM providers."""

    def __init__(self) -> None:
        self._registry: Dict[str, Type[BaseLLMProviderAdapter]] = {}

    def register(self, provider_name: str, adapter_cls: Type[BaseLLMProviderAdapter]) -> None:
        key = (provider_name or "").strip().lower()
        if not key:
            raise ValueError("Provider name cannot be empty.")
        self._registry[key] = adapter_cls

    def get(self, provider_name: str) -> Type[BaseLLMProviderAdapter]:
        key = (provider_name or "").strip().lower()
        if key not in self._registry:
            supported = ", ".join(sorted(self._registry))
            raise LLMConfigurationError(
                f"Unsupported LLM provider '{provider_name}'. Registered providers: [{supported}].",
                code="UNSUPPORTED_PROVIDER",
                provider=provider_name,
            )
        return self._registry[key]

    def list_providers(self) -> list[str]:
        return sorted(self._registry.keys())
