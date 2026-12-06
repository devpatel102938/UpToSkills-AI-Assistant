"""
Typed Pydantic models for Multi-Slot LLM Router configuration (Slots 1-4),
normalized provider calls/responses, and routing telemetry.

Secrets (`api_key`) are wrapped in `SecretStr` and omitted from serialized logs.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

VALID_REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")


class LLMProviderSlotConfig(BaseModel):
    """Configuration for an LLM slot (1=Primary, 2-4=Fallback) with credential and priority."""

    model_config = ConfigDict(extra="forbid")

    slot: int = Field(ge=1, le=4)
    provider: str = ""
    model: str = ""
    api_key: Optional[SecretStr] = None
    priority: int = Field(default=1, ge=1)
    enabled: bool = True
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    max_retries: int = Field(default=2, ge=0, le=5)
    max_tokens: int = Field(default=1024, ge=1, le=32768)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    base_url: str = ""
    supports_json_mode: bool = True
    supports_system_prompt: bool = True
    # Optional OpenRouter-compatible reasoning controls.
    # Note: `reasoning_exclude` hides returned trace text only and does NOT reduce reasoning token usage.
    reasoning_enabled: Optional[bool] = None
    reasoning_effort: Optional[str] = None
    reasoning_max_tokens: Optional[int] = Field(default=None, ge=1, le=32768)
    reasoning_exclude: Optional[bool] = None
    provider_options: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_reasoning_fields(self) -> "LLMProviderSlotConfig":
        if self.reasoning_effort is not None:
            normalized = self.reasoning_effort.strip().lower()
            if not normalized:
                self.reasoning_effort = None
            elif normalized not in VALID_REASONING_EFFORTS:
                raise ValueError(
                    f"Unsupported reasoning_effort={self.reasoning_effort!r}; "
                    f"expected one of {VALID_REASONING_EFFORTS}."
                )
            else:
                self.reasoning_effort = normalized
        if self.reasoning_effort is not None and self.reasoning_max_tokens is not None:
            raise ValueError(
                "reasoning_effort and reasoning_max_tokens cannot be set simultaneously."
            )
        return self

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key is not None and self.api_key.get_secret_value().strip())

    @property
    def is_configured(self) -> bool:
        return bool(self.enabled and self.provider.strip() and self.model.strip() and self.has_api_key)

    def to_safe_dict(self) -> Dict[str, Any]:
        """Returns slot configuration without ever exposing raw credentials."""
        return {
            "slot": self.slot,
            "provider": self.provider,
            "model": self.model,
            "has_api_key": self.has_api_key,
            "priority": self.priority,
            "enabled": self.enabled,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "base_url": self.base_url,
            "supports_json_mode": self.supports_json_mode,
            "reasoning_enabled": self.reasoning_enabled,
            "reasoning_effort": self.reasoning_effort,
            "reasoning_max_tokens": self.reasoning_max_tokens,
            "reasoning_exclude": self.reasoning_exclude,
            "is_configured": self.is_configured,
        }


class LLMMessage(BaseModel):
    """Single message in a normalized LLM conversation/prompt."""

    role: Literal["system", "user", "assistant"]
    content: str


class LLMGenerationRequest(BaseModel):
    """Normalized generation request consumed identically by all provider adapters."""

    messages: List[LLMMessage] = Field(default_factory=list)
    response_format: Literal["text", "json"] = "text"
    json_schema: Optional[Dict[str, Any]] = None
    max_tokens: Optional[int] = Field(default=None, ge=1, le=32768)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    timeout_seconds: Optional[float] = Field(default=None, gt=0.0, le=300.0)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class LLMProviderResponse(BaseModel):
    """Normalized provider response returned by all concrete adapters."""

    provider: str
    model: str
    content: str
    parsed_json: Optional[Dict[str, Any]] = None
    finish_reason: str = "stop"
    usage_tokens: Dict[str, int] = Field(default_factory=dict)
    latency_ms: float = 0.0


class ProviderAttemptRecord(BaseModel):
    """Sanitized telemetry for a single provider slot attempt during fallback."""

    slot: int
    provider: str = ""
    model: str = ""
    priority: int
    attempt_number: int = Field(ge=1)
    status: Literal[
        "success",
        "failed",
        "skipped_disabled",
        "skipped_unconfigured",
        "skipped_cooldown",
        "skipped_circuit_open",
    ]
    error_category: Optional[str] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    fallback_eligible: Optional[bool] = None
    retry_count: int = 0
    latency_ms: float = 0.0


class RoutingMetadata(BaseModel):
    """Structured routing & fallback outcome (strictly credential-free)."""

    selected_slot: Optional[int] = None
    selected_provider: Optional[str] = None
    selected_model: Optional[str] = None
    attempted_providers: List[str] = Field(default_factory=list)
    attempted_models: List[str] = Field(default_factory=list)
    attempts: List[ProviderAttemptRecord] = Field(default_factory=list)
    fallback_count: int = 0
    total_retry_count: int = 0
    total_latency_ms: float = 0.0
    sanitized_error_categories: List[str] = Field(default_factory=list)
    fallback_enabled: bool = True
    success: bool = False
    final_error_category: Optional[str] = None
    final_error_message: Optional[str] = None


class LLMRouterResult(BaseModel):
    """Unified result object returned by FallbackLLMRouter.generate(...)."""

    success: bool
    content: str = ""
    parsed_json: Optional[Dict[str, Any]] = None
    response: Optional[LLMProviderResponse] = None
    routing: RoutingMetadata

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()
