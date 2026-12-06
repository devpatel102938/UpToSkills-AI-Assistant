"""
Dynamic configuration loader for the Multi-Slot LLM Routing architecture:
- Slot 1 (Primary): OpenRouter `nvidia/nemotron-3.5-super-vl:free` (`supports_json_mode=True`)
- Slot 2 (Fallback 1): OpenRouter `nvidia/nemotron-3.5-lightning:free` (`supports_json_mode=False`)
- Slot 3 (Fallback 2): OpenRouter `inclusionai/ling-3.2-flash:free` (`supports_json_mode=True`)
- Slot 4 (Fallback 3): OpenRouter `particle-ai/particle-1:free` (`supports_json_mode=True`)

All four OpenAI-compatible OpenRouter slots target `https://openrouter.ai/api/v1` and
share `OPENROUTER_API_KEY` unless overridden per slot via `RAG_LLM_<slot>_API_KEY`.

Reuses single-source defaults from `backend.config` while evaluating `os.getenv`
dynamically so runtime/test environment overrides take effect without stale cache.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, SecretStr, model_validator

from backend import config as _cfg

logger = logging.getLogger("rag.llm.config")


class LLMRoutingConfig(BaseModel):
    """Top-level configuration controlling up to 4 provider slots and resilience policy."""

    fallback_enabled: bool = True
    cooldown_seconds: float = Field(default=30.0, ge=0.0)
    circuit_breaker_threshold: int = Field(default=3, ge=1)
    retry_base_delay_seconds: float = Field(default=0.5, ge=0.0)
    retry_max_delay_seconds: float = Field(default=8.0, ge=0.0)
    slots: List["LLMProviderSlotConfig"] = Field(default_factory=list, max_length=4)

    @model_validator(mode="after")
    def _validate_unique_slots(self) -> "LLMRoutingConfig":
        seen: set[int] = set()
        duplicates: List[int] = []
        for s in self.slots:
            if s.slot in seen and s.slot not in duplicates:
                duplicates.append(s.slot)
            seen.add(s.slot)
        if duplicates:
            raise ValueError(f"Duplicate LLM slot indices configured: {duplicates}")
        return self

    def ordered_slots(self) -> List["LLMProviderSlotConfig"]:
        """Returns slots ordered deterministically by `(priority, slot)`."""
        return sorted(self.slots, key=lambda s: (s.priority, s.slot))

    def to_safe_dict(self) -> Dict[str, Any]:
        """Returns a sanitized dictionary view omitting all API keys."""
        return {
            "fallback_enabled": self.fallback_enabled,
            "cooldown_seconds": self.cooldown_seconds,
            "circuit_breaker_threshold": self.circuit_breaker_threshold,
            "retry_base_delay_seconds": self.retry_base_delay_seconds,
            "retry_max_delay_seconds": self.retry_max_delay_seconds,
            "slots": [slot.to_safe_dict() for slot in self.ordered_slots()],
        }


from backend.llm.models import LLMProviderSlotConfig  # noqa: E402  (resolve forward ref)

LLMRoutingConfig.model_rebuild()


def _read_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in ("true", "1", "yes", "on"):
        return True
    if lowered in ("false", "0", "no", "off"):
        return False
    logger.warning("Invalid boolean env var %s=%r; using default %r.", name, raw, default)
    return default


def _read_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        logger.warning("Invalid integer env var %s=%r; using default %r.", name, raw, default)
        return default


def _read_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError:
        logger.warning("Invalid float env var %s=%r; using default %r.", name, raw, default)
        return default
    if not math.isfinite(val):
        logger.warning("Non-finite float env var %s=%r; using default %r.", name, raw, default)
        return default
    return val


def load_llm_routing_config(
    *,
    slots_override: Optional[List[LLMProviderSlotConfig]] = None,
    fallback_enabled: Optional[bool] = None,
) -> LLMRoutingConfig:
    """
    Loads the 4-slot routing configuration cleanly from environment variables
    and `backend.config` defaults.
    """
    default_timeout = _read_float("RAG_LLM_TIMEOUT_SECONDS", _cfg.LLM_DEFAULT_TIMEOUT_SECONDS)
    default_retries = _read_int("RAG_LLM_MAX_RETRIES", _cfg.LLM_DEFAULT_MAX_RETRIES)
    default_max_tokens = _read_int("RAG_LLM_MAX_TOKENS", _cfg.LLM_DEFAULT_MAX_TOKENS)
    default_temp = _read_float("RAG_LLM_TEMPERATURE", _cfg.LLM_DEFAULT_TEMPERATURE)

    if slots_override is not None:
        slots = list(slots_override)
    else:
        slots = []
        raw_slots = _cfg.resolve_llm_slot_env_values(
            default_timeout=default_timeout,
            default_retries=default_retries,
            default_max_tokens=default_max_tokens,
            default_temperature=default_temp,
        )
        for entry in raw_slots:
            raw_key = str(entry.get("api_key") or "").strip()
            slots.append(
                LLMProviderSlotConfig(
                    slot=int(entry["slot"]),
                    provider=str(entry["provider"]).strip().lower(),
                    model=str(entry["model"]).strip(),
                    api_key=SecretStr(raw_key) if raw_key else None,
                    priority=int(entry["priority"]),
                    enabled=bool(entry["enabled"]),
                    timeout_seconds=float(entry["timeout_seconds"]),
                    max_retries=int(entry["max_retries"]),
                    max_tokens=int(entry["max_tokens"]),
                    temperature=float(entry["temperature"]),
                    base_url=str(entry["base_url"]).strip(),
                    supports_json_mode=bool(entry["supports_json_mode"]),
                    reasoning_enabled=entry.get("reasoning_enabled"),
                    reasoning_effort=entry.get("reasoning_effort"),
                    reasoning_max_tokens=entry.get("reasoning_max_tokens"),
                    reasoning_exclude=entry.get("reasoning_exclude"),
                )
            )

    return LLMRoutingConfig(
        fallback_enabled=(
            _read_bool("RAG_LLM_FALLBACK_ENABLED", _cfg.LLM_FALLBACK_ENABLED)
            if fallback_enabled is None
            else fallback_enabled
        ),
        cooldown_seconds=_read_float("RAG_LLM_COOLDOWN_SECONDS", _cfg.LLM_COOLDOWN_SECONDS),
        circuit_breaker_threshold=_read_int(
            "RAG_LLM_CIRCUIT_BREAKER_THRESHOLD", _cfg.LLM_CIRCUIT_BREAKER_THRESHOLD
        ),
        retry_base_delay_seconds=_read_float(
            "RAG_LLM_RETRY_BASE_DELAY_SECONDS", _cfg.LLM_RETRY_BASE_DELAY_SECONDS
        ),
        retry_max_delay_seconds=_read_float(
            "RAG_LLM_RETRY_MAX_DELAY_SECONDS", _cfg.LLM_RETRY_MAX_DELAY_SECONDS
        ),
        slots=slots,
    )


def get_safe_llm_config_summary() -> Dict[str, Any]:
    """Returns a secret-free summary of the configured LLM slots."""
    return load_llm_routing_config().to_safe_dict()
