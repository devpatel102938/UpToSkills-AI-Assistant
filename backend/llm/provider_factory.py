"""
Concrete LLM Provider Adapters & ProviderFactory for Phase 9.

Supports:
- Official Python SDKs loaded lazily (`openai`, `anthropic`, `google.genai`, `groq`)
  when installed and configured cleanly in `.env`.
- Configurable `openai_compatible` / explicit `base_url` HTTP JSON transport via `httpx`
  without ever hardcoding endpoints, model names, or credentials.
- Deterministic local `mock` adapter for offline development and automated tests.
"""

from __future__ import annotations

import importlib
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from backend.llm.exceptions import (
    LLMConfigurationError,
    LLMMalformedResponseError,
    LLMRouterError,
)
from backend.llm.models import (
    LLMGenerationRequest,
    LLMProviderResponse,
    LLMProviderSlotConfig,
    VALID_REASONING_EFFORTS,
)
from backend.llm.provider_registry import (
    BaseLLMProviderAdapter,
    ProviderRegistry,
    classify_provider_exception,
)
from backend.llm.response_parser import extract_json_payload, validate_json_schema


def _secret_list(slot_cfg: LLMProviderSlotConfig) -> Tuple[str, ...]:
    if slot_cfg.api_key is None:
        return ()
    val = slot_cfg.api_key.get_secret_value().strip()
    return (val,) if val else ()


def _optional_import(module_name: str) -> Any:
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


class _BaseSDKAdapter(BaseLLMProviderAdapter):
    """Shared validation, exception mapping, and JSON response parsing helper."""

    def _require_key_and_model(self) -> str:
        if not self.slot_config.model.strip():
            raise LLMConfigurationError(
                f"Slot {self.slot_config.slot} has no configured model name.",
                code="MISSING_MODEL",
                provider=self.provider_name,
                slot=self.slot_config.slot,
            )
        if not self.slot_config.has_api_key:
            raise LLMConfigurationError(
                f"Slot {self.slot_config.slot} ({self.provider_name}) has no configured API key.",
                code="MISSING_API_KEY",
                provider=self.provider_name,
                model=self.model_name,
                slot=self.slot_config.slot,
            )
        return self.slot_config.api_key.get_secret_value().strip()  # type: ignore[union-attr]

    def _reject_unsupported_openrouter_reasoning(self) -> None:
        if _has_configured_reasoning_controls(self.slot_config):
            raise LLMConfigurationError(
                f"Slot {self.slot_config.slot} ({self.provider_name}/{self.model_name}) "
                "does not support OpenRouter reasoning control parameters.",
                code="UNSUPPORTED_REASONING_CONTROL",
                provider=self.provider_name,
                model=self.model_name,
                slot=self.slot_config.slot,
            )

    def _finalize_response(
        self,
        *,
        raw_content: str,
        request: LLMGenerationRequest,
        finish_reason: str = "stop",
        usage_tokens: Optional[Dict[str, int]] = None,
        latency_ms: float = 0.0,
    ) -> LLMProviderResponse:
        parsed_json = None
        if (finish_reason or "").strip().lower() == "length":
            raise LLMMalformedResponseError(
                "Provider response was truncated because the output token limit was reached.",
                code="INCOMPLETE_RESPONSE",
                provider=self.provider_name,
                model=self.model_name,
                slot=self.slot_config.slot,
                retryable=False,
                fallback_eligible=True,
            )
        if request.response_format == "json":
            parsed_json = extract_json_payload(raw_content)
            validate_json_schema(parsed_json, request.json_schema)
        elif not isinstance(raw_content, str) or not raw_content.strip():
            raise LLMMalformedResponseError(
                "Provider returned an empty text response.",
                code="EMPTY_RESPONSE",
                provider=self.provider_name,
                model=self.model_name,
                slot=self.slot_config.slot,
            )
        return LLMProviderResponse(
            provider=self.provider_name,
            model=self.model_name,
            content=raw_content,
            parsed_json=parsed_json,
            finish_reason=finish_reason,
            usage_tokens=usage_tokens or {},
            latency_ms=round(latency_ms, 2),
        )


class _EmbeddedProviderError(RuntimeError):
    """Represents a provider JSON body carrying an embedded error object on HTTP 200."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _extract_embedded_error(err_obj: Any) -> Optional[_EmbeddedProviderError]:
    if isinstance(err_obj, dict):
        base_msg = str(err_obj.get("message") or err_obj.get("error") or err_obj)
        metadata = err_obj.get("metadata")
        if isinstance(metadata, dict):
            raw_detail = str(metadata.get("raw") or "").strip()
            provider_detail = str(metadata.get("provider_name") or "").strip()
            extra = " ".join(part for part in (provider_detail, raw_detail) if part)
            if extra and extra not in base_msg:
                base_msg = f"{base_msg} ({extra})"
        raw_code = err_obj.get("code")
        status_code: Optional[int] = None
        if isinstance(raw_code, int) and not isinstance(raw_code, bool):
            status_code = raw_code
        elif isinstance(raw_code, str) and raw_code.strip().isdigit():
            status_code = int(raw_code.strip())
        return _EmbeddedProviderError(base_msg, status_code=status_code)
    if isinstance(err_obj, str) and err_obj.strip():
        return _EmbeddedProviderError(err_obj.strip())
    return None


def _normalize_openai_message_content(raw_content: Any) -> str:
    """Extracts plain text cleanly from OpenAI-compatible string or content-block list payloads."""
    if raw_content is None:
        return ""
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts: List[str] = []
        for item in raw_content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                item_type = str(item.get("type") or "").strip().lower()
                if item_type in ("", "text", "output_text") and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            else:
                item_type = str(getattr(item, "type", "") or "").strip().lower()
                text_val = getattr(item, "text", None)
                if item_type in ("", "text", "output_text") and isinstance(text_val, str):
                    parts.append(text_val)
        return "".join(parts)
    return ""


def _extract_openai_sdk_completion(
    resp: Any,
    *,
    provider: str,
    model: str,
    slot: int,
) -> Tuple[str, str, Dict[str, int]]:
    """Extracts and validates `(text, finish_reason, usage)` from an OpenAI/Groq SDK response."""
    choices = getattr(resp, "choices", None)
    if not isinstance(choices, (list, tuple)) or not choices:
        embedded = _extract_embedded_error(getattr(resp, "error", None))
        if embedded is not None:
            raise classify_provider_exception(
                embedded,
                provider=provider,
                model=model,
                slot=slot,
            )
        raise LLMMalformedResponseError(
            "Provider SDK response is missing non-empty 'choices'.",
            code="MALFORMED_RESPONSE",
            provider=provider,
            model=model,
            slot=slot,
        )
    choice = choices[0]
    msg_obj = getattr(choice, "message", None)
    text = _normalize_openai_message_content(getattr(msg_obj, "content", None)) if msg_obj is not None else ""
    usage = getattr(resp, "usage", None)
    usage_map = (
        {
            k: int(getattr(usage, k))
            for k in ("prompt_tokens", "completion_tokens", "total_tokens")
            if isinstance(getattr(usage, k, None), int)
            and not isinstance(getattr(usage, k, None), bool)
        }
        if usage is not None
        else {}
    )
    finish_reason = str(getattr(choice, "finish_reason", "stop") or "stop")
    return text, finish_reason, usage_map


def _extract_openai_http_completion(
    resp: httpx.Response,
    *,
    provider: str,
    model: str,
    slot: int,
) -> Tuple[str, str, Dict[str, int]]:
    """Parses and validates an HTTP JSON chat completion response cleanly."""
    try:
        body = resp.json()
    except ValueError as json_exc:
        raise LLMMalformedResponseError(
            f"Provider HTTP response is not valid JSON: {json_exc}",
            code="INVALID_JSON",
            provider=provider,
            model=model,
            slot=slot,
        ) from json_exc
    if not isinstance(body, dict):
        raise LLMMalformedResponseError(
            f"Expected JSON object from provider HTTP endpoint, got {type(body).__name__}.",
            code="NON_OBJECT_JSON",
            provider=provider,
            model=model,
            slot=slot,
        )
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        embedded = _extract_embedded_error(body.get("error"))
        if embedded is not None:
            raise classify_provider_exception(
                embedded,
                provider=provider,
                model=model,
                slot=slot,
            )
        raise LLMMalformedResponseError(
            "Missing non-empty 'choices' in chat completion response JSON.",
            code="MALFORMED_RESPONSE",
            provider=provider,
            model=model,
            slot=slot,
        )
    first_choice = choices[0]
    msg_obj = first_choice.get("message")
    if not isinstance(msg_obj, dict):
        raise LLMMalformedResponseError(
            "Missing 'message' object inside provider response choices.",
            code="MALFORMED_RESPONSE",
            provider=provider,
            model=model,
            slot=slot,
        )
    text = _normalize_openai_message_content(msg_obj.get("content"))
    usage_raw = body.get("usage")
    usage_map = (
        {
            k: int(usage_raw[k])
            for k in ("prompt_tokens", "completion_tokens", "total_tokens")
            if isinstance(usage_raw.get(k), int) and not isinstance(usage_raw.get(k), bool)
        }
        if isinstance(usage_raw, dict)
        else {}
    )
    finish_reason = str(first_choice.get("finish_reason") or "stop")
    return text, finish_reason, usage_map


@dataclass(frozen=True)
class ReasoningCapabilities:
    """Per-provider/per-model reasoning control capabilities derived from OpenRouter metadata."""

    supports_reasoning: bool = False
    mandatory: bool = False
    supports_enabled: bool = False
    supports_effort: bool = False
    supported_efforts: Tuple[str, ...] = ()
    supports_max_tokens: bool = False
    supports_exclude: bool = False


_OPENROUTER_MODEL_REASONING_CAPABILITIES: Dict[str, ReasoningCapabilities] = {
    # OpenRouter `/api/v1/models`: `"supported_parameters"` includes `"reasoning"` and `"include_reasoning"`;
    # `"reasoning"` reports `{"mandatory": false}` without `supported_efforts` or `supports_max_tokens`.
    "nvidia/nemotron-3.5-super-vl:free": ReasoningCapabilities(
        supports_reasoning=True,
        mandatory=False,
        supports_enabled=True,
        supports_effort=False,
        supported_efforts=(),
        supports_max_tokens=False,
        supports_exclude=True,
    ),
    "nvidia/nemotron-3.5-super-vl": ReasoningCapabilities(
        supports_reasoning=True,
        mandatory=False,
        supports_enabled=True,
        supports_effort=False,
        supported_efforts=(),
        supports_max_tokens=False,
        supports_exclude=True,
    ),
    "nvidia/nemotron-3.5-lightning:free": ReasoningCapabilities(
        supports_reasoning=True,
        mandatory=False,
        supports_enabled=True,
        supports_effort=False,
        supported_efforts=(),
        supports_max_tokens=False,
        supports_exclude=True,
    ),
    "nvidia/nemotron-3.5-lightning": ReasoningCapabilities(
        supports_reasoning=True,
        mandatory=False,
        supports_enabled=True,
        supports_effort=False,
        supported_efforts=(),
        supports_max_tokens=False,
        supports_exclude=True,
    ),
    "inclusionai/ling-3.2-flash:free": ReasoningCapabilities(
        supports_reasoning=True,
        mandatory=False,
        supports_enabled=True,
        supports_effort=False,
        supported_efforts=(),
        supports_max_tokens=False,
        supports_exclude=True,
    ),
    "inclusionai/ling-3.2-air": ReasoningCapabilities(
        supports_reasoning=True,
        mandatory=False,
        supports_enabled=True,
        supports_effort=False,
        supported_efforts=(),
        supports_max_tokens=False,
        supports_exclude=True,
    ),
    "particle-ai/particle-1:free": ReasoningCapabilities(
        supports_reasoning=True,
        mandatory=False,
        supports_enabled=True,
        supports_effort=True,
        supported_efforts=VALID_REASONING_EFFORTS,
        supports_max_tokens=False,
        supports_exclude=True,
    ),
    "particle-ai/particle-1": ReasoningCapabilities(
        supports_reasoning=True,
        mandatory=False,
        supports_enabled=True,
        supports_effort=True,
        supported_efforts=VALID_REASONING_EFFORTS,
        supports_max_tokens=False,
        supports_exclude=True,
    ),
}


def _has_configured_reasoning_controls(slot_cfg: LLMProviderSlotConfig) -> bool:
    return any(
        val is not None
        for val in (
            slot_cfg.reasoning_enabled,
            slot_cfg.reasoning_effort,
            slot_cfg.reasoning_max_tokens,
            slot_cfg.reasoning_exclude,
        )
    )


def _is_openrouter_slot(slot_cfg: LLMProviderSlotConfig) -> bool:
    provider = slot_cfg.provider.strip().lower()
    base_url = slot_cfg.base_url.strip().lower()
    if provider == "openrouter":
        return True
    return provider in ("openai_compatible", "openai", "custom_http") and "openrouter" in base_url


def resolve_reasoning_capabilities(slot_cfg: LLMProviderSlotConfig) -> ReasoningCapabilities:
    """
    Resolves supported OpenRouter reasoning parameters for `slot_cfg`.
    Non-OpenRouter endpoints default to unsupported unless explicit metadata is provided.
    """
    override = slot_cfg.provider_options.get("reasoning_capabilities")
    if isinstance(override, ReasoningCapabilities):
        return override
    if isinstance(override, dict):
        efforts_raw = override.get("supported_efforts", ())
        efforts = tuple(str(e).strip().lower() for e in efforts_raw if str(e).strip())
        return ReasoningCapabilities(
            supports_reasoning=bool(override.get("supports_reasoning", False)),
            mandatory=bool(override.get("mandatory", False)),
            supports_enabled=bool(override.get("supports_enabled", False)),
            supports_effort=bool(override.get("supports_effort", False)),
            supported_efforts=efforts,
            supports_max_tokens=bool(override.get("supports_max_tokens", False)),
            supports_exclude=bool(override.get("supports_exclude", False)),
        )

    if not _is_openrouter_slot(slot_cfg):
        return ReasoningCapabilities()

    model_key = slot_cfg.model.strip().lower().split("@", 1)[0]
    known = _OPENROUTER_MODEL_REASONING_CAPABILITIES.get(model_key)
    if known is not None:
        return known

    # Conservative OpenRouter default for models without local metadata:
    # allow only toggle (`enabled`) and `exclude`, never assume `effort` or `max_tokens`.
    return ReasoningCapabilities(
        supports_reasoning=True,
        mandatory=False,
        supports_enabled=True,
        supports_effort=False,
        supported_efforts=(),
        supports_max_tokens=False,
        supports_exclude=True,
    )


def build_openrouter_reasoning_payload(slot_cfg: LLMProviderSlotConfig) -> Optional[Dict[str, Any]]:
    """
    Validates configured per-slot reasoning controls against model/provider capabilities
    and builds OpenRouter's `reasoning` JSON object when applicable.
    """
    if not _has_configured_reasoning_controls(slot_cfg):
        return None

    caps = resolve_reasoning_capabilities(slot_cfg)
    if not caps.supports_reasoning:
        raise LLMConfigurationError(
            f"Slot {slot_cfg.slot} ({slot_cfg.provider}/{slot_cfg.model}) does not support OpenRouter reasoning controls.",
            code="UNSUPPORTED_REASONING_CONTROL",
            provider=slot_cfg.provider,
            model=slot_cfg.model,
            slot=slot_cfg.slot,
        )

    if slot_cfg.reasoning_effort is not None and slot_cfg.reasoning_max_tokens is not None:
        raise LLMConfigurationError(
            f"Slot {slot_cfg.slot} cannot specify both reasoning_effort and reasoning_max_tokens.",
            code="UNSUPPORTED_REASONING_CONTROL",
            provider=slot_cfg.provider,
            model=slot_cfg.model,
            slot=slot_cfg.slot,
        )

    out: Dict[str, Any] = {}

    if slot_cfg.reasoning_enabled is not None:
        if not caps.supports_enabled:
            raise LLMConfigurationError(
                f"Model '{slot_cfg.model}' does not support reasoning.enabled control.",
                code="UNSUPPORTED_REASONING_CONTROL",
                provider=slot_cfg.provider,
                model=slot_cfg.model,
                slot=slot_cfg.slot,
            )
        if caps.mandatory and slot_cfg.reasoning_enabled is False:
            raise LLMConfigurationError(
                f"Model '{slot_cfg.model}' marks reasoning as mandatory; reasoning_enabled=False is unsupported.",
                code="UNSUPPORTED_REASONING_CONTROL",
                provider=slot_cfg.provider,
                model=slot_cfg.model,
                slot=slot_cfg.slot,
            )
        out["enabled"] = bool(slot_cfg.reasoning_enabled)

    if slot_cfg.reasoning_effort is not None:
        effort = slot_cfg.reasoning_effort.strip().lower()
        if not caps.supports_effort:
            raise LLMConfigurationError(
                f"Model '{slot_cfg.model}' does not advertise reasoning.effort selection support.",
                code="UNSUPPORTED_REASONING_CONTROL",
                provider=slot_cfg.provider,
                model=slot_cfg.model,
                slot=slot_cfg.slot,
            )
        if caps.supported_efforts and effort not in caps.supported_efforts:
            raise LLMConfigurationError(
                f"Model '{slot_cfg.model}' does not support reasoning.effort={effort!r}.",
                code="UNSUPPORTED_REASONING_CONTROL",
                provider=slot_cfg.provider,
                model=slot_cfg.model,
                slot=slot_cfg.slot,
            )
        if caps.mandatory and effort == "none":
            raise LLMConfigurationError(
                f"Model '{slot_cfg.model}' marks reasoning as mandatory; reasoning.effort='none' is unsupported.",
                code="UNSUPPORTED_REASONING_CONTROL",
                provider=slot_cfg.provider,
                model=slot_cfg.model,
                slot=slot_cfg.slot,
            )
        out["effort"] = effort

    if slot_cfg.reasoning_max_tokens is not None:
        if not caps.supports_max_tokens:
            raise LLMConfigurationError(
                f"Model '{slot_cfg.model}' does not support reasoning.max_tokens budget allocation.",
                code="UNSUPPORTED_REASONING_CONTROL",
                provider=slot_cfg.provider,
                model=slot_cfg.model,
                slot=slot_cfg.slot,
            )
        out["max_tokens"] = int(slot_cfg.reasoning_max_tokens)

    if slot_cfg.reasoning_exclude is not None:
        if not caps.supports_exclude:
            raise LLMConfigurationError(
                f"Model '{slot_cfg.model}' does not support reasoning.exclude control.",
                code="UNSUPPORTED_REASONING_CONTROL",
                provider=slot_cfg.provider,
                model=slot_cfg.model,
                slot=slot_cfg.slot,
            )
        # Note: `exclude` only omits reasoning from the response body; it does not cut token usage.
        out["exclude"] = bool(slot_cfg.reasoning_exclude)

    return out or None


class OpenAIOrCompatibleAdapter(_BaseSDKAdapter):
    """
    Adapter for OpenAI (`openai` SDK) or user-configured OpenAI-compatible HTTP endpoints
    (requires official `openai` SDK or explicit `RAG_LLM_<slot>_BASE_URL`).
    """

    def generate(self, request: LLMGenerationRequest) -> LLMProviderResponse:
        api_key = self._require_key_and_model()
        reasoning_payload = build_openrouter_reasoning_payload(self.slot_config)
        timeout = float(request.timeout_seconds or self.slot_config.timeout_seconds)
        max_tokens = int(request.max_tokens or self.slot_config.max_tokens)
        temperature = float(
            self.slot_config.temperature if request.temperature is None else request.temperature
        )
        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        secrets = _secret_list(self.slot_config)
        t0 = time.perf_counter()

        openai_mod = _optional_import("openai")
        effective_base_url = self.slot_config.base_url.strip()
        if not effective_base_url and self.provider_name == "openrouter":
            from backend import config as _cfg

            effective_base_url = _cfg._env_str("OPENROUTER_BASE_URL", _cfg.OPENROUTER_DEFAULT_BASE_URL)

        if openai_mod is not None and self.provider_name in ("openai", "openai_compatible", "openrouter"):
            try:
                client_kwargs: Dict[str, Any] = {"api_key": api_key, "timeout": timeout, "max_retries": 0}
                if effective_base_url:
                    client_kwargs["base_url"] = effective_base_url
                client = openai_mod.OpenAI(**client_kwargs)
                req_kwargs: Dict[str, Any] = {
                    "model": self.model_name,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }
                if request.response_format == "json" and self.supports_json_mode:
                    req_kwargs["response_format"] = {"type": "json_object"}
                if reasoning_payload is not None:
                    req_kwargs["extra_body"] = {"reasoning": reasoning_payload}
                resp = client.chat.completions.create(**req_kwargs)
                text, finish_reason, usage_map = _extract_openai_sdk_completion(
                    resp,
                    provider=self.provider_name,
                    model=self.model_name,
                    slot=self.slot_config.slot,
                )
                return self._finalize_response(
                    raw_content=text,
                    request=request,
                    finish_reason=finish_reason,
                    usage_tokens=usage_map,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
            except LLMRouterError:
                raise
            except Exception as exc:
                raise classify_provider_exception(
                    exc,
                    provider=self.provider_name,
                    model=self.model_name,
                    slot=self.slot_config.slot,
                    extra_secrets=secrets,
                ) from exc

        # Explicit user-supplied base_url works directly over httpx without hardcoded URLs.
        if not effective_base_url:
            raise LLMConfigurationError(
                f"Provider '{self.provider_name}' requires the official SDK package or explicit RAG_LLM_{self.slot_config.slot}_BASE_URL.",
                code="MISSING_SDK_OR_BASE_URL",
                provider=self.provider_name,
                model=self.model_name,
                slot=self.slot_config.slot,
            )

        endpoint = effective_base_url.rstrip("/")
        if not endpoint.endswith("/chat/completions"):
            endpoint = f"{endpoint}/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if request.response_format == "json" and self.supports_json_mode:
            payload["response_format"] = {"type": "json_object"}
        if reasoning_payload is not None:
            payload["reasoning"] = reasoning_payload

        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(
                    endpoint,
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json=payload,
                )
                resp.raise_for_status()
            text, finish_reason, usage_map = _extract_openai_http_completion(
                resp,
                provider=self.provider_name,
                model=self.model_name,
                slot=self.slot_config.slot,
            )
            return self._finalize_response(
                raw_content=text,
                request=request,
                finish_reason=finish_reason,
                usage_tokens=usage_map,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except LLMRouterError:
            raise
        except Exception as exc:
            raise classify_provider_exception(
                exc,
                provider=self.provider_name,
                model=self.model_name,
                slot=self.slot_config.slot,
                extra_secrets=secrets,
            ) from exc


class AnthropicAdapter(_BaseSDKAdapter):
    """Official `anthropic` Python SDK adapter (loaded lazily)."""

    def generate(self, request: LLMGenerationRequest) -> LLMProviderResponse:
        api_key = self._require_key_and_model()
        self._reject_unsupported_openrouter_reasoning()
        anthropic_mod = _optional_import("anthropic")
        if anthropic_mod is None:
            raise LLMConfigurationError(
                f"Slot {self.slot_config.slot} uses 'anthropic', but the 'anthropic' package is not installed.",
                code="MISSING_SDK",
                provider=self.provider_name,
                model=self.model_name,
                slot=self.slot_config.slot,
            )
        timeout = float(request.timeout_seconds or self.slot_config.timeout_seconds)
        max_tokens = int(request.max_tokens or self.slot_config.max_tokens)
        temperature = float(
            self.slot_config.temperature if request.temperature is None else request.temperature
        )
        system_parts = [m.content for m in request.messages if m.role == "system"]
        user_messages = [
            {"role": m.role, "content": m.content}
            for m in request.messages
            if m.role in ("user", "assistant")
        ]
        secrets = _secret_list(self.slot_config)
        t0 = time.perf_counter()
        try:
            client_kwargs: Dict[str, Any] = {"api_key": api_key, "timeout": timeout, "max_retries": 0}
            if self.slot_config.base_url:
                client_kwargs["base_url"] = self.slot_config.base_url
            client = anthropic_mod.Anthropic(**client_kwargs)
            create_kwargs: Dict[str, Any] = {
                "model": self.model_name,
                "messages": user_messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            if system_parts:
                create_kwargs["system"] = "\n\n".join(system_parts)
            resp = client.messages.create(**create_kwargs)
            text_chunks = [getattr(block, "text", "") for block in (getattr(resp, "content", None) or [])]
            usage = getattr(resp, "usage", None)
            usage_map = (
                {
                    "prompt_tokens": int(getattr(usage, "input_tokens", 0) or 0),
                    "completion_tokens": int(getattr(usage, "output_tokens", 0) or 0),
                }
                if usage is not None
                else {}
            )
            return self._finalize_response(
                raw_content="".join(text_chunks),
                request=request,
                finish_reason=str(getattr(resp, "stop_reason", "stop") or "stop"),
                usage_tokens=usage_map,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except LLMRouterError:
            raise
        except Exception as exc:
            raise classify_provider_exception(
                exc,
                provider=self.provider_name,
                model=self.model_name,
                slot=self.slot_config.slot,
                extra_secrets=secrets,
            ) from exc


class GoogleGeminiAdapter(_BaseSDKAdapter):
    """Official `google.genai` SDK adapter (loaded lazily)."""

    def generate(self, request: LLMGenerationRequest) -> LLMProviderResponse:
        api_key = self._require_key_and_model()
        self._reject_unsupported_openrouter_reasoning()
        genai_mod = _optional_import("google.genai")
        if genai_mod is None:
            raise LLMConfigurationError(
                f"Slot {self.slot_config.slot} uses '{self.provider_name}', but the 'google-genai' package is not installed.",
                code="MISSING_SDK",
                provider=self.provider_name,
                model=self.model_name,
                slot=self.slot_config.slot,
            )
        timeout = float(request.timeout_seconds or self.slot_config.timeout_seconds)
        max_tokens = int(request.max_tokens or self.slot_config.max_tokens)
        temperature = float(
            self.slot_config.temperature if request.temperature is None else request.temperature
        )
        system_parts = [m.content for m in request.messages if m.role == "system"]
        contents = "\n\n".join(
            f"{m.role.upper()}: {m.content}" for m in request.messages if m.role != "system"
        )
        secrets = _secret_list(self.slot_config)
        t0 = time.perf_counter()
        try:
            types_mod = importlib.import_module("google.genai.types")
            http_opt_kwargs: Dict[str, Any] = {"timeout": int(timeout * 1000)}
            retry_opts_cls = getattr(types_mod, "HttpRetryOptions", None)
            if retry_opts_cls is not None:
                try:
                    http_opt_kwargs["retry_options"] = retry_opts_cls(attempts=1)
                except Exception:
                    pass
            client = genai_mod.Client(
                api_key=api_key,
                http_options=types_mod.HttpOptions(**http_opt_kwargs),
            )
            cfg_kwargs: Dict[str, Any] = {
                "temperature": temperature,
                "max_output_tokens": max_tokens,
            }
            if system_parts:
                cfg_kwargs["system_instruction"] = "\n\n".join(system_parts)
            if request.response_format == "json" and self.supports_json_mode:
                cfg_kwargs["response_mime_type"] = "application/json"
            resp = client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=types_mod.GenerateContentConfig(**cfg_kwargs),
            )
            try:
                raw_text = getattr(resp, "text", None) or ""
            except ValueError as text_exc:
                raise LLMMalformedResponseError(
                    f"Gemini response had no readable text candidate: {text_exc}",
                    code="MALFORMED_RESPONSE",
                    provider=self.provider_name,
                    model=self.model_name,
                    slot=self.slot_config.slot,
                ) from text_exc
            return self._finalize_response(
                raw_content=raw_text,
                request=request,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except LLMRouterError:
            raise
        except Exception as exc:
            raise classify_provider_exception(
                exc,
                provider=self.provider_name,
                model=self.model_name,
                slot=self.slot_config.slot,
                extra_secrets=secrets,
            ) from exc


class GroqAdapter(_BaseSDKAdapter):
    """Official `groq` Python SDK adapter (loaded lazily)."""

    def generate(self, request: LLMGenerationRequest) -> LLMProviderResponse:
        api_key = self._require_key_and_model()
        self._reject_unsupported_openrouter_reasoning()
        groq_mod = _optional_import("groq")
        if groq_mod is None:
            raise LLMConfigurationError(
                f"Slot {self.slot_config.slot} uses 'groq', but the 'groq' package is not installed.",
                code="MISSING_SDK",
                provider=self.provider_name,
                model=self.model_name,
                slot=self.slot_config.slot,
            )
        timeout = float(request.timeout_seconds or self.slot_config.timeout_seconds)
        max_tokens = int(request.max_tokens or self.slot_config.max_tokens)
        temperature = float(
            self.slot_config.temperature if request.temperature is None else request.temperature
        )
        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        secrets = _secret_list(self.slot_config)
        t0 = time.perf_counter()
        try:
            client = groq_mod.Groq(api_key=api_key, timeout=timeout, max_retries=0)
            req_kwargs: Dict[str, Any] = {
                "model": self.model_name,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            if request.response_format == "json" and self.supports_json_mode:
                req_kwargs["response_format"] = {"type": "json_object"}
            resp = client.chat.completions.create(**req_kwargs)
            text, finish_reason, usage_map = _extract_openai_sdk_completion(
                resp,
                provider=self.provider_name,
                model=self.model_name,
                slot=self.slot_config.slot,
            )
            return self._finalize_response(
                raw_content=text,
                request=request,
                finish_reason=finish_reason,
                usage_tokens=usage_map,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except LLMRouterError:
            raise
        except Exception as exc:
            raise classify_provider_exception(
                exc,
                provider=self.provider_name,
                model=self.model_name,
                slot=self.slot_config.slot,
                extra_secrets=secrets,
            ) from exc


class MockLLMProviderAdapter(_BaseSDKAdapter):
    """
    Deterministic adapter wrapping an injected Python handler callable for local
    development and offline unit/integration testing without network calls.
    """

    def __init__(
        self,
        slot_config: LLMProviderSlotConfig,
        handler: Optional[Callable[[LLMGenerationRequest, LLMProviderSlotConfig], Any]] = None,
    ) -> None:
        super().__init__(slot_config)
        self._handler = handler

    def generate(self, request: LLMGenerationRequest) -> LLMProviderResponse:
        self._require_key_and_model()
        secrets = _secret_list(self.slot_config)
        t0 = time.perf_counter()
        if self._handler is None:
            raise LLMConfigurationError(
                f"Mock adapter on slot {self.slot_config.slot} has no handler configured.",
                code="MISSING_MOCK_HANDLER",
                provider=self.provider_name,
                model=self.model_name,
                slot=self.slot_config.slot,
            )
        try:
            out = self._handler(request, self.slot_config)
            if isinstance(out, LLMProviderResponse):
                return out
            raw_text = out if isinstance(out, str) else str(out)
            return self._finalize_response(
                raw_content=raw_text,
                request=request,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except LLMRouterError:
            raise
        except Exception as exc:
            raise classify_provider_exception(
                exc,
                provider=self.provider_name,
                model=self.model_name,
                slot=self.slot_config.slot,
                extra_secrets=secrets,
            ) from exc


def build_default_provider_registry() -> ProviderRegistry:
    """Constructs the default provider registry supporting all standard SDK adapters."""
    registry = ProviderRegistry()
    registry.register("openai", OpenAIOrCompatibleAdapter)
    registry.register("openai_compatible", OpenAIOrCompatibleAdapter)
    registry.register("openrouter", OpenAIOrCompatibleAdapter)
    registry.register("custom_http", OpenAIOrCompatibleAdapter)
    registry.register("anthropic", AnthropicAdapter)
    registry.register("google", GoogleGeminiAdapter)
    registry.register("gemini", GoogleGeminiAdapter)
    registry.register("google_genai", GoogleGeminiAdapter)
    registry.register("groq", GroqAdapter)
    registry.register("mock", MockLLMProviderAdapter)
    return registry


class ProviderFactory:
    """Instantiates concrete provider adapters safely from `LLMProviderSlotConfig`."""

    def __init__(
        self,
        registry: Optional[ProviderRegistry] = None,
        adapter_overrides: Optional[Dict[int, BaseLLMProviderAdapter]] = None,
    ) -> None:
        self.registry = registry or build_default_provider_registry()
        self._adapter_overrides = dict(adapter_overrides or {})

    def create(self, slot_config: LLMProviderSlotConfig) -> BaseLLMProviderAdapter:
        if slot_config.slot in self._adapter_overrides:
            return self._adapter_overrides[slot_config.slot]

        if not slot_config.provider.strip():
            raise LLMConfigurationError(
                f"Slot {slot_config.slot} has no configured provider name.",
                code="MISSING_PROVIDER",
                slot=slot_config.slot,
            )
        if not slot_config.model.strip():
            raise LLMConfigurationError(
                f"Slot {slot_config.slot} ({slot_config.provider}) has no configured model name.",
                code="MISSING_MODEL",
                provider=slot_config.provider,
                slot=slot_config.slot,
            )
        if not slot_config.has_api_key:
            raise LLMConfigurationError(
                f"Slot {slot_config.slot} ({slot_config.provider}/{slot_config.model}) is missing an API key.",
                code="MISSING_API_KEY",
                provider=slot_config.provider,
                model=slot_config.model,
                slot=slot_config.slot,
            )

        adapter_cls = self.registry.get(slot_config.provider)
        handler = slot_config.provider_options.get("mock_handler")
        if adapter_cls is MockLLMProviderAdapter:
            return MockLLMProviderAdapter(slot_config, handler=handler)
        return adapter_cls(slot_config)
