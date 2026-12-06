"""
Intelligent Multi-Slot Automatic Fallback Router (Slots 1-4):
- Slot 1 (Primary): OpenRouter `nvidia/nemotron-3.5-super-vl:free` (`openai_compatible`)
- Slot 2 (Fallback 1): OpenRouter `nvidia/nemotron-3.5-lightning:free` (`openai_compatible`)
- Slot 3 (Fallback 2): OpenRouter `inclusionai/ling-3.2-flash:free` (`openai_compatible`)
- Slot 4 (Fallback 3): OpenRouter `particle-ai/particle-1:free` (`openai_compatible`)

Executes configured provider slots in priority order (`1 -> 2 -> 3 -> 4`, or customized via priority env) with:
- Pre-flight caller input validation (`LLMValidationError` never triggers model switching)
- Bounded retries with exponential backoff and jitter on retryable transient errors
- Per-slot cooldown and circuit breaker tracking for temporary unavailability
- Distinct classification of credential/configuration errors vs rate-limit/5xx outages
- Strict secret redaction across all routing metadata & telemetry
"""

from __future__ import annotations

import logging
import random
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from backend.llm.config import LLMRoutingConfig, load_llm_routing_config
from backend.llm.exceptions import (
    LLMAllProvidersFailedError,
    LLMAuthError,
    LLMConfigurationError,
    LLMMalformedResponseError,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
    LLMRouterError,
    LLMValidationError,
)
from backend.llm.models import (
    LLMGenerationRequest,
    LLMProviderResponse,
    LLMProviderSlotConfig,
    LLMRouterResult,
    ProviderAttemptRecord,
    RoutingMetadata,
)
from backend.llm.provider_factory import ProviderFactory
from backend.llm.provider_registry import BaseLLMProviderAdapter, classify_provider_exception
from backend.llm.response_parser import extract_json_payload, sanitize_error_text, validate_json_schema

logger = logging.getLogger("rag.llm.fallback_router")


@dataclass
class _SlotHealthState:
    consecutive_failures: int = 0
    cooldown_until: float = 0.0
    circuit_open_until: float = 0.0


def _collect_all_slot_secrets(slots: List[LLMProviderSlotConfig]) -> Tuple[str, ...]:
    vals = []
    for s in slots:
        if s.api_key is not None:
            raw = s.api_key.get_secret_value().strip()
            if raw:
                vals.append(raw)
    return tuple(vals)


class FallbackLLMRouter:
    """
    Centralized multi-slot (up to 4 slots) LLM routing engine with bounded retry,
    jittered exponential backoff, cooldown/circuit breaker protection, and
    deterministic priority failover.
    """

    def __init__(
        self,
        config: Optional[LLMRoutingConfig] = None,
        factory: Optional[ProviderFactory] = None,
        adapter_overrides: Optional[Dict[int, BaseLLMProviderAdapter]] = None,
        *,
        clock_fn: Optional[Callable[[], float]] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
        jitter_fn: Optional[Callable[[float, float], float]] = None,
    ) -> None:
        self._explicit_config = config
        self._factory = factory or ProviderFactory(adapter_overrides=adapter_overrides)
        self._clock = clock_fn or time.monotonic
        self._sleep = sleep_fn or time.sleep
        self._jitter = jitter_fn or random.uniform
        self._lock = threading.Lock()
        self._health: Dict[int, _SlotHealthState] = {}

    def _get_config(self) -> LLMRoutingConfig:
        return self._explicit_config if self._explicit_config is not None else load_llm_routing_config()

    def _validate_request(self, request: LLMGenerationRequest) -> None:
        if not isinstance(request, LLMGenerationRequest):
            raise LLMValidationError("Request must be an LLMGenerationRequest.", code="INVALID_REQUEST_TYPE")
        if not request.messages:
            raise LLMValidationError("LLMGenerationRequest.messages cannot be empty.", code="EMPTY_MESSAGES")
        has_user_content = any(m.content and m.content.strip() for m in request.messages)
        if not has_user_content:
            raise LLMValidationError("Request messages contain only whitespace.", code="EMPTY_MESSAGE_CONTENT")

    def _get_health(self, slot: int) -> _SlotHealthState:
        with self._lock:
            state = self._health.get(slot)
            if state is None:
                state = _SlotHealthState()
                self._health[slot] = state
            return state

    def reset_health(self, slot: Optional[int] = None) -> None:
        """Clears cooldown and circuit-breaker tracking (all slots or one slot)."""
        with self._lock:
            if slot is None:
                self._health.clear()
            else:
                self._health.pop(slot, None)

    def _record_success(self, slot: int) -> None:
        with self._lock:
            self._health[slot] = _SlotHealthState()

    def _record_failure(
        self,
        slot: int,
        err: LLMRouterError,
        cfg: LLMRoutingConfig,
        now: float,
    ) -> None:
        with self._lock:
            state = self._health.setdefault(slot, _SlotHealthState())
            state.consecutive_failures += 1
            if isinstance(err, (LLMAuthError, LLMConfigurationError, LLMQuotaExhaustedError)):
                # Immediately cool down invalid credential or exhausted quota slots
                state.cooldown_until = max(state.cooldown_until, now + cfg.cooldown_seconds)
            elif isinstance(err, LLMRateLimitError):
                state.cooldown_until = max(state.cooldown_until, now + cfg.cooldown_seconds)

            if state.consecutive_failures >= cfg.circuit_breaker_threshold:
                state.circuit_open_until = max(state.circuit_open_until, now + cfg.cooldown_seconds)

    def _backoff_delay(self, attempt_idx: int, cfg: LLMRoutingConfig) -> float:
        base = cfg.retry_base_delay_seconds * (2 ** attempt_idx)
        capped = min(base, cfg.retry_max_delay_seconds)
        if capped <= 0.0:
            return 0.0
        jitter = float(self._jitter(0.0, max(0.05, capped * 0.25)))
        return min(capped + jitter, cfg.retry_max_delay_seconds)

    def _validate_provider_response(
        self,
        response: LLMProviderResponse,
        request: LLMGenerationRequest,
    ) -> LLMProviderResponse:
        # A response stopped by the output-token limit is incomplete. Reject it
        # before parsing/validating so the router can move to the next provider.
        # Do not retry the same provider with an identical request.
        if (response.finish_reason or "").strip().lower() == "length":
            raise LLMMalformedResponseError(
                "Provider response was truncated because the output token limit was reached.",
                code="INCOMPLETE_RESPONSE",
                provider=response.provider,
                model=response.model,
                retryable=False,
                fallback_eligible=True,
            )

        if request.response_format == "json":
            if response.parsed_json is None:
                response.parsed_json = extract_json_payload(response.content)
            validate_json_schema(response.parsed_json, request.json_schema)
        elif not isinstance(response.content, str) or not response.content.strip():
            raise LLMMalformedResponseError(
                "Provider returned an empty text response.",
                code="EMPTY_RESPONSE",
                provider=response.provider,
                model=response.model,
            )
        return response

    def _invoke_slot_with_retries(
        self,
        slot_cfg: LLMProviderSlotConfig,
        adapter: BaseLLMProviderAdapter,
        request: LLMGenerationRequest,
        cfg: LLMRoutingConfig,
        secrets: Tuple[str, ...],
        *,
        has_fallback: bool = False,
    ) -> Tuple[Optional[LLMProviderResponse], Optional[LLMRouterError], int]:
        max_attempts = 1 + max(0, slot_cfg.max_retries)
        slot_budget_seconds = max(1.0, float(request.timeout_seconds or slot_cfg.timeout_seconds))
        slot_start = time.perf_counter()
        last_err: Optional[LLMRouterError] = None
        retries_used = 0

        for attempt_idx in range(max_attempts):
            try:
                response = adapter.generate(request)
                validated = self._validate_provider_response(response, request)
                return validated, None, retries_used
            except Exception as exc:
                norm_err = classify_provider_exception(
                    exc,
                    provider=slot_cfg.provider,
                    model=slot_cfg.model,
                    slot=slot_cfg.slot,
                    extra_secrets=secrets,
                )
                last_err = norm_err
                # Invalid request input fails immediately without retrying or falling back
                if isinstance(norm_err, LLMValidationError):
                    raise norm_err
                # Auth, config, or explicit quota exhaustion should not retry the same slot
                if not norm_err.retryable or attempt_idx >= max_attempts - 1:
                    return None, norm_err, retries_used
                # Avoid retrying HTTP 429 multiple times when a healthy fallback slot is available
                if isinstance(norm_err, LLMRateLimitError) and has_fallback and attempt_idx >= 1:
                    return None, norm_err, retries_used
                elapsed = time.perf_counter() - slot_start
                remaining_budget = slot_budget_seconds - elapsed
                if remaining_budget <= 0.05:
                    return None, norm_err, retries_used
                retries_used += 1
                delay = min(self._backoff_delay(attempt_idx, cfg), max(0.0, remaining_budget - 0.05))
                if delay > 0.0:
                    self._sleep(delay)

        return None, last_err, retries_used

    def generate(
        self,
        request: LLMGenerationRequest,
        *,
        raise_on_validation_error: bool = False,
        raise_on_failure: bool = False,
    ) -> LLMRouterResult:
        """
        Routes `request` through configured slots in priority order until one
        succeeds or all slots fail cleanly.
        """
        t_start = time.perf_counter()
        cfg = self._get_config()
        ordered_slots = cfg.ordered_slots()
        secrets = _collect_all_slot_secrets(ordered_slots)

        try:
            self._validate_request(request)
        except LLMValidationError as exc:
            if raise_on_validation_error:
                raise
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return LLMRouterResult(
                success=False,
                routing=RoutingMetadata(
                    total_latency_ms=total_ms,
                    sanitized_error_categories=[exc.category],
                    fallback_enabled=cfg.fallback_enabled,
                    success=False,
                    final_error_category=exc.category,
                    final_error_message=exc.message,
                ),
            )

        attempts: List[ProviderAttemptRecord] = []
        attempted_providers: List[str] = []
        attempted_models: List[str] = []
        error_categories: List[str] = []
        total_retries = 0
        failed_attempts_before_resolution = 0
        last_error: Optional[LLMRouterError] = None

        for idx, slot_cfg in enumerate(ordered_slots):
            now = self._clock()
            slot_num = slot_cfg.slot
            provider_label = slot_cfg.provider or f"slot_{slot_num}_unconfigured"
            model_label = slot_cfg.model or ""

            if not slot_cfg.enabled:
                attempts.append(
                    ProviderAttemptRecord(
                        slot=slot_num,
                        provider=provider_label,
                        model=model_label,
                        priority=slot_cfg.priority,
                        attempt_number=len(attempts) + 1,
                        status="skipped_disabled",
                        error_category="configuration_error",
                        error_code="SLOT_DISABLED",
                        error_message=f"Slot {slot_num} is disabled in configuration.",
                        fallback_eligible=True,
                    )
                )
                continue

            health = self._get_health(slot_num)
            if health.circuit_open_until > now:
                error_categories.append("circuit_open")
                failed_attempts_before_resolution += 1
                attempts.append(
                    ProviderAttemptRecord(
                        slot=slot_num,
                        provider=provider_label,
                        model=model_label,
                        priority=slot_cfg.priority,
                        attempt_number=len(attempts) + 1,
                        status="skipped_circuit_open",
                        error_category="circuit_open",
                        error_code="CIRCUIT_OPEN",
                        error_message=f"Slot {slot_num} circuit breaker is temporarily open.",
                        fallback_eligible=True,
                    )
                )
                if not cfg.fallback_enabled:
                    break
                continue

            if health.cooldown_until > now:
                error_categories.append("cooldown_active")
                failed_attempts_before_resolution += 1
                attempts.append(
                    ProviderAttemptRecord(
                        slot=slot_num,
                        provider=provider_label,
                        model=model_label,
                        priority=slot_cfg.priority,
                        attempt_number=len(attempts) + 1,
                        status="skipped_cooldown",
                        error_category="cooldown_active",
                        error_code="COOLDOWN_ACTIVE",
                        error_message=f"Slot {slot_num} is in temporary rate-limit/auth cooldown.",
                        fallback_eligible=True,
                    )
                )
                if not cfg.fallback_enabled:
                    break
                continue

            t_slot = time.perf_counter()
            try:
                adapter = self._factory.create(slot_cfg)
            except LLMConfigurationError as cfg_err:
                safe_msg = sanitize_error_text(cfg_err.message, secrets)
                last_error = cfg_err
                error_categories.append(cfg_err.category)
                failed_attempts_before_resolution += 1
                attempts.append(
                    ProviderAttemptRecord(
                        slot=slot_num,
                        provider=provider_label,
                        model=model_label,
                        priority=slot_cfg.priority,
                        attempt_number=len(attempts) + 1,
                        status="skipped_unconfigured" if cfg_err.code.startswith("MISSING_") else "failed",
                        error_category=cfg_err.category,
                        error_code=cfg_err.code,
                        error_message=safe_msg,
                        fallback_eligible=cfg_err.fallback_eligible,
                        latency_ms=round((time.perf_counter() - t_slot) * 1000.0, 2),
                    )
                )
                if not cfg.fallback_enabled:
                    break
                continue

            attempted_providers.append(slot_cfg.provider)
            attempted_models.append(slot_cfg.model)

            has_remaining_slot = cfg.fallback_enabled and any(
                s.enabled for s in ordered_slots[idx + 1 :]
            )
            response, slot_err, retries_used = self._invoke_slot_with_retries(
                slot_cfg,
                adapter,
                request,
                cfg,
                secrets,
                has_fallback=has_remaining_slot,
            )
            slot_ms = round((time.perf_counter() - t_slot) * 1000.0, 2)
            total_retries += retries_used

            if response is not None:
                self._record_success(slot_num)
                attempts.append(
                    ProviderAttemptRecord(
                        slot=slot_num,
                        provider=slot_cfg.provider,
                        model=slot_cfg.model,
                        priority=slot_cfg.priority,
                        attempt_number=len(attempts) + 1,
                        status="success",
                        retry_count=retries_used,
                        latency_ms=slot_ms,
                    )
                )
                total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                return LLMRouterResult(
                    success=True,
                    content=response.content,
                    parsed_json=response.parsed_json,
                    response=response,
                    routing=RoutingMetadata(
                        selected_slot=slot_num,
                        selected_provider=slot_cfg.provider,
                        selected_model=slot_cfg.model,
                        attempted_providers=attempted_providers,
                        attempted_models=attempted_models,
                        attempts=attempts,
                        fallback_count=failed_attempts_before_resolution,
                        total_retry_count=total_retries,
                        total_latency_ms=total_ms,
                        sanitized_error_categories=list(dict.fromkeys(error_categories)),
                        fallback_enabled=cfg.fallback_enabled,
                        success=True,
                    ),
                )

            assert slot_err is not None
            self._record_failure(slot_num, slot_err, cfg, self._clock())
            last_error = slot_err
            error_categories.append(slot_err.category)
            failed_attempts_before_resolution += 1
            attempts.append(
                ProviderAttemptRecord(
                    slot=slot_num,
                    provider=slot_cfg.provider,
                    model=slot_cfg.model,
                    priority=slot_cfg.priority,
                    attempt_number=len(attempts) + 1,
                    status="failed",
                    error_category=slot_err.category,
                    error_code=slot_err.code,
                    error_message=sanitize_error_text(slot_err.message, secrets),
                    fallback_eligible=slot_err.fallback_eligible,
                    retry_count=retries_used,
                    latency_ms=slot_ms,
                )
            )
            logger.warning(
                "LLM slot %s (%s/%s) failed [%s]: %s",
                slot_num,
                slot_cfg.provider,
                slot_cfg.model,
                slot_err.category,
                sanitize_error_text(slot_err.message, secrets),
            )
            if not cfg.fallback_enabled or not slot_err.fallback_eligible:
                break

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        final_cat = last_error.category if last_error is not None else "configuration_error"
        final_msg = (
            sanitize_error_text(last_error.message, secrets)
            if last_error is not None
            else "No configured LLM provider slots were enabled or available."
        )
        routing = RoutingMetadata(
            attempted_providers=attempted_providers,
            attempted_models=attempted_models,
            attempts=attempts,
            fallback_count=max(0, failed_attempts_before_resolution - 1) if attempts else 0,
            total_retry_count=total_retries,
            total_latency_ms=total_ms,
            sanitized_error_categories=list(dict.fromkeys(error_categories)),
            fallback_enabled=cfg.fallback_enabled,
            success=False,
            final_error_category=final_cat,
            final_error_message=final_msg,
        )
        if raise_on_failure:
            raise LLMAllProvidersFailedError(final_msg, routing_metadata=routing)
        return LLMRouterResult(success=False, routing=routing)
