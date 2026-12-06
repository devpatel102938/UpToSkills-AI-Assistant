"""
Phase 9 Live Provider Connectivity & Pipeline Smoke Script.

Tests the configured 4-slot multi-provider LLM router independently using the
actual Phase 9 `ProviderFactory`, `FallbackLLMRouter`, `EvidenceEvaluator`, and
`ContextBuilder` classes:
- Slot 1 (Primary): OpenRouter `nvidia/nemotron-3.5-super-vl:free` (`openai_compatible`)
- Slot 2 (Fallback 1): OpenRouter `nvidia/nemotron-3.5-lightning:free` (`openai_compatible`)
- Slot 3 (Fallback 2): OpenRouter `inclusionai/ling-3.2-flash:free` (`openai_compatible`)
- Slot 4 (Fallback 3): OpenRouter `particle-ai/particle-1:free` (`openai_compatible`)

Safety & Cost Controls:
- Default execution (without `--live`) runs offline config diagnostics and a mocked
  end-to-end smoke check without making network calls or consuming API quota.
- Real network calls require explicit `--live`.
- `--only-slot N --live` probes ONLY Slot N (`1..4`) without calling other slots.
- `--test-live-fallback --live` stubs Slot 1 with a retryable transient failure
  in memory and exercises live `FallbackLLMRouter` failover across configured
  fallback Slots 2-4 in priority order.
- Never prints or logs API keys, authorization headers, or raw secret strings.

Usage:
    python backend/scripts/phase9_live_smoke.py
    python backend/scripts/phase9_live_smoke.py --live
    python backend/scripts/phase9_live_smoke.py --live --only-slot 4
    python backend/scripts/phase9_live_smoke.py --live --test-live-fallback
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from pydantic import SecretStr

# Ensure repository root is importable when invoked as a script from any cwd
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.config import LLM_SLOT_COUNT, load_environment
from backend.llm import (
    BaseLLMProviderAdapter,
    FallbackLLMRouter,
    LLMGenerationRequest,
    LLMMessage,
    LLMProviderResponse,
    LLMProviderSlotConfig,
    LLMRoutingConfig,
    LLMTransientError,
    ProviderFactory,
    classify_provider_exception,
    load_llm_routing_config,
    sanitize_error_text,
)
from backend.retrieval import (
    ContextBuilder,
    EvidenceEvaluator,
    PlatformChunkEvidence,
    RetrievalResult,
)

_FALLBACK_ELIGIBLE_ERROR_CATEGORIES = frozenset(
    {
        "transient_error",
        "rate_limit_error",
        "quota_exhausted",
        "configuration_error",
        "authentication_error",
        "malformed_response",
        "cooldown_active",
        "circuit_open",
    }
)
_PRECEDING_FAILURE_STATUSES = frozenset(
    {"failed", "skipped_unconfigured", "skipped_cooldown", "skipped_circuit_open"}
)
_CAPACITY_BLOCKER_CATEGORIES = frozenset(
    {
        "rate_limit_error",
        "quota_exhausted",
        "transient_error",
        "cooldown_active",
        "circuit_open",
    }
)
_CAPACITY_BLOCKER_RE = re.compile(
    r"\b(?:429|502|503|504)\b|rate[\s_-]?limit|too many requests|service unavailable|gateway timeout|overloaded|capacity|temporarily unavailable|free-models-per",
    re.IGNORECASE,
)


class _FailingTransientPrimaryAdapter(BaseLLMProviderAdapter):
    """In-memory Slot 1 test stub deliberately raising a retryable transient error."""

    def __init__(self, slot_config: LLMProviderSlotConfig) -> None:
        super().__init__(slot_config)
        self.calls = 0

    def generate(self, request: LLMGenerationRequest) -> LLMProviderResponse:
        self.calls += 1
        raise LLMTransientError(
            "Simulated Slot 1 primary transient error for live fallback verification.",
            code="SIMULATED_TRANSIENT_ERROR",
            provider=self.provider_name,
            model=self.model_name,
            slot=self.slot_config.slot,
            status_code=503,
            retryable=True,
            fallback_eligible=True,
        )


def _collect_secrets(cfg: LLMRoutingConfig) -> Tuple[str, ...]:
    secrets: List[str] = []
    for slot in cfg.slots:
        if slot.api_key is not None:
            raw = slot.api_key.get_secret_value().strip()
            if raw:
                secrets.append(raw)
    return tuple(secrets)


def _check_sdk_status() -> Dict[str, bool]:
    status: Dict[str, bool] = {}
    for module_name in ("httpx", "openai", "google.genai"):
        try:
            importlib.import_module(module_name)
            status[module_name] = True
        except ImportError:
            status[module_name] = False
    return status


def _build_smoke_request(*, timeout_seconds: float, max_tokens: int) -> LLMGenerationRequest:
    return LLMGenerationRequest(
        messages=[
            LLMMessage(
                role="system",
                content="You are verifying connectivity. Respond briefly in plain text or JSON.",
            ),
            LLMMessage(role="user", content="Reply with ONLY the word: OK"),
        ],
        response_format="text",
        max_tokens=max_tokens,
        temperature=0.0,
        timeout_seconds=timeout_seconds,
    )


def _build_controlled_retrieval_fixture() -> RetrievalResult:
    """Builds an isolated in-memory Phase 8 RetrievalResult fixture (no DB writes)."""
    return RetrievalResult(
        query="Where do I find assigned tasks in InternOps?",
        normalized_query="Where do I find assigned tasks in InternOps?",
        retrieval_scope="platform_knowledge_base",
        retrieval_success=True,
        platform_results=[
            PlatformChunkEvidence(
                collection="uptoskills_kb_v0_4",
                record_id="INTERNOPS-TASKS-001",
                chunk_id="INTERNOPS-TASKS-001_0",
                title="InternOps Task Board",
                product_key="internops",
                product_name="InternOps Portal",
                section="Features",
                source_url="/internops/tasks",
                verification_level="verified",
                route_only=False,
                interactions_pending=False,
                content="InternOps Task Board lists assigned tasks, deadlines, and status filters.",
                distance=0.25,
                similarity=0.75,
                rank=1,
            )
        ],
        total_results=1,
        platform_search_executed=True,
    )


def _probe_single_slot(
    slot_cfg: LLMProviderSlotConfig,
    factory: ProviderFactory,
    request: LLMGenerationRequest,
    secrets: Tuple[str, ...],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        adapter = factory.create(slot_cfg)
        response = adapter.generate(request)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        preview = sanitize_error_text(response.content.strip(), secrets).replace("\n", " ")[:180]
        return {
            "slot": slot_cfg.slot,
            "provider": slot_cfg.provider,
            "model": slot_cfg.model,
            "success": True,
            "response_preview": preview or "<empty response body>",
            "latency_ms": response.latency_ms or elapsed_ms,
            "error_category": None,
            "error_code": None,
            "error_detail": None,
        }
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        norm = classify_provider_exception(
            exc,
            provider=slot_cfg.provider or f"slot_{slot_cfg.slot}",
            model=slot_cfg.model,
            slot=slot_cfg.slot,
            extra_secrets=secrets,
        )
        return {
            "slot": slot_cfg.slot,
            "provider": slot_cfg.provider,
            "model": slot_cfg.model,
            "success": False,
            "response_preview": None,
            "latency_ms": elapsed_ms,
            "error_category": norm.category,
            "error_code": norm.code,
            "error_detail": sanitize_error_text(norm.message, secrets),
        }


def _run_offline_mock_smoke() -> int:
    cfg = LLMRoutingConfig(
        fallback_enabled=True,
        slots=[
            LLMProviderSlotConfig(
                slot=1,
                provider="mock",
                model="nvidia/nemotron-3.5-super-vl:free",
                base_url="https://openrouter.ai/api/v1",
                api_key=SecretStr("mock-openrouter-secret"),
                priority=1,
                provider_options={
                    "mock_handler": lambda req, s: json.dumps(
                        {
                            "evaluations": [
                                {
                                    "evidence_id": "EVID-KB-1-INTERNOPS-TASKS-001_0",
                                    "relevance_label": "HIGHLY_RELEVANT",
                                    "relevance_score": 0.92,
                                    "explanation": "Mock verification confirms InternOps Tasks relevance.",
                                }
                            ]
                        }
                    )
                },
            ),
            LLMProviderSlotConfig(
                slot=2,
                provider="mock",
                model="nvidia/nemotron-3.5-lightning:free",
                base_url="https://openrouter.ai/api/v1",
                api_key=SecretStr("mock-openrouter-secret"),
                priority=2,
                supports_json_mode=False,
                provider_options={"mock_handler": lambda req, s: json.dumps({"evaluations": []})},
            ),
            LLMProviderSlotConfig(
                slot=3,
                provider="mock",
                model="inclusionai/ling-3.2-flash:free",
                base_url="https://openrouter.ai/api/v1",
                api_key=SecretStr("mock-openrouter-secret"),
                priority=3,
                provider_options={"mock_handler": lambda req, s: json.dumps({"evaluations": []})},
            ),
            LLMProviderSlotConfig(
                slot=4,
                provider="mock",
                model="particle-ai/particle-1:free",
                base_url="https://openrouter.ai/api/v1",
                api_key=SecretStr("mock-openrouter-secret"),
                priority=4,
                provider_options={"mock_handler": lambda req, s: json.dumps({"evaluations": []})},
            ),
        ],
    )
    router = FallbackLLMRouter(config=cfg)
    sample_retrieval = _build_controlled_retrieval_fixture()
    eval_res = EvidenceEvaluator(llm_router=router, enable_llm_evaluation=True).evaluate(sample_retrieval)
    bundle = ContextBuilder().build(eval_res)
    print(
        json.dumps(
            {
                "mode": "offline_dry_run",
                "note": "No live API calls made. Pass --live to execute real provider calls.",
                "evaluation_success": eval_res.evaluation_success,
                "selected_provider": eval_res.evaluation_provider,
                "selected_model": eval_res.evaluation_model,
                "context_success": bundle.success,
                "evidence_count": bundle.evidence_count,
                "citations": [c.record_id for c in bundle.citation_map],
            },
            indent=2,
        )
    )
    return 0 if (eval_res.evaluation_success and bundle.success) else 1


def _run_live_smoke(
    *,
    timeout_seconds: float,
    max_tokens: int,
    only_slot: Optional[int] = None,
) -> int:
    load_environment()
    cfg = load_llm_routing_config()
    secrets = _collect_secrets(cfg)
    factory = ProviderFactory()
    request = _build_smoke_request(timeout_seconds=timeout_seconds, max_tokens=max_tokens)

    target_slots = [
        s for s in cfg.ordered_slots() if (only_slot is None or s.slot == only_slot)
    ]
    probe_results: List[Dict[str, Any]] = [
        _probe_single_slot(slot_cfg, factory, request, secrets) for slot_cfg in target_slots
    ]

    if only_slot is not None:
        report: Dict[str, Any] = {
            "mode": f"live_only_slot_{only_slot}",
            "sdk_availability": _check_sdk_status(),
            "slot_probes": probe_results,
        }
        print(json.dumps(report, indent=2))
        return 0 if (probe_results and all(item["success"] for item in probe_results)) else 1

    # Full four-slot smoke also exercises Phase 9 RetrievalResult -> EvidenceEvaluator -> ContextBuilder
    router = FallbackLLMRouter(config=cfg)
    sample_retrieval = _build_controlled_retrieval_fixture()
    eval_res = EvidenceEvaluator(llm_router=router, enable_llm_evaluation=True).evaluate(sample_retrieval)
    bundle = ContextBuilder().build(eval_res)

    routing_summary: Optional[Dict[str, Any]] = None
    if eval_res.routing_metadata is not None:
        routing_summary = json.loads(
            sanitize_error_text(eval_res.routing_metadata.model_dump_json(), secrets)
        )

    report = {
        "mode": "live",
        "sdk_availability": _check_sdk_status(),
        "slot_probes": probe_results,
        "live_phase9_pipeline": {
            "evaluation_success": eval_res.evaluation_success,
            "degraded_mode": eval_res.degraded_mode,
            "llm_used": eval_res.llm_used,
            "selected_provider": eval_res.evaluation_provider,
            "selected_model": eval_res.evaluation_model,
            "evaluation_latency_ms": eval_res.evaluation_latency_ms,
            "context_success": bundle.success,
            "evidence_count": bundle.evidence_count,
            "citations": [c.record_id or c.document_id for c in bundle.citation_map],
            "routing_metadata": routing_summary,
        },
    }
    print(json.dumps(report, indent=2))
    all_slots_ok = all(item["success"] for item in probe_results)
    return 0 if (all_slots_ok and eval_res.evaluation_success and bundle.success) else 1


def _format_attempt_reports(attempts: Sequence[Any], secrets: Tuple[str, ...]) -> List[Dict[str, Any]]:
    """Builds secret-free per-slot attempt telemetry entries from router metadata."""
    return [
        {
            "attempt_number": a.attempt_number,
            "slot": a.slot,
            "priority": a.priority,
            "provider": a.provider,
            "model": a.model,
            "result": a.status,
            "error_category": sanitize_error_text(a.error_category, secrets) if a.error_category else None,
            "error_code": a.error_code,
            "fallback_eligible": a.fallback_eligible,
            "retry_count": a.retry_count,
            "latency_ms": a.latency_ms,
            "error_message": sanitize_error_text(a.error_message, secrets) if a.error_message else None,
        }
        for a in attempts
    ]


def evaluate_live_fallback_outcome(
    *,
    in_mem_cfg: LLMRoutingConfig,
    eval_res: Any,
    bundle: Any,
    stub_slot1_calls: int,
    secrets: Tuple[str, ...] = (),
) -> Dict[str, Any]:
    """
    Evaluates a four-slot live fallback run cleanly against routing metadata,
    preceding-attempt fallback eligibility, Phase 9 evaluation/context outcomes,
    and external capacity blockers vs implementation failures.
    """
    slot_map = {s.slot: s for s in in_mem_cfg.slots}
    routing = eval_res.routing_metadata
    attempts = list(routing.attempts) if routing is not None else []
    attempted_slots = _format_attempt_reports(attempts, secrets)

    slot1_attempt = next((a for a in attempts if a.slot == 1), None)
    slot1_failed_as_stub = (
        slot1_attempt is not None
        and slot1_attempt.status == "failed"
        and stub_slot1_calls >= 1
    )

    selected_slot = routing.selected_slot if routing is not None else None
    selected_idx = next(
        (
            idx
            for idx, a in enumerate(attempts)
            if selected_slot is not None and a.slot == selected_slot and a.status == "success"
        ),
        None,
    )
    selected_attempt = attempts[selected_idx] if selected_idx is not None else None
    selected_cfg = slot_map.get(selected_slot) if selected_slot is not None else None

    preceding_failed = (
        [a for a in attempts[:selected_idx] if a.status != "skipped_disabled"]
        if selected_idx is not None
        else [a for a in attempts if a.status != "skipped_disabled"]
    )
    all_preceding_fallback_eligible = bool(preceding_failed) and all(
        a.status in _PRECEDING_FAILURE_STATUSES
        and (a.fallback_eligible is True)
        and (a.error_category in _FALLBACK_ELIGIBLE_ERROR_CATEGORIES)
        for a in preceding_failed
    )

    routing_succeeded = bool(
        routing is not None
        and routing.success is True
        and selected_slot in (2, 3, 4)
        and selected_attempt is not None
        and selected_cfg is not None
        and selected_cfg.enabled
        and routing.selected_provider == selected_cfg.provider
        and routing.selected_model == selected_cfg.model
        and all_preceding_fallback_eligible
        and routing.fallback_count == len(preceding_failed)
    )
    pipeline_verified = bool(
        eval_res.evaluation_success is True
        and eval_res.llm_used is True
        and routing is not None
        and eval_res.evaluation_provider == routing.selected_provider
        and eval_res.evaluation_model == routing.selected_model
        and bundle.success is True
        and bundle.evidence_count >= 1
    )
    passed = bool(slot1_failed_as_stub and routing_succeeded and pipeline_verified)

    fallback_attempts = [a for a in attempts if a.slot in (2, 3, 4)]
    non_disabled_fallback_attempts = [a for a in fallback_attempts if a.status != "skipped_disabled"]

    if passed:
        status = "PASS"
        status_reason = (
            f"Live fallback succeeded on Slot {selected_slot} "
            f"({routing.selected_provider}/{routing.selected_model}) after "
            f"{routing.fallback_count} fallback-eligible failure(s)."
        )
    elif not slot1_failed_as_stub or routing is None:
        status = "FAIL"
        status_reason = "Slot 1 primary failure stub did not execute and fail cleanly."
    elif routing.success is True:
        status = "FAIL"
        status_reason = (
            "Fallback router returned a response, but Phase 9/verification checks failed "
            "(evaluation/context/preceding-eligibility mismatch)."
        )
    elif not non_disabled_fallback_attempts:
        status = "FAIL"
        status_reason = "No enabled fallback slots (Slots 2-4) were attempted."
    elif any(a.status == "skipped_unconfigured" for a in non_disabled_fallback_attempts):
        status = "FAIL"
        status_reason = "One or more fallback slots (Slots 2-4) were unconfigured (missing credentials or model)."
    elif all(
        a.status in ("failed", "skipped_cooldown", "skipped_circuit_open")
        and a.fallback_eligible is not False
        and (
            a.error_category in _CAPACITY_BLOCKER_CATEGORIES
            or _CAPACITY_BLOCKER_RE.search(a.error_message or "")
        )
        for a in non_disabled_fallback_attempts
    ):
        categories = ", ".join(
            dict.fromkeys((a.error_category or "capacity_error") for a in non_disabled_fallback_attempts)
        )
        status = "BLOCKED"
        status_reason = (
            f"All attempted fallback slots (2-4) were blocked by upstream rate limits or "
            f"temporary provider capacity ({categories})."
        )
    else:
        categories = ", ".join(
            dict.fromkeys((a.error_category or "unknown_error") for a in non_disabled_fallback_attempts)
        )
        status = "FAIL"
        status_reason = f"Fallback slots (2-4) failed with non-capacity error(s): {categories}."

    routing_summary = (
        json.loads(sanitize_error_text(routing.model_dump_json(), secrets))
        if routing is not None
        else None
    )

    return {
        "mode": "live_fallback_test",
        "status": status,
        "status_reason": status_reason,
        "sdk_availability": _check_sdk_status(),
        "slot1_stub_calls": stub_slot1_calls,
        "configured_fallback_slots": [
            {
                "slot": s.slot,
                "priority": s.priority,
                "provider": s.provider,
                "model": s.model,
                "enabled": s.enabled,
                "is_configured": s.is_configured,
            }
            for s in in_mem_cfg.ordered_slots()
            if s.slot != 1
        ],
        "attempted_slots": attempted_slots,
        "preceding_failed_attempts_count": len(preceding_failed),
        "all_preceding_failed_fallback_eligible": all_preceding_fallback_eligible,
        "evaluation_success": eval_res.evaluation_success,
        "degraded_mode": eval_res.degraded_mode,
        "llm_used": eval_res.llm_used,
        "selected_slot": selected_slot,
        "selected_provider": eval_res.evaluation_provider,
        "selected_model": eval_res.evaluation_model,
        "fallback_count": routing.fallback_count if routing else None,
        "context_success": bundle.success,
        "evidence_count": bundle.evidence_count,
        "citations": [c.record_id or c.document_id for c in bundle.citation_map],
        "routing_metadata": routing_summary,
        "errors": [
            {
                "code": e.code,
                "stage": e.stage,
                "category": e.category,
                "message": sanitize_error_text(e.message, secrets),
            }
            for e in eval_res.errors
        ],
    }


def _run_live_fallback_test(
    *,
    timeout_seconds: float,
    max_tokens: int = 64,
    config_override: Optional[LLMRoutingConfig] = None,
    fallback_adapter_overrides: Optional[Dict[int, BaseLLMProviderAdapter]] = None,
    sleep_fn: Optional[Any] = None,
    output_fn: Optional[Any] = None,
) -> int:
    """
    Tests live four-slot fallback: Slot 1 uses an in-memory retryable failure stub
    while Slots 2-4 execute in configured priority order via `FallbackLLMRouter`
    against a controlled Phase 9 retrieval fixture.
    """
    if config_override is None:
        load_environment()
        cfg = load_llm_routing_config()
    else:
        cfg = config_override

    secrets = _collect_secrets(cfg)
    slot_map = {s.slot: s for s in cfg.slots}
    slot1_cfg = slot_map.get(1)
    fallback_slots = sorted(
        (s for s in cfg.slots if s.slot != 1),
        key=lambda s: (s.priority, s.slot),
    )
    emit = output_fn or print

    if slot1_cfg is None or not fallback_slots:
        emit(
            json.dumps(
                {
                    "mode": "live_fallback_test",
                    "status": "FAIL",
                    "status_reason": "Expected Slot 1 and at least one configured fallback slot (Slots 2-4).",
                },
                indent=2,
            )
        )
        return 1

    # Preserve Slots 2-4 in configured priority order while keeping Slot 1 first as the retryable stub.
    # Bound fallback slots to max_retries=0 in memory for this smoke check only (at most 1 request/slot).
    in_mem_slots = [slot1_cfg.model_copy(update={"priority": 1, "max_retries": 1, "enabled": True})]
    for fallback_slot in fallback_slots:
        slot_updates: Dict[str, Any] = {"timeout_seconds": timeout_seconds}
        if fallback_slot.slot in (2, 3, 4):
            slot_updates["max_retries"] = 0
        in_mem_slots.append(fallback_slot.model_copy(update=slot_updates))

    in_mem_cfg = LLMRoutingConfig(
        fallback_enabled=True,
        cooldown_seconds=cfg.cooldown_seconds,
        circuit_breaker_threshold=cfg.circuit_breaker_threshold,
        retry_base_delay_seconds=0.2 if sleep_fn is None else cfg.retry_base_delay_seconds,
        retry_max_delay_seconds=1.0 if sleep_fn is None else cfg.retry_max_delay_seconds,
        slots=in_mem_slots,
    )

    stub_slot1 = _FailingTransientPrimaryAdapter(in_mem_cfg.slots[0])
    overrides: Dict[int, BaseLLMProviderAdapter] = dict(fallback_adapter_overrides or {})
    overrides[1] = stub_slot1
    factory = ProviderFactory(adapter_overrides=overrides)
    router = FallbackLLMRouter(config=in_mem_cfg, factory=factory, sleep_fn=sleep_fn)

    fixture = _build_controlled_retrieval_fixture()
    eval_res = EvidenceEvaluator(llm_router=router, enable_llm_evaluation=True).evaluate(fixture)
    bundle = ContextBuilder().build(eval_res)

    report = evaluate_live_fallback_outcome(
        in_mem_cfg=in_mem_cfg,
        eval_res=eval_res,
        bundle=bundle,
        stub_slot1_calls=stub_slot1.calls,
        secrets=secrets,
    )
    emit(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASS" else 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 9 Live Provider & Pipeline Smoke Script")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Execute real network API calls using .env credentials (disabled by default).",
    )
    parser.add_argument(
        "--only-slot",
        type=int,
        choices=tuple(range(1, LLM_SLOT_COUNT + 1)),
        default=None,
        help="Probe only the specified slot (1-4, e.g. `--live --only-slot 4` to test Slot 4 without calling other slots).",
    )
    parser.add_argument(
        "--test-live-fallback",
        action="store_true",
        help="Stub Slot 1 with a retryable error and verify live FallbackLLMRouter failover across configured Slots 2-4 in priority order (requires --live).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Bounded request timeout in seconds for live probes (default: 15.0).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=64,
        help="Bounded output token cap for live connectivity probes (default: 64).",
    )
    args = parser.parse_args(argv)

    load_environment()
    safe_summary = load_llm_routing_config().to_safe_dict()
    print("=== Safe Four-Slot Configuration (Secrets Redacted) ===")
    print(json.dumps({"sdk_availability": _check_sdk_status(), "config": safe_summary}, indent=2))

    if (args.only_slot is not None or args.test_live_fallback) and not args.live:
        print(
            json.dumps(
                {
                    "error": "OPT_IN_REQUIRED",
                    "message": "Real provider calls are opt-in. Pass `--live` alongside `--only-slot` or `--test-live-fallback`.",
                },
                indent=2,
            )
        )
        return 1

    if not args.live:
        return _run_offline_mock_smoke()

    if args.test_live_fallback:
        return _run_live_fallback_test(timeout_seconds=args.timeout, max_tokens=args.max_tokens)

    return _run_live_smoke(
        timeout_seconds=args.timeout,
        max_tokens=args.max_tokens,
        only_slot=args.only_slot,
    )


if __name__ == "__main__":
    raise SystemExit(main())
