"""
Offline mocked unit tests for `backend/scripts/phase9_live_smoke.py`
four-slot live fallback verification (`_run_live_fallback_test` and
`evaluate_live_fallback_outcome`).

Runs completely offline using `httpx.MockTransport` and mock adapters
without making real API calls or modifying `.env`, datasets, or vector stores.
"""

from __future__ import annotations

import json
from typing import Dict, List
import httpx
from pydantic import SecretStr

from backend.llm import (
    BaseLLMProviderAdapter,
    LLMGenerationRequest,
    LLMProviderResponse,
    LLMProviderSlotConfig,
    LLMRoutingConfig,
    ProviderAttemptRecord,
    RoutingMetadata,
)
from backend.retrieval import ContextBuilder, EvaluatedEvidence, EvidenceEvaluationResult
from backend.scripts import phase9_live_smoke as smoke


def _four_slot_openrouter_config(
    *,
    priorities: Dict[int, int] | None = None,
    max_retries: int = 1,
) -> LLMRoutingConfig:
    prio = priorities or {1: 1, 2: 2, 3: 3, 4: 4}
    return LLMRoutingConfig(
        fallback_enabled=True,
        cooldown_seconds=30.0,
        circuit_breaker_threshold=3,
        retry_base_delay_seconds=0.0,
        retry_max_delay_seconds=0.0,
        slots=[
            LLMProviderSlotConfig(
                slot=1,
                provider="openai_compatible",
                model="nvidia/nemotron-3.5-super-vl:free",
                base_url="https://openrouter.ai/api/v1",
                api_key=SecretStr("sk-or-v1-mocksharedsecret2222"),
                priority=prio[1],
                max_retries=max_retries,
                supports_json_mode=True,
            ),
            LLMProviderSlotConfig(
                slot=2,
                provider="openai_compatible",
                model="nvidia/nemotron-3.5-lightning:free",
                base_url="https://openrouter.ai/api/v1",
                api_key=SecretStr("sk-or-v1-mocksharedsecret2222"),
                priority=prio[2],
                max_retries=max_retries,
                supports_json_mode=False,
            ),
            LLMProviderSlotConfig(
                slot=3,
                provider="openai_compatible",
                model="inclusionai/ling-3.2-flash:free",
                base_url="https://openrouter.ai/api/v1",
                api_key=SecretStr("sk-or-v1-mocksharedsecret2222"),
                priority=prio[3],
                max_retries=max_retries,
                supports_json_mode=True,
            ),
            LLMProviderSlotConfig(
                slot=4,
                provider="openai_compatible",
                model="particle-ai/particle-1:free",
                base_url="https://openrouter.ai/api/v1",
                api_key=SecretStr("sk-or-v1-mocksharedsecret2222"),
                priority=prio[4],
                max_retries=max_retries,
                supports_json_mode=True,
            ),
        ],
    )


def _eval_json_payload() -> str:
    return json.dumps(
        {
            "evaluations": [
                {
                    "evidence_id": "EVID-KB-1-INTERNOPS-TASKS-001_0",
                    "relevance_label": "HIGHLY_RELEVANT",
                    "relevance_score": 0.91,
                    "explanation": "Matches InternOps task board guidance.",
                }
            ]
        }
    )


class _StubMockAdapter(BaseLLMProviderAdapter):
    def __init__(self, slot_config: LLMProviderSlotConfig, handler) -> None:
        super().__init__(slot_config)
        self._handler = handler

    def generate(self, request: LLMGenerationRequest) -> LLMProviderResponse:
        return self._handler(request, self.slot_config)


def test_live_fallback_slot2_succeeds():
    cfg = _four_slot_openrouter_config()
    captured: List[str] = []

    def slot2_ok(req: LLMGenerationRequest, s: LLMProviderSlotConfig) -> LLMProviderResponse:
        return LLMProviderResponse(
            provider=s.provider,
            model=s.model,
            content=_eval_json_payload(),
            parsed_json=json.loads(_eval_json_payload()),
        )

    def fail_if_called(req: LLMGenerationRequest, s: LLMProviderSlotConfig) -> LLMProviderResponse:
        raise AssertionError(f"Slot {s.slot} must not be invoked when Slot 2 succeeds")

    overrides = {
        2: _StubMockAdapter(cfg.slots[1], slot2_ok),
        3: _StubMockAdapter(cfg.slots[2], fail_if_called),
        4: _StubMockAdapter(cfg.slots[3], fail_if_called),
    }

    rc = smoke._run_live_fallback_test(
        timeout_seconds=10.0,
        config_override=cfg,
        fallback_adapter_overrides=overrides,
        sleep_fn=lambda _: None,
        output_fn=captured.append,
    )
    assert rc == 0
    report = json.loads("\n".join(captured))
    assert report["status"] == "PASS"
    assert report["selected_slot"] == 2
    assert report["selected_provider"] == "openai_compatible"
    assert report["selected_model"] == "nvidia/nemotron-3.5-lightning:free"
    assert report["fallback_count"] == 1
    assert report["evaluation_success"] is True
    assert report["context_success"] is True
    assert report["evidence_count"] >= 1
    assert report["all_preceding_failed_fallback_eligible"] is True
    assert [a["slot"] for a in report["attempted_slots"]] == [1, 2]
    assert report["attempted_slots"][0]["result"] == "failed"
    assert report["attempted_slots"][0]["error_category"] == "transient_error"
    assert report["attempted_slots"][0]["fallback_eligible"] is True
    assert report["attempted_slots"][1]["result"] == "success"
    assert "sk-or-v1-mocksharedsecret2222" not in "\n".join(captured)


def test_live_fallback_slots_2_and_3_return_429_slot4_succeeds(monkeypatch):
    from backend.llm import load_llm_routing_config

    before_prod_retries = [s.max_retries for s in load_llm_routing_config().slots]
    cfg = _four_slot_openrouter_config(max_retries=2)
    monkeypatch.setattr("backend.llm.provider_factory._optional_import", lambda name: None)

    seen_models: List[str] = []
    orig_httpx_client = httpx.Client

    def _dispatch(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        model = payload["model"]
        seen_models.append(model)
        assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
        assert request.headers.get("authorization") == "Bearer sk-or-v1-mocksharedsecret2222"

        if model in (
            "nvidia/nemotron-3.5-lightning:free",
            "inclusionai/ling-3.2-flash:free",
        ):
            return httpx.Response(
                429,
                json={
                    "error": {
                        "message": f"{model} is temporarily rate-limited upstream (Bearer sk-or-v1-mocksharedsecret2222).",
                        "code": 429,
                    }
                },
            )
        if model == "particle-ai/particle-1:free":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"content": _eval_json_payload()},
                            "finish_reason": "stop",
                        }
                    ]
                },
            )
        raise AssertionError(f"Unexpected model called: {model}")

    transport = httpx.MockTransport(_dispatch)
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *a, **kw: orig_httpx_client(*a, **{**kw, "transport": transport}),
    )

    captured: List[str] = []
    rc = smoke._run_live_fallback_test(
        timeout_seconds=10.0,
        config_override=cfg,
        sleep_fn=lambda _: None,
        output_fn=captured.append,
    )
    assert rc == 0
    report = json.loads("\n".join(captured))
    assert report["status"] == "PASS"
    assert report["selected_slot"] == 4
    assert report["selected_provider"] == "openai_compatible"
    assert report["selected_model"] == "particle-ai/particle-1:free"
    assert report["fallback_count"] == 3
    assert report["preceding_failed_attempts_count"] == 3
    assert report["all_preceding_failed_fallback_eligible"] is True
    assert report["evaluation_success"] is True
    assert report["context_success"] is True
    assert report["evidence_count"] >= 1
    assert [a["slot"] for a in report["attempted_slots"]] == [1, 2, 3, 4]
    assert report["attempted_slots"][1]["error_category"] == "rate_limit_error"
    assert report["attempted_slots"][2]["error_category"] == "rate_limit_error"
    assert report["attempted_slots"][1]["fallback_eligible"] is True
    assert report["attempted_slots"][2]["fallback_eligible"] is True
    assert report["attempted_slots"][3]["result"] == "success"
    assert report["attempted_slots"][0]["retry_count"] == 1
    assert all(a["retry_count"] == 0 for a in report["attempted_slots"][1:])
    assert "sk-or-v1-mocksharedsecret2222" not in "\n".join(captured)
    # Smoke-only max_retries=0 guarantees at most 1 request per fallback provider even when production config uses max_retries=2
    assert seen_models == [
        "nvidia/nemotron-3.5-lightning:free",
        "inclusionai/ling-3.2-flash:free",
        "particle-ai/particle-1:free",
    ]
    # Actual loaded/passed configuration remains completely unmutated
    from backend.llm import load_llm_routing_config

    assert [s.max_retries for s in cfg.slots] == [2, 2, 2, 2]
    assert [s.max_retries for s in load_llm_routing_config().slots] == before_prod_retries

    # Also verify custom fallback priority ordering is preserved (Slot 3 runs before Slot 2)
    cfg_reordered = _four_slot_openrouter_config(priorities={1: 4, 2: 3, 3: 1, 4: 2}, max_retries=0)
    captured_reordered: List[str] = []
    rc_reordered = smoke._run_live_fallback_test(
        timeout_seconds=10.0,
        config_override=cfg_reordered,
        sleep_fn=lambda _: None,
        output_fn=captured_reordered.append,
    )
    assert rc_reordered == 0
    rep_reordered = json.loads("\n".join(captured_reordered))
    assert [a["slot"] for a in rep_reordered["attempted_slots"]] == [1, 3, 4]
    assert rep_reordered["selected_slot"] == 4
    assert rep_reordered["fallback_count"] == 2


def test_live_fallback_slot3_succeeds():
    from backend.llm import LLMRateLimitError

    cfg = _four_slot_openrouter_config(max_retries=0)
    captured: List[str] = []

    def slot2_429(req: LLMGenerationRequest, s: LLMProviderSlotConfig) -> LLMProviderResponse:
        raise LLMRateLimitError("Upstream 429 rate limit on Lightning", status_code=429)

    def slot3_ok(req: LLMGenerationRequest, s: LLMProviderSlotConfig) -> LLMProviderResponse:
        return LLMProviderResponse(
            provider=s.provider,
            model=s.model,
            content=_eval_json_payload(),
            parsed_json=json.loads(_eval_json_payload()),
        )

    def fail_if_called(req: LLMGenerationRequest, s: LLMProviderSlotConfig) -> LLMProviderResponse:
        raise AssertionError(f"Slot {s.slot} must not be invoked when Slot 3 succeeds")

    overrides = {
        2: _StubMockAdapter(cfg.slots[1], slot2_429),
        3: _StubMockAdapter(cfg.slots[2], slot3_ok),
        4: _StubMockAdapter(cfg.slots[3], fail_if_called),
    }

    rc = smoke._run_live_fallback_test(
        timeout_seconds=10.0,
        config_override=cfg,
        fallback_adapter_overrides=overrides,
        sleep_fn=lambda _: None,
        output_fn=captured.append,
    )
    assert rc == 0
    report = json.loads("\n".join(captured))
    assert report["status"] == "PASS"
    assert report["selected_slot"] == 3
    assert report["selected_model"] == "inclusionai/ling-3.2-flash:free"
    assert report["fallback_count"] == 2
    assert [a["slot"] for a in report["attempted_slots"]] == [1, 2, 3]


def test_live_fallback_all_fallback_slots_fail_blocked_vs_fail(monkeypatch):
    cfg = _four_slot_openrouter_config(max_retries=0)
    monkeypatch.setattr("backend.llm.provider_factory._optional_import", lambda name: None)
    orig_httpx_client = httpx.Client

    # Case A: All OpenRouter fallback slots hit upstream capacity (429 / 429 / 503) -> BLOCKED
    def _all_capacity_dispatch(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content.decode("utf-8"))["model"]
        if model in (
            "nvidia/nemotron-3.5-lightning:free",
            "inclusionai/ling-3.2-flash:free",
        ):
            return httpx.Response(429, json={"error": {"message": "Upstream 429 rate limit", "code": 429}})
        return httpx.Response(503, json={"error": {"message": "Upstream service unavailable", "code": 503}})

    t_blocked = httpx.MockTransport(_all_capacity_dispatch)
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *a, **kw: orig_httpx_client(*a, **{**kw, "transport": t_blocked}),
    )

    out_blocked: List[str] = []
    rc_blocked = smoke._run_live_fallback_test(
        timeout_seconds=10.0,
        config_override=cfg,
        sleep_fn=lambda _: None,
        output_fn=out_blocked.append,
    )
    assert rc_blocked == 1
    rep_blocked = json.loads("\n".join(out_blocked))
    assert rep_blocked["status"] == "BLOCKED"
    assert [a["slot"] for a in rep_blocked["attempted_slots"]] == [1, 2, 3, 4]
    assert [a["error_category"] for a in rep_blocked["attempted_slots"]] == [
        "transient_error",
        "rate_limit_error",
        "rate_limit_error",
        "transient_error",
    ]
    assert rep_blocked["evaluation_success"] is False
    assert rep_blocked["selected_slot"] is None

    # Case B: Slot 4 fails with non-capacity error (401 invalid credentials) -> FAIL (not BLOCKED)
    def _auth_failure_dispatch(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content.decode("utf-8"))["model"]
        if model == "particle-ai/particle-1:free":
            return httpx.Response(
                401,
                json={"error": {"message": "Invalid API key sk-or-v1-mocksharedsecret2222", "code": 401}},
            )
        return httpx.Response(429, json={"error": {"message": "Upstream 429 rate limit", "code": 429}})

    t_fail = httpx.MockTransport(_auth_failure_dispatch)
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *a, **kw: orig_httpx_client(*a, **{**kw, "transport": t_fail}),
    )

    out_fail: List[str] = []
    rc_fail = smoke._run_live_fallback_test(
        timeout_seconds=10.0,
        config_override=cfg,
        sleep_fn=lambda _: None,
        output_fn=out_fail.append,
    )
    assert rc_fail == 1
    rep_fail = json.loads("\n".join(out_fail))
    assert rep_fail["status"] == "FAIL"
    assert rep_fail["attempted_slots"][-1]["error_category"] == "authentication_error"
    assert "sk-or-v1-mocksharedsecret2222" not in "\n".join(out_fail)

    # Case C: Preceding failure NOT fallback-eligible fails verification even if a later slot succeeded
    fake_eval = EvidenceEvaluationResult(
        original_query="q",
        normalized_query="q",
        retrieval_scope="platform_knowledge_base",
        evaluated_items=[
            EvaluatedEvidence(
                evidence_id="EVID-KB-1-INTERNOPS-TASKS-001_0",
                source_type="platform_knowledge_base",
                collection="uptoskills_kb_v0_4",
                chunk_id="c1",
                record_id="INTERNOPS-TASKS-001",
                content="InternOps task board.",
                original_similarity=0.85,
                original_distance=0.15,
                original_rank=1,
                relevance_label="HIGHLY_RELEVANT",
                relevance_score=0.9,
            )
        ],
        evaluation_success=True,
        llm_used=True,
        evaluation_provider="openai_compatible",
        evaluation_model="particle-ai/particle-1:free",
        routing_metadata=RoutingMetadata(
            selected_slot=4,
            selected_provider="openai_compatible",
            selected_model="particle-ai/particle-1:free",
            fallback_count=2,
            success=True,
            attempts=[
                ProviderAttemptRecord(
                    slot=1,
                    provider="openai_compatible",
                    model="nvidia/nemotron-3.5-super-vl:free",
                    priority=1,
                    attempt_number=1,
                    status="failed",
                    error_category="transient_error",
                    fallback_eligible=True,
                ),
                ProviderAttemptRecord(
                    slot=2,
                    provider="openai_compatible",
                    model="nvidia/nemotron-3.5-lightning:free",
                    priority=2,
                    attempt_number=2,
                    status="failed",
                    error_category="validation_error",
                    fallback_eligible=False,
                ),
                ProviderAttemptRecord(
                    slot=4,
                    provider="openai_compatible",
                    model="particle-ai/particle-1:free",
                    priority=4,
                    attempt_number=3,
                    status="success",
                ),
            ],
        ),
    )
    fake_bundle = ContextBuilder().build(fake_eval)
    rep_ineligible = smoke.evaluate_live_fallback_outcome(
        in_mem_cfg=cfg,
        eval_res=fake_eval,
        bundle=fake_bundle,
        stub_slot1_calls=1,
    )
    assert rep_ineligible["all_preceding_failed_fallback_eligible"] is False
    assert rep_ineligible["status"] == "FAIL"
    assert smoke.main(["--only-slot", "4"]) == 1
