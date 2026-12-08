"""
Focused tests for the Four-Slot Multi-Provider Intelligent Fallback Router
(`backend/llm/`):
- Slot 1 (Primary): OpenRouter `nvidia/nemotron-3.5-super-vl:free` (`openai_compatible`, JSON mode on)
- Slot 2 (Fallback 1): OpenRouter `nvidia/nemotron-3.5-lightning:free` (`openai_compatible`, JSON mode off)
- Slot 3 (Fallback 2): OpenRouter `inclusionai/ling-3.2-flash:free` (`openai_compatible`, JSON mode on)
- Slot 4 (Fallback 3): OpenRouter `particle-ai/particle-1:free` (`openai_compatible`, JSON mode on)

Uses deterministic mock adapters, httpx.MockTransport, and fake clocks/sleep
without real API calls or exposing real secrets.
"""

from __future__ import annotations

import json
from typing import Any, List
import httpx
import pytest
from pydantic import SecretStr, ValidationError

from backend.llm import (
    FallbackLLMRouter,
    LLMAuthError,
    LLMConfigurationError,
    LLMGenerationRequest,
    LLMMalformedResponseError,
    LLMMessage,
    LLMProviderSlotConfig,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
    LLMRoutingConfig,
    LLMTransientError,
    ProviderFactory,
    classify_provider_exception,
    extract_json_payload,
    get_safe_llm_config_summary,
    load_llm_routing_config,
)


def _two_mock_slots(
    glm_handler: Any,
    gemini_handler: Any,
    *,
    max_retries: int = 1,
    glm_priority: int = 1,
    gemini_priority: int = 2,
) -> LLMRoutingConfig:
    return LLMRoutingConfig(
        fallback_enabled=True,
        cooldown_seconds=30.0,
        circuit_breaker_threshold=2,
        retry_base_delay_seconds=0.1,
        retry_max_delay_seconds=0.4,
        slots=[
            LLMProviderSlotConfig(
                slot=1,
                provider="mock",
                model="glm-4.5-flash",
                base_url="https://api.z.ai/api/paas/v4",
                api_key=SecretStr("zai-secret-glm-key-1111"),
                priority=glm_priority,
                max_retries=max_retries,
                provider_options={"mock_handler": glm_handler},
            ),
            LLMProviderSlotConfig(
                slot=2,
                provider="mock",
                model="gemini-3.8-flash",
                api_key=SecretStr("AIzaFakeSecretGeminiKey2222"),
                priority=gemini_priority,
                max_retries=max_retries,
                provider_options={"mock_handler": gemini_handler},
            ),
        ],
    )


def _sample_json_request() -> LLMGenerationRequest:
    return LLMGenerationRequest(
        messages=[
            LLMMessage(role="system", content="Return strict JSON."),
            LLMMessage(role="user", content="Evaluate evidence chunk 1."),
        ],
        response_format="json",
    )


def test_default_four_slot_config_shared_openrouter_and_priority_switching(monkeypatch):
    # Clear explicit env overrides first to verify built-in 4-slot OpenRouter defaults
    for var_name in (
        "OPENROUTER_API_KEY",
        "OPENROUTER_BASE_URL",
        "RAG_LLM_FALLBACK_ENABLED",
        "RAG_LLM_TIMEOUT_SECONDS",
        "RAG_LLM_MAX_RETRIES",
        "RAG_LLM_MAX_TOKENS",
        "RAG_LLM_TEMPERATURE",
        "RAG_LLM_COOLDOWN_SECONDS",
        "RAG_LLM_CIRCUIT_BREAKER_THRESHOLD",
    ):
        monkeypatch.delenv(var_name, raising=False)
    for slot in (1, 2, 3, 4):
        for suffix in (
            "PROVIDER",
            "MODEL",
            "API_KEY",
            "BASE_URL",
            "PRIORITY",
            "ENABLED",
            "TIMEOUT_SECONDS",
            "MAX_RETRIES",
            "MAX_TOKENS",
            "TEMPERATURE",
            "SUPPORTS_JSON",
            "REASONING_ENABLED",
            "REASONING_EFFORT",
            "REASONING_MAX_TOKENS",
            "REASONING_EXCLUDE",
        ):
            monkeypatch.delenv(f"RAG_LLM_{slot}_{suffix}", raising=False)

    default_cfg = load_llm_routing_config()
    assert len(default_cfg.slots) == 4
    ordered = default_cfg.ordered_slots()

    expected_openrouter_models = [
        (1, "nvidia/nemotron-3.5-super-vl:free", True, False),
        (2, "nvidia/nemotron-3.5-lightning:free", False, None),
        (3, "inclusionai/ling-3.2-flash:free", True, None),
        (4, "particle-ai/particle-1:free", True, None),
    ]
    for slot_obj, (exp_slot, exp_model, exp_json, exp_reasoning_enabled) in zip(ordered, expected_openrouter_models):
        assert slot_obj.slot == exp_slot
        assert slot_obj.provider == "openai_compatible"
        assert slot_obj.model == exp_model
        assert slot_obj.base_url == "https://openrouter.ai/api/v1"
        assert slot_obj.priority == exp_slot
        assert slot_obj.supports_json_mode is exp_json
        assert slot_obj.reasoning_enabled is exp_reasoning_enabled
        assert slot_obj.reasoning_effort is None
        assert slot_obj.reasoning_max_tokens is None
        assert slot_obj.reasoning_exclude is None
        assert slot_obj.has_api_key is False

    # Verify registered provider identifiers resolve cleanly without assumed aliases
    factory = ProviderFactory()
    for slot_obj in ordered:
        assert factory.registry.get(slot_obj.provider).__name__ == "OpenAIOrCompatibleAdapter"
    assert factory.registry.get("openrouter").__name__ == "OpenAIOrCompatibleAdapter"
    assert factory.registry.get("gemini").__name__ == "GoogleGeminiAdapter"

    # Shared OPENROUTER_API_KEY configures all 4 OpenRouter slots automatically
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-sharedtestsecret999999")
    shared_cfg = load_llm_routing_config()
    by_slot = {s.slot: s for s in shared_cfg.slots}
    for s_idx in (1, 2, 3, 4):
        assert by_slot[s_idx].has_api_key is True
        assert by_slot[s_idx].is_configured is True
        assert by_slot[s_idx].api_key is not None
        assert by_slot[s_idx].api_key.get_secret_value() == "sk-or-v1-sharedtestsecret999999"

    # Per-slot API key overrides shared OPENROUTER_API_KEY + priority reordering + secret redaction
    monkeypatch.setenv("RAG_LLM_1_API_KEY", "sk-or-slot1-override-secret-1111")
    monkeypatch.setenv("RAG_LLM_1_PRIORITY", "4")
    monkeypatch.setenv("RAG_LLM_4_PRIORITY", "1")
    swapped = load_llm_routing_config()
    assert [s.model for s in swapped.ordered_slots()] == [
        "particle-ai/particle-1:free",
        "nvidia/nemotron-3.5-lightning:free",
        "inclusionai/ling-3.2-flash:free",
        "nvidia/nemotron-3.5-super-vl:free",
    ]
    swapped_by_slot = {s.slot: s for s in swapped.slots}
    assert swapped_by_slot[1].api_key.get_secret_value() == "sk-or-slot1-override-secret-1111"
    assert swapped_by_slot[2].api_key.get_secret_value() == "sk-or-v1-sharedtestsecret999999"

    summary_json = json.dumps(get_safe_llm_config_summary())
    assert "sk-or-slot1-override-secret-1111" not in summary_json
    assert "sk-or-v1-sharedtestsecret999999" not in summary_json

    # Non-OpenRouter providers (gemini, official openai with blank base_url) must NOT inherit OPENROUTER_API_KEY
    monkeypatch.setenv("RAG_LLM_1_PRIORITY", "1")
    monkeypatch.setenv("RAG_LLM_4_PRIORITY", "4")
    monkeypatch.setenv("RAG_LLM_2_PROVIDER", "gemini")
    monkeypatch.setenv("RAG_LLM_2_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("RAG_LLM_3_PROVIDER", "openai")
    monkeypatch.setenv("RAG_LLM_3_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("RAG_LLM_1_PROVIDER", "openai")
    monkeypatch.setenv("RAG_LLM_1_MODEL", "gpt-4o-mini")
    legacy_no_key = {s.slot: s for s in load_llm_routing_config().slots}
    assert legacy_no_key[1].provider == "openai"
    assert legacy_no_key[1].reasoning_enabled is None
    assert legacy_no_key[2].provider == "gemini"
    assert legacy_no_key[2].model == "gemini-3.8-flash"
    assert legacy_no_key[2].base_url == ""
    assert legacy_no_key[2].has_api_key is False
    assert legacy_no_key[3].provider == "openai"
    assert legacy_no_key[3].base_url == ""
    assert legacy_no_key[3].has_api_key is False
    assert legacy_no_key[4].has_api_key is True

    monkeypatch.delenv("RAG_LLM_1_PROVIDER", raising=False)
    monkeypatch.delenv("RAG_LLM_1_MODEL", raising=False)

    monkeypatch.setenv("RAG_LLM_2_API_KEY", "AIzaLegacySlot2OverrideSecret2222")
    legacy_with_key = {s.slot: s for s in load_llm_routing_config().slots}
    assert legacy_with_key[2].has_api_key is True
    assert "AIzaLegacySlot2OverrideSecret2222" not in json.dumps(get_safe_llm_config_summary())


def test_strict_four_slot_limit_and_unique_slots_enforced_by_models():
    with pytest.raises(ValidationError):
        LLMProviderSlotConfig(slot=0, provider="mock", model="invalid-low")
    with pytest.raises(ValidationError):
        LLMProviderSlotConfig(slot=5, provider="mock", model="extra-high")

    # Slots 3 and 4 are valid in Stage 3
    s3 = LLMProviderSlotConfig(slot=3, provider="mock", model="inclusionai/ling-3.2-flash:free")
    s4 = LLMProviderSlotConfig(slot=4, provider="mock", model="particle-ai/particle-1:free")
    assert s3.slot == 3 and s4.slot == 4

    # Duplicate slot numbers are rejected
    with pytest.raises(ValidationError):
        LLMRoutingConfig(
            slots=[
                LLMProviderSlotConfig(slot=1, provider="mock", model="nvidia/nemotron-3.5-super-vl:free"),
                LLMProviderSlotConfig(slot=2, provider="mock", model="nvidia/nemotron-3.5-lightning:free"),
                LLMProviderSlotConfig(slot=2, provider="mock", model="duplicate-slot-2"),
            ]
        )

    # Exceeding 4 slots is rejected
    with pytest.raises(ValidationError):
        LLMRoutingConfig(
            slots=[
                LLMProviderSlotConfig(slot=1, provider="mock", model="m1"),
                LLMProviderSlotConfig(slot=2, provider="mock", model="m2"),
                LLMProviderSlotConfig(slot=3, provider="mock", model="m3"),
                LLMProviderSlotConfig(slot=4, provider="mock", model="m4"),
                LLMProviderSlotConfig(slot=4, provider="mock", model="m5"),
            ]
        )


def test_glm_succeeds_immediately_without_fallback():
    sleeps: List[float] = []
    cfg = _two_mock_slots(
        glm_handler=lambda req, s: json.dumps({"winner": s.model, "provider": "zai"}),
        gemini_handler=lambda req, s: pytest.fail("Gemini fallback must not be invoked when GLM succeeds"),
    )
    router = FallbackLLMRouter(config=cfg, sleep_fn=sleeps.append)
    res = router.generate(_sample_json_request())

    assert res.success is True
    assert res.parsed_json == {"winner": "glm-4.5-flash", "provider": "zai"}
    assert res.routing.selected_slot == 1
    assert res.routing.selected_model == "glm-4.5-flash"
    assert res.routing.fallback_count == 0
    assert res.routing.total_retry_count == 0
    assert res.routing.attempted_models == ["glm-4.5-flash"]
    assert sleeps == []


def test_glm_returns_429_retries_then_gemini_succeeds():
    sleeps: List[float] = []
    calls = {"glm": 0, "gemini": 0}

    def glm_429(req, s):
        calls["glm"] += 1
        raise LLMRateLimitError(
            "HTTP 429 rate limit exceeded for bearer zai-secret-glm-key-1111",
            status_code=429,
        )

    def gemini_ok(req, s):
        calls["gemini"] += 1
        return "```json\n{\"winner\": \"gemini-3.8-flash\"}\n```"

    cfg = _two_mock_slots(glm_handler=glm_429, gemini_handler=gemini_ok, max_retries=1)
    router = FallbackLLMRouter(config=cfg, sleep_fn=sleeps.append, jitter_fn=lambda a, b: 0.01)
    res = router.generate(_sample_json_request())

    assert res.success is True
    assert res.parsed_json == {"winner": "gemini-3.8-flash"}
    assert calls["glm"] == 2  # initial try + 1 bounded retry
    assert calls["gemini"] == 1
    assert len(sleeps) == 1
    assert res.routing.selected_slot == 2
    assert res.routing.selected_model == "gemini-3.8-flash"
    assert res.routing.fallback_count == 1
    assert res.routing.total_retry_count == 1
    assert "rate_limit_error" in res.routing.sanitized_error_categories
    dumped = json.dumps(res.to_dict())
    assert "zai-secret-glm-key-1111" not in dumped


def test_both_providers_fail_returns_structured_failure_and_redacts_secrets():
    cfg = _two_mock_slots(
        glm_handler=lambda r, s: (_ for _ in ()).throw(
            LLMQuotaExhaustedError("insufficient_quota key=zai-secret-glm-key-1111", status_code=429)
        ),
        gemini_handler=lambda r, s: (_ for _ in ()).throw(
            LLMTransientError("HTTP 503 overloaded Bearer AIzaFakeSecretGeminiKey2222", status_code=503)
        ),
        max_retries=1,
    )
    router = FallbackLLMRouter(config=cfg, sleep_fn=lambda _: None)
    res = router.generate(_sample_json_request())

    assert res.success is False
    assert res.routing.selected_slot is None
    assert res.routing.attempted_models == ["glm-4.5-flash", "gemini-3.8-flash"]
    assert res.routing.fallback_count == 1
    assert set(["quota_exhausted", "transient_error"]).issubset(
        set(res.routing.sanitized_error_categories)
    )
    dumped = json.dumps(res.to_dict())
    assert "zai-secret-glm-key-1111" not in dumped
    assert "AIzaFakeSecretGeminiKey2222" not in dumped


def test_missing_api_keys_and_invalid_credentials_classified_distinctly():
    bad_key_calls = [0]

    def invalid_zai_key(req, s):
        bad_key_calls[0] += 1
        raise LLMAuthError("401 Invalid API key supplied: sk-secret-bad-zai-1111", status_code=401)

    # Case A: Slot 1 invalid credential fails fast without retry spam, falls back to Slot 2 missing key
    cfg = LLMRoutingConfig(
        fallback_enabled=True,
        slots=[
            LLMProviderSlotConfig(
                slot=1,
                provider="mock",
                model="glm-4.5-flash",
                base_url="https://api.z.ai/api/paas/v4",
                api_key=SecretStr("sk-secret-bad-zai-1111"),
                priority=1,
                max_retries=3,  # Should NOT retry invalid credentials
                provider_options={"mock_handler": invalid_zai_key},
            ),
            LLMProviderSlotConfig(
                slot=2,
                provider="gemini",
                model="gemini-3.8-flash",
                api_key=None,  # Missing API key
                priority=2,
            ),
        ],
    )
    router = FallbackLLMRouter(config=cfg, sleep_fn=lambda _: None)
    res = router.generate(_sample_json_request())

    assert res.success is False
    assert bad_key_calls[0] == 1  # No repeated retries on 401 auth failure
    by_slot = {a.slot: a for a in res.routing.attempts}
    assert by_slot[1].error_category == "authentication_error"
    assert by_slot[1].error_code == "INVALID_CREDENTIALS"
    assert by_slot[2].status == "skipped_unconfigured"
    assert by_slot[2].error_category == "configuration_error"
    assert by_slot[2].error_code == "MISSING_API_KEY"
    assert "sk-secret-bad-zai-1111" not in json.dumps(res.to_dict())

    # Case B: Missing primary key falls back cleanly to configured secondary slot
    cfg_missing_primary = LLMRoutingConfig(
        fallback_enabled=True,
        slots=[
            LLMProviderSlotConfig(
                slot=1,
                provider="openai_compatible",
                model="glm-4.5-flash",
                base_url="https://api.z.ai/api/paas/v4",
                api_key=None,
                priority=1,
            ),
            LLMProviderSlotConfig(
                slot=2,
                provider="mock",
                model="gemini-3.8-flash",
                api_key=SecretStr("AIzaValidTestKey"),
                priority=2,
                provider_options={"mock_handler": lambda req, s: json.dumps({"ok": s.model})},
            ),
        ],
    )
    res2 = FallbackLLMRouter(config=cfg_missing_primary, sleep_fn=lambda _: None).generate(
        _sample_json_request()
    )
    assert res2.success is True
    assert res2.routing.selected_model == "gemini-3.8-flash"
    assert res2.routing.attempts[0].error_code == "MISSING_API_KEY"


def test_cooldown_circuit_breaker_validation_guard_and_secret_redaction():
    now_t = [100.0]
    glm_calls = [0]

    def failing_glm(req, s):
        glm_calls[0] += 1
        raise LLMTransientError("500 internal error Authorization: Bearer zai-secret-glm-key-1111", status_code=500)

    cfg = _two_mock_slots(
        glm_handler=failing_glm,
        gemini_handler=lambda r, s: json.dumps({"ok": s.model}),
        max_retries=0,
    )
    cfg.circuit_breaker_threshold = 2
    cfg.cooldown_seconds = 30.0
    router = FallbackLLMRouter(config=cfg, clock_fn=lambda: now_t[0], sleep_fn=lambda _: None)

    assert router.generate(_sample_json_request()).routing.selected_model == "gemini-3.8-flash"
    assert router.generate(_sample_json_request()).routing.selected_model == "gemini-3.8-flash"
    assert glm_calls[0] == 2

    # Subsequent request inside cooldown skips Slot 1 without invoking it again
    res3 = router.generate(_sample_json_request())
    assert glm_calls[0] == 2
    assert res3.routing.attempts[0].status == "skipped_circuit_open"
    assert "zai-secret-glm-key-1111" not in json.dumps(res3.to_dict())

    # Invalid caller input fails immediately without calling either provider
    bad_req = LLMGenerationRequest(messages=[LLMMessage(role="user", content="   ")])
    bad_res = router.generate(bad_req)
    assert bad_res.success is False
    assert bad_res.routing.final_error_category == "validation_error"
    assert bad_res.routing.attempted_models == []

    # Exception classification and JSON checks
    with pytest.raises(LLMMalformedResponseError):
        extract_json_payload("not json")
    err_429 = classify_provider_exception(
        RuntimeError("HTTP 429 Too Many Requests"), provider="openai_compatible", model="glm-4.5-flash", slot=1
    )
    assert isinstance(err_429, LLMRateLimitError)


def test_glm_timeout_triggers_gemini_fallback():
    sleeps: List[float] = []
    glm_calls = [0]

    def glm_timeout(req, s):
        glm_calls[0] += 1
        raise httpx.ReadTimeout("Read timed out waiting for Z.AI endpoint")

    cfg = _two_mock_slots(
        glm_handler=glm_timeout,
        gemini_handler=lambda req, s: json.dumps({"winner": s.model}),
        max_retries=1,
    )
    router = FallbackLLMRouter(config=cfg, sleep_fn=sleeps.append, jitter_fn=lambda a, b: 0.01)
    res = router.generate(_sample_json_request())

    assert res.success is True
    assert glm_calls[0] == 2  # initial attempt + 1 bounded retry
    assert len(sleeps) == 1
    assert res.routing.selected_slot == 2
    assert res.routing.selected_model == "gemini-3.8-flash"
    assert res.routing.fallback_count == 1
    assert "transient_error" in res.routing.sanitized_error_categories


def test_glm_invalid_structured_json_follows_fallback_policy():
    gemini_calls = [0]

    def gemini_ok(req, s):
        gemini_calls[0] += 1
        return json.dumps({"status": "valid_from_gemini"})

    # Policy A: fallback_enabled=True -> malformed JSON on GLM falls back to Gemini
    cfg_enabled = _two_mock_slots(
        glm_handler=lambda req, s: "not valid json {broken",
        gemini_handler=gemini_ok,
        max_retries=1,
    )
    res_enabled = FallbackLLMRouter(config=cfg_enabled, sleep_fn=lambda _: None).generate(
        _sample_json_request()
    )
    assert res_enabled.success is True
    assert gemini_calls[0] == 1
    assert res_enabled.routing.selected_model == "gemini-3.8-flash"
    assert res_enabled.routing.fallback_count == 1
    assert "malformed_response" in res_enabled.routing.sanitized_error_categories

    # Policy B: fallback_enabled=False -> stops cleanly after GLM failure without invoking Gemini
    gemini_calls[0] = 0
    cfg_disabled = _two_mock_slots(
        glm_handler=lambda req, s: "not valid json {broken",
        gemini_handler=gemini_ok,
        max_retries=0,
    )
    cfg_disabled.fallback_enabled = False
    res_disabled = FallbackLLMRouter(config=cfg_disabled, sleep_fn=lambda _: None).generate(
        _sample_json_request()
    )
    assert res_disabled.success is False
    assert gemini_calls[0] == 0
    assert res_disabled.routing.attempted_models == ["glm-4.5-flash"]
    assert res_disabled.routing.final_error_category == "malformed_response"


def test_stage2b_def13_httpx_sdk_and_malformed_classification(monkeypatch):
    import json as _json
    from types import SimpleNamespace
    import httpx
    from backend.llm import LLMGenerationRequest, LLMMessage, classify_provider_exception
    from backend.llm.provider_factory import GoogleGeminiAdapter, OpenAIOrCompatibleAdapter

    # 1. Direct JSONDecodeError without literal "json" substring -> LLMMalformedResponseError
    with pytest.raises(_json.JSONDecodeError) as exc_info:
        _json.loads("plain HTML error page")
    classified = classify_provider_exception(exc_info.value, provider="openai_compatible", model="glm-4.5-flash", slot=1)
    assert isinstance(classified, LLMMalformedResponseError)

    # 2. HTTPX transport with invalid JSON, non-dict JSON, and empty choices -> all LLMMalformedResponseError
    slot = LLMProviderSlotConfig(
        slot=1,
        provider="openai_compatible",
        model="glm-4.5-flash",
        base_url="https://mock.z.ai/v4",
        api_key=SecretStr("sk-test-httpx-1111"),
        priority=1,
        max_retries=0,
    )
    adapter = OpenAIOrCompatibleAdapter(slot)
    req_json = LLMGenerationRequest(messages=[LLMMessage(role="user", content="Hi")], response_format="json")
    req_text = LLMGenerationRequest(messages=[LLMMessage(role="user", content="Hi")], response_format="text")

    monkeypatch.setattr("backend.llm.provider_factory._optional_import", lambda name: None)

    orig_httpx_client = httpx.Client

    for fake_body in (b"not valid json", b"[1, 2, 3]", _json.dumps({"choices": []}).encode("utf-8")):
        transport = httpx.MockTransport(lambda request, b=fake_body: httpx.Response(200, content=b))

        def _client_factory(*args, _t=transport, **kwargs):
            kwargs["transport"] = _t
            return orig_httpx_client(*args, **kwargs)

        monkeypatch.setattr(httpx, "Client", _client_factory)
        with pytest.raises(LLMMalformedResponseError):
            adapter.generate(req_json)

    # Empty text response fails cleanly even under response_format="text"
    empty_msg_body = _json.dumps({"choices": [{"message": {"content": "   "}, "finish_reason": "stop"}]}).encode("utf-8")
    empty_transport = httpx.MockTransport(lambda request: httpx.Response(200, content=empty_msg_body))

    def _empty_client(*args, **kwargs):
        kwargs["transport"] = empty_transport
        return orig_httpx_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", _empty_client)
    with pytest.raises(LLMMalformedResponseError):
        adapter.generate(req_text)

    # 3. GoogleGeminiAdapter configures HttpRetryOptions(attempts=1) & gracefully handles blocked text
    captured_http_opts = []

    class _FakeHttpRetryOptions:
        def __init__(self, **kwargs):
            self.attempts = kwargs.get("attempts")

    class _FakeHttpOptions:
        def __init__(self, **kwargs):
            captured_http_opts.append(kwargs)

    class _FakeResp:
        @property
        def text(self):
            raise ValueError("No text candidate due to safety filter")

    class _FakeClient:
        def __init__(self, **kwargs):
            self.models = SimpleNamespace(generate_content=lambda **gk: _FakeResp())

    fake_types = SimpleNamespace(
        HttpOptions=_FakeHttpOptions,
        HttpRetryOptions=_FakeHttpRetryOptions,
        GenerateContentConfig=lambda **kwargs: kwargs,
    )
    fake_genai = SimpleNamespace(Client=_FakeClient)

    monkeypatch.setattr("backend.llm.provider_factory._optional_import", lambda name: fake_genai if name == "google.genai" else None)
    monkeypatch.setattr("backend.llm.provider_factory.importlib.import_module", lambda name: fake_types if name == "google.genai.types" else None)

    gem_slot = LLMProviderSlotConfig(
        slot=2,
        provider="gemini",
        model="gemini-3.8-flash",
        api_key=SecretStr("AIzaTestKeyForUnitCheck1234"),
        priority=2,
        timeout_seconds=12.0,
    )
    with pytest.raises(LLMMalformedResponseError):
        GoogleGeminiAdapter(gem_slot).generate(req_text)
    assert len(captured_http_opts) == 1
    assert captured_http_opts[0]["timeout"] == 12000
    assert captured_http_opts[0]["retry_options"].attempts == 1


def test_stage2b_def06_def07_quota_429_cap_and_json_schema_validation():
    from backend.llm import classify_provider_exception

    # Quota exhaustion tokens (including Gemini resource_exhausted + quota) trigger immediate cooldown, 0 retries
    q_err = classify_provider_exception(
        RuntimeError("429 RESOURCE_EXHAUSTED: daily quota limit exceeded (limit: 0)"),
        provider="gemini",
        model="gemini-3.8-flash",
        slot=2,
    )
    assert isinstance(q_err, LLMQuotaExhaustedError)
    assert q_err.retryable is False

    # Pure 429 rate limit with max_retries=3 is capped cleanly at <=1 retry when fallback slot exists
    calls = {"glm": 0, "gem": 0}

    def glm_429(req, s):
        calls["glm"] += 1
        raise LLMRateLimitError("429 too many requests", status_code=429)

    def gem_bad_then_ok(req, s):
        calls["gem"] += 1
        return '{"answer": "Recovered response [C1].", "cited_ids": ["C1"]}'

    cfg = _two_mock_slots(glm_handler=glm_429, gemini_handler=gem_bad_then_ok, max_retries=3)
    req_schema = LLMGenerationRequest(
        messages=[LLMMessage(role="user", content="Q")],
        response_format="json",
        json_schema={
            "type": "object",
            "required": ["answer"],
            "properties": {"answer": {"type": "string", "minLength": 1}},
        },
    )
    res = FallbackLLMRouter(config=cfg, sleep_fn=lambda _: None).generate(req_schema)
    assert res.success is True
    assert calls["glm"] == 2  # initial + 1 capped rate-limit retry instead of 4 attempts
    assert calls["gem"] == 1

    # Schema mismatch on Slot 1 ("foo" instead of "answer") falls back cleanly to Slot 2
    schema_calls = {"glm": 0, "gem": 0}

    def glm_wrong_schema(req, s):
        schema_calls["glm"] += 1
        return '{"foo": "missing answer field"}'

    def gem_valid_schema(req, s):
        schema_calls["gem"] += 1
        return '{"answer": "Schema valid answer."}'

    cfg2 = _two_mock_slots(glm_handler=glm_wrong_schema, gemini_handler=gem_valid_schema, max_retries=0)
    res2 = FallbackLLMRouter(config=cfg2, sleep_fn=lambda _: None).generate(req_schema)
    assert res2.success is True
    assert res2.routing.selected_model == "gemini-3.8-flash"
    assert "malformed_response" in res2.routing.sanitized_error_categories
    assert schema_calls == {"glm": 1, "gem": 1}

    # Missing "evaluations" key in Phase 9 eval schema triggers fallback too
    eval_schema = {"type": "object", "required": ["evaluations"], "properties": {"evaluations": {"type": "array"}}}
    eval_req = LLMGenerationRequest(messages=[LLMMessage(role="user", content="Eval")], response_format="json", json_schema=eval_schema)
    cfg3 = _two_mock_slots(
        glm_handler=lambda req, s: '{"wrong_key": []}',
        gemini_handler=lambda req, s: '{"evaluations": [{"evidence_id": "E1"}]}',
        max_retries=0,
    )
    res3 = FallbackLLMRouter(config=cfg3, sleep_fn=lambda _: None).generate(eval_req)
    assert res3.success is True
    assert res3.routing.selected_model == "gemini-3.8-flash"
    assert res3.routing.fallback_count == 1


def test_stage2b_def06_orchestrator_shares_router_health_across_eval_and_gen():
    from backend.generation.orchestrator import RAGPipelineOrchestrator
    from backend.retrieval import (
        ContextBuilder,
        EvidenceEvaluator,
        PlatformChunkEvidence,
        RetrievalResult,
    )

    slot1_calls = {"eval_or_gen": 0}
    slot2_calls = {"eval_or_gen": 0}

    def glm_rate_limited(req, s):
        slot1_calls["eval_or_gen"] += 1
        raise LLMRateLimitError("429 overloaded", status_code=429)

    def gem_handler(req, s):
        slot2_calls["eval_or_gen"] += 1
        phase = (req.metadata or {}).get("phase")
        if phase == "phase9_evidence_evaluation":
            return json.dumps(
                {
                    "evaluations": [
                        {
                            "evidence_id": "EVID-KB-1-k1",
                            "relevance_label": "HIGHLY_RELEVANT",
                            "relevance_score": 0.92,
                            "explanation": "Direct match.",
                        }
                    ]
                }
            )
        return json.dumps(
            {
                "answer": "Arena hosts coding challenges and daily practice activities [C1].",
                "cited_ids": ["C1"],
            }
        )

    now_val = [100.0]
    cfg = _two_mock_slots(glm_handler=glm_rate_limited, gemini_handler=gem_handler, max_retries=0)
    shared_router = FallbackLLMRouter(config=cfg, clock_fn=lambda: now_val[0], sleep_fn=lambda _: None)

    class _StubQueryEngine:
        def analyze(self, q):
            from backend.query import QueryAnalysisResult
            return QueryAnalysisResult(
                original_query=str(q),
                normalized_query=str(q),
                domain="student_app",
                module="arena",
                intent="information",
                confidence=0.9,
                is_in_domain=True,
                needs_clarification=False,
            )

    class _StubRetrievalEngine:
        def retrieve(self, req, **kwargs):
            return RetrievalResult(
                query=req.query,
                normalized_query=req.query,
                retrieval_scope="platform_knowledge_base",
                retrieval_success=True,
                platform_results=[
                    PlatformChunkEvidence(
                        rank=1,
                        collection="uptoskills_kb_v0_4",
                        chunk_id="k1",
                        record_id="UPT-ARENA-001",
                        title="Arena",
                        content="Arena hosts coding challenges and daily practice activities for students.",
                        similarity=0.88,
                        distance=0.12,
                    )
                ],
            )

    orch = RAGPipelineOrchestrator(
        query_engine=_StubQueryEngine(),
        retrieval_engine=_StubRetrievalEngine(),
        context_builder=ContextBuilder(),
        llm_router=shared_router,
    )
    res = orch.run("What is Arena?", use_llm_evaluation=True)
    assert res.success is True
    assert res.generation_model == "gemini-3.8-flash"
    # Cooldown triggered by Phase 9 evaluation prevents Phase 10 generator from hitting Slot 1 again
    assert slot1_calls["eval_or_gen"] == 1
    assert slot2_calls["eval_or_gen"] == 2


def _four_mock_slots(
    handlers: dict[int, Any],
    *,
    max_retries: int = 0,
    disabled_slots: tuple[int, ...] = (),
) -> LLMRoutingConfig:
    specs = [
        (1, "nvidia/nemotron-3.5-super-vl:free", "https://openrouter.ai/api/v1", "sk-or-v1-sharedsecret23456", True),
        (2, "nvidia/nemotron-3.5-lightning:free", "https://openrouter.ai/api/v1", "sk-or-v1-sharedsecret23456", False),
        (3, "inclusionai/ling-3.2-flash:free", "https://openrouter.ai/api/v1", "sk-or-v1-sharedsecret23456", True),
        (4, "particle-ai/particle-1:free", "https://openrouter.ai/api/v1", "sk-or-v1-sharedsecret23456", True),
    ]
    return LLMRoutingConfig(
        fallback_enabled=True,
        cooldown_seconds=30.0,
        circuit_breaker_threshold=2,
        retry_base_delay_seconds=0.05,
        retry_max_delay_seconds=0.2,
        slots=[
            LLMProviderSlotConfig(
                slot=slot_idx,
                provider="mock",
                model=model_name,
                base_url=base_url,
                api_key=SecretStr(key_val),
                priority=slot_idx,
                enabled=(slot_idx not in disabled_slots),
                max_retries=max_retries,
                supports_json_mode=supports_json,
                provider_options={"mock_handler": handlers[slot_idx]},
            )
            for slot_idx, model_name, base_url, key_val, supports_json in specs
        ],
    )


def test_stage3_four_slot_cascade_fallback_and_provider_error_handling(caplog):
    import logging

    caplog.set_level(logging.WARNING, logger="rag.llm.fallback_router")

    # 1. Primary Slot 1 succeeds -> fallbacks 2, 3, 4 are never invoked
    cfg_primary_ok = _four_mock_slots(
        {
            1: lambda req, s: json.dumps({"answer": "Primary Nemotron answer", "slot": s.slot}),
            2: lambda req, s: pytest.fail("Slot 2 should not be called when Slot 1 succeeds"),
            3: lambda req, s: pytest.fail("Slot 3 should not be called when Slot 1 succeeds"),
            4: lambda req, s: pytest.fail("Slot 4 should not be called when Slot 1 succeeds"),
        }
    )
    res_p = FallbackLLMRouter(config=cfg_primary_ok, sleep_fn=lambda _: None).generate(_sample_json_request())
    assert res_p.success is True
    assert res_p.routing.selected_slot == 1
    assert res_p.routing.selected_model == "nvidia/nemotron-3.5-super-vl:free"
    assert res_p.routing.fallback_count == 0
    assert res_p.routing.attempted_models == ["nvidia/nemotron-3.5-super-vl:free"]

    # 2. Cascade failover: Slot 1 (503) -> Slot 2 (404 unavailable model) -> Slot 3 (429) -> Slot 4 succeeds
    now_t = [500.0]
    calls = {1: 0, 2: 0, 3: 0, 4: 0}

    def h1(req, s):
        calls[1] += 1
        raise LLMTransientError("HTTP 503 upstream timeout key=sk-or-v1-sharedsecret23456", status_code=503)

    def h2(req, s):
        calls[2] += 1
        raise LLMConfigurationError(
            "404 No endpoints found for nvidia/nemotron-3.5-lightning:free Bearer sk-or-v1-sharedsecret23456",
            code="PROVIDER_CONFIG_REJECTED",
            status_code=404,
        )

    def h3(req, s):
        calls[3] += 1
        raise LLMRateLimitError("HTTP 429 rate limited Bearer sk-or-v1-sharedsecret23456", status_code=429)

    def h4(req, s):
        calls[4] += 1
        return json.dumps({"winner": s.model, "slot": s.slot})

    cfg_cascade = _four_mock_slots({1: h1, 2: h2, 3: h3, 4: h4}, max_retries=1)
    router = FallbackLLMRouter(
        config=cfg_cascade,
        clock_fn=lambda: now_t[0],
        sleep_fn=lambda _: None,
        jitter_fn=lambda a, b: 0.0,
    )
    res_cascade = router.generate(_sample_json_request())

    assert res_cascade.success is True
    assert res_cascade.routing.selected_slot == 4
    assert res_cascade.routing.selected_model == "particle-ai/particle-1:free"
    assert res_cascade.routing.fallback_count == 3
    assert res_cascade.routing.attempted_models == [
        "nvidia/nemotron-3.5-super-vl:free",
        "nvidia/nemotron-3.5-lightning:free",
        "inclusionai/ling-3.2-flash:free",
        "particle-ai/particle-1:free",
    ]
    assert calls == {1: 2, 2: 1, 3: 2, 4: 1}  # Slot 2 (404 config error) skips retry spam; Slots 1 & 3 <=1 retry
    dumped = json.dumps(res_cascade.to_dict())
    assert "sk-or-v1-sharedsecret23456" not in dumped
    assert "sk-or-v1-sharedsecret23456" not in caplog.text

    # Second call inside cooldown skips Slots 2 and 3 independently while retrying Slot 1 (1 failure < threshold 2) -> Slot 4
    res_cooldown = router.generate(_sample_json_request())
    assert res_cooldown.success is True
    assert res_cooldown.routing.selected_slot == 4
    by_slot = {a.slot: a for a in res_cooldown.routing.attempts}
    assert by_slot[2].status == "skipped_cooldown"
    assert by_slot[3].status == "skipped_cooldown"
    assert by_slot[4].status == "success"

    # 3. Disabled Slot 2 is skipped cleanly without blocking failover Slot 1 -> Slot 3
    cfg_disabled_2 = _four_mock_slots(
        {
            1: h1,
            2: lambda req, s: pytest.fail("Disabled Slot 2 must not be invoked"),
            3: lambda req, s: json.dumps({"winner": s.model}),
            4: lambda req, s: pytest.fail("Slot 4 must not be called once Slot 3 succeeds"),
        },
        max_retries=0,
        disabled_slots=(2,),
    )
    res_dis2 = FallbackLLMRouter(config=cfg_disabled_2, sleep_fn=lambda _: None).generate(_sample_json_request())
    assert res_dis2.success is True
    assert res_dis2.routing.selected_slot == 3
    assert res_dis2.routing.selected_model == "inclusionai/ling-3.2-flash:free"
    assert res_dis2.routing.attempts[1].status == "skipped_disabled"
    assert res_dis2.routing.fallback_count == 1

    # 4. All 4 slots fail -> structured failure preserving all 4 attempts and fallback_count == 3
    cfg_all_fail = _four_mock_slots(
        {
            1: h1,
            2: h2,
            3: h3,
            4: lambda req, s: (_ for _ in ()).throw(
                LLMMalformedResponseError("broken non-json from sk-or-v1-sharedsecret23456")
            ),
        },
        max_retries=0,
    )
    res_fail = FallbackLLMRouter(config=cfg_all_fail, sleep_fn=lambda _: None).generate(_sample_json_request())
    assert res_fail.success is False
    assert res_fail.routing.selected_slot is None
    assert res_fail.routing.fallback_count == 3
    assert len(res_fail.routing.attempts) == 4
    assert res_fail.routing.attempted_models == [
        "nvidia/nemotron-3.5-super-vl:free",
        "nvidia/nemotron-3.5-lightning:free",
        "inclusionai/ling-3.2-flash:free",
        "particle-ai/particle-1:free",
    ]
    fail_dump = json.dumps(res_fail.to_dict())
    assert "sk-or-v1-sharedsecret23456" not in fail_dump


def test_stage3_openrouter_httpx_transport_routing_and_error_fallback(monkeypatch, caplog):
    import logging

    caplog.set_level(logging.WARNING, logger="rag.llm.fallback_router")

    # Classify unavailable model text even without HTTP status code
    unavail_err = classify_provider_exception(
        RuntimeError("No endpoints found for particle-ai/particle-1:free"),
        provider="openai_compatible",
        model="particle-ai/particle-1:free",
        slot=4,
    )
    assert isinstance(unavail_err, LLMConfigurationError)
    assert unavail_err.fallback_eligible is True
    assert unavail_err.retryable is False

    # Clear all env overrides to isolate default 4-slot OpenRouter routing cleanly
    for var_name in (
        "OPENROUTER_API_KEY",
        "OPENROUTER_BASE_URL",
        "RAG_LLM_MAX_RETRIES",
        "RAG_LLM_FALLBACK_ENABLED",
        "RAG_LLM_TIMEOUT_SECONDS",
        "RAG_LLM_MAX_TOKENS",
        "RAG_LLM_TEMPERATURE",
        "RAG_LLM_COOLDOWN_SECONDS",
        "RAG_LLM_CIRCUIT_BREAKER_THRESHOLD",
    ):
        monkeypatch.delenv(var_name, raising=False)
    for slot in (1, 2, 3, 4):
        for suffix in (
            "PROVIDER",
            "MODEL",
            "API_KEY",
            "BASE_URL",
            "PRIORITY",
            "ENABLED",
            "TIMEOUT_SECONDS",
            "MAX_RETRIES",
            "MAX_TOKENS",
            "TEMPERATURE",
            "SUPPORTS_JSON",
            "REASONING_ENABLED",
            "REASONING_EFFORT",
            "REASONING_MAX_TOKENS",
            "REASONING_EXCLUDE",
        ):
            monkeypatch.delenv(f"RAG_LLM_{slot}_{suffix}", raising=False)

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-sharedmocktestkey2345")
    monkeypatch.setenv("RAG_LLM_MAX_RETRIES", "0")

    monkeypatch.setattr("backend.llm.provider_factory._optional_import", lambda name: None)

    recorded_calls: List[dict[str, Any]] = []
    orig_httpx_client = httpx.Client

    def _mock_dispatch(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        auth_header = request.headers.get("authorization", "")
        recorded_calls.append(
            {
                "url": str(request.url),
                "model": model,
                "auth": auth_header,
                "has_response_format": "response_format" in body,
            }
        )

        # All 4 slots MUST target OpenRouter URL and use the shared OPENROUTER_API_KEY
        assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
        assert auth_header == "Bearer sk-or-v1-sharedmocktestkey2345"

        if model == "nvidia/nemotron-3.5-super-vl:free":
            assert body.get("response_format") == {"type": "json_object"}
            assert body.get("reasoning") == {"enabled": False}
            return httpx.Response(503, json={"error": {"message": "Nemotron Super VL unavailable", "code": 503}})
        if model == "nvidia/nemotron-3.5-lightning:free":
            # Slot 2 has supports_json_mode=False: must NOT send native response_format
            assert "response_format" not in body
            assert "reasoning" not in body
            return httpx.Response(
                404,
                json={"error": {"message": "No endpoints found for nvidia/nemotron-3.5-lightning:free.", "code": 404}},
            )
        if model == "inclusionai/ling-3.2-flash:free":
            assert body.get("response_format") == {"type": "json_object"}
            assert "reasoning" not in body
            # Simulate OpenRouter HTTP 200 payload with embedded upstream error object
            return httpx.Response(
                200,
                json={"error": {"message": "Upstream provider returned error", "code": 502}},
            )
        if model == "particle-ai/particle-1:free":
            assert body.get("response_format") == {"type": "json_object"}
            assert "reasoning" not in body
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {"answer": "Recovered via OpenRouter Slot 4 [C1].", "cited_ids": ["C1"]}
                                )
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 9, "total_tokens": 21},
                },
            )
        raise AssertionError(f"Unexpected model routed: {model}")

    transport = httpx.MockTransport(_mock_dispatch)

    def _patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_httpx_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", _patched_client)

    router = FallbackLLMRouter(sleep_fn=lambda _: None)
    res = router.generate(
        LLMGenerationRequest(
            messages=[
                LLMMessage(role="system", content="Return JSON."),
                LLMMessage(role="user", content="Where is InternOps Task Board?"),
            ],
            response_format="json",
            json_schema={"type": "object", "required": ["answer"], "properties": {"answer": {"type": "string"}}},
        )
    )

    assert res.success is True
    assert res.parsed_json == {"answer": "Recovered via OpenRouter Slot 4 [C1].", "cited_ids": ["C1"]}
    assert res.routing.selected_slot == 4
    assert res.routing.selected_provider == "openai_compatible"
    assert res.routing.selected_model == "particle-ai/particle-1:free"
    assert res.routing.fallback_count == 3
    assert [(c["model"], c["has_response_format"]) for c in recorded_calls] == [
        ("nvidia/nemotron-3.5-super-vl:free", True),
        ("nvidia/nemotron-3.5-lightning:free", False),
        ("inclusionai/ling-3.2-flash:free", True),
        ("particle-ai/particle-1:free", True),
    ]
    dumped = json.dumps(res.to_dict())
    assert "sk-or-v1-sharedmocktestkey2345" not in dumped
    assert "sk-or-v1-sharedmocktestkey2345" not in caplog.text

    # Verify preceding attempts expose fallback_eligible=True explicitly
    assert all(a.fallback_eligible is True for a in res.routing.attempts[:-1])
    assert res.routing.attempts[-1].fallback_eligible is None

    # HTTP 429 variants (including embedded OpenRouter metadata) stay fallback-eligible LLMRateLimitError,
    # while non-408 HTTP 4xx errors (400, 401, 403, 404, 409, 413, 422) are NOT retryable
    for code in (400, 401, 403, 404, 409, 413, 422):
        req_dummy = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
        http_err = httpx.HTTPStatusError(
            f"Client error {code}",
            request=req_dummy,
            response=httpx.Response(code, request=req_dummy, text=f"HTTP {code} client failure"),
        )
        norm_4xx = classify_provider_exception(
            http_err,
            provider="openai_compatible",
            model="nvidia/nemotron-3.5-lightning:free",
            slot=2,
        )
        assert norm_4xx.retryable is False, f"HTTP {code} must not be retryable"
        assert norm_4xx.fallback_eligible is True

    req_429 = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    err_429 = httpx.HTTPStatusError(
        "Rate limited upstream",
        request=req_429,
        response=httpx.Response(
            429,
            request=req_429,
            json={"error": {"message": "Temporarily rate-limited upstream", "code": 429}},
        ),
    )
    norm_429 = classify_provider_exception(
        err_429,
        provider="openai_compatible",
        model="nvidia/nemotron-3.5-lightning:free",
        slot=2,
    )
    assert isinstance(norm_429, LLMRateLimitError)
    assert norm_429.fallback_eligible is True

@pytest.mark.parametrize(
    (
        "response_format",
        "primary_content",
        "fallback_content",
        "primary_parsed_json",
    ),
    [
        (
            "json",
            '{"answer":"Incomplete but valid JSON"}',
            '{"answer":"Recovered from fallback."}',
            {"answer": "Incomplete but valid JSON"},
        ),
        (
            "text",
            "Incomplete provider response",
            "Complete fallback response",
            None,
        ),
    ],
)
def test_length_finished_response_is_rejected_and_falls_back(
    response_format,
    primary_content,
    fallback_content,
    primary_parsed_json,
):
    from backend.llm.models import LLMProviderResponse

    calls = {"primary": 0, "fallback": 0}

    def primary_handler(request, slot):
        calls["primary"] += 1

        return LLMProviderResponse(
            provider=slot.provider,
            model=slot.model,
            content=primary_content,
            parsed_json=primary_parsed_json,
            finish_reason="length",
        )

    def fallback_handler(request, slot):
        calls["fallback"] += 1
        return fallback_content

    cfg = _two_mock_slots(
        primary_handler,
        fallback_handler,
        max_retries=2,
    )

    request = LLMGenerationRequest(
        messages=[
            LLMMessage(role="system", content="Return a valid response."),
            LLMMessage(role="user", content="Test fallback."),
        ],
        response_format=response_format,
        json_schema=(
            {
                "type": "object",
                "required": ["answer"],
                "properties": {
                    "answer": {
                        "type": "string",
                        "minLength": 1,
                    }
                },
            }
            if response_format == "json"
            else None
        ),
    )

    router = FallbackLLMRouter(
        config=cfg,
        sleep_fn=lambda _: None,
    )

    result = router.generate(request)

    assert result.success is True
    assert result.routing.selected_slot == 2

    # A truncated response must not trigger another attempt
    # against the same provider.
    assert calls["primary"] == 1

    # The next provider must be used.
    assert calls["fallback"] == 1

    first_attempt = result.routing.attempts[0]

    assert first_attempt.status == "failed"
    assert first_attempt.error_code == "INCOMPLETE_RESPONSE"
    assert first_attempt.fallback_eligible is True
    assert first_attempt.retry_count == 0


@pytest.mark.parametrize(
    ("response_format", "content", "parsed_json"),
    [
        (
            "json",
            '{"answer":"Complete response"}',
            {"answer": "Complete response"},
        ),
        (
            "text",
            "Complete normal response.",
            None,
        ),
    ],
)
def test_stop_finished_response_remains_successful(
    response_format,
    content,
    parsed_json,
):
    from backend.llm.models import LLMProviderResponse

    calls = {"primary": 0, "fallback": 0}

    def primary_handler(request, slot):
        calls["primary"] += 1

        return LLMProviderResponse(
            provider=slot.provider,
            model=slot.model,
            content=content,
            parsed_json=parsed_json,
            finish_reason="stop",
        )

    def fallback_handler(request, slot):
        calls["fallback"] += 1
        return "Unexpected fallback"

    cfg = _two_mock_slots(
        primary_handler,
        fallback_handler,
        max_retries=1,
    )

    request = LLMGenerationRequest(
        messages=[
            LLMMessage(role="system", content="Return a valid response."),
            LLMMessage(role="user", content="Test normal completion."),
        ],
        response_format=response_format,
    )

    router = FallbackLLMRouter(config=cfg)

    result = router.generate(request)

    assert result.success is True
    assert result.routing.selected_slot == 1
    assert result.response.finish_reason == "stop"

    assert calls["primary"] == 1
    assert calls["fallback"] == 0


def test_phase_a_malformed_and_missing_env_handling(monkeypatch):
    from backend.config import get_llm_slot_env_values

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-envchecksecret9999")
    monkeypatch.setenv("RAG_LLM_TIMEOUT_SECONDS", "not-a-float")
    monkeypatch.setenv("RAG_LLM_MAX_RETRIES", "bad-int")
    monkeypatch.setenv("RAG_LLM_1_TIMEOUT_SECONDS", "nan")
    monkeypatch.setenv("RAG_LLM_2_SUPPORTS_JSON", "maybe")
    monkeypatch.setenv("RAG_LLM_3_PRIORITY", "third")
    monkeypatch.setenv("RAG_LLM_4_ENABLED", "invalid-bool")

    cfg = load_llm_routing_config()
    by_slot = {s.slot: s for s in cfg.slots}
    assert by_slot[1].timeout_seconds > 0
    assert by_slot[2].supports_json_mode is False
    assert by_slot[3].priority == 3
    assert by_slot[4].enabled is True

    monkeypatch.setenv("RAG_LLM_TIMEOUT_SECONDS", "42.5")
    env_rows = {r["slot"]: r for r in get_llm_slot_env_values()}
    assert env_rows[1]["timeout_seconds"] == 42.5
    assert "sk-or-v1-envchecksecret9999" not in json.dumps(get_safe_llm_config_summary())


def test_phase_b_adapter_truncation_content_parts_and_json_parser(monkeypatch):
    from backend.llm.provider_factory import OpenAIOrCompatibleAdapter

    monkeypatch.setattr("backend.llm.provider_factory._optional_import", lambda name: None)
    orig_httpx_client = httpx.Client

    slot2 = LLMProviderSlotConfig(
        slot=2,
        provider="openai_compatible",
        model="nvidia/nemotron-3.5-lightning:free",
        base_url="https://openrouter.ai/api/v1",
        api_key=SecretStr("sk-or-v1-adaptertestsecret99"),
        priority=2,
        max_retries=0,
        supports_json_mode=False,
    )
    adapter = OpenAIOrCompatibleAdapter(slot2)
    req_text = LLMGenerationRequest(messages=[LLMMessage(role="user", content="Hi")], response_format="text")
    req_json = LLMGenerationRequest(messages=[LLMMessage(role="user", content="Hi")], response_format="json")

    # 1. Direct adapter call MUST reject finish_reason="length" in both text & json modes
    trunc_transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"answer": "Partial'}, "finish_reason": "length"}]},
        )
    )
    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: orig_httpx_client(*a, **{**kw, "transport": trunc_transport}))
    with pytest.raises(LLMMalformedResponseError) as exc_trunc:
        adapter.generate(req_text)
    assert exc_trunc.value.code == "INCOMPLETE_RESPONSE"

    # 2. Content-block list payload + prose-wrapped fenced JSON + bool usage guard on Slot 2
    list_transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": [
                                {"type": "text", "text": "Here is your answer:\n```json\n"},
                                {"type": "text", "text": '{"answer": "OK [C1].", "cited_ids": ["C1"]}'},
                                {"type": "text", "text": "\n```\nNote {unrelated}."},
                            ]
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": True, "total_tokens": 15},
            },
        )
    )
    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: orig_httpx_client(*a, **{**kw, "transport": list_transport}))
    out = adapter.generate(req_json)
    assert out.parsed_json == {"answer": "OK [C1].", "cited_ids": ["C1"]}
    assert out.usage_tokens == {"prompt_tokens": 10, "total_tokens": 15}

    # 3. Truncated nested JSON must NOT falsely decode an inner `{...}` object
    with pytest.raises(LLMMalformedResponseError):
        extract_json_payload('{"answer": "hello", "nested": {"inner": 1}')


def test_phase_d_scenarios_a_through_k_four_slot_matrix():
    ok_payload = lambda tag: json.dumps({"answer": f"Grounded from {tag} [C1].", "cited_ids": ["C1"]})
    req = LLMGenerationRequest(
        messages=[LLMMessage(role="system", content="JSON"), LLMMessage(role="user", content="Help")],
        response_format="json",
        json_schema={"type": "object", "required": ["answer"], "properties": {"answer": {"type": "string", "minLength": 1}}},
    )

    # Scenarios A..D: 1 ok; 1->2; 1+2->3; 1+2+3->4
    for succeed_slot in (1, 2, 3, 4):
        handlers = {
            i: (
                (lambda r, s, tag=f"Slot{i}": ok_payload(tag))
                if i == succeed_slot
                else (lambda r, s: (_ for _ in ()).throw(LLMTransientError(f"503 slot {s.slot} key=sk-or-matrix", status_code=503)))
            )
            for i in (1, 2, 3, 4)
        }
        res = FallbackLLMRouter(config=_four_mock_slots(handlers), sleep_fn=lambda _: None).generate(req)
        assert res.success is True
        assert res.routing.selected_slot == succeed_slot
        assert res.routing.fallback_count == succeed_slot - 1

    # Scenario G (empty content) & Scenario H (malformed JSON) & Scenario J (401 auth) -> Slot 4 recovers
    res_ghj = FallbackLLMRouter(
        config=_four_mock_slots(
            {
                1: lambda r, s: "",
                2: lambda r, s: "{bad json",
                3: lambda r, s: (_ for _ in ()).throw(LLMAuthError("401 bad sk-or-v1-secretmatrix", status_code=401)),
                4: lambda r, s: ok_payload("Slot4"),
            }
        ),
        sleep_fn=lambda _: None,
    ).generate(req)
    assert res_ghj.success is True
    assert res_ghj.routing.selected_slot == 4
    assert res_ghj.routing.fallback_count == 3
    assert set(["malformed_response", "authentication_error"]).issubset(set(res_ghj.routing.sanitized_error_categories))
    assert "sk-or-v1-secretmatrix" not in json.dumps(res_ghj.to_dict())


def test_reasoning_parameter_serialization_and_env_overrides(monkeypatch):
    import types
    from backend.llm import OpenAIOrCompatibleAdapter, build_openrouter_reasoning_payload

    monkeypatch.setattr("backend.llm.provider_factory._optional_import", lambda name: None)
    orig_httpx_client = httpx.Client

    # 1. Nemotron 3.5 Super VL serializes `reasoning={"enabled": False}` when enabled=False
    slot1_cfg = LLMProviderSlotConfig(
        slot=1,
        provider="openai_compatible",
        model="nvidia/nemotron-3.5-super-vl:free",
        base_url="https://openrouter.ai/api/v1",
        api_key=SecretStr("sk-or-v1-reasoning-test-key"),
        reasoning_enabled=False,
        max_retries=0,
    )
    assert build_openrouter_reasoning_payload(slot1_cfg) == {"enabled": False}
    assert slot1_cfg.to_safe_dict()["reasoning_enabled"] is False
    assert "sk-or-v1-reasoning-test-key" not in json.dumps(slot1_cfg.to_safe_dict())

    sent_bodies: List[dict[str, Any]] = []

    def _capture_transport(request: httpx.Request) -> httpx.Response:
        sent_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": '{"answer": "Verified [C1].", "cited_ids": ["C1"]}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
            },
        )

    transport = httpx.MockTransport(_capture_transport)
    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: orig_httpx_client(*a, **{**kw, "transport": transport}))

    req_json = LLMGenerationRequest(
        messages=[LLMMessage(role="user", content="Return JSON.")],
        response_format="json",
    )
    res1 = OpenAIOrCompatibleAdapter(slot1_cfg).generate(req_json)
    assert res1.parsed_json == {"answer": "Verified [C1].", "cited_ids": ["C1"]}
    assert sent_bodies[-1]["reasoning"] == {"enabled": False}
    assert sent_bodies[-1]["response_format"] == {"type": "json_object"}

    # 2. Particle-1 supports reasoning_effort serialization
    slot4_cfg = LLMProviderSlotConfig(
        slot=4,
        provider="openai_compatible",
        model="particle-ai/particle-1:free",
        base_url="https://openrouter.ai/api/v1",
        api_key=SecretStr("sk-or-v1-particle-test-key"),
        reasoning_effort="low",
        max_retries=0,
    )
    assert build_openrouter_reasoning_payload(slot4_cfg) == {"effort": "low"}
    OpenAIOrCompatibleAdapter(slot4_cfg).generate(req_json)
    assert sent_bodies[-1]["reasoning"] == {"effort": "low"}

    # 3. Custom OpenRouter capability with supports_max_tokens=True serializes max_tokens
    custom_budget_cfg = LLMProviderSlotConfig(
        slot=1,
        provider="openai_compatible",
        model="anthropic/claude-sonnet-4.5",
        base_url="https://openrouter.ai/api/v1",
        api_key=SecretStr("sk-or-v1-claude-test-key"),
        reasoning_max_tokens=256,
        provider_options={
            "reasoning_capabilities": {
                "supports_reasoning": True,
                "supports_enabled": True,
                "supports_max_tokens": True,
                "supports_exclude": True,
            }
        },
    )
    assert build_openrouter_reasoning_payload(custom_budget_cfg) == {"max_tokens": 256}

    # 4. SDK path forwards `extra_body={"reasoning": ...}` cleanly
    sdk_calls: List[dict[str, Any]] = []

    class _FakeCompletions:
        def create(self, **kwargs):
            sdk_calls.append(kwargs)
            return types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content='{"answer": "SDK ok"}'), finish_reason="stop")],
                usage=types.SimpleNamespace(prompt_tokens=5, completion_tokens=4, total_tokens=9),
            )

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=_FakeCompletions())

    monkeypatch.setattr("backend.llm.provider_factory._optional_import", lambda name: types.SimpleNamespace(OpenAI=_FakeOpenAI) if name == "openai" else None)
    OpenAIOrCompatibleAdapter(slot1_cfg).generate(req_json)
    assert sdk_calls[-1]["extra_body"] == {"reasoning": {"enabled": False}}

    # 5. Malformed env vars warn and degrade cleanly without crashing config loading
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-envreasoningsafe111")
    monkeypatch.setenv("RAG_LLM_1_REASONING_ENABLED", "invalid-bool")
    monkeypatch.setenv("RAG_LLM_4_REASONING_EFFORT", "unsupported-level")
    monkeypatch.setenv("RAG_LLM_4_REASONING_MAX_TOKENS", "-5")
    monkeypatch.setenv("RAG_LLM_2_REASONING_EXCLUDE", "true")
    env_cfg = {s.slot: s for s in load_llm_routing_config().slots}
    assert env_cfg[1].reasoning_enabled is False
    assert env_cfg[4].reasoning_effort is None
    assert env_cfg[4].reasoning_max_tokens is None
    assert env_cfg[2].reasoning_exclude is True


def test_unsupported_reasoning_controls_rejected_cleanly(monkeypatch):
    from backend.llm import OpenAIOrCompatibleAdapter, build_openrouter_reasoning_payload

    monkeypatch.setattr("backend.llm.provider_factory._optional_import", lambda name: None)

    def _forbid_http(*args, **kwargs):
        raise AssertionError("HTTP call must never be dispatched for unsupported reasoning controls")

    monkeypatch.setattr(httpx, "Client", _forbid_http)

    # 1. Invalid syntactic effort / simultaneous effort+max_tokens rejected by Pydantic model
    with pytest.raises(ValidationError):
        LLMProviderSlotConfig(slot=1, provider="openai_compatible", model="nvidia/nemotron-3.5-super-vl:free", reasoning_effort="extreme")
    with pytest.raises(ValidationError):
        LLMProviderSlotConfig(slot=4, provider="openai_compatible", model="particle-ai/particle-1:free", reasoning_effort="low", reasoning_max_tokens=200)

    # 2. Nemotron 3.5 Super VL rejects effort and max_tokens (omitted from OpenRouter metadata)
    for bad_kwargs in ({"reasoning_effort": "low"}, {"reasoning_max_tokens": 200}):
        bad_slot = LLMProviderSlotConfig(
            slot=1,
            provider="openai_compatible",
            model="nvidia/nemotron-3.5-super-vl:free",
            base_url="https://openrouter.ai/api/v1",
            api_key=SecretStr("sk-or-v1-secret123"),
            **bad_kwargs,
        )
        with pytest.raises(LLMConfigurationError) as exc_info:
            build_openrouter_reasoning_payload(bad_slot)
        assert exc_info.value.code == "UNSUPPORTED_REASONING_CONTROL"
        with pytest.raises(LLMConfigurationError):
            OpenAIOrCompatibleAdapter(bad_slot).generate(
                LLMGenerationRequest(messages=[LLMMessage(role="user", content="Hi")])
            )

    # 3. Mandatory-reasoning model rejects enabled=False or effort="none"
    mandatory_opts = {
        "reasoning_capabilities": {
            "supports_reasoning": True,
            "mandatory": True,
            "supports_enabled": True,
            "supports_effort": True,
            "supported_efforts": ["high", "medium", "low", "none"],
            "supports_exclude": True,
        }
    }
    with pytest.raises(LLMConfigurationError):
        build_openrouter_reasoning_payload(
            LLMProviderSlotConfig(
                slot=1,
                provider="openai_compatible",
                model="example/mandatory-thinker",
                base_url="https://openrouter.ai/api/v1",
                api_key=SecretStr("sk-or-v1-secret123"),
                reasoning_enabled=False,
                provider_options=mandatory_opts,
            )
        )
    with pytest.raises(LLMConfigurationError):
        build_openrouter_reasoning_payload(
            LLMProviderSlotConfig(
                slot=1,
                provider="openai_compatible",
                model="example/mandatory-thinker",
                base_url="https://openrouter.ai/api/v1",
                api_key=SecretStr("sk-or-v1-secret123"),
                reasoning_effort="none",
                provider_options=mandatory_opts,
            )
        )

    # 4. Non-OpenRouter provider rejects OpenRouter reasoning controls cleanly
    non_or_slot = LLMProviderSlotConfig(
        slot=1,
        provider="openai",
        model="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
        api_key=SecretStr("sk-openai-secret123"),
        reasoning_enabled=False,
    )
    with pytest.raises(LLMConfigurationError) as exc_non_or:
        OpenAIOrCompatibleAdapter(non_or_slot).generate(
            LLMGenerationRequest(messages=[LLMMessage(role="user", content="Hi")])
        )
    assert exc_non_or.value.code == "UNSUPPORTED_REASONING_CONTROL"

    # 5. FallbackLLMRouter recovers to Slot 2 when Slot 1 has an unsupported reasoning control
    router = FallbackLLMRouter(
        config=LLMRoutingConfig(
            fallback_enabled=True,
            slots=[
                LLMProviderSlotConfig(
                    slot=1,
                    provider="openai_compatible",
                    model="nvidia/nemotron-3.5-super-vl:free",
                    base_url="https://openrouter.ai/api/v1",
                    api_key=SecretStr("sk-or-v1-secret-slot1"),
                    priority=1,
                    reasoning_max_tokens=200,
                ),
                LLMProviderSlotConfig(
                    slot=2,
                    provider="mock",
                    model="nvidia/nemotron-3.5-lightning:free",
                    api_key=SecretStr("mock-key"),
                    priority=2,
                    provider_options={"mock_handler": lambda req, s: '{"answer": "Fallback ok"}'},
                ),
            ],
        ),
        sleep_fn=lambda _: None,
    )
    fb_res = router.generate(
        LLMGenerationRequest(messages=[LLMMessage(role="user", content="Test")], response_format="json")
    )
    assert fb_res.success is True
    assert fb_res.routing.selected_slot == 2
    assert fb_res.routing.attempts[0].error_code == "UNSUPPORTED_REASONING_CONTROL"
    assert "sk-or-v1-secret-slot1" not in json.dumps(fb_res.to_dict())


def test_empty_content_and_exclude_does_not_bypass_truncation_guard(monkeypatch):
    from backend.llm import OpenAIOrCompatibleAdapter

    monkeypatch.setattr("backend.llm.provider_factory._optional_import", lambda name: None)
    orig_httpx_client = httpx.Client

    slot_excl = LLMProviderSlotConfig(
        slot=1,
        provider="openai_compatible",
        model="nvidia/nemotron-3.5-super-vl:free",
        base_url="https://openrouter.ai/api/v1",
        api_key=SecretStr("sk-or-v1-excl-test-secret"),
        reasoning_exclude=True,
        max_retries=0,
    )
    adapter = OpenAIOrCompatibleAdapter(slot_excl)

    # 1. reasoning.exclude=True sends {"exclude": True} and STILL fails closed when tokens exhaust (finish_reason="length", content="")
    recorded: List[dict[str, Any]] = []

    def _length_empty_dispatch(request: httpx.Request) -> httpx.Response:
        recorded.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": ""}, "finish_reason": "length"}],
                "usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 400,
                    "total_tokens": 900,
                    "completion_tokens_details": {"reasoning_tokens": 400},
                },
            },
        )

    transport_len = httpx.MockTransport(_length_empty_dispatch)
    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: orig_httpx_client(*a, **{**kw, "transport": transport_len}))

    with pytest.raises(LLMMalformedResponseError) as exc_len:
        adapter.generate(
            LLMGenerationRequest(messages=[LLMMessage(role="user", content="Q")], response_format="json")
        )
    assert recorded[-1]["reasoning"] == {"exclude": True}
    assert exc_len.value.code == "INCOMPLETE_RESPONSE"

    # 2. Empty content on finish_reason="stop" fails cleanly in both text & JSON modes
    transport_empty = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={"choices": [{"message": {"content": "", "reasoning": "still thinking..."}, "finish_reason": "stop"}]},
        )
    )
    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: orig_httpx_client(*a, **{**kw, "transport": transport_empty}))

    with pytest.raises(LLMMalformedResponseError) as exc_txt:
        adapter.generate(
            LLMGenerationRequest(messages=[LLMMessage(role="user", content="Q")], response_format="text")
        )
    assert exc_txt.value.code == "EMPTY_RESPONSE"

    with pytest.raises(LLMMalformedResponseError):
        adapter.generate(
            LLMGenerationRequest(messages=[LLMMessage(role="user", content="Q")], response_format="json")
        )