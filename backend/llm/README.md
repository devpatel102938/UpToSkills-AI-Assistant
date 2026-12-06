# Phase 9 / Stage 3 — Four-Slot Multi-Provider LLM Router (`backend/llm`)

`backend/llm` implements the **Four-Slot Multi-Provider Intelligent Fallback Architecture** consumed by Phase 9 evidence evaluation and Phase 10 grounded answer generation.

## Configured Active Slots

- **Slot 1 — Primary (OpenRouter):** `openai_compatible` (`nvidia/nemotron-3.5-super-vl:free`, base URL `https://openrouter.ai/api/v1`, `supports_json_mode=True`, shared credential `OPENROUTER_API_KEY`)
- **Slot 2 — Fallback 1 (OpenRouter):** `openai_compatible` (`nvidia/nemotron-3.5-lightning:free`, base URL `https://openrouter.ai/api/v1`, `supports_json_mode=False`, shared credential `OPENROUTER_API_KEY`)
- **Slot 3 — Fallback 2 (OpenRouter):** `openai_compatible` (`inclusionai/ling-3.2-flash:free`, base URL `https://openrouter.ai/api/v1`, `supports_json_mode=True`, shared credential `OPENROUTER_API_KEY`)
- **Slot 4 — Fallback 3 (OpenRouter):** `openai_compatible` (`particle-ai/particle-1:free`, base URL `https://openrouter.ai/api/v1`, `supports_json_mode=True`, shared credential `OPENROUTER_API_KEY`)

Exact registered provider identifiers are verified directly in [provider_registry.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/llm/provider_registry.py) and [provider_factory.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/llm/provider_factory.py). Priorities stay configurable via `RAG_LLM_1_PRIORITY` through `RAG_LLM_4_PRIORITY` so slot ordering can be changed without code edits.

## Architecture Overview

| Module | Responsibility |
|---|---|
| [config.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/llm/config.py) | Dynamically loads up to 4 provider/model slots (`LLMRoutingConfig`), enforces unique slot IDs, and orders them deterministically by `(priority, slot)` |
| [models.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/llm/models.py) | Pydantic models enforcing `1 <= slot <= 4`, `SecretStr` key storage, and credential-free `RoutingMetadata` |
| [provider_registry.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/llm/provider_registry.py) | `BaseLLMProviderAdapter` contract, provider registry, and HTTP/SDK exception normalization |
| [provider_factory.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/llm/provider_factory.py) | `OpenAIOrCompatibleAdapter` (`openai_compatible` / `openrouter` over `httpx` or `openai` SDK), `GoogleGeminiAdapter`, and offline `mock` adapter |
| [fallback_router.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/llm/fallback_router.py) | `FallbackLLMRouter` with request validation, bounded retries, jittered exponential backoff, cooldown/circuit breaker, and automatic failover across Slots 1–4 |
| [response_parser.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/llm/response_parser.py) | Strict JSON object extraction (`extract_json_payload`) paired with secret redaction |
| [exceptions.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/llm/exceptions.py) | Credential redaction (`sanitize_error_text`) and distinct exceptions for validation, config, credentials, rate limits, quota, 5xx/timeouts, and malformed payloads |

## Environment Mapping

Configure API keys locally inside `.env` (see [env.example](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/env.example)); never commit real keys or hardcode credentials:

| Slot | Provider Identifier | Model ID | Environment Variables |
|---|---|---|---|
| **Slot 1 (Primary)** | `openai_compatible` | `nvidia/nemotron-3.5-super-vl:free` | `OPENROUTER_API_KEY`, optional `RAG_LLM_1_API_KEY` or `RAG_LLM_1_*` overrides |
| **Slot 2 (Fallback 1)** | `openai_compatible` | `nvidia/nemotron-3.5-lightning:free` | `OPENROUTER_API_KEY`, optional `RAG_LLM_2_SUPPORTS_JSON=false` or `RAG_LLM_2_*` overrides |
| **Slot 3 (Fallback 2)** | `openai_compatible` | `inclusionai/ling-3.2-flash:free` | `OPENROUTER_API_KEY`, optional `RAG_LLM_3_*` overrides |
| **Slot 4 (Fallback 3)** | `openai_compatible` | `particle-ai/particle-1:free` | `OPENROUTER_API_KEY`, optional `RAG_LLM_4_*` overrides |

Optional per-slot tuning (`_PRIORITY`, `_ENABLED`, `_TIMEOUT_SECONDS`, `_MAX_RETRIES`, `_MAX_TOKENS`, `_TEMPERATURE`, `_SUPPORTS_JSON`, `_REASONING_ENABLED`, `_REASONING_EFFORT`, `_REASONING_MAX_TOKENS`, `_REASONING_EXCLUDE`) and global settings (`RAG_LLM_FALLBACK_ENABLED`, `RAG_LLM_COOLDOWN_SECONDS`, `RAG_LLM_CIRCUIT_BREAKER_THRESHOLD`) are read dynamically via [config.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/llm/config.py). Note: Slot 1 (`nvidia/nemotron-3.5-super-vl:free`) defaults `reasoning_enabled=false` because OpenRouter model metadata reports `mandatory=false` without `supported_efforts` or `supports_max_tokens`; unsupported per-model reasoning controls are rejected before network dispatch with `LLMConfigurationError`, and `reasoning_exclude` is never used as a token-saving control because it only omits reasoning from the response payload.

## Automatic Fallback & Resilience Policy

1. **Request validation first:** Empty or whitespace-only requests fail immediately with `LLMValidationError` without switching providers.
2. **Credential & unavailable-model errors:** Invalid keys (`401`/`403` -> `LLMAuthError`), missing keys/models/SDK (`LLMConfigurationError`), unavailable models (`400`/`404`/`422` / `"no endpoints found"`), and exhausted billing quota (`LLMQuotaExhaustedError`) skip redundant retries on the failing slot, enter per-slot cooldown, record a sanitized diagnostic error, and fail over to the next configured slot.
3. **Rate limits (429), 5xx, timeouts, network failures:** Retry up to `max_retries` using exponential backoff with jitter, then record per-slot cooldown/circuit-breaker state and fall back cleanly `Slot 1 -> Slot 2 -> Slot 3 -> Slot 4`.
4. **Secret protection:** API keys use Pydantic `SecretStr` and are stripped by `sanitize_error_text` before creating logs or `RoutingMetadata`.

## Running Tests (Zero Real Credentials Required)

Mocked unit and routing tests run offline by default without consuming quota:

```powershell
python -m pytest -p no:cacheprovider backend/tests/test_llm_fallback_router.py -v
```

### Opt-In Live Connectivity & Smoke Check (`--live`)

Run offline dry-run verification (no network calls):

```powershell
python backend/scripts/phase9_live_smoke.py
```

Run opt-in live provider probes against `.env` credentials:

```powershell
python backend/scripts/phase9_live_smoke.py --live
python backend/scripts/phase9_live_smoke.py --live --only-slot 4
python backend/scripts/phase9_live_smoke.py --live --test-live-fallback
```

## Production Prerequisites

- Populate `OPENROUTER_API_KEY` (shared OpenRouter key across Slots 1–4, optionally overridden per slot via `RAG_LLM_<slot>_API_KEY`) inside `.env`.
- All four default slots (`openai_compatible` over `https://openrouter.ai/api/v1`) work directly over installed `httpx`. Install all backend dependencies via:
```powershell
pip install -r backend/requirements.txt
```
