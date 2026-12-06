"""
Multi-Provider LLM Package (`backend/llm`).

Provides up to 4 configurable OpenRouter (`openai_compatible`) provider/model slots:
- Slot 1 (Primary): `nvidia/nemotron-3.5-super-vl:free` (native JSON mode)
- Slot 2 (Fallback 1): `nvidia/nemotron-3.5-lightning:free` (local JSON parsing)
- Slot 3 (Fallback 2): `inclusionai/ling-3.2-flash:free` (native JSON mode)
- Slot 4 (Fallback 3): `particle-ai/particle-1:free` (native JSON mode)
with unified provider adapters, exponential backoff retries, circuit breakers,
automatic fallback routing, and credential-safe telemetry.
"""

from backend.llm.config import LLMRoutingConfig, get_safe_llm_config_summary, load_llm_routing_config
from backend.llm.exceptions import (
    LLMAllProvidersFailedError,
    LLMAuthError,
    LLMConfigurationError,
    LLMMalformedResponseError,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
    LLMRouterError,
    LLMTransientError,
    LLMValidationError,
)
from backend.llm.fallback_router import FallbackLLMRouter
from backend.llm.models import (
    LLMGenerationRequest,
    LLMMessage,
    LLMProviderResponse,
    LLMProviderSlotConfig,
    LLMRouterResult,
    ProviderAttemptRecord,
    RoutingMetadata,
    VALID_REASONING_EFFORTS,
)
from backend.llm.provider_factory import (
    AnthropicAdapter,
    GoogleGeminiAdapter,
    GroqAdapter,
    MockLLMProviderAdapter,
    OpenAIOrCompatibleAdapter,
    ProviderFactory,
    ReasoningCapabilities,
    build_default_provider_registry,
    build_openrouter_reasoning_payload,
    resolve_reasoning_capabilities,
)
from backend.llm.provider_registry import (
    BaseLLMProviderAdapter,
    ProviderRegistry,
    classify_provider_exception,
)
from backend.llm.response_parser import extract_json_payload, sanitize_error_text

__all__ = [
    "AnthropicAdapter",
    "BaseLLMProviderAdapter",
    "FallbackLLMRouter",
    "GoogleGeminiAdapter",
    "GroqAdapter",
    "LLMAllProvidersFailedError",
    "LLMAuthError",
    "LLMConfigurationError",
    "LLMGenerationRequest",
    "LLMMalformedResponseError",
    "LLMMessage",
    "LLMProviderResponse",
    "LLMProviderSlotConfig",
    "LLMQuotaExhaustedError",
    "LLMRateLimitError",
    "LLMRouterError",
    "LLMRouterResult",
    "LLMRoutingConfig",
    "LLMTransientError",
    "LLMValidationError",
    "MockLLMProviderAdapter",
    "OpenAIOrCompatibleAdapter",
    "ProviderAttemptRecord",
    "ProviderFactory",
    "ProviderRegistry",
    "ReasoningCapabilities",
    "RoutingMetadata",
    "VALID_REASONING_EFFORTS",
    "build_default_provider_registry",
    "build_openrouter_reasoning_payload",
    "classify_provider_exception",
    "extract_json_payload",
    "get_safe_llm_config_summary",
    "load_llm_routing_config",
    "resolve_reasoning_capabilities",
    "sanitize_error_text",
]
