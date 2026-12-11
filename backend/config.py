"""
Configuration settings for the RAG ingestion pipeline.
Provides configurable parameters for file storage, database paths,
allowed extensions, and file size limits across categories.
"""

import logging
import math
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger("rag.config")

# Base repository and backend paths
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent


def load_environment() -> List[Path]:
    """
    Discovers and loads .env files from project directories regardless of cwd.
    Searches PROJECT_ROOT, BACKEND_DIR, PROJECT_ROOT.parent, and current working directory.
    Returns list of successfully loaded .env file paths.
    """
    loaded: List[Path] = []
    try:
        from dotenv import load_dotenv
    except ImportError:
        logger.debug("python-dotenv not installed; relying on existing environment variables.")
        return loaded

    candidate_dirs = [
        PROJECT_ROOT,
        BACKEND_DIR,
        PROJECT_ROOT.parent,
        Path.cwd(),
    ]
    seen: Set[Path] = set()
    for directory in candidate_dirs:
        try:
            env_file = (directory / ".env").resolve()
            if env_file.is_file() and env_file not in seen:
                seen.add(env_file)
                load_dotenv(dotenv_path=env_file, override=False)
                loaded.append(env_file)
        except Exception as exc:
            logger.debug("Error checking .env in %s: %s", directory, exc)
    return loaded


LOADED_ENV_FILES = load_environment()


def resolve_tesseract_cmd() -> str:
    """
    Resolves the Tesseract executable path from environment, config, or well-known locations.
    Handles relative paths, quoted paths, and ensures path existence.
    """
    raw_cmd = os.getenv("TESSERACT_CMD", "").strip("\"' ")
    if raw_cmd:
        # Check as absolute or existing path directly
        candidate = Path(raw_cmd)
        if candidate.is_file():
            return str(candidate.resolve())

        # Check relative to project directories
        for base in (PROJECT_ROOT, BACKEND_DIR, PROJECT_ROOT.parent, Path.cwd()):
            resolved = (base / raw_cmd).resolve()
            if resolved.is_file():
                return str(resolved)

        return raw_cmd  # Return raw path so caller can report specific missing target

    # Check parent directory (e.g. E:/RAG/tesseract.exe)
    parent_tesseract = (PROJECT_ROOT.parent / "tesseract.exe").resolve()
    if parent_tesseract.is_file():
        return str(parent_tesseract)

    # Check project root directory
    proj_tesseract = (PROJECT_ROOT / "tesseract.exe").resolve()
    if proj_tesseract.is_file():
        return str(proj_tesseract)

    # Check system PATH
    which_path = shutil.which("tesseract")
    if which_path:
        return str(Path(which_path).resolve())

    # Standard Windows install locations
    candidate_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Tesseract-OCR\tesseract.exe"),
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
    ]
    for p in candidate_paths:
        if p and Path(p).is_file():
            return str(Path(p).resolve())

    return ""


# Storage configuration
DEFAULT_STORAGE_DIR = BACKEND_DIR / "storage" / "uploads"
DEFAULT_DB_PATH = BACKEND_DIR / "storage" / "metadata.db"
DEFAULT_EXTRACTED_DIR = BACKEND_DIR / "storage" / "extracted"
DEFAULT_TRANSCRIPTS_DIR = BACKEND_DIR / "storage" / "transcripts"

STORAGE_BASE_DIR = Path(os.getenv("RAG_STORAGE_DIR", str(DEFAULT_STORAGE_DIR)))
METADATA_DB_PATH = Path(os.getenv("RAG_METADATA_DB_PATH", str(DEFAULT_DB_PATH)))
EXTRACTED_DIR = Path(os.getenv("RAG_EXTRACTED_DIR", str(DEFAULT_EXTRACTED_DIR)))
TRANSCRIPTS_DIR = Path(os.getenv("RAG_TRANSCRIPTS_DIR", str(DEFAULT_TRANSCRIPTS_DIR)))

# Category-specific directory mappings
CATEGORY_DIRECTORIES = {
    "documents": "documents",
    "images": "images",
    "videos": "videos",
    "audio": "audio",
}

# Allowed extensions categorized
ALLOWED_EXTENSIONS: Dict[str, Set[str]] = {
    "documents": {".pdf", ".docx", ".txt"},
    "images": {".png", ".jpg", ".jpeg", ".webp"},
    "videos": {".mp4", ".mov", ".avi", ".mkv", ".webm"},
    "audio": {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"},
}

# Inverted mapping: extension -> category
EXTENSION_TO_CATEGORY: Dict[str, str] = {}
for category, extensions in ALLOWED_EXTENSIONS.items():
    for ext in extensions:
        EXTENSION_TO_CATEGORY[ext] = category

# MIME types mapping for standard verification
ALLOWED_MIME_TYPES: Dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
}

# Configurable size limits (in Megabytes)
# Can be overridden using environment variables
DEFAULT_MAX_SIZES_MB = {
    "documents": int(os.getenv("MAX_DOC_SIZE_MB", "25")),
    "images": int(os.getenv("MAX_IMG_SIZE_MB", "15")),
    "videos": int(os.getenv("MAX_VID_SIZE_MB", "100")),
    "audio": int(os.getenv("MAX_AUDIO_SIZE_MB", "50")),
    "global": int(os.getenv("MAX_GLOBAL_SIZE_MB", "150")),
}

# Size limits converted to bytes
MAX_SIZES_BYTES = {
    k: v * 1024 * 1024 for k, v in DEFAULT_MAX_SIZES_MB.items()
}

# Enable or disable duplicate detection
ENABLE_DUPLICATE_DETECTION = os.getenv("ENABLE_DUPLICATE_DETECTION", "true").lower() in ("true", "1", "yes")

# Whisper Speech-to-Text configuration
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "tiny")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

# Phase 4: Vector Storage & Embedding Configuration
DEFAULT_CHROMA_DIR = BACKEND_DIR / "storage" / "chroma"
CHROMA_PERSIST_DIR = Path(os.getenv("RAG_CHROMA_DIR", str(DEFAULT_CHROMA_DIR)))
CHROMA_COLLECTION_NAME = os.getenv("RAG_CHROMA_COLLECTION", "uptoskills_rag")

EMBEDDING_MODEL_NAME = os.getenv("RAG_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_DIMENSION = int(os.getenv("RAG_EMBEDDING_DIMENSION", "384"))
EMBEDDING_DEVICE = os.getenv("RAG_EMBEDDING_DEVICE", "cpu")
EMBEDDING_BATCH_SIZE = int(os.getenv("RAG_EMBEDDING_BATCH_SIZE", "32"))
EMBEDDING_NORMALIZE = os.getenv("RAG_EMBEDDING_NORMALIZE", "true").lower() in ("true", "1", "yes")

# Phase 5: Multimodal Ingestion (OCR & Video Transcription)
TESSERACT_CMD = resolve_tesseract_cmd()


def is_multimodal_enabled() -> bool:
    """Evaluates `RAG_ENABLE_MULTIMODAL` consistently from runtime environment (default False)."""
    raw = os.getenv("RAG_ENABLE_MULTIMODAL")
    if raw is None or not raw.strip():
        return False
    return raw.strip().lower() in ("true", "1", "yes", "on")


ENABLE_MULTIMODAL = is_multimodal_enabled()

# Phase 6: Curated Platform Knowledge Base (separate collection from Phase 4/5 staging)
KB_VERSION = os.getenv("RAG_KB_VERSION", "0.4")
KB_COLLECTION_NAME = os.getenv("RAG_KB_COLLECTION", "uptoskills_kb_v0_4")
DEFAULT_KB_SOURCE_PATH = BACKEND_DIR.parent / "data" / "UpToSkills_Data_Collection" / "uptoskills_collection.json"
KB_SOURCE_PATH = Path(
    os.getenv("UPTOSKILLS_COLLECTION_JSON")
    or os.getenv("RAG_KB_SOURCE_PATH")
    or str(DEFAULT_KB_SOURCE_PATH)
)
KB_MAX_CHUNK_CHARS = int(os.getenv("RAG_KB_MAX_CHUNK_CHARS", "900"))
KB_MAX_CHUNK_TOKENS = int(os.getenv("RAG_KB_MAX_CHUNK_TOKENS", "512"))
KB_MIN_CHUNK_CHARS = int(os.getenv("RAG_KB_MIN_CHUNK_CHARS", "30"))
KB_MIN_SIMILARITY = float(os.getenv("RAG_KB_MIN_SIMILARITY", "0.25"))
KB_STRONG_SIMILARITY = float(os.getenv("RAG_KB_STRONG_SIMILARITY", "0.40"))
KB_MIN_KEYWORD_OVERLAP = float(os.getenv("RAG_KB_MIN_KEYWORD_OVERLAP", "0.34"))

# Phase 7: Query Understanding & Domain Classification
# Note: thresholds apply to heuristic routing scores in [0.0, 1.0],
# not calibrated probabilities.
QUERY_MAX_LENGTH = int(os.getenv("RAG_QUERY_MAX_LENGTH", "1000"))
QUERY_DOMAIN_CONFIDENCE_THRESHOLD = float(os.getenv("RAG_QUERY_DOMAIN_THRESHOLD", "0.60"))
QUERY_INTENT_CONFIDENCE_THRESHOLD = float(os.getenv("RAG_QUERY_INTENT_THRESHOLD", "0.55"))
QUERY_OVERALL_CONFIDENCE_THRESHOLD = float(os.getenv("RAG_QUERY_CONFIDENCE_THRESHOLD", "0.60"))
QUERY_AMBIGUITY_MARGIN = float(os.getenv("RAG_QUERY_AMBIGUITY_MARGIN", "0.15"))
QUERY_OUT_OF_DOMAIN_THRESHOLD = float(os.getenv("RAG_QUERY_OOD_THRESHOLD", "0.35"))

# Phase 8: Semantic Retrieval Engine
RETRIEVAL_DEFAULT_TOP_K = int(os.getenv("RAG_RETRIEVAL_DEFAULT_TOP_K", "5"))
RETRIEVAL_MAX_TOP_K = int(os.getenv("RAG_RETRIEVAL_MAX_TOP_K", "20"))
UPLOADED_DOC_MIN_SIMILARITY = float(os.getenv("RAG_UPLOADED_MIN_SIMILARITY", "0.20"))
HYBRID_TOP_K_PER_SOURCE = int(os.getenv("RAG_HYBRID_TOP_K_PER_SOURCE", "4"))


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in ("true", "1", "yes", "on"):
        return True
    if lowered in ("false", "0", "no", "off"):
        return False
    logger.warning("Invalid boolean env var %s=%r; falling back to default %r.", name, raw, default)
    return default


def _env_opt_bool(name: str, default: Optional[bool]) -> Optional[bool]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in ("true", "1", "yes", "on"):
        return True
    if lowered in ("false", "0", "no", "off"):
        return False
    logger.warning("Invalid boolean env var %s=%r; falling back to default %r.", name, raw, default)
    return default


def _env_float(name: str, default: Optional[float]) -> Optional[float]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError:
        logger.warning("Invalid float env var %s=%r; falling back to default %r.", name, raw, default)
        return default
    if not math.isfinite(val):
        logger.warning("Non-finite float env var %s=%r; falling back to default %r.", name, raw, default)
        return default
    return val


def _env_int(name: str, default: Optional[int]) -> Optional[int]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        logger.warning("Invalid integer env var %s=%r; falling back to default %r.", name, raw, default)
        return default


def _env_opt_positive_int(name: str, default: Optional[int] = None) -> Optional[int]:
    val = _env_int(name, default)
    if val is None:
        return None
    if val < 1 or val > 32768:
        logger.warning(
            "Out-of-range positive integer env var %s=%r; falling back to default %r.",
            name,
            val,
            default,
        )
        return default
    return val


# Phase 9 / Stage 3: Four-Slot, Multi-Provider LLM Routing & Evidence/Context Settings
# All four default slots use OpenRouter's OpenAI-compatible API and can share
# OPENROUTER_API_KEY. A slot-specific RAG_LLM_<slot>_API_KEY overrides the shared key.
# Defaults are free model variants for evaluation; free endpoints are rate-limited
# and must not receive confidential or personal information.
LLM_FALLBACK_ENABLED = _env_bool("RAG_LLM_FALLBACK_ENABLED", True)
LLM_DEFAULT_TIMEOUT_SECONDS = _env_float("RAG_LLM_TIMEOUT_SECONDS", 30.0) or 30.0
_raw_def_retries = _env_int("RAG_LLM_MAX_RETRIES", 2)
LLM_DEFAULT_MAX_RETRIES = 2 if _raw_def_retries is None else _raw_def_retries
LLM_DEFAULT_MAX_TOKENS = _env_int("RAG_LLM_MAX_TOKENS", 1024) or 1024
_raw_def_temp = _env_float("RAG_LLM_TEMPERATURE", 0.0)
LLM_DEFAULT_TEMPERATURE = 0.0 if _raw_def_temp is None else _raw_def_temp
LLM_COOLDOWN_SECONDS = _env_float("RAG_LLM_COOLDOWN_SECONDS", 30.0) or 30.0
LLM_CIRCUIT_BREAKER_THRESHOLD = _env_int("RAG_LLM_CIRCUIT_BREAKER_THRESHOLD", 3) or 3
LLM_RETRY_BASE_DELAY_SECONDS = _env_float("RAG_LLM_RETRY_BASE_DELAY_SECONDS", 0.5) or 0.5
LLM_RETRY_MAX_DELAY_SECONDS = _env_float("RAG_LLM_RETRY_MAX_DELAY_SECONDS", 8.0) or 8.0


def _env_str(name: str, default: str) -> str:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip()


OPENROUTER_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_BASE_URL = _env_str("OPENROUTER_BASE_URL", OPENROUTER_DEFAULT_BASE_URL)
_OPENAI_COMPATIBLE_PROVIDERS = ("openai_compatible", "openrouter", "openai", "custom_http")

LLM_SLOT_COUNT = 4
LLM_SLOT_DEFAULTS: Dict[int, Dict[str, object]] = {
    1: {
        "provider": "openai_compatible",
        "model": "nvidia/nemotron-3.5-super-vl:free",
        "base_url": OPENROUTER_DEFAULT_BASE_URL,
        "priority": 1,
        "supports_json_mode": True,
        # OpenRouter model metadata reports `"reasoning"` supported with `mandatory: false`
        # (and omits `supported_efforts` / `supports_max_tokens`), so disabling reasoning by
        # default prevents hidden thinking tokens from exhausting bounded JSON answer budgets.
        "reasoning_enabled": False,
    },
    2: {
        "provider": "openai_compatible",
        "model": "nvidia/nemotron-3.5-lightning:free",
        "base_url": OPENROUTER_DEFAULT_BASE_URL,
        "priority": 2,
        # The free variant does not list response_format support. The application
        # still requests JSON in its prompt and validates the returned JSON locally.
        "supports_json_mode": False,
    },
    3: {
        "provider": "openai_compatible",
        "model": "inclusionai/ling-3.2-flash:free",
        "base_url": OPENROUTER_DEFAULT_BASE_URL,
        "priority": 3,
        "supports_json_mode": True,
    },
    4: {
        "provider": "openai_compatible",
        "model": "particle-ai/particle-1:free",
        "base_url": OPENROUTER_DEFAULT_BASE_URL,
        "priority": 4,
        "supports_json_mode": True,
    },
}

LLM_SLOT_ENV_SPECS: Dict[int, Dict[str, str]] = {
    slot: {
        "provider_env": f"RAG_LLM_{slot}_PROVIDER",
        "model_env": f"RAG_LLM_{slot}_MODEL",
        "api_key_env": f"RAG_LLM_{slot}_API_KEY",
        "shared_api_key_env": "OPENROUTER_API_KEY",
        "priority_env": f"RAG_LLM_{slot}_PRIORITY",
        "enabled_env": f"RAG_LLM_{slot}_ENABLED",
        "timeout_env": f"RAG_LLM_{slot}_TIMEOUT_SECONDS",
        "max_retries_env": f"RAG_LLM_{slot}_MAX_RETRIES",
        "max_tokens_env": f"RAG_LLM_{slot}_MAX_TOKENS",
        "temperature_env": f"RAG_LLM_{slot}_TEMPERATURE",
        "base_url_env": f"RAG_LLM_{slot}_BASE_URL",
        "supports_json_env": f"RAG_LLM_{slot}_SUPPORTS_JSON",
        "reasoning_enabled_env": f"RAG_LLM_{slot}_REASONING_ENABLED",
        "reasoning_effort_env": f"RAG_LLM_{slot}_REASONING_EFFORT",
        "reasoning_max_tokens_env": f"RAG_LLM_{slot}_REASONING_MAX_TOKENS",
        "reasoning_exclude_env": f"RAG_LLM_{slot}_REASONING_EXCLUDE",
    }
    for slot in range(1, LLM_SLOT_COUNT + 1)
}


def resolve_llm_slot_env_values(
    *,
    default_timeout: Optional[float] = None,
    default_retries: Optional[int] = None,
    default_max_tokens: Optional[int] = None,
    default_temperature: Optional[float] = None,
) -> List[Dict[str, object]]:
    """
    Reads the configured LLM provider slots dynamically from environment variables
    without mutating or exposing secret values.

    All four OpenAI-compatible OpenRouter slots use `RAG_LLM_<slot>_API_KEY`
    when explicitly set, or fall back to the shared `OPENROUTER_API_KEY`.
    """
    resolved_timeout = (
        _env_float("RAG_LLM_TIMEOUT_SECONDS", LLM_DEFAULT_TIMEOUT_SECONDS)
        if default_timeout is None
        else default_timeout
    )
    resolved_retries = (
        _env_int("RAG_LLM_MAX_RETRIES", LLM_DEFAULT_MAX_RETRIES)
        if default_retries is None
        else default_retries
    )
    resolved_max_tokens = (
        _env_int("RAG_LLM_MAX_TOKENS", LLM_DEFAULT_MAX_TOKENS)
        if default_max_tokens is None
        else default_max_tokens
    )
    resolved_temperature = (
        _env_float("RAG_LLM_TEMPERATURE", LLM_DEFAULT_TEMPERATURE)
        if default_temperature is None
        else default_temperature
    )

    slots: List[Dict[str, object]] = []
    for slot, spec in LLM_SLOT_ENV_SPECS.items():
        defaults = LLM_SLOT_DEFAULTS[slot]
        default_provider = str(defaults["provider"]).lower()
        provider = _env_str(spec["provider_env"], default_provider).lower()
        model = _env_str(spec["model_env"], str(defaults["model"]))

        explicit_base_url = _env_str(spec["base_url_env"], "")
        shared_key_env = spec.get("shared_api_key_env", "")
        if explicit_base_url:
            base_url = explicit_base_url
        elif shared_key_env == "OPENROUTER_API_KEY":
            if provider in ("openai_compatible", "openrouter"):
                base_url = _env_str("OPENROUTER_BASE_URL", str(defaults["base_url"]))
            else:
                base_url = ""
        elif provider == default_provider:
            base_url = str(defaults["base_url"])
        elif provider == "openrouter":
            base_url = _env_str("OPENROUTER_BASE_URL", OPENROUTER_DEFAULT_BASE_URL)
        else:
            base_url = ""

        explicit_key = os.getenv(spec["api_key_env"], "").strip()
        if explicit_key:
            api_key = explicit_key
        elif (
            shared_key_env
            and provider in _OPENAI_COMPATIBLE_PROVIDERS
            and (
                "openrouter" in base_url.lower()
                or provider == "openrouter"
                or (not explicit_base_url and provider == "openai_compatible")
            )
        ):
            api_key = os.getenv(shared_key_env, "").strip()
        else:
            api_key = ""

        raw_priority = _env_int(spec["priority_env"], int(defaults["priority"]))
        priority = int(defaults["priority"]) if raw_priority is None else raw_priority

        default_reasoning_enabled: Optional[bool] = defaults.get("reasoning_enabled")  # type: ignore[assignment]
        is_default_openrouter_model = (
            provider == default_provider
            and model == str(defaults["model"])
            and "openrouter" in base_url.lower()
        )
        reasoning_enabled = _env_opt_bool(
            spec["reasoning_enabled_env"],
            default_reasoning_enabled if is_default_openrouter_model else None,
        )
        raw_effort = _env_str(spec["reasoning_effort_env"], "").lower()
        reasoning_effort: Optional[str] = None
        if raw_effort:
            if raw_effort in ("max", "xhigh", "high", "medium", "low", "minimal", "none"):
                reasoning_effort = raw_effort
            else:
                logger.warning(
                    "Invalid reasoning effort env var %s=%r; ignoring value.",
                    spec["reasoning_effort_env"],
                    raw_effort,
                )
        reasoning_max_tokens = _env_opt_positive_int(spec["reasoning_max_tokens_env"], None)
        if reasoning_effort is not None and reasoning_max_tokens is not None:
            logger.warning(
                "Both %s and %s are set; ignoring %s because effort and max_tokens cannot both be set.",
                spec["reasoning_effort_env"],
                spec["reasoning_max_tokens_env"],
                spec["reasoning_max_tokens_env"],
            )
            reasoning_max_tokens = None
        reasoning_exclude = _env_opt_bool(spec["reasoning_exclude_env"], None)

        slots.append(
            {
                "slot": slot,
                "provider": provider,
                "model": model,
                "api_key": api_key,
                "priority": priority,
                "enabled": _env_bool(spec["enabled_env"], True),
                "timeout_seconds": _env_float(spec["timeout_env"], resolved_timeout),
                "max_retries": _env_int(spec["max_retries_env"], resolved_retries),
                "max_tokens": _env_int(spec["max_tokens_env"], resolved_max_tokens),
                "temperature": _env_float(spec["temperature_env"], resolved_temperature),
                "base_url": base_url,
                "supports_json_mode": _env_bool(
                    spec["supports_json_env"], bool(defaults["supports_json_mode"])
                ),
                "reasoning_enabled": reasoning_enabled,
                "reasoning_effort": reasoning_effort,
                "reasoning_max_tokens": reasoning_max_tokens,
                "reasoning_exclude": reasoning_exclude,
            }
        )
    return slots


def get_llm_slot_env_values() -> List[Dict[str, object]]:
    """
    Reads the configured LLM provider slots from environment variables
    without mutating or exposing secret values.
    """
    return resolve_llm_slot_env_values()


# Phase 9: Evidence Evaluation & Context Building
PHASE9_ENABLE_LLM_EVALUATION = _env_bool("RAG_PHASE9_ENABLE_LLM_EVALUATION", False)
PHASE9_MIN_RELEVANCE_SCORE = float(os.getenv("RAG_PHASE9_MIN_RELEVANCE_SCORE", "0.22"))
PHASE9_HIGH_RELEVANCE_SCORE = float(os.getenv("RAG_PHASE9_HIGH_RELEVANCE_SCORE", "0.55"))
PHASE9_DUPLICATE_SIMILARITY_THRESHOLD = float(
    os.getenv("RAG_PHASE9_DUPLICATE_THRESHOLD", "0.88")
)
PHASE9_CONTEXT_MAX_TOKENS = int(os.getenv("RAG_PHASE9_CONTEXT_MAX_TOKENS", "2400"))
PHASE9_CONTEXT_MAX_EVIDENCE_ITEMS = int(os.getenv("RAG_PHASE9_CONTEXT_MAX_ITEMS", "10"))
PHASE9_HYBRID_MIN_PER_SOURCE = int(os.getenv("RAG_PHASE9_HYBRID_MIN_PER_SOURCE", "1"))

# Phase 10: Grounded Answer Generation & Response Orchestration
PHASE10_MAX_ANSWER_TOKENS = int(os.getenv("RAG_PHASE10_MAX_TOKENS", "700"))
PHASE10_TEMPERATURE = float(os.getenv("RAG_PHASE10_TEMPERATURE", "0.0"))
PHASE10_MAX_PROMPT_TOKENS = int(os.getenv("RAG_PHASE10_MAX_PROMPT_TOKENS", "3000"))
PHASE10_MAX_PROMPT_ITEMS = int(os.getenv("RAG_PHASE10_MAX_PROMPT_ITEMS", "8"))
PHASE10_ENABLE_ESCALATION_HINTS = _env_bool("RAG_PHASE10_ENABLE_ESCALATION_HINTS", True)


def _env_csv_tuple(name: str, default: Tuple[str, ...]) -> Tuple[str, ...]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    items = tuple(
        part.strip().lower().rstrip(".")
        for part in raw.split(",")
        if part.strip()
    )
    return items or default


# W1.2a: Live Official Website Retrieval & Isolated Web Cache (Disabled by Default)
LIVE_WEB_ENABLED = _env_bool("RAG_ENABLE_LIVE_WEB", False)
WEB_CACHE_DB_PATH = Path(
    os.getenv("RAG_WEB_CACHE_DB_PATH")
    or str(BACKEND_DIR / "storage" / "web_cache" / "web_cache.db")
)
LIVE_WEB_APPROVED_HOSTS = _env_csv_tuple(
    "RAG_LIVE_WEB_APPROVED_HOSTS",
    ("uptoskills.com", "internops.uptoskills.com"),
)
LIVE_WEB_PENDING_HOSTS = _env_csv_tuple(
    "RAG_LIVE_WEB_PENDING_HOSTS",
    ("recruitus.uptoskills.com",),
)
LIVE_WEB_REQUEST_TIMEOUT_SECONDS = float(os.getenv("RAG_LIVE_WEB_TIMEOUT_SECONDS", "8.0"))
LIVE_WEB_MAX_RESPONSE_BYTES = int(os.getenv("RAG_LIVE_WEB_MAX_BYTES", str(1024 * 1024)))
LIVE_WEB_MAX_REDIRECTS = int(os.getenv("RAG_LIVE_WEB_MAX_REDIRECTS", "3"))
LIVE_WEB_TTL_STATIC_SECONDS = int(os.getenv("RAG_LIVE_WEB_TTL_STATIC_SECONDS", str(18 * 3600)))
LIVE_WEB_TTL_EVENTS_SECONDS = int(os.getenv("RAG_LIVE_WEB_TTL_EVENTS_SECONDS", str(2 * 3600)))
LIVE_WEB_TTL_LATEST_SECONDS = int(os.getenv("RAG_LIVE_WEB_TTL_LATEST_SECONDS", str(20 * 60)))
LIVE_WEB_STALENESS_DAYS = int(os.getenv("RAG_LIVE_WEB_STALENESS_DAYS", "7"))


# Phase 5 (Storage Migration): Controlled Storage Cutover & PostgreSQL / pgvector
# Remains `"chroma_sqlite"` until live PostgreSQL + pgvector passes acceptance gates.
SUPPORTED_STORAGE_BACKENDS = ("chroma_sqlite", "postgres_pgvector")


def get_storage_backend() -> str:
    """Returns validated active storage backend ('chroma_sqlite' or 'postgres_pgvector')."""
    raw = os.getenv("RAG_STORAGE_BACKEND", "chroma_sqlite").strip().lower()
    if raw in SUPPORTED_STORAGE_BACKENDS:
        return raw
    logger.warning(
        "Unsupported RAG_STORAGE_BACKEND=%r; falling back to 'chroma_sqlite'.",
        raw,
    )
    return "chroma_sqlite"


STORAGE_BACKEND = get_storage_backend()
POSTGRES_SCHEMA = _env_str("RAG_PG_SCHEMA", "rag")
POSTGRES_SSL_MODE = _env_str("RAG_PG_SSLMODE", "")
POSTGRES_SSL_ROOT_CERT = (
    os.getenv("RAG_PG_SSLROOTCERT") or os.getenv("PGSSLROOTCERT") or ""
).strip()
POSTGRES_CONNECT_TIMEOUT_SECONDS = int(os.getenv("RAG_PG_CONNECT_TIMEOUT_SECONDS", "5"))
POSTGRES_STATEMENT_TIMEOUT_MS = int(os.getenv("RAG_PG_STATEMENT_TIMEOUT_MS", "30000"))
POSTGRES_POOL_MIN_SIZE = int(os.getenv("RAG_PG_POOL_MIN_SIZE", "1"))
POSTGRES_POOL_MAX_SIZE = int(os.getenv("RAG_PG_POOL_MAX_SIZE", "10"))
PGVECTOR_INDEX_TYPE = _env_str("RAG_PGVECTOR_INDEX_TYPE", "exact").lower()
PGVECTOR_HNSW_EF_SEARCH = int(os.getenv("RAG_PGVECTOR_HNSW_EF_SEARCH", "100"))
PG_ALLOW_UNVERIFIED_TLS_LOCAL = _env_bool("RAG_PG_ALLOW_INSECURE_LOCAL_TLS", False)


SUPPORTED_POSTGRES_PURPOSES = ("app", "admin", "migration")


def resolve_postgres_dsn_and_params(
    *,
    purpose: str = "app",
) -> Dict[str, object]:
    """
    Resolves strictly separated PostgreSQL connection parameters without exposing
    secret values in logs or errors.

    Purposes:
      - 'app': Runtime application traffic (`RAG_APP_DATABASE_URL` ONLY; never
        falls back to `RAG_DATABASE_URL`, `RAG_ADMIN_DATABASE_URL`, or
        `RAG_MIGRATION_DATABASE_URL`).
      - 'admin': Administrative DDL / role provisioning (`RAG_ADMIN_DATABASE_URL` ONLY).
      - 'migration': Schema-ready migration / import / verification using
        `uptoskills_rag_migrator` (`RAG_MIGRATION_DATABASE_URL` ONLY).
    """
    clean_purpose = (purpose or "app").strip().lower()
    if clean_purpose not in SUPPORTED_POSTGRES_PURPOSES:
        raise ValueError(
            f"Unsupported PostgreSQL connection purpose={purpose!r}; "
            f"expected one of {SUPPORTED_POSTGRES_PURPOSES}."
        )

    env_var_by_purpose = {
        "app": "RAG_APP_DATABASE_URL",
        "admin": "RAG_ADMIN_DATABASE_URL",
        "migration": "RAG_MIGRATION_DATABASE_URL",
    }
    dsn_env_var = env_var_by_purpose[clean_purpose]
    dsn = (os.getenv(dsn_env_var) or "").strip()

    return {
        "purpose": clean_purpose,
        "dsn_env_var": dsn_env_var,
        "dsn": dsn,
        "host": "",
        "port": 5432,
        "dbname": "",
        "user": "",
        "password": "",
        "schema": _env_str("RAG_PG_SCHEMA", "rag"),
        "sslmode": _env_str("RAG_PG_SSLMODE", ""),
        "sslrootcert": (
            os.getenv("RAG_PG_SSLROOTCERT") or os.getenv("PGSSLROOTCERT") or ""
        ).strip(),
        "connect_timeout_raw": (
            os.getenv("RAG_PG_CONNECT_TIMEOUT_SECONDS")
            or str(POSTGRES_CONNECT_TIMEOUT_SECONDS)
        ).strip(),
        "statement_timeout_ms_raw": (
            os.getenv("RAG_PG_STATEMENT_TIMEOUT_MS")
            or str(POSTGRES_STATEMENT_TIMEOUT_MS)
        ).strip(),
        "pool_min_size_raw": (
            os.getenv("RAG_PG_POOL_MIN_SIZE") or str(POSTGRES_POOL_MIN_SIZE)
        ).strip(),
        "pool_max_size_raw": (
            os.getenv("RAG_PG_POOL_MAX_SIZE") or str(POSTGRES_POOL_MAX_SIZE)
        ).strip(),
        "pool_timeout_raw": (
            os.getenv("RAG_PG_POOL_TIMEOUT_SECONDS") or ""
        ).strip(),
    }
