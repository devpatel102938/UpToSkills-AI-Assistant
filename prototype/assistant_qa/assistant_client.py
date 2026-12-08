"""
Detachable AssistantClient Interface, HTTP Adapter, Mock Adapter, and Local Backend Adapter.

Architecture Rule:
- Pure frontend DTOs (`AssistantQuery`, `AssistantResponse`, `AssistantClient`, etc.) and
  `HttpAssistantAdapter` / `MockAssistantAdapter` contain ZERO backend RAG imports.
- All imports from `backend.*` live strictly inside `LocalAssistantAdapter` so this
  prototype can later switch to HTTP or be removed completely without touching the backend.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import threading
from typing import Any, Dict, List, Literal, Optional
import httpx
from pydantic import BaseModel, Field


# =============================================================================
# Standalone Frontend / API Client Contracts (Backend-Independent)
# =============================================================================

AdapterMode = Literal["local", "http", "mock"]


class AssistantQuery(BaseModel):
    """Framework-agnostic QA request sent by UI or future frontend clients."""

    query: str
    requested_scope: Literal["platform_knowledge_base", "auto"] = "platform_knowledge_base"
    top_k: int = Field(default=5, ge=1, le=20)
    use_llm_evaluation: Optional[bool] = None


class AssistantCitation(BaseModel):
    """Verified answer citation or retrieved evidence source reference returned by backend."""

    citation_id: str
    source_id: str
    title: str = ""
    filename: str = ""
    source_type: str
    collection: str = ""
    section: str = ""
    page_number: Optional[int] = None
    verification_level: Optional[str] = None
    source_url: Optional[str] = None
    route_only: bool = False
    interactions_pending: bool = False
    limitations: List[str] = Field(default_factory=list)
    relevance_label: Optional[str] = None
    relevance_score: Optional[float] = None


class AssistantEvidenceInfo(BaseModel):
    """Groundedness, evidence counts, conflicts, and limitations returned by backend."""

    groundedness_status: str = "insufficient"
    evidence_count: int = 0
    source_distribution: Dict[str, int] = Field(default_factory=dict)
    quality_summary: Dict[str, int] = Field(default_factory=dict)
    contradiction_present: bool = False
    contradictions: List[Dict[str, Any]] = Field(default_factory=list)
    route_only_present: bool = False
    interactions_pending_present: bool = False
    insufficient_evidence: bool = False
    rejected_citation_ids: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    injection_warnings: List[str] = Field(default_factory=list)
    needs_clarification: bool = False
    clarification_reason: Optional[str] = None
    clarification_questions: List[str] = Field(default_factory=list)


class AssistantProviderInfo(BaseModel):
    """Sanitized routing telemetry (never contains API keys or secrets)."""

    provider: Optional[str] = None
    model: Optional[str] = None
    latency_ms: float = 0.0
    fallback_count: int = 0
    total_retry_count: int = 0
    degraded_mode: bool = False
    sanitized_error_categories: List[str] = Field(default_factory=list)
    is_mock: bool = False


class AssistantErrorInfo(BaseModel):
    """Sanitized backend diagnostic entry."""

    code: str
    stage: str = "orchestration"
    category: Optional[str] = None
    message: str = ""


class AssistantSlotSummary(BaseModel):
    """Safe, credential-free status of a configured LLM slot."""

    slot: int
    provider: str = ""
    model: str = ""
    priority: int = 1
    enabled: bool = True
    has_api_key: bool = False
    is_configured: bool = False
    base_url: str = ""


class BackendStatusSnapshot(BaseModel):
    """Safe runtime summary for sidebar diagnostics (zero secrets)."""

    adapter_mode: AdapterMode
    backend_available: bool = True
    supports_upload_scopes: bool = False
    upload_scope_note: str = (
        "Uploaded-document and hybrid scopes stay disabled until production "
        "MongoDB/JWT TrustedAuthContext middleware is integrated."
    )
    fallback_enabled: bool = True
    slots: List[AssistantSlotSummary] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class AssistantResponse(BaseModel):
    """Complete structured answer response returned to UI components."""

    query: str
    normalized_query: str = ""
    answer: str
    response_status: str
    grounded: bool = False
    success: bool = True
    is_mock_mode: bool = False
    citations: List[AssistantCitation] = Field(default_factory=list)
    retrieved_sources: List[AssistantCitation] = Field(default_factory=list)
    evidence: AssistantEvidenceInfo = Field(default_factory=AssistantEvidenceInfo)
    provider_info: AssistantProviderInfo = Field(default_factory=AssistantProviderInfo)
    escalation_recommended: bool = False
    escalation_reason: Optional[str] = None
    pipeline_latency_ms: float = 0.0
    errors: List[AssistantErrorInfo] = Field(default_factory=list)


class AssistantClient(ABC):
    """Replaceable boundary interface separating UI from RAG execution transport."""

    @abstractmethod
    def ask(self, request: AssistantQuery) -> AssistantResponse:
        """Submits an independent QA query (no implicit server memory)."""

    @abstractmethod
    def get_status(self) -> BackendStatusSnapshot:
        """Returns safe provider and capability status without leaking secrets."""

    def prewarm(self) -> Dict[str, Any]:
        """Optional one-time warm-up hook; no-op for stateless remote/mock adapters."""
        return {"supported": False, "warmed": False}

    def is_ready(self) -> bool:
        """Returns True when runtime resources required by ask() are initialized."""
        return True

    def ensure_ready(self) -> Dict[str, Any]:
        """Lazily initializes runtime resources when required; safe and idempotent."""
        return {"ready": True}


# =============================================================================
# Future HTTP API Adapter (Zero Backend Imports)
# =============================================================================


class HttpAssistantAdapter(AssistantClient):
    """
    HTTP client adapter targeting a future FastAPI/HTTP assistant endpoint.
    Expects JSON payloads matching `AssistantResponse` / `AnswerGenerationResult`.
    """

    def __init__(self, base_url: str, *, timeout_seconds: float = 45.0) -> None:
        if not base_url or not base_url.strip():
            raise ValueError("HTTP adapter requires a non-empty backend base URL.")
        self.base_url = base_url.strip().rstrip("/")
        self.timeout_seconds = float(timeout_seconds)

    def ask(self, request: AssistantQuery) -> AssistantResponse:
        endpoint = f"{self.base_url}/api/v1/assistant/query"
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(
                    endpoint,
                    json={
                        "query": request.query,
                        "requested_scope": request.requested_scope,
                        "top_k": request.top_k,
                    },
                )
                resp.raise_for_status()
                payload = resp.json()
            return AssistantResponse.model_validate(payload)
        except Exception as exc:
            return AssistantResponse(
                query=request.query,
                answer=f"Backend HTTP request failed ({type(exc).__name__}). Please verify the API server is running.",
                response_status="generation_failed",
                grounded=False,
                success=False,
                provider_info=AssistantProviderInfo(degraded_mode=True),
                errors=[
                    AssistantErrorInfo(
                        code="HTTP_CLIENT_ERROR",
                        stage="http_transport",
                        message=f"Request to {endpoint} failed: {type(exc).__name__}",
                    )
                ],
            )

    def get_status(self) -> BackendStatusSnapshot:
        endpoint = f"{self.base_url}/api/v1/assistant/status"
        try:
            with httpx.Client(timeout=min(self.timeout_seconds, 10.0)) as client:
                resp = client.get(endpoint)
                resp.raise_for_status()
                return BackendStatusSnapshot.model_validate(resp.json())
        except Exception as exc:
            return BackendStatusSnapshot(
                adapter_mode="http",
                backend_available=False,
                warnings=[f"Status endpoint unreachable ({type(exc).__name__})."],
            )


# =============================================================================
# Explicit Optional MOCK MODE Adapter (For Offline UI Layout Development Only)
# =============================================================================


class MockAssistantAdapter(AssistantClient):
    """
    Explicitly labeled offline MOCK MODE adapter for UI development without calling
    external LLMs or ChromaDB. Never substituted silently for real failures.
    """

    def ask(self, request: AssistantQuery) -> AssistantResponse:
        q_lower = request.query.lower().strip()
        if not q_lower:
            return AssistantResponse(
                query=request.query,
                answer="Please enter a question to test the assistant UI.",
                response_status="clarification_required",
                is_mock_mode=True,
                evidence=AssistantEvidenceInfo(
                    groundedness_status="clarification_needed",
                    needs_clarification=True,
                    clarification_reason="Empty question submitted.",
                ),
                provider_info=AssistantProviderInfo(provider="mock", model="mock-ui-dev", is_mock=True),
            )
        return AssistantResponse(
            query=request.query,
            normalized_query=request.query.strip(),
            answer=(
                f"[MOCK MODE RESPONSE] Simulated preview reply for: \"{request.query}\". "
                "Switch off MOCK MODE in the sidebar to test the real RAG backend."
            ),
            response_status="answered_with_limitations",
            grounded=False,
            success=True,
            is_mock_mode=True,
            citations=[
                AssistantCitation(
                    citation_id="C1",
                    source_id="MOCK-RECORD-001",
                    title="Mock Sample Record (UI Preview Only)",
                    source_type="platform_knowledge_base",
                    collection="mock_preview",
                    section="Mock Section",
                    verification_level="mock_preview",
                    limitations=["Generated by explicit MOCK MODE toggle; not real backend evidence."],
                )
            ],
            evidence=AssistantEvidenceInfo(
                groundedness_status="partially_grounded",
                evidence_count=1,
                source_distribution={"platform_knowledge_base": 1},
                limitations=["MOCK MODE active — results are synthetic UI placeholders."],
            ),
            provider_info=AssistantProviderInfo(
                provider="mock",
                model="mock-ui-dev",
                latency_ms=1.0,
                is_mock=True,
            ),
        )

    def get_status(self) -> BackendStatusSnapshot:
        return BackendStatusSnapshot(
            adapter_mode="mock",
            backend_available=True,
            supports_upload_scopes=False,
            fallback_enabled=False,
            slots=[],
            warnings=["MOCK MODE active: external RAG and LLM providers are bypassed."],
        )


# =============================================================================
# Local Backend Adapter (ONLY Place Importing Existing `backend.*` Modules)
# =============================================================================


class LocalAssistantAdapter(AssistantClient):
    """
    In-process local adapter invoking `backend.generation.RAGPipelineOrchestrator`.
    Isolates all `backend.*` imports cleanly away from Streamlit UI code.
    """

    def __init__(
        self,
        *,
        orchestrator: Optional[Any] = None,
        prewarm_embeddings: bool = False,
    ) -> None:
        # Lazy imports keep backend coupling isolated inside this adapter class
        from pathlib import Path
        import sys

        repo_root = Path(__file__).resolve().parent.parent.parent
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))

        from backend.config import load_environment

        load_environment()
        self._init_lock = threading.RLock()
        self._orchestrator = orchestrator
        self._initialized = orchestrator is not None
        if prewarm_embeddings:
            self.ensure_ready(warmup_encode=True)

    def _get_orchestrator(self) -> Any:
        with self._init_lock:
            if self._orchestrator is None:
                from backend.generation import RAGPipelineOrchestrator

                self._orchestrator = RAGPipelineOrchestrator()
            return self._orchestrator

    def is_ready(self) -> bool:
        with self._init_lock:
            return bool(self._initialized and self._orchestrator is not None)

    def ensure_ready(self, *, warmup_encode: bool = True) -> Dict[str, Any]:
        """
        Thread-safe lazy initialization for the orchestrator, local MiniLM
        embedding singleton, and curated ChromaDB KB collection connection.
        """
        from backend.llm.exceptions import sanitize_error_text

        with self._init_lock:
            if self._initialized and self._orchestrator is not None:
                return {"ready": True, "cached": True}
            try:
                orch = self._get_orchestrator()
                emb_stats: Dict[str, Any] = {}
                ret_engine = getattr(orch, "retrieval_engine", None)
                emb_service = getattr(ret_engine, "embedding_service", None)
                if emb_service is not None and hasattr(emb_service, "prewarm"):
                    emb_stats = emb_service.prewarm(warmup_encode=warmup_encode)
                else:
                    from backend.ingestion.embeddings import prewarm_embedding_model

                    emb_stats = prewarm_embedding_model(warmup_encode=warmup_encode)
                platform_ret = getattr(ret_engine, "platform_retriever", None)
                if platform_ret is not None and hasattr(platform_ret, "_get_existing_collection"):
                    platform_ret._get_existing_collection()
                self._initialized = True
                return {"ready": True, "cached": False, **emb_stats}
            except Exception as exc:
                self._initialized = False
                raise RuntimeError(
                    sanitize_error_text(f"Local RAG initialization failed: {type(exc).__name__}: {exc}")
                ) from exc

    def prewarm(self, *, warmup_encode: bool = True) -> Dict[str, Any]:
        """Controlled one-time warmup for the shared local MiniLM embedding model."""
        stats = self.ensure_ready(warmup_encode=warmup_encode)
        return {"supported": True, "warmed": True, **stats}

    @staticmethod
    def _parse_source_refs(raw_items: Optional[List[Dict[str, Any]]]) -> List[AssistantCitation]:
        return [
            AssistantCitation(
                citation_id=c.get("citation_id", ""),
                source_id=c.get("source_id", ""),
                title=c.get("title", ""),
                filename=c.get("filename", ""),
                source_type=c.get("source_type", "platform_knowledge_base"),
                collection=c.get("collection", ""),
                section=c.get("section", ""),
                page_number=c.get("page_number"),
                verification_level=c.get("verification_level"),
                source_url=c.get("source_url"),
                route_only=bool(c.get("route_only", False)),
                interactions_pending=bool(c.get("interactions_pending", False)),
                limitations=list(c.get("limitations") or []),
                relevance_label=c.get("relevance_label"),
                relevance_score=c.get("relevance_score"),
            )
            for c in (raw_items or [])
        ]

    @staticmethod
    def _convert_result(raw_result: Any) -> AssistantResponse:
        data = raw_result.to_dict() if hasattr(raw_result, "to_dict") else dict(raw_result)
        ev_assess = data.get("evidence_assessment") or {}
        prov_meta = data.get("provider_metadata") or {}
        esc = data.get("escalation") or {}

        citations = LocalAssistantAdapter._parse_source_refs(data.get("citations"))
        retrieved_sources = LocalAssistantAdapter._parse_source_refs(
            data.get("retrieved_sources")
        )

        evidence = AssistantEvidenceInfo(
            groundedness_status=ev_assess.get("groundedness_status", "insufficient"),
            evidence_count=int(ev_assess.get("evidence_count", 0) or 0),
            source_distribution=dict(ev_assess.get("source_distribution") or {}),
            quality_summary=dict(ev_assess.get("quality_summary") or {}),
            contradiction_present=bool(ev_assess.get("contradiction_present", False)),
            contradictions=list(data.get("contradictions") or []),
            route_only_present=bool(ev_assess.get("route_only_present", False)),
            interactions_pending_present=bool(ev_assess.get("interactions_pending_present", False)),
            insufficient_evidence=bool(ev_assess.get("insufficient_evidence", False)),
            rejected_citation_ids=list(data.get("rejected_citation_ids") or []),
            limitations=list(data.get("limitations") or []),
            injection_warnings=list(data.get("injection_warnings") or []),
            needs_clarification=bool(data.get("needs_clarification", False)),
            clarification_reason=data.get("clarification_reason"),
            clarification_questions=list(data.get("clarification_questions") or []),
        )

        provider_info = AssistantProviderInfo(
            provider=data.get("generation_provider") or prov_meta.get("selected_provider"),
            model=data.get("generation_model") or prov_meta.get("selected_model"),
            latency_ms=float(prov_meta.get("total_latency_ms", 0.0) or 0.0),
            fallback_count=int(prov_meta.get("fallback_count", 0) or 0),
            total_retry_count=int(prov_meta.get("total_retry_count", 0) or 0),
            degraded_mode=bool(data.get("degraded_mode", False)),
            sanitized_error_categories=list(prov_meta.get("sanitized_error_categories") or []),
            is_mock=False,
        )

        errors = [
            AssistantErrorInfo(
                code=str(err.get("code", "UNKNOWN")),
                stage=str(err.get("stage", "orchestration")),
                category=err.get("category"),
                message=str(err.get("message", "")),
            )
            for err in (data.get("errors") or [])
        ]

        return AssistantResponse(
            query=data.get("query", ""),
            normalized_query=data.get("normalized_query", ""),
            answer=data.get("answer", ""),
            response_status=data.get("response_status", "insufficient_evidence"),
            grounded=bool(data.get("grounded", False)),
            success=bool(data.get("success", False)),
            is_mock_mode=False,
            citations=citations,
            retrieved_sources=retrieved_sources,
            evidence=evidence,
            provider_info=provider_info,
            escalation_recommended=bool(esc.get("recommended", False)),
            escalation_reason=esc.get("reason"),
            pipeline_latency_ms=float(data.get("latency_ms", 0.0) or 0.0),
            errors=errors,
        )

    def ask(self, request: AssistantQuery) -> AssistantResponse:
        from backend.llm.exceptions import sanitize_error_text
        from backend.retrieval import RetrievalRequest

        # UI explicitly restricts to non-upload or auto fail-closed scopes; never forge TrustedAuthContext.
        if request.requested_scope not in ("platform_knowledge_base", "auto"):
            return AssistantResponse(
                query=request.query,
                answer=(
                    "Uploaded-document and hybrid scopes require a verified TrustedAuthContext "
                    "and are disabled in this standalone QA prototype."
                ),
                response_status="insufficient_evidence",
                grounded=False,
                success=False,
                errors=[
                    AssistantErrorInfo(
                        code="MISSING_AUTH_CONTEXT",
                        stage="auth_gate",
                        category="auth",
                        message="No verified TrustedAuthContext available in prototype QA UI.",
                    )
                ],
            )

        try:
            orch = self._get_orchestrator()
            req = RetrievalRequest(
                query=request.query,
                requested_scope=request.requested_scope,
                top_k=request.top_k,
            )
            raw_res = orch.run(
                req,
                auth_context=None,  # Fail-closed invariant preserved: never forge auth
                use_llm_evaluation=request.use_llm_evaluation,
            )
            return self._convert_result(raw_res)
        except Exception as exc:
            return AssistantResponse(
                query=request.query,
                answer=(
                    "The RAG backend encountered an unexpected execution error while processing "
                    "this request. No fabricated response was generated."
                ),
                response_status="generation_failed",
                grounded=False,
                success=False,
                provider_info=AssistantProviderInfo(degraded_mode=True),
                errors=[
                    AssistantErrorInfo(
                        code="LOCAL_ORCHESTRATION_ERROR",
                        stage="orchestration",
                        message=sanitize_error_text(f"{type(exc).__name__}: {exc}"),
                    )
                ],
            )

    def get_status(self) -> BackendStatusSnapshot:
        try:
            from backend.llm import get_safe_llm_config_summary

            safe_cfg = get_safe_llm_config_summary()
            slots = [
                AssistantSlotSummary(
                    slot=int(s["slot"]),
                    provider=str(s.get("provider", "")),
                    model=str(s.get("model", "")),
                    priority=int(s.get("priority", s["slot"])),
                    enabled=bool(s.get("enabled", True)),
                    has_api_key=bool(s.get("has_api_key", False)),
                    is_configured=bool(s.get("is_configured", False)),
                    base_url=str(s.get("base_url", "")),
                )
                for s in (safe_cfg.get("slots") or [])
            ]
            warnings: List[str] = []
            if not any(s.is_configured for s in slots):
                warnings.append("No LLM slot has an active API key configured in `.env`.")
            return BackendStatusSnapshot(
                adapter_mode="local",
                backend_available=True,
                supports_upload_scopes=False,
                fallback_enabled=bool(safe_cfg.get("fallback_enabled", True)),
                slots=slots,
                warnings=warnings,
            )
        except Exception as exc:
            return BackendStatusSnapshot(
                adapter_mode="local",
                backend_available=False,
                warnings=[f"Could not inspect LLM configuration ({type(exc).__name__})."],
            )
