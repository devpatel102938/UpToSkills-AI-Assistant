"""
Internal Python RAG Execution Endpoint (`backend/internal_rag_api.py`).

Strictly internal HTTP RPC called exclusively by the authoritative Node.js backend's
`/api/ai/chat` route. NOT an independent authentication or public AI gateway:
- Exposes only `/internal/v1/health` and `/internal/v1/rag/chat`.
- Requires a short-lived HS256 Node-to-Python service assertion verified by
  `NodeGatewayAuthProvider` (fails closed when unconfigured, invalid, or replayed).
- Rejects any client/forwarded `evidence`, `user_id`, `role`, or `auth_verified` fields.
- Executes authoritative Phase 7 -> 8 -> 9 -> 10 `RAGPipelineOrchestrator`.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend import config as _cfg
from backend.generation.models import AnswerGenerationResult
from backend.generation.orchestrator import RAGPipelineOrchestrator
from backend.guardrails.config import GuardrailConfig
from backend.guardrails.escalation_api import build_escalation_router
from backend.guardrails.guarded_orchestrator import GuardedRAGOrchestrator
from backend.query.memory import MAX_CONVERSATION_HISTORY_TURNS, sanitize_history_turns
from backend.query.models import ClarificationState
from backend.retrieval.auth import (
    AUTH_DENIAL_ERROR_CODES,
    AuthenticationError,
    AuthenticationNotConfiguredError,
    AuthProvider,
    AuthorizationError,
    NodeGatewayAuthProvider,
    TrustedAuthContext,
    resolve_auth_scope,
)

logger = logging.getLogger("rag.internal_api")

_FORBIDDEN_BODY_KEYS = frozenset(
    {
        "evidence",
        "user_id",
        "userid",
        "owner_user_id",
        "role",
        "roles",
        "auth_verified",
        "auth_scope",
        "intern_id",
        "internid",
        "trusted_auth_context",
    }
)


class ChatTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=6000)


class InternalRagChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    assistant: Literal["public", "interns_os"] = "public"
    messages: List[ChatTurn] = Field(min_length=1, max_length=40)
    conversation_id: Optional[str] = Field(default=None, max_length=128)
    document_ids: Optional[List[str]] = Field(default=None, max_length=20)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    clarification_state: Optional[ClarificationState] = None


def _public_downgraded_auth(auth_context: Optional[TrustedAuthContext]) -> Optional[TrustedAuthContext]:
    """Ensures `assistant='public'` never unlocks private InternOps records."""
    if auth_context is None:
        return None
    if resolve_auth_scope(auth_context) != "internops":
        return auth_context
    return AuthProvider._seal_context(
        user_id=auth_context.user_id,
        session_id=auth_context.session_id,
        tenant_id=auth_context.tenant_id,
        auth_method=auth_context.auth_method,
        roles=("candidate",),
    )


def _format_rag_response(
    *,
    assistant: str,
    conversation_id: Optional[str],
    res: AnswerGenerationResult,
) -> Dict[str, Any]:
    return {
        "success": bool(res.success),
        "assistant": assistant,
        "conversation_id": conversation_id,
        "answer": res.answer,
        "response_status": res.response_status,
        "grounded": bool(res.grounded),
        "model": res.generation_model or "python-rag-orchestrator",
        "provider": {
            "id": "python_rag",
            "name": "UpToSkills Python RAG Pipeline",
            "mode": "python-rag",
            "generation_provider": res.generation_provider,
            "generation_model": res.generation_model,
            "storage_backend": _cfg.get_storage_backend(),
        },
        "citations": [c.model_dump() for c in res.citations],
        "retrieved_sources": [s.model_dump() for s in res.retrieved_sources],
        "limitations": list(res.limitations),
        "needs_clarification": bool(res.needs_clarification),
        "clarification_questions": list(res.clarification_questions),
        "original_query": res.original_query,
        "effective_query": res.effective_query,
        "resolved_from_context": bool(res.resolved_from_context),
        "clarification_state": (
            res.clarification_state.model_dump()
            if res.clarification_state is not None
            else ClarificationState().model_dump()
        ),
        "latencyMs": round(float(res.latency_ms or 0.0), 2),
        "errors": [e.model_dump() for e in res.errors],
        "guardrail": res.guardrail,
    }


def create_internal_rag_app(
    *,
    auth_provider: Optional[NodeGatewayAuthProvider] = None,
    orchestrator_factory: Optional[Callable[[], RAGPipelineOrchestrator]] = None,
) -> FastAPI:
    """
    Creates the internal FastAPI app bridging verified Node `/api/ai/chat` calls
    to `RAGPipelineOrchestrator`.
    """
    provider = auth_provider or NodeGatewayAuthProvider()
    orch_holder: Dict[str, RAGPipelineOrchestrator] = {}

    def _get_orchestrator() -> RAGPipelineOrchestrator:
        if "instance" not in orch_holder:
            if orchestrator_factory is not None:
                orch_holder["instance"] = orchestrator_factory()
            elif GuardrailConfig.from_env().enabled:
                orch_holder["instance"] = GuardedRAGOrchestrator()
            else:
                orch_holder["instance"] = RAGPipelineOrchestrator()
        return orch_holder["instance"]

    app = FastAPI(
        title="UpToSkills Internal Python RAG Service",
        version="1.0.0",
        docs_url=None,
        redoc_url=None,
    )
    app.include_router(build_escalation_router(provider))
    
    @app.get("/internal/v1/health")
    def internal_health() -> Dict[str, Any]:
        configured = True
        try:
            provider._resolve_secret()
        except AuthenticationNotConfiguredError:
            configured = False
        return {
            "status": "ok" if configured else "misconfigured",
            "auth_configured": configured,
            "storage_backend": _cfg.get_storage_backend(),
            "live_web_enabled": bool(_cfg.LIVE_WEB_ENABLED),
        }

    @app.post("/internal/v1/rag/chat")
    async def internal_rag_chat(
        request: Request,
        x_internal_service_token: Optional[str] = Header(default=None, alias="X-Internal-Service-Token"),
        authorization: Optional[str] = Header(default=None),
        orchestrator: RAGPipelineOrchestrator = Depends(_get_orchestrator),
    ) -> Dict[str, Any]:
        try:
            raw_payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid JSON body.") from exc

        if not isinstance(raw_payload, dict):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="JSON body must be an object.")

        forbidden_present = [k for k in raw_payload.keys() if str(k).strip().lower() in _FORBIDDEN_BODY_KEYS]
        if forbidden_present:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Client-supplied evidence and raw identity fields are rejected.",
            )

        try:
            body = InternalRagChatRequest.model_validate(raw_payload)
        except ValidationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        if body.messages[-1].role != "user":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Last conversation message must have role='user'.",
            )

        s2s_token = x_internal_service_token or authorization
        try:
            auth_context, _claims = provider.authenticate_with_claims(
                token=s2s_token,
                allow_anonymous=(body.assistant == "public"),
            )
        except AuthenticationNotConfiguredError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
        except AuthorizationError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except AuthenticationError as exc:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc

        if body.assistant == "interns_os":
            if auth_context is None:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Verified authentication is required for interns_os.",
                )
            if resolve_auth_scope(auth_context) != "internops":
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Caller role does not authorize InternOps access.",
                )
            effective_auth: Optional[TrustedAuthContext] = auth_context
            requested_scope = "hybrid" if body.document_ids else "platform_knowledge_base"
        else:
            effective_auth = _public_downgraded_auth(auth_context)
            requested_scope = "hybrid" if (effective_auth and body.document_ids) else "platform_knowledge_base"

        latest_query = body.messages[-1].content.strip()
        if not latest_query:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Query message cannot be empty.")

        bounded_history = sanitize_history_turns(
            [{"role": t.role, "content": t.content} for t in body.messages[:-1]],
            max_turns=MAX_CONVERSATION_HISTORY_TURNS,
        )
        try:
            rag_result = orchestrator.run(
                latest_query,
                auth_context=effective_auth,
                requested_scope=requested_scope,
                top_k=body.top_k,
                document_ids=body.document_ids if effective_auth else None,
                session_id=effective_auth.session_id if effective_auth else None,
                conversation_history=bounded_history,
                clarification_state=body.clarification_state,
                assistant_scope=body.assistant,
            )
        except (AuthenticationError, AuthorizationError) as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

        if any(e.category == "auth" or e.code in AUTH_DENIAL_ERROR_CODES for e in rag_result.errors):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied by RAG authorization policy.",
            )

        return _format_rag_response(
            assistant=body.assistant,
            conversation_id=body.conversation_id,
            res=rag_result,
        )

    return app


def get_app() -> FastAPI:
    return create_internal_rag_app()
