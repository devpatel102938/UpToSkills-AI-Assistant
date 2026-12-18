"""
FastAPI router for HR escalation tickets.

    POST   /internal/v1/escalations                 create a ticket (consent + contact required)
    GET    /internal/v1/escalations/{ticket_id}     ticket owner checks status
    GET    /internal/v1/admin/escalations           HR: list tickets
    PATCH  /internal/v1/admin/escalations/{id}      HR: update status / assignee / note

Authentication reuses the internal Node-to-Python provider (same headers as `/internal/v1/rag/chat`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Header, HTTPException, Query, Request, status
from pydantic import ValidationError

from backend.guardrails.config import GuardrailConfig
from backend.guardrails.escalation import (
    ConsentRequiredError,
    ContactRequiredError,
    EscalationService,
    InvalidTransitionError,
    RateLimitedError,
    TicketNotFoundError,
)
from backend.guardrails.models import EscalationCreate, TicketUpdate
from backend.retrieval.auth import (
    AuthenticationError,
    AuthenticationNotConfiguredError,
    AuthorizationError,
    TrustedAuthContext,
)


def _authenticate(provider: Any, token: Optional[str], *, allow_anonymous: bool) -> Optional[TrustedAuthContext]:
    try:
        ctx, _claims = provider.authenticate_with_claims(token=token, allow_anonymous=allow_anonymous)
        return ctx
    except AuthenticationNotConfiguredError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except AuthorizationError as exc:
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except AuthenticationError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc


def _trusted(ctx: Optional[TrustedAuthContext]) -> bool:
    return bool(ctx and ctx.auth_verified and ctx.is_server_sealed and (ctx.user_id or "").strip())


def build_escalation_router(
    provider: Any,
    service: Optional[EscalationService] = None,
    config: Optional[GuardrailConfig] = None,
) -> APIRouter:
    router = APIRouter()
    cfg = config or GuardrailConfig.from_env()
    holder: Dict[str, EscalationService] = {}
    if service is not None:
        holder["svc"] = service

    def svc() -> EscalationService:  # created lazily so importing the app never touches the disk
        if "svc" not in holder:
            holder["svc"] = EscalationService(config=cfg)
        return holder["svc"]

    def token_of(x_token: Optional[str], authorization: Optional[str]) -> Optional[str]:
        return x_token or authorization

    @router.post("/internal/v1/escalations")
    async def create_escalation(
        request: Request,
        x_internal_service_token: Optional[str] = Header(default=None, alias="X-Internal-Service-Token"),
        authorization: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        try:
            raw = await request.json()
            body = EscalationCreate.model_validate(raw)
        except ValidationError as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="Invalid JSON body.") from exc

        ctx = _authenticate(provider, token_of(x_internal_service_token, authorization), allow_anonymous=(body.assistant == "public"))
        if body.assistant == "interns_os" and not _trusted(ctx):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Verified authentication is required for interns_os.")
        try:
            receipt = svc().create_ticket(body, user_id=ctx.user_id if _trusted(ctx) else None)
        except (ConsentRequiredError, ContactRequiredError) as exc:
            raise HTTPException(422, detail=str(exc)) from exc
        except RateLimitedError as exc:
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
        return receipt.model_dump()

    @router.get("/internal/v1/escalations/{ticket_id}")
    def ticket_status(
        ticket_id: str,
        contact_email: Optional[str] = Query(default=None, max_length=254),
        x_internal_service_token: Optional[str] = Header(default=None, alias="X-Internal-Service-Token"),
        authorization: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        ctx = _authenticate(provider, token_of(x_internal_service_token, authorization), allow_anonymous=True)
        try:
            return svc().get_status_for_user(
                ticket_id, user_id=ctx.user_id if _trusted(ctx) else None, contact_email=contact_email
            )
        except TicketNotFoundError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    def hr_ctx(x_token: Optional[str], authorization: Optional[str]) -> TrustedAuthContext:
        ctx = _authenticate(provider, token_of(x_token, authorization), allow_anonymous=False)
        if not _trusted(ctx):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Verified authentication is required.")
        return ctx  # type: ignore[return-value]

    @router.get("/internal/v1/admin/escalations")
    def admin_list(
        status_filter: Optional[str] = Query(default=None, alias="status"),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        x_internal_service_token: Optional[str] = Header(default=None, alias="X-Internal-Service-Token"),
        authorization: Optional[str] = Header(default=None),
    ) -> List[Dict[str, Any]]:
        ctx = hr_ctx(x_internal_service_token, authorization)
        try:
            return [t.model_dump() for t in svc().list_tickets(roles=ctx.roles, status=status_filter, limit=limit, offset=offset)]
        except PermissionError as exc:
            raise HTTPException(status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    @router.patch("/internal/v1/admin/escalations/{ticket_id}")
    async def admin_update(
        ticket_id: str,
        request: Request,
        x_internal_service_token: Optional[str] = Header(default=None, alias="X-Internal-Service-Token"),
        authorization: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        ctx = hr_ctx(x_internal_service_token, authorization)
        try:
            update = TicketUpdate.model_validate(await request.json())
        except Exception as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="Invalid update body.") from exc
        try:
            return svc().update_ticket(ticket_id, update, roles=ctx.roles, actor=ctx.user_id).model_dump()
        except PermissionError as exc:
            raise HTTPException(status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except TicketNotFoundError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except InvalidTransitionError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    return router
