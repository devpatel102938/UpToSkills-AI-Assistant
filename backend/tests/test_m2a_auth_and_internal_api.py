"""
M2-A Security & Role Policy Tests for Python RAG (`backend/retrieval/auth.py`,
`backend/generation/generator.py`, and `backend/internal_rag_api.py`).

Covers:
- Consistent canonical role policy (`candidate`, `intern`, `team_lead`, `admin`)
- Denial of InternOps access for `candidate`, `student`, `corporate`, unverified, and forged contexts
- AnswerGenerator defense-in-depth blocking private InternOps for authenticated `candidate`
- `NodeGatewayAuthProvider` HS256 signature, issuer/audience, expiry, TTL, replay `jti`, and email_verified checks
- Fail-closed FastAPI `/internal/v1/rag/chat` rejection of client-supplied `evidence`/`user_id`/`roles`
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
import uuid
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from backend.generation.generator import AnswerGenerator
from backend.generation.models import AnswerGenerationResult, EvidenceAssessment
from backend.internal_rag_api import create_internal_rag_app
from backend.llm.config import LLMRoutingConfig, LLMProviderSlotConfig
from backend.llm.fallback_router import FallbackLLMRouter
from backend.query.models import QueryAnalysisResult
from backend.retrieval.auth import (
    CANONICAL_PLATFORM_ROLES,
    INTERNOPS_AUTHORIZED_ROLES,
    PUBLIC_PLATFORM_ROLES,
    AuthenticationError,
    AuthenticationNotConfiguredError,
    AuthorizationError,
    NodeGatewayAuthProvider,
    TestingAuthProvider,
    TrustedAuthContext,
    _ReplayJtiCache,
    has_valid_trusted_auth,
    resolve_auth_scope,
)
from backend.retrieval.phase9_models import CitationReference, ContextBundle, ContextEvidence
from pydantic import SecretStr

TEST_S2S_SECRET = "m2a-test-shared-secret-min-32-chars-ok"


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _mint_node_jwt(
    claims: Dict[str, Any],
    *,
    secret: str = TEST_S2S_SECRET,
    header_override: Dict[str, Any] | None = None,
) -> str:
    header = header_override or {"alg": "HS256", "typ": "JWT"}
    h_seg = _b64url(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_seg = _b64url(json.dumps(claims, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_seg}.{p_seg}".encode("ascii")
    sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{h_seg}.{p_seg}.{_b64url(sig)}"


def _base_claims(**overrides: Any) -> Dict[str, Any]:
    now = int(time.time())
    payload: Dict[str, Any] = {
        "iss": "uptoskills-node-api",
        "aud": "uptoskills-python-rag",
        "sub": "usr_test_1",
        "session_id": "sess_1",
        "roles": ["intern"],
        "email_verified": True,
        "anonymous": False,
        "iat": now,
        "exp": now + 60,
        "jti": uuid.uuid4().hex,
    }
    payload.update(overrides)
    return payload


def test_canonical_role_policy_consistent_across_public_and_internops():
    assert CANONICAL_PLATFORM_ROLES == frozenset({"candidate", "intern", "team_lead", "admin"})
    assert INTERNOPS_AUTHORIZED_ROLES == frozenset({"intern", "team_lead", "admin"})

    provider = TestingAuthProvider()

    # Default testing provider role is unprivileged candidate (must fail closed on InternOps).
    default_ctx = provider.authenticate(user_id="default_cand")
    assert default_ctx.roles == ("candidate",)
    assert resolve_auth_scope(default_ctx) == "public"
    assert has_valid_trusted_auth(default_ctx, require_internops_scope=True)[0] is False

    # Public and non-InternOps roles must all stay restricted to public scope.
    for role in PUBLIC_PLATFORM_ROLES:
        ctx = provider.authenticate(user_id=f"u_{role}", roles=(role,))
        assert resolve_auth_scope(ctx) == "public", f"Unexpected InternOps grant for role={role}"
        assert has_valid_trusted_auth(ctx, require_internops_scope=True)[0] is False

    # Canonical InternOps roles (intern, team_lead, admin) must unlock internops scope.
    for priv_role in ("intern", "team_lead", "admin"):
        ctx = provider.authenticate(user_id=f"u_{priv_role}", roles=(priv_role,))
        assert resolve_auth_scope(ctx) == "internops"
        assert has_valid_trusted_auth(ctx, require_internops_scope=True)[0] is True


def test_answer_generator_blocks_private_internops_for_authenticated_candidate():
    private_bundle = ContextBundle(
        query="Where are assigned intern tasks?",
        normalized_query="where are assigned intern tasks",
        retrieval_scope="platform_knowledge_base",
        selected_evidence=[
            ContextEvidence(
                evidence_id="ev_priv",
                citation_id="C1",
                source_type="platform_knowledge_base",
                collection="uptoskills_kb_v0_4",
                record_id="INTERNOPS-TASKS-001",
                chunk_id="INTERNOPS-TASKS-001_0",
                title="InternOps Tasks",
                source_url="https://internops.uptoskills.com/tasks",
                content="Task Workspace lists daily intern tasks.",
                relevance_score=0.95,
                relevance_label="HIGHLY_RELEVANT",
                original_similarity=0.95,
                original_distance=0.05,
                original_rank=1,
                metadata={"product_key": "internops", "record_id": "INTERNOPS-TASKS-001"},
            )
        ],
        evidence_count=1,
        citation_map=[
            CitationReference(
                citation_id="C1",
                evidence_id="ev_priv",
                source_type="platform_knowledge_base",
                collection="uptoskills_kb_v0_4",
                record_id="INTERNOPS-TASKS-001",
                chunk_id="INTERNOPS-TASKS-001_0",
                title="InternOps Tasks",
                source_url="https://internops.uptoskills.com/tasks",
            )
        ],
    )
    llm_calls = {"count": 0}

    def _mock_llm(_req, _slot):
        llm_calls["count"] += 1
        return json.dumps({"answer": "Tasks [C1]", "cited_ids": ["C1"]})

    gen = AnswerGenerator(
        llm_router=FallbackLLMRouter(
            config=LLMRoutingConfig(
                fallback_enabled=False,
                slots=[
                    LLMProviderSlotConfig(
                        slot=1,
                        provider="mock",
                        model="nvidia/nemotron-3.5-super-vl:free",
                        api_key=SecretStr("offline-key"),
                        priority=1,
                        max_retries=0,
                        provider_options={"mock_handler": _mock_llm},
                    )
                ],
            ),
            sleep_fn=lambda _: None,
        )
    )

    candidate_auth = TestingAuthProvider().authenticate(user_id="cand_1", roles=("candidate",))
    denied = gen.generate(
        private_bundle,
        query_analysis=QueryAnalysisResult(
            original_query="Where are assigned intern tasks?",
            normalized_query="where are assigned intern tasks",
            domain="internops",
            intent="information",
            confidence=0.9,
            is_in_domain=True,
        ),
        auth_context=candidate_auth,
        enforce_upload_ownership=True,
    )
    assert llm_calls["count"] == 0
    assert denied.response_status == "insufficient_evidence"
    assert denied.grounded is False
    assert denied.citations == []
    assert any(e.code == "UNAUTHORIZED_INTERNOPS" for e in denied.errors)

    team_lead_auth = TestingAuthProvider().authenticate(user_id="lead_1", roles=("team_lead",))
    allowed = gen.generate(
        private_bundle,
        query_analysis=QueryAnalysisResult(
            original_query="Where are assigned intern tasks?",
            normalized_query="where are assigned intern tasks",
            domain="internops",
            intent="information",
            confidence=0.9,
            is_in_domain=True,
        ),
        auth_context=team_lead_auth,
        enforce_upload_ownership=True,
    )
    assert llm_calls["count"] == 1
    assert allowed.grounded is True
    assert any(c.record_id == "INTERNOPS-TASKS-001" for c in allowed.citations)


def test_node_gateway_auth_provider_fail_closed_and_replay_protection(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("RAG_INTERNAL_AUTH_SECRET", raising=False)
    monkeypatch.delenv("NODE_PYTHON_AUTH_SECRET", raising=False)

    unconfigured = NodeGatewayAuthProvider(replay_cache=_ReplayJtiCache())
    with pytest.raises(AuthenticationNotConfiguredError):
        unconfigured.authenticate(token=_mint_node_jwt(_base_claims()))

    provider = NodeGatewayAuthProvider(shared_secret=TEST_S2S_SECRET, replay_cache=_ReplayJtiCache())

    # Valid HS256 token mints server-sealed TrustedAuthContext.
    valid_token = _mint_node_jwt(_base_claims(sub="usr_lead", roles=["team_lead"], session_id="sess_lead"))
    ctx = provider.authenticate(token=valid_token)
    assert ctx.is_server_sealed is True
    assert ctx.user_id == "usr_lead"
    assert ctx.roles == ("team_lead",)
    assert resolve_auth_scope(ctx) == "internops"

    # Replayed jti must fail closed.
    with pytest.raises(AuthenticationError, match="Replayed"):
        provider.authenticate(token=valid_token)

    # Alg=none, bad signature, bad iss/aud, expired, excessive TTL, unverified email, non-canonical role all fail closed.
    bad_tokens = [
        (_mint_node_jwt(_base_claims(), header_override={"alg": "none", "typ": "JWT"}), AuthenticationError),
        (_mint_node_jwt(_base_claims(), secret="wrong-secret-000000000000000000"), AuthenticationError),
        (_mint_node_jwt(_base_claims(iss="evil-issuer")), AuthenticationError),
        (_mint_node_jwt(_base_claims(aud="wrong-audience")), AuthenticationError),
        (_mint_node_jwt(_base_claims(exp=int(time.time()) - 120)), AuthenticationError),
        (_mint_node_jwt(_base_claims(exp=int(time.time()) + 3600)), AuthenticationError),
        (_mint_node_jwt(_base_claims(jti="")), AuthenticationError),
        (_mint_node_jwt(_base_claims(roles=["student"])), AuthorizationError),
        (_mint_node_jwt(_base_claims(roles=["corporate"])), AuthorizationError),
        (_mint_node_jwt(_base_claims(roles=["intern"], email_verified=False)), AuthorizationError),
        (_mint_node_jwt(_base_claims(anonymous=True, roles=["intern"], sub="")), AuthorizationError),
    ]
    for tok, exc_type in bad_tokens:
        with pytest.raises(exc_type):
            provider.authenticate(token=tok)


def test_internal_rag_api_rejects_client_evidence_and_enforces_s2s_roles():
    recorded_calls: List[Dict[str, Any]] = []

    class _StubOrchestrator:
        def run(self, query: str, **kwargs: Any) -> AnswerGenerationResult:
            auth_ctx = kwargs.get("auth_context")
            recorded_calls.append(
                {
                    "query": query,
                    "auth_user": auth_ctx.user_id if auth_ctx else None,
                    "auth_roles": auth_ctx.roles if auth_ctx else (),
                    "scope": resolve_auth_scope(auth_ctx),
                }
            )
            return AnswerGenerationResult(
                query=query,
                normalized_query=query.lower(),
                answer="Grounded reply from Python RAG.",
                response_status="answered",
                grounded=True,
                evidence_assessment=EvidenceAssessment(
                    groundedness_status="grounded",
                    evidence_count=1,
                ),
                generation_model="nvidia/nemotron-3.5-super-vl:free",
                generation_provider="openrouter",
            )

    app = create_internal_rag_app(
        auth_provider=NodeGatewayAuthProvider(shared_secret=TEST_S2S_SECRET, replay_cache=_ReplayJtiCache()),
        orchestrator_factory=lambda: _StubOrchestrator(),  # type: ignore[return-value]
    )
    client = TestClient(app)

    # 1. Missing internal service token fails closed.
    res_no_tok = client.post(
        "/internal/v1/rag/chat",
        json={"assistant": "public", "messages": [{"role": "user", "content": "Hi"}]},
    )
    assert res_no_tok.status_code == 401

    # 2. Client-supplied evidence / user_id / roles / auth_verified are rejected (400).
    for malicious in (
        {"assistant": "public", "messages": [{"role": "user", "content": "Hi"}], "evidence": [{"title": "x"}]},
        {"assistant": "public", "messages": [{"role": "user", "content": "Hi"}], "user_id": "usr_admin"},
        {"assistant": "public", "messages": [{"role": "user", "content": "Hi"}], "roles": ["admin"]},
        {"assistant": "public", "messages": [{"role": "user", "content": "Hi"}], "auth_verified": True},
    ):
        tok = _mint_node_jwt(_base_claims(anonymous=True, roles=["candidate"], sub=""))
        bad_res = client.post(
            "/internal/v1/rag/chat",
            headers={"X-Internal-Service-Token": tok},
            json=malicious,
        )
        assert bad_res.status_code == 400

    # 3. Candidate claiming interns_os fails closed (403).
    cand_tok = _mint_node_jwt(_base_claims(sub="cand_1", roles=["candidate"], email_verified=True))
    res_cand = client.post(
        "/internal/v1/rag/chat",
        headers={"X-Internal-Service-Token": cand_tok},
        json={"assistant": "interns_os", "messages": [{"role": "user", "content": "Intern tasks"}]},
    )
    assert res_cand.status_code == 403

    # 4. Authenticated intern querying public assistant stays downgraded to public candidate scope.
    intern_pub_tok = _mint_node_jwt(_base_claims(sub="int_1", roles=["intern"], email_verified=True))
    res_pub = client.post(
        "/internal/v1/rag/chat",
        headers={"X-Internal-Service-Token": intern_pub_tok},
        json={"assistant": "public", "messages": [{"role": "user", "content": "What is Arena?"}]},
    )
    assert res_pub.status_code == 200
    assert recorded_calls[-1]["auth_roles"] == ("candidate",)
    assert recorded_calls[-1]["scope"] == "public"

    # 5. Verified team_lead querying interns_os runs with internops scope.
    lead_tok = _mint_node_jwt(_base_claims(sub="lead_1", roles=["team_lead"], email_verified=True))
    res_lead = client.post(
        "/internal/v1/rag/chat",
        headers={"X-Internal-Service-Token": lead_tok},
        json={"assistant": "interns_os", "messages": [{"role": "user", "content": "Team tasks?"}]},
    )
    assert res_lead.status_code == 200
    assert recorded_calls[-1]["auth_roles"] == ("team_lead",)
    assert recorded_calls[-1]["scope"] == "internops"
