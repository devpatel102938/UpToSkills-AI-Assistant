"""
M1 Conversation Memory & Clarification Resolution Tests for Python RAG:
- Bounded server history (max 6 turns; older turns truncated cleanly)
- Clarification resolution across turns ("InternOps", "Student Application", "first", "yes", option reply)
- Multi-turn incomplete clarification (increments turns & preserves original_query)
- Topic pivot during pending clarification resets stale clarification state
- Follow-up pronoun/anaphora/elliptical/domain-switch resolution ("it", "those rewards", "what about InternOps?")
- Missing or conflicting antecedents trigger clarification instead of guessing
- Orchestrator integration + FastAPI `/internal/v1/rag/chat` M1 + M2-A security checks
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

from backend.generation.models import AnswerGenerationResult, EvidenceAssessment
from backend.generation.orchestrator import RAGPipelineOrchestrator
from backend.internal_rag_api import create_internal_rag_app
from backend.query.memory import MAX_CONVERSATION_HISTORY_TURNS, sanitize_history_turns
from backend.query.models import ClarificationState, ConversationTurn
from backend.query.understanding import QueryUnderstandingEngine
from backend.retrieval.auth import NodeGatewayAuthProvider, TrustedAuthContext
from backend.tests.test_m2a_auth_and_internal_api import TEST_S2S_SECRET, _mint_node_jwt


def _base_claims(**overrides: Any) -> Dict[str, Any]:
    now = int(time.time())
    payload: Dict[str, Any] = {
        "iss": "uptoskills-node-api",
        "aud": "uptoskills-python-rag",
        "sub": "usr_m1_1",
        "session_id": "sess_m1_1",
        "roles": ["intern"],
        "email_verified": True,
        "anonymous": False,
        "iat": now,
        "exp": now + 120,
        "jti": str(uuid.uuid4()),
    }
    payload.update(overrides)
    return payload


def test_m1_pending_clarification_resolution_across_turns() -> None:
    engine = QueryUnderstandingEngine()

    # Turn 1: shared module in interns_os scope triggers product clarification
    turn1 = engine.analyze_with_context("Where can I see my certificates?", assistant_scope="interns_os")
    assert turn1.needs_clarification is True
    assert turn1.clarification_state is not None
    assert turn1.clarification_state.pending is True
    assert turn1.clarification_state.original_query == "Where can I see my certificates?"
    assert set(turn1.clarification_state.candidate_domains) == {"student_app", "internops"}

    history_after_t1 = [
        ConversationTurn(role="user", content="Where can I see my certificates?"),
        ConversationTurn(role="assistant", content=turn1.clarification_reason or "Please clarify."),
    ]

    # Turn 2a: one-word resolution to InternOps
    turn2_ops = engine.analyze_with_context(
        "InternOps",
        conversation_history=history_after_t1,
        clarification_state=turn1.clarification_state,
        assistant_scope="interns_os",
    )
    assert turn2_ops.needs_clarification is False
    assert turn2_ops.domain == "internops"
    assert turn2_ops.original_query == "InternOps"
    assert "Where can I see my certificates?" in turn2_ops.effective_query
    assert "InternOps Portal" in turn2_ops.effective_query
    assert turn2_ops.resolved_from_context is True
    assert turn2_ops.clarification_state is not None
    assert turn2_ops.clarification_state.pending is False

    # Turn 2b: resolution to Student Application
    turn2_stu = engine.analyze_with_context(
        "Student Application",
        conversation_history=history_after_t1,
        clarification_state=turn1.clarification_state,
        assistant_scope="public",
    )
    assert turn2_stu.needs_clarification is False
    assert turn2_stu.domain == "student_app"
    assert turn2_stu.resolved_from_context is True
    assert turn2_stu.clarification_state is not None
    assert turn2_stu.clarification_state.pending is False

    # Turn 2c: ordinal selection picks candidate_domains[0]
    first_choice = turn1.clarification_state.candidate_domains[0]
    turn2_ord = engine.analyze_with_context(
        "first",
        conversation_history=history_after_t1,
        clarification_state=turn1.clarification_state,
        assistant_scope="interns_os",
    )
    assert turn2_ord.needs_clarification is False
    assert turn2_ord.domain == first_choice


def test_m1_single_candidate_yes_and_incomplete_clarification_loop() -> None:
    engine = QueryUnderstandingEngine()

    # Single-domain clarification (Tasks in interns_os -> confirms InternOps Portal)
    t1 = engine.analyze_with_context("Tasks", assistant_scope="interns_os")
    assert t1.needs_clarification is True
    assert t1.clarification_state is not None
    assert t1.clarification_state.candidate_domains == ["internops"]

    # Incomplete / ambiguous reply keeps clarification pending and increments turns
    t2_ambig = engine.analyze_with_context(
        "hmm",
        clarification_state=t1.clarification_state,
        assistant_scope="interns_os",
    )
    assert t2_ambig.needs_clarification is True
    assert t2_ambig.clarification_state is not None
    assert t2_ambig.clarification_state.pending is True
    assert t2_ambig.clarification_state.clarification_turns == 2
    assert t2_ambig.clarification_state.original_query == "Tasks"

    # Explicit yes resolves single-candidate clarification
    t3_yes = engine.analyze_with_context(
        "yes",
        clarification_state=t2_ambig.clarification_state,
        assistant_scope="interns_os",
    )
    assert t3_yes.needs_clarification is False
    assert t3_yes.domain == "internops"
    assert t3_yes.clarification_state is not None
    assert t3_yes.clarification_state.pending is False


def test_m1_topic_pivot_resets_stale_clarification_state() -> None:
    engine = QueryUnderstandingEngine()
    t1 = engine.analyze_with_context("Where are certificates?")
    assert t1.clarification_state is not None and t1.clarification_state.pending is True

    # User asks a clear standalone question instead of answering the clarification
    pivot = engine.analyze_with_context(
        "How do Arena monthly winner rewards work?",
        conversation_history=[
            ConversationTurn(role="user", content="Where are certificates?"),
            ConversationTurn(role="assistant", content="Which product?"),
        ],
        clarification_state=t1.clarification_state,
        assistant_scope="public",
    )
    assert pivot.needs_clarification is False
    assert pivot.domain == "student_app"
    assert pivot.clarification_state is not None
    assert pivot.clarification_state.pending is False
    assert pivot.resolved_from_context is False


def test_m1_pronoun_elliptical_and_domain_switch_followups() -> None:
    engine = QueryUnderstandingEngine()

    # 1. Elliptical/demonstrative follow-up ("What about those rewards?") after My Leagues
    h_leagues = [
        ConversationTurn(role="user", content="How does My Leagues work?"),
        ConversationTurn(role="assistant", content="My Leagues tracks league tiers, points, and rewards."),
    ]
    res_rewards = engine.analyze_with_context(
        "What about those rewards?",
        conversation_history=h_leagues,
        assistant_scope="public",
    )
    assert res_rewards.resolved_from_context is True
    assert "Leagues" in res_rewards.effective_query
    assert res_rewards.domain == "student_app"
    assert res_rewards.needs_clarification is False

    # 2. Pronoun resolution ("it") after Arena
    h_arena = [
        ConversationTurn(role="user", content="How do I join daily Arena?"),
        ConversationTurn(role="assistant", content="Open Arena in Student Application."),
    ]
    res_open = engine.analyze_with_context(
        "How do I open it?",
        conversation_history=h_arena,
        assistant_scope="public",
    )
    assert res_open.resolved_from_context is True
    assert "Arena" in res_open.effective_query
    assert res_open.domain == "student_app"

    # 3. Domain switch ("What about InternOps?")
    h_stu_cert = [
        ConversationTurn(role="user", content="Where are certificates in Student Application?"),
        ConversationTurn(role="assistant", content="Certificates appear under My Certificate."),
    ]
    res_switch = engine.analyze_with_context(
        "What about InternOps?",
        conversation_history=h_stu_cert,
        assistant_scope="interns_os",
    )
    assert res_switch.resolved_from_context is True
    assert res_switch.domain == "internops"
    assert "InternOps Portal" in res_switch.effective_query
    assert "certificates" in res_switch.effective_query.lower()


def test_m1_missing_or_conflicting_antecedent_triggers_clarification() -> None:
    engine = QueryUnderstandingEngine()

    # No history -> pronoun must ask clarification instead of guessing
    empty_pronoun = engine.analyze_with_context(
        "How does it work?",
        conversation_history=[],
        assistant_scope="public",
    )
    assert empty_pronoun.needs_clarification is True
    assert empty_pronoun.clarification_state is not None
    assert empty_pronoun.clarification_state.pending is True

    # Conflicting two-product comparison -> singular "that one" must ask clarification
    conflicting_history = [
        ConversationTurn(
            role="user",
            content="Compare Student Application dashboard and InternOps Portal dashboard.",
        ),
        ConversationTurn(
            role="assistant",
            content="Student Application Dashboard differs from InternOps Portal Dashboard.",
        ),
    ]
    ambig_ref = engine.analyze_with_context(
        "Tell me about that one",
        conversation_history=conflicting_history,
        assistant_scope="public",
    )
    assert ambig_ref.needs_clarification is True
    assert ambig_ref.clarification_state is not None
    assert ambig_ref.clarification_state.pending is True


def test_m1_six_turn_history_cap_truncates_old_context() -> None:
    engine = QueryUnderstandingEngine()
    assert MAX_CONVERSATION_HISTORY_TURNS == 6

    arena_turn = [
        ConversationTurn(role="user", content="How do I join Arena?"),
        ConversationTurn(role="assistant", content="Open Arena."),
    ]
    five_filler_turns: List[ConversationTurn] = []
    for i in range(5):
        five_filler_turns.append(ConversationTurn(role="user", content=f"What is the weather in Tokyo day {i}?"))
        five_filler_turns.append(ConversationTurn(role="assistant", content=f"Sunny day {i}."))

    # 1 arena turn + 5 filler turns = 6 complete turns (12 messages): Arena is STILL inside window
    within_six_turns = engine.analyze_with_context(
        "How does it work?",
        conversation_history=arena_turn + five_filler_turns,
        assistant_scope="public",
    )
    assert within_six_turns.resolved_from_context is True
    assert "Arena" in within_six_turns.effective_query

    # 1 arena turn + 6 filler turns = 7 complete turns (14 messages): Arena falls outside the 6-turn window
    six_filler_turns = five_filler_turns + [
        ConversationTurn(role="user", content="What is the weather in Tokyo day 5?"),
        ConversationTurn(role="assistant", content="Sunny day 5."),
    ]
    beyond_six_turns = engine.analyze_with_context(
        "How does it work?",
        conversation_history=arena_turn + six_filler_turns,
        assistant_scope="public",
    )
    assert beyond_six_turns.needs_clarification is True
    assert "Arena" not in beyond_six_turns.effective_query


def test_m1_clarification_continuity_and_consecutive_identical_questions() -> None:
    engine = QueryUnderstandingEngine()

    # After Turn 1 ambiguous ("Where can I see my certificates?") and Turn 2 short clarification ("InternOps"),
    # Turn 3 ("How do I open it?") recovers BOTH "certificates" and "InternOps" within the 6-turn window.
    history_with_clar = [
        ConversationTurn(role="user", content="Where can I see my certificates?"),
        ConversationTurn(
            role="assistant",
            content="Please clarify: UpToSkills Student Application or InternOps Portal?",
        ),
        ConversationTurn(role="user", content="InternOps"),
        ConversationTurn(
            role="assistant",
            content="In InternOps Portal, certificates are shown on My Certificates.",
        ),
    ]
    follow = engine.analyze_with_context(
        "How do I open it?",
        conversation_history=history_with_clar,
        assistant_scope="interns_os",
    )
    assert follow.needs_clarification is False
    assert follow.resolved_from_context is True
    assert follow.domain == "internops"
    assert "certificates" in follow.effective_query.lower()
    assert "InternOps Portal" in follow.effective_query

    # Consecutive identical user turns are NOT discarded by text equality
    consecutive = sanitize_history_turns(
        [
            {"role": "user", "content": "How do I join Arena?"},
            {"role": "assistant", "content": "Open Arena."},
            {"role": "user", "content": "How do I join Arena?"},
        ]
    )
    assert [t.content for t in consecutive] == [
        "How do I join Arena?",
        "Open Arena.",
        "How do I join Arena?",
    ]


def test_m1_public_scope_enforced_across_clarification_conflict_and_short_ood() -> None:
    engine = QueryUnderstandingEngine()

    # 1. Public conversation never receives private InternOps candidates in clarification_state
    pub_cert = engine.analyze_with_context(
        "Where can I see my certificates?",
        assistant_scope="public",
    )
    assert "internops" not in (pub_cert.clarification_state.candidate_domains if pub_cert.clarification_state else [])
    assert not any(
        rid.startswith("INTERNOPS-") and rid != "INTERNOPS-PORTAL-001"
        for rid in (pub_cert.clarification_state.candidate_record_ids if pub_cert.clarification_state else [])
    )

    # 2. Even with an existing pending clarification, replying "InternOps" in public mode blocks switching into InternOps
    blocked_reply = engine.analyze_with_context(
        "InternOps",
        clarification_state=ClarificationState(
            pending=True,
            reason="Please clarify product.",
            candidate_domains=["student_app", "internops"],
            candidate_record_ids=["UPT-STUDENT-CERTIFICATES-001", "INTERNOPS-CERTIFICATES-001"],
            original_query="Where can I see my certificates?",
            clarification_turns=1,
        ),
        assistant_scope="public",
    )
    assert blocked_reply.domain is None
    assert blocked_reply.is_in_domain is False
    assert blocked_reply.candidate_domains == []
    assert blocked_reply.candidate_record_ids == []
    assert (blocked_reply.signals or {}).get("public_internops_scope_blocked") is True

    # 3. Domain-switch follow-up ("What about InternOps?") is blocked cleanly in public scope
    blocked_switch = engine.analyze_with_context(
        "What about InternOps?",
        conversation_history=[
            ConversationTurn(role="user", content="Where are certificates in Student App?"),
            ConversationTurn(role="assistant", content="In My Certificate."),
        ],
        assistant_scope="public",
    )
    assert blocked_switch.domain is None
    assert blocked_switch.is_in_domain is False
    assert blocked_switch.candidate_record_ids == []

    # 4. Same-product multi-module conflict must NOT hardcode "internops" in candidate_domains
    same_product_conflict = engine.analyze_with_context(
        "Tell me about that one",
        conversation_history=[
            ConversationTurn(role="user", content="How do daily Arena and My Leagues work?"),
            ConversationTurn(role="assistant", content="Arena is daily challenges and My Leagues tracks leagues."),
        ],
        assistant_scope="public",
    )
    assert same_product_conflict.needs_clarification is True
    assert same_product_conflict.candidate_domains == ["student_app"]

    # 5. Short (<3 words) OOD fragments must not match fuzzy catalog patterns
    short_ood = engine.analyze_with_context(
        "How does it work?",
        conversation_history=[
            ConversationTurn(role="user", content="Pizza?"),
            ConversationTurn(role="assistant", content="Outside scope."),
        ],
        assistant_scope="public",
    )
    assert short_ood.needs_clarification is True
    assert short_ood.domain is None


def test_m1_real_orchestrator_blocks_public_clarification_switch_into_internops_retrieval() -> None:
    from backend.retrieval.hybrid import SemanticRetrievalEngine
    from backend.retrieval.models import PlatformChunkEvidence
    from backend.retrieval.evidence_evaluator import EvidenceEvaluator
    from backend.retrieval.context_builder import ContextBuilder
    from backend.generation.generator import AnswerGenerator
    from backend.llm.config import LLMRoutingConfig
    from backend.llm.fallback_router import FallbackLLMRouter

    kb_queries: List[Dict[str, Any]] = []

    class TrackingPlatformKBRetriever:
        def retrieve(
            self,
            *,
            query_text: str = "",
            query_embedding: Any = None,
            top_k: int = 5,
            product_filters: Any = None,
            candidate_record_ids: Any = None,
            candidate_record_groups: Any = None,
            relation_kind: Any = None,
            min_similarity: Any = None,
            **kwargs: Any,
        ) -> Any:
            kb_queries.append({"product_filters": product_filters, "record_ids": candidate_record_ids})
            return [], {}

    class StubEmbedder:
        model_name = "all-MiniLM-L6-v2"
        dimension = 384

        def embed_query_with_metrics(self, text: str) -> Any:
            return [0.0] * 384, 1.0

    retrieval_engine = SemanticRetrievalEngine(
        embedding_service=StubEmbedder(),  # type: ignore[arg-type]
        platform_retriever=TrackingPlatformKBRetriever(),  # type: ignore[arg-type]
    )
    offline_router = FallbackLLMRouter(config=LLMRoutingConfig(slots=[]))
    orch = RAGPipelineOrchestrator(
        retrieval_engine=retrieval_engine,
        evidence_evaluator=EvidenceEvaluator(llm_router=offline_router),
        context_builder=ContextBuilder(),
        answer_generator=AnswerGenerator(llm_router=offline_router),
    )

    from backend.retrieval.auth import AuthProvider

    candidate_auth = AuthProvider._seal_context(
        user_id="usr_pub_1",
        session_id="sess_pub_1",
        auth_method="node_s2s_hs256",
        roles=("candidate",),
    )

    # Turn 1: public user starts with an ambiguous platform question
    t1 = orch.run(
        "Where can I see my certificates?",
        auth_context=candidate_auth,
        conversation_history=[],
        assistant_scope="public",
    )
    assert t1.needs_clarification is True
    assert t1.clarification_state is not None
    assert "internops" not in t1.clarification_state.candidate_domains
    assert not any(
        rid.startswith("INTERNOPS-") and rid != "INTERNOPS-PORTAL-001"
        for rid in t1.clarification_state.candidate_record_ids
    )

    # Turn 2: public user replies "InternOps" attempting to pivot clarification into private InternOps
    kb_queries.clear()
    t2 = orch.run(
        "InternOps",
        auth_context=candidate_auth,
        conversation_history=[
            {"role": "user", "content": "Where can I see my certificates?"},
            {"role": "assistant", "content": t1.answer},
        ],
        clarification_state=t1.clarification_state,
        assistant_scope="public",
    )
    assert t2.response_status == "out_of_domain"
    assert kb_queries == []
    assert t2.retrieved_sources == []
    assert t2.clarification_state is not None and t2.clarification_state.pending is False


def test_m1_orchestrator_passes_effective_query_and_persists_clarification_state() -> None:
    captured_requests: List[Any] = []

    class FakeRetrievalEngine:
        def retrieve(self, req: Any, *, auth_context: Any = None, raise_on_security_error: bool = False) -> Any:
            captured_requests.append(req)
            from backend.retrieval.models import RetrievalResult
            return RetrievalResult(
                query=req.query,
                normalized_query=req.phase7_analysis.normalized_query,
                retrieval_scope="platform_knowledge_base",
                retrieval_success=True,
                applied_filters={"domain": req.phase7_analysis.domain},
                needs_clarification=req.phase7_analysis.needs_clarification,
                clarification_reason=req.phase7_analysis.clarification_reason,
                clarification_questions=req.phase7_analysis.clarification_questions,
            )

    class FakeEvaluator:
        def evaluate(self, retrieval_result: Any, use_llm: Optional[bool] = None) -> Any:
            from backend.retrieval.phase9_models import EvidenceEvaluationResult
            return EvidenceEvaluationResult(
                original_query=retrieval_result.query,
                normalized_query=retrieval_result.normalized_query,
                retrieval_scope=retrieval_result.retrieval_scope,
                evaluation_success=True,
                needs_clarification=retrieval_result.needs_clarification,
                clarification_reason=retrieval_result.clarification_reason,
                clarification_questions=retrieval_result.clarification_questions,
            )

    class FakeBuilder:
        def build(self, eval_result: Any) -> Any:
            from backend.retrieval.phase9_models import ContextBundle
            return ContextBundle(
                query=eval_result.original_query,
                normalized_query=eval_result.normalized_query,
                retrieval_scope=eval_result.retrieval_scope,
                needs_clarification=eval_result.needs_clarification,
                clarification_reason=eval_result.clarification_reason,
                clarification_questions=eval_result.clarification_questions,
            )

    class FakeGenerator:
        llm_router = None

        def generate(
            self,
            context_bundle: Any,
            *,
            evaluation_result: Any = None,
            query_analysis: Any = None,
            auth_context: Any = None,
            enforce_upload_ownership: bool = True,
        ) -> AnswerGenerationResult:
            status_val = "clarification_required" if context_bundle.needs_clarification else "answered"
            return AnswerGenerationResult(
                query=context_bundle.query,
                normalized_query=context_bundle.normalized_query,
                answer=(
                    "Please specify Student Application or InternOps Portal."
                    if context_bundle.needs_clarification
                    else f"Resolved answer for: {context_bundle.query} [C1]"
                ),
                response_status=status_val,
                grounded=True,
                evidence_assessment=EvidenceAssessment(
                    groundedness_status="clarification_needed" if context_bundle.needs_clarification else "grounded",
                    insufficient_evidence=bool(context_bundle.needs_clarification),
                ),
                needs_clarification=bool(context_bundle.needs_clarification),
                clarification_reason=context_bundle.clarification_reason,
                clarification_questions=list(context_bundle.clarification_questions),
            )

    orch = RAGPipelineOrchestrator(
        retrieval_engine=FakeRetrievalEngine(),
        evidence_evaluator=FakeEvaluator(),
        context_builder=FakeBuilder(),
        answer_generator=FakeGenerator(),
    )

    res1 = orch.run("Where can I see my certificates?", assistant_scope="interns_os")
    assert res1.needs_clarification is True
    assert res1.clarification_state is not None
    assert res1.clarification_state.pending is True

    res2 = orch.run(
        "InternOps",
        conversation_history=[
            {"role": "user", "content": "Where can I see my certificates?"},
            {"role": "assistant", "content": res1.answer},
        ],
        clarification_state=res1.clarification_state,
        assistant_scope="interns_os",
    )
    assert res2.needs_clarification is False
    assert res2.original_query == "InternOps"
    assert "Where can I see my certificates?" in res2.effective_query
    assert "InternOps Portal" in res2.effective_query
    assert res2.resolved_from_context is True
    assert res2.clarification_state is not None and res2.clarification_state.pending is False
    assert captured_requests[-1].query == res2.effective_query


def test_m1_internal_api_preserves_scope_and_returns_clarification_state() -> None:
    provider = NodeGatewayAuthProvider(shared_secret=TEST_S2S_SECRET)
    seen_calls: List[Dict[str, Any]] = []

    class StubOrchestrator:
        def __init__(self) -> None:
            self.query_engine = QueryUnderstandingEngine()

        def run(
            self,
            query: str,
            *,
            auth_context: Optional[TrustedAuthContext] = None,
            conversation_history: Any = None,
            clarification_state: Any = None,
            assistant_scope: str = "public",
            **kwargs: Any,
        ) -> AnswerGenerationResult:
            qa = self.query_engine.analyze_with_context(
                query,
                conversation_history=conversation_history,
                clarification_state=clarification_state,
                assistant_scope=assistant_scope,  # type: ignore[arg-type]
            )
            seen_calls.append(
                {
                    "query": query,
                    "effective_query": qa.effective_query,
                    "history": list(conversation_history or []),
                    "scope": assistant_scope,
                    "roles": auth_context.roles if auth_context else [],
                }
            )
            if qa.needs_clarification:
                return AnswerGenerationResult(
                    query=qa.effective_query,
                    normalized_query=qa.normalized_query,
                    answer=qa.clarification_reason or "Please clarify.",
                    response_status="clarification_required",
                    grounded=True,
                    evidence_assessment=EvidenceAssessment(groundedness_status="clarification_needed"),
                    needs_clarification=True,
                    clarification_reason=qa.clarification_reason,
                    clarification_questions=qa.clarification_questions,
                    original_query=qa.original_query,
                    effective_query=qa.effective_query,
                    resolved_from_context=qa.resolved_from_context,
                    clarification_state=qa.clarification_state,
                )
            return AnswerGenerationResult(
                query=qa.effective_query,
                normalized_query=qa.normalized_query,
                answer=f"Answer for {qa.effective_query}",
                response_status="answered",
                grounded=True,
                evidence_assessment=EvidenceAssessment(groundedness_status="grounded"),
                needs_clarification=False,
                original_query=qa.original_query,
                effective_query=qa.effective_query,
                resolved_from_context=qa.resolved_from_context,
                clarification_state=ClarificationState(pending=False),
            )

    app = create_internal_rag_app(auth_provider=provider, orchestrator_factory=StubOrchestrator)
    client = TestClient(app)

    # 8 prior turns + 1 latest turn: Python API caps bounded history at MAX_CONVERSATION_HISTORY_TURNS (6)
    intern_token_1 = _mint_node_jwt(_base_claims(roles=["intern"], jti=str(uuid.uuid4())))
    resp1 = client.post(
        "/internal/v1/rag/chat",
        headers={"X-Internal-Service-Token": intern_token_1},
        json={
            "assistant": "interns_os",
            "conversation_id": "conv-m1-1",
            "messages": [{"role": "user", "content": "Where are certificates?"}],
        },
    )
    assert resp1.status_code == 200
    body1 = resp1.json()
    assert body1["needs_clarification"] is True
    assert body1["clarification_state"]["pending"] is True

    # 8 complete turns (16 messages) + 1 current turn: Python API keeps exact 6 complete turns (12 messages)
    # in oldest-to-newest chronological order, excluding older turns and current turn duplication
    eight_complete_turns = []
    for i in range(8):
        eight_complete_turns.append({"role": "user", "content": f"Filler user turn {i}"})
        eight_complete_turns.append({"role": "assistant", "content": f"Filler assistant turn {i}"})

    intern_token_2 = _mint_node_jwt(_base_claims(roles=["intern"], jti=str(uuid.uuid4())))
    resp2 = client.post(
        "/internal/v1/rag/chat",
        headers={"X-Internal-Service-Token": intern_token_2},
        json={
            "assistant": "interns_os",
            "conversation_id": "conv-m1-1",
            "clarification_state": body1["clarification_state"],
            "messages": eight_complete_turns + [{"role": "user", "content": "InternOps"}],
        },
    )
    assert resp2.status_code == 200
    body2 = resp2.json()
    assert body2["needs_clarification"] is False
    assert body2["resolved_from_context"] is True
    assert body2["clarification_state"]["pending"] is False
    forwarded_hist = seen_calls[-1]["history"]
    assert len(forwarded_hist) == 12
    assert [t.content for t in forwarded_hist] == [
        item["content"] for item in eight_complete_turns[4:]
    ]
    assert all(t.content != "InternOps" for t in forwarded_hist)
    assert "Where are certificates?" in body2["effective_query"]
    assert "InternOps Portal" in body2["effective_query"]

    # Cross-scope check: candidate / public cannot call interns_os even with M1 payload
    cand_token = _mint_node_jwt(_base_claims(roles=["candidate"], jti=str(uuid.uuid4())))
    denied = client.post(
        "/internal/v1/rag/chat",
        headers={"X-Internal-Service-Token": cand_token},
        json={
            "assistant": "interns_os",
            "conversation_id": "conv-m1-1",
            "messages": [{"role": "user", "content": "InternOps"}],
        },
    )
    assert denied.status_code == 403
