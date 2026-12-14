"""
End-to-End RAG Response Orchestrator (Phases 7 -> 8 -> 9 -> 10).

Connects:
  QueryAnalysisResult (Phase 7)
    -> RetrievalResult (Phase 8, fail-closed TrustedAuthContext)
    -> EvidenceEvaluationResult (Phase 9)
    -> ContextBundle (Phase 9)
    -> AnswerGenerationResult (Phase 10)
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Union

from backend.generation.generator import AnswerGenerator
from backend.generation.models import AnswerGenerationResult
from backend.llm.fallback_router import FallbackLLMRouter
from backend.query.models import ClarificationState, ConversationTurn, QueryAnalysisResult
from backend.query.understanding import QueryUnderstandingEngine, get_query_engine
from backend.retrieval.auth import AUTH_DENIAL_ERROR_CODES, TrustedAuthContext
from backend.retrieval.context_builder import ContextBuilder
from backend.retrieval.evidence_evaluator import EvidenceEvaluator
from backend.retrieval.hybrid import SemanticRetrievalEngine, get_retrieval_engine
from backend.retrieval.models import RequestedScope, RetrievalRequest, RetrievalResult


class RAGPipelineOrchestrator:
    """
    Coordinates the full Phase 7-10 query-to-answer pipeline without weakening
    Phase 8 ownership checks or Phase 9 verification boundaries.
    """

    def __init__(
        self,
        *,
        query_engine: Optional[QueryUnderstandingEngine] = None,
        retrieval_engine: Optional[SemanticRetrievalEngine] = None,
        evidence_evaluator: Optional[EvidenceEvaluator] = None,
        context_builder: Optional[ContextBuilder] = None,
        answer_generator: Optional[AnswerGenerator] = None,
        llm_router: Optional[FallbackLLMRouter] = None,
    ) -> None:
        self.query_engine = query_engine or get_query_engine()
        self.retrieval_engine = retrieval_engine or get_retrieval_engine()
        shared_router = llm_router
        if shared_router is None and (evidence_evaluator is None or answer_generator is None):
            if answer_generator is not None and getattr(answer_generator, "llm_router", None) is not None:
                shared_router = answer_generator.llm_router
            elif evidence_evaluator is not None and getattr(evidence_evaluator, "llm_router", None) is not None:
                shared_router = evidence_evaluator.llm_router
            else:
                shared_router = FallbackLLMRouter()
        self.evidence_evaluator = evidence_evaluator or EvidenceEvaluator(llm_router=shared_router)
        if llm_router is not None and getattr(self.evidence_evaluator, "llm_router", None) is None:
            self.evidence_evaluator.llm_router = llm_router
        self.context_builder = context_builder or ContextBuilder()
        self.answer_generator = answer_generator or AnswerGenerator(llm_router=shared_router)
        if llm_router is not None and getattr(self.answer_generator, "llm_router", None) is None:
            self.answer_generator.llm_router = llm_router

    def run(
        self,
        request_or_query: Union[RetrievalRequest, str],
        *,
        auth_context: Optional[TrustedAuthContext] = None,
        requested_scope: Optional[RequestedScope] = None,
        top_k: Optional[int] = None,
        document_ids: Optional[List[str]] = None,
        session_id: Optional[str] = None,
        use_llm_evaluation: Optional[bool] = None,
        raise_on_security_error: bool = False,
        conversation_history: Optional[Sequence[ConversationTurn | Dict[str, str]]] = None,
        clarification_state: Optional[ClarificationState] = None,
        assistant_scope: Literal["public", "interns_os"] = "public",
    ) -> AnswerGenerationResult:
        """Executes Phases 7 -> 8 -> 9 -> 10 sequentially and returns `AnswerGenerationResult`."""
        t0 = time.perf_counter()

        if isinstance(request_or_query, RetrievalRequest):
            req = request_or_query
            raw_query = "" if req.query is None else str(req.query)
        else:
            raw_query = "" if request_or_query is None else str(request_or_query)
            req = RetrievalRequest(
                query=request_or_query,
                requested_scope=requested_scope or "auto",
                top_k=top_k or 5,
                document_ids=document_ids,
                session_id=session_id,
            )

        # Phase 7: Query Understanding & Domain Classification (contextual when M1 state/history supplied)
        t_q = time.perf_counter()
        if req.phase7_analysis is not None:
            query_analysis = req.phase7_analysis
        elif conversation_history is not None or clarification_state is not None:
            query_analysis = self.query_engine.analyze_with_context(
                raw_query,
                conversation_history=conversation_history,
                clarification_state=clarification_state,
                assistant_scope=assistant_scope,
            )
        else:
            query_analysis = self.query_engine.analyze(raw_query)
        query_ms = round((time.perf_counter() - t_q) * 1000.0, 2)

        effective_query = (query_analysis.effective_query or "").strip() or raw_query
        req_with_p7 = req.model_copy(
            update={
                "query": effective_query if query_analysis.resolved_from_context else req.query,
                "phase7_analysis": query_analysis,
            }
        )

        # Short-circuit empty/invalid or ambiguous/OOD (when no uploaded docs targeted) safely
        # while still letting SemanticRetrievalEngine enforce upload auth boundaries when needed.
        t_ret = time.perf_counter()
        retrieval_result: RetrievalResult = self.retrieval_engine.retrieve(
            req_with_p7,
            auth_context=auth_context,
            raise_on_security_error=raise_on_security_error,
        )
        retrieval_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)

        # Phase 9a: Evidence Evaluation
        t_eval = time.perf_counter()
        eval_result = self.evidence_evaluator.evaluate(
            retrieval_result,
            use_llm=use_llm_evaluation,
        )
        evaluation_ms = round((time.perf_counter() - t_eval) * 1000.0, 2)

        # Phase 9b: Context Building
        t_ctx = time.perf_counter()
        context_bundle = self.context_builder.build(eval_result)
        context_ms = round((time.perf_counter() - t_ctx) * 1000.0, 2)

        # Phase 10: Answer Generation & Response Validation
        t_gen = time.perf_counter()
        final_answer = self.answer_generator.generate(
            context_bundle,
            evaluation_result=eval_result,
            query_analysis=query_analysis,
            auth_context=auth_context,
            enforce_upload_ownership=True,
        )
        generation_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        provider_ms = round(
            float(
                final_answer.provider_metadata.total_latency_ms
                if final_answer.provider_metadata is not None
                else 0.0
            ),
            2,
        )
        final_answer.original_query = query_analysis.original_query or raw_query
        final_answer.effective_query = effective_query
        final_answer.resolved_from_context = bool(query_analysis.resolved_from_context)

        has_auth_denial = any(
            e.category == "auth" or e.code in AUTH_DENIAL_ERROR_CODES
            for e in final_answer.errors
        )
        if has_auth_denial:
            final_answer.clarification_state = ClarificationState(pending=False)
        elif final_answer.needs_clarification:
            existing_state = query_analysis.clarification_state
            if existing_state is not None and existing_state.pending:
                final_answer.clarification_state = existing_state
            else:
                final_answer.clarification_state = ClarificationState(
                    pending=True,
                    reason=final_answer.clarification_reason,
                    candidate_domains=list(query_analysis.candidate_domains),
                    candidate_record_ids=list(query_analysis.candidate_record_ids),
                    original_query=final_answer.original_query,
                    clarification_turns=1,
                )
        else:
            final_answer.clarification_state = ClarificationState(pending=False)

        final_answer.latency_ms = total_ms
        final_answer.stage_latencies_ms = {
            "query_understanding_ms": query_ms,
            "retrieval_ms": retrieval_ms,
            "evidence_evaluation_ms": evaluation_ms,
            "context_building_ms": context_ms,
            "generation_ms": generation_ms,
            "provider_ms": provider_ms,
            "total_pipeline_ms": total_ms,
        }
        return final_answer


def generate_answer(
    query: Union[RetrievalRequest, str],
    *,
    auth_context: Optional[TrustedAuthContext] = None,
    requested_scope: Optional[RequestedScope] = None,
    top_k: Optional[int] = None,
    document_ids: Optional[List[str]] = None,
    session_id: Optional[str] = None,
    orchestrator: Optional[RAGPipelineOrchestrator] = None,
    **extra_kwargs: Any,
) -> AnswerGenerationResult:
    """One-call public Phase 10 end-to-end orchestration entry point."""
    orch = orchestrator or RAGPipelineOrchestrator(**extra_kwargs)
    return orch.run(
        query,
        auth_context=auth_context,
        requested_scope=requested_scope,
        top_k=top_k,
        document_ids=document_ids,
        session_id=session_id,
    )
