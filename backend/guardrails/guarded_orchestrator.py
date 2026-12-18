"""
Drop-in replacement for `RAGPipelineOrchestrator` that adds Phase 12 guardrails:

    user query -> InputGuard -> (RAG pipeline, with deadline) -> OutputGuard -> response

`GuardedRAGOrchestrator.run(...)` has the same signature and return type as
`RAGPipelineOrchestrator.run(...)`, so `create_internal_rag_app(orchestrator_factory=...)`
needs no other change. Authentication errors always propagate unchanged.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any, Optional, Union

from backend.generation.models import AnswerGenerationResult
from backend.guardrails import fallback, messages
from backend.guardrails.config import GuardrailConfig
from backend.guardrails.input_guard import InputGuard
from backend.guardrails.output_guard import OutputGuard
from backend.retrieval.auth import AuthenticationError, AuthorizationError
from backend.retrieval.models import RetrievalRequest

logger = logging.getLogger("rag.guardrails")


class GuardedRAGOrchestrator:
    def __init__(
        self,
        *,
        orchestrator: Optional[Any] = None,
        config: Optional[GuardrailConfig] = None,
        input_guard: Optional[InputGuard] = None,
        output_guard: Optional[OutputGuard] = None,
    ) -> None:
        self.config = config or GuardrailConfig.from_env()
        if orchestrator is None:
            from backend.generation.orchestrator import RAGPipelineOrchestrator

            orchestrator = RAGPipelineOrchestrator()
        self.inner = orchestrator
        self.input_guard = input_guard or InputGuard(self.config)
        self.output_guard = output_guard or OutputGuard(self.config)
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="rag-guard")

    def _run_inner(self, query: Union[RetrievalRequest, str], kwargs: dict) -> AnswerGenerationResult:
        timeout = self.config.pipeline_timeout_s
        if timeout <= 0:
            return self.inner.run(query, **kwargs)
        future = self._pool.submit(self.inner.run, query, **kwargs)
        # A timed-out worker thread cannot be killed; it finishes in the background and its result is dropped.
        return future.result(timeout=timeout)

    def run(self, request_or_query: Union[RetrievalRequest, str], **kwargs: Any) -> AnswerGenerationResult:
        if not self.config.enabled:
            return self.inner.run(request_or_query, **kwargs)

        if isinstance(request_or_query, RetrievalRequest):
            raw_query = "" if request_or_query.query is None else str(request_or_query.query)
        else:
            raw_query = "" if request_or_query is None else str(request_or_query)

        decision = self.input_guard.evaluate(raw_query, assistant_scope=kwargs.get("assistant_scope", "public"))
        logger.info(
            "guardrail input action=%s category=%s rules=%s redactions=%s",
            decision.action, decision.category, decision.rule_ids, decision.redactions,
        )  # the query text itself is never logged
        if decision.blocked:
            return fallback.from_decision(raw_query, decision)

        # Send the PII-redacted query downstream (retrieval, LLM, logs).
        query_in: Union[RetrievalRequest, str]
        if isinstance(request_or_query, RetrievalRequest):
            query_in = request_or_query.model_copy(update={"query": decision.sanitized_query})
        else:
            query_in = decision.sanitized_query

        try:
            result = self._run_inner(query_in, kwargs)
        except (AuthenticationError, AuthorizationError):
            raise
        except FutureTimeout:
            logger.warning("RAG pipeline exceeded %.0fs deadline", self.config.pipeline_timeout_s)
            return fallback.failure(
                raw_query, message=messages.TIMEOUT_MESSAGE, code="PIPELINE_TIMEOUT", category="timeout"
            )
        except Exception:  # never leak stack traces or provider text to the user
            logger.exception("RAG pipeline failed unexpectedly")
            return fallback.failure(
                raw_query, message=messages.INTERNAL_ERROR_MESSAGE, code="PIPELINE_ERROR", category="internal"
            )

        guard = {"action": "allow", "category": "ok"}
        if decision.redactions:
            guard["redactions"] = list(decision.redactions)
            result.limitations = [*result.limitations, messages.PII_NOTICE]
        result.guardrail = guard
        return self.output_guard.check(result)
