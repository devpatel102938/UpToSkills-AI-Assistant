"""
Phase 7 orchestrator: Query Understanding & Domain Classification.

Provides a clean public class (QueryUnderstandingEngine) and function
(analyze_query) suitable for Phase 8 consumption without ChromaDB or LLM calls.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Literal, Optional, Sequence

from backend.query.catalog import CANONICAL_PRODUCT_NAMES, KnowledgeCatalog
from backend.query.classifier import (
    DomainAndModuleClassifier,
    IntentClassifier,
    compute_overall_confidence,
)
from backend.query.memory import resolve_contextual_query
from backend.query.models import (
    ClarificationState,
    ConversationTurn,
    QueryAnalysisResult,
    QueryConfig,
)
from backend.query.preprocessor import preprocess_query


class QueryUnderstandingEngine:
    """
    Stateless-per-query orchestrator running the complete Phase 7 flow:
      preprocess -> intent -> domain/module/feature -> ambiguity/confidence -> QueryAnalysisResult.
    """

    def __init__(
        self,
        catalog: Optional[KnowledgeCatalog] = None,
        config: Optional[QueryConfig] = None,
        source_path: Optional[Path] = None,
    ) -> None:
        self.config = config or QueryConfig()
        self.catalog = catalog or KnowledgeCatalog(source_path=source_path)
        self.intent_classifier = IntentClassifier()
        self.domain_classifier = DomainAndModuleClassifier(self.catalog)

    def analyze(self, query: Any) -> QueryAnalysisResult:
        """Analyzes a user query and returns a structured Phase 7 result."""
        preprocessed = preprocess_query(query, self.config)
        intent_res = self.intent_classifier.classify(preprocessed, self.config)
        domain_res = self.domain_classifier.classify(preprocessed, intent_res, self.config)
        overall_conf = compute_overall_confidence(intent_res, domain_res)

        needs_clarification = domain_res.needs_clarification
        clarification_reason = domain_res.clarification_reason
        clarification_questions = list(domain_res.clarification_questions)

        explicit_ood = any(
            r.startswith(("explicit out-of-domain", "external product/tool"))
            for r in domain_res.reasons
        )

        # Resolve shorthand or unambiguous domain+module queries cleanly without
        # arbitrary query-length cliffs when product domain and canonical module are clear.
        clear_domain_module = (
            preprocessed.is_valid
            and domain_res.is_in_domain
            and domain_res.domain is not None
            and domain_res.module is not None
            and not domain_res.needs_clarification
            and not explicit_ood
        )
        if (
            clear_domain_module
            and intent_res.intent == "unknown"
            and (
                len(preprocessed.tokens) <= 7
                or (
                    domain_res.domain_confidence >= self.config.domain_confidence_threshold
                    and domain_res.module_confidence >= 0.72
                )
            )
        ):
            intent_res = intent_res.__class__(
                intent="information",
                confidence=max(intent_res.confidence, 0.72),
                reasons=list(intent_res.reasons)
                + ["topic/module lookup resolved from unambiguous domain and module"],
                scores={
                    **dict(intent_res.scores),
                    "information": max(float(intent_res.scores.get("information", 0.0)), 0.72),
                },
            )
            overall_conf = compute_overall_confidence(intent_res, domain_res)

        unscoped_with_clear_intent = (
            domain_res.relation_kind == "unscoped_platform_query"
            and intent_res.intent != "unknown"
            and not explicit_ood
        )

        # Low-confidence or unknown intent guard on unclear / incomplete queries
        if (
            preprocessed.is_valid
            and not needs_clarification
            and not unscoped_with_clear_intent
            and (
                (domain_res.is_in_domain and (
                    intent_res.intent == "unknown"
                    or overall_conf < self.config.overall_confidence_threshold
                ))
                or (not domain_res.is_in_domain and not explicit_ood and intent_res.intent == "unknown")
            )
        ):
            needs_clarification = True
            clarification_reason = clarification_reason or (
                "Could not determine your exact question or intent with sufficient confidence. "
                "Please rephrase what you want to find, learn, or do in UpToSkills."
            )
            if not clarification_questions:
                clarification_questions = [
                    "Could you clarify what action or information you are looking for?"
                ]

        product_name = (
            CANONICAL_PRODUCT_NAMES.get(domain_res.domain)
            if domain_res.domain is not None
            else None
        )

        return QueryAnalysisResult(
            original_query=preprocessed.original_query,
            normalized_query=preprocessed.normalized_query,
            domain=domain_res.domain,
            product_name=product_name,
            module=domain_res.module,
            feature=domain_res.feature,
            intent=intent_res.intent,
            confidence=overall_conf,
            domain_confidence=domain_res.domain_confidence,
            intent_confidence=intent_res.confidence,
            module_confidence=domain_res.module_confidence,
            is_in_domain=domain_res.is_in_domain,
            is_valid_query=preprocessed.is_valid,
            needs_clarification=needs_clarification,
            clarification_reason=clarification_reason,
            clarification_questions=clarification_questions,
            candidate_domains=domain_res.candidate_domains,
            candidate_record_ids=domain_res.candidate_record_ids,
            matched_record_route_only=domain_res.matched_record_route_only,
            effective_query=preprocessed.original_query,
            resolved_from_context=False,
            clarification_state=ClarificationState(
                pending=bool(needs_clarification),
                reason=clarification_reason if needs_clarification else None,
                candidate_domains=list(domain_res.candidate_domains) if needs_clarification else [],
                candidate_record_ids=list(domain_res.candidate_record_ids) if needs_clarification else [],
                original_query=preprocessed.original_query if needs_clarification else None,
                clarification_turns=1 if needs_clarification else 0,
            ),
            signals={
                "scoring_type": "heuristic_routing_score",
                "was_truncated": preprocessed.was_truncated,
                "relation_kind": domain_res.relation_kind,
                "candidate_record_groups": domain_res.candidate_record_groups,
                "domain_scores": domain_res.scores,
                "domain_reasons": domain_res.reasons,
                "intent_scores": intent_res.scores,
                "intent_reasons": intent_res.reasons,
            },
        )

    def analyze_with_context(
        self,
        query: Any,
        *,
        conversation_history: Optional[Sequence[ConversationTurn | Dict[str, str]]] = None,
        clarification_state: Optional[ClarificationState] = None,
        assistant_scope: Literal["public", "interns_os"] = "public",
    ) -> QueryAnalysisResult:
        """
        Runs bounded M1 conversational query resolution on top of Phase 7 analysis.
        """
        return resolve_contextual_query(
            "" if query is None else str(query),
            conversation_history=conversation_history,
            clarification_state=clarification_state,
            assistant_scope=assistant_scope,
            analyze_fn=self.analyze,
            catalog=self.catalog,
        )


_default_engine: Optional[QueryUnderstandingEngine] = None


def get_query_engine(
    config: Optional[QueryConfig] = None,
    source_path: Optional[Path] = None,
) -> QueryUnderstandingEngine:
    """Returns a shared QueryUnderstandingEngine instance (or new one when customized)."""
    global _default_engine
    if config is not None or source_path is not None or _default_engine is None:
        engine = QueryUnderstandingEngine(config=config, source_path=source_path)
        if config is None and source_path is None:
            _default_engine = engine
        return engine
    return _default_engine


def analyze_query(
    query: Any,
    config: Optional[QueryConfig] = None,
    source_path: Optional[Path] = None,
) -> QueryAnalysisResult:
    """One-call public Phase 7 entry point for Phase 8 and backend/API integration."""
    return get_query_engine(config=config, source_path=source_path).analyze(query)
