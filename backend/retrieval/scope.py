"""
Retrieval-scope selection for Phase 8 using explicit request context,
document/upload cues, and Phase 7 QueryAnalysisResult.

Prevents searching uploaded user files unnecessarily on pure platform questions
while avoiding false clarification blocks on non-UpToSkills uploaded-doc queries.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence

from backend.query.models import QueryAnalysisResult
from backend.retrieval.models import RetrievalRequest, ScopeDecision

_EXPLICIT_UPLOAD_RE = re.compile(
    r"\b(?:"
    r"(?:my|the|our)\s+(?:uploaded|attached)\s+(?:[a-z0-9_-]+\s+){0,2}(?:file|files|doc|docs|document|documents|pdf|docx|txt|notes|resume|agreement|contract|handbook|policy|report|syllabus|image|audio|video|transcript)s?|"
    r"(?:uploaded|attached)\s+(?:[a-z0-9_-]+\s+){0,2}(?:file|files|doc|docs|document|documents|pdf|docx|txt|notes|resume|agreement|contract|handbook|policy|report|syllabus|image|audio|video|transcript)s?|"
    r"(?:from|in|within|inside)\s+(?:my|the)\s+(?:uploaded\s+)?(?:[a-z0-9_-]+\s+){0,2}(?:pdf|docx|document|documents|notes|file|files|agreement|transcript)|"
    r"my\s+(?:pdf|document|notes|agreement|resume|transcript|upload|uploads)"
    r")\b",
    re.I,
)

_DOC_CONTENT_CUE_RE = re.compile(
    r"\b(?:"
    r"chapter\s+\d+|section\s+\d+|two\s+sections|page\s+\d+|"
    r"this\s+(?:document|pdf|file)|the\s+(?:document|pdf|uploaded|diagram)|"
    r"summarize|summary\s+of|explain\s+the\s+diagram"
    r")\b",
    re.I,
)


def _infer_domains_from_record_ids(record_ids: Sequence[str]) -> List[str]:
    """Derives unique canonical domains strictly from Phase 6 canonical ID prefixes."""
    seen: List[str] = []
    for rid in record_ids:
        dom = "student_app" if rid.startswith("UPT-") else ("internops" if rid.startswith("INTERNOPS-") else None)
        if dom and dom not in seen:
            seen.append(dom)
    return seen


def _resolve_platform_filters_for_hybrid(phase7: QueryAnalysisResult) -> tuple[List[str], bool]:
    """
    Determines product filters and whether genuine platform ambiguity remains
    when a query asks to compare uploaded material with platform documentation.
    """
    relation_kind = (phase7.signals or {}).get("relation_kind")
    if relation_kind == "product_conflict":
        return list(phase7.candidate_domains), True

    if phase7.domain is not None:
        return [phase7.domain], False

    if relation_kind in ("cross_product_comparison", "cross_product_transition"):
        return list(phase7.candidate_domains), False

    # If matched canonical records belong exclusively to one product (e.g. UPT-*
    # internship records on "UpToSkills internship requirements"), resolve cleanly.
    rec_domains = _infer_domains_from_record_ids(phase7.candidate_record_ids)
    if len(rec_domains) == 1:
        return rec_domains, False

    if phase7.needs_clarification:
        return list(phase7.candidate_domains), True

    return list(phase7.candidate_domains), False


def resolve_retrieval_scope(
    request: RetrievalRequest,
    phase7: QueryAnalysisResult,
) -> ScopeDecision:
    """
    Determines which retrieval pipeline(s) to invoke (uploaded_documents,
    platform_knowledge_base, or hybrid) without leaking across sources or
    ignoring unresolved Phase 7 ambiguity.
    """
    text = (phase7.normalized_query or str(request.query or "")).strip()
    signals = phase7.signals or {}
    relation_kind = signals.get("relation_kind")
    raw_groups = signals.get("candidate_record_groups") or []
    candidate_groups: List[List[str]] = [
        [str(rid) for rid in grp if rid]
        for grp in raw_groups
        if isinstance(grp, (list, tuple)) and any(grp)
    ]
    has_doc_ids = bool(request.document_ids)
    explicit_upload_cue = bool(_EXPLICIT_UPLOAD_RE.search(text))
    doc_section_cue = bool(_DOC_CONTENT_CUE_RE.search(text))
    upload_targeted = explicit_upload_cue or (has_doc_ids and (doc_section_cue or not phase7.is_in_domain))

    # 1. Explicit caller override -------------------------------------------
    if request.requested_scope == "uploaded_documents":
        return ScopeDecision(
            retrieval_scope="uploaded_documents",
            selection_reason="Explicit caller scope 'uploaded_documents'.",
            needs_clarification=False,
        )

    if request.requested_scope == "platform_knowledge_base":
        if phase7.is_in_domain and phase7.needs_clarification:
            return ScopeDecision(
                retrieval_scope="platform_knowledge_base",
                selection_reason="Platform query requires clarification before KB retrieval.",
                needs_clarification=True,
                clarification_reason=phase7.clarification_reason,
                clarification_questions=list(phase7.clarification_questions),
                candidate_domains=list(phase7.candidate_domains),
                candidate_record_ids=list(phase7.candidate_record_ids),
                candidate_record_groups=candidate_groups,
                relation_kind=relation_kind,
            )
        product_filters = [phase7.domain] if phase7.domain else list(phase7.candidate_domains)
        return ScopeDecision(
            retrieval_scope="platform_knowledge_base",
            selection_reason="Explicit caller scope 'platform_knowledge_base'.",
            needs_clarification=False,
            product_filters=product_filters,
            candidate_domains=list(phase7.candidate_domains),
            candidate_record_ids=list(phase7.candidate_record_ids),
            candidate_record_groups=candidate_groups,
            relation_kind=relation_kind,
        )

    if request.requested_scope == "hybrid":
        if phase7.is_in_domain:
            prod_filters, needs_clar = _resolve_platform_filters_for_hybrid(phase7)
            if needs_clar:
                return ScopeDecision(
                    retrieval_scope="hybrid",
                    selection_reason="Hybrid query contains conflicting or ambiguous platform target.",
                    needs_clarification=True,
                    clarification_reason=phase7.clarification_reason,
                    clarification_questions=list(phase7.clarification_questions),
                    product_filters=prod_filters,
                    candidate_domains=list(phase7.candidate_domains),
                    candidate_record_ids=list(phase7.candidate_record_ids),
                    candidate_record_groups=candidate_groups,
                    relation_kind=relation_kind,
                )
            return ScopeDecision(
                retrieval_scope="hybrid",
                selection_reason="Explicit caller scope 'hybrid' with platform routing.",
                needs_clarification=False,
                product_filters=prod_filters,
                candidate_domains=list(phase7.candidate_domains),
                candidate_record_ids=list(phase7.candidate_record_ids),
                candidate_record_groups=candidate_groups,
                relation_kind=relation_kind,
            )
        return ScopeDecision(
            retrieval_scope="hybrid",
            selection_reason="Explicit caller scope 'hybrid'.",
            needs_clarification=False,
        )

    # 2. Automatic scope resolution ("auto") --------------------------------
    # 2a. Both upload cues AND UpToSkills platform cues -> hybrid
    if (explicit_upload_cue or (has_doc_ids and doc_section_cue)) and phase7.is_in_domain:
        prod_filters, needs_clar = _resolve_platform_filters_for_hybrid(phase7)
        if needs_clar:
            return ScopeDecision(
                retrieval_scope="hybrid",
                selection_reason="Hybrid cues detected, but platform target requires clarification.",
                needs_clarification=True,
                clarification_reason=phase7.clarification_reason,
                clarification_questions=list(phase7.clarification_questions),
                product_filters=prod_filters,
                candidate_domains=list(phase7.candidate_domains),
                candidate_record_ids=list(phase7.candidate_record_ids),
                candidate_record_groups=candidate_groups,
                relation_kind=relation_kind,
            )
        return ScopeDecision(
            retrieval_scope="hybrid",
            selection_reason="Query references both uploaded documents and UpToSkills platform documentation.",
            needs_clarification=False,
            product_filters=prod_filters,
            candidate_domains=list(phase7.candidate_domains),
            candidate_record_ids=list(phase7.candidate_record_ids),
            candidate_record_groups=candidate_groups,
            relation_kind=relation_kind,
        )

    # 2b. Clear uploaded-document query (does not require Phase 7 in-domain match)
    if upload_targeted:
        return ScopeDecision(
            retrieval_scope="uploaded_documents",
            selection_reason=(
                "Explicit uploaded-document phrasing detected."
                if explicit_upload_cue
                else "Caller-selected document_ids with document-focused non-platform query."
            ),
            needs_clarification=False,
        )

    # 2c. Unclear non-platform document-like request without selected document_ids
    if not phase7.is_in_domain and doc_section_cue and not has_doc_ids:
        return ScopeDecision(
            retrieval_scope="uploaded_documents",
            selection_reason="Document section/summary requested without document selection or explicit upload reference.",
            needs_clarification=True,
            clarification_reason=(
                "It looks like you are asking about a document section or summary. "
                "Please select or attach the uploaded document you want to search."
            ),
            clarification_questions=[
                "Which uploaded document should I search to answer this?"
            ],
        )

    # 2d. Platform Knowledge Base query (respect Phase 7 ambiguity/relations strictly)
    if phase7.is_in_domain:
        if phase7.needs_clarification:
            return ScopeDecision(
                retrieval_scope="platform_knowledge_base",
                selection_reason="Platform query requires clarification before KB retrieval.",
                needs_clarification=True,
                clarification_reason=phase7.clarification_reason,
                clarification_questions=list(phase7.clarification_questions),
                candidate_domains=list(phase7.candidate_domains),
                candidate_record_ids=list(phase7.candidate_record_ids),
                candidate_record_groups=candidate_groups,
                relation_kind=relation_kind,
            )
        product_filters = [phase7.domain] if phase7.domain else list(phase7.candidate_domains)
        return ScopeDecision(
            retrieval_scope="platform_knowledge_base",
            selection_reason=(
                f"Phase 7 routed platform query (relation_kind={relation_kind or 'single_or_direct'})."
            ),
            needs_clarification=False,
            product_filters=product_filters,
            candidate_domains=list(phase7.candidate_domains),
            candidate_record_ids=list(phase7.candidate_record_ids),
            candidate_record_groups=candidate_groups,
            relation_kind=relation_kind,
        )

    # 2e. Vague ambiguous non-OOD query without upload or document context
    if phase7.needs_clarification:
        return ScopeDecision(
            retrieval_scope="platform_knowledge_base",
            selection_reason="Ambiguous query without clear source target.",
            needs_clarification=True,
            clarification_reason=phase7.clarification_reason,
            clarification_questions=list(phase7.clarification_questions),
        )

    # 2f. Explicit out-of-domain query -> platform KB safe no-match gate
    return ScopeDecision(
        retrieval_scope="platform_knowledge_base",
        selection_reason="No uploaded-document signal; routing to platform KB gate.",
        needs_clarification=False,
        candidate_domains=[],
        candidate_record_ids=[],
        relation_kind=relation_kind,
    )
