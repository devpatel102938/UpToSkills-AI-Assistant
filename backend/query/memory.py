"""
M1 Conversation Memory & Clarification Resolution for Phase 7 Query Understanding.

Resolves:
1. Short follow-up answers during a pending clarification (e.g., "InternOps",
   "Student App", "first", "yes", or a candidate module/option name).
2. Elliptical follow-ups, domain switches ("What about InternOps?"), and
   anaphora/pronoun references ("it", "that one", "those rewards") against a
   strictly bounded window of recent server-managed turns (max 6 turns).
3. Missing or conflicting antecedents by asking a clear clarification question
   rather than guessing.
4. Assistant scope boundaries ("public" vs "interns_os") without leaking private
   or cross-conversation context.
"""

from __future__ import annotations

import re
from typing import Callable, Dict, List, Literal, Optional, Sequence, Tuple

from backend.query.catalog import CANONICAL_PRODUCT_NAMES, KnowledgeCatalog
from backend.query.models import (
    ClarificationState,
    ConversationTurn,
    ProductDomain,
    QueryAnalysisResult,
)

MAX_CONVERSATION_HISTORY_TURNS = 6

AssistantScope = Literal["public", "interns_os"]

_INTERNOPS_CHOICE_RE = re.compile(
    r"\b(?:internops(?:\s+portal)?|intern\s+ops|interns?\s+os|intern\s+portal)\b",
    re.IGNORECASE,
)
_STUDENT_CHOICE_RE = re.compile(
    r"\b(?:student\s+app(?:lication)?|uptoskills\s+student|student\s+portal|public\s+(?:app|site|website))\b",
    re.IGNORECASE,
)
_BARE_STUDENT_RE = re.compile(r"^\s*(?:student|public|uptoskills)\s*$", re.IGNORECASE)
_FIRST_OPTION_RE = re.compile(
    r"^\s*(?:option\s*)?(?:1|one|first|the\s+first(?:\s+one)?|former)\s*[.!?]?\s*$",
    re.IGNORECASE,
)
_SECOND_OPTION_RE = re.compile(
    r"^\s*(?:option\s*)?(?:2|two|second|the\s+second(?:\s+one)?|latter)\s*[.!?]?\s*$",
    re.IGNORECASE,
)
_AFFIRMATIVE_RE = re.compile(
    r"^\s*(?:yes|yeah|yep|yup|sure|correct|right|exactly|confirmed|confirm|that\s+one|that|please)\s*[.!?]?\s*$",
    re.IGNORECASE,
)
_SINGULAR_PRONOUN_RE = re.compile(
    r"\b(?:it|its|itself|that\s+one|this\s+one)\b",
    re.IGNORECASE,
)
_ANAPHORA_RE = re.compile(
    r"\b(?:it|its|itself|that|that\s+one|this\s+one|those|them|they|these|there|same)\b",
    re.IGNORECASE,
)
_COMPARATIVE_SWITCH_RE = re.compile(
    r"^\s*(?:(?:what|how)\s+about|and\s+(?:in|for|about|on|what\s+about)|same\s+(?:for|in)|now\s+(?:for|in))\b",
    re.IGNORECASE,
)
_SHORT_ELLIPTICAL_CUED_RE = re.compile(
    r"^\s*(?:what\s+(?:rewards?|benefits?|credits?|points?|xp|eligibility|requirements?|steps?|features?)|"
    r"how\s+(?:to|do\s+i|can\s+i|much|many|long)|"
    r"where\s+(?:is|are|can\s+i)|"
    r"more\s+(?:details?|info(?:rmation)?)|"
    r"rewards?|benefits?|eligibility|requirements?|link|url|steps?|schedule|deadline)s?\s*[?!.]*\s*$",
    re.IGNORECASE,
)
_FOLLOWUP_DISCOURSE_PREFIX_RE = re.compile(
    r"^\s*(?:also|and|plus|so|then|what\s+else|tell\s+me\s+more)\b",
    re.IGNORECASE,
)


def _dedupe_preserve(items: Sequence[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def sanitize_history_turns(
    conversation_history: Optional[Sequence[ConversationTurn | Dict[str, str]]],
    *,
    max_turns: int = MAX_CONVERSATION_HISTORY_TURNS,
) -> List[ConversationTurn]:
    """
    Validates chronological history (oldest to newest) and caps history to the latest
    `max_turns` complete conversation turns (grouping each `user` message with its paired
    `assistant` response(s)). Preserves legitimate consecutive identical user questions.
    """
    if not conversation_history:
        return []
    normalized: List[ConversationTurn] = []
    for item in conversation_history:
        if isinstance(item, ConversationTurn):
            role = item.role
            content = (item.content or "").strip()
        elif isinstance(item, dict):
            role_raw = item.get("role")
            if role_raw not in ("user", "assistant"):
                continue
            role = role_raw
            content = str(item.get("content") or "").strip()
        else:
            continue
        if content:
            normalized.append(ConversationTurn(role=role, content=content[:3000]))

    if max_turns <= 0 or not normalized:
        return normalized

    turns: List[List[ConversationTurn]] = []
    for msg in normalized:
        if msg.role == "user" or not turns:
            turns.append([msg])
        else:
            turns[-1].append(msg)

    kept: List[ConversationTurn] = []
    for turn in turns[-max_turns:]:
        kept.extend(turn)
    return kept


def _extract_product_choice(
    query: str,
    candidate_domains: Sequence[ProductDomain],
) -> Optional[ProductDomain]:
    """Detects whether a clarification reply selects `student_app` or `internops`."""
    hit_ops = bool(_INTERNOPS_CHOICE_RE.search(query))
    hit_student = bool(_STUDENT_CHOICE_RE.search(query)) or bool(_BARE_STUDENT_RE.match(query))

    if hit_ops and hit_student:
        return None
    if hit_ops:
        if not candidate_domains or "internops" in candidate_domains:
            return "internops"
        return "internops"
    if hit_student:
        if not candidate_domains or "student_app" in candidate_domains:
            return "student_app"
        return "student_app"

    if _FIRST_OPTION_RE.match(query) and len(candidate_domains) >= 1:
        return candidate_domains[0]
    if _SECOND_OPTION_RE.match(query) and len(candidate_domains) >= 2:
        return candidate_domains[1]
    if _AFFIRMATIVE_RE.match(query) and len(candidate_domains) == 1:
        return candidate_domains[0]

    return None


def _match_candidate_records_by_reply(
    reply: str,
    candidate_record_ids: Sequence[str],
    catalog: KnowledgeCatalog,
) -> Tuple[List[str], Optional[ProductDomain], Optional[str]]:
    """
    Matches a short clarification reply against candidate catalog records
    (e.g., "Internships", "Hackathons", "Skill Leagues panel", "My Certificates").
    Returns (matched_record_ids, unique_domain_or_none, display_label_or_none).
    """
    clean = re.sub(r"[^a-z0-9\s]+", " ", reply.lower()).strip()
    tokens = {t for t in clean.split() if len(t) >= 3}
    if not tokens or not candidate_record_ids:
        return [], None, None

    scored: List[Tuple[int, str, ProductDomain, str]] = []
    for rid in candidate_record_ids:
        rec = catalog.records_by_id.get(rid)
        if not rec:
            continue
        title = str(rec.get("title") or "")
        module = str(rec.get("module") or "")
        haystack = f"{title} {module}".lower()
        hay_tokens = set(re.findall(r"[a-z0-9]+", haystack))
        overlap = len(tokens & hay_tokens)
        if overlap > 0:
            dom = rec.get("domain")
            if dom in ("student_app", "internops"):
                scored.append((overlap, rid, dom, title or module))

    if not scored:
        return [], None, None

    best_score = max(item[0] for item in scored)
    best = [item for item in scored if item[0] == best_score]
    matched_rids = [item[1] for item in best]
    domains = {item[2] for item in best}
    unique_dom: Optional[ProductDomain] = next(iter(domains)) if len(domains) == 1 else None
    label = best[0][3] if len(best) == 1 else (CANONICAL_PRODUCT_NAMES[unique_dom] if unique_dom else None)
    return matched_rids, unique_dom, label


def _extract_recent_topic(
    history: Sequence[ConversationTurn],
    analyze_fn: Callable[[str], QueryAnalysisResult],
    catalog: KnowledgeCatalog,
) -> Tuple[Optional[str], Optional[ProductDomain], Optional[str], List[str], bool]:
    """
    Walks bounded conversation history backwards (most recent user turn first)
    to recover the active UpToSkills topic/domain/module and candidate records.

    Returns (topic_text, domain, module, candidate_record_ids, has_conflicting_topics).
    """
    user_turns = [t.content for t in history if t.role == "user"]
    if not user_turns:
        return None, None, None, [], False

    pending_domain_override: Optional[ProductDomain] = None

    # Inspect most recent user turns first, carrying forward any short domain-only clarification
    # reply (e.g. "InternOps") so follow-up pronouns inherit the underlying module/topic too.
    for turn_text in reversed(user_turns):
        stripped = turn_text.strip()
        if not stripped:
            continue
        # Skip turns that are themselves pure unresolved anaphora/affirmations
        if _AFFIRMATIVE_RE.match(stripped) or _FIRST_OPTION_RE.match(stripped) or _SECOND_OPTION_RE.match(stripped):
            continue
        words = re.findall(r"[a-z0-9']+", stripped.lower())
        if len(words) <= 2 and _ANAPHORA_RE.fullmatch(stripped):
            continue

        analysis = analyze_fn(stripped)
        product_only_override = _extract_product_override(stripped)
        if (
            product_only_override is not None
            and analysis.module is None
            and len(words) <= 4
        ):
            if pending_domain_override is None:
                pending_domain_override = product_only_override
            continue

        relation_kind = str((analysis.signals or {}).get("relation_kind") or "")
        # Multiple distinct candidate modules or cross-product comparison in one prior turn
        groups = (analysis.signals or {}).get("candidate_record_groups") or []
        multi_entity_conflict = (
            relation_kind in ("cross_product_comparison", "product_conflict")
            or len(groups) >= 2
        )

        # Look for clear UpToSkills platform cues even if a broad prior query had no single domain
        has_topic_signal = (
            analysis.is_in_domain
            or analysis.domain is not None
            or analysis.module is not None
            or bool(analysis.candidate_record_ids)
        )
        if has_topic_signal and not (
            len(words) <= 4 and _ANAPHORA_RE.search(stripped) and analysis.module is None and analysis.domain is None
        ):
            resolved_dom = pending_domain_override or analysis.domain
            resolved_rids = (
                catalog.records_for_domain(analysis.candidate_record_ids, resolved_dom)
                if resolved_dom is not None and analysis.candidate_record_ids
                else list(analysis.candidate_record_ids)
            ) or list(analysis.candidate_record_ids)
            return (
                stripped,
                resolved_dom,
                analysis.module,
                resolved_rids,
                multi_entity_conflict and pending_domain_override is None,
            )

        # Never run fuzzy catalog fallback on queries already classified as out-of-domain
        if not analysis.is_in_domain:
            continue

        # Also check partial catalog record title overlap ONLY for short in-domain fragments
        stopwords = {
            "what", "how", "where", "when", "why", "who", "which", "is", "are", "was",
            "were", "the", "this", "that", "for", "and", "about", "with", "from", "into",
            "in", "on", "at", "to", "of", "by", "can", "do", "does", "did", "get", "my",
            "your", "our", "it", "its", "they", "them", "these", "those", "there", "please",
        }
        turn_tokens = {w for w in words if len(w) >= 3 and w not in stopwords}
        if len(turn_tokens) >= 1:
            for spec in catalog.patterns:
                spec_tokens = {
                    t
                    for t in re.findall(
                        r"[a-z0-9]+",
                        " ".join(list(spec.strong_phrases) + list(spec.supporting_phrases)).lower(),
                    )
                    if len(t) >= 3 and t not in stopwords
                }
                if spec_tokens & turn_tokens:
                    return (
                        stripped,
                        spec.domain,
                        spec.module,
                        list(spec.record_ids),
                        False,
                    )

    return None, None, None, [], False


def _extract_product_override(query: str) -> Optional[ProductDomain]:
    hit_ops = bool(_INTERNOPS_CHOICE_RE.search(query))
    hit_student = bool(_STUDENT_CHOICE_RE.search(query)) or bool(_BARE_STUDENT_RE.match(query))
    if hit_ops and not hit_student:
        return "internops"
    if hit_student and not hit_ops:
        return "student_app"
    return None


def _filter_public_record_ids(record_ids: Sequence[str]) -> List[str]:
    from backend.retrieval.auth import is_private_internops_evidence

    return [rid for rid in record_ids if not is_private_internops_evidence(record_id=rid)]


def _sanitize_domains_for_public(
    domains: Sequence[ProductDomain],
    allowed_record_ids: Sequence[str],
    catalog: KnowledgeCatalog,
) -> List[ProductDomain]:
    """Removes `internops` in public scope unless non-private InternOps records remain."""
    has_public_internops = any(
        catalog.records_by_id.get(rid, {}).get("domain") == "internops"
        for rid in allowed_record_ids
    )
    out: List[ProductDomain] = []
    for d in domains:
        if d == "student_app" or (d == "internops" and has_public_internops):
            if d not in out:
                out.append(d)
    return out


def _apply_scope_to_state(
    state: ClarificationState,
    assistant_scope: AssistantScope,
    catalog: KnowledgeCatalog,
) -> ClarificationState:
    if assistant_scope != "public" or not state.pending:
        return state
    allowed_rids = _filter_public_record_ids(state.candidate_record_ids)
    allowed_doms = _sanitize_domains_for_public(state.candidate_domains, allowed_rids, catalog)
    return state.model_copy(
        update={
            "candidate_domains": allowed_doms,
            "candidate_record_ids": allowed_rids,
        }
    )


def resolve_contextual_query(
    query: str,
    *,
    conversation_history: Optional[Sequence[ConversationTurn | Dict[str, str]]] = None,
    clarification_state: Optional[ClarificationState] = None,
    assistant_scope: AssistantScope = "public",
    analyze_fn: Callable[[str], QueryAnalysisResult],
    catalog: KnowledgeCatalog,
) -> QueryAnalysisResult:
    """
    Applies bounded M1 conversational resolution around Phase 7 `analyze_fn`,
    returning a complete `QueryAnalysisResult` populated with:
    - `original_query`: the raw user message of this turn
    - `effective_query`: the resolved standalone query passed to retrieval/generation
    - `resolved_from_context`: whether conversation history/clarification shaped the query
    - `clarification_state`: updated persistent clarification state for Node storage
    """
    raw_query = "" if query is None else str(query).strip()
    bounded_history = sanitize_history_turns(
        conversation_history,
        max_turns=MAX_CONVERSATION_HISTORY_TURNS,
    )
    base_analysis = analyze_fn(raw_query)

    def _build_public_internops_blocked(original: str) -> QueryAnalysisResult:
        msg = (
            "Private InternOps Portal information requires an authorized Interns OS session "
            "and cannot be resolved inside the public assistant."
        )
        return base_analysis.model_copy(
            update={
                "domain": None,
                "product_name": None,
                "module": None,
                "feature": None,
                "is_in_domain": False,
                "needs_clarification": False,
                "clarification_reason": None,
                "clarification_questions": [],
                "candidate_domains": [],
                "candidate_record_ids": [],
                "original_query": original,
                "effective_query": raw_query,
                "resolved_from_context": False,
                "clarification_state": ClarificationState(pending=False),
                "signals": {
                    **dict(base_analysis.signals or {}),
                    "public_internops_scope_blocked": True,
                    "scope_block_reason": msg,
                },
            }
        )

    def _finalize(
        res: QueryAnalysisResult,
        *,
        effective_q: str,
        resolved_from_ctx: bool,
        next_state: ClarificationState,
    ) -> QueryAnalysisResult:
        if assistant_scope == "public":
            sanitized_state = _apply_scope_to_state(next_state, assistant_scope, catalog)
            if res.needs_clarification:
                sanitized_rids = _filter_public_record_ids(res.candidate_record_ids)
                sanitized_doms = _sanitize_domains_for_public(
                    res.candidate_domains, sanitized_rids, catalog
                )
                # If a clarification only targeted private InternOps records/domains, block it in public scope
                if (res.candidate_record_ids or "internops" in res.candidate_domains) and not sanitized_rids and not sanitized_doms:
                    return _build_public_internops_blocked(raw_query)
                res = res.model_copy(
                    update={
                        "candidate_domains": sanitized_doms,
                        "candidate_record_ids": sanitized_rids,
                    }
                )
        else:
            sanitized_state = next_state
        return res.model_copy(
            update={
                "original_query": raw_query,
                "effective_query": effective_q,
                "resolved_from_context": resolved_from_ctx,
                "clarification_state": sanitized_state,
            }
        )

    if not base_analysis.is_valid_query:
        preserved = (
            clarification_state.model_copy(deep=True)
            if clarification_state is not None
            else ClarificationState()
        )
        return _finalize(base_analysis, effective_q=raw_query, resolved_from_ctx=False, next_state=preserved)

    # -------------------------------------------------------------------------
    # Path 1: Pending Clarification Resolution
    # -------------------------------------------------------------------------
    if clarification_state is not None and clarification_state.pending:
        orig_q = (clarification_state.original_query or "").strip() or raw_query
        if assistant_scope == "public":
            # Public conversations must never switch into or resolve private InternOps candidates/domains
            if _extract_product_override(raw_query) == "internops":
                return _build_public_internops_blocked(raw_query)
            cand_rids = _filter_public_record_ids(clarification_state.candidate_record_ids)
            cand_domains = _sanitize_domains_for_public(
                [d for d in clarification_state.candidate_domains if d in ("student_app", "internops")],
                cand_rids,
                catalog,
            )
        else:
            cand_domains = [
                d for d in clarification_state.candidate_domains if d in ("student_app", "internops")
            ]
            cand_rids = list(clarification_state.candidate_record_ids)

        chosen_domain = _extract_product_choice(raw_query, cand_domains) if cand_domains or assistant_scope != "public" else None
        matched_rids, record_domain, record_label = _match_candidate_records_by_reply(
            raw_query, cand_rids, catalog
        )
        if chosen_domain is None and record_domain is not None:
            if assistant_scope != "public" or record_domain in cand_domains:
                chosen_domain = record_domain

        if assistant_scope == "public" and chosen_domain == "internops":
            return _build_public_internops_blocked(raw_query)

        # Case 1A: User resolved the pending clarification with product and/or option
        if chosen_domain is not None or matched_rids:
            parts = [orig_q]
            if record_label and (
                chosen_domain is None or record_label != CANONICAL_PRODUCT_NAMES.get(chosen_domain)
            ):
                parts.append(record_label)
            if chosen_domain is not None:
                parts.append(CANONICAL_PRODUCT_NAMES[chosen_domain])
            effective_q = f"{parts[0]} ({' - '.join(parts[1:])})" if len(parts) > 1 else parts[0]

            reanalyzed = analyze_fn(effective_q)
            resolved_domain = chosen_domain or reanalyzed.domain
            if assistant_scope == "public" and resolved_domain == "internops":
                return _build_public_internops_blocked(raw_query)

            narrowed_rids = matched_rids or (
                catalog.records_for_domain(cand_rids, resolved_domain) if cand_rids else []
            )
            if not narrowed_rids:
                narrowed_rids = catalog.records_for_domain(reanalyzed.candidate_record_ids, resolved_domain)
            if assistant_scope == "public":
                narrowed_rids = _filter_public_record_ids(narrowed_rids)

            # Force clean resolution when candidate choice was unambiguous
            if resolved_domain is not None:
                updated = reanalyzed.model_copy(
                    update={
                        "domain": resolved_domain,
                        "product_name": CANONICAL_PRODUCT_NAMES[resolved_domain],
                        "is_in_domain": True,
                        "needs_clarification": False,
                        "clarification_reason": None,
                        "clarification_questions": [],
                        "candidate_domains": [resolved_domain],
                        "candidate_record_ids": narrowed_rids or reanalyzed.candidate_record_ids,
                        "domain_confidence": max(reanalyzed.domain_confidence, 0.85),
                        "confidence": max(reanalyzed.confidence, 0.78),
                    }
                )
                return _finalize(
                    updated,
                    effective_q=effective_q,
                    resolved_from_ctx=True,
                    next_state=ClarificationState(pending=False),
                )

            if not reanalyzed.needs_clarification:
                return _finalize(
                    reanalyzed,
                    effective_q=effective_q,
                    resolved_from_ctx=True,
                    next_state=ClarificationState(pending=False),
                )

            next_turns = clarification_state.clarification_turns + 1
            return _finalize(
                reanalyzed,
                effective_q=effective_q,
                resolved_from_ctx=True,
                next_state=ClarificationState(
                    pending=True,
                    reason=reanalyzed.clarification_reason,
                    candidate_domains=list(reanalyzed.candidate_domains),
                    candidate_record_ids=list(reanalyzed.candidate_record_ids),
                    original_query=orig_q,
                    clarification_turns=next_turns,
                ),
            )

        # Case 1B: User pivoted cleanly to a self-contained new question -> reset stale clarification
        words = re.findall(r"[a-z0-9']+", raw_query.lower())
        is_self_contained_pivot = (
            not base_analysis.needs_clarification
            and not _ANAPHORA_RE.search(raw_query)
            and (
                (not base_analysis.is_in_domain and len(words) >= 3)
                or (base_analysis.domain is not None and len(words) >= 3)
                or (base_analysis.is_in_domain and base_analysis.intent != "unknown" and len(words) >= 4)
            )
        )
        if is_self_contained_pivot:
            return _finalize(
                base_analysis,
                effective_q=raw_query,
                resolved_from_ctx=False,
                next_state=ClarificationState(pending=False),
            )

        # Case 1C: Reply still does not resolve ambiguity -> re-ask clearly within same state
        next_turns = clarification_state.clarification_turns + 1
        option_names = [
            CANONICAL_PRODUCT_NAMES[d] for d in cand_domains if d in CANONICAL_PRODUCT_NAMES
        ]
        options_str = " or ".join(option_names) if option_names else "UpToSkills Student Application or InternOps Portal"
        reask_reason = (
            f'Still need clarification for your earlier question ("{orig_q}"). '
            f"Please choose one of: {options_str}."
        )
        reask_q = f"Could you confirm whether you mean {options_str}?"
        reasked = base_analysis.model_copy(
            update={
                "is_in_domain": True,
                "domain": None,
                "needs_clarification": True,
                "clarification_reason": reask_reason,
                "clarification_questions": [reask_q],
                "candidate_domains": cand_domains,
                "candidate_record_ids": cand_rids,
            }
        )
        return _finalize(
            reasked,
            effective_q=raw_query,
            resolved_from_ctx=True,
            next_state=ClarificationState(
                pending=True,
                reason=reask_reason,
                candidate_domains=cand_domains,
                candidate_record_ids=cand_rids,
                original_query=orig_q,
                clarification_turns=next_turns,
            ),
        )

    # -------------------------------------------------------------------------
    # Path 2: Follow-up / Anaphora / Domain-Switch Resolution (Bounded 6 Turns)
    # -------------------------------------------------------------------------
    has_anaphora = bool(_ANAPHORA_RE.search(raw_query))
    has_singular_pronoun = bool(_SINGULAR_PRONOUN_RE.search(raw_query))
    has_switch_prefix = bool(_COMPARATIVE_SWITCH_RE.search(raw_query))
    has_elliptical = bool(_SHORT_ELLIPTICAL_CUED_RE.match(raw_query))
    has_discourse_prefix = bool(_FOLLOWUP_DISCOURSE_PREFIX_RE.match(raw_query)) and len(raw_query.split()) <= 8

    is_candidate_followup = (
        has_anaphora
        or has_switch_prefix
        or has_elliptical
        or (has_discourse_prefix and (base_analysis.domain is None or base_analysis.needs_clarification))
        or (
            not base_analysis.is_in_domain
            and has_anaphora
        )
    )

    if is_candidate_followup:
        prior_topic, prior_domain, prior_module, prior_rids, multi_entity_conflict = _extract_recent_topic(
            bounded_history, analyze_fn, catalog
        )

        # Missing antecedent for pronoun / follow-up
        if prior_topic is None and (has_anaphora or has_elliptical or has_switch_prefix):
            if base_analysis.domain is not None and not base_analysis.needs_clarification:
                # Query already self-identifies a complete target (e.g., "What about InternOps Tasks?")
                return _finalize(
                    base_analysis,
                    effective_q=raw_query,
                    resolved_from_ctx=False,
                    next_state=ClarificationState(pending=False),
                )
            reason = (
                "Your question refers to something mentioned earlier, but there is no prior topic "
                "in the recent conversation context to resolve it against."
            )
            clar_q = "Could you clarify which UpToSkills feature, module, or reward you are referring to?"
            missing_res = base_analysis.model_copy(
                update={
                    "is_in_domain": True,
                    "domain": None,
                    "needs_clarification": True,
                    "clarification_reason": reason,
                    "clarification_questions": [clar_q],
                    "candidate_domains": list(base_analysis.candidate_domains),
                    "candidate_record_ids": list(base_analysis.candidate_record_ids),
                }
            )
            return _finalize(
                missing_res,
                effective_q=raw_query,
                resolved_from_ctx=False,
                next_state=ClarificationState(
                    pending=True,
                    reason=reason,
                    candidate_domains=list(base_analysis.candidate_domains),
                    candidate_record_ids=list(base_analysis.candidate_record_ids),
                    original_query=raw_query,
                    clarification_turns=1,
                ),
            )

        # Singular pronoun pointing at a conflicting multi-entity turn without disambiguation
        if (
            prior_topic is not None
            and multi_entity_conflict
            and has_singular_pronoun
            and _extract_product_override(raw_query) is None
            and base_analysis.module is None
        ):
            scoped_rids = (
                _filter_public_record_ids(prior_rids) if assistant_scope == "public" else list(prior_rids)
            )
            derived_doms: List[ProductDomain] = []
            for rid in _dedupe_preserve(scoped_rids):
                dom_val = catalog.records_by_id.get(rid, {}).get("domain")
                if dom_val in ("student_app", "internops") and dom_val not in derived_doms:
                    derived_doms.append(dom_val)  # type: ignore[arg-type]
            if prior_domain in ("student_app", "internops") and prior_domain not in derived_doms:
                if assistant_scope != "public" or prior_domain == "student_app":
                    derived_doms.append(prior_domain)
            cand_doms = derived_doms or (["student_app"] if assistant_scope == "public" else ["student_app", "internops"])

            reason = (
                f'Your prior turn ("{prior_topic}") mentioned multiple UpToSkills items or products, '
                "so it is unclear which one your follow-up refers to."
            )
            clar_q = "Which product or feature from your previous message are you asking about?"
            ambig_res = base_analysis.model_copy(
                update={
                    "is_in_domain": True,
                    "domain": None,
                    "needs_clarification": True,
                    "clarification_reason": reason,
                    "clarification_questions": [clar_q],
                    "candidate_domains": cand_doms,
                    "candidate_record_ids": _dedupe_preserve(scoped_rids),
                }
            )
            return _finalize(
                ambig_res,
                effective_q=raw_query,
                resolved_from_ctx=True,
                next_state=ClarificationState(
                    pending=True,
                    reason=reason,
                    candidate_domains=cand_doms,
                    candidate_record_ids=_dedupe_preserve(scoped_rids),
                    original_query=raw_query,
                    clarification_turns=1,
                ),
            )

        # Combine resolved context from bounded history cleanly
        if prior_topic is not None:
            override_domain = _extract_product_override(raw_query)
            if assistant_scope == "public" and (
                override_domain == "internops"
                or (prior_domain == "internops" and override_domain is None and not _filter_public_record_ids(prior_rids))
            ):
                return _build_public_internops_blocked(raw_query)

            if override_domain is not None and has_switch_prefix:
                topic_core = prior_module or prior_topic
                effective_q = f"{topic_core} in {CANONICAL_PRODUCT_NAMES[override_domain]}"
            else:
                context_bits: List[str] = [prior_topic]
                effective_domain = override_domain or prior_domain
                if effective_domain is not None and CANONICAL_PRODUCT_NAMES[effective_domain].lower() not in prior_topic.lower():
                    context_bits.append(CANONICAL_PRODUCT_NAMES[effective_domain])
                effective_q = f"{raw_query} (context: {' | '.join(context_bits)})"

            resolved_analysis = analyze_fn(effective_q)
            target_domain = override_domain or resolved_analysis.domain or prior_domain

            if assistant_scope == "public" and target_domain == "internops":
                allowed_ops = _filter_public_record_ids(resolved_analysis.candidate_record_ids)
                if not any(catalog.records_by_id.get(rid, {}).get("domain") == "internops" for rid in allowed_ops):
                    return _build_public_internops_blocked(raw_query)

            if target_domain is not None and resolved_analysis.domain is None and not resolved_analysis.needs_clarification:
                resolved_analysis = resolved_analysis.model_copy(
                    update={
                        "domain": target_domain,
                        "product_name": CANONICAL_PRODUCT_NAMES[target_domain],
                        "candidate_domains": [target_domain],
                    }
                )

            if resolved_analysis.needs_clarification:
                next_state = ClarificationState(
                    pending=True,
                    reason=resolved_analysis.clarification_reason,
                    candidate_domains=list(resolved_analysis.candidate_domains),
                    candidate_record_ids=list(resolved_analysis.candidate_record_ids),
                    original_query=effective_q,
                    clarification_turns=1,
                )
            else:
                next_state = ClarificationState(pending=False)

            return _finalize(
                resolved_analysis,
                effective_q=effective_q,
                resolved_from_ctx=True,
                next_state=next_state,
            )

    # -------------------------------------------------------------------------
    # Path 3: Standalone Turn (or Unresolved Clarification Trigger)
    # -------------------------------------------------------------------------
    if base_analysis.needs_clarification:
        next_state = ClarificationState(
            pending=True,
            reason=base_analysis.clarification_reason,
            candidate_domains=list(base_analysis.candidate_domains),
            candidate_record_ids=list(base_analysis.candidate_record_ids),
            original_query=raw_query,
            clarification_turns=1,
        )
    else:
        next_state = ClarificationState(pending=False)

    return _finalize(
        base_analysis,
        effective_q=raw_query,
        resolved_from_ctx=False,
        next_state=next_state,
    )
