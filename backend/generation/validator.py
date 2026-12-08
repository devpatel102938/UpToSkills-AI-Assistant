"""
Phase 10 Citation & Response Validator (`backend/generation/validator.py`).

Validates raw model output strictly against the Phase 9 `ContextBundle`:
- Confirms every returned citation matches an entry in `ContextBundle.citation_map`.
- Preserves original source metadata without fabricating missing fields.
- Rejects/strips fabricated citation IDs (`C99`, `FAKE-DOC`, etc.) from output & answer text.
- Redacts accidental credential echoes cleanly.
- Enforces honest `route_only`, `interactions_pending`, and contradictory-evidence policies.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlsplit

from backend.llm.exceptions import sanitize_error_text
from backend.retrieval.auth import is_private_internops_evidence
from backend.retrieval.phase9_models import CitationReference, ContextBundle, ContextEvidence
from backend.retrieval.web_sources import LiveWebSecurityError, validate_official_url
from backend.generation.models import ValidatedCitation

_INLINE_BRACKET_GROUP_RE = re.compile(r"\[([^\[\]\r\n]{1,160})\]")
_CIT_TOKEN_RE = re.compile(r"^C\d+$", re.IGNORECASE)
_KNOWN_SOURCE_PREFIXES = ("EVID-", "UPT-", "INTERNOPS-", "doc_", "DOC-", "DOC_", "KB-", "REF-", "SOURCE-")
_SOURCE_PREFIX_RE = re.compile(
    r"^(?:(?:(?:UPT|INTERNOPS|EVID|KB|REF|SOURCE)-[A-Z0-9_-]+|doc_[A-Za-z0-9_-]+|\[?C\d+\]?)(?:\s*,\s*(?:(?:UPT|INTERNOPS|EVID|KB|REF|SOURCE)-[A-Z0-9_-]+|doc_[A-Za-z0-9_-]+|\[?C\d+\]?))*)\s*:\s*",
    re.IGNORECASE,
)
_CONFIDENCE_DISCLAIMER = "heuristic assessment; not a calibrated probability"

_LEADING_ABSTENTION_RE = re.compile(
    r"^\s*(?:(?:sorry|apologies)[,!]?\s+)?"
    r"(?:"
    r"(?:i\s+|we\s+)?(?:cannot|can't|couldn't|could\s+not|am\s+unable\s+to|are\s+unable\s+to|unable\s+to)\s+"
    r"(?:confirm|verify|determine|find|answer|provide|state|locate|identify|tell)"
    r"|(?:there\s+is\s+)?(?:insufficient|no\s+verified|not\s+enough|no\s+confirmed)\s+"
    r"(?:verified\s+)?(?:evidence|information|documentation|details|data|context)"
    r"|(?:the\s+)?(?:retrieved|available|provided)\s+"
    r"(?:sources|documentation|documents|evidence|context|knowledge\s+base)\s+"
    r"(?:do|does)\s+not\s+(?:contain|mention|specify|document|include|provide|state|cover|verify)"
    r"|(?:this|that|the\s+requested)\s+"
    r"(?:information|detail|fee|penalty|rate|amount|workflow|policy|topic|question)\s+"
    r"(?:is\s+not\s+(?:documented|mentioned|specified|verified|available|present|covered)|cannot\s+be\s+(?:confirmed|verified))"
    r")\b",
    re.IGNORECASE,
)
_INSUFFICIENCY_PHRASE_RE = re.compile(
    r"\b(?:"
    r"insufficient\s+(?:verified\s+)?(?:evidence|information|context|documentation)"
    r"|requested\s+(?:details|information)\s+(?:are|is)\s+not\s+(?:present|documented|available|verified)"
    r"|(?:not|never)\s+(?:documented|mentioned|specified|verified|present|exposed)\s+in\s+(?:the\s+)?(?:retrieved|available)\s+(?:documentation|sources|context|knowledge\s+base)"
    r"|(?:cannot|can't|could\s+not|couldn't|unable\s+to)\s+(?:confirm|verify|determine)\s+(?:this|whether|what|how|the)\b"
    r")",
    re.IGNORECASE,
)


def is_abstention_refusal_text(text: str) -> bool:
    """
    Returns True when an un-cited generated response explicitly declines to answer
    or states that retrieved evidence is insufficient to verify the question.
    """
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return False
    if _LEADING_ABSTENTION_RE.search(cleaned):
        return True
    first_sentence = re.split(r"(?<=[.!?])\s+", cleaned, maxsplit=1)[0]
    if _LEADING_ABSTENTION_RE.search(first_sentence):
        return True
    # Short overall answers whose main claim states insufficiency count as refusals cleanly
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    return len(sentences) <= 2 and bool(_INSUFFICIENCY_PHRASE_RE.search(cleaned))


def _source_id_for_ref(ref: CitationReference) -> str:
    return ref.record_id or ref.document_id or ref.chunk_id


def _split_citation_group(raw_group: str) -> List[str]:
    """Splits a bracketed or serialized citation string like `C1, C2` cleanly into individual IDs."""
    parts: List[str] = []
    for piece in re.split(r"\s*[,;]\s*", (raw_group or "").strip()):
        cleaned = piece.strip().strip("[]").strip()
        if cleaned:
            parts.append(cleaned)
    return parts


def _looks_like_citation_token(token: str) -> bool:
    """Returns True when `token` matches canonical or model-hallucinated citation ID patterns."""
    if not token:
        return False
    return _CIT_TOKEN_RE.match(token) is not None or token.startswith(_KNOWN_SOURCE_PREFIXES)


def normalize_limitation_key(text: str, *, strip_source_prefix: bool = True) -> str:
    """Normalizes a limitation message for case-, whitespace-, punctuation-, and prefix-insensitive deduplication."""
    cleaned = str(text or "").strip()
    if strip_source_prefix:
        cleaned = _SOURCE_PREFIX_RE.sub("", cleaned, count=1)
    cleaned = re.sub(r"[`'\"*_]+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().rstrip(".,;:!?")
    return cleaned.lower()


def deduplicate_limitations(messages: Sequence[str]) -> List[str]:
    """Deduplicates limitation strings in order while preserving the richer provenance-bearing phrasing."""
    out: List[str] = []
    key_to_index: Dict[str, int] = {}
    for msg in messages:
        clean = re.sub(r"\s+", " ", str(msg or "").strip())
        if not clean:
            continue
        key = normalize_limitation_key(clean, strip_source_prefix=True)
        if not key:
            continue
        existing_idx = key_to_index.get(key)
        if existing_idx is None:
            key_to_index[key] = len(out)
            out.append(clean)
        else:
            # Prefer a version with explicit source prefix or slightly richer detail
            existing = out[existing_idx]
            existing_has_prefix = bool(_SOURCE_PREFIX_RE.match(existing))
            new_has_prefix = bool(_SOURCE_PREFIX_RE.match(clean))
            if (new_has_prefix and not existing_has_prefix) or (
                new_has_prefix == existing_has_prefix and len(clean) > len(existing)
            ):
                out[existing_idx] = clean
    return out


def _has_trusted_citation_provenance(
    ref: CitationReference,
    *,
    allow_private_internops: bool = True,
    ctx_evidence: Optional[ContextEvidence] = None,
) -> bool:
    """
    Fail-closed gate ensuring unverified URLs, mismatched hostnames, dangerous schemes,
    invalid_provenance, or unauthorized private InternOps entries can never be promoted into `ValidatedCitation`.
    Relative platform routes remain allowed for authorized or public KB records.
    """
    if ref.validation_status in ("invalid_provenance", "unauthorized_internops"):
        return False
    raw_url = ref.source_url
    effective_url = raw_url if raw_url is not None else (
        ctx_evidence.source_url if ctx_evidence is not None else None
    )
    if not allow_private_internops and ref.source_type == "platform_knowledge_base":
        ctx_meta = ctx_evidence.metadata if ctx_evidence is not None else None
        product_key = (
            getattr(ctx_evidence, "product_key", None)
            or (ctx_meta.get("product_key") if ctx_meta else None)
        )
        if is_private_internops_evidence(
            record_id=ref.record_id,
            product_key=product_key,
            source_url=effective_url,
            metadata=ctx_meta,
        ):
            return False
    if raw_url is not None:
        cleaned = str(raw_url).strip()
        if cleaned:
            lowered = cleaned.lower()
            if lowered.startswith(("javascript:", "data:", "vbscript:", "file:")):
                return False
            parsed = urlsplit(cleaned)
            if parsed.scheme and parsed.scheme.lower() not in ("http", "https"):
                return False
    if ref.source_type == "official_website":
        if not raw_url or not str(raw_url).strip():
            return False
        try:
            validated = validate_official_url(str(raw_url))
        except LiveWebSecurityError:
            return False
        if ref.hostname and ref.hostname.strip().lower().rstrip(".") != validated.hostname:
            return False
    return True


def _build_validated_citation(
    ref: CitationReference,
    ctx_evidence: Optional[ContextEvidence],
) -> ValidatedCitation:
    section = ""
    if ctx_evidence is not None and ctx_evidence.metadata:
        section = str(ctx_evidence.metadata.get("section") or "")
    return ValidatedCitation(
        citation_id=ref.citation_id,
        evidence_id=ref.evidence_id,
        source_type=ref.source_type,
        collection=ref.collection,
        source_id=_source_id_for_ref(ref),
        document_id=ref.document_id,
        chunk_id=ref.chunk_id,
        record_id=ref.record_id,
        title=ref.title,
        filename=ref.filename,
        page_number=ref.page_number,
        section=section,
        source_url=ref.source_url if ref.source_url is not None else (
            ctx_evidence.source_url if ctx_evidence is not None else None
        ),
        verification_level=ref.verification_level,
        route_only=ref.route_only,
        interactions_pending=ref.interactions_pending,
        limitations=list(ref.limitations),
        hostname=ref.hostname if ref.hostname is not None else (
            ctx_evidence.hostname if ctx_evidence is not None else None
        ),
        published_at=ref.published_at if ref.published_at is not None else (
            ctx_evidence.published_at if ctx_evidence is not None else None
        ),
        retrieved_at=ref.retrieved_at if ref.retrieved_at is not None else (
            ctx_evidence.retrieved_at if ctx_evidence is not None else None
        ),
        cache_hit=ref.cache_hit if ref.cache_hit is not None else (
            ctx_evidence.cache_hit if ctx_evidence is not None else None
        ),
        freshness_status=ref.freshness_status if ref.freshness_status is not None else (
            ctx_evidence.freshness_status if ctx_evidence is not None else None
        ),
        freshness_score=ref.freshness_score if ref.freshness_score is not None else (
            ctx_evidence.freshness_score if ctx_evidence is not None else None
        ),
        authority_tier=ref.authority_tier if ref.authority_tier is not None else (
            ctx_evidence.authority_tier if ctx_evidence is not None else None
        ),
        validation_status=ref.validation_status if ref.validation_status is not None else (
            ctx_evidence.validation_status if ctx_evidence is not None else None
        ),
        supporting_sources=list(
            ref.supporting_sources
            or (ctx_evidence.supporting_sources if ctx_evidence is not None else ())
        ),
        supporting_evidence_refs=list(
            ref.supporting_evidence_refs
            or (ctx_evidence.supporting_evidence_refs if ctx_evidence is not None else ())
        ),
    )


class ResponseValidator:
    """Validates model-generated answers and citations strictly against Phase 9 provenance."""

    def validate_and_ground(
        self,
        *,
        raw_payload: Dict[str, Any],
        raw_text: str,
        context_bundle: ContextBundle,
        included_citation_ids: Optional[Sequence[str]] = None,
        extra_secrets: Sequence[str] = (),
        allow_private_internops: bool = True,
    ) -> Tuple[
        str,
        List[ValidatedCitation],
        List[str],
        List[str],
        List[str],
    ]:
        """
        Validates structured JSON generation output against `context_bundle`.

        Returns:
            (clean_answer, validated_citations, rejected_citation_ids, limitations, validation_warnings)
        """
        warnings: List[str] = []
        ref_by_cit_id: Dict[str, CitationReference] = {
            c.citation_id: c for c in context_bundle.citation_map
        }
        evidence_by_cit_id: Dict[str, ContextEvidence] = {
            e.citation_id: e for e in context_bundle.selected_evidence
        }
        # Allow lookup only when prompt included that citation and its URL/provenance is verified
        candidate_cit_ids = (
            set(included_citation_ids) & set(ref_by_cit_id.keys())
            if included_citation_ids is not None
            else set(ref_by_cit_id.keys())
        )
        allowed_cit_ids = {
            cid
            for cid in candidate_cit_ids
            if _has_trusted_citation_provenance(
                ref_by_cit_id[cid],
                allow_private_internops=allow_private_internops,
                ctx_evidence=evidence_by_cit_id.get(cid),
            )
        }
        cit_id_by_source_key: Dict[str, str] = {}
        for cid in allowed_cit_ids:
            ref = ref_by_cit_id[cid]
            cit_id_by_source_key[cid] = cid
            cit_id_by_source_key[ref.evidence_id] = cid
            if ref.record_id:
                cit_id_by_source_key.setdefault(ref.record_id, cid)
            if ref.document_id:
                cit_id_by_source_key.setdefault(ref.document_id, cid)

        if not isinstance(raw_payload, dict):
            raise ValueError("Generated output payload must be a JSON object.")
        raw_answer = raw_payload.get("answer")
        if not isinstance(raw_answer, str) or not raw_answer.strip():
            raise ValueError("Generated JSON object is missing a non-empty string 'answer' field.")
        answer_text = sanitize_error_text(raw_answer.strip(), extra_secrets)

        # Gather model-declared cited IDs (supporting string, list[str], and comma/semicolon-grouped formats)
        raw_cited = raw_payload.get("cited_ids")
        declared_ids: List[str] = []
        if raw_cited is None:
            pass
        elif isinstance(raw_cited, str):
            declared_ids.extend(_split_citation_group(raw_cited))
        elif isinstance(raw_cited, list):
            for entry in raw_cited:
                if not isinstance(entry, str):
                    raise ValueError(
                        f"Generated JSON field 'cited_ids' elements must be strings, got {type(entry).__name__}."
                    )
                if entry.strip():
                    declared_ids.extend(_split_citation_group(entry))
        else:
            raise ValueError(
                f"Generated JSON field 'cited_ids' must be a list of strings, got {type(raw_cited).__name__}."
            )

        validated_cit_ids: List[str] = []
        seen_valid: Set[str] = set()
        rejected_ids: List[str] = []
        seen_rejected: Set[str] = set()

        def _register_candidate(tok: str, *, from_inline: bool) -> Optional[str]:
            mapped = cit_id_by_source_key.get(tok)
            if mapped and mapped in allowed_cit_ids:
                if mapped not in seen_valid:
                    seen_valid.add(mapped)
                    validated_cit_ids.append(mapped)
                return tok if from_inline else mapped
            if (not from_inline or _looks_like_citation_token(tok)) and tok not in seen_rejected:
                seen_rejected.add(tok)
                rejected_ids.append(tok)
            return None

        for tok in declared_ids:
            _register_candidate(tok, from_inline=False)

        def _rewrite_inline_bracket(match: "re.Match[str]") -> str:
            inner = match.group(1)
            parts = _split_citation_group(inner)
            if not parts:
                return match.group(0)
            is_citation_bracket = any(
                (p in cit_id_by_source_key) or _looks_like_citation_token(p)
                for p in parts
            )
            if not is_citation_bracket:
                return match.group(0)

            kept_tokens: List[str] = []
            for tok in parts:
                mapped = cit_id_by_source_key.get(tok)
                if mapped and mapped in allowed_cit_ids:
                    if mapped not in seen_valid:
                        seen_valid.add(mapped)
                        validated_cit_ids.append(mapped)
                    kept_tokens.append(tok)
                else:
                    if tok not in seen_rejected:
                        seen_rejected.add(tok)
                        rejected_ids.append(tok)

            if not kept_tokens:
                return ""
            # Preserve clean formatting when all parts stayed valid vs partially filtered
            if len(kept_tokens) == len(parts):
                return match.group(0)
            return f"[{', '.join(kept_tokens)}]"

        answer_text = _INLINE_BRACKET_GROUP_RE.sub(_rewrite_inline_bracket, answer_text)

        # Normalize spacing left behind when invalid inline markers are stripped cleanly
        if rejected_ids:
            answer_text = re.sub(r"[ \t]{2,}", " ", answer_text)
            answer_text = re.sub(r"\s+([.,;:!?])", r"\1", answer_text).strip()
            warnings.append(
                f"Rejected unverified or fabricated citation reference(s): {', '.join(rejected_ids)}."
            )

        # Empty / insufficient context policy: never attach citations or accept factual invention
        if context_bundle.evidence_count == 0 or context_bundle.insufficient_evidence:
            validated_cit_ids.clear()
            return (
                "The available verified evidence is insufficient to confirm an answer to this question.",
                [],
                rejected_ids,
                ["Insufficient verified context available in retrieved sources."],
                warnings,
            )

        abstention_refusal = (not validated_cit_ids) and is_abstention_refusal_text(answer_text)

        # If valid evidence exists & model omitted explicit IDs while answering substantively,
        # attribute strictly to included context — never attach sources to an abstention/refusal.
        if not validated_cit_ids and allowed_cit_ids and not abstention_refusal:
            for cid in context_bundle.citation_map:
                if cid.citation_id in allowed_cit_ids:
                    validated_cit_ids.append(cid.citation_id)
                    break

        validated_citations = [
            _build_validated_citation(ref_by_cit_id[cid], evidence_by_cit_id.get(cid))
            for cid in validated_cit_ids
        ]

        # Collect authoritative Phase 9 provenance limitations first, merging duplicate text across sources
        raw_limitations: List[str] = []
        grouped_sources: Dict[str, List[str]] = {}
        grouped_body: Dict[str, str] = {}
        for cit in validated_citations:
            for lim in cit.limitations:
                clean_lim = sanitize_error_text(lim.strip(), extra_secrets)
                if not clean_lim:
                    continue
                body_key = normalize_limitation_key(clean_lim, strip_source_prefix=True)
                if not body_key:
                    continue
                grouped_body.setdefault(body_key, _SOURCE_PREFIX_RE.sub("", clean_lim, count=1).strip())
                src_list = grouped_sources.setdefault(body_key, [])
                if cit.source_id not in src_list:
                    src_list.append(cit.source_id)

        for body_key, src_ids in grouped_sources.items():
            body_text = grouped_body[body_key]
            prefix = ", ".join(src_ids)
            raw_limitations.append(f"{prefix}: {body_text}" if prefix else body_text)

        for raw_list_key in ("limitations", "unverified_aspects"):
            raw_vals = raw_payload.get(raw_list_key)
            if raw_vals is None:
                continue
            if not isinstance(raw_vals, list):
                raise ValueError(
                    f"Generated JSON field '{raw_list_key}' must be a list of strings, got {type(raw_vals).__name__}."
                )
            for val in raw_vals:
                if not isinstance(val, str):
                    raise ValueError(
                        f"Generated JSON field '{raw_list_key}' elements must be strings, got {type(val).__name__}."
                    )
                clean_val = sanitize_error_text(val.strip(), extra_secrets)
                if clean_val:
                    raw_limitations.append(clean_val)

        route_only_cites = [c for c in validated_citations if c.route_only]
        pending_cites = [c for c in validated_citations if c.interactions_pending]

        if route_only_cites:
            ids = ", ".join(dict.fromkeys(c.source_id for c in route_only_cites))
            raw_limitations.append(
                f"Route-only documentation boundary ({ids}): route/page existence is verified, "
                "but full page body or controls not captured in curated docs remain unverified."
            )
        if pending_cites:
            ids = ", ".join(dict.fromkeys(c.source_id for c in pending_cites))
            raw_limitations.append(
                f"Interactive controls/actions pending verification for {ids}."
            )
        if rejected_ids:
            raw_limitations.append(f"Filtered ungrounded citation ID(s): {', '.join(rejected_ids)}.")

        if context_bundle.budget_truncated and not abstention_refusal:
            raw_limitations.append(
                "Context was bounded to fit configured token budget limits."
            )

        if abstention_refusal and not raw_limitations:
            raw_limitations.append(
                "Retrieved sources did not verify an answer to this question."
            )

        # Contradiction enforcement: ensure answer communicates conflict rather than picking one silently
        if context_bundle.contradiction_indicators and not abstention_refusal:
            conflict_reasons = "; ".join(ind.reason for ind in context_bundle.contradiction_indicators)
            raw_limitations.append(f"Conflicting evidence detected across retrieved sources: {conflict_reasons}")
            lower_ans = answer_text.lower()
            if not any(
                kw in lower_ans for kw in ("conflict", "contradict", "disagree", "differ", "vs", "however")
            ):
                answer_text = (
                    f"{answer_text}\n\nNote on conflicting sources: {conflict_reasons}"
                ).strip()

        limitations = deduplicate_limitations(raw_limitations)
        return answer_text, validated_citations, rejected_ids, limitations, warnings
