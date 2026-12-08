"""
Pure presentation/formatting utilities mapping `AssistantResponse` DTOs into
UI-friendly labels, badges, citation tables, and sanitized diagnostics.

Contains ZERO `backend.*` imports so UI rendering stays cleanly decoupled.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from prototype.assistant_qa.assistant_client import AssistantCitation, AssistantResponse

_AUTH_ERROR_CODES = {
    "MISSING_AUTH_CONTEXT",
    "UNAUTHORIZED_DOCUMENT",
    "UNAUTHORIZED_INTERNOPS",
    "AUTH_REQUIRED",
}
_INLINE_BRACKET_GROUP_RE = re.compile(r"\[([^\[\]\r\n]{1,160})\]")
_CIT_TOKEN_RE = re.compile(r"^C\d+$", re.IGNORECASE)
_KNOWN_SOURCE_PREFIXES = ("EVID-", "UPT-", "INTERNOPS-", "doc_", "DOC-", "DOC_", "KB-", "REF-", "SOURCE-")
_STALE_BELOW_SENTENCE = (
    "Verified retrieved source references remain preserved below without generating an unverified answer."
)
_MAX_RESOURCE_TITLES = 2
_UNSAFE_URL_CHARS_RE = re.compile(r"[\s<>\"'`\(\)\[\]\x00-\x1f\x7f]")


def _split_inline_citation_tokens(raw_group: str) -> List[str]:
    return [
        piece.strip().strip("[]").strip()
        for piece in re.split(r"\s*[,;]\s*", (raw_group or "").strip())
        if piece.strip().strip("[]").strip()
    ]


def _is_internal_citation_token(token: str) -> bool:
    return bool(token) and (
        _CIT_TOKEN_RE.match(token) is not None or token.startswith(_KNOWN_SOURCE_PREFIXES)
    )


def format_display_answer(response: AssistantResponse) -> str:
    """
    Returns clean user-facing answer prose with internal inline citation tokens
    (e.g. `[C1]`, `[C1, C2]`, `[UPT-...]`) stripped strictly at UI display time.
    """
    text = (response.answer or "").strip()

    def _strip_citation_group(match: "re.Match[str]") -> str:
        parts = _split_inline_citation_tokens(match.group(1))
        if not parts or not any(_is_internal_citation_token(p) for p in parts):
            return match.group(0)
        kept = [p for p in parts if not _is_internal_citation_token(p)]
        return f"[{', '.join(kept)}]" if kept else ""

    cleaned = _INLINE_BRACKET_GROUP_RE.sub(_strip_citation_group, text)
    if response.response_status == "generation_failed" and _STALE_BELOW_SENTENCE in cleaned:
        cleaned = cleaned.replace(_STALE_BELOW_SENTENCE, "").strip()
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if not cleaned and response.response_status == "generation_failed":
        return "Answer generation is currently unavailable. Please try again in a moment."
    return cleaned


def _normalize_resource_title(raw_title: str) -> str:
    return re.sub(r"\s+", " ", (raw_title or "").strip())


def _sanitize_resource_url(raw_url: Optional[str]) -> Optional[str]:
    """Allows only safe absolute http(s) URLs without whitespace or markdown link delimiters."""
    if not isinstance(raw_url, str):
        return None
    candidate = raw_url.strip()
    if not candidate or _UNSAFE_URL_CHARS_RE.search(candidate):
        return None
    try:
        parsed = urlsplit(candidate)
    except ValueError:
        return None
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return None
    return candidate


def _is_internops_citation(item: AssistantCitation, safe_url: Optional[str]) -> bool:
    sid = (item.source_id or "").upper()
    if sid.startswith("INTERNOPS-"):
        return True
    if safe_url:
        host = urlsplit(safe_url).netloc.lower()
        if "internops." in host:
            return True
    return False


def _format_resource_entry(title: str, safe_url: Optional[str]) -> str:
    if safe_url:
        escaped_title = title.replace("[", "\\[").replace("]", "\\]")
        return f"[{escaped_title}]({safe_url})"
    return title


def format_resource_line(response: AssistantResponse, *, max_titles: int = _MAX_RESOURCE_TITLES) -> str:
    """
    Builds `Resource: [Actual Document Title](VERIFIED_SOURCE_URL) — UpToSkills`
    (or `— InternOps` for InternOps resources), up to 2 relevant verified citations
    actually used to generate the answer. Falls back to plain title text when
    `source_url` is absent or unsafe, and returns `""` on auth denials or
    citation-less refusals (`insufficient_evidence`).
    """
    error_codes = {err.code for err in response.errors}
    if error_codes & _AUTH_ERROR_CODES:
        return ""
    if not response.grounded or response.response_status in {
        "insufficient_evidence",
        "out_of_domain",
        "generation_failed",
        "clarification_required",
    }:
        return ""

    entries: List[str] = []
    plain_titles: List[str] = []
    internops_flags: List[bool] = []
    seen_titles: set[str] = set()
    limit = max(1, int(max_titles))

    for item in response.citations:
        title = _normalize_resource_title(item.title)
        if not title or title in seen_titles:
            continue
        seen_titles.add(title)
        safe_url = _sanitize_resource_url(item.source_url)
        entries.append(_format_resource_entry(title, safe_url))
        plain_titles.append(title)
        internops_flags.append(_is_internops_citation(item, safe_url))
        if len(entries) >= limit:
            break

    if not entries:
        return ""

    suffix = "InternOps" if all(internops_flags) else "UpToSkills"
    joined = ", ".join(entries)
    if len(entries) == 1 and entries[0] == plain_titles[0]:
        lowered = plain_titles[0].lower()
        if (
            lowered.endswith("— uptoskills")
            or lowered.endswith("- uptoskills")
            or lowered.endswith("— internops")
            or lowered.endswith("- internops")
        ):
            return f"Resource: {joined}"
    return f"Resource: {joined} — {suffix}"


def resolve_display_status(response: AssistantResponse) -> Tuple[str, str]:
    """
    Maps backend `response_status` + errors to a readable `(label, severity)` tuple.
    `severity` is one of: `"success" | "info" | "warning" | "error"`.
    """
    if response.is_mock_mode:
        return "MOCK MODE (Preview Only)", "warning"

    error_codes = {err.code for err in response.errors}
    if error_codes & _AUTH_ERROR_CODES:
        return "Authentication denied", "error"

    mapping: Dict[str, Tuple[str, str]] = {
        "answered": ("Answered", "success"),
        "answered_with_limitations": ("Answered with limitations", "info"),
        "contradictory_evidence": ("Contradictory evidence", "warning"),
        "clarification_required": ("Needs clarification", "warning"),
        "insufficient_evidence": ("Insufficient evidence", "warning"),
        "out_of_domain": ("Out of domain", "warning"),
        "generation_failed": ("Generation failed", "error"),
    }
    return mapping.get(response.response_status, (response.response_status, "info"))


def format_citation_fields(citation: AssistantCitation) -> Dict[str, Any]:
    """
    Builds ordered key/value citation metadata dictionary preserving ONLY real fields
    returned by the backend (never fabricating missing URLs, pages, or titles).
    """
    fields: Dict[str, Any] = {
        "Citation ID": citation.citation_id,
        "Source ID": citation.source_id,
        "Source Type": citation.source_type,
    }
    if citation.title:
        fields["Source Title"] = citation.title
    if citation.filename:
        fields["Document Filename"] = citation.filename
    if citation.collection:
        fields["Collection"] = citation.collection
    if citation.section:
        fields["Section"] = citation.section
    if citation.page_number is not None:
        fields["Page Number"] = citation.page_number
    if citation.verification_level:
        fields["Verification Level"] = citation.verification_level
    if citation.source_url is not None:
        fields["Source URL"] = citation.source_url
    fields["Route Only"] = citation.route_only
    fields["Interactions Pending"] = citation.interactions_pending
    if citation.limitations:
        deduped_lims = list(dict.fromkeys(l.strip() for l in citation.limitations if isinstance(l, str) and l.strip()))
        if deduped_lims:
            fields["Limitations"] = "; ".join(deduped_lims)
    return fields


def format_retrieved_source_fields(source: AssistantCitation) -> Dict[str, Any]:
    """
    Builds ordered metadata for a retrieved-before-failure (or non-cited) source,
    explicitly marking it as retrieved evidence rather than a verified answer citation.
    """
    fields = format_citation_fields(source)
    fields["Provenance Role"] = "Retrieved Evidence (Not a Verified Answer Citation)"
    if source.relevance_label:
        fields["Relevance Label"] = source.relevance_label
    if source.relevance_score is not None:
        fields["Relevance Score"] = source.relevance_score
    return fields


def format_evidence_summary(response: AssistantResponse) -> Dict[str, Any]:
    """Extracts structured evidence assessment metrics for collapsible UI display."""
    ev = response.evidence
    return {
        "Groundedness": ev.groundedness_status,
        "Evidence Count": ev.evidence_count,
        "Retrieved Sources Count": len(response.retrieved_sources),
        "Verified Citations Count": len(response.citations),
        "Source Distribution": ev.source_distribution,
        "Quality Summary": ev.quality_summary,
        "Contradictions Detected": ev.contradiction_present,
        "Route-Only Records Present": ev.route_only_present,
        "Interactions Pending Present": ev.interactions_pending_present,
        "Rejected Citation IDs": ev.rejected_citation_ids,
        "Injection Warnings": ev.injection_warnings,
    }


def format_provider_summary(response: AssistantResponse) -> Dict[str, Any]:
    """Formats credential-free routing & latency telemetry for QA inspection."""
    p = response.provider_info
    return {
        "Provider": p.provider or "Not invoked (short-circuit / abstained)",
        "Model": p.model or "Not invoked",
        "Latency (ms)": round(p.latency_ms, 2),
        "Fallback Count": p.fallback_count,
        "Retry Count": p.total_retry_count,
        "Degraded Mode": p.degraded_mode,
        "Error Categories": p.sanitized_error_categories,
        "Mock Adapter": p.is_mock,
    }


def format_error_lines(response: AssistantResponse) -> List[str]:
    """Formats sanitized diagnostic errors safely without leaking secrets."""
    lines: List[str] = []
    for err in response.errors:
        cat = f" ({err.category})" if err.category else ""
        lines.append(f"[{err.code}]{cat}: {err.message}")
    return lines
