"""
KB-First Live Retrieval Decision Engine, Domain/Topic Official Source Router,
and In-Memory Semantic Scoring Coordinator (Stage W1.2b).

Architectural Boundaries & M1 Protection:
- Independent of Phase 7 (`understanding.py`, `classifier.py`), Phase 10 (`orchestrator.py`,
  `prompt_manager.py`), SQLite `metadata.py`, and UI (`app.py`, `assistant_client.py`).
- Curated KB (`uptoskills_kb_v0_4`) remains the primary source; live official website retrieval
  only supplements KB evidence when insufficient, incomplete/route-only, stale, or explicitly
  asking for latest/current information—and obeys `RAG_ENABLE_LIVE_WEB` (`False` by default).
- Reuses `QueryEmbeddingService` (`all-MiniLM-L6-v2`, 384-d) purely in memory for live chunks;
  never writes web content or vectors into ChromaDB or `uptoskills_collection.json`.
"""

from __future__ import annotations

import logging
import math
import re
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import json
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple

from pydantic import BaseModel, Field

from backend import config as _cfg
from backend.query.models import QueryAnalysisResult
from backend.retrieval.auth import AUTH_DENIAL_ERROR_CODES
from backend.retrieval.embeddings import QueryEmbeddingService
from backend.retrieval.live_web import LiveWebsiteRetriever
from backend.retrieval.models import LiveWebChunkEvidence, PlatformChunkEvidence, RetrievalResult
from backend.retrieval.phase9_models import EvaluatedEvidence, EvidenceEvaluationResult
from backend.retrieval.platform_kb import _tokenize_keywords
from backend.retrieval.web_sources import LiveWebSecurityError, WebsiteAllowlistPolicy

logger = logging.getLogger("rag.retrieval.live_web_policy")

LiveWebDecisionReason = Literal[
    "LIVE_RETRIEVAL_NOT_REQUIRED",
    "INSUFFICIENT_KB_EVIDENCE",
    "INCOMPLETE_KB_COVERAGE",
    "FRESHNESS_REQUIRED",
    "STALE_KB_EVIDENCE",
    "OUT_OF_DOMAIN",
    "CLARIFICATION_REQUIRED",
    "PRIVATE_UPLOAD_ONLY",
    "AUTH_REQUIRED",
    "LIVE_WEB_DISABLED",
]

DomainSourceCategory = Literal[
    "student_app",
    "internops",
    "hr_corporate",
    "faculty_college",
    "recruitus",
    "internships",
    "assessments",
    "arena_leagues",
    "events",
    "certificates",
    "support",
    "subscription",
    "refer_earn",
    "ai_resume_builder",
]

# Reuse existing repository relevance cutoffs:
# - PHASE9_MIN_RELEVANCE_SCORE (0.22): minimum partially relevant score
# - RELEVANT cutoff (0.36) in EvidenceEvaluator._score_deterministically
# - PHASE9_HIGH_RELEVANCE_SCORE (0.55): strong single-source answer support
# - KB_STRONG_SIMILARITY (0.40): Phase 8 retrieval-only fallback floor
_RELEVANT_KB_CUTOFF = 0.36

_FRESHNESS_QUERY_RE = re.compile(
    r"\b(?:"
    r"latest|current|currently|right\s+now|today|newest|recent|recently|"
    r"up[-\s]to[-\s]date|updated|active\s+now|still\s+open|still\s+active|"
    r"this\s+(?:week|month|year)|upcoming|live\s+(?:event|events|leaderboard|prize|prizes)"
    r"|2026|2027|2028"
    r")\b",
    re.IGNORECASE,
)

_TIME_SENSITIVE_TOPIC_RE = re.compile(
    r"\b(?:"
    r"event|events|hackathon|hackathons|startupthon|job\s*fair|job\s*fairs|"
    r"monthly\s+winner|weekly\s+reward|leaderboard|pro\s+rewards|early\s+bird|"
    r"pricing|subscription|credits?|deadline|schedule|shorts|announcement|announcements"
    r")\b",
    re.IGNORECASE,
)

_NAV_ONLY_QUERY_RE = re.compile(
    r"^\s*(?:where\s+(?:is|are|can\s+i\s+find|do\s+i\s+find)|open|go\s+to|route\s+for|which\s+menu)\b",
    re.IGNORECASE,
)

_INCOMPLETE_LIMITATION_MARKERS = (
    "entries 1–15",
    "entries 1-15",
    "remaining faq pages pending",
    "page body",
    "not exposed",
    "not captured",
    "pending inspection",
)

# Verified official public URLs grounded directly in uptoskills_collection.json
# (`uptoskills.com` public routes + `internops.uptoskills.com/` public entry only).
# `recruitus.uptoskills.com` stays intentionally excluded/pending in WebsiteAllowlistPolicy.
VERIFIED_DOMAIN_PUBLIC_ROUTES: Dict[str, Tuple[str, ...]] = {
    "arena_leagues": (
        "https://uptoskills.com/arena",
        "https://uptoskills.com/leagues/pro-rewards",
        "https://uptoskills.com/leagues/hall-of-fame",
        "https://uptoskills.com/leagues/all",
    ),
    "events": (
        "https://uptoskills.com/events",
        "https://uptoskills.com/hackathons",
        "https://uptoskills.com/startupthon",
        "https://uptoskills.com/awards",
    ),
    "internships": (
        "https://uptoskills.com/intern-with-uptoskills",
        "https://uptoskills.com/jobflow",
        "https://uptoskills.com/job-fairs",
    ),
    "assessments": (
        "https://uptoskills.com/ai-interview",
        "https://uptoskills.com/help/faqs",
    ),
    "certificates": (
        "https://uptoskills.com/help/category/10",
        "https://uptoskills.com/help/faqs",
        "https://uptoskills.com/leagues/all",
    ),
    "hr_corporate": (
        "https://uptoskills.com/",
        "https://uptoskills.com/partner-with-us",
        "https://uptoskills.com/help/faqs",
    ),
    "faculty_college": (
        "https://uptoskills.com/",
        "https://uptoskills.com/partner-with-us",
        "https://uptoskills.com/help/faqs",
    ),
    # Candidate host tracked separately so policy explicitly logs pending rejection.
    "recruitus": (
        "https://recruitus.uptoskills.com/",
        "https://uptoskills.com/partner-with-us",
    ),
    "internops": (
        "https://internops.uptoskills.com/",
    ),
    "support": (
        "https://uptoskills.com/help/faqs",
        "https://uptoskills.com/help",
        "https://uptoskills.com/support",
    ),
    "subscription": ("https://uptoskills.com/subscription",),
    "refer_earn": ("https://uptoskills.com/refer-and-earn",),
    "ai_resume_builder": ("https://uptoskills.com/ai-resume-builder",),
    "student_app": (
        "https://uptoskills.com/",
        "https://uptoskills.com/help",
    ),
}

_CATEGORY_TOPIC_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("recruitus", re.compile(r"\brecruit\s*us\b", re.IGNORECASE)),
    ("hr_corporate", re.compile(r"\b(?:hr|corporate|corporates|employer|employers|recruiter|recruiters|hire|hiring)\b", re.IGNORECASE)),
    ("faculty_college", re.compile(r"\b(?:faculty|college|colleges|campus|university|placement\s+cell|fdp)\b", re.IGNORECASE)),
    ("arena_leagues", re.compile(r"\b(?:arena|league|leagues|leaderboard|hall\s+of\s+fame|elite\s+pro|aura|xp|monthly\s+winner|weekly\s+reward)\b", re.IGNORECASE)),
    ("events", re.compile(r"\b(?:event|events|hackathon|hackathons|startupthon|excellence\s+awards)\b", re.IGNORECASE)),
    ("assessments", re.compile(r"\b(?:assessment|assessments|ai\s+interview|mock\s+interview|ai\s+practice|credits)\b", re.IGNORECASE)),
    ("internships", re.compile(r"\b(?:internship|internships|jobflow|job\s*fair|job\s*fairs|intern\s+with\s+uptoskills)\b", re.IGNORECASE)),
    ("certificates", re.compile(r"\b(?:certificate|certificates)\b", re.IGNORECASE)),
    ("internops", re.compile(r"\b(?:internops|intern\s+portal)\b", re.IGNORECASE)),
    ("subscription", re.compile(r"\b(?:subscription|pricing|rookie|pro\s+plan|early\s+bird)\b", re.IGNORECASE)),
    ("refer_earn", re.compile(r"\b(?:refer|referral)\b", re.IGNORECASE)),
    ("ai_resume_builder", re.compile(r"\bresume\s+builder\b", re.IGNORECASE)),
    ("support", re.compile(r"\b(?:faq|faqs|help\s+center|support|guide|guides)\b", re.IGNORECASE)),
)


class M1CompatibleRetrievalInput(BaseModel):
    """
    Handoff contract allowing future M1 orchestrators to supply the resolved effective
    query and `QueryAnalysisResult` alongside KB retrieval/evaluation state cleanly.
    """

    effective_query: str
    query_analysis: Optional[QueryAnalysisResult] = None
    retrieval_result: Optional[RetrievalResult] = None
    evaluation_result: Optional[EvidenceEvaluationResult] = None
    query_vector: Optional[List[float]] = None
    explicit_urls: List[str] = Field(default_factory=list)


class SourceRoutingResult(BaseModel):
    """Validated official website URL candidates and policy rejections for a query."""

    matched_categories: List[str] = Field(default_factory=list)
    candidate_urls: List[str] = Field(default_factory=list)
    kb_preferred_urls: List[str] = Field(default_factory=list)
    rejected_urls: Dict[str, str] = Field(default_factory=dict)


class LiveWebDecision(BaseModel):
    """Deterministic explanation of whether live official website retrieval should run."""

    should_fetch: bool
    reason: LiveWebDecisionReason
    secondary_reasons: List[LiveWebDecisionReason] = Field(default_factory=list)
    matched_domain_categories: List[str] = Field(default_factory=list)
    candidate_urls: List[str] = Field(default_factory=list)
    rejected_urls: Dict[str, str] = Field(default_factory=dict)
    explicit_latest: bool = False
    is_time_sensitive: bool = False
    max_kb_relevance_score: float = 0.0
    usable_kb_count: int = 0
    route_only_ratio: float = 0.0
    explanation: str = ""


class LiveWebCoordinationResult(BaseModel):
    """Combined output of KB-first decisioning, live retrieval, and in-memory scoring."""

    decision: LiveWebDecision
    live_web_results: List[LiveWebChunkEvidence] = Field(default_factory=list)
    attempted_urls: List[str] = Field(default_factory=list)
    failed_urls: Dict[str, str] = Field(default_factory=dict)


def _utc_now(now: Optional[datetime] = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _parse_date_string(raw: Optional[str]) -> Optional[datetime]:
    if not raw or not isinstance(raw, str):
        return None
    val = raw.strip()
    if not val:
        return None
    try:
        dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


@lru_cache(maxsize=1)
def _default_kb_baseline_datetime() -> Optional[datetime]:
    manifest_path = _cfg.CHROMA_PERSIST_DIR / f"{_cfg.KB_COLLECTION_NAME}_manifest.json"
    if manifest_path.is_file():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            parsed = _parse_date_string(data.get("built_at"))
            if parsed is not None:
                return parsed
        except (OSError, ValueError):
            pass
    return None


def _identify_domain_categories(
    query_text: str,
    query_analysis: Optional[QueryAnalysisResult] = None,
) -> List[str]:
    categories: List[str] = []
    seen: Set[str] = set()

    def _add(cat: str) -> None:
        if cat and cat not in seen:
            seen.add(cat)
            categories.append(cat)

    for cat, pattern in _CATEGORY_TOPIC_PATTERNS:
        if pattern.search(query_text or ""):
            _add(cat)

    if query_analysis is not None:
        mod = (query_analysis.module or "").lower()
        feat = (query_analysis.feature or "").lower()
        mod_map = {
            "arena": "arena_leagues",
            "leagues": "arena_leagues",
            "aura_quests": "arena_leagues",
            "events": "events",
            "internships": "internships",
            "job_fairs": "internships",
            "ai_practice_hub": "assessments",
            "certificates": "certificates",
            "support": "support",
            "enterprise": "hr_corporate",
            "subscription": "subscription",
            "refer_earn": "refer_earn",
            "ai_resume_builder": "ai_resume_builder",
            "portal": "internops",
        }
        if mod in mod_map:
            _add(mod_map[mod])
        elif "partner" in feat:
            _add("hr_corporate")

        if query_analysis.domain == "internops":
            _add("internops")
        elif query_analysis.domain == "student_app":
            _add("student_app")

    if not categories and query_analysis is not None and query_analysis.is_in_domain:
        _add("student_app")
    return categories


def resolve_official_web_sources(
    query_text: str,
    *,
    query_analysis: Optional[QueryAnalysisResult] = None,
    retrieval_result: Optional[RetrievalResult] = None,
    evaluation_result: Optional[EvidenceEvaluationResult] = None,
    explicit_urls: Optional[Sequence[str]] = None,
    policy: Optional[WebsiteAllowlistPolicy] = None,
    explicit_latest: bool = False,
    max_urls: int = 3,
) -> SourceRoutingResult:
    """
    Resolves approved public official website URLs using:
      1. Relevant matched KB `source_url` entries (preferred first),
      2. Explicitly mapped verified domain public routes,
      3. Validated caller URLs (rejecting unverified/pending/private/arbitrary URLs).
    """
    active_policy = policy or WebsiteAllowlistPolicy()
    categories = _identify_domain_categories(query_text, query_analysis)
    rejected: Dict[str, str] = {}
    kb_preferred: List[str] = []
    candidate_urls: List[str] = []
    seen_canonical: Set[str] = set()

    def _try_add(raw_url: str, *, from_kb: bool = False) -> None:
        clean = (raw_url or "").strip()
        if not clean:
            return
        try:
            validated = active_policy.validate_url(clean, explicit_latest=explicit_latest)
        except LiveWebSecurityError as exc:
            rejected[clean] = f"{type(exc).__name__}: {exc}"
            return
        if validated.canonical_url not in seen_canonical:
            seen_canonical.add(validated.canonical_url)
            candidate_urls.append(validated.canonical_url)
            if from_kb:
                kb_preferred.append(validated.canonical_url)

    # 1. Prefer URLs from relevant KB hits (evaluated items sorted best-first, else raw hits)
    kb_items_scored: List[Tuple[float, str]] = []
    if evaluation_result is not None:
        for ev in evaluation_result.evaluated_items:
            if (
                ev.source_type == "platform_knowledge_base"
                and ev.source_url
                and ev.relevance_label not in ("IRRELEVANT", "INSUFFICIENT", "DUPLICATE")
            ):
                kb_items_scored.append((float(ev.relevance_score), ev.source_url))
        kb_items_scored.sort(key=lambda pair: pair[0], reverse=True)
    if not kb_items_scored and retrieval_result is not None:
        for hit in retrieval_result.platform_results:
            if hit.source_url:
                kb_items_scored.append((float(hit.similarity), hit.source_url))
        kb_items_scored.sort(key=lambda pair: pair[0], reverse=True)

    for _, url in kb_items_scored:
        _try_add(url, from_kb=True)

    # 2. Validate explicit URLs supplied cleanly by caller/metadata
    for url in (explicit_urls or ()):
        _try_add(url, from_kb=False)

    # 3. Domain/topic mapped official public routes
    for cat in categories:
        for mapped_url in VERIFIED_DOMAIN_PUBLIC_ROUTES.get(cat, ()):
            _try_add(mapped_url, from_kb=False)

    capped = candidate_urls[: max(1, int(max_urls))]
    return SourceRoutingResult(
        matched_categories=categories,
        candidate_urls=capped,
        kb_preferred_urls=[u for u in kb_preferred if u in capped],
        rejected_urls=rejected,
    )


def _check_kb_evidence_state(
    query_text: str,
    *,
    retrieval_result: Optional[RetrievalResult],
    evaluation_result: Optional[EvidenceEvaluationResult],
    is_time_sensitive: bool,
    now: datetime,
) -> Tuple[List[LiveWebDecisionReason], float, int, float]:
    """
    Inspects KB evidence quality, route-only ratio, incomplete coverage signals,
    and staleness against existing Phase 8/9 thresholds.
    Returns `(triggered_reasons, max_relevance_score, usable_count, route_only_ratio)`.
    """
    reasons: List[LiveWebDecisionReason] = []
    asks_nav_only = bool(_NAV_ONLY_QUERY_RE.match(query_text or "")) and not bool(
        re.search(r"\b(?:what|how|details|rules|eligibility|answers|list|explain)\b", query_text or "", re.I)
    )

    if evaluation_result is not None:
        kb_items: List[EvaluatedEvidence] = [
            it for it in evaluation_result.evaluated_items if it.source_type == "platform_knowledge_base"
        ]
        usable = [
            it
            for it in kb_items
            if it.relevance_label in ("HIGHLY_RELEVANT", "RELEVANT", "PARTIALLY_RELEVANT", "CONTRADICTORY")
        ]
        usable_count = len(usable)
        max_rel = max((float(it.relevance_score) for it in usable), default=0.0)
        route_only_ratio = (
            sum(1 for it in usable if it.route_only) / usable_count
            if usable_count > 0
            else 0.0
        )

        # Sufficient threshold check anchored in Phase 9 RELEVANT cutoff (0.36) and insufficiency flag
        if evaluation_result.insufficient_evidence or usable_count == 0 or max_rel < _RELEVANT_KB_CUTOFF:
            reasons.append("INSUFFICIENT_KB_EVIDENCE")

        # Incomplete coverage: majority route_only for non-navigation questions, or FAQ 1-15 truncation
        has_incomplete_lim = any(
            any(m in lim.lower() for m in _INCOMPLETE_LIMITATION_MARKERS)
            for it in usable
            for lim in it.limitations
        ) or any(it.record_id == "UPT-SUPPORT-FAQ-001" for it in usable)
        if usable_count > 0 and (
            (route_only_ratio >= 0.5 and not asks_nav_only)
            or has_incomplete_lim
        ):
            reasons.append("INCOMPLETE_KB_COVERAGE")

        # Staleness check for time-sensitive topics using verified inspected_on / baseline metadata
        if is_time_sensitive and usable_count > 0:
            staleness_delta = timedelta(days=max(1, int(_cfg.LIVE_WEB_STALENESS_DAYS)))
            fallback_date = _default_kb_baseline_datetime()
            any_stale = False
            for it in usable:
                meta = it.metadata or {}
                rec_date = (
                    _parse_date_string(meta.get("inspected_on"))
                    or _parse_date_string(meta.get("baseline_date"))
                    or _parse_date_string(meta.get("source_date"))
                    or fallback_date
                )
                if rec_date is not None and (now - rec_date) >= staleness_delta:
                    any_stale = True
                    break
            if any_stale:
                reasons.append("STALE_KB_EVIDENCE")

        return reasons, round(max_rel, 4), usable_count, round(route_only_ratio, 4)

    # Fallback when called directly after Phase 8 (before Phase 9)
    kb_hits: Sequence[PlatformChunkEvidence] = (
        list(retrieval_result.platform_results) if retrieval_result is not None else []
    )
    usable_count = len(kb_hits)
    max_sim = max((float(h.similarity) for h in kb_hits), default=0.0)
    route_only_ratio = (
        sum(1 for h in kb_hits if h.route_only) / usable_count
        if usable_count > 0
        else 0.0
    )

    if usable_count == 0 or max_sim < float(_cfg.KB_STRONG_SIMILARITY):
        reasons.append("INSUFFICIENT_KB_EVIDENCE")

    has_incomplete_lim = any(
        any(m in lim.lower() for m in _INCOMPLETE_LIMITATION_MARKERS)
        for h in kb_hits
        for lim in h.limitations
    ) or any(h.record_id == "UPT-SUPPORT-FAQ-001" for h in kb_hits)
    if usable_count > 0 and ((route_only_ratio >= 0.5 and not asks_nav_only) or has_incomplete_lim):
        reasons.append("INCOMPLETE_KB_COVERAGE")

    if is_time_sensitive and usable_count > 0:
        staleness_delta = timedelta(days=max(1, int(_cfg.LIVE_WEB_STALENESS_DAYS)))
        fallback_date = _default_kb_baseline_datetime()
        for h in kb_hits:
            meta = h.metadata or {}
            rec_date = (
                _parse_date_string(meta.get("inspected_on"))
                or _parse_date_string(meta.get("baseline_date"))
                or _parse_date_string(meta.get("source_date"))
                or fallback_date
            )
            if rec_date is not None and (now - rec_date) >= staleness_delta:
                reasons.append("STALE_KB_EVIDENCE")
                break

    return reasons, round(max_sim, 4), usable_count, round(route_only_ratio, 4)


def evaluate_live_web_decision(
    *,
    query_text: str,
    query_analysis: Optional[QueryAnalysisResult] = None,
    retrieval_result: Optional[RetrievalResult] = None,
    evaluation_result: Optional[EvidenceEvaluationResult] = None,
    explicit_urls: Optional[Sequence[str]] = None,
    enabled: Optional[bool] = None,
    policy: Optional[WebsiteAllowlistPolicy] = None,
    now: Optional[datetime] = None,
    max_urls: int = 3,
) -> LiveWebDecision:
    """
    Deterministic KB-first decision engine returning why live website retrieval is
    or is not activated, plus strictly validated candidate URLs.
    """
    norm_q = (
        (query_analysis.normalized_query if query_analysis else "")
        or (retrieval_result.normalized_query if retrieval_result else "")
        or (query_text or "").strip()
    )
    active_enabled = bool(_cfg.LIVE_WEB_ENABLED if enabled is None else enabled)
    ref_now = _utc_now(now)

    # 1. Clarification required -> never hit external website
    needs_clar = (
        (query_analysis is not None and query_analysis.needs_clarification)
        or (retrieval_result is not None and retrieval_result.needs_clarification)
        or (evaluation_result is not None and evaluation_result.needs_clarification)
    )
    if needs_clar:
        return LiveWebDecision(
            should_fetch=False,
            reason="CLARIFICATION_REQUIRED",
            explanation="Query requires user clarification before retrieving external sources.",
        )

    # 2. Private-upload-only scope -> never trigger public website fetch
    scope = (
        (evaluation_result.retrieval_scope if evaluation_result else None)
        or (retrieval_result.retrieval_scope if retrieval_result else None)
    )
    if scope == "uploaded_documents":
        return LiveWebDecision(
            should_fetch=False,
            reason="PRIVATE_UPLOAD_ONLY",
            explanation="Query targets private uploaded user documents only.",
        )

    # 2b. Fail-closed auth denial -> never trigger live web fetch after auth failure
    if retrieval_result is not None and any(
        e.source == "auth" or e.code in AUTH_DENIAL_ERROR_CODES
        for e in retrieval_result.errors
    ):
        return LiveWebDecision(
            should_fetch=False,
            reason="AUTH_REQUIRED",
            explanation="Authenticated authorization failed or is missing; live website retrieval blocked.",
        )

    # 3. Out-of-domain guard -> never turn assistant into general web chatbot
    if query_analysis is not None and not query_analysis.is_in_domain:
        return LiveWebDecision(
            should_fetch=False,
            reason="OUT_OF_DOMAIN",
            explanation="Query is outside UpToSkills domains; live website retrieval blocked.",
        )

    explicit_latest = bool(_FRESHNESS_QUERY_RE.search(norm_q))
    is_time_sensitive = explicit_latest or bool(_TIME_SENSITIVE_TOPIC_RE.search(norm_q))

    kb_reasons, max_rel, usable_count, route_only_ratio = _check_kb_evidence_state(
        norm_q,
        retrieval_result=retrieval_result,
        evaluation_result=evaluation_result,
        is_time_sensitive=is_time_sensitive,
        now=ref_now,
    )

    need_reasons: List[LiveWebDecisionReason] = []
    if explicit_latest:
        need_reasons.append("FRESHNESS_REQUIRED")
    for r in kb_reasons:
        if r not in need_reasons:
            need_reasons.append(r)

    routing = resolve_official_web_sources(
        norm_q,
        query_analysis=query_analysis,
        retrieval_result=retrieval_result,
        evaluation_result=evaluation_result,
        explicit_urls=explicit_urls,
        policy=policy,
        explicit_latest=explicit_latest,
        max_urls=max_urls,
    )

    if not need_reasons:
        return LiveWebDecision(
            should_fetch=False,
            reason="LIVE_RETRIEVAL_NOT_REQUIRED",
            matched_domain_categories=routing.matched_categories,
            candidate_urls=routing.candidate_urls,
            rejected_urls=routing.rejected_urls,
            explicit_latest=explicit_latest,
            is_time_sensitive=is_time_sensitive,
            max_kb_relevance_score=max_rel,
            usable_kb_count=usable_count,
            route_only_ratio=route_only_ratio,
            explanation="Curated Knowledge Base evidence is sufficient; skipping live website HTTP requests.",
        )

    if not active_enabled:
        return LiveWebDecision(
            should_fetch=False,
            reason="LIVE_WEB_DISABLED",
            secondary_reasons=need_reasons,
            matched_domain_categories=routing.matched_categories,
            candidate_urls=routing.candidate_urls,
            rejected_urls=routing.rejected_urls,
            explicit_latest=explicit_latest,
            is_time_sensitive=is_time_sensitive,
            max_kb_relevance_score=max_rel,
            usable_kb_count=usable_count,
            route_only_ratio=route_only_ratio,
            explanation=(
                f"Live website retrieval indicated ({', '.join(need_reasons)}) "
                "but disabled by feature flag (RAG_ENABLE_LIVE_WEB=false)."
            ),
        )

    if not routing.candidate_urls:
        return LiveWebDecision(
            should_fetch=False,
            reason=need_reasons[0],
            secondary_reasons=need_reasons[1:],
            matched_domain_categories=routing.matched_categories,
            candidate_urls=[],
            rejected_urls=routing.rejected_urls,
            explicit_latest=explicit_latest,
            is_time_sensitive=is_time_sensitive,
            max_kb_relevance_score=max_rel,
            usable_kb_count=usable_count,
            route_only_ratio=route_only_ratio,
            explanation="No verified public official URLs eligible for fetch after allowlist/path validation.",
        )

    return LiveWebDecision(
        should_fetch=True,
        reason=need_reasons[0],
        secondary_reasons=need_reasons[1:],
        matched_domain_categories=routing.matched_categories,
        candidate_urls=routing.candidate_urls,
        rejected_urls=routing.rejected_urls,
        explicit_latest=explicit_latest,
        is_time_sensitive=is_time_sensitive,
        max_kb_relevance_score=max_rel,
        usable_kb_count=usable_count,
        route_only_ratio=route_only_ratio,
        explanation=(
            f"Activating live official retrieval ({', '.join(need_reasons)}) "
            f"across {len(routing.candidate_urls)} allowlisted URL(s)."
        ),
    )


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(float(a) * float(a) for a in vec_a))
    nb = math.sqrt(sum(float(b) * float(b) for b in vec_b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    sim = dot / (na * nb)
    return max(0.0, min(1.0, sim))


class LiveWebRetrievalCoordinator:
    """
    M1-compatible coordinator bridging KB-first retrieval decisioning, `LiveWebsiteRetriever`,
    and in-memory semantic scoring using the existing `QueryEmbeddingService`.
    """

    def __init__(
        self,
        *,
        enabled: Optional[bool] = None,
        policy: Optional[WebsiteAllowlistPolicy] = None,
        web_retriever: Optional[LiveWebsiteRetriever] = None,
        embedding_service: Optional[QueryEmbeddingService] = None,
    ) -> None:
        self.enabled = bool(_cfg.LIVE_WEB_ENABLED if enabled is None else enabled)
        self.policy = policy or WebsiteAllowlistPolicy()
        self.web_retriever = web_retriever or LiveWebsiteRetriever(
            enabled=self.enabled,
            policy=self.policy,
        )
        self._embedding_service = embedding_service

    @property
    def embedding_service(self) -> QueryEmbeddingService:
        if self._embedding_service is None:
            self._embedding_service = QueryEmbeddingService()
        return self._embedding_service

    def score_chunks_in_memory(
        self,
        query_text: str,
        chunks: Sequence[LiveWebChunkEvidence],
        *,
        query_vector: Optional[Sequence[float]] = None,
        top_k: Optional[int] = None,
    ) -> List[LiveWebChunkEvidence]:
        """
        Scores extracted live web chunks in memory using the shared 384-d
        `QueryEmbeddingService` without creating any persistent vector database.
        Preserves complete URL, title, hostname, timestamps, and freshness metadata.
        """
        if not chunks:
            return []

        q_vec = list(query_vector) if query_vector is not None else self.embedding_service.embed_query(query_text)
        c_vecs = self.embedding_service.embed_queries([c.content for c in chunks])
        q_tokens = _tokenize_keywords(query_text)

        scored: List[LiveWebChunkEvidence] = []
        for chunk, c_vec in zip(chunks, c_vecs):
            sim = round(_cosine_similarity(q_vec, c_vec), 4)
            dist = round(max(0.0, 1.0 - sim), 6)
            d_tokens = _tokenize_keywords(f"{chunk.source_title} {chunk.section} {chunk.content}")
            lex = round(len(q_tokens & d_tokens) / len(q_tokens), 4) if q_tokens else 0.0
            scored.append(
                chunk.model_copy(
                    update={
                        "similarity": sim,
                        "distance": dist,
                        "retrieval_metadata": {
                            **dict(chunk.retrieval_metadata),
                            "lexical_overlap": lex,
                        },
                    }
                )
            )

        scored.sort(key=lambda ch: (ch.similarity, ch.retrieval_metadata.get("lexical_overlap", 0.0)), reverse=True)
        limited = scored[:top_k] if top_k is not None else scored
        return [
            ch.model_copy(update={"rank": idx})
            for idx, ch in enumerate(limited, start=1)
        ]

    def execute(
        self,
        m1_input: M1CompatibleRetrievalInput,
        *,
        top_k: int = 5,
        max_urls: int = 3,
        now: Optional[datetime] = None,
    ) -> LiveWebCoordinationResult:
        """
        Evaluates KB-first triggers on resolved M1 input, executes allowlisted live fetch
        only when required and enabled, and scores retrieved chunks in memory.
        """
        effective_enabled = bool(self.enabled and self.web_retriever.enabled)
        decision = evaluate_live_web_decision(
            query_text=m1_input.effective_query,
            query_analysis=m1_input.query_analysis,
            retrieval_result=m1_input.retrieval_result,
            evaluation_result=m1_input.evaluation_result,
            explicit_urls=m1_input.explicit_urls,
            enabled=effective_enabled,
            policy=self.policy,
            now=now,
            max_urls=max_urls,
        )

        if not decision.should_fetch:
            return LiveWebCoordinationResult(
                decision=decision,
                live_web_results=[],
            )

        collected: List[LiveWebChunkEvidence] = []
        attempted: List[str] = []
        failed: Dict[str, str] = {}

        for url in decision.candidate_urls:
            attempted.append(url)
            res = self.web_retriever.retrieve_url(
                url,
                explicit_latest=decision.explicit_latest,
                now=now,
            )
            if res.success and res.chunks:
                collected.extend(res.chunks)
            else:
                failed[url] = res.error_message or res.error_code or "Live retrieval failed."

        scored = self.score_chunks_in_memory(
            m1_input.effective_query,
            collected,
            query_vector=m1_input.query_vector,
            top_k=top_k,
        )
        return LiveWebCoordinationResult(
            decision=decision,
            live_web_results=scored,
            attempted_urls=attempted,
            failed_urls=failed,
        )
