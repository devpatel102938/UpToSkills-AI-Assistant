"""
Read-only Phase 6 JSON metadata catalog for Phase 7 query understanding.

Reads canonical products, records, modules, navigation aliases, and verification
boundaries directly from the Phase 6 JSON collection source without importing
private Phase 6 functions or initializing ChromaDB.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from backend import config as _cfg
from backend.query.models import CatalogEntry, ProductDomain

CANONICAL_PRODUCT_KEYS: Dict[str, ProductDomain] = {
    "UPT-STUDENT-APP": "student_app",
    "INTERNOPS-PORTAL": "internops",
}

CANONICAL_PRODUCT_NAMES: Dict[ProductDomain, str] = {
    "student_app": "UpToSkills Student Application",
    "internops": "InternOps Portal",
}

# Explicit unverified-page markers matching Phase 6 JSON status vocabulary.
# "route_identified" alone is excluded because a record can have both a known
# route and screenshot-documented UI (e.g. UPT-STUDENT-INTERNSHIPS-001).
_UNVERIFIED_BODY_MARKERS: Tuple[str, ...] = (
    "not_exposed",
    "not exposed",
    "not_inspected",
    "not_yet_inspected",
    "page_body",
    "body_not",
    "awaiting",
    "await screenshot",
    "pending_screenshot",
    "screenshot_evidence_pending",
    "requires_authenticated",
    "route_opened",
    "route opened",
    "only generic",
    "not_accessible",
    "not_verified",
    "not verified",
)

_INTERACTION_PENDING_MARKERS: Tuple[str, ...] = (
    "interactions_pending",
    "interaction_pending",
    "interactions_not_tested",
    "interaction_behaviour_not_tested",
    "interactive_workflows_pending",
    "workflow_pending",
    "workflows_pending",
    "workflows_untested",
    "not_tested",
    "not_independently_tested",
    "untested",
    "actions_unobserved",
    "actions_not_tested",
    "action_execution_not_tested",
    "destinations_pending",
    "partially_mapped",
    "validation_and_submission_not_tested",
)


def _derive_verification_flags(status: str) -> Tuple[str, bool, bool]:
    """Determines (verification_level, route_only, interactions_pending) from JSON status."""
    low = (status or "").lower()
    route_only = any(marker in low for marker in _UNVERIFIED_BODY_MARKERS)
    interactions_pending = any(marker in low for marker in _INTERACTION_PENDING_MARKERS)
    verification_level = "route_only" if route_only else "documented_ui"
    return verification_level, route_only, interactions_pending


@dataclass(frozen=True)
class ModulePatternSpec:
    """Declarative mapping between query phrases and canonical Phase 6 records."""

    module: str
    feature: Optional[str]
    domain: Optional[ProductDomain]  # None indicates a shared cross-product concept
    record_ids: Tuple[str, ...]
    strong_phrases: Tuple[str, ...]
    supporting_phrases: Tuple[str, ...] = ()
    disambiguates_domain: bool = True


# Every record_id below is validated against the loaded Phase 6 collection JSON
# during KnowledgeCatalog construction so nothing undocumented can be emitted.
_CANONICAL_PATTERNS: Tuple[ModulePatternSpec, ...] = (
    # ---------------- Student Application Modules & Features ----------------
    ModulePatternSpec(
        module="home",
        feature=None,
        domain="student_app",
        record_ids=("UPT-HOME-001",),
        strong_phrases=(
            "uptoskills homepage",
            "homepage",
            "home page",
            "global navigation",
            "bottom navigation",
            "our products menu",
        ),
        supporting_phrases=("navigation menu",),
    ),
    ModulePatternSpec(
        module="internships",
        feature="intern_with_uptoskills",
        domain="student_app",
        record_ids=("UPT-DISCOVER-001",),
        strong_phrases=(
            "intern with uptoskills",
            "internship landing page",
            "public internship page",
            "see open positions",
        ),
    ),
    ModulePatternSpec(
        module="internships",
        feature="my_internships",
        domain="student_app",
        record_ids=("UPT-STUDENT-INTERNSHIPS-001",),
        strong_phrases=(
            "my internships",
            "my internship",
            "student dashboard internships",
            "application status filter",
            "all statuses",
            "internship record",
        ),
    ),
    ModulePatternSpec(
        module="internships",
        feature="jobflow",
        domain="student_app",
        record_ids=("UPT-JOBFLOW-001",),
        strong_phrases=(
            "jobflow",
            "find jobs and internships",
            "interns tab",
            "applied jobs",
            "apply for an internship",
            "apply for internship",
            "find internships",
            "browse internships",
        ),
    ),
    ModulePatternSpec(
        module="internships",
        feature=None,
        domain="student_app",
        record_ids=(
            "UPT-STUDENT-INTERNSHIPS-001",
            "UPT-JOBFLOW-001",
            "UPT-JOBS-001",
            "UPT-DISCOVER-001",
        ),
        strong_phrases=("internships", "internship opportunities", "internship program"),
        supporting_phrases=("internship", "intern with uptoskills"),
    ),
    ModulePatternSpec(
        module="ai_practice_hub",
        feature="ai_mock_interview",
        domain="student_app",
        record_ids=("UPT-AI-INTERVIEW-001", "UPT-AI-INTERVIEW-002"),
        strong_phrases=(
            "ai interview",
            "ai interviews",
            "ai mock interview",
            "ai mock interviews",
            "mock interview",
            "mock interviews",
            "ai practice interview",
            "ai practice interviews",
            "interview proctoring",
            "trust score",
            "campus placements interview",
        ),
        supporting_phrases=("proctoring", "practice interview", "practice interviews"),
    ),
    ModulePatternSpec(
        module="ai_practice_hub",
        feature="buy_credits",
        domain="student_app",
        record_ids=("UPT-AI-INTERVIEW-003",),
        strong_phrases=("buy credits", "get credits", "ai interview credits", "practice credits", "extra credits"),
        supporting_phrases=("credits",),
    ),
    ModulePatternSpec(
        module="ai_practice_hub",
        feature="ai_assessment",
        domain="student_app",
        record_ids=("UPT-AI-ASSESSMENT-001",),
        strong_phrases=("ai assessment", "ai assessments", "ai test", "ai tests"),
    ),
    ModulePatternSpec(
        module="ai_practice_hub",
        feature=None,
        domain="student_app",
        record_ids=(
            "UPT-AI-INTERVIEW-001",
            "UPT-AI-INTERVIEW-002",
            "UPT-AI-INTERVIEW-003",
            "UPT-AI-ASSESSMENT-001",
        ),
        strong_phrases=("ai practice hub", "ai practice", "ai solutions"),
    ),
    ModulePatternSpec(
        module="leagues",
        feature="hall_of_fame",
        domain="student_app",
        record_ids=("UPT-LEAGUES-002",),
        strong_phrases=(
            "hall of fame",
            "global hall of fame",
            "xp master",
            "streak master",
            "quest master",
            "monthly winner",
            "monthly winners",
            "weekly winner",
            "weekly winners",
            "won a prize",
        ),
        supporting_phrases=("winner", "winners", "claim prize", "prize claim"),
    ),
    ModulePatternSpec(
        module="leagues",
        feature="elite_pro",
        domain="student_app",
        record_ids=("UPT-LEAGUES-003",),
        strong_phrases=(
            "elite pro",
            "elite pro rewards",
            "pro rewards",
            "monthly cash rewards",
            "monthly winner",
            "monthly winners",
            "monthly prize",
            "monthly prizes",
            "weekly rewards",
            "weekly winner",
            "weekly winners",
            "mystery box",
            "mystery boxes",
            "leaderboard prizes",
            "arena xp",
            "xp sources",
        ),
        supporting_phrases=("winner", "winners", "cash rewards", "claim prize", "prize claim", "xp rewards"),
    ),
    ModulePatternSpec(
        module="leagues",
        feature="my_leagues",
        domain="student_app",
        record_ids=("UPT-STUDENT-LEAGUES-001",),
        strong_phrases=("my leagues",),
    ),
    ModulePatternSpec(
        module="leagues",
        feature="league_certificate_guide",
        domain="student_app",
        record_ids=("UPT-SUPPORT-GUIDES-001", "UPT-LEAGUES-001", "UPT-STUDENT-CERTIFICATES-001"),
        strong_phrases=(
            "how to download your league certificate",
            "download league certificate",
            "download my league certificate",
            "league certificate",
        ),
    ),
    ModulePatternSpec(
        module="leagues",
        feature=None,
        domain="student_app",
        record_ids=("UPT-LEAGUES-001", "UPT-LEAGUES-002", "UPT-LEAGUES-003", "UPT-STUDENT-LEAGUES-001"),
        strong_phrases=("explore all leagues", "explore leagues", "student leagues", "daily league", "daily leagues", "leagues"),
        supporting_phrases=("league", "leaderboard", "missions", "coin rewards"),
    ),
    ModulePatternSpec(
        module="arena",
        feature=None,
        domain="student_app",
        record_ids=("UPT-ARENA-001",),
        strong_phrases=("my arena", "uptoskills arena", "coding arena", "daily arena", "arena rewards", "arena xp", "arena aura", "arena"),
        supporting_phrases=("coding problem", "daily problem", "sql commands", "daily challenge", "daily challenges", "arena streak"),
    ),
    ModulePatternSpec(
        module="events",
        feature="hackathons",
        domain="student_app",
        record_ids=("UPT-COMPETE-003",),
        strong_phrases=("hackathons", "hackathon"),
    ),
    ModulePatternSpec(
        module="events",
        feature="startupthon",
        domain="student_app",
        record_ids=("UPT-COMPETE-005", "UPT-COMPETE-006"),
        strong_phrases=("startupthon", "startupthon 3.0"),
    ),
    ModulePatternSpec(
        module="events",
        feature="my_events",
        domain="student_app",
        record_ids=("UPT-STUDENT-EVENTS-001",),
        strong_phrases=("my events",),
    ),
    ModulePatternSpec(
        module="events",
        feature=None,
        domain="student_app",
        record_ids=("UPT-COMPETE-001", "UPT-COMPETE-002", "UPT-COMPETE-004", "UPT-STUDENT-EVENTS-001", "UPT-STUDENT-COMPETITIONS-001"),
        strong_phrases=("all events", "community events", "voting events", "my competitions", "compete"),
        supporting_phrases=("events", "competitions", "event"),
    ),
    ModulePatternSpec(
        module="job_fairs",
        feature=None,
        domain="student_app",
        record_ids=("UPT-JOB-FAIRS-001",),
        strong_phrases=("job fairs", "job fair", "discover job fairs"),
    ),
    ModulePatternSpec(
        module="aura_quests",
        feature=None,
        domain="student_app",
        record_ids=("UPT-STUDENT-AURA-QUESTS-001",),
        strong_phrases=(
            "aura quests",
            "aura rewards",
            "aura shop",
            "earn aura",
            "redeem aura",
            "aura redemption",
            "quests",
        ),
        supporting_phrases=("aura", "quest", "xp"),
    ),
    ModulePatternSpec(
        module="academics",
        feature=None,
        domain="student_app",
        record_ids=("UPT-STUDENT-ACADEMICS-001",),
        strong_phrases=("academics", "academic page"),
    ),
    ModulePatternSpec(
        module="awards",
        feature=None,
        domain="student_app",
        record_ids=("UPT-STUDENT-AWARDS-001", "UPT-COMPETE-007"),
        strong_phrases=("excellence awards", "my awards", "awards"),
        supporting_phrases=("award",),
    ),
    ModulePatternSpec(
        module="subscription",
        feature="uptoskills_pro",
        domain="student_app",
        record_ids=("UPT-DISCOVER-004", "UPT-STUDENT-SUBSCRIPTION-001"),
        strong_phrases=("uptoskills pro", "early bird pro", "rookie plan", "rookie", "pro subscription", "subscription plan", "subscription plans"),
    ),
    ModulePatternSpec(
        module="subscription",
        feature=None,
        domain="student_app",
        record_ids=("UPT-DISCOVER-004", "UPT-STUDENT-SUBSCRIPTION-001"),
        strong_phrases=("subscription", "pricing plans", "pro plan"),
        supporting_phrases=("pricing", "billing"),
    ),
    ModulePatternSpec(
        module="refer_earn",
        feature=None,
        domain="student_app",
        record_ids=("UPT-DISCOVER-002", "UPT-STUDENT-REFER-EARN-001"),
        strong_phrases=("refer and earn", "refer & earn", "refer-earn", "referral program", "referral programme"),
        supporting_phrases=("referral", "refer"),
    ),
    ModulePatternSpec(
        module="onboarding",
        feature=None,
        domain="student_app",
        record_ids=("UPT-STUDENT-ONBOARDING-001",),
        strong_phrases=("student onboarding", "onboarding"),
    ),
    ModulePatternSpec(
        module="ai_resume_builder",
        feature=None,
        domain="student_app",
        record_ids=("UPT-DISCOVER-005",),
        strong_phrases=("ai resume builder", "resume builder"),
        supporting_phrases=("resume",),
    ),
    ModulePatternSpec(
        module="support",
        feature="faq",
        domain="student_app",
        record_ids=("UPT-SUPPORT-FAQ-001",),
        strong_phrases=("frequently asked questions", "faq", "faqs"),
    ),
    ModulePatternSpec(
        module="support",
        feature="guides",
        domain="student_app",
        record_ids=("UPT-SUPPORT-GUIDES-001",),
        strong_phrases=("help center guides", "step-by-step guides", "all guides", "common guides", "guides"),
    ),
    ModulePatternSpec(
        module="support",
        feature="contact_support",
        domain="student_app",
        record_ids=("UPT-SUPPORT-002",),
        strong_phrases=("contact uptoskills support", "contact support", "send us a message", "get in touch"),
        supporting_phrases=("uptoskills support",),
    ),
    ModulePatternSpec(
        module="support",
        feature="help_center_hub",
        domain="student_app",
        record_ids=("UPT-SUPPORT-HUB-001",),
        strong_phrases=("help center hub", "support hub", "ask skillo"),
    ),
    ModulePatternSpec(
        module="support",
        feature=None,
        domain="student_app",
        record_ids=("UPT-SUPPORT-HUB-001", "UPT-SUPPORT-FAQ-001", "UPT-SUPPORT-GUIDES-001", "UPT-SUPPORT-002"),
        strong_phrases=("help center",),
    ),
    ModulePatternSpec(
        module="discover",
        feature="discover_menu",
        domain="student_app",
        record_ids=("UPT-DISCOVER-007",),
        strong_phrases=(
            "discover mega-menu",
            "discover menu",
            "learn & support",
            "learn and support",
            "discover uptoskills menu",
        ),
    ),
    ModulePatternSpec(
        module="discover",
        feature="campus_ambassador",
        domain="student_app",
        record_ids=("UPT-DISCOVER-003",),
        strong_phrases=("campus ambassador", "ambassador program", "ambassador programme"),
    ),
    ModulePatternSpec(
        module="discover",
        feature="partner",
        domain="student_app",
        record_ids=("UPT-DISCOVER-006",),
        strong_phrases=("partner with uptoskills", "partnership"),
    ),
    ModulePatternSpec(
        module="discover",
        feature="blogs",
        domain="student_app",
        record_ids=("UPT-DISCOVER-008", "UPT-DISCOVER-009"),
        strong_phrases=("blog shorts", "blogs", "expert insights"),
    ),
    ModulePatternSpec(
        module="discover",
        feature="rss_feed",
        domain="student_app",
        record_ids=("UPT-DISCOVER-010",),
        strong_phrases=("rss feed", "rss"),
    ),
    ModulePatternSpec(
        module="discover",
        feature="thrill",
        domain="student_app",
        record_ids=("UPT-THRILL-001",),
        strong_phrases=("thrill",),
    ),
    ModulePatternSpec(
        module="enterprise",
        feature=None,
        domain="student_app",
        record_ids=("UPT-ENTERPRISE-001",),
        strong_phrases=("enterprise solutions", "for colleges", "for corporates", "enterprise"),
    ),
    ModulePatternSpec(
        module="search",
        feature=None,
        domain="student_app",
        record_ids=("UPT-SEARCH-001",),
        strong_phrases=("global search", "search overlay", "homepage search"),
    ),
    # ---------------- InternOps Modules & Features ----------------
    ModulePatternSpec(
        module="portal",
        feature=None,
        domain="internops",
        record_ids=("INTERNOPS-PORTAL-001",),
        strong_phrases=(
            "internops portal",
            "intern portal",
            "internops login",
            "workforce and operations platform",
            "internops.uptoskills.com",
            "already an intern",
        ),
        supporting_phrases=("internops entry",),
    ),
    ModulePatternSpec(
        module="dashboard",
        feature="internops_workspace",
        domain="internops",
        record_ids=("INTERNOPS-DASHBOARD-001",),
        strong_phrases=(
            "portal workspace",
            "internops workspace",
            "authenticated internops",
            "authenticated intern dashboard",
            "authenticated workspace",
        ),
        supporting_phrases=("intern dashboard",),
    ),
    ModulePatternSpec(
        module="tasks",
        feature="task_workspace",
        domain="internops",
        record_ids=("INTERNOPS-TASKS-001",),
        strong_phrases=("task workspace", "my active tasks", "awaiting review"),
    ),
    ModulePatternSpec(
        module="tasks",
        feature="daily_activity",
        domain="internops",
        record_ids=("INTERNOPS-TASKS-001",),
        strong_phrases=("daily activity",),
    ),
    ModulePatternSpec(
        module="tasks",
        feature="task_history",
        domain="internops",
        record_ids=("INTERNOPS-TASKS-001",),
        strong_phrases=("task history",),
    ),
    ModulePatternSpec(
        module="tasks",
        feature=None,
        domain="internops",
        record_ids=("INTERNOPS-TASKS-001",),
        strong_phrases=("assigned tasks", "my tasks and submissions", "tasks workspace", "internops tasks"),
        disambiguates_domain=True,
    ),
    ModulePatternSpec(
        module="tasks",
        feature=None,
        domain="internops",
        record_ids=("INTERNOPS-TASKS-001",),
        strong_phrases=("my tasks", "tasks", "task"),
        disambiguates_domain=False,
    ),
    ModulePatternSpec(
        module="attendance",
        feature=None,
        domain="internops",
        record_ids=("INTERNOPS-ATTENDANCE-001",),
        strong_phrases=("my attendance", "internops attendance", "attendance"),
        supporting_phrases=("this month's attendance",),
    ),
    ModulePatternSpec(
        module="meetings",
        feature=None,
        domain="internops",
        record_ids=("INTERNOPS-MEETINGS-001",),
        strong_phrases=("mentoring sync", "mentoring syncs", "internops meetings", "meetings"),
        supporting_phrases=("meeting",),
    ),
    ModulePatternSpec(
        module="completion_form",
        feature=None,
        domain="internops",
        record_ids=("INTERNOPS-COMPLETION-FORM-001",),
        strong_phrases=("completion form", "completion feedback", "completion form locked"),
    ),
    ModulePatternSpec(
        module="social_network",
        feature="feed_discovery",
        domain="internops",
        record_ids=("INTERNOPS-SOCIAL-FEED-001",),
        strong_phrases=("feed & discovery", "feed and discovery", "social feed"),
    ),
    ModulePatternSpec(
        module="social_network",
        feature="insights",
        domain="internops",
        record_ids=("INTERNOPS-SOCIAL-INSIGHTS-001",),
        strong_phrases=("social insights", "social network insights", "internops insights"),
    ),
    ModulePatternSpec(
        module="ratings",
        feature="weekly_scorecard",
        domain="internops",
        record_ids=("INTERNOPS-RATINGS-001",),
        strong_phrases=("weekly scorecard", "scorecard"),
    ),
    ModulePatternSpec(
        module="ratings",
        feature="detailed_reviews",
        domain="internops",
        record_ids=("INTERNOPS-RATINGS-001",),
        strong_phrases=("detailed reviews",),
    ),
    ModulePatternSpec(
        module="ratings",
        feature=None,
        domain="internops",
        record_ids=("INTERNOPS-RATINGS-001",),
        strong_phrases=("my ratings", "internops ratings", "average score", "total reviews"),
        supporting_phrases=("ratings",),
    ),
    ModulePatternSpec(
        module="requests",
        feature="create_new_request",
        domain="internops",
        record_ids=("INTERNOPS-REQUEST-CREATION-001",),
        strong_phrases=("create new request", "new request form", "request modal"),
    ),
    ModulePatternSpec(
        module="requests",
        feature="portal_requests",
        domain="internops",
        record_ids=("INTERNOPS-REQUESTS-001",),
        strong_phrases=("portal requests", "portal request", "mine only"),
    ),
    ModulePatternSpec(
        module="requests",
        feature=None,
        domain="internops",
        record_ids=("INTERNOPS-REQUESTS-001", "INTERNOPS-REQUEST-CREATION-001"),
        strong_phrases=(
            "my requests",
            "my request",
            "internops requests",
            "submit a request",
            "submit my portal request",
            "raise a request",
        ),
        supporting_phrases=("requests", "request"),
    ),
    ModulePatternSpec(
        module="notice_board",
        feature=None,
        domain="internops",
        record_ids=("INTERNOPS-NOTICE-BOARD-001",),
        strong_phrases=("notice board", "notices", "internops announcements"),
    ),
    ModulePatternSpec(
        module="sessions",
        feature="active_sessions",
        domain="internops",
        record_ids=("INTERNOPS-SESSIONS-001",),
        strong_phrases=("active sessions", "device security", "revoke all sessions", "revoke session"),
        supporting_phrases=("sessions",),
    ),
    ModulePatternSpec(
        module="leagues",
        feature="skill_leagues_panel",
        domain="internops",
        record_ids=(
            "INTERNOPS-DASHBOARD-001",
            "INTERNOPS-COMPLETION-FORM-001",
            "INTERNOPS-MEETINGS-001",
            "INTERNOPS-NOTICE-BOARD-001",
            "INTERNOPS-CERTIFICATES-001",
        ),
        strong_phrases=(
            "internops skill leagues panel",
            "internops skill leagues",
            "all 70+ tracks",
            "join track",
        ),
        disambiguates_domain=True,
    ),
    # ---------------- Shared Cross-Product Modules ----------------
    ModulePatternSpec(
        module="leagues",
        feature="skill_leagues_panel",
        domain=None,
        record_ids=(
            "INTERNOPS-DASHBOARD-001",
            "INTERNOPS-COMPLETION-FORM-001",
            "INTERNOPS-MEETINGS-001",
            "INTERNOPS-NOTICE-BOARD-001",
            "INTERNOPS-CERTIFICATES-001",
            "UPT-LEAGUES-001",
            "UPT-STUDENT-LEAGUES-001",
        ),
        strong_phrases=("skill leagues panel", "skill leagues"),
        disambiguates_domain=False,
    ),
    ModulePatternSpec(
        module="certificates",
        feature=None,
        domain=None,
        record_ids=(
            "UPT-STUDENT-CERTIFICATES-001",
            "UPT-COMPETE-003",
            "UPT-SUPPORT-GUIDES-001",
            "INTERNOPS-CERTIFICATES-001",
        ),
        strong_phrases=("my certificates", "my certificate", "certificates", "certificate"),
        disambiguates_domain=False,
    ),
    ModulePatternSpec(
        module="notifications",
        feature=None,
        domain=None,
        record_ids=("UPT-NOTIFICATIONS-001", "INTERNOPS-NOTIFICATIONS-001"),
        strong_phrases=("notifications", "notification panel", "notification"),
        disambiguates_domain=False,
    ),
    ModulePatternSpec(
        module="dashboard",
        feature=None,
        domain=None,
        record_ids=("UPT-STUDENT-DASHBOARD-001", "INTERNOPS-DASHBOARD-001"),
        strong_phrases=("student dashboard", "intern dashboard", "dashboard"),
        disambiguates_domain=False,
    ),
    ModulePatternSpec(
        module="profile",
        feature=None,
        domain=None,
        record_ids=("UPT-ACCOUNT-MENU-001", "INTERNOPS-PROFILE-001"),
        strong_phrases=("profile", "account menu", "personal information", "intern code", "profile avatar"),
        disambiguates_domain=False,
    ),
    ModulePatternSpec(
        module="community",
        feature=None,
        domain=None,
        record_ids=("UPT-COMMUNITY-001", "INTERNOPS-SOCIAL-COMMUNITIES-001"),
        strong_phrases=("global community", "communities", "community"),
        disambiguates_domain=False,
    ),
)


class KnowledgeCatalog:
    """
    Read-only catalog built directly from the Phase 6 canonical JSON file.

    Exposes verified product scopes, canonical records, route-only flags, and
    module/feature mappings for Phase 7 without accessing ChromaDB or embeddings.
    """

    def __init__(self, source_path: Optional[Path] = None) -> None:
        resolved = (
            source_path
            or os.getenv("UPTOSKILLS_COLLECTION_JSON")
            or os.getenv("RAG_KB_SOURCE_PATH")
            or _cfg.KB_SOURCE_PATH
        )
        self.source_path = Path(resolved)
        self.version: str = ""
        self.records_by_id: Dict[str, Dict[str, object]] = {}
        self.entries: List[CatalogEntry] = []
        self.patterns: List[ModulePatternSpec] = []
        self.product_relationships: Dict[str, Dict[str, object]] = {}
        self.internops_shared_components: List[Dict[str, object]] = []
        self._load()

    def _load(self) -> None:
        if not self.source_path.is_file():
            raise FileNotFoundError(
                f"Phase 6 canonical collection JSON not found at {self.source_path}. "
                "Set KB_SOURCE_PATH or UPTOSKILLS_COLLECTION_JSON."
            )
        raw = json.loads(self.source_path.read_text(encoding="utf-8"))
        self.version = str(raw.get("version", ""))
        self.product_relationships = dict(raw.get("product_relationships") or {})
        self.internops_shared_components = list(
            (raw.get("internops_navigation") or {}).get("shared_components") or []
        )

        for product in raw.get("products", []):
            pid = str(product.get("product_id", ""))
            domain = CANONICAL_PRODUCT_KEYS.get(pid)
            if domain is None:
                continue
            for record in product.get("records", []):
                rid = str(record.get("record_id", "")).strip()
                if not rid:
                    continue
                status = str(record.get("status", ""))
                v_level, route_only, interactions_pending = _derive_verification_flags(status)
                self.records_by_id[rid] = {
                    "record_id": rid,
                    "title": str(record.get("title", "")),
                    "domain": domain,
                    "product_name": CANONICAL_PRODUCT_NAMES[domain],
                    "module": record.get("module"),
                    "navigation_path": record.get("navigation_path") or [],
                    "status": status,
                    "verification_level": v_level,
                    "route_only": route_only,
                    "interactions_pending": interactions_pending,
                }

        # Validate configured module/feature patterns strictly against loaded record IDs.
        validated_patterns: List[ModulePatternSpec] = []
        for spec in _CANONICAL_PATTERNS:
            valid_ids = tuple(rid for rid in spec.record_ids if rid in self.records_by_id)
            if not valid_ids:
                continue
            validated_patterns.append(
                ModulePatternSpec(
                    module=spec.module,
                    feature=spec.feature,
                    domain=spec.domain,
                    record_ids=valid_ids,
                    strong_phrases=spec.strong_phrases,
                    supporting_phrases=spec.supporting_phrases,
                    disambiguates_domain=spec.disambiguates_domain,
                )
            )
        self.patterns = validated_patterns

        # Build public CatalogEntry summary per concrete single-domain spec
        for spec in validated_patterns:
            if spec.domain is None:
                continue
            first = self.records_by_id[spec.record_ids[0]]
            all_route_only = all(
                bool(self.records_by_id[rid]["route_only"]) for rid in spec.record_ids
            )
            any_ip = any(
                bool(self.records_by_id[rid]["interactions_pending"]) for rid in spec.record_ids
            )
            self.entries.append(
                CatalogEntry(
                    module=spec.module,
                    feature=spec.feature,
                    domain=spec.domain,
                    record_ids=list(spec.record_ids),
                    title=str(first["title"]),
                    route_only=all_route_only,
                    interactions_pending=any_ip,
                    verification_level="route_only" if all_route_only else "documented_ui",
                    keywords=list(spec.strong_phrases) + list(spec.supporting_phrases),
                )
            )

    def records_for_domain(
        self,
        record_ids: Iterable[str],
        domain: Optional[ProductDomain],
    ) -> List[str]:
        """Filters canonical record IDs by domain while preserving order."""
        out: List[str] = []
        for rid in record_ids:
            meta = self.records_by_id.get(rid)
            if meta is None:
                continue
            if domain is None or meta["domain"] == domain:
                out.append(rid)
        return out

    def route_only_status(self, record_ids: Iterable[str]) -> Optional[bool]:
        """
        Returns True only if all matched records are route-only, False if any has
        documented UI, or None if no canonical records matched.
        """
        recs = [self.records_by_id[rid] for rid in record_ids if rid in self.records_by_id]
        if not recs:
            return None
        return all(bool(r["route_only"]) for r in recs)

    def transition_record_ids(self, relation_key: str = "public_internship_to_internops") -> List[str]:
        """Returns canonical record IDs documented in product_relationships for a transition."""
        rel = self.product_relationships.get(relation_key) or {}
        candidates: List[str] = []
        from_rec = rel.get("from_record")
        if isinstance(from_rec, str) and from_rec in self.records_by_id:
            candidates.append(from_rec)
        dest_prod = rel.get("destination_product")
        if dest_prod == "INTERNOPS-PORTAL" and "INTERNOPS-PORTAL-001" in self.records_by_id:
            candidates.append("INTERNOPS-PORTAL-001")
        return candidates

    def unmapped_record_ids(self) -> List[str]:
        """Returns canonical record IDs in the collection not covered by any pattern."""
        mapped = {rid for spec in self.patterns for rid in spec.record_ids}
        return sorted(set(self.records_by_id.keys()) - mapped)
