"""
Phase 7 unit and integration tests: Query Understanding & Domain Classification.

Validates preprocessing, original query preservation, intent classification,
Student App vs. InternOps domain routing, catalog-grounded module/feature matching,
shared/ambiguous/conflicting query detection, route-only boundaries,
out-of-domain rejection, heuristic confidence thresholds (sourced from
backend.config), structured output contract, and strict Phase 7 isolation.
"""

import json
import sys
from pathlib import Path

import pytest

from backend import config as app_config
from backend.query import (
    KnowledgeCatalog,
    QueryAnalysisResult,
    QueryConfig,
    QueryUnderstandingEngine,
    analyze_query,
    preprocess_query,
)


@pytest.fixture(scope="module")
def engine() -> QueryUnderstandingEngine:
    """Shared Phase 7 engine backed by the canonical v0.4.0 JSON collection."""
    return QueryUnderstandingEngine()


# ======================================================================
# 1. Architectural isolation & single source of truth config
# ======================================================================


def test_phase7_does_not_import_chromadb_or_private_phase6():
    # Importing and using backend.query must stay independent of ChromaDB and
    # must not import private functions from backend.ingestion.knowledge_base.
    catalog_mod = sys.modules["backend.query.catalog"]
    understanding_mod = sys.modules["backend.query.understanding"]
    for mod in (catalog_mod, understanding_mod):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        assert "chromadb" not in src
        assert "sentence_transformers" not in src
        assert "knowledge_base" not in src


def test_config_is_single_source_of_truth(monkeypatch):
    monkeypatch.setattr(app_config, "QUERY_AMBIGUITY_MARGIN", 0.42)
    monkeypatch.setattr(app_config, "QUERY_OVERALL_CONFIDENCE_THRESHOLD", 0.77)

    cfg = QueryConfig()
    assert cfg.ambiguity_margin == pytest.approx(0.42)
    assert cfg.overall_confidence_threshold == pytest.approx(0.77)
    assert cfg.domain_confidence_threshold == pytest.approx(app_config.QUERY_DOMAIN_CONFIDENCE_THRESHOLD)
    assert cfg.intent_confidence_threshold == pytest.approx(app_config.QUERY_INTENT_CONFIDENCE_THRESHOLD)
    assert cfg.out_of_domain_threshold == pytest.approx(app_config.QUERY_OUT_OF_DOMAIN_THRESHOLD)


def test_catalog_loads_all_68_canonical_records_and_relationships():
    raw = json.loads(app_config.KB_SOURCE_PATH.read_text(encoding="utf-8"))
    cat = KnowledgeCatalog()
    assert cat.version == "0.4.0"
    assert len(cat.records_by_id) == 68
    stu = [r for r in cat.records_by_id.values() if r["domain"] == "student_app"]
    ops = [r for r in cat.records_by_id.values() if r["domain"] == "internops"]
    assert len(stu) == 51
    assert len(ops) == 17
    # Every canonical record in the Phase 6 JSON must be covered by catalog patterns
    assert cat.unmapped_record_ids() == []
    assert "INTERNOPS-PORTAL-001" in cat.records_by_id
    assert "UPT-HOME-001" in cat.records_by_id
    assert "UPT-DISCOVER-007" in cat.records_by_id
    # UPT-STUDENT-INTERNSHIPS-001 must NOT be treated as route_only
    assert cat.records_by_id["UPT-STUDENT-INTERNSHIPS-001"]["route_only"] is False
    assert cat.records_by_id["INTERNOPS-ATTENDANCE-001"]["route_only"] is True
    # Ground-truth JSON facts verified against source
    task_records_in_student = [
        r["record_id"] for r in stu if "task" in r["title"].lower()
    ]
    assert task_records_in_student == []
    shared_comps = raw["internops_navigation"]["shared_components"]
    assert any(c["component"] == "Skill Leagues panel" for c in shared_comps)
    assert cat.transition_record_ids("public_internship_to_internops") == [
        "UPT-DISCOVER-001",
        "INTERNOPS-PORTAL-001",
    ]


# ======================================================================
# 2. Preprocessing, normalization & original_query preservation
# ======================================================================


def test_query_normalization_and_original_query_preservation(engine):
    raw = "   \n  Where   can I\tsee   my assigned   InternOps\n\ntasks???  "
    res = engine.analyze(raw)

    assert res.original_query == raw
    assert res.normalized_query == "Where can I see my assigned InternOps tasks?"
    assert res.is_valid_query is True
    assert res.domain == "internops"
    assert res.module == "tasks"
    assert res.intent == "navigation"


@pytest.mark.parametrize(
    "bad_input, expected_original",
    [
        ("", ""),
        ("   \n\t   ", "   \n\t   "),
        ("??? !!! ---", "??? !!! ---"),
        (None, ""),
        (12345, "12345"),
    ],
)
def test_empty_and_invalid_query_handling(engine, bad_input, expected_original):
    res = engine.analyze(bad_input)

    assert res.original_query == expected_original
    assert res.normalized_query == ""
    assert res.is_valid_query is False
    assert res.is_in_domain is False
    assert res.domain is None
    assert res.module is None
    assert res.feature is None
    assert res.intent == "unknown"
    assert res.confidence == 0.0
    assert res.needs_clarification is True
    assert res.clarification_reason


def test_oversized_query_truncation_preserves_original_and_trailing_question(engine):
    long_q = "Where can I see my assigned InternOps tasks " + ("details " * 200)
    pre = preprocess_query(long_q, QueryConfig(max_length=120))
    assert pre.original_query == long_q
    assert len(pre.normalized_query) <= 120
    assert pre.was_truncated is True
    assert pre.is_valid is True

    trailing_proc = (
        "I was reading our college notice and semester guidelines "
        + ("context " * 150)
        + " How do I submit a request in InternOps?"
    )
    res_proc = engine.analyze(trailing_proc)
    assert res_proc.original_query == trailing_proc
    assert res_proc.signals["was_truncated"] is True
    assert len(res_proc.normalized_query) <= engine.config.max_length
    assert res_proc.is_in_domain is True
    assert res_proc.domain == "internops"
    assert res_proc.module == "requests"
    assert res_proc.intent == "procedural"
    assert res_proc.needs_clarification is False
    assert res_proc.candidate_record_ids == [
        "INTERNOPS-REQUESTS-001",
        "INTERNOPS-REQUEST-CREATION-001",
    ]

    trailing_nav = ("background notes " * 140) + " Where can I view my InternOps attendance?"
    res_nav = engine.analyze(trailing_nav)
    assert res_nav.original_query == trailing_nav
    assert res_nav.signals["was_truncated"] is True
    assert res_nav.is_in_domain is True
    assert res_nav.domain == "internops"
    assert res_nav.module == "attendance"
    assert res_nav.intent == "navigation"
    assert res_nav.needs_clarification is False
    assert res_nav.candidate_record_ids == ["INTERNOPS-ATTENDANCE-001"]


# ======================================================================
# 3. Domain classification (Student Application vs. InternOps)
# ======================================================================


@pytest.mark.parametrize(
    "query, expected_domain, expected_module, expected_records",
    [
        (
            "Where can I find my internships?",
            "student_app",
            "internships",
            ["UPT-STUDENT-INTERNSHIPS-001"],
        ),
        (
            "Tell me about internships on UpToSkills",
            "student_app",
            "internships",
            ["UPT-STUDENT-INTERNSHIPS-001", "UPT-JOBFLOW-001", "UPT-JOBS-001", "UPT-DISCOVER-001"],
        ),
        (
            "How do I download my league certificate?",
            "student_app",
            "leagues",
            ["UPT-SUPPORT-GUIDES-001", "UPT-LEAGUES-001", "UPT-STUDENT-CERTIFICATES-001"],
        ),
        (
            "What is the AI Practice Hub?",
            "student_app",
            "ai_practice_hub",
            ["UPT-AI-INTERVIEW-001", "UPT-AI-INTERVIEW-002", "UPT-AI-INTERVIEW-003", "UPT-AI-ASSESSMENT-001"],
        ),
        ("How do I buy AI interview credits?", "student_app", "ai_practice_hub", ["UPT-AI-INTERVIEW-003"]),
        ("How does UpToSkills Arena work?", "student_app", "arena", ["UPT-ARENA-001"]),
        ("Tell me about Hackathons on UpToSkills", "student_app", "events", ["UPT-COMPETE-003"]),
        ("How can I earn Aura quests rewards?", "student_app", "aura_quests", ["UPT-STUDENT-AURA-QUESTS-001"]),
        (
            "Compare UpToSkills Pro subscription plan",
            "student_app",
            "subscription",
            ["UPT-DISCOVER-004", "UPT-STUDENT-SUBSCRIPTION-001"],
        ),
        ("How does Refer & Earn work?", "student_app", "refer_earn", ["UPT-DISCOVER-002", "UPT-STUDENT-REFER-EARN-001"]),
        ("Where is Student Dashboard Onboarding?", "student_app", "onboarding", ["UPT-STUDENT-ONBOARDING-001"]),
        ("What FAQ categories are in the Help Center?", "student_app", "support", ["UPT-SUPPORT-FAQ-001"]),
        ("Where is the UpToSkills homepage global navigation?", "student_app", "home", ["UPT-HOME-001"]),
        ("What is in the Discover mega-menu?", "student_app", "discover", ["UPT-DISCOVER-007"]),
        ("How do I check my assigned tasks?", "internops", "tasks", ["INTERNOPS-TASKS-001"]),
        ("How can I view my InternOps attendance?", "internops", "attendance", ["INTERNOPS-ATTENDANCE-001"]),
        ("Where can I see my assigned InternOps tasks?", "internops", "tasks", ["INTERNOPS-TASKS-001"]),
        ("Show InternOps meetings schedule filters", "internops", "meetings", ["INTERNOPS-MEETINGS-001"]),
        ("What is on the InternOps Weekly Scorecard?", "internops", "ratings", ["INTERNOPS-RATINGS-001"]),
        ("What fields are in Create New Request form?", "internops", "requests", ["INTERNOPS-REQUEST-CREATION-001"]),
        ("What happens when I submit a request?", "internops", "requests", ["INTERNOPS-REQUESTS-001", "INTERNOPS-REQUEST-CREATION-001"]),
        ("Where can I view InternOps Notice Board?", "internops", "notice_board", ["INTERNOPS-NOTICE-BOARD-001"]),
        ("How do I revoke active sessions in InternOps?", "internops", "sessions", ["INTERNOPS-SESSIONS-001"]),
        ("What happens if I revoke all sessions in InternOps?", "internops", "sessions", ["INTERNOPS-SESSIONS-001"]),
        ("How do I view my certificates in InternOps?", "internops", "certificates", ["INTERNOPS-CERTIFICATES-001"]),
        ("How do I log in to the InternOps Portal?", "internops", "portal", ["INTERNOPS-PORTAL-001"]),
        (
            "Where can I view Skill Leagues panel in InternOps?",
            "internops",
            "leagues",
            [
                "INTERNOPS-DASHBOARD-001",
                "INTERNOPS-COMPLETION-FORM-001",
                "INTERNOPS-MEETINGS-001",
                "INTERNOPS-NOTICE-BOARD-001",
                "INTERNOPS-CERTIFICATES-001",
            ],
        ),
    ],
)
def test_domain_and_module_classification(
    engine, query, expected_domain, expected_module, expected_records
):
    res = engine.analyze(query)

    assert res.is_in_domain is True
    assert res.domain == expected_domain
    assert res.candidate_domains == [expected_domain]
    assert res.module == expected_module
    assert res.candidate_record_ids == expected_records
    assert res.needs_clarification is False
    assert res.clarification_reason is None
    assert res.domain_confidence >= engine.config.domain_confidence_threshold
    assert res.confidence >= engine.config.overall_confidence_threshold


# ======================================================================
# 4. Intent classification (all 5 categories)
# ======================================================================


@pytest.mark.parametrize(
    "query, expected_intent",
    [
        ("Where can I see my assigned tasks in InternOps?", "navigation"),
        ("Where can I find my internships?", "navigation"),
        ("How do I get to the Intern Portal from UpToSkills?", "navigation"),
        ("How do I get from Intern with UpToSkills to Intern Portal?", "navigation"),
        ("What is the AI Practice Hub?", "information"),
        ("Tell me about InternOps Notice Board categories", "information"),
        ("What filters are visible on My Internships?", "information"),
        ("What happens when I submit a request?", "information"),
        ("What happens if I revoke all sessions in InternOps?", "information"),
        ("How do I apply for an internship?", "procedural"),
        ("How do I create a new request in InternOps?", "procedural"),
        ("Steps to submit daily activity in InternOps", "procedural"),
        ("My dashboard is not loading.", "support"),
        ("I cannot open the Completion Form because it is locked", "support"),
        ("My InternOps certificate is missing", "support"),
        ("InternOps", "unknown"),
        ("hello there", "unknown"),
    ],
)
def test_intent_classification(engine, query, expected_intent):
    res = engine.analyze(query)
    assert res.intent == expected_intent
    if expected_intent == "unknown":
        assert res.needs_clarification is True
    else:
        assert res.intent_confidence >= engine.config.intent_confidence_threshold


# ======================================================================
# 5. Granular feature identification, unknown features & route-only checks
# ======================================================================


@pytest.mark.parametrize(
    "query, expected_module, expected_feature, expected_route_only",
    [
        ("Where can I see Daily Activity in InternOps?", "tasks", "daily_activity", False),
        ("Open Task History in InternOps", "tasks", "task_history", False),
        ("What is on the Task Workspace tab in InternOps?", "tasks", "task_workspace", False),
        ("Create New Request form fields", "requests", "create_new_request", False),
        ("Where can I see Weekly Scorecard in InternOps?", "ratings", "weekly_scorecard", False),
        ("Where is Jobflow Interns tab?", "internships", "jobflow", False),
        ("What is Startupthon 3.0?", "events", "startupthon", False),
        ("Where can I buy credits for AI Practice?", "ai_practice_hub", "buy_credits", True),
        ("Where is AI Assessment in Student Dashboard?", "ai_practice_hub", "ai_assessment", True),
        ("Where is My Internships page?", "internships", "my_internships", False),
        # Module-level query without sub-feature returns feature=None
        ("How can I view my InternOps attendance?", "attendance", None, True),
        ("Where is Student Dashboard Academics?", "academics", None, True),
        ("What is the AI Practice Hub?", "ai_practice_hub", None, False),
    ],
)
def test_feature_identification_and_route_only_metadata(
    engine, query, expected_module, expected_feature, expected_route_only
):
    res = engine.analyze(query)
    assert res.module == expected_module
    assert res.feature == expected_feature
    assert res.matched_record_route_only is expected_route_only


def test_route_only_record_never_invents_undocumented_features(engine):
    # Attendance is a route-only record (INTERNOPS-ATTENDANCE-001): Phase 7 must not
    # claim specific sub-features like CSV export or calendar picker exist.
    res = engine.analyze("How do I export my monthly attendance calendar CSV in InternOps?")
    assert res.domain == "internops"
    assert res.module == "attendance"
    assert res.feature is None
    assert res.matched_record_route_only is True
    assert res.candidate_record_ids == ["INTERNOPS-ATTENDANCE-001"]


# ======================================================================
# 6. Ambiguity, shared modules & conflicting product indicators
# ======================================================================


@pytest.mark.parametrize(
    "query, expected_intent, expected_module, expected_cands, expected_records",
    [
        (
            "Where can I see my tasks?",
            "navigation",
            "tasks",
            ["internops"],
            ["INTERNOPS-TASKS-001"],
        ),
        (
            "Where can I view Skill Leagues panel?",
            "navigation",
            "leagues",
            ["internops", "student_app"],
            [
                "INTERNOPS-DASHBOARD-001",
                "INTERNOPS-COMPLETION-FORM-001",
                "INTERNOPS-MEETINGS-001",
                "INTERNOPS-NOTICE-BOARD-001",
                "INTERNOPS-CERTIFICATES-001",
                "UPT-LEAGUES-001",
                "UPT-STUDENT-LEAGUES-001",
            ],
        ),
        (
            "Where can I download my certificates?",
            "navigation",
            "certificates",
            ["student_app", "internops"],
            [
                "UPT-STUDENT-CERTIFICATES-001",
                "UPT-COMPETE-003",
                "UPT-SUPPORT-GUIDES-001",
                "INTERNOPS-CERTIFICATES-001",
            ],
        ),
        (
            "Where are my notifications?",
            "navigation",
            "notifications",
            ["student_app", "internops"],
            ["UPT-NOTIFICATIONS-001", "INTERNOPS-NOTIFICATIONS-001"],
        ),
        (
            "My dashboard is not loading.",
            "support",
            "dashboard",
            ["student_app", "internops"],
            ["UPT-STUDENT-DASHBOARD-001", "INTERNOPS-DASHBOARD-001"],
        ),
        (
            "Where can I check my profile?",
            "navigation",
            "profile",
            ["student_app", "internops"],
            ["UPT-ACCOUNT-MENU-001", "INTERNOPS-PROFILE-001"],
        ),
        (
            "Where are my certificates?",
            "navigation",
            "certificates",
            ["student_app", "internops"],
            [
                "UPT-STUDENT-CERTIFICATES-001",
                "UPT-COMPETE-003",
                "UPT-SUPPORT-GUIDES-001",
                "INTERNOPS-CERTIFICATES-001",
            ],
        ),
        (
            "Tell me about Communities",
            "information",
            "community",
            ["student_app", "internops"],
            ["UPT-COMMUNITY-001", "INTERNOPS-SOCIAL-COMMUNITIES-001"],
        ),
    ],
)
def test_ambiguous_and_shared_module_queries_request_clarification(
    engine, query, expected_intent, expected_module, expected_cands, expected_records
):
    res = engine.analyze(query)

    assert res.is_in_domain is True
    assert res.domain is None
    assert res.module == expected_module
    assert res.intent == expected_intent
    assert res.needs_clarification is True
    assert res.clarification_reason
    assert res.candidate_domains == expected_cands
    assert res.candidate_record_ids == expected_records


def test_tasks_never_claims_student_app_exists(engine):
    res = engine.analyze("Where can I see my tasks?")
    assert res.is_in_domain is True
    assert res.domain is None
    assert res.module == "tasks"
    assert res.intent == "navigation"
    assert res.needs_clarification is True
    assert res.candidate_domains == ["internops"]
    assert res.candidate_record_ids == ["INTERNOPS-TASKS-001"]
    assert "both" not in (res.clarification_reason or "").lower()
    assert "internops portal" in (res.clarification_reason or "").lower()
    assert res.clarification_questions == [
        "Are you asking about the Tasks workspace in the InternOps Portal?"
    ]


def test_skill_leagues_panel_distinction_and_certificate_download_honesty(engine):
    panel = engine.analyze("Where can I view Skill Leagues panel?")
    assert panel.is_in_domain is True
    assert panel.domain is None
    assert panel.module == "leagues"
    assert panel.intent == "navigation"
    assert panel.needs_clarification is True
    assert panel.candidate_domains == ["internops", "student_app"]
    assert "INTERNOPS-DASHBOARD-001" in panel.candidate_record_ids
    assert "UPT-LEAGUES-001" in panel.candidate_record_ids
    assert "shared ui component" in (panel.clarification_reason or "").lower()

    cert_dl = engine.analyze("Where can I download my certificates?")
    assert cert_dl.is_in_domain is True
    assert cert_dl.domain is None
    assert cert_dl.module == "certificates"
    assert cert_dl.intent == "navigation"
    assert cert_dl.needs_clarification is True
    assert cert_dl.candidate_domains == ["student_app", "internops"]
    assert "not documented" in (cert_dl.clarification_reason or "").lower()


@pytest.mark.parametrize(
    "query, expected_module, expected_records",
    [
        (
            "How do I get to Intern Portal from the public website?",
            "portal",
            ["UPT-DISCOVER-001", "INTERNOPS-PORTAL-001"],
        ),
        (
            "How do I get to the Intern Portal from UpToSkills?",
            "portal",
            ["UPT-DISCOVER-001", "INTERNOPS-PORTAL-001"],
        ),
        (
            "How do I get from Intern with UpToSkills to Intern Portal?",
            "internships",
            [
                "UPT-DISCOVER-001",
                "INTERNOPS-PORTAL-001",
                "UPT-STUDENT-INTERNSHIPS-001",
                "UPT-JOBFLOW-001",
                "UPT-JOBS-001",
            ],
        ),
    ],
)
def test_cross_product_transition_preserves_relationship_records(
    engine, query, expected_module, expected_records
):
    res = engine.analyze(query)
    assert res.is_in_domain is True
    assert res.domain is None
    assert res.module == expected_module
    assert res.intent == "navigation"
    assert res.needs_clarification is False
    assert res.clarification_reason is None
    assert res.candidate_domains == ["student_app", "internops"]
    assert res.candidate_record_ids == expected_records
    assert res.signals["relation_kind"] == "cross_product_transition"
    assert res.confidence >= engine.config.overall_confidence_threshold


@pytest.mark.parametrize(
    "query, expected_module, expected_records",
    [
        (
            "Compare Student Dashboard and InternOps Dashboard",
            "dashboard",
            ["UPT-STUDENT-DASHBOARD-001", "INTERNOPS-DASHBOARD-001"],
        ),
        (
            "What is the difference between Student Application notifications and InternOps notifications?",
            "notifications",
            ["UPT-NOTIFICATIONS-001", "INTERNOPS-NOTIFICATIONS-001"],
        ),
        (
            "Compare InternOps Tasks vs Student Application My Internships",
            None,
            ["UPT-STUDENT-INTERNSHIPS-001", "INTERNOPS-TASKS-001"],
        ),
        (
            "Compare UpToSkills Student Application and InternOps Portal",
            None,
            ["INTERNOPS-PORTAL-001", "UPT-HOME-001"],
        ),
        (
            "Compare Help Center guides and InternOps Notice Board",
            None,
            ["UPT-SUPPORT-GUIDES-001", "INTERNOPS-NOTICE-BOARD-001"],
        ),
        (
            "Compare Skill Leagues panel in InternOps and Student Application Leagues",
            "leagues",
            [
                "INTERNOPS-DASHBOARD-001",
                "INTERNOPS-COMPLETION-FORM-001",
                "INTERNOPS-MEETINGS-001",
                "INTERNOPS-NOTICE-BOARD-001",
                "INTERNOPS-CERTIFICATES-001",
                "UPT-LEAGUES-001",
                "UPT-STUDENT-LEAGUES-001",
            ],
        ),
    ],
)
def test_comparison_queries_preserve_all_candidate_records(
    engine, query, expected_module, expected_records
):
    res = engine.analyze(query)
    assert res.is_in_domain is True
    assert res.domain is None
    assert res.module == expected_module
    assert res.intent == "information"
    assert res.needs_clarification is False
    assert res.clarification_reason is None
    assert res.candidate_domains == ["student_app", "internops"]
    assert res.candidate_record_ids == expected_records
    assert res.signals["relation_kind"] == "cross_product_comparison"
    assert res.confidence >= engine.config.overall_confidence_threshold


def test_same_domain_multi_module_comparison_preserves_all_records(engine):
    res = engine.analyze("Compare Student Dashboard and My Certificates")
    assert res.is_in_domain is True
    assert res.domain == "student_app"
    assert res.module is None
    assert res.intent == "information"
    assert res.needs_clarification is False
    assert res.candidate_domains == ["student_app"]
    assert res.candidate_record_ids == [
        "UPT-STUDENT-CERTIFICATES-001",
        "UPT-COMPETE-003",
        "UPT-SUPPORT-GUIDES-001",
        "UPT-STUDENT-DASHBOARD-001",
    ]
    assert res.confidence >= engine.config.overall_confidence_threshold


def test_singular_request_and_python_requests_isolation(engine):
    req_res = engine.analyze("What happens when a request is submitted?")
    assert req_res.is_in_domain is True
    assert req_res.module == "requests"
    assert req_res.intent == "information"
    assert req_res.candidate_record_ids == [
        "INTERNOPS-REQUESTS-001",
        "INTERNOPS-REQUEST-CREATION-001",
    ]

    py_ood = engine.analyze("How do I use Python requests?")
    assert py_ood.is_in_domain is False
    assert py_ood.module is None
    assert py_ood.candidate_record_ids == []

    py_anchored = engine.analyze("Can I use Python requests with InternOps?")
    assert py_anchored.is_in_domain is True
    assert py_anchored.domain == "internops"
    assert py_anchored.module is None
    assert py_anchored.candidate_record_ids == []


@pytest.mark.parametrize(
    "query, expected_module, expected_records",
    [
        (
            "In Student Application how do I check InternOps notifications?",
            "notifications",
            ["UPT-NOTIFICATIONS-001", "INTERNOPS-NOTIFICATIONS-001"],
        ),
        (
            "Where is My Attendance inside the Student Application?",
            "attendance",
            ["INTERNOPS-ATTENDANCE-001"],
        ),
        (
            "How do I open My Internships inside InternOps portal?",
            "internships",
            ["UPT-STUDENT-INTERNSHIPS-001", "INTERNOPS-PORTAL-001"],
        ),
    ],
)
def test_conflicting_product_indicators_trigger_clarification(
    engine, query, expected_module, expected_records
):
    res = engine.analyze(query)

    assert res.is_in_domain is True
    assert res.domain is None
    assert res.module == expected_module
    assert res.candidate_domains == ["student_app", "internops"]
    assert res.candidate_record_ids == expected_records
    assert res.needs_clarification is True
    assert res.signals["relation_kind"] == "product_conflict"
    assert "both" in (res.clarification_reason or "").lower()


# ======================================================================
# 7. Out-of-domain queries & low-confidence handling
# ======================================================================


@pytest.mark.parametrize(
    "query",
    [
        "What is the capital of Japan?",
        "Give me a recipe for chocolate cake",
        "Who won the cricket world cup final?",
        "Weather forecast for Paris tomorrow",
        "How do you solve quadratic equations?",
        "Explain photosynthesis",
        "How do I tie a tie?",
        "Where can I buy groceries?",
        "What is Python?",
        "My phone is not loading",
        "My tasks in Jira are blocked",
        "Why are my Slack notifications muted?",
        "How do I use Python requests?",
    ],
)
def test_out_of_domain_queries_are_rejected(engine, query):
    res = engine.analyze(query)

    assert res.is_in_domain is False
    assert res.domain is None
    assert res.module is None
    assert res.feature is None
    assert res.candidate_domains == []
    assert res.candidate_record_ids == []
    assert res.domain_confidence == 0.0
    assert res.confidence == 0.0
    assert res.needs_clarification is False


def test_generic_apply_and_external_with_uptoskills_brand_anchor(engine):
    apply_res = engine.analyze("Where can I apply?")
    assert apply_res.is_in_domain is True
    assert apply_res.domain is None
    assert apply_res.intent == "navigation"
    assert apply_res.needs_clarification is True
    assert apply_res.candidate_domains == ["student_app"]
    assert apply_res.candidate_record_ids == [
        "UPT-JOBFLOW-001",
        "UPT-DISCOVER-001",
        "UPT-COMPETE-003",
        "UPT-DISCOVER-003",
    ]

    anchored = engine.analyze("Can I connect GitHub to UpToSkills AI Resume Builder?")
    assert anchored.is_in_domain is True
    assert anchored.domain == "student_app"
    assert anchored.module == "ai_resume_builder"
    assert anchored.intent == "procedural"
    assert anchored.needs_clarification is False
    assert anchored.candidate_record_ids == ["UPT-DISCOVER-005"]


def test_shorthand_and_request_lookup_queries(engine):
    r1 = engine.analyze("Student Application My Internships filters and layout")
    assert r1.domain == "student_app"
    assert r1.module == "internships"
    assert r1.feature == "my_internships"
    assert r1.intent == "information"
    assert r1.needs_clarification is False

    r2 = engine.analyze("How do I submit my portal request in InternOps?")
    assert r2.domain == "internops"
    assert r2.module == "requests"
    assert r2.intent == "procedural"
    assert r2.needs_clarification is False


def test_unclear_platform_query_not_misclassified_as_out_of_domain(engine):
    res = engine.analyze("My dashboard is not working properly")
    assert res.is_in_domain is True
    assert res.needs_clarification is True

    vague = engine.analyze("Help me with UpToSkills")
    assert vague.is_in_domain is True
    assert vague.needs_clarification is True
    assert vague.confidence < engine.config.overall_confidence_threshold


def test_low_confidence_threshold_override_triggers_clarification():
    strict = QueryUnderstandingEngine(config=QueryConfig(overall_confidence_threshold=0.99))
    res = strict.analyze("Where can I find my internships?")
    assert res.needs_clarification is True
    assert res.confidence < 0.99


# ======================================================================
# 8. Structured output schema contract & convenience entry point
# ======================================================================


REQUIRED_KEYS = {
    "original_query",
    "normalized_query",
    "domain",
    "product_name",
    "module",
    "feature",
    "intent",
    "confidence",
    "domain_confidence",
    "intent_confidence",
    "module_confidence",
    "is_in_domain",
    "is_valid_query",
    "needs_clarification",
    "clarification_reason",
    "clarification_questions",
    "candidate_domains",
    "candidate_record_ids",
    "matched_record_route_only",
    "signals",
}


def test_structured_output_contract_and_json_serializability():
    res = analyze_query("Where can I see my assigned tasks in InternOps?")
    assert isinstance(res, QueryAnalysisResult)

    payload = res.to_dict()
    assert REQUIRED_KEYS <= set(payload.keys())
    assert payload["original_query"] == "Where can I see my assigned tasks in InternOps?"
    assert payload["normalized_query"] == "Where can I see my assigned tasks in InternOps?"
    assert payload["domain"] == "internops"
    assert payload["product_name"] == "InternOps Portal"
    assert payload["module"] == "tasks"
    assert payload["feature"] is None
    assert payload["intent"] == "navigation"
    assert 0.0 <= payload["confidence"] <= 1.0
    assert 0.0 <= payload["domain_confidence"] <= 1.0
    assert 0.0 <= payload["intent_confidence"] <= 1.0
    assert payload["is_in_domain"] is True
    assert payload["needs_clarification"] is False
    assert payload["clarification_reason"] is None
    assert payload["signals"]["scoring_type"] == "heuristic_routing_score"

    # Must serialize cleanly to JSON without custom encoders
    serialized = json.dumps(payload)
    assert "internops" in serialized


# ======================================================================
# 9. Stage 2B (DEF-03): Attendance & shorthand natural-language handling
# ======================================================================


@pytest.mark.parametrize(
    "query,expected_intents",
    [
        ("How can I check my attendance?", {"procedural", "navigation"}),
        ("Where is my attendance?", {"navigation"}),
        ("Show my attendance details.", {"navigation", "information"}),
        ("Attendance in InternOps?", {"information", "navigation"}),
        ("My attendance.", {"information", "navigation"}),
    ],
)
def test_stage2b_def03_attendance_lookup_and_shorthand(engine, query, expected_intents):
    res = engine.analyze(query)
    assert res.is_in_domain is True
    assert res.domain == "internops"
    assert res.product_name == "InternOps Portal"
    assert res.module == "attendance"
    assert res.intent in expected_intents
    assert res.needs_clarification is False
    assert "INTERNOPS-ATTENDANCE-001" in res.candidate_record_ids
    assert res.matched_record_route_only is True


@pytest.mark.parametrize(
    "query",
    [
        "How many days have I attended?",
        "What is my attendance percentage?",
        "My attendance count",
    ],
)
def test_stage2b_def03_personal_attendance_data_vs_navigation(engine, query):
    res = engine.analyze(query)
    assert res.is_in_domain is True
    assert res.domain == "internops"
    assert res.module == "attendance"
    assert res.needs_clarification is True
    assert res.matched_record_route_only is True
    assert "INTERNOPS-ATTENDANCE-001" in res.candidate_record_ids
    assert res.signals.get("relation_kind") == "personal_data_request"
    assert "personal attendance" in (res.clarification_reason or "").lower()


# ======================================================================
# 10. Stage 4B Phase 7 Remediation: multi-clause intents, plurals & scoping
# ======================================================================


@pytest.mark.parametrize(
    "query, expected_domain, expected_module, expected_intent, expected_records",
    [
        # BMK-DF-02: long pre-verb subject phrase + "apply" verb
        (
            "What monthly cash prizes, weekly rewards, and eligibility rules apply to the Elite Pro Leaderboard?",
            "student_app",
            "leagues",
            "information",
            ["UPT-LEAGUES-003"],
        ),
        # BMK-DF-04: "appear" factual verb
        (
            "What summary cards and subtabs appear on Personal My Ratings in InternOps?",
            "internops",
            "ratings",
            "information",
            ["INTERNOPS-RATINGS-001"],
        ),
        # BMK-MS-03: plural catalog match ("AI Mock Interviews")
        (
            "What setup options and four-step flow are documented for UpToSkills AI Mock Interviews?",
            "student_app",
            "ai_practice_hub",
            "information",
            ["UPT-AI-INTERVIEW-001", "UPT-AI-INTERVIEW-002"],
        ),
        # BMK-MS-04: third-person procedural role ("how can an intern...") + ", and what does..."
        (
            "How can an intern view and revoke signed-in devices in InternOps, and what does revoking all sessions do?",
            "internops",
            "sessions",
            "procedural",
            ["INTERNOPS-SESSIONS-001"],
        ),
        # BMK-UN-02: long noun phrase + "must" verb reaches retrieval instead of Phase 7 block
        (
            "What exact documents and verification forms must I submit inside Student Dashboard Onboarding before Day 1?",
            "student_app",
            "onboarding",
            "information",
            ["UPT-STUDENT-ONBOARDING-001"],
        ),
    ],
)
def test_stage4b_phase7_multi_clause_verbs_plurals_and_long_queries(
    engine,
    query,
    expected_domain,
    expected_module,
    expected_intent,
    expected_records,
):
    res = engine.analyze(query)
    assert res.is_in_domain is True
    assert res.domain == expected_domain
    assert res.module == expected_module
    assert res.intent == expected_intent
    assert res.needs_clarification is False
    assert res.candidate_record_ids == expected_records
    assert res.confidence >= engine.config.overall_confidence_threshold


def test_stage4b_phase7_plural_variants_and_unambiguous_long_lookup(engine):
    # Plural forms of assessments & subscription aliases resolve cleanly
    assess = engine.analyze("Where can I find AI assessments in Student Dashboard?")
    assert assess.domain == "student_app"
    assert assess.module == "ai_practice_hub"
    assert assess.candidate_record_ids == ["UPT-AI-ASSESSMENT-001"]
    assert assess.needs_clarification is False

    # Long (>7 token) lookup without wh-question syntax still avoids false clarification
    # when domain & catalog module are unambiguously resolved.
    long_lookup = engine.analyze(
        "List the complete Elite Pro leaderboard prizes and weekly reward tiers for active members."
    )
    assert long_lookup.is_in_domain is True
    assert long_lookup.domain == "student_app"
    assert long_lookup.module == "leagues"
    assert long_lookup.needs_clarification is False
    assert long_lookup.candidate_record_ids == ["UPT-LEAGUES-003"]


def test_stage4b_phase7_generic_platform_vocab_unscoped_vs_genuine_ambiguity(engine):
    # BMK-UN-03: generic "intern" with zero product/module signals & clear factual question
    # must NOT establish a resolved domain and must proceed to Phase 8/9 evidence evaluation.
    unscoped = engine.analyze(
        "What is the exact monthly stipend paid to a Backend Development Intern and on what day of the month is payroll processed?"
    )
    assert unscoped.is_in_domain is True
    assert unscoped.domain is None
    assert unscoped.module is None
    assert unscoped.domain_confidence == 0.0
    assert unscoped.intent == "information"
    assert unscoped.needs_clarification is False
    assert unscoped.candidate_domains == []
    assert unscoped.candidate_record_ids == []
    assert unscoped.signals.get("relation_kind") == "unscoped_platform_query"

    # Genuine ambiguity (BMK-AMB-01..04 and underspecified fragments) MUST remain clarification_required.
    for amb_q in (
        "Where can I view Skill Leagues?",
        "Where do I check notifications?",
        "How do I apply?",
        "How many days have I been present and what is my attendance percentage?",
        "Help me with UpToSkills",
        "InternOps",
    ):
        amb_res = engine.analyze(amb_q)
        assert amb_res.needs_clarification is True, f"Expected clarification for: {amb_q}"


# ======================================================================
# 11. Stage 4B Retrieval Coverage: secondary modules & support/guides routing
# ======================================================================


def test_stage4b_secondary_module_preservation_and_support_routing(engine):
    # BMK-FAQ-03: "help center hub" + "contact uptoskills support" must not be overridden
    # by 1-word "guides", and module resolves to "support" with all target record groups.
    faq03 = engine.analyze(
        "How many guides and answers are in the Help Center Hub, and how can users contact UpToSkills Support?"
    )
    assert faq03.domain == "student_app"
    assert faq03.module == "support"
    assert faq03.feature is None
    assert "UPT-SUPPORT-HUB-001" in faq03.candidate_record_ids
    assert "UPT-SUPPORT-002" in faq03.candidate_record_ids
    assert faq03.candidate_record_ids.index("UPT-SUPPORT-002") < faq03.candidate_record_ids.index("UPT-SUPPORT-GUIDES-001")
    assert len(faq03.signals["candidate_record_groups"]) >= 2

    # Contextual FAQ categories inside Help Center must STILL preserve UPT-SUPPORT-FAQ-001 only.
    faq_cats = engine.analyze("What FAQ categories are in the Help Center?")
    assert faq_cats.module == "support"
    assert faq_cats.feature == "faq"
    assert faq_cats.candidate_record_ids == ["UPT-SUPPORT-FAQ-001"]

    # BMK-ME-03: non-"compare" multi-feature internship question preserves all 3 records
    # while dropping the generic "Student Dashboard" container fallback.
    me03 = engine.analyze(
        "How do Intern with UptoSkills, Jobflow Interns tab, and Student Dashboard My Internships serve different stages of finding and tracking internships?"
    )
    assert me03.domain == "student_app"
    assert me03.module == "internships"
    assert set(["UPT-DISCOVER-001", "UPT-JOBFLOW-001", "UPT-STUDENT-INTERNSHIPS-001"]) <= set(me03.candidate_record_ids)
    assert "UPT-STUDENT-DASHBOARD-001" not in me03.candidate_record_ids

    # BMK-ME-01: cross-product portal workspace comparison includes both Portal and Dashboard workspace.
    me01 = engine.analyze(
        "Compare the public UpToSkills website navigation with the authenticated InternOps Portal workspace."
    )
    assert me01.signals["relation_kind"] == "cross_product_comparison"
    assert {"INTERNOPS-PORTAL-001", "INTERNOPS-DASHBOARD-001", "UPT-HOME-001"} <= set(me01.candidate_record_ids)

    # Secondary distinct non-container module cues (e.g. BMK-IO-03, BMK-FAQ-04) are preserved cleanly.
    io03 = engine.analyze("Where do InternOps announcements on the Notice Board and My Certificates appear?")
    assert io03.domain == "internops"
    assert {"INTERNOPS-NOTICE-BOARD-001", "INTERNOPS-CERTIFICATES-001"} <= set(io03.candidate_record_ids)

    faq04 = engine.analyze(
        "What does UpToSkills say about the cost of the first AI interview, Early Bird Pro pricing, and extra credits?"
    )
    assert faq04.domain == "student_app"
    assert {"UPT-DISCOVER-004", "UPT-AI-INTERVIEW-001", "UPT-AI-INTERVIEW-003"} <= set(faq04.candidate_record_ids)


# ======================================================================
# 12. Change 2: Reward Queries, Typos/Informal Wording & Non-Premature Routing
# ======================================================================


def test_reward_and_monthly_winner_queries_route_without_premature_clarification(engine):
    q1 = engine.analyze("What reward do I get if I become monthly winner?")
    assert q1.is_in_domain is True
    assert q1.domain == "student_app"
    assert q1.module == "leagues"
    assert q1.intent == "information"
    assert q1.needs_clarification is False
    assert {"UPT-LEAGUES-002", "UPT-LEAGUES-003"} <= set(q1.candidate_record_ids)

    q2 = engine.analyze("Where can I find information about monthly winners and their rewards?")
    assert q2.is_in_domain is True
    assert q2.domain == "student_app"
    assert q2.module == "leagues"
    assert q2.intent == "navigation"
    assert q2.needs_clarification is False
    assert {"UPT-LEAGUES-002", "UPT-LEAGUES-003"} <= set(q2.candidate_record_ids)

    q3 = engine.analyze(
        "What rewards do I get after completing daily Arena, Leagues, Interviews and other activities?"
    )
    assert q3.is_in_domain is True
    assert q3.domain == "student_app"
    assert q3.intent == "information"
    assert q3.needs_clarification is False
    assert "UPT-ARENA-001" in q3.candidate_record_ids
    assert any(rid.startswith("UPT-LEAGUES-") for rid in q3.candidate_record_ids)

    xp_arena = engine.analyze("How much XP can I earn daily in Arena?")
    assert xp_arena.is_in_domain is True
    assert xp_arena.domain == "student_app"
    assert xp_arena.module == "arena"
    assert xp_arena.needs_clarification is False
    assert "UPT-ARENA-001" in xp_arena.candidate_record_ids

    aura_redeem = engine.analyze("How do I redeem Aura or XP rewards?")
    assert aura_redeem.is_in_domain is True
    assert aura_redeem.domain == "student_app"
    assert aura_redeem.module == "aura_quests"
    assert aura_redeem.intent == "procedural"
    assert aura_redeem.needs_clarification is False
    assert "UPT-STUDENT-AURA-QUESTS-001" in aura_redeem.candidate_record_ids

    unverified_cto = engine.analyze("What is the reward for becoming CTO of UpToSkills?")
    assert unverified_cto.is_in_domain is True
    assert unverified_cto.intent == "information"
    assert unverified_cto.needs_clarification is False


def test_misspelled_and_informal_queries_normalize_and_route(engine):
    raw_winner = "wat reward i get if i become montly winer"
    res_winner = engine.analyze(raw_winner)
    assert res_winner.original_query == raw_winner
    assert res_winner.normalized_query == "what reward i get if i become monthly winner"
    assert res_winner.is_in_domain is True
    assert res_winner.domain == "student_app"
    assert res_winner.intent == "information"
    assert res_winner.needs_clarification is False
    assert {"UPT-LEAGUES-002", "UPT-LEAGUES-003"} <= set(res_winner.candidate_record_ids)

    raw_mixed = "do i get aura or xp for mock intervew and daily league?"
    res_mixed = engine.analyze(raw_mixed)
    assert res_mixed.original_query == raw_mixed
    assert res_mixed.normalized_query == "do i get aura or xp for mock interview and daily league?"
    assert res_mixed.is_in_domain is True
    assert res_mixed.domain == "student_app"
    assert res_mixed.intent == "information"
    assert res_mixed.needs_clarification is False
    assert "UPT-AI-INTERVIEW-001" in res_mixed.candidate_record_ids
    assert any(rid.startswith("UPT-LEAGUES-") for rid in res_mixed.candidate_record_ids)

    raw_space = "rewards on up to skills"
    pre_space = preprocess_query(raw_space)
    assert pre_space.original_query == raw_space
    assert pre_space.normalized_query == "rewards on UpToSkills"
