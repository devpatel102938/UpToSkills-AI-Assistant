"""
Configuration, scope rules, and curated QA test prompts for the standalone
UpToSkills AI Assistant Streamlit QA prototype.

Contains NO backend RAG imports, NO direct LLM SDK imports, and NO secret keys.
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

APP_TITLE = "UpToSkills AI Assistant"
APP_DESCRIPTION = "Ask questions about UpToSkills and its platform."
PROTOTYPE_LABEL = "Temporary QA Prototype (Detachable)"
DEVELOPMENT_MODE_BANNER = (
    "DEVELOPMENT QA MODE: Each message runs independently against the configured "
    "RAG backend. Chat history stays in local Streamlit session state only."
)

WELCOME_MESSAGE = (
    "Welcome to the **UpToSkills AI Assistant QA Prototype**. Ask any question about "
    "the Student Application, InternOps Portal, internships, assessments, or platform "
    "navigation—or pick a sample question below to inspect grounded answers, citations, "
    "limitations, and provider routing metadata."
)

DEFAULT_TOP_K = int(os.getenv("QA_PROTO_DEFAULT_TOP_K", "5"))
DEFAULT_ADAPTER_MODE = os.getenv("QA_PROTO_ADAPTER_MODE", "local").strip().lower()
HTTP_API_BASE_URL = os.getenv("QA_PROTO_HTTP_BASE_URL", "").strip()
HTTP_TIMEOUT_SECONDS = float(os.getenv("QA_PROTO_HTTP_TIMEOUT", "45.0"))

# Scopes exposed cleanly based on verified backend capabilities without forged auth
ENABLED_SCOPES: List[Tuple[str, str]] = [
    (
        "platform_knowledge_base",
        "Curated Platform Knowledge Base (Student App + InternOps, 68 records)",
    ),
    (
        "auto",
        "Auto Scope (Platform KB; upload-targeted phrasing enforces auth fail-closed)",
    ),
]

DISABLED_SCOPE_REASONS: Dict[str, str] = {
    "uploaded_documents": (
        "Disabled in temporary QA UI: Phase 8 requires a server-sealed TrustedAuthContext "
        "from MongoDB/JWT middleware, which is not yet wired."
    ),
    "hybrid": (
        "Disabled in temporary QA UI: Hybrid retrieval includes user-uploaded documents "
        "and requires a verified TrustedAuthContext."
    ),
}

LIMITATIONS_SUMMARY: List[str] = [
    "No backend conversation memory: every question runs independently; displayed messages live only in Streamlit session state.",
    "No production user login yet: private uploaded_documents and hybrid scopes require future MongoDB/JWT TrustedAuthContext integration.",
    "Curated KB verification bounds apply: route_only and interactions_pending records disclose documented routes without inventing untested UI controls.",
    "Architecture pending decisions: database ownership boundaries (MongoDB vs SQLite) and JWT/session issuer integration remain open.",
]

# 10 sample QA questions matching Section 6 categories (real platform prompts)
SAMPLE_QUESTIONS: List[Dict[str, str]] = [
    {
        "category": "1. Platform Navigation",
        "label": "Navigate from public website to Intern Portal",
        "query": "How do I get to Intern Portal from the public website?",
    },
    {
        "category": "2. Student Dashboard",
        "label": "Student Dashboard overview & modules",
        "query": "What features are available in the Student Dashboard?",
    },
    {
        "category": "3. Internships",
        "label": "Find & apply for internships",
        "query": "How do I apply for an internship on UpToSkills?",
    },
    {
        "category": "4. InternOps Tasks",
        "label": "InternOps Tasks workspace & subtabs",
        "query": "Where can I find my assigned tasks in InternOps?",
    },
    {
        "category": "5. Assessments & Learning",
        "label": "AI Practice Interview & Assessment overview",
        "query": "What is AI Practice Hub and AI Assessment?",
    },
    {
        "category": "6. Multi-Section KB",
        "label": "Compare Student Dashboard and InternOps Dashboard",
        "query": "Compare Student Dashboard and InternOps Dashboard.",
    },
    {
        "category": "7. Insufficient Evidence",
        "label": "Unverified enterprise subscription fee question",
        "query": "What is the exact INR penalty fee for cancelling a corporate enterprise subscription early?",
    },
    {
        "category": "8. Ambiguous Question",
        "label": "Skill Leagues (Student App vs InternOps panel)",
        "query": "Where can I view Skill Leagues?",
    },
    {
        "category": "9. Out of Domain",
        "label": "Jira and Slack integration (external tools)",
        "query": "How do I configure Jira issue webhooks inside Slack?",
    },
    {
        "category": "10. Limitations / Conflicts",
        "label": "InternOps My Attendance (route-only documentation)",
        "query": "What does the InternOps attendance page document?",
    },
]
