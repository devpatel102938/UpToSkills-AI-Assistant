"""
Runtime settings for Phase 12 guardrails (all overridable through environment variables).

Nothing here touches `backend/config.py`, so the guardrails can be merged without
conflicting with other phases.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import FrozenSet

_BACKEND_DIR = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class GuardrailConfig:
    """Immutable guardrail settings. Build with `GuardrailConfig.from_env()`."""

    enabled: bool = True
    max_query_chars: int = 2000
    # Hard wall-clock cap for one full RAG run (0 disables). Matrix finding DEF-07 saw >80s.
    pipeline_timeout_s: float = 60.0
    # Answers marked answered/answered_with_limitations must carry a verified citation.
    require_citations: bool = True
    # Append a "forward to HR/support" offer when the assistant cannot answer.
    offer_escalation_on_uncertainty: bool = True
    escalation_db_path: Path = _BACKEND_DIR / "storage" / "escalations.db"
    # Roles allowed to review/update tickets (SRS D-06 still open; `admin` is canonical today).
    hr_review_roles: FrozenSet[str] = frozenset({"admin"})
    # Max tickets one user/contact may open per hour (abuse control).
    max_tickets_per_hour: int = 5
    help_center_url: str = "https://uptoskills.com/help"

    @classmethod
    def from_env(cls) -> "GuardrailConfig":
        roles_raw = os.getenv("GUARDRAILS_HR_REVIEW_ROLES", "admin")
        roles = frozenset(r.strip().lower() for r in roles_raw.split(",") if r.strip()) or frozenset({"admin"})
        return cls(
            enabled=_env_bool("GUARDRAILS_ENABLED", True),
            max_query_chars=max(50, _env_int("GUARDRAILS_MAX_QUERY_CHARS", 2000)),
            pipeline_timeout_s=max(0.0, _env_float("GUARDRAILS_PIPELINE_TIMEOUT_S", 60.0)),
            require_citations=_env_bool("GUARDRAILS_REQUIRE_CITATIONS", True),
            offer_escalation_on_uncertainty=_env_bool("GUARDRAILS_OFFER_ESCALATION", True),
            escalation_db_path=Path(
                os.getenv("GUARDRAILS_ESCALATION_DB_PATH", str(_BACKEND_DIR / "storage" / "escalations.db"))
            ),
            hr_review_roles=roles,
            max_tickets_per_hour=max(1, _env_int("GUARDRAILS_MAX_TICKETS_PER_HOUR", 5)),
            help_center_url=os.getenv("GUARDRAILS_HELP_CENTER_URL", "https://uptoskills.com/help"),
        )
