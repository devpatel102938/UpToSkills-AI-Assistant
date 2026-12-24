"""
HR escalation tickets (SRS FR-13..15 / UC-05).

* A ticket is only created with explicit user consent and a way to reach the user
  (email/phone, or a signed-in user id).
* Free-text summaries are scrubbed of secrets/IDs (email/phone are kept for HR follow-up).
* Review/update is restricted to HR roles (`GuardrailConfig.hr_review_roles`).
* Every change is written to an audit trail (`ticket_events`).
* SQLite by default (same engine as the metadata DB); swap `EscalationStore` for a
  Postgres/Mongo implementation once SRS decision D-06 fixes the destination.
"""

from __future__ import annotations

import logging
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Sequence

from backend.guardrails.config import GuardrailConfig
from backend.guardrails.models import (
    PRIORITY_BY_CATEGORY,
    EscalationCreate,
    EscalationTicket,
    TicketReceipt,
    TicketUpdate,
)
from backend.guardrails.privacy import redact_pii

logger = logging.getLogger("rag.guardrails.escalation")

_VALID_TRANSITIONS = {
    "open": {"in_review", "resolved", "closed"},
    "in_review": {"open", "resolved", "closed"},
    "resolved": {"closed", "in_review"},
    "closed": set(),
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS escalation_tickets (
    ticket_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    priority TEXT NOT NULL,
    category TEXT NOT NULL,
    summary TEXT NOT NULL,
    contact_email TEXT,
    contact_phone TEXT,
    user_id TEXT,
    conversation_id TEXT,
    assistant_scope TEXT NOT NULL DEFAULT 'public',
    assigned_to TEXT,
    resolution_note TEXT,
    consent_at TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_esc_status ON escalation_tickets(status, priority, created_at);
CREATE INDEX IF NOT EXISTS idx_esc_user ON escalation_tickets(user_id, created_at);
CREATE TABLE IF NOT EXISTS ticket_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id TEXT NOT NULL,
    at TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    note TEXT
);
"""


class EscalationError(Exception):
    """Base error carrying a safe, user-presentable message."""


class ConsentRequiredError(EscalationError):
    pass


class ContactRequiredError(EscalationError):
    pass


class RateLimitedError(EscalationError):
    pass


class TicketNotFoundError(EscalationError):
    pass


class InvalidTransitionError(EscalationError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class EscalationStore:
    """Thin SQLite persistence layer (one short-lived connection per operation)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.DatabaseError:
            pass
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _row(r: sqlite3.Row) -> EscalationTicket:
        return EscalationTicket(**{k: r[k] for k in r.keys()})

    def insert(self, t: EscalationTicket, actor: str) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT INTO escalation_tickets (ticket_id,status,priority,category,summary,contact_email,contact_phone,"
                "user_id,conversation_id,assistant_scope,assigned_to,resolution_note,consent_at,created_at,updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    t.ticket_id, t.status, t.priority, t.category, t.summary, t.contact_email, t.contact_phone,
                    t.user_id, t.conversation_id, t.assistant_scope, t.assigned_to, t.resolution_note,
                    t.consent_at, t.created_at, t.updated_at,
                ),
            )
            c.execute(
                "INSERT INTO ticket_events (ticket_id,at,actor,action,note) VALUES (?,?,?,?,?)",
                (t.ticket_id, t.created_at, actor, "created", None),
            )

    def get(self, ticket_id: str) -> Optional[EscalationTicket]:
        with self._conn() as c:
            r = c.execute("SELECT * FROM escalation_tickets WHERE ticket_id=?", (ticket_id,)).fetchone()
        return self._row(r) if r else None

    def list(self, status: Optional[str], limit: int, offset: int) -> List[EscalationTicket]:
        sql = "SELECT * FROM escalation_tickets"
        args: list = []
        if status:
            sql += " WHERE status=?"
            args.append(status)
        sql += (
            " ORDER BY CASE priority WHEN 'high' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END, created_at ASC LIMIT ? OFFSET ?"
        )
        args += [limit, offset]
        with self._conn() as c:
            return [self._row(r) for r in c.execute(sql, args).fetchall()]

    def count_recent(self, *, user_id: Optional[str], email: Optional[str], phone: Optional[str], since: str) -> int:
        clauses, args = [], [since]
        if user_id:
            clauses.append("user_id=?")
            args.append(user_id)
        if email:
            clauses.append("lower(contact_email)=lower(?)")
            args.append(email)
        if phone:
            clauses.append("contact_phone=?")
            args.append(phone)
        if not clauses:
            return 0
        with self._conn() as c:
            r = c.execute(
                f"SELECT COUNT(*) AS n FROM escalation_tickets WHERE created_at>=? AND ({' OR '.join(clauses)})", args
            ).fetchone()
        return int(r["n"])

    def update(self, ticket_id: str, fields: dict, actor: str, action: str, note: Optional[str]) -> None:
        sets = ", ".join(f"{k}=?" for k in fields)
        with self._conn() as c:
            c.execute(f"UPDATE escalation_tickets SET {sets} WHERE ticket_id=?", [*fields.values(), ticket_id])
            c.execute(
                "INSERT INTO ticket_events (ticket_id,at,actor,action,note) VALUES (?,?,?,?,?)",
                (ticket_id, fields["updated_at"], actor, action, note),
            )

    def events(self, ticket_id: str) -> List[dict]:
        with self._conn() as c:
            return [
                dict(r)
                for r in c.execute("SELECT at,actor,action,note FROM ticket_events WHERE ticket_id=? ORDER BY id", (ticket_id,))
            ]


class EscalationService:
    """Business rules around tickets: consent, contact, rate limit, role gate, audit."""

    def __init__(
        self,
        *,
        store: Optional[EscalationStore] = None,
        config: Optional[GuardrailConfig] = None,
        notifier: Optional[Callable[[EscalationTicket], None]] = None,
    ) -> None:
        self.config = config or GuardrailConfig.from_env()
        self.store = store or EscalationStore(self.config.escalation_db_path)
        self.notifier = notifier  # plug email/Slack/helpdesk here once SRS D-06 is decided

    # -- creation -------------------------------------------------------------------
    def create_ticket(self, payload: EscalationCreate, *, user_id: Optional[str] = None) -> TicketReceipt:
        if not payload.consent:
            raise ConsentRequiredError("Your consent is required before I can forward this to the HR/support team.")
        if not (payload.contact_email or payload.contact_phone or user_id):
            raise ContactRequiredError("Please provide an email address or phone number so the team can reach you.")

        since = (datetime.now(timezone.utc) - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        if self.store.count_recent(
            user_id=user_id, email=payload.contact_email, phone=payload.contact_phone, since=since
        ) >= self.config.max_tickets_per_hour:
            raise RateLimitedError("Too many escalation requests in the last hour. Please wait before sending another.")

        summary, _ = redact_pii(payload.summary.strip(), keep={"email", "phone"})
        now = _now()
        ticket = EscalationTicket(
            ticket_id=f"ESC-{datetime.now(timezone.utc):%Y%m%d}-{secrets.token_hex(3).upper()}",
            status="open",
            priority=PRIORITY_BY_CATEGORY.get(payload.category, "low"),  # type: ignore[arg-type]
            category=payload.category,
            summary=summary,
            contact_email=payload.contact_email,
            contact_phone=payload.contact_phone,
            user_id=user_id,
            conversation_id=payload.conversation_id,
            assistant_scope=payload.assistant,
            consent_at=now,
            created_at=now,
            updated_at=now,
        )
        self.store.insert(ticket, actor=user_id or "anonymous")
        logger.info("escalation ticket created id=%s category=%s priority=%s", ticket.ticket_id, ticket.category, ticket.priority)
        if self.notifier is not None:
            try:
                self.notifier(ticket)
            except Exception:  # never fail the user because a notification channel is down
                logger.exception("escalation notifier failed for %s", ticket.ticket_id)
        return TicketReceipt(
            ticket_id=ticket.ticket_id,
            status=ticket.status,
            priority=ticket.priority,
            created_at=ticket.created_at,
            message=(
                f"Your request was passed to the UpToSkills HR/support team. Reference: {ticket.ticket_id}. "
                "A person will review it; I can't promise a response time."
            ),
        )

    # -- user view ------------------------------------------------------------------
    def get_status_for_user(self, ticket_id: str, *, user_id: Optional[str], contact_email: Optional[str] = None) -> dict:
        t = self.store.get(ticket_id)
        owner_ok = bool(t and user_id and t.user_id == user_id)
        email_ok = bool(t and contact_email and t.contact_email and t.contact_email.lower() == contact_email.lower())
        if not t or not (owner_ok or email_ok):
            raise TicketNotFoundError("Ticket not found.")  # same error for missing and not-yours
        return {"ticket_id": t.ticket_id, "status": t.status, "priority": t.priority, "updated_at": t.updated_at}

    # -- HR view --------------------------------------------------------------------
    def _require_hr(self, roles: Sequence[str]) -> None:
        if not ({r.strip().lower() for r in roles} & self.config.hr_review_roles):
            raise PermissionError("HR review role required.")

    def list_tickets(self, *, roles: Sequence[str], status: Optional[str] = None, limit: int = 50, offset: int = 0) -> List[EscalationTicket]:
        self._require_hr(roles)
        return self.store.list(status, max(1, min(limit, 200)), max(0, offset))

    def get_ticket(self, ticket_id: str, *, roles: Sequence[str]) -> EscalationTicket:
        self._require_hr(roles)
        t = self.store.get(ticket_id)
        if not t:
            raise TicketNotFoundError("Ticket not found.")
        return t

    def update_ticket(self, ticket_id: str, update: TicketUpdate, *, roles: Sequence[str], actor: str) -> EscalationTicket:
        self._require_hr(roles)
        t = self.store.get(ticket_id)
        if not t:
            raise TicketNotFoundError("Ticket not found.")
        fields: dict = {}
        if update.status and update.status != t.status:
            if update.status not in _VALID_TRANSITIONS[t.status]:
                raise InvalidTransitionError(f"Cannot move a ticket from '{t.status}' to '{update.status}'.")
            fields["status"] = update.status
        if update.assigned_to is not None:
            fields["assigned_to"] = update.assigned_to
        if update.note:
            note, _ = redact_pii(update.note, keep={"email", "phone"})
            fields["resolution_note"] = note
        if fields:
            fields["updated_at"] = _now()
            self.store.update(ticket_id, fields, actor, "updated:" + ",".join(k for k in fields if k != "updated_at"), update.note)
        return self.store.get(ticket_id)  # type: ignore[return-value]
