"""
Knowledge Base Preparation & Indexing for the UpToSkills RAG pipeline (Phase 6).

Builds the Version 0.4 knowledge collection from the curated platform collection
(`uptoskills_collection.json`, 68 structured records) and exposes the retrieval
interface that the query-processing team (Phase 7/8) uses.

Build flow
  1. Load the JSON source of truth and check it against its own declared counts.
  2. Drop duplicate records (same record_id, case-insensitive).
  3. Convert every record into small, self-describing chunks.
       - private / personal / dynamic fields are removed BEFORE chunking
       - every chunk carries its product (Student App vs InternOps)
       - every record gets a "verification" chunk listing what is NOT verified
  4. Reject duplicate chunks and run a final privacy gate on text + metadata.
  5. Embed with the same MiniLM model as Phase 4 and upsert into ChromaDB.
  6. Verify against ChromaDB itself that all records are present, then write
     a manifest so the state survives application restarts.

Retrieval flow (`retrieve`)
  query -> product detection -> Chroma search (+ product filter)
        -> light lexical re-rank -> similarity floor -> grounding notice

The Phase 4/5 staging collection is never touched; this module only writes to
its own versioned collection (KB_COLLECTION_NAME).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

logger = logging.getLogger("rag.knowledge_base")

# ----------------------------------------------------------------------
# Configuration (uses backend.config when available, safe defaults otherwise)
# ----------------------------------------------------------------------

try:  # pragma: no cover - exercised inside the real project only
    from backend import config as _cfg
except Exception:  # pragma: no cover
    _cfg = None


def _conf(name: str, default: Any) -> Any:
    return getattr(_cfg, name, default) if _cfg is not None else default


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHROMA_PERSIST_DIR = Path(_conf("CHROMA_PERSIST_DIR", PROJECT_ROOT / "data" / "chroma"))
EMBEDDING_MODEL_NAME: str = _conf("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_DIMENSION: int = int(_conf("EMBEDDING_DIMENSION", 384))
EMBEDDING_BATCH_SIZE: int = int(_conf("EMBEDDING_BATCH_SIZE", 32))
EMBEDDING_DEVICE: str = _conf("EMBEDDING_DEVICE", "cpu")
EMBEDDING_NORMALIZE: bool = bool(_conf("EMBEDDING_NORMALIZE", True))

KB_VERSION: str = str(_conf("KB_VERSION", "0.4"))
KB_COLLECTION_NAME: str = _conf("KB_COLLECTION_NAME", "uptoskills_kb_v0_4")
KB_SOURCE_PATH = Path(
    _conf(
        "KB_SOURCE_PATH",
        PROJECT_ROOT / "data" / "UpToSkills_Data_Collection" / "uptoskills_collection.json",
    )
)
# all-MiniLM-L6-v2 truncates input at 256 word-pieces (~900-1000 characters).
# Chunks are kept below that so no text is silently cut off before embedding.
KB_MAX_CHUNK_CHARS: int = int(_conf("KB_MAX_CHUNK_CHARS", 900))
KB_MAX_CHUNK_TOKENS: int = int(_conf("KB_MAX_CHUNK_TOKENS", 512))
KB_MIN_CHUNK_CHARS: int = int(_conf("KB_MIN_CHUNK_CHARS", 30))
# Cosine-similarity floor below which a query is treated as "not documented".
# Tune with:  python -m backend.ingestion.knowledge_base calibrate
KB_MIN_SIMILARITY: float = float(_conf("KB_MIN_SIMILARITY", 0.25))
# A hit must clear KB_MIN_SIMILARITY AND either share enough rare keywords with the
# query or reach this stronger similarity on its own (covers paraphrased questions).
KB_STRONG_SIMILARITY: float = float(_conf("KB_STRONG_SIMILARITY", 0.40))
KB_MIN_KEYWORD_OVERLAP: float = float(_conf("KB_MIN_KEYWORD_OVERLAP", 0.34))

UPSERT_BATCH_SIZE = 500
LEXICAL_WEIGHT = 0.25  # weight of the keyword-overlap re-rank bonus

PRODUCT_KEYS: Dict[str, str] = {
    "UPT-STUDENT-APP": "student_app",
    "INTERNOPS-PORTAL": "internops",
}
PRODUCT_LABELS: Dict[str, str] = {
    "student_app": "UpToSkills Student Application",
    "internops": "InternOps Portal",
}

# ----------------------------------------------------------------------
# Privacy: what must never reach the shared knowledge base
# ----------------------------------------------------------------------

# Keys removed entirely (private, personal, evidence-file or contact data).
EXCLUDED_KEYS: Set[str] = {
    "references", "reference", "additional_references", "web_references", "web_reference",
    "evidence_bundle_note", "evidence_file", "evidence_redaction", "media_file",
    "privacy_boundary", "privacy_exclusions", "dynamic_or_private_fields_excluded",
    "screenshot_capture_targets",
    # Personal names, intern codes, and private account / auth fields
    "first_name", "last_name", "full_name", "display_name", "student_name", "intern_name",
    "employee_name", "mentor_name", "user_name", "username", "account_holder",
    "attendees", "attendee_names", "participants", "meeting_participants",
    "intern_code", "intern_id", "employee_code", "employee_id", "student_id",
    "account_number", "account_no", "account_id", "account_balance", "wallet_balance",
    "bank_account", "bank_details", "ifsc", "ifsc_code", "upi", "upi_id", "iban",
    "password", "passcode", "auth_token", "access_token", "refresh_token",
    "session_id", "session_token", "cookie", "cookies", "credential", "credentials",
    "private_notes", "private_details", "private_messages", "private_history",
}
# Keys matched by pattern: contact details, personal identifiers, credentials/account fields,
# and dynamic snapshot values that the collection rules say must never be stored as stable shared facts.
EXCLUDED_KEY_RE = re.compile(
    r"(phone|e_?mail|snapshot|statistics|_dynamic$|examples_dynamic|^sample_(title|listing|items)|^example_titles"
    r"|^(?:student|intern|employee|user|mentor|manager|coordinator|contact|attendee|participant|applicant|candidate|reviewer|assignee|member|account_holder|holder|owner|full|first|last|middle|display|personal)_names?$"
    r"|^(?:intern|employee|student|enrollment|trainee)_?(?:code|id|no|number)s?$"
    r"|^(?:account_?(?:number|no|id|balance|holder|credentials?)|wallet_?balance|balance_?(?:amount|inr|usd)"
    r"|bank_?(?:name|account|details|ifsc)|auth_?token|access_?token|refresh_?token|session_?(?:id|token|key)"
    r"|private_?(?:key|data|info|notes?|details?|messages?|history)|profile_?completion|completion_?percentage"
    r"|password|passcode|secret_?(?:key|token)|jwt|aadhaar|pan_?(?:number|card)?)$)"
)
KEPT_DESPITE_PATTERN: Set[str] = {"plan_snapshot"}  # public pricing table, labelled as a snapshot
EXCLUDED_PATH_SUFFIXES: Tuple[str, ...] = (
    "featured_section/examples",           # blog article titles (dynamic)
    "observed_card/event_name",            # one job-fair card captured on inspection day
    "observed_card/registration_deadline_display",
)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_PHONE_RES = [
    re.compile(r"\+\d{1,3}[\s-]?\d{10}(?!\d)"),                     # +91-9876543210
    re.compile(r"\+\d{1,3}[\s-]\d{3,5}[\s-]\d{3,5}(?:[\s-]\d{2,4})?"),  # +91 98765 43210
    re.compile(r"(?<![\d-])\d{10}(?![\d-])"),                      # bare 10-digit number
]
_LONG_ID_RE = re.compile(r"(?<!\d)\d{13,}(?!\d)")                   # device / media style ids
_AADHAAR_RE = re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_SECRET_RE = re.compile(r"\b(?:sk|pk|api|key|token|secret|pwd|pass)[-_][A-Za-z0-9_=-]{16,}\b", re.IGNORECASE)
_FILE_REF_RE = re.compile(r"(?:image\(\d[\d-]*\)|\S+\.(?:png|jpe?g|gif|webp|mp4|mov|webm))", re.IGNORECASE)
_GREETING_NAME_RE = re.compile(
    r"(?:(?<=\b[Hh]ey )|(?<=\b[Hh]i )|(?<=\b[Hh]ello )|(?<=\b[Ww]elcome ))"
    r"(?!\[)(?!(?:there|all|team|everyone|everybody|folks|friends|student|intern|students|interns|user|users|back|again)\b)"
    r"[A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20}){0,2}(?=\s*[!,.\n])"
)
_LABELED_NAME_RE = re.compile(
    r"\b(?i:display|student|intern|employee|user|full|first|last|candidate|applicant|mentor|account\s+holder)"
    r"\s+(?i:name)\s*[:=]\s*(?!\[)(?!(?i:not|example|generic|required|optional|text)\b)"
    r"[A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20}){0,2}\b"
)
_CONTEXT_NAME_RE = re.compile(
    r"(?:(?<=\b[Ll]ogged in as )|(?<=\b[Ss]igned in as )|(?<=\b[Pp]rofile for )|(?<=\b[Pp]rofile of )"
    r"|(?<=\b[Aa]ccount for )|(?<=\b[Aa]ccount of )|(?<=\b[Ss]ubmitted by )|(?<=\b[Aa]ssigned to ))"
    r"(?!\[)(?!(?i:student|intern|employee|user|mentor|manager|admin|applicant|candidate|students|interns|the|a|an)\b)"
    r"[A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20}){0,2}\b"
)
_LABELED_INTERN_CODE_RE = re.compile(
    r"\b(?:intern|employee|student|enrollment|trainee)[_\s-]+(?:code|id|number|no)"
    r"\s*[:=#]\s*[A-Za-z0-9][A-Za-z0-9/_-]{2,24}\b",
    re.IGNORECASE,
)
_INTERN_CODE_RE = re.compile(
    r"\b(?:INT|INTERN|UPS[-_]?INT|UPT[-_]?INT|EMP|STU)[-_]?(?:20\d{2}[-_]?)?\d{3,8}[A-Z0-9-]*\b"
)
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{12,}\b")
_ACCOUNT_CRED_RE = re.compile(
    r"\b(?:password|passcode|otp|pin|auth[_\s-]*token|access[_\s-]*token|refresh[_\s-]*token|session[_\s-]*id)"
    r"\s*[:=]\s*\S{3,}",
    re.IGNORECASE,
)
_BANK_ACCOUNT_RE = re.compile(
    r"\b(?:account\s+(?:number|no\.?|id)|bank\s+account(?:\s+number)?|ifsc(?:\s+code)?|iban|routing\s+number)"
    r"\s*[:=#]\s*[A-Za-z0-9][A-Za-z0-9-]{4,24}\b",
    re.IGNORECASE,
)
_IFSC_RE = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
_BALANCE_RE = re.compile(
    r"\b(?:account\s+balance|wallet\s+balance|available\s+balance|current\s+balance)"
    r"\s*[:=]?\s*(?:₹|INR|Rs\.?|\$|USD)\s*\d[\d,]*(?:\.\d+)?",
    re.IGNORECASE,
)
_PROFILE_PCT_RE = re.compile(r"\bprofile\s+completion\s*[:=]?\s*\d{1,3}\s*%", re.IGNORECASE)
_CARD_NUM_RE = re.compile(r"\b(?:\d{4}[-\s]){3}\d{4}\b")

# (name, regex, replacement used when redacting)
# Order matters: match structured tokens / credentials / codes before bare digit patterns.
PRIVACY_PATTERNS: List[Tuple[str, "re.Pattern[str]", str]] = [
    ("email address", _EMAIL_RE, "[email removed]"),
    ("jwt / auth token", _JWT_RE, "[token removed]"),
    ("bearer token", _BEARER_RE, "[token removed]"),
    ("secret / api key", _SECRET_RE, "[secret removed]"),
    ("account credential", _ACCOUNT_CRED_RE, "[credential removed]"),
    ("bank / account data", _BANK_ACCOUNT_RE, "[account data removed]"),
    ("IFSC code", _IFSC_RE, "[account data removed]"),
    ("private account balance", _BALANCE_RE, "[balance removed]"),
    ("private profile metric", _PROFILE_PCT_RE, "[profile metric removed]"),
    ("payment card number", _CARD_NUM_RE, "[card removed]"),
    ("intern code", _LABELED_INTERN_CODE_RE, "[intern code removed]"),
    ("intern code", _INTERN_CODE_RE, "[intern code removed]"),
    ("personal name", _GREETING_NAME_RE, "[name removed]"),
    ("personal name", _LABELED_NAME_RE, "[personal name removed]"),
    ("personal name", _CONTEXT_NAME_RE, "[name removed]"),
    ("phone number", _PHONE_RES[0], "[phone removed]"),
    ("phone number", _PHONE_RES[1], "[phone removed]"),
    ("phone number", _PHONE_RES[2], "[phone removed]"),
    ("long numeric id", _LONG_ID_RE, "[id removed]"),
    ("aadhaar-style number", _AADHAAR_RE, "[id removed]"),
    ("PAN-style id", _PAN_RE, "[id removed]"),
    ("uuid", _UUID_RE, "[id removed]"),
    ("ip address", _IPV4_RE, "[ip removed]"),
    ("screenshot / media file reference", _FILE_REF_RE, "[file reference removed]"),
]


def find_privacy_violations(text: str) -> List[str]:
    """Returns the names of every prohibited pattern found in the text."""
    return sorted({name for name, rx, _ in PRIVACY_PATTERNS if rx.search(text or "")})


def redact_privacy(text: str) -> Tuple[str, int]:
    """Replaces prohibited patterns. Returns (clean_text, number_of_replacements)."""
    total = 0
    for _, rx, replacement in PRIVACY_PATTERNS:
        text, n = rx.subn(replacement, text)
        total += n
    return text, total


def _is_file_reference(value: str) -> bool:
    v = value.strip()
    return bool(_FILE_REF_RE.fullmatch(v)) or v.lower().startswith("evidence/")


# ----------------------------------------------------------------------
# Report object
# ----------------------------------------------------------------------


@dataclass
class KnowledgeBaseReport:
    """Outcome of one knowledge base build."""

    success: bool = False
    kb_version: str = ""
    collection_name: str = ""
    source_path: str = ""
    source_sha256: str = ""
    embedding_model: str = ""
    embedding_dimension: int = 0
    records_expected: int = 0
    records_found: int = 0
    records_by_product: Dict[str, int] = field(default_factory=dict)
    records_indexed: int = 0
    records_excluded: List[Dict[str, str]] = field(default_factory=list)
    duplicate_records: List[Dict[str, str]] = field(default_factory=list)
    all_records_accounted: bool = False
    chunks_generated: int = 0
    chunks_rejected: int = 0
    chunks_duplicate: int = 0
    chunks_indexed: int = 0
    collection_count: int = 0
    fields_excluded_for_privacy: int = 0
    privacy_redactions: int = 0
    rejected_chunks: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ----------------------------------------------------------------------
# Record -> chunk conversion
# ----------------------------------------------------------------------

# Top-level record keys handled explicitly. Anything else becomes its own section.
_OVERVIEW_KEYS = ("purpose", "scope", "navigation_path", "parent_navigation_hub", "assistant_guidance")
_VERIFICATION_KEYS = ("unknowns", "unknowns_to_verify", "evidence_needed")
_NOTE_KEYS = (
    "notes", "caveats", "caveat", "data_quality_note", "data_handling_notes", "user_context",
    "evidence_notes", "discrepancy_notes", "count_discrepancies", "count_discrepancy",
    "count_discrepancy_note", "temporal_classification", "data_classification",
)
_RELATION_KEYS = (
    "relationships", "related_records", "relationship_notes", "navigation_aliases",
    "relation_to_existing_records", "additional_entry_points", "classification",
)
_HANDLED_KEYS = (
    {"record_id", "title", "source", "status", "product", "module", "observations", "page_structure"}
    | set(_OVERVIEW_KEYS) | set(_VERIFICATION_KEYS) | set(_NOTE_KEYS) | set(_RELATION_KEYS)
)

# Markers that mean the page body/UI itself was NOT exposed or inspected (route/nav context only).
# Note: "route_identified" is intentionally omitted because records such as
# UPT-STUDENT-INTERNSHIPS-001 have an identified route AND screenshot-documented UI.
_ROUTE_ONLY_MARKERS = (
    "not_exposed", "not exposed",
    "not_inspected", "not_yet_inspected",
    "page_body", "body_not",
    "awaiting", "await screenshot", "pending_screenshot", "screenshot_evidence_pending",
    "requires_authenticated",
    "route_opened", "route opened",
    "only generic",
    "not_accessible",
    "not_verified", "not verified",
)

# Markers indicating visible page UI / layout / controls are documented (separate from interactions).
_DOCUMENTED_UI_MARKERS = (
    "ui_documented",
    "screenshot_documented",
    "documented_from_user_screenshot",
    "page_structure_documented",
    "page_overview_documented",
    "page_documented",
    "structure_documented",
    "visible_menu_documented",
    "dashboard_sidebar_documented",
)

# Markers indicating interactive behaviour / workflows remain untested or pending verification.
_INTERACTION_PENDING_MARKERS = (
    "interactions_pending", "interaction_pending",
    "interactions_not_tested", "interaction_behaviour_not_tested",
    "interactive_workflows_pending", "workflow_pending", "workflows_pending",
    "workflows_untested", "not_tested", "not_independently_tested", "untested",
    "actions_unobserved", "actions_not_tested", "action_execution_not_tested",
    "destinations_pending", "partially_mapped", "validation_and_submission_not_tested",
)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"


def _label(key: str) -> str:
    return str(key).replace("_", " ").strip()


class _Pruner:
    """Removes private / dynamic / file-reference fields and redacts stray PII in text."""

    def __init__(self) -> None:
        self.fields_excluded = 0
        self.redactions = 0

    def _excluded(self, key: str, path: str) -> bool:
        k = str(key).lower()
        if k in KEPT_DESPITE_PATTERN:
            return False
        if k in EXCLUDED_KEYS or EXCLUDED_KEY_RE.search(k):
            return True
        return any(path.endswith(s) for s in EXCLUDED_PATH_SUFFIXES)

    def prune(self, obj: Any, path: str = "") -> Any:
        if isinstance(obj, dict):
            out: Dict[str, Any] = {}
            for key, value in obj.items():
                sub_path = f"{path}/{key}".lower()
                if self._excluded(key, sub_path):
                    self.fields_excluded += 1
                    continue
                cleaned = self.prune(value, sub_path)
                if cleaned is None:
                    continue
                out[key] = cleaned
            return out
        if isinstance(obj, list):
            items = []
            for item in obj:
                if isinstance(item, str) and _is_file_reference(item):
                    self.fields_excluded += 1
                    continue
                cleaned = self.prune(item, path)
                if cleaned is not None:
                    items.append(cleaned)
            return items
        if isinstance(obj, str):
            if _is_file_reference(obj):
                self.fields_excluded += 1
                return None
            cleaned, n = redact_privacy(obj)
            self.redactions += n
            return cleaned
        return obj


def _render(value: Any, indent: int = 0) -> str:
    """Turns nested JSON into readable plain text (good input for embeddings)."""
    pad = "  " * indent
    if value is None or value == "" or value == [] or value == {}:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (str, int, float)):
        return str(value).strip()
    if isinstance(value, list):
        if all(isinstance(v, (str, int, float, bool)) for v in value):
            items = [_render(v) for v in value if _render(v)]
            if all(len(i) <= 60 and not i.endswith(".") for i in items):
                return "; ".join(items)  # short labels read well on one line
            return "\n".join(f"{pad}- {i}" for i in items)  # sentences read better as bullets
        lines = []
        for item in value:
            text = _render(item, indent + 1)
            if text:
                lines.append(f"{pad}- " + text.lstrip())
        return "\n".join(lines)
    if isinstance(value, dict):
        lines = []
        for key, sub in value.items():
            text = _render(sub, indent + 1)
            if not text:
                continue
            if "\n" in text:
                lines.append(f"{pad}{_label(key)}:\n{text}")
            else:
                lines.append(f"{pad}{_label(key)}: {text}")
        return "\n".join(lines)
    return str(value)


def _split_text(text: str, limit: int) -> List[str]:
    """Splits text into pieces <= limit, preferring line then sentence then word breaks."""
    if len(text) <= limit:
        return [text]
    pieces: List[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current.strip():
            pieces.append(current.strip())
        current = ""

    units: List[str] = []
    for line in text.split("\n"):
        if len(line) <= limit:
            units.append(line)
            continue
        for sentence in re.split(r"(?<=[.;:])\s+", line):
            if len(sentence) <= limit:
                units.append(sentence)
            else:  # last resort: break on words
                words, buf = sentence.split(" "), ""
                for w in words:
                    if len(buf) + len(w) + 1 > limit:
                        units.append(buf)
                        buf = w
                    else:
                        buf = f"{buf} {w}".strip()
                if buf:
                    units.append(buf)
    for unit in units:
        if len(current) + len(unit) + 1 > limit:
            flush()
        current = f"{current}\n{unit}" if current else unit
    flush()
    return pieces


def _first_date(source: Dict[str, Any]) -> str:
    for key in ("inspected_on", "inspected_date", "checked_date", "observed_date", "inspection_date"):
        if source.get(key):
            return str(source[key])
    return ""


def _classify_verification(status: str) -> str:
    """
    Classifies whether page content/UI is documented or only the route/navigation is known.

    A record can have both a confirmed route ('route_identified') and screenshot-documented UI;
    'route_only' applies only when the page body/UI itself lacks documentation or was not exposed.
    """
    s = (status or "").lower()
    if any(m in s for m in _ROUTE_ONLY_MARKERS):
        return "route_only"
    if any(m in s for m in _DOCUMENTED_UI_MARKERS):
        return "documented_ui"
    return "documented_ui"


def _has_interaction_limitations(status: str) -> bool:
    """Returns True when interactive behaviour / workflows are marked pending or untested."""
    s = (status or "").lower()
    return any(m in s for m in _INTERACTION_PENDING_MARKERS)


@dataclass
class _Section:
    kind: str       # overview | observations | verification | notes | relationships
    name: str
    text: str


def _record_sections(
    record: Dict[str, Any],
    pruner: _Pruner,
    route_only: bool,
    interactions_pending: bool = False,
) -> List[_Section]:
    rec = pruner.prune(record)
    source = record.get("source") or {}
    sections: List[_Section] = []

    # ── overview ──────────────────────────────────────────────────────
    ov: Dict[str, Any] = {"title": rec.get("title")}
    if rec.get("product"):
        ov["product area"] = rec["product"]
    if rec.get("module"):
        ov["module"] = rec["module"]
    url = source.get("url")
    if url:
        ov["source url"] = url
    date = _first_date(source)
    if date:
        ov["inspected on"] = date
    ov["documentation status"] = _label(str(rec.get("status", "")))
    for key in _OVERVIEW_KEYS:
        if rec.get(key):
            ov[key] = rec[key]
    text = _render(ov)
    if route_only:
        text += "\nDocumented scope: route and navigation context only. Page content is not documented."
    sections.append(_Section("overview", "overview", text))

    # ── observations / page structure (one section per child key) ─────
    for container in ("observations", "page_structure"):
        block = rec.get(container)
        if isinstance(block, dict):
            for key, value in block.items():
                body = _render(value)
                if body:
                    prefix = "snapshot as of inspection date (may have changed): " if key == "plan_snapshot" else ""
                    sections.append(_Section("observations", f"{_label(key)}", f"{_label(key)}:\n{prefix}{body}"))
        elif block:
            sections.append(_Section("observations", container, _render(block)))

    # ── any other top-level key (inspection_result, FAQ summaries, ...) ─
    for key, value in rec.items():
        if key in _HANDLED_KEYS:
            continue
        label = _label(key)
        if key.startswith("dynamic") or "dynamic" in key:
            sections.append(_Section("notes", label, f"Dynamic or time-sensitive (do not treat as stable facts) - {label}:\n{_render(value)}"))
        else:
            body = _render(value)
            if body:
                sections.append(_Section("observations", label, f"{label}:\n{body}"))

    # ── notes, caveats and dynamic-data policies ──────────────────────
    for key in _NOTE_KEYS:
        body = _render(rec.get(key))
        if body:
            sections.append(_Section("notes", _label(key), f"{_label(key)}:\n{body}"))

    # ── relationships ─────────────────────────────────────────────────
    for key in _RELATION_KEYS:
        body = _render(rec.get(key))
        if body:
            sections.append(_Section("relationships", _label(key), f"{_label(key)}:\n{body}"))

    # ── verification (always present) ─────────────────────────────────
    unknowns = [t for t in (_render(rec.get(k)) for k in _VERIFICATION_KEYS) if t]
    ver = f"Verification status: {_label(str(rec.get('status', '')))}.\n"
    ver += "Button labels and menu items are not proof that an action works unless a note says it was tested.\n"
    if unknowns:
        ver += "Not verified / pending:\n" + "\n".join(unknowns)
    else:
        ver += "No additional unknowns are listed for this record."
    if route_only:
        ver += "\nDo not describe page content, controls or workflows for this feature; only its route and navigation context are documented."
    sections.append(_Section("verification", "verification", ver))
    return sections


def _pack_sections(
    sections: List[_Section], header_for: Callable[[str], str], max_chars: int
) -> List[Tuple[str, str, str]]:
    """
    Packs sections into chunks no longer than max_chars (header included).
    Returns a list of (kind, section_label, full_text).
    Small neighbouring sections of the same kind are merged; big ones are split.
    """
    packed: List[Tuple[str, str, str]] = []
    buf_kind, buf_names, buf_text = "", [], ""

    def flush() -> None:
        nonlocal buf_kind, buf_names, buf_text
        if buf_text:
            label = ", ".join(buf_names)
            packed.append((buf_kind, label, f"{header_for(label)}\n{buf_text}"))
        buf_kind, buf_names, buf_text = "", [], ""

    for sec in sections:
        budget = max_chars - len(header_for(sec.name)) - 1 - 24  # 24 = room for merged labels
        for part_no, piece in enumerate(_split_text(sec.text, max(budget, 200)), start=1):
            name = sec.name if part_no == 1 else f"{sec.name} (part {part_no})"
            fits = (
                buf_text
                and buf_kind == sec.kind
                and len(header_for(", ".join(buf_names + [name]))) + 1 + len(buf_text) + 1 + len(piece) <= max_chars
            )
            if fits:
                buf_names.append(name)
                buf_text += "\n" + piece
            else:
                flush()
                buf_kind, buf_names, buf_text = sec.kind, [name], piece
    flush()
    return packed


# ----------------------------------------------------------------------
# Retrieval helpers
# ----------------------------------------------------------------------

_STOPWORDS = {
    "the", "and", "for", "with", "what", "how", "does", "are", "can", "this", "that", "from", "page",
    "show", "about", "have", "has", "into", "its", "you", "your", "his", "her", "who", "which", "there",
    "where", "when", "tell", "please", "uptoskills", "feature", "information",
    "internops", "intern", "portal", "student", "application", "dashboard", "contain", "contains",
}
_INTERNOPS_RE = re.compile(r"\b(internops|intern\s+ops)\b", re.I)
_STUDENT_RE = re.compile(
    r"\b(student\s+app(?:lication)?|student[-\s]dashboard|student\s+portal|public\s+website|uptoskills\s+(?:app|website|site))\b",
    re.I,
)


def _tokens(text: str) -> Set[str]:
    out: Set[str] = set()
    for t in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if len(t) <= 2 or t in _STOPWORDS:
            continue
        out.add(t[:-1] if len(t) > 3 and t.endswith("s") else t)
    return out


def detect_product(query: str) -> Optional[str]:
    """Returns 'internops', 'student_app' or None when the query does not say."""
    wants_ops = bool(_INTERNOPS_RE.search(query or ""))
    wants_student = bool(_STUDENT_RE.search(query or ""))
    if wants_ops and not wants_student:
        return "internops"
    if wants_student and not wants_ops:
        return "student_app"
    return None


def _fingerprint(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------
# Manager
# ----------------------------------------------------------------------


class KnowledgeBaseManager:
    """Builds, verifies and queries the versioned UpToSkills knowledge collection."""

    def __init__(
        self,
        source_path: Optional[Union[str, Path]] = None,
        persist_dir: Optional[Union[str, Path]] = None,
        collection_name: Optional[str] = None,
        kb_version: Optional[str] = None,
        max_chunk_chars: int = KB_MAX_CHUNK_CHARS,
        min_similarity: float = KB_MIN_SIMILARITY,
        strong_similarity: float = KB_STRONG_SIMILARITY,
        embed_function: Optional[Callable[[List[str]], List[List[float]]]] = None,
        *,
        storage_backend: Optional[str] = None,
        pg_kb_store: Optional[Any] = None,
        pg_db: Optional[Any] = None,
    ):
        from backend.storage.factory import resolve_storage_backend

        resolved_source = (
            source_path
            or os.getenv("UPTOSKILLS_COLLECTION_JSON")
            or os.getenv("RAG_KB_SOURCE_PATH")
            or KB_SOURCE_PATH
        )
        self._backend = resolve_storage_backend(
            storage_backend,
            has_legacy_override=(persist_dir is not None),
            has_pg_override=(pg_kb_store is not None or pg_db is not None),
        )
        self.source_path = Path(resolved_source)
        self.persist_dir = Path(persist_dir or CHROMA_PERSIST_DIR)
        self.collection_name = collection_name or KB_COLLECTION_NAME
        self.kb_version = str(kb_version or KB_VERSION)
        self.max_chunk_chars = max_chunk_chars
        self.min_similarity = min_similarity
        self.strong_similarity = strong_similarity
        self._embed_function = embed_function  # tests only; production loads MiniLM
        self._client = None
        self._model = None
        if pg_kb_store is not None:
            self._pg_store = pg_kb_store
        elif self._backend == "postgres_pgvector":
            from backend.storage.pgvector_store import PgVectorPlatformKBStore

            self._pg_store = PgVectorPlatformKBStore(
                db=pg_db,
                collection_name=self.collection_name,
            )
        else:
            self._pg_store = None

    # ------------------------------------------------------------------
    # ChromaDB / embedding
    # ------------------------------------------------------------------

    def _get_client(self):
        if self._client is None:
            import chromadb

            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        return self._client

    def _collection_exists(self, client: Any) -> bool:
        try:
            names = [c.name if hasattr(c, "name") else str(c) for c in client.list_collections()]
            return self.collection_name in names
        except Exception:
            try:
                client.get_collection(self.collection_name)
                return True
            except Exception:
                return False

    def _get_existing_collection(self):
        client = self._get_client()
        try:
            return client.get_collection(self.collection_name)
        except Exception:
            return None

    def _snapshot_collection(self, client: Any) -> Optional[Dict[str, Any]]:
        if not self._collection_exists(client):
            return None
        try:
            col = client.get_collection(self.collection_name)
            got = col.get(include=["documents", "metadatas", "embeddings"])
            raw_embs = got.get("embeddings")
            embs = (
                [list(map(float, row)) for row in raw_embs]
                if raw_embs is not None and len(raw_embs) > 0
                else []
            )
            return {
                "metadata": dict(col.metadata or {}),
                "ids": list(got.get("ids") or []),
                "documents": list(got.get("documents") or []),
                "metadatas": list(got.get("metadatas") or []),
                "embeddings": embs,
            }
        except Exception as exc:
            logger.warning("Could not snapshot existing collection '%s': %s", self.collection_name, exc)
            return None

    def _restore_collection(self, client: Any, snapshot: Optional[Dict[str, Any]]) -> None:
        if snapshot is None:
            try:
                if self._collection_exists(client):
                    client.delete_collection(self.collection_name)
            except Exception:
                pass
            return

        meta = dict(snapshot.get("metadata") or {})
        meta.setdefault("hnsw:space", "cosine")
        old_ids = snapshot["ids"]
        old_docs = snapshot["documents"]
        old_metas = snapshot["metadatas"]
        old_embs = snapshot["embeddings"]
        old_dim = len(old_embs[0]) if old_embs else None

        recreate = not self._collection_exists(client)
        if not recreate:
            col = client.get_collection(self.collection_name)
            cur = col.get(include=["embeddings"])
            cur_embs = cur.get("embeddings")
            cur_dim = len(cur_embs[0]) if cur_embs is not None and len(cur_embs) > 0 else None
            if (cur_dim is not None and old_dim is not None and cur_dim != old_dim) or not old_ids:
                recreate = True

        if recreate:
            try:
                client.delete_collection(self.collection_name)
            except Exception:
                pass
            col = client.get_or_create_collection(name=self.collection_name, metadata=meta)
            for start in range(0, len(old_ids), UPSERT_BATCH_SIZE):
                end = start + UPSERT_BATCH_SIZE
                col.upsert(
                    ids=old_ids[start:end],
                    embeddings=old_embs[start:end],
                    documents=old_docs[start:end],
                    metadatas=old_metas[start:end],
                )
        else:
            col = client.get_collection(self.collection_name)
            current_ids = set(col.get()["ids"])
            extra = sorted(current_ids - set(old_ids))
            for start in range(0, len(extra), UPSERT_BATCH_SIZE):
                col.delete(ids=extra[start:start + UPSERT_BATCH_SIZE])
            for start in range(0, len(old_ids), UPSERT_BATCH_SIZE):
                end = start + UPSERT_BATCH_SIZE
                col.upsert(
                    ids=old_ids[start:end],
                    embeddings=old_embs[start:end],
                    documents=old_docs[start:end],
                    metadatas=old_metas[start:end],
                )
            mod_meta = {k: v for k, v in meta.items() if not k.startswith("hnsw:")}
            if mod_meta:
                try:
                    col.modify(metadata=mod_meta)
                except Exception:
                    pass

    def _get_collection(self, reset: bool = False):
        client = self._get_client()
        if reset:
            try:
                client.delete_collection(self.collection_name)
            except Exception:
                pass  # collection did not exist yet
        return client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "kb_version": self.kb_version,
                "embedding_model": EMBEDDING_MODEL_NAME,
            },
        )

    def _embed(self, texts: List[str]) -> List[List[float]]:
        """Embeds with the same model and settings as Phase 4."""
        if self._embed_function is not None:
            return self._embed_function(texts)
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=EMBEDDING_DEVICE)
        vectors = self._model.encode(
            texts,
            batch_size=EMBEDDING_BATCH_SIZE,
            normalize_embeddings=EMBEDDING_NORMALIZE,
            show_progress_bar=False,
        )
        return vectors.tolist()

    @property
    def manifest_path(self) -> Path:
        return self.persist_dir / f"{self.collection_name}_manifest.json"

    # ------------------------------------------------------------------
    # Loading the source collection
    # ------------------------------------------------------------------

    def load_source(self) -> Tuple[Dict[str, Any], str]:
        """Reads the collection JSON. Returns (data, sha256 of the file)."""
        if not self.source_path.is_file():
            raise FileNotFoundError(
                f"Knowledge collection not found at {self.source_path}. "
                "Set KB_SOURCE_PATH or pass source_path=..."
            )
        raw = self.source_path.read_bytes()
        return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _iter_records(data: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
        pairs = []
        for product in data.get("products", []):
            for record in product.get("records", []):
                pairs.append((product.get("product_id", ""), record))
        return pairs

    def check_markdown_records(self, record_ids: List[str]) -> List[str]:
        """Optional cross-check against records/*.md (case-insensitive). Warnings only."""
        records_dir = self.source_path.parent / "records"
        if not records_dir.is_dir():
            return []
        md_ids = {p.stem.lower() for p in records_dir.glob("*.md")}
        json_ids = {r.lower() for r in record_ids}
        warnings = []
        for missing in sorted(json_ids - md_ids):
            warnings.append(f"No Markdown file for JSON record {missing}")
        for extra in sorted(md_ids - json_ids):
            warnings.append(f"Markdown file {extra}.md has no JSON record")
        return warnings

    # ------------------------------------------------------------------
    # Chunk construction
    # ------------------------------------------------------------------

    def build_record_chunks(
        self, product_id: str, record: Dict[str, Any], pruner: Optional[_Pruner] = None
    ) -> List[Dict[str, Any]]:
        """Converts one record into chunk dicts: {chunk_id, text, metadata}."""
        pruner = pruner or _Pruner()
        record_id = str(record.get("record_id", "")).strip()
        raw_title = str(record.get("title", "")).strip()
        title, n_title = redact_privacy(raw_title)
        pruner.redactions += n_title
        product_key = PRODUCT_KEYS.get(product_id, _slug(product_id))
        product_label = PRODUCT_LABELS.get(product_key, product_id)
        raw_status = str(record.get("status", ""))
        status, n_status = redact_privacy(raw_status)
        pruner.redactions += n_status
        verification_level = _classify_verification(status)
        route_only = verification_level == "route_only"
        interactions_pending = _has_interaction_limitations(status)
        source = record.get("source") or {}
        source_url, n_url = redact_privacy(str(source.get("url") or ""))
        pruner.redactions += n_url

        sections = _record_sections(record, pruner, route_only, interactions_pending)

        def header_for(label: str) -> str:
            return f"[{product_label} | {record_id}] {title} - {label}"

        packed = _pack_sections(sections, header_for, self.max_chunk_chars)

        unverified_text = ""
        for kind, _, text in packed:
            if kind == "verification":
                body = text.split("\n", 1)[1] if "\n" in text else text
                unverified_text = (unverified_text + " | " + body.replace("\n", " ")).strip(" |")
        unverified_summary = unverified_text[:700]

        chunks: List[Dict[str, Any]] = []
        counters: Dict[str, int] = {}
        for index, (kind, label, text) in enumerate(packed):
            n = counters.get(kind, 0)
            counters[kind] = n + 1
            chunks.append({
                "chunk_id": f"{record_id}::{kind}::{n}",
                "text": text,
                "metadata": {
                    "record_id": record_id,
                    "record_title": title,
                    "product_id": product_id,
                    "product_key": product_key,
                    "product_name": product_label,
                    "section_type": kind,
                    "section": label[:200],
                    "chunk_index": index,
                    "chunks_in_record": len(packed),
                    "source_url": source_url,
                    "inspected_on": _first_date(source),
                    "status": status[:300],
                    "verification_level": verification_level,
                    "route_only": route_only,
                    "interactions_pending": interactions_pending,
                    "unverified_summary": unverified_summary,
                    "estimated_tokens": max(1, len(text) // 4),
                    "kb_version": self.kb_version,
                    "embedding_model": EMBEDDING_MODEL_NAME,
                    "privacy_checked": True,
                },
            })
        return chunks

    @staticmethod
    def _body(text: str) -> str:
        """Chunk text without its header line (used to detect duplicate knowledge)."""
        return text.split("\n", 1)[1] if "\n" in text else text

    def _gate_chunk(self, chunk: Dict[str, Any], seen_ids: Set[str], seen_bodies: Dict[str, str]) -> List[str]:
        """Final checks. Returns the list of reasons the chunk must be rejected."""
        problems: List[str] = []
        text = chunk["text"]
        body = self._body(text).strip()
        if len(body) < KB_MIN_CHUNK_CHARS:
            problems.append(f"text too short (< {KB_MIN_CHUNK_CHARS} chars)")
        if len(text) > self.max_chunk_chars + 40:
            problems.append(f"chunk longer than {self.max_chunk_chars} chars")
        if chunk["metadata"]["estimated_tokens"] > KB_MAX_CHUNK_TOKENS:
            problems.append("estimated tokens exceed limit")
        if chunk["chunk_id"] in seen_ids:
            problems.append("duplicate chunk_id")
        meta_text = " ".join(str(v) for v in chunk["metadata"].values())
        violations = find_privacy_violations(text + " " + meta_text)
        if violations:
            problems.append("privacy: " + ", ".join(violations))
        if len(body) >= 80:
            fp = _fingerprint(body)
            if fp in seen_bodies:
                problems.append(f"duplicate text (same as {seen_bodies[fp]})")
        return problems

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build_knowledge_base(self, rebuild: bool = True) -> KnowledgeBaseReport:
        """
        Builds the knowledge collection.

        rebuild=True  : drops the collection and rebuilds from the source.
        rebuild=False : upserts by chunk_id and removes chunks that no longer
                        exist in the source, so the result is identical.
        """
        report = KnowledgeBaseReport(
            kb_version=self.kb_version,
            collection_name=self.collection_name,
            source_path=str(self.source_path),
            embedding_model=EMBEDDING_MODEL_NAME,
        )

        # 1. Load ------------------------------------------------------
        try:
            data, report.source_sha256 = self.load_source()
        except Exception as exc:
            report.errors.append(f"Could not load source collection: {exc}")
            report.message = "Knowledge base build failed: source collection unavailable."
            return report

        pairs = self._iter_records(data)
        summary = data.get("collection_summary", {})
        report.records_expected = int(summary.get("total_records", 0))
        report.records_found = len(pairs)
        for pid, _ in pairs:
            key = PRODUCT_KEYS.get(pid, pid)
            report.records_by_product[key] = report.records_by_product.get(key, 0) + 1

        if report.records_expected and report.records_found != report.records_expected:
            report.errors.append(
                f"Source declares {report.records_expected} records but {report.records_found} were found."
            )
        expected_by_product = {
            "student_app": summary.get("student_application_records"),
            "internops": summary.get("internops_records"),
        }
        for key, expected in expected_by_product.items():
            found = report.records_by_product.get(key, 0)
            if expected is not None and found != expected:
                report.errors.append(f"Product {key}: expected {expected} records, found {found}.")

        # 2-4. Dedupe records, build chunks, gate chunks ----------------
        pruner = _Pruner()
        seen_record_ids: Dict[str, str] = {}
        seen_chunk_ids: Set[str] = set()
        seen_bodies: Dict[str, str] = {}
        ids: List[str] = []
        texts: List[str] = []
        metadatas: List[Dict[str, Any]] = []
        record_chunk_ids: Dict[str, List[str]] = {}
        unique_record_ids: List[str] = []

        for product_id, record in pairs:
            rid = str(record.get("record_id", "")).strip()
            if not rid:
                report.records_excluded.append({"record_id": "(missing)", "reason": "record has no record_id"})
                continue
            lowered = rid.lower()
            if lowered in seen_record_ids:
                report.duplicate_records.append(
                    {"record_id": rid, "reason": f"duplicate of {seen_record_ids[lowered]}"}
                )
                continue
            seen_record_ids[lowered] = rid
            unique_record_ids.append(rid)

            chunks = self.build_record_chunks(product_id, record, pruner)
            report.chunks_generated += len(chunks)
            accepted = 0
            for chunk in chunks:
                problems = self._gate_chunk(chunk, seen_chunk_ids, seen_bodies)
                if problems:
                    is_dup = any(p.startswith("duplicate") for p in problems)
                    if is_dup:
                        report.chunks_duplicate += 1
                    report.chunks_rejected += 1
                    report.rejected_chunks.append({"record_id": rid, "chunk_id": chunk["chunk_id"], "reasons": problems})
                    continue
                seen_chunk_ids.add(chunk["chunk_id"])
                body = self._body(chunk["text"]).strip()
                if len(body) >= 80:
                    seen_bodies[_fingerprint(body)] = chunk["chunk_id"]
                ids.append(chunk["chunk_id"])
                texts.append(chunk["text"])
                metadatas.append(chunk["metadata"])
                record_chunk_ids.setdefault(rid, []).append(chunk["chunk_id"])
                accepted += 1
            if accepted == 0:
                report.records_excluded.append({"record_id": rid, "reason": "no valid chunks produced"})

        report.fields_excluded_for_privacy = pruner.fields_excluded
        report.privacy_redactions = pruner.redactions
        report.warnings.extend(self.check_markdown_records(unique_record_ids))
        if report.errors:
            report.message = "Knowledge base build stopped: the source collection failed its consistency checks."
            return report

        if not ids:
            report.errors.append("No valid chunks were produced from the source collection.")
            report.message = "Knowledge base build stopped: zero valid chunks generated."
            return report

        # 5a. Compute and validate ALL embeddings BEFORE touching ChromaDB
        try:
            raw_embeddings = self._embed(texts)
            embeddings = [[float(x) for x in vec] for vec in raw_embeddings]
        except Exception as exc:
            report.errors.append(f"Embedding failed: {exc}")
            report.message = "Knowledge base build failed during embedding; existing index preserved."
            logger.error("KB embedding failed: %s", exc)
            return report

        if len(embeddings) != len(ids) or not embeddings or not embeddings[0]:
            report.errors.append(
                f"Embedding output mismatch: expected {len(ids)} vectors, got {len(embeddings)}."
            )
            report.message = "Knowledge base build stopped due to invalid embeddings; existing index preserved."
            return report

        emb_dim = len(embeddings[0])
        if self._embed_function is None and emb_dim != EMBEDDING_DIMENSION:
            report.errors.append(
                f"Embedding dimension mismatch: expected {EMBEDDING_DIMENSION}, got {emb_dim}."
            )
            report.message = "Knowledge base build stopped due to embedding dimension mismatch; existing index preserved."
            return report
        if any(len(vec) != emb_dim or not all(math.isfinite(x) for x in vec) for vec in embeddings):
            report.errors.append("Embeddings contain inconsistent dimensions or non-finite values.")
            report.message = "Knowledge base build stopped due to invalid embeddings; existing index preserved."
            return report
        report.embedding_dimension = emb_dim

        if self._pg_store is not None:
            pg_records: Dict[str, Dict[str, Any]] = {}
            pg_chunks: List[Dict[str, Any]] = []
            for cid, txt, meta, emb in zip(ids, texts, metadatas, embeddings):
                rid_m = str(meta["record_id"])
                if rid_m not in pg_records:
                    pg_records[rid_m] = {
                        "record_id": rid_m,
                        "product_id": str(meta.get("product_id", "")),
                        "product_key": str(meta["product_key"]),
                        "product_name": str(meta.get("product_name", "")),
                        "record_title": str(meta.get("record_title", "")),
                        "source_url": meta.get("source_url") or None,
                        "status": str(meta.get("status", "")),
                        "verification_level": str(meta.get("verification_level", "route_only")),
                        "route_only": bool(meta.get("route_only", True)),
                        "interactions_pending": bool(meta.get("interactions_pending", True)),
                        "privacy_checked": bool(meta.get("privacy_checked", False)),
                        "unverified_summary": str(meta.get("unverified_summary", "")),
                        "inspected_on": str(meta.get("inspected_on", "")),
                        "kb_version": self.kb_version,
                        "source_sha256": report.source_sha256,
                        "chunk_count": int(meta.get("chunks_in_record", 1)),
                        "metadata_json": meta,
                    }
                pg_chunks.append({"chunk_id": cid, "text": txt, "metadata": meta, "embedding": emb})

            indexed_by_product: Dict[str, int] = {}
            for rec in pg_records.values():
                pk = rec["product_key"]
                indexed_by_product[pk] = indexed_by_product.get(pk, 0) + 1

            manifest_payload = {
                "kb_version": self.kb_version,
                "collection_name": self.collection_name,
                "embedding_model": EMBEDDING_MODEL_NAME,
                "embedding_dimension": emb_dim,
                "source_sha256": report.source_sha256,
                "records_indexed": len(pg_records),
                "records_by_product": report.records_by_product,
                "indexed_records_by_product": indexed_by_product,
                "chunks_indexed": len(pg_chunks),
                "built_at": datetime.now(timezone.utc).isoformat(),
            }
            try:
                res = self._pg_store.upsert_kb_dataset(
                    records=list(pg_records.values()),
                    chunks=pg_chunks,
                    manifest=manifest_payload,
                    replace_existing=bool(rebuild),
                )
                report.collection_count = res.get("chunks", len(pg_chunks))
                report.chunks_indexed = len(pg_chunks)
                report.records_indexed = len(pg_records)
                report.all_records_accounted = (
                    report.records_indexed + len(report.records_excluded) + len(report.duplicate_records)
                    == report.records_found
                )
                report.success = report.all_records_accounted and report.records_indexed > 0
                report.message = (
                    f"Knowledge base v{self.kb_version} (pgvector) ready: "
                    f"{report.records_indexed}/{report.records_found} records, {report.chunks_indexed} chunks indexed."
                )
            except Exception as exc:
                report.errors.append(f"pgvector indexing failed: {exc}")
                report.message = "Knowledge base pgvector build failed; transaction rolled back."
            return report

        # 5b. Snapshot existing working index before modifying ChromaDB ---
        client = self._get_client()
        snapshot = self._snapshot_collection(client)
        need_reset = False
        if snapshot is None:
            need_reset = rebuild
        elif rebuild:
            old_embs = snapshot["embeddings"]
            old_dim = len(old_embs[0]) if old_embs else None
            old_space = (snapshot["metadata"] or {}).get("hnsw:space", "cosine")
            # Only drop/recreate if geometry/dimension changed; otherwise update in-place safely.
            need_reset = (old_dim is not None and old_dim != emb_dim) or (old_space != "cosine") or not snapshot["ids"]

        # 5c. Upsert + clean stale IDs with rollback on any error -------
        try:
            collection = self._get_collection(reset=need_reset)
            for start in range(0, len(ids), UPSERT_BATCH_SIZE):
                end = start + UPSERT_BATCH_SIZE
                collection.upsert(
                    ids=ids[start:end],
                    embeddings=embeddings[start:end],
                    documents=texts[start:end],
                    metadatas=metadatas[start:end],
                )
            existing = set(collection.get(include=["metadatas"])["ids"])
            stale = sorted(existing - set(ids))
            for start in range(0, len(stale), UPSERT_BATCH_SIZE):
                collection.delete(ids=stale[start:start + UPSERT_BATCH_SIZE])
            if not need_reset:
                try:
                    collection.modify(
                        metadata={
                            "kb_version": self.kb_version,
                            "embedding_model": EMBEDDING_MODEL_NAME,
                        }
                    )
                except Exception:
                    pass
        except Exception as exc:
            try:
                self._restore_collection(client, snapshot)
            except Exception as rb_exc:
                logger.warning("Rollback of collection '%s' failed: %s", self.collection_name, rb_exc)
            report.errors.append(f"Indexing failed: {exc}")
            report.message = "Knowledge base build failed during indexing; existing index preserved."
            logger.error("KB indexing failed (rolled back): %s", exc)
            return report

        # 6. Verify against ChromaDB itself -----------------------------
        got_after = collection.get(include=["metadatas", "embeddings"])
        stored_ids = set(got_after["ids"])
        report.collection_count = collection.count()
        report.chunks_indexed = len(stored_ids & set(ids))
        indexed_records = {rid for rid, cids in record_chunk_ids.items() if set(cids) <= stored_ids}
        report.records_indexed = len(indexed_records)
        for rid in unique_record_ids:
            if rid in record_chunk_ids and rid not in indexed_records:
                report.records_excluded.append({"record_id": rid, "reason": "chunks missing from ChromaDB after upsert"})

        accounted = report.records_indexed + len(report.records_excluded) + len(report.duplicate_records)
        report.all_records_accounted = accounted == report.records_found

        if report.collection_count != len(ids):
            report.errors.append(
                f"Collection holds {report.collection_count} chunks but {len(ids)} were indexed."
            )

        post_embs = got_after.get("embeddings")
        if post_embs is None or len(post_embs) != len(ids):
            report.errors.append("Post-build check found missing embeddings in ChromaDB.")

        report.success = (
            not report.errors
            and report.all_records_accounted
            and report.records_indexed > 0
            and not report.records_excluded
        )
        if not report.success:
            self._restore_collection(client, snapshot)
            report.message = "Knowledge base build failed verification; existing index preserved."
            return report

        indexed_by_product: Dict[str, int] = {}
        seen_indexed: Set[str] = set()
        for meta in metadatas:
            rid_m = meta["record_id"]
            if rid_m in indexed_records and rid_m not in seen_indexed:
                seen_indexed.add(rid_m)
                pkey = meta["product_key"]
                indexed_by_product[pkey] = indexed_by_product.get(pkey, 0) + 1

        report.message = (
            f"Knowledge base v{self.kb_version} ready: {report.records_indexed}/{report.records_found} records, "
            f"{report.chunks_indexed} chunks indexed."
        )
        self._write_manifest(report, indexed_by_product=indexed_by_product)
        logger.info("KB build: %s", report.message)
        return report

    def _write_manifest(
        self,
        report: KnowledgeBaseReport,
        indexed_by_product: Optional[Dict[str, int]] = None,
    ) -> None:
        manifest = {
            "kb_version": report.kb_version,
            "collection_name": report.collection_name,
            "embedding_model": report.embedding_model,
            "embedding_dimension": report.embedding_dimension,
            "source_sha256": report.source_sha256,
            "records_indexed": report.records_indexed,
            "records_by_product": report.records_by_product,
            "indexed_records_by_product": indexed_by_product or report.records_by_product,
            "chunks_indexed": report.chunks_indexed,
            "built_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        except OSError as exc:  # not fatal; the collection itself is already persisted
            report.warnings.append(f"Could not write manifest: {exc}")

    # ------------------------------------------------------------------
    # Status (safe for other teams to call at any time)
    # ------------------------------------------------------------------

    def get_collection_count(self) -> int:
        if self._pg_store is not None:
            try:
                return self._pg_store.count()
            except Exception:
                return 0
        try:
            col = self._get_existing_collection()
            return col.count() if col is not None else 0
        except Exception:
            return 0

    def status(self) -> Dict[str, Any]:
        """Describes whether the persisted knowledge base is verified and ready to query."""
        if self._pg_store is not None:
            manifest = self._pg_store.get_manifest() or {}
            stats = self._pg_store.summary_stats()
            issues: List[str] = []
            if not manifest:
                issues.append("Knowledge base manifest is missing in PostgreSQL.")
            count = int(stats.get("chunk_count") or 0)
            verified_records = int(stats.get("verified_records_count") or 0)
            actual_dim = stats.get("embedding_dimension")
            if count <= 0:
                issues.append(f"PostgreSQL pgvector KB '{self.collection_name}' is empty (0 chunks).")
            if manifest:
                if manifest.get("chunks_indexed") != count:
                    issues.append(
                        f"Chunk count mismatch: pgvector holds {count}, manifest expects {manifest.get('chunks_indexed')}."
                    )
                if manifest.get("records_indexed") != verified_records:
                    issues.append(
                        f"Record count mismatch: pgvector holds {verified_records} records, manifest expects {manifest.get('records_indexed')}."
                    )
            return {
                "ready": len(issues) == 0,
                "readiness_issues": issues,
                "storage_backend": "postgres_pgvector",
                "kb_version": self.kb_version,
                "collection_name": self.collection_name,
                "chunk_count": count,
                "records_indexed": manifest.get("records_indexed"),
                "verified_records_count": verified_records,
                "records_by_product": manifest.get("records_by_product"),
                "embedding_model": manifest.get("embedding_model", EMBEDDING_MODEL_NAME),
                "embedding_dimension": actual_dim,
                "built_at": manifest.get("built_at"),
                "source_changed_since_build": None,
            }
        manifest: Dict[str, Any] = {}
        manifest_valid = False
        if self.manifest_path.is_file():
            try:
                loaded = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    manifest = loaded
                    manifest_valid = True
            except (OSError, ValueError):
                manifest = {}

        issues: List[str] = []
        if not manifest_valid:
            issues.append("Knowledge base manifest is missing or unreadable.")
        elif manifest.get("collection_name") != self.collection_name:
            issues.append(
                f"Manifest collection_name '{manifest.get('collection_name')}' "
                f"does not match '{self.collection_name}'."
            )

        col = self._get_existing_collection()
        verified_records = 0
        actual_dim: Optional[int] = None
        col_meta: Dict[str, Any] = {}
        if col is None:
            count = 0
            issues.append(f"ChromaDB collection '{self.collection_name}' does not exist.")
        else:
            count = col.count()
            col_meta = dict(col.metadata or {})
            if count <= 0:
                issues.append("ChromaDB collection is empty (0 chunks).")
            else:
                got = col.get(include=["documents", "metadatas", "embeddings"])
                g_ids = got.get("ids") or []
                g_docs = got.get("documents") or []
                g_metas = got.get("metadatas") or []
                g_embs = got.get("embeddings")

                if len(g_ids) != count:
                    issues.append(f"ChromaDB returned {len(g_ids)} rows for count={count}.")
                if g_embs is None or len(g_embs) != len(g_ids):
                    issues.append("Stored embeddings are missing or incomplete.")
                else:
                    if hasattr(g_embs, "ndim") and g_embs.ndim == 2:
                        dims = {int(g_embs.shape[1])} if g_embs.shape[0] > 0 else set()
                    else:
                        dims = {len(vec) for vec in g_embs if vec is not None}
                    if len(dims) != 1 or 0 in dims:
                        issues.append(f"Inconsistent stored embedding dimensions: {sorted(dims)}.")
                    else:
                        actual_dim = next(iter(dims))
                        if self._embed_function is None and actual_dim != EMBEDDING_DIMENSION:
                            issues.append(
                                f"Stored embedding dimension {actual_dim} != expected {EMBEDDING_DIMENSION}."
                            )

                if any(not isinstance(d, str) or not d.strip() for d in g_docs):
                    issues.append("One or more indexed chunks have empty document text.")

                rids: Set[str] = set()
                by_product: Dict[str, Set[str]] = {}
                for meta in g_metas:
                    m = meta or {}
                    rid = str(m.get("record_id") or "").strip()
                    pkey = str(m.get("product_key") or "").strip()
                    stype = str(m.get("section_type") or "").strip()
                    if not rid or not pkey or not stype:
                        issues.append("One or more chunks are missing required indexing metadata.")
                        break
                    rids.add(rid)
                    by_product.setdefault(pkey, set()).add(rid)
                verified_records = len(rids)
                actual_by_product = {k: len(v) for k, v in by_product.items()}

                if manifest_valid:
                    m_chunks = manifest.get("chunks_indexed")
                    m_records = manifest.get("records_indexed")
                    if not isinstance(m_chunks, int) or m_chunks <= 0 or count != m_chunks:
                        issues.append(
                            f"Chunk count mismatch: ChromaDB holds {count}, manifest expects {m_chunks}."
                        )
                    if not isinstance(m_records, int) or m_records <= 0 or verified_records != m_records:
                        issues.append(
                            f"Record count mismatch: ChromaDB holds {verified_records} records, manifest expects {m_records}."
                        )
                    expected_by_product = (
                        manifest.get("indexed_records_by_product") or manifest.get("records_by_product")
                    )
                    if isinstance(expected_by_product, dict) and actual_by_product != expected_by_product:
                        issues.append(
                            f"Product distribution mismatch: ChromaDB {actual_by_product} != manifest {expected_by_product}."
                        )

        expected_model = manifest.get("embedding_model", EMBEDDING_MODEL_NAME) if manifest_valid else EMBEDDING_MODEL_NAME
        if col is not None and col_meta.get("embedding_model") and col_meta["embedding_model"] != expected_model:
            issues.append(
                f"Collection embedding model '{col_meta.get('embedding_model')}' != '{expected_model}'."
            )
        if manifest_valid and manifest.get("embedding_model") != EMBEDDING_MODEL_NAME:
            issues.append(
                f"Manifest embedding model '{manifest.get('embedding_model')}' != '{EMBEDDING_MODEL_NAME}'."
            )

        source_changed = None
        if manifest.get("source_sha256") and self.source_path.is_file():
            source_changed = hashlib.sha256(self.source_path.read_bytes()).hexdigest() != manifest["source_sha256"]

        return {
            "ready": len(issues) == 0,
            "readiness_issues": issues,
            "kb_version": self.kb_version,
            "collection_name": self.collection_name,
            "chunk_count": count,
            "records_indexed": manifest.get("records_indexed"),
            "verified_records_count": verified_records,
            "records_by_product": manifest.get("records_by_product"),
            "embedding_model": expected_model,
            "embedding_dimension": actual_dim,
            "built_at": manifest.get("built_at"),
            "source_changed_since_build": source_changed,
        }

    def is_ready(self) -> bool:
        return bool(self.status()["ready"])

    # ------------------------------------------------------------------
    # Retrieval interface (Phase 7 / Phase 8)
    # ------------------------------------------------------------------

    def get_record(self, record_id: str) -> List[Dict[str, Any]]:
        """Returns every stored chunk of a record, in order. No embedding needed."""
        if self._pg_store is not None:
            return self._pg_store.get_record(record_id)
        col = self._get_existing_collection()
        if col is None:
            return []
        got = col.get(where={"record_id": record_id}, include=["documents", "metadatas"])
        rows = [
            {"chunk_id": cid, "text": doc, "metadata": meta}
            for cid, doc, meta in zip(got["ids"], got["documents"], got["metadatas"])
        ]
        return sorted(rows, key=lambda r: r["metadata"].get("chunk_index", 0))

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        product: Optional[str] = None,
        auto_detect_product: bool = True,
        min_similarity: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Semantic search over the knowledge base.

        Returns a dict with a stable schema:
          status            'ok' | 'no_match' | 'empty_query' | 'kb_empty' | 'error'
          answerable        True only when grounded documentation was found
          product_filter    'student_app' | 'internops' | None (what was applied)
          detected_product  product named in the query text, if any
          ambiguous_products True when results span both products and none was requested
          results           [{rank, chunk_id, record_id, title, product_key, product_name,
                              section, score, similarity, text, source_url,
                              verification_level, route_only, limitations}]
          records           one entry per record found (rank order) with its limitations
          grounding_notice  what the answering step may and may not claim
          message           short human-readable summary
        """
        out: Dict[str, Any] = {
            "query": query, "status": "ok", "answerable": False, "product_filter": None,
            "detected_product": None, "ambiguous_products": False,
            "results": [], "records": [], "grounding_notice": "", "message": "",
        }
        cleaned = " ".join((query or "").split())[:1000]
        if not cleaned:
            out.update(status="empty_query", message="Query is empty.",
                       grounding_notice="No query was provided.")
            return out

        if product is not None and product not in PRODUCT_LABELS:
            out.update(status="error", message=f"Unknown product '{product}'. Use one of {sorted(PRODUCT_LABELS)}.")
            return out

        detected = detect_product(cleaned)
        out["detected_product"] = detected
        applied = product or (detected if auto_detect_product else None)
        out["product_filter"] = applied

        try:
            if self._pg_store is not None:
                total = self._pg_store.count()
                if total == 0:
                    out.update(status="kb_empty", message="Knowledge base is empty. Run the Phase 6 build first.",
                               grounding_notice="No knowledge is available. Do not answer from memory.")
                    return out
                n_results = min(total, max(top_k * 6, 40))
                where_filter = {"product_key": applied} if applied else None
                pg_ids, pg_docs, pg_metas, pg_dists = self._pg_store.query_chunks(
                    query_embedding=self._embed([cleaned])[0],
                    n_results=n_results,
                    where=where_filter,
                )
                raw = {
                    "ids": [pg_ids],
                    "documents": [pg_docs],
                    "metadatas": [pg_metas],
                    "distances": [pg_dists],
                }
            else:
                collection = self._get_existing_collection()
                total = collection.count() if collection is not None else 0
                if total == 0:
                    out.update(status="kb_empty", message="Knowledge base is empty. Run the Phase 6 build first.",
                               grounding_notice="No knowledge is available. Do not answer from memory.")
                    return out

                n_results = min(total, max(top_k * 6, 40))
                kwargs: Dict[str, Any] = {
                    "query_embeddings": self._embed([cleaned]),
                    "n_results": n_results,
                    "include": ["documents", "metadatas", "distances"],
                }
                if applied:
                    kwargs["where"] = {"product_key": applied}
                raw = collection.query(**kwargs)
        except Exception as exc:
            logger.error("KB retrieval failed: %s", exc)
            out.update(status="error", message=f"Retrieval failed: {exc}",
                       grounding_notice="Retrieval failed. Do not answer from memory.")
            return out

        floor = self.min_similarity if min_similarity is None else min_similarity
        q_tokens = _tokens(cleaned)
        doc_tokens = [_tokens(doc) for doc in raw["documents"][0]]
        # Rare words count more: "people" says more than a word found in every candidate.
        n_docs = max(len(doc_tokens), 1)
        weight = {
            t: math.log(1.0 + n_docs / (1 + sum(1 for d in doc_tokens if t in d))) for t in q_tokens
        }
        total_weight = sum(weight.values()) or 1.0
        scored = []
        for cid, doc, meta, dist, d_tok in zip(
            raw["ids"][0], raw["documents"][0], raw["metadatas"][0], raw["distances"][0], doc_tokens
        ):
            similarity = 1.0 - float(dist)
            overlap = sum(weight[t] for t in q_tokens if t in d_tok) / total_weight if q_tokens else 0.0
            relevant = similarity >= floor and (
                overlap >= KB_MIN_KEYWORD_OVERLAP or similarity >= self.strong_similarity
            )
            if relevant:
                scored.append((similarity + LEXICAL_WEIGHT * overlap, similarity, cid, doc, meta))
        scored.sort(key=lambda t: t[0], reverse=True)

        if not scored:
            out.update(
                status="no_match",
                message="No documented knowledge matched this query.",
                grounding_notice=(
                    "The knowledge base has no documentation for this query. Say that this is not documented; "
                    "do not answer from memory or invent details."
                ),
            )
            return out

        seen_records: Dict[str, Dict[str, Any]] = {}
        for rank, (score, similarity, cid, doc, meta) in enumerate(scored[:top_k], start=1):
            limitations = [s.strip() for s in (meta.get("unverified_summary") or "").split("|") if s.strip()]
            out["results"].append({
                "rank": rank, "chunk_id": cid, "record_id": meta.get("record_id"),
                "title": meta.get("record_title"), "product_key": meta.get("product_key"),
                "product_name": meta.get("product_name"), "section": meta.get("section"),
                "score": round(score, 4), "similarity": round(similarity, 4), "text": doc,
                "source_url": meta.get("source_url") or None,
                "verification_level": meta.get("verification_level"),
                "route_only": bool(meta.get("route_only")),
                "interactions_pending": bool(meta.get("interactions_pending")),
                "limitations": limitations,
            })
            rid = meta.get("record_id")
            if rid not in seen_records:
                seen_records[rid] = {
                    "record_id": rid, "title": meta.get("record_title"),
                    "product_key": meta.get("product_key"), "product_name": meta.get("product_name"),
                    "source_url": meta.get("source_url") or None,
                    "verification_level": meta.get("verification_level"),
                    "route_only": bool(meta.get("route_only")),
                    "interactions_pending": bool(meta.get("interactions_pending")),
                    "limitations": limitations,
                }
        out["records"] = list(seen_records.values())
        out["answerable"] = True

        products_hit = {r["product_key"] for r in out["records"]}
        out["ambiguous_products"] = applied is None and len(products_hit) > 1

        notices = ["Answer only from the retrieved text. Do not add details that are not in it."]
        route_only_records = [r["record_id"] for r in out["records"] if r["route_only"]]
        interaction_pending_records = [
            r["record_id"]
            for r in out["records"]
            if not r["route_only"] and r["interactions_pending"]
        ]
        if route_only_records:
            notices.append(
                "These records document the route/navigation only, not the page content: "
                + ", ".join(route_only_records)
                + ". State that the page content is not documented instead of describing it."
            )
        if interaction_pending_records:
            notices.append(
                "These records document visible UI/content only, while interaction behaviour remains unverified: "
                + ", ".join(interaction_pending_records)
                + ". Describe only the documented visible layout and controls, and note that interactions are untested."
            )
        if any(r["limitations"] for r in out["records"]):
            notices.append("Each record lists what is not verified; mention those limits when relevant.")
        if out["ambiguous_products"]:
            notices.append(
                "Results come from both UpToSkills Student Application and InternOps Portal. "
                "Keep the products separate, or ask which product the user means."
            )
        out["grounding_notice"] = " ".join(notices)
        out["message"] = f"{len(out['results'])} chunks from {len(out['records'])} records."
        return out

    @staticmethod
    def format_context(result: Dict[str, Any]) -> str:
        """Builds one text block for the answer-generation step (Phase 9)."""
        if not result.get("results"):
            return result.get("grounding_notice", "")
        parts = [f"GROUNDING RULES: {result['grounding_notice']}", ""]
        for hit in result["results"]:
            parts.append(f"--- {hit['record_id']} ({hit['product_name']}) | {hit['section']} ---")
            parts.append(hit["text"])
            parts.append("")
        return "\n".join(parts).strip()

    def test_search(self, query: str, top_k: int = 3, product: Optional[str] = None) -> List[Dict[str, Any]]:
        """Backwards-compatible quick check used by the Streamlit dashboard."""
        return self.retrieve(query, top_k=top_k, product=product)["results"]


# ----------------------------------------------------------------------
# Module-level access for other teams
# ----------------------------------------------------------------------

_default_manager: Optional[KnowledgeBaseManager] = None


def get_retriever(**kwargs: Any) -> KnowledgeBaseManager:
    """Shared manager for the running application (created once, reads the persisted KB)."""
    global _default_manager
    if kwargs or _default_manager is None:
        _default_manager = KnowledgeBaseManager(**kwargs)
    return _default_manager


def retrieve_knowledge(query: str, top_k: int = 5, product: Optional[str] = None) -> Dict[str, Any]:
    """One-call retrieval entry point for the query-processing team."""
    return get_retriever().retrieve(query, top_k=top_k, product=product)


# ----------------------------------------------------------------------
# Command line:  python -m backend.ingestion.knowledge_base build|status|search|calibrate
# ----------------------------------------------------------------------

_CALIBRATION_PROBES = [
    ("in-scope", "InternOps Create New Request form fields"),
    ("in-scope", "AI Interview proctoring and trust score"),
    ("in-scope", "student dashboard sidebar navigation"),
    ("out-of-scope", "recipe for chocolate cake"),
    ("out-of-scope", "weather forecast for Paris tomorrow"),
    ("out-of-scope", "who won the cricket world cup final"),
]


def _main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="UpToSkills knowledge base (Phase 6)")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="build / rebuild the knowledge base")
    b.add_argument("--source", help="path to uptoskills_collection.json")
    b.add_argument("--no-rebuild", action="store_true", help="upsert instead of dropping the collection")
    sub.add_parser("status", help="show persisted knowledge base status")
    s = sub.add_parser("search", help="run a test query")
    s.add_argument("query")
    s.add_argument("--product", choices=sorted(PRODUCT_LABELS))
    s.add_argument("--top-k", type=int, default=5)
    sub.add_parser("calibrate", help="print similarity scores to help choose KB_MIN_SIMILARITY")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    manager = KnowledgeBaseManager(source_path=getattr(args, "source", None))

    if args.command == "build":
        report = manager.build_knowledge_base(rebuild=not args.no_rebuild)
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return 0 if report.success else 1
    if args.command == "status":
        print(json.dumps(manager.status(), indent=2))
        return 0 if manager.is_ready() else 1
    if args.command == "search":
        result = manager.retrieve(args.query, top_k=args.top_k, product=args.product)
        print(f"status={result['status']} product_filter={result['product_filter']} :: {result['message']}")
        for hit in result["results"]:
            print(f"{hit['rank']}. {hit['record_id']} [{hit['product_key']}] sim={hit['similarity']} :: {hit['section']}")
        print("\n" + result["grounding_notice"])
        return 0
    if args.command == "calibrate":
        for kind, probe in _CALIBRATION_PROBES:
            r = manager.retrieve(probe, top_k=1, min_similarity=-1.0)
            top = r["results"][0]["similarity"] if r["results"] else None
            print(f"{kind:13s} top similarity={top}  query={probe!r}")
        print(f"\nCurrent KB_MIN_SIMILARITY = {manager.min_similarity}, KB_STRONG_SIMILARITY = {manager.strong_similarity}. "
              "Set KB_MIN_SIMILARITY just below the lowest in-scope score and above the highest out-of-scope score.")
        return 0
    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(_main())