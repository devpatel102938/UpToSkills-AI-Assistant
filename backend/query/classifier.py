"""
Modular heuristic query classifiers for Phase 7:
- Intent classification (navigation, information, procedural, support, unknown)
- Domain classification (student_app, internops, ambiguous, conflicting, out-of-domain)
- Catalog-grounded module and feature identification
- Explainable heuristic routing score calculation and ambiguity evaluation

Note: All confidence scores are deterministic heuristic routing scores in
[0.0, 1.0], NOT calibrated statistical probabilities.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from backend.query.catalog import CANONICAL_PRODUCT_NAMES, KnowledgeCatalog, ModulePatternSpec
from backend.query.models import IntentType, PreprocessedQuery, ProductDomain, QueryConfig

# Explicit product indicators -------------------------------------------------
_INTERNOPS_STRONG_RE = re.compile(
    r"\b(?:internops|intern\s+ops|intern\s+portal|internops\s+portal|internops\.uptoskills\.com)\b",
    re.I,
)
_INTERNOPS_CONTEXT_RE = re.compile(
    r"\b(?:intern\s+dashboard|my\s+manager|manager\s+review|weekly\s+scorecard|intern\s+code)\b",
    re.I,
)
_STUDENT_STRONG_RE = re.compile(
    r"\b(?:student\s+app(?:lication)?|student[-\s]dashboard|student\s+portal|public\s+website"
    r"|uptoskills\s+(?:app|website|site|homepage))\b",
    re.I,
)
_STUDENT_CONTEXT_RE = re.compile(
    r"\b(?:prospective\s+intern|campus\s+placement|for\s+students|student\s+account)\b",
    re.I,
)

# Explicit external products, tools, and programming stacks (OOD unless anchored
# by an explicit UpToSkills / InternOps / unique-feature cue) ----------------
_EXTERNAL_PRODUCT_RE = re.compile(
    r"\b(?:"
    r"jira|trello|asana|notion|linear|clickup|monday\.com|basecamp|"
    r"slack|microsoft\s+teams|ms\s+teams|discord|zoom|google\s+meet|webex|"
    r"google\s+classroom|canvas|moodle|blackboard|coursera|udemy|edx|khan\s+academy|"
    r"linkedin|indeed|internshala|naukri|glassdoor|wellfound|angellist|"
    r"github|gitlab|bitbucket|confluence|stackoverflow|stack\s+overflow|"
    r"salesforce|hubspot|zendesk|servicenow|freshdesk|workday|sap|zoho|"
    r"python|javascript|typescript|java|c\+\+|golang|rust|ruby|php|sql\s+server|"
    r"django|flask|fastapi|react|angular|vue|next\.?js|node\.?js|express|"
    r"aws|azure|gcp|docker|kubernetes|terraform|vs\s*code|excel|google\s+sheets|"
    r"airbnb|uber|amazon|flipkart|netflix|spotify|whatsapp|instagram"
    r")\b",
    re.I,
)

# Brand or UpToSkills-exclusive anchor terms that confirm UpToSkills context
# even when external tools/concepts appear in the same sentence.
_BRAND_ANCHOR_RE = re.compile(
    r"\b(?:"
    r"uptoskills|internops|intern\s+ops|intern\s+portal|internops\.uptoskills\.com|"
    r"skillo|student\s+app(?:lication)?|student[-\s]dashboard|intern\s+dashboard|"
    r"jobflow|aura\s+quests?|startupthon|skill\s+leagues?|explore\s+all\s+leagues|"
    r"elite\s+pro|hall\s+of\s+fame|campus\s+ambassador|ai\s+practice\s+hub|"
    r"weekly\s+scorecard|completion\s+form|portal\s+requests?"
    r")\b",
    re.I,
)

# Cross-product transition vs comparison vs contradictory containment cues ----
_INSIDE_CONTAINMENT_RE = re.compile(
    r"\binside\s+(?:the\s+)?(?:internops|intern\s+portal|student\s+app(?:lication)?|student[-\s]dashboard)\b",
    re.I,
)
_IN_CONFLICT_RE = re.compile(
    r"\b(?:"
    r"in\s+(?:the\s+)?student\s+application\b.*\b(?:internops|intern\s+portal)\b|"
    r"in\s+(?:the\s+)?internops(?:\s+portal)?\b.*\b(?:student\s+app(?:lication)?|my\s+internships|jobflow)\b"
    r")",
    re.I,
)
_PYTHON_LIB_REQUEST_RE = re.compile(r"\b(?:python|http|urllib|axios)\s+requests?\b", re.I)
_TRANSITION_FROM_PUBLIC_RE = re.compile(
    r"(?:"
    r"\b(?:get\s+to|go\s+to|navigate\s+to|reach|access|open|enter|move\s+to|switch\s+to)\b.*\b(?:intern\s*portal|internops)\b.*\bfrom\b.*\b(?:public\s+website|uptoskills(?:\s+(?:website|site|app|homepage))?|student\s+app(?:lication)?|intern\s+with\s+uptoskills|website|homepage)\b"
    r"|\bfrom\b.*\b(?:public\s+website|uptoskills(?:\s+(?:website|site|app|homepage))?|student\s+app(?:lication)?|intern\s+with\s+uptoskills|website|homepage)\b.*\bto\b.*\b(?:intern\s*portal|internops)\b"
    r"|\b(?:link|connection|relationship|transition|path)\s+between\b.*\b(?:public\s+website|uptoskills|student\s+app(?:lication)?|intern\s+with\s+uptoskills)\b.*\b(?:intern\s*portal|internops)\b"
    r")",
    re.I,
)
_COMPARISON_RE = re.compile(
    r"\b(?:compare|comparison|difference(?:s)?\s+between|differ(?:s)?\s+from|versus|vs\.?|distinguish\s+between)\b",
    re.I,
)
_GENERIC_APPLY_RE = re.compile(
    r"^\s*(?:where|how)\s+(?:can|do|should|could)\s+i\s+apply\b[?!.]*$",
    re.I,
)

# Shared platform guard terms (prevent false OOD on vague UpToSkills queries) -
_PLATFORM_TERMS: Set[str] = {
    "uptoskills", "internops", "skillo", "dashboard", "portal", "task", "tasks",
    "internship", "internships", "intern", "student", "certificate", "certificates",
    "notification", "notifications", "attendance", "rating", "ratings", "scorecard",
    "meeting", "meetings", "request", "requests", "notice", "notices", "session",
    "sessions", "profile", "account", "league", "leagues", "arena", "event",
    "events", "competition", "competitions", "hackathon", "hackathons", "startupthon",
    "aura", "quest", "quests", "academics", "award", "awards", "subscription",
    "pricing", "rookie", "referral", "refer", "onboarding", "resume", "jobflow",
    "jobfair", "fairs", "ambassador", "faq", "faqs", "guide", "guides", "interview",
    "assessment", "credits", "completion", "thrill", "enterprise", "community",
    "communities", "insights", "bookmark", "login",
}

# Explicit out-of-domain cues ------------------------------------------------
_OOD_PATTERNS: Tuple["re.Pattern[str]", ...] = (
    re.compile(r"\b(?:capital\s+of|president\s+of|prime\s+minister\s+of|population\s+of)\b", re.I),
    re.compile(r"\b(?:weather|forecast|temperature|rain\s+tomorrow|humidity)\b", re.I),
    re.compile(r"\b(?:recipe|ingredients|how\s+to\s+cook|how\s+to\s+bake|chocolate\s+cake)\b", re.I),
    re.compile(r"\b(?:cricket|world\s+cup|football|fifa|nba|ipl|movie|lyrics|song)\b", re.I),
    re.compile(r"\b(?:translate\s+.*\s+to|bitcoin|crypto|stock\s+market|horoscope)\b", re.I),
)

# Intent patterns -------------------------------------------------------------
_SUPPORT_STRONG: Tuple[Tuple["re.Pattern[str]", float, str], ...] = (
    (re.compile(r"\b(?:not\s+loading|isn't\s+loading|won't\s+load|not\s+opening)\b", re.I), 0.92, "not loading"),
    (re.compile(r"\b(?:is\s+blocked|are\s+blocked|blocked\s+from|keeps\s+failing|not\s+working|doesn't\s+work|stopped\s+working|broken)\b", re.I), 0.90, "blocked / not working / broken"),
    (re.compile(r"\b(?:unable\s+to|can't|cannot|won't\s+let\s+me|failed\s+to)\b", re.I), 0.84, "failure / blocked action"),
    (re.compile(r"\b(?:crashing|freeze|blank\s+screen|error\s+(?:code|message)|404|500)\b", re.I), 0.88, "error / crash"),
    (re.compile(r"\b(?:is\s+missing|missing\s+from|cannot\s+see\s+my|disappeared|locked\s+out)\b", re.I), 0.82, "missing / locked"),
    (re.compile(r"\b(?:troubleshoot|bug|glitch|issue\s+with|problem\s+with)\b", re.I), 0.78, "issue / problem"),
)
_SUPPORT_WEAK_ISSUE_RE = re.compile(r"\b(?:error|issue|problem|locked|missing|stuck|blocked|muted)\b", re.I)

_NAV_STRONG: Tuple[Tuple["re.Pattern[str]", float, str], ...] = (
    (re.compile(r"\bwhere\s+(?:can|do|should|could)\s+i\b", re.I), 0.93, "where can i"),
    (re.compile(r"(?:^|(?:[.?!;:,]|\.\.\.)\s+)where\s+(?:is|are)\b", re.I), 0.92, "where is/are"),
    (re.compile(r"\b(?:where\s+to\s+find|find\s+my|locate\s+my|which\s+menu|which\s+tab|which\s+page)\b", re.I), 0.86, "location cue"),
    (re.compile(r"\b(?:navigate\s+(?:to|from)|go\s+(?:to|from)|take\s+me\s+to|how\s+(?:do|can)\s+i\s+(?:get\s+(?:to|from)|reach|find))\b", re.I), 0.86, "navigation route cue"),
    (re.compile(r"\b(?:sidebar|menu\s+item|route\s+for|url\s+for|link\s+to)\b", re.I), 0.80, "menu/route reference"),
    (re.compile(r"^\s*(?:open|show|go\s+to|find)\s+[a-z0-9\s'-]{2,60}[?!.]?$", re.I), 0.78, "direct navigation command"),
)

_PROC_STRONG: Tuple[Tuple["re.Pattern[str]", float, str], ...] = (
    (re.compile(r"\bhow\s+(?:do|can|should|would)\s+i\b", re.I), 0.90, "how do/can i"),
    (re.compile(r"(?:^|(?:[.?!;:,]|\.\.\.)\s+)how\s+to\b|\bsteps\s+to\b|\bstep[-\s]+by[-\s]+step\b", re.I), 0.88, "how-to / steps"),
    (re.compile(r"\b(?:walk\s+me\s+through|procedure\s+(?:for|to)|process\s+(?:to|for))\b", re.I), 0.84, "procedure request"),
    (re.compile(r"\bcan\s+i\s+(?:apply|submit|create|upload|revoke|buy|purchase|edit|update|register|join|download|link|connect|use|access|import|export|check|view)\b", re.I), 0.78, "action eligibility/how-to"),
)

_INFO_STRONG: Tuple[Tuple["re.Pattern[str]", float, str], ...] = (
    (re.compile(r"\bwhat\s+happens\s+(?:when|if|after|once|while)\b", re.I), 0.88, "what happens when/if"),
    (re.compile(r"(?:^|(?:[.?!;:,]|\.\.\.)\s+)what\s+(?:is|are|does|do)\b", re.I), 0.90, "what is/are/does"),
    (re.compile(r"(?:^|(?:[.?!;:,]|\.\.\.)\s+)what\s+(?:[a-z0-9'\-]+\s+){0,5}(?:is|are|do|does|can)\b", re.I), 0.86, "what question"),
    (re.compile(r"\bhow\s+(?:does|do\s+(?!i\b))", re.I), 0.88, "how does/do question"),
    (re.compile(r"\bwhy\s+(?:is|are|do|does|did|won't|can't)\b", re.I), 0.76, "why question"),
    (re.compile(r"\b(?:tell\s+me\s+about|explain|describe|overview\s+of|details\s+(?:about|of|on))\b", re.I), 0.86, "overview / explanation"),
    (re.compile(r"\b(?:difference\s+between|compare|vs\.?|versus|meaning\s+of)\b", re.I), 0.88, "comparison / definition"),
    (re.compile(r"\b(?:does|do|is|are)\s+(?:the\s+)?[a-z0-9\s]{2,35}\s+(?:support|include|offer|have|cost|free|read-only|proctored)\b", re.I), 0.82, "feature capability question"),
    (re.compile(r"\bwhat\s+(?:filters|columns|tabs|sections|options|features|plans|categories|languages|fields)\b", re.I), 0.88, "UI/feature schema question"),
    (re.compile(r"\b(?:filters|layout|fields|columns|overview|categories|features|pricing|comparison)\b(?:\s+and\s+\w+)*[?.]?$", re.I), 0.78, "feature schema/overview lookup"),
    (re.compile(r"\b(?:who|when|which)\s+(?:is|are|was|won)\b", re.I), 0.74, "factual wh-question"),
)


def _find_matched_phrase_span(text_lower: str, phrase: str) -> Optional[Tuple[int, int]]:
    """Returns (start, end) character span for whole-phrase match, or None."""
    escaped = re.escape(phrase.lower())
    pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
    match = re.search(pattern, text_lower)
    return match.span() if match else None


def _phrase_in_text(text_lower: str, phrase: str) -> bool:
    """Checks exact word/phrase boundary match without partial-word false hits."""
    return _find_matched_phrase_span(text_lower, phrase) is not None


def _dedupe_preserve(items: Sequence[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _clamp_score(value: float) -> float:
    return round(max(0.0, min(1.0, float(value))), 4)


@dataclass
class IntentClassification:
    intent: IntentType
    confidence: float
    reasons: List[str] = field(default_factory=list)
    scores: Dict[str, float] = field(default_factory=dict)


@dataclass
class DomainModuleMatch:
    domain: Optional[ProductDomain]
    module: Optional[str]
    feature: Optional[str]
    domain_confidence: float
    module_confidence: float
    is_in_domain: bool
    needs_clarification: bool
    clarification_reason: Optional[str]
    clarification_questions: List[str]
    candidate_domains: List[ProductDomain]
    candidate_record_ids: List[str]
    matched_record_route_only: Optional[bool]
    reasons: List[str] = field(default_factory=list)
    scores: Dict[str, float] = field(default_factory=dict)
    relation_kind: Optional[str] = None


class IntentClassifier:
    """Rule-based explainable intent classifier returning a heuristic routing score."""

    def classify(self, preprocessed: PreprocessedQuery, config: QueryConfig) -> IntentClassification:
        if not preprocessed.is_valid:
            return IntentClassification(
                intent="unknown",
                confidence=0.0,
                reasons=[preprocessed.invalid_reason or "Invalid or empty query."],
                scores={},
            )

        text = preprocessed.clean_lower
        scores: Dict[str, float] = {
            "navigation": 0.0,
            "information": 0.0,
            "procedural": 0.0,
            "support": 0.0,
        }
        reasons: Dict[str, List[str]] = {k: [] for k in scores}

        for rx, weight, label in _SUPPORT_STRONG:
            if rx.search(text):
                scores["support"] = max(scores["support"], weight)
                reasons["support"].append(f"support pattern: {label}")

        # Weak support terms (exclude noun phrases like "help center" or "support hub")
        if scores["support"] == 0.0 and _SUPPORT_WEAK_ISSUE_RE.search(text):
            scores["support"] = 0.62
            reasons["support"].append("support issue keyword")

        for rx, weight, label in _NAV_STRONG:
            if rx.search(text):
                scores["navigation"] = max(scores["navigation"], weight)
                reasons["navigation"].append(f"navigation pattern: {label}")

        for rx, weight, label in _PROC_STRONG:
            if rx.search(text):
                scores["procedural"] = max(scores["procedural"], weight)
                reasons["procedural"].append(f"procedural pattern: {label}")

        for rx, weight, label in _INFO_STRONG:
            if rx.search(text):
                scores["information"] = max(scores["information"], weight)
                reasons["information"].append(f"information pattern: {label}")

        # Gentle precedence tie-breakers when multiple syntactic patterns overlap:
        # 1. Explicit broken/not-loading support takes precedence over navigation/procedural framing
        if scores["support"] >= 0.82 and scores["navigation"] < 0.90:
            scores["support"] = min(0.96, scores["support"] + 0.04)

        # 2. Navigational reach/route phrasing ("how do I get to / get from / reach / find") prefers navigation
        if scores["navigation"] >= 0.86 and "how" in text and re.search(
            r"\b(?:get\s+(?:to|from)|go\s+from|reach|find|locate|navigate\s+(?:to|from)|route)\b", text
        ):
            scores["navigation"] = min(0.95, scores["navigation"] + 0.06)

        best_intent: IntentType = "unknown"
        best_score = 0.0
        for candidate, val in scores.items():
            if val > best_score:
                best_score = val
                best_intent = candidate  # type: ignore[assignment]

        if best_score < config.intent_confidence_threshold:
            return IntentClassification(
                intent="unknown",
                confidence=_clamp_score(best_score),
                reasons=["No clear intent pattern met the confidence threshold."],
                scores={k: _clamp_score(v) for k, v in scores.items()},
            )

        return IntentClassification(
            intent=best_intent,
            confidence=_clamp_score(best_score),
            reasons=reasons.get(best_intent, []),
            scores={k: _clamp_score(v) for k, v in scores.items()},
        )


class DomainAndModuleClassifier:
    """
    Catalog-grounded classifier identifying UpToSkills product domain,
    canonical module/feature, ambiguity, and out-of-domain queries.
    """

    def __init__(self, catalog: KnowledgeCatalog) -> None:
        self.catalog = catalog

    def classify(
        self,
        preprocessed: PreprocessedQuery,
        intent_result: IntentClassification,
        config: QueryConfig,
    ) -> DomainModuleMatch:
        if not preprocessed.is_valid:
            return DomainModuleMatch(
                domain=None,
                module=None,
                feature=None,
                domain_confidence=0.0,
                module_confidence=0.0,
                is_in_domain=False,
                needs_clarification=True,
                clarification_reason=preprocessed.invalid_reason or "Please provide a valid question.",
                clarification_questions=[
                    "What would you like help with in UpToSkills Student Application or InternOps Portal?"
                ],
                candidate_domains=[],
                candidate_record_ids=[],
                matched_record_route_only=None,
                reasons=[preprocessed.invalid_reason or "empty_or_invalid_query"],
            )

        text = preprocessed.clean_lower
        tokens = set(preprocessed.tokens)

        domain_scores: Dict[ProductDomain, float] = {"student_app": 0.0, "internops": 0.0}
        reasons: List[str] = []

        # 1. Explicit product, external-tool & cross-product relation cues -----
        explicit_ops = bool(_INTERNOPS_STRONG_RE.search(text))
        explicit_student = bool(_STUDENT_STRONG_RE.search(text))
        transition_hit = bool(_TRANSITION_FROM_PUBLIC_RE.search(text))
        comparison_hit = bool(_COMPARISON_RE.search(text))
        containment_conflict = bool(_INSIDE_CONTAINMENT_RE.search(text)) or (
            bool(_IN_CONFLICT_RE.search(text)) and not comparison_hit
        )
        python_lib_request_spans = [m.span() for m in _PYTHON_LIB_REQUEST_RE.finditer(text)]

        if explicit_ops:
            domain_scores["internops"] += 0.65
            reasons.append("explicit product signal: internops")
        elif _INTERNOPS_CONTEXT_RE.search(text):
            domain_scores["internops"] += 0.45
            reasons.append("internops contextual cue")

        if explicit_student:
            domain_scores["student_app"] += 0.65
            reasons.append("explicit product signal: student_app")
        elif _STUDENT_CONTEXT_RE.search(text):
            domain_scores["student_app"] += 0.40
            reasons.append("student_app contextual cue")

        # 2. Match canonical module & feature patterns ----------------------
        raw_matches: List[Tuple[float, Tuple[int, int], ModulePatternSpec]] = []
        for spec in self.catalog.patterns:
            spec_score = 0.0
            best_span: Optional[Tuple[int, int]] = None
            for phrase in spec.strong_phrases:
                span = _find_matched_phrase_span(text, phrase)
                if span is not None:
                    # Favor longer multi-word exact phrase matches cleanly
                    bonus = min(0.18, 0.04 * len(phrase.split()))
                    candidate_score = 0.72 + bonus
                    if candidate_score > spec_score or (
                        candidate_score == spec_score
                        and best_span is not None
                        and (span[1] - span[0]) > (best_span[1] - best_span[0])
                    ):
                        spec_score = candidate_score
                        best_span = span
            for phrase in spec.supporting_phrases:
                span = _find_matched_phrase_span(text, phrase)
                if (
                    span is not None
                    and spec.module == "requests"
                    and any(ps <= span[0] and span[1] <= pe for ps, pe in python_lib_request_spans)
                ):
                    span = None
                if span is not None and 0.48 > spec_score:
                    spec_score = 0.48
                    best_span = span
            if spec_score > 0.0 and best_span is not None:
                raw_matches.append((spec_score, best_span, spec))

        # Suppress generic matches strictly subsumed inside a longer matched phrase
        # (e.g. "skill leagues panel" subsumes "leagues"; "league certificate" subsumes "certificate").
        matched_specs: List[Tuple[float, ModulePatternSpec]] = []
        for idx_a, (score_a, span_a, spec_a) in enumerate(raw_matches):
            subsumed = False
            for idx_b, (_, span_b, _) in enumerate(raw_matches):
                if idx_a == idx_b:
                    continue
                if span_b[0] <= span_a[0] and span_a[1] <= span_b[1] and span_a != span_b:
                    subsumed = True
                    break
            if not subsumed:
                matched_specs.append((score_a, spec_a))

        # Prefer specific domain sub-modules over container "dashboard" fallback,
        # then higher match score, then concrete feature over module-wide fallback.
        matched_specs.sort(
            key=lambda item: (
                0 if item[1].module == "dashboard" else 1,
                1 if item[1].feature is not None else 0,
                item[0],
                1 if item[1].domain is not None else 0,
            ),
            reverse=True,
        )

        # Accumulate unique module-level domain evidence (capped so module cues alone
        # remain comparable to explicit product signals for conflict detection).
        module_domain_evidence: Dict[ProductDomain, float] = {"student_app": 0.0, "internops": 0.0}
        seen_module_cues: Set[Tuple[ProductDomain, str]] = set()
        for spec_score, spec in matched_specs:
            if spec.domain is None:
                continue
            cue_key = (spec.domain, spec.module)
            if spec.disambiguates_domain and spec_score >= 0.68:
                if cue_key not in seen_module_cues:
                    seen_module_cues.add(cue_key)
                    add = 0.65 if spec.feature is not None or spec_score >= 0.76 else 0.50
                    module_domain_evidence[spec.domain] = min(
                        0.75, module_domain_evidence[spec.domain] + add
                    )
                    reasons.append(f"exclusive {spec.domain} module cue: {spec.module}")
            elif spec_score >= 0.45 and cue_key not in seen_module_cues:
                # Non-disambiguating cues (like bare "tasks") give small evidence
                # insufficient on their own to force a domain classification.
                seen_module_cues.add(cue_key)
                module_domain_evidence[spec.domain] = max(module_domain_evidence[spec.domain], 0.28)
                reasons.append(f"weak {spec.domain} module cue: {spec.module}")

        domain_scores["student_app"] += module_domain_evidence["student_app"]
        domain_scores["internops"] += module_domain_evidence["internops"]

        # Documented InternOps read-only / ask-your-manager certificate cue
        has_certificate_match = any(s.module == "certificates" for _, s in matched_specs)
        if has_certificate_match and not explicit_ops and not explicit_student:
            if re.search(r"\b(?:read-only|read\s+only|ask\s+your\s+manager)\b", text):
                domain_scores["internops"] += 0.60
                reasons.append("read-only / manager certificate cue aligns with internops")

        # 3. Check platform guard vocabulary, external-tool & OOD indicators -
        generic_apply_hit = bool(_GENERIC_APPLY_RE.search(text)) and not matched_specs
        has_platform_vocab = bool(tokens & _PLATFORM_TERMS) or bool(matched_specs) or generic_apply_hit
        has_brand_anchor = bool(_BRAND_ANCHOR_RE.search(text)) or _has_brand_unique_match(matched_specs)
        external_tool_hit = bool(_EXTERNAL_PRODUCT_RE.search(text))
        ood_hit = any(rx.search(text) for rx in _OOD_PATTERNS)

        if external_tool_hit and not has_brand_anchor:
            domain_scores = {"student_app": 0.0, "internops": 0.0}
            has_platform_vocab = False
            matched_specs = []
            reasons.append("external product/tool cue without UpToSkills context")
        elif ood_hit and not (explicit_ops or explicit_student or _has_exclusive_strong_match(matched_specs)):
            domain_scores = {"student_app": 0.0, "internops": 0.0}
            has_platform_vocab = False
            matched_specs = []
            reasons.append("explicit out-of-domain topic indicator")

        # Select primary module/feature candidate ---------------------------
        chosen_spec: Optional[ModulePatternSpec] = matched_specs[0][1] if matched_specs else None
        module_confidence = _clamp_score(min(0.97, matched_specs[0][0])) if matched_specs else 0.0

        # 4. Evaluate in-domain vs out-of-domain vs multi-product relation ---
        s_stu = min(0.98, domain_scores["student_app"])
        s_ops = min(0.98, domain_scores["internops"])
        top_dom_score = max(s_stu, s_ops)
        margin = abs(s_stu - s_ops)

        # Out-of-domain gate
        if top_dom_score < config.out_of_domain_threshold and not has_platform_vocab:
            return DomainModuleMatch(
                domain=None,
                module=None,
                feature=None,
                domain_confidence=0.0,
                module_confidence=0.0,
                is_in_domain=False,
                needs_clarification=False,
                clarification_reason=None,
                clarification_questions=[],
                candidate_domains=[],
                candidate_record_ids=[],
                matched_record_route_only=None,
                reasons=reasons + ["no UpToSkills platform or module signals found"],
                scores={"student_app": _clamp_score(s_stu), "internops": _clamp_score(s_ops)},
            )

        # 4a. Documented cross-product navigation transition (e.g. public website -> Intern Portal)
        if transition_hit and not containment_conflict:
            transition_ids = _dedupe_preserve(
                self.catalog.transition_record_ids("public_internship_to_internops")
                + self._collect_candidate_records(matched_specs, domain=None)
            )
            return DomainModuleMatch(
                domain=None,
                module=chosen_spec.module if chosen_spec else "portal",
                feature=chosen_spec.feature if chosen_spec else None,
                domain_confidence=_clamp_score(max(0.86, top_dom_score)),
                module_confidence=max(module_confidence, 0.85),
                is_in_domain=True,
                needs_clarification=False,
                clarification_reason=None,
                clarification_questions=[],
                candidate_domains=["student_app", "internops"],
                candidate_record_ids=transition_ids,
                matched_record_route_only=self.catalog.route_only_status(transition_ids) if transition_ids else None,
                reasons=reasons + ["documented cross-product transition (UPT-DISCOVER-001 -> INTERNOPS-PORTAL-001)"],
                scores={"student_app": _clamp_score(max(s_stu, 0.65)), "internops": _clamp_score(max(s_ops, 0.65))},
                relation_kind="cross_product_transition",
            )

        both_high = (s_stu >= 0.45 and s_ops >= 0.45)
        explicit_conflict = explicit_ops and explicit_student
        multi_product_overlap = (
            explicit_conflict
            or both_high
            or (top_dom_score >= config.domain_confidence_threshold and margin < config.ambiguity_margin)
        )

        # 4b. Cross-product comparison (preserve records from both products without forcing conflict)
        if multi_product_overlap and comparison_hit and not containment_conflict:
            comp_ids = self._collect_candidate_records(matched_specs, domain=None)
            added_root_fallback = False
            if explicit_student and not self.catalog.records_for_domain(comp_ids, "student_app"):
                if "UPT-HOME-001" in self.catalog.records_by_id:
                    comp_ids.append("UPT-HOME-001")
                    added_root_fallback = True
            if explicit_ops and not self.catalog.records_for_domain(comp_ids, "internops"):
                if "INTERNOPS-PORTAL-001" in self.catalog.records_by_id:
                    comp_ids.append("INTERNOPS-PORTAL-001")
                    added_root_fallback = True
            comp_ids = _dedupe_preserve(comp_ids)
            distinct_modules = {s.module for _, s in matched_specs}
            comp_module = (
                chosen_spec.module
                if chosen_spec and len(distinct_modules) == 1 and not added_root_fallback
                else None
            )
            return DomainModuleMatch(
                domain=None,
                module=comp_module,
                feature=None,
                domain_confidence=_clamp_score(max(0.84, top_dom_score)),
                module_confidence=max(module_confidence, 0.72) if comp_ids else 0.0,
                is_in_domain=True,
                needs_clarification=False,
                clarification_reason=None,
                clarification_questions=[],
                candidate_domains=["student_app", "internops"],
                candidate_record_ids=comp_ids,
                matched_record_route_only=self.catalog.route_only_status(comp_ids) if comp_ids else None,
                reasons=reasons + [f"cross-product comparison query (student_app={s_stu:.2f}, internops={s_ops:.2f})"],
                scores={"student_app": _clamp_score(s_stu), "internops": _clamp_score(s_ops)},
                relation_kind="cross_product_comparison",
            )

        # 4c. Contradictory / conflicting product signals
        if multi_product_overlap:
            conflict_conf = _clamp_score(max(0.25, 0.50 - 0.5 * (s_stu + s_ops - abs(s_stu - s_ops))))
            rec_ids = self._collect_candidate_records(matched_specs, domain=None)
            return DomainModuleMatch(
                domain=None,
                module=chosen_spec.module if chosen_spec else None,
                feature=None,
                domain_confidence=conflict_conf,
                module_confidence=module_confidence if chosen_spec else 0.0,
                is_in_domain=True,
                needs_clarification=True,
                clarification_reason=(
                    "The query contains indicators for both UpToSkills Student Application and InternOps Portal. "
                    "Please clarify which product you are asking about."
                ),
                clarification_questions=[
                    "Are you asking about the UpToSkills Student Application or the InternOps Portal?"
                ],
                candidate_domains=["student_app", "internops"],
                candidate_record_ids=rec_ids,
                matched_record_route_only=self.catalog.route_only_status(rec_ids) if rec_ids else None,
                reasons=reasons + [f"conflicting product evidence (student_app={s_stu:.2f}, internops={s_ops:.2f})"],
                scores={"student_app": _clamp_score(s_stu), "internops": _clamp_score(s_ops)},
                relation_kind="product_conflict",
            )

        # 4d. Check ambiguous shared module OR insufficient domain confidence
        shared_module_matched = (
            chosen_spec is not None
            and chosen_spec.domain is None
            and top_dom_score < config.domain_confidence_threshold
        )
        low_domain_confidence = top_dom_score < config.domain_confidence_threshold

        if shared_module_matched or low_domain_confidence:
            return self._build_clarification_match(
                text=text,
                chosen_spec=chosen_spec,
                matched_specs=matched_specs,
                generic_apply_hit=generic_apply_hit,
                top_dom_score=top_dom_score,
                module_confidence=module_confidence,
                s_stu=s_stu,
                s_ops=s_ops,
                reasons=reasons,
            )

        # 4e. Clear single-domain resolution ----------------------------------
        resolved_domain: ProductDomain = "internops" if s_ops > s_stu else "student_app"
        # Heuristic routing domain confidence boosted by margin, strictly capped <= 0.98
        raw_dom_conf = min(0.98, 0.55 + 0.35 * min(1.0, top_dom_score) + 0.15 * min(1.0, margin))

        # Prefer catalog entry explicitly belonging to the resolved domain over shared fallback
        applicable_specs = [
            spec for _, spec in matched_specs if spec.domain in (resolved_domain, None)
        ]
        domain_matched_spec: Optional[ModulePatternSpec] = None
        for spec in applicable_specs:
            if spec.domain == resolved_domain:
                domain_matched_spec = spec
                break
        if domain_matched_spec is None and applicable_specs:
            domain_matched_spec = applicable_specs[0]

        distinct_applicable_modules = {s.module for s in applicable_specs}
        if comparison_hit and len(applicable_specs) > 1:
            resolved_module = (
                domain_matched_spec.module
                if domain_matched_spec and len(distinct_applicable_modules) == 1
                else None
            )
            resolved_feature = (
                domain_matched_spec.feature
                if domain_matched_spec and len(distinct_applicable_modules) == 1
                else None
            )
            rec_ids = self._collect_candidate_records(
                [item for item in matched_specs if item[1].domain in (resolved_domain, None)],
                resolved_domain,
            )
        else:
            resolved_module = domain_matched_spec.module if domain_matched_spec else None
            resolved_feature = domain_matched_spec.feature if domain_matched_spec else None
            rec_ids = (
                self.catalog.records_for_domain(domain_matched_spec.record_ids, resolved_domain)
                if domain_matched_spec is not None
                else []
            )
        route_only = self.catalog.route_only_status(rec_ids) if rec_ids else None

        return DomainModuleMatch(
            domain=resolved_domain,
            module=resolved_module,
            feature=resolved_feature,
            domain_confidence=_clamp_score(raw_dom_conf),
            module_confidence=module_confidence if domain_matched_spec else 0.0,
            is_in_domain=True,
            needs_clarification=False,
            clarification_reason=None,
            clarification_questions=[],
            candidate_domains=[resolved_domain],
            candidate_record_ids=rec_ids,
            matched_record_route_only=route_only,
            reasons=reasons + [f"resolved domain={resolved_domain} (margin={margin:.2f})"],
            scores={"student_app": _clamp_score(s_stu), "internops": _clamp_score(s_ops)},
        )

    def _collect_candidate_records(
        self,
        matched_specs: Sequence[Tuple[float, ModulePatternSpec]],
        domain: Optional[ProductDomain],
    ) -> List[str]:
        """Collects deduplicated canonical record IDs across all matched specs."""
        ids: List[str] = []
        for _, spec in matched_specs:
            ids.extend(self.catalog.records_for_domain(spec.record_ids, domain))
        return _dedupe_preserve(ids)

    def _build_clarification_match(
        self,
        text: str,
        chosen_spec: Optional[ModulePatternSpec],
        matched_specs: Sequence[Tuple[float, ModulePatternSpec]],
        generic_apply_hit: bool,
        top_dom_score: float,
        module_confidence: float,
        s_stu: float,
        s_ops: float,
        reasons: List[str],
    ) -> DomainModuleMatch:
        """Builds consistent clarification metadata grounded in canonical Phase 6 boundaries."""
        rec_ids = self._collect_candidate_records(matched_specs, domain=None)
        questions: List[str]

        if generic_apply_hit and chosen_spec is None:
            cands: List[ProductDomain] = ["student_app"]
            rec_ids = [
                rid
                for rid in ("UPT-JOBFLOW-001", "UPT-DISCOVER-001", "UPT-COMPETE-003", "UPT-DISCOVER-003")
                if rid in self.catalog.records_by_id
            ]
            reason_text = (
                "The query asks where to apply without specifying a program. UpToSkills supports "
                "applications for Jobs & Internships (Jobflow / Intern with UptoSkills), Hackathons/Events, "
                "and Campus Ambassador / Partnerships in UpToSkills Student Application."
            )
            questions = [
                "What would you like to apply for: Jobs/Internships, Hackathons/Events, or the Campus Ambassador Programme?"
            ]
        elif chosen_spec is not None and chosen_spec.feature == "skill_leagues_panel":
            cands = ["internops", "student_app"]
            reason_text = (
                "The 'Skill Leagues panel' is documented as a shared UI component inside InternOps Portal "
                "(visible above Dashboard, Completion Form, Meetings, Notice Board, and My Certificates), "
                "while standalone Leagues pages ('Explore All Leagues' and 'My Leagues') belong to UpToSkills Student Application. "
                "Please clarify which product you mean."
            )
            questions = [
                "Are you asking about the Skill Leagues panel inside InternOps Portal or the Leagues pages in UpToSkills Student Application?"
            ]
        elif chosen_spec is not None and chosen_spec.module == "tasks":
            cands = ["internops"]
            rec_ids = self._collect_candidate_records(matched_specs, domain="internops")
            reason_text = (
                "Tasks is documented only in InternOps Portal (UpToSkills Student Application does not have a documented "
                "Tasks workspace). Please confirm whether you mean the InternOps Portal Tasks workspace."
            )
            questions = [
                "Are you asking about the Tasks workspace in the InternOps Portal?"
            ]
        elif chosen_spec is not None and chosen_spec.module == "certificates" and "download" in text:
            cands = ["student_app", "internops"]
            reason_text = (
                "'certificates' exists in both UpToSkills Student Application and InternOps Portal, and certificate "
                "download controls on authenticated certificate pages are not documented in either portal "
                "(Help Center lists a guide specifically for downloading a League Certificate). Please clarify which product you mean."
            )
            questions = [
                "Which certificate context do you mean: UpToSkills Student Application (My Certificate / League Certificate guide) or InternOps Portal (My Certificates)?"
            ]
        elif chosen_spec is not None and chosen_spec.domain is None:
            cands = ["student_app", "internops"]
            reason_text = (
                f"'{chosen_spec.module}' exists in both UpToSkills Student Application and InternOps Portal. "
                "Please clarify which product you mean."
            )
            questions = [
                "Which product are you using: UpToSkills Student Application or InternOps Portal?"
            ]
        else:
            cands = ["student_app", "internops"]
            reason_text = (
                "The query appears related to UpToSkills, but the target product or feature is unclear. "
                "Please specify whether this is for UpToSkills Student Application or InternOps Portal."
            )
            questions = [
                "Which product are you using: UpToSkills Student Application or InternOps Portal?"
            ]

        return DomainModuleMatch(
            domain=None,
            module=chosen_spec.module if chosen_spec else None,
            feature=None,
            domain_confidence=_clamp_score(top_dom_score),
            module_confidence=module_confidence if chosen_spec else 0.0,
            is_in_domain=True,
            needs_clarification=True,
            clarification_reason=reason_text,
            clarification_questions=questions,
            candidate_domains=cands,
            candidate_record_ids=rec_ids,
            matched_record_route_only=self.catalog.route_only_status(rec_ids) if rec_ids else None,
            reasons=reasons + [f"insufficient/ambiguous domain score ({top_dom_score:.2f})"],
            scores={"student_app": _clamp_score(s_stu), "internops": _clamp_score(s_ops)},
        )


def _has_exclusive_strong_match(matched_specs: Sequence[Tuple[float, ModulePatternSpec]]) -> bool:
    return any(
        score >= 0.72 and spec.domain is not None and spec.disambiguates_domain
        for score, spec in matched_specs
    )


def _has_brand_unique_match(matched_specs: Sequence[Tuple[float, ModulePatternSpec]]) -> bool:
    """True when a query matched an UpToSkills-distinct module rather than generic vocabulary."""
    brand_unique_modules = {
        "ai_practice_hub",
        "aura_quests",
        "job_fairs",
        "refer_earn",
        "enterprise",
        "portal",
        "completion_form",
        "notice_board",
    }
    return any(
        score >= 0.72 and spec.module in brand_unique_modules
        for score, spec in matched_specs
    )


def compute_overall_confidence(
    intent_result: IntentClassification,
    domain_result: DomainModuleMatch,
) -> float:
    """
    Computes an explainable heuristic overall routing score in [0.0, 1.0].

    Note: This is NOT a calibrated probability. When a query is out-of-domain or
    invalid, overall platform routing confidence is clamped low so Phase 8 does not
    treat it as a confident in-domain query.
    """
    if not domain_result.is_in_domain:
        return 0.0

    dom_c = domain_result.domain_confidence
    int_c = intent_result.confidence
    mod_c = domain_result.module_confidence

    if domain_result.domain is None and not (
        not domain_result.needs_clarification
        and domain_result.relation_kind in ("cross_product_transition", "cross_product_comparison")
    ):
        # Unresolved/ambiguous in-domain query remains below clarification threshold
        raw = 0.55 * dom_c + 0.30 * int_c + 0.15 * mod_c
        return _clamp_score(min(0.55, raw))

    if intent_result.intent == "unknown":
        raw = 0.50 * dom_c + 0.25 * int_c + 0.25 * mod_c
        return _clamp_score(min(0.58, raw))

    raw = 0.45 * dom_c + 0.35 * int_c + 0.20 * (mod_c if domain_result.module else 0.70)
    return _clamp_score(min(0.98, raw))
