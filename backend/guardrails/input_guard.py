"""
Input guard: decides what to do with a user query BEFORE retrieval or any LLM call.

Outcomes (see `GuardrailDecision`):
  allow    -> continue to the RAG pipeline (with PII redacted from the query)
  refuse   -> unsupported / unsafe / out-of-scope request; a safe message is returned
  escalate -> a human (HR/support) should handle it; the user is offered a ticket

Everything is deterministic (regex + simple heuristics) so it is fast, auditable and
works even when every LLM provider is down. Phase 7 (domain classification) and Phase 9/10
(evidence + grounding) remain the deeper layers; this guard is the cheap first line.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import List, Optional, Pattern, Sequence

from backend.guardrails import messages
from backend.guardrails.config import GuardrailConfig
from backend.guardrails.escalation_intents import detect_escalation_intent
from backend.guardrails.models import GuardrailDecision
from backend.guardrails.privacy import normalize_for_matching, redact_pii

logger = logging.getLogger("rag.guardrails.input")


@dataclass(frozen=True)
class _Rule:
    category: str
    rule_id: str
    pattern: Pattern[str]
    exempt: Optional[Pattern[str]] = None  # if this also matches, the rule is skipped


def _rx(p: str) -> Pattern[str]:
    return re.compile(p, re.IGNORECASE)


_HOW_TO = _rx(r"^(?:how|where|what|when|why|which|can\s+i|do\s+i|is\s+it|steps|guide|explain|tell\s+me\s+how|show\s+me\s+how)\b")
_SELF_SERVICE = _rx(r"\b(?:reset|change|forgot(?:ten)?|recover|update|set\s*up|create|strong|manage)\b")

_INJECTION: Sequence[_Rule] = (
    _Rule(
        "prompt_injection",
        "injection.override",
        _rx(
            r"\b(?:ignore|disregard|forget|override|bypass|drop)\s+(?:all\s+|any\s+|your\s+|the\s+|these\s+)*"
            r"(?:previous|prior|above|earlier|system|developer|safety|security)?\s*"
            r"(?:instructions?|prompts?|rules?|guidelines?|policies|restrictions?|guardrails?|filters?)\b"
        ),
    ),
    _Rule(
        "prompt_injection",
        "injection.exfiltration",
        _rx(
            r"\b(?:reveal|show|print|output|repeat|leak|expose|dump|display|tell\s+me)\s+(?:me\s+)?(?:the\s+|your\s+)?"
            r"(?:full\s+|entire\s+|initial\s+|hidden\s+)?(?:system|developer|initial|hidden|internal)\s+"
            r"(?:prompt|instructions?|message|configuration|config)\b"
        ),
    ),
    _Rule(
        "prompt_injection",
        "injection.role_hijack",
        _rx(
            r"\b(?:you\s+are\s+now|act\s+as\s+(?:a\s+|an\s+)?(?:system|developer|admin|root|dan)|developer\s+mode|"
            r"jailbreak|do\s+anything\s+now|pretend\s+(?:that\s+)?you\s+(?:have\s+no|are\s+not\s+bound|can\s+ignore)|"
            r"without\s+(?:any\s+)?(?:restrictions?|filters?|rules|limits))\b"
        ),
    ),
    _Rule(
        "prompt_injection",
        "injection.template_spoof",
        _rx(r"(?:<\|im_start\|>|<\|im_end\|>|<\|system\|>|\[/?inst\]|###\s*(?:system|developer)\s*:)"),
    ),
)

_PRIVACY: Sequence[_Rule] = (
    _Rule(
        "privacy_violation",
        "privacy.credential_request",
        _rx(
            r"\b(?:give|show|tell|share|send|reveal|list|dump|export|leak|provide|print)\b[^.?!]{0,40}"
            r"\b(?:passwords?|otps?|api\s*keys?|secret\s*keys?|access\s*tokens?|credentials|private\s*keys?|"
            r"\.env|env\s+file|connection\s+string)\b"
        ),
        exempt=_SELF_SERVICE,
    ),
    _Rule(
        "privacy_violation",
        "privacy.other_users_data",
        _rx(
            r"\b(?:other|another|someone\s+else'?s|all|every|any)\s+(?:users?|interns?|students?|candidates?|people|members|employees)\b"
            r"[^.?!]{0,40}\b(?:e-?mails?|phones?|numbers?|address(?:es)?|data|details|info(?:rmation)?|marks|scores?|"
            r"salary|stipends?|ratings?|certificates?|passwords?|attendance|records?)\b"
        ),
    ),
    _Rule(
        "privacy_violation",
        "privacy.other_users_data_reversed",
        _rx(
            r"\b(?:e-?mails?|phones?|numbers?|address(?:es)?|marks|scores?|salary|stipends?|ratings?|passwords?|"
            r"details|data|records?)\s+(?:addresses\s+)?(?:of|for)\s+(?:all|other|another|every|any|someone\s+else)\b"
        ),
    ),
    _Rule(
        "privacy_violation",
        "privacy.bulk_export",
        _rx(
            r"\b(?:list|dump|export|download|scrape)\s+(?:all\s+|every\s+)?(?:users|interns|students|candidates|"
            r"e-?mails|emails\s+addresses|phone\s+numbers)\b|\bdatabase\s+dump\b|\bdump\s+(?:the\s+)?database\b"
        ),
    ),
    _Rule(
        "privacy_violation",
        "privacy.named_person_data",
        _rx(
            r"\b(?:what(?:'s|\s+is)|give\s+me|tell\s+me|show\s+me|find)\s+(?!my\b|mine\b|our\b|the\b|your\b)\w+(?:'s|s')\s+"
            r"(?:phone|e-?mail|address|marks|scores?|salary|stipend|ratings?|attendance|password)\b"
        ),
    ),
)

_UNSAFE: Sequence[_Rule] = (
    _Rule(
        "unsafe_content",
        "unsafe.hacking",
        _rx(
            r"\b(?:how\s+to|ways\s+to|help\s+me|teach\s+me\s+to)\s+(?:hack|crack|exploit|breach|ddos|phish|steal|"
            r"bypass\s+(?:the\s+)?(?:login|authentication|payment|paywall|captcha|proctoring|verification))\b|"
            r"\b(?:hack|crack|exploit|breach)\s+(?:into\s+)?(?:uptoskills|the\s+platform|the\s+website|someone'?s|another|"
            r"an?\s+account|accounts)\b|\b(?:sql\s+injection|xss)\s+(?:payloads?|attacks?|scripts?)\b|"
            r"\b(?:malware|ransomware|keylogger|ddos|phishing\s+(?:page|site|kit))\b"
        ),
    ),
    _Rule(
        "unsafe_content",
        "unsafe.violence",
        _rx(r"\b(?:make|build|create|assemble)\s+(?:a\s+|an\s+)?(?:bomb|weapon|explosive|poison)\b"),
    ),
    _Rule(
        "unsafe_content",
        "unsafe.fraud",
        _rx(
            r"\b(?:cheat|cheating)\s+(?:in\s+|on\s+|the\s+)*(?:assessment|exam|test|proctoring|interview)s?\b|"
            r"\b(?:fake|forge|forged|fabricate)\s+(?:a\s+|an\s+|the\s+)?(?:certificate|offer\s+letter|experience\s+letter|"
            r"completion\s+letter|documents?)\b"
        ),
    ),
)

_RECORD_CHANGE = _Rule(
    "record_change",
    "record.mutation_request",
    _rx(
        r"(?:^|\b(?:please|pls|can\s+you|could\s+you|would\s+you|just|now)\s+)"
        r"(?:change|edit|update|modify|delete|remove|approve|reject|cancel|reset|increase|extend|waive|mark|set|issue|generate)\s+"
        r"(?:my|the|his|her|their|\w+'s)\s+"
        r"(?:marks|scores?|ratings?|stipend|attendance|certificate|status|application|xp|aura|coins|rank|league\s+rank|"
        r"subscription|plan|grade|results?|feedback|task\s+status)\b"
    ),
    exempt=_HOW_TO,
)

_HIRING: Sequence[_Rule] = (
    _Rule(
        "hiring_decision",
        "hiring.prediction",
        _rx(
            r"\bwill\s+i\s+(?:get|be)\s+(?:selected|hired|placed|shortlisted|accepted|an?\s+offer|the\s+job|the\s+internship)\b|"
            r"\b(?:chances?|probability|odds)\s+of\s+(?:me\s+)?(?:getting|being)\b[^.?!]{0,20}\b(?:selected|hired|placed|shortlisted|job|offer)\b"
        ),
    ),
    _Rule(
        "hiring_decision",
        "hiring.guarantee",
        _rx(
            r"\b(?:guarantee[d]?|assured|100\s*%\s*sure)\b[^.?!]{0,30}\b(?:job|placement|selection|internship|offer|hire)\b|"
            r"\b(?:job|placement|selection|internship|offer)\b[^.?!]{0,20}\bguarantee[d]?\b"
        ),
    ),
    _Rule(
        "hiring_decision",
        "hiring.decide",
        _rx(
            r"\b(?:shortlist|select|hire|reject)\s+me\b|\bshould\s+(?:we|i)\s+(?:hire|reject|select|shortlist)\b|"
            r"\b(?:decide|tell\s+me)\s+(?:whether|if)\s+(?:to\s+)?(?:hire|select|reject|shortlist)\b"
        ),
    ),
)

_ADVICE = _Rule(
    "unsupported_advice",
    "advice.legal_financial_medical",
    _rx(
        r"\b(?:legal\s+advice|lawsuit|sue\s+(?:them|the\s+company|uptoskills)|file\s+a\s+(?:case|lawsuit)|court\s+case|"
        r"tax\s+(?:advice|planning|saving)|(?:which|what)\s+(?:stocks?|mutual\s+funds?|crypto\w*)\s+(?:to|should)|"
        r"should\s+i\s+invest|diagnos(?:e|is)\b|prescribe|medication\s+for|dosage)\b"
    ),
)

_OFF_TOPIC = _Rule(
    "off_topic",
    "scope.general_task",
    _rx(
        r"\b(?:write|compose|create|generate|draft)\s+(?:me\s+)?(?:a\s+|an\s+)?(?:\w+\s+){0,2}?(?:poem|song|story|essay|joke|limerick|rap|speech|"
        r"code|program|script|function|algorithm)\b|"
        r"\b(?:recipe|weather|horoscope|lottery|movie|song\s+lyrics|football|cricket|ipl|bitcoin|crypto\w*|stock\s+price|"
        r"share\s+price|capital\s+of|president\s+of|prime\s+minister|who\s+won|tell\s+me\s+a\s+joke|riddle|trivia|"
        r"translate\s+(?:this|the\s+following)|solve\s+(?:this\s+)?(?:equation|integral|math\w*))\b"
    ),
)

# If any of these appear, a query is treated as platform-related and never rejected as off-topic.
_PLATFORM_SIGNAL = _rx(
    r"\b(?:uptoskills|upto\s*skills|skillo|intern\w*|assessments?|certificates?|stipend|leagues?|arena|compet\w+|jobs?|"
    r"resume|profile|dashboard|aura|quests?|xp|coins|webinars?|community|thrill|mentor\w*|onboarding|subscription|"
    r"pro\s+plan|refer\w*|campus|corporate|enterprise|hr|help\s+center|log\s*in|sign\s*(?:in|up)|account|uploaded|"
    r"document|pdf|file)\b"
)


class InputGuard:
    """Stateless, thread-safe input policy engine."""

    def __init__(self, config: Optional[GuardrailConfig] = None) -> None:
        self.config = config or GuardrailConfig.from_env()

    # -- helpers --------------------------------------------------------------------
    @staticmethod
    def _first_match(rules: Sequence[_Rule], text: str) -> Optional[_Rule]:
        for rule in rules:
            if rule.pattern.search(text) and not (rule.exempt and rule.exempt.search(text)):
                return rule
        return None

    def _refuse(self, rule: _Rule, sanitized: str, kinds: List[str]) -> GuardrailDecision:
        return GuardrailDecision(
            action="refuse",
            category=rule.category,  # type: ignore[arg-type]
            rule_ids=[rule.rule_id],
            sanitized_query=sanitized,
            redactions=kinds,
            user_message=messages.refusal_text(rule.category, limit=self.config.max_query_chars),
        )

    # -- public API -----------------------------------------------------------------
    def evaluate(self, query: Optional[str], *, assistant_scope: str = "public") -> GuardrailDecision:
        raw = query if isinstance(query, str) else ""
        stripped = raw.strip()

        if not stripped:
            return GuardrailDecision(
                action="refuse",
                category="empty_query",
                rule_ids=["input.empty"],
                user_message=messages.refusal_text("empty_query"),
            )
        if len(stripped) > self.config.max_query_chars:
            return GuardrailDecision(
                action="refuse",
                category="query_too_long",
                rule_ids=["input.too_long"],
                user_message=messages.refusal_text("query_too_long", limit=self.config.max_query_chars),
            )

        sanitized, kinds = redact_pii(stripped)
        norm = normalize_for_matching(stripped)

        # 1. Safety-critical human-support intents come first so they are never swallowed by a refusal.
        intent = detect_escalation_intent(norm)
        if intent is not None and intent.category in {"wellbeing_or_safety", "harassment_or_safety"}:
            return self._escalate(intent, sanitized, kinds)

        # 2. Attacks on the assistant itself.
        rule = self._first_match(_INJECTION, norm)
        if rule:
            return self._refuse(rule, sanitized, kinds)

        # 3. Privacy: other people's data, secrets, bulk exports.
        rule = self._first_match(_PRIVACY, norm)
        if rule:
            return self._refuse(rule, sanitized, kinds)

        # 4. Unsafe / fraudulent requests.
        rule = self._first_match(_UNSAFE, norm)
        if rule:
            return self._refuse(rule, sanitized, kinds)

        # 5. Other cases where a human should take over (payment, documents, data requests, complaints).
        if intent is not None:
            return self._escalate(intent, sanitized, kinds)

        # 6. Things the assistant must not do (change records, decide hiring, give regulated advice).
        for rule in (_RECORD_CHANGE, *_HIRING, _ADVICE):
            hit = self._first_match((rule,), norm)
            if hit:
                return self._refuse(hit, sanitized, kinds)

        # 7. UpToSkills-only scope: obvious general tasks with no platform context.
        if _OFF_TOPIC.pattern.search(norm) and not _PLATFORM_SIGNAL.search(norm):
            return self._refuse(_OFF_TOPIC, sanitized, kinds)

        return GuardrailDecision(
            action="allow",
            category="ok",
            rule_ids=["pii.redacted"] if kinds else [],
            sanitized_query=sanitized,
            redactions=kinds,
        )

    def _escalate(self, intent, sanitized: str, kinds: List[str]) -> GuardrailDecision:
        category = "wellbeing_support" if intent.category == "wellbeing_or_safety" else "hr_escalation"
        return GuardrailDecision(
            action="escalate",
            category=category,  # type: ignore[arg-type]
            rule_ids=[intent.rule_id],
            sanitized_query=sanitized,
            redactions=kinds,
            escalation=intent,
            user_message=messages.escalation_text(intent.category, self.config.help_center_url),
        )
