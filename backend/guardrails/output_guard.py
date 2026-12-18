"""
Output guard: runs on every `AnswerGenerationResult` AFTER generation and BEFORE it reaches the user.

Checks (all deterministic):
  1. Strip HTML/script, leaked secrets/PII (official UpToSkills emails stay), server paths, stack traces
     and raw provider error text.
  2. Remove links that are neither on an UpToSkills domain nor among the response's own citation URLs.
  3. Grounding gate: an answer marked answered/answered_with_limitations without a verified citation is
     downgraded to an honest "can't confirm" response.
  4. Uncertainty fallback: when the assistant could not answer, append a one-time offer to forward the
     question to HR/support.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urlparse

from backend.generation.models import AnswerGenerationResult, EscalationRecommendation
from backend.guardrails import messages
from backend.guardrails.config import GuardrailConfig
from backend.guardrails.privacy import OFFICIAL_PUBLIC_EMAILS, redact_pii

logger = logging.getLogger("rag.guardrails.output")

_TAGS = re.compile(r"<[^>]{0,200}>")
_SCRIPTY = re.compile(r"(?:javascript:|on(?:error|load|click)\s*=)", re.IGNORECASE)
_PATH = re.compile(
    r"(?:[A-Za-z]:\\(?:Users|Windows|Program Files|app|RAG)[^\s\"']*)|(?:/(?:etc|app|home|root|var|usr)/[^\s\"']+)"
)
_TRACE = re.compile(r"Traceback \(most recent call last\):.*", re.DOTALL)
_PROVIDER_ERR = re.compile(
    r"(?:\b(?:429|500|502|503)\b[^.\n]{0,40}(?:RESOURCE_EXHAUSTED|UNAVAILABLE|rate\s*limit)|RESOURCE_EXHAUSTED|"
    r"\"error\"\s*:\s*\{[^}]*\}|generativelanguage\.googleapis\.com|openrouter\.ai/api)",
    re.IGNORECASE,
)
_URL = re.compile(r"https?://[^\s)\]>\"']+", re.IGNORECASE)
_ALLOWED_HOST_SUFFIXES = ("uptoskills.com",)

_ANSWERED = {"answered", "answered_with_limitations"}
_UNCERTAIN = {"insufficient_evidence", "generation_failed", "contradictory_evidence"}


def _host_ok(url: str, cited_hosts: Set[str]) -> bool:
    host = (urlparse(url.rstrip(".,;:)")).hostname or "").lower()
    return bool(host) and (
        any(host == s or host.endswith("." + s) for s in _ALLOWED_HOST_SUFFIXES) or host in cited_hosts
    )


class OutputGuard:
    def __init__(self, config: Optional[GuardrailConfig] = None) -> None:
        self.config = config or GuardrailConfig.from_env()

    # -- text scrubbing -------------------------------------------------------------
    def scrub_text(self, text: str, cited_hosts: Set[str], reasons: List[str]) -> str:
        if not text:
            return text
        out = text
        if _TAGS.search(out) or _SCRIPTY.search(out):
            out = _SCRIPTY.sub("", _TAGS.sub("", out))
            reasons.append("html_stripped")
        if _TRACE.search(out):
            out = _TRACE.sub("[internal error details removed]", out)
            reasons.append("stack_trace_removed")
        if _PROVIDER_ERR.search(out):
            out = _PROVIDER_ERR.sub("[provider error removed]", out)
            reasons.append("provider_error_removed")
        if _PATH.search(out):
            out = _PATH.sub("[path removed]", out)
            reasons.append("path_removed")
        cleaned, kinds = redact_pii(out)
        if kinds:
            out = cleaned
            reasons.append("pii_or_secret_redacted:" + ",".join(sorted(set(kinds))))
        for url in set(_URL.findall(out)):
            if not _host_ok(url, cited_hosts):
                out = out.replace(url, "[link removed]")
                reasons.append("unverified_link_removed")
        return out

    # -- main -----------------------------------------------------------------------
    def check(self, result: AnswerGenerationResult, *, offer_escalation: Optional[bool] = None) -> AnswerGenerationResult:
        reasons: List[str] = []
        cited_hosts: Set[str] = set()
        for c in list(result.citations) + list(result.retrieved_sources):
            if c.source_url:
                h = (urlparse(c.source_url).hostname or "").lower()
                if h:
                    cited_hosts.add(h)

        result.answer = self.scrub_text(result.answer, cited_hosts, reasons)
        result.limitations = [self.scrub_text(x, cited_hosts, reasons) for x in result.limitations]
        result.clarification_questions = [self.scrub_text(x, cited_hosts, reasons) for x in result.clarification_questions]
        for err in result.errors:  # raw provider JSON must never be shown to end users
            err.message = self.scrub_text(err.message, cited_hosts, reasons)[:300]

        # Grounding gate
        if self.config.require_citations and result.response_status in _ANSWERED and not result.citations:
            reasons.append("ungrounded_answer_blocked")
            result.answer = messages.UNGROUNDED_MESSAGE
            result.response_status = "insufficient_evidence"
            result.grounded = False
            result.limitations = [*result.limitations, "Answer withheld: no verified citation supported it."]
            result.escalation = EscalationRecommendation(
                recommended=True, reason="Answer lacked verified citations.", suggested_channel="uptoskills_support"
            )

        # Provider outage text: replace bulky/technical wording with a clean message
        if result.response_status == "generation_failed" and result.errors:
            if any(e.stage == "llm_generation" for e in result.errors) and "temporarily unavailable" not in result.answer:
                result.answer = messages.OUTAGE_MESSAGE
                if result.retrieved_sources:
                    titles = [s.title or s.source_id for s in result.retrieved_sources[:3]]
                    result.answer += " Related verified sources I found: " + "; ".join(titles) + "."

        # Uncertainty fallback -> human offer (once)
        offer = self.config.offer_escalation_on_uncertainty if offer_escalation is None else offer_escalation
        uncertain = result.response_status in _UNCERTAIN or result.response_status == "out_of_domain"
        has_auth_error = any(e.category == "auth" for e in result.errors)
        guard: Dict[str, Any] = dict(result.guardrail or {"action": "allow", "category": "ok"})
        if offer and uncertain and not has_auth_error and result.response_status != "out_of_domain":
            if messages.UNCERTAINTY_OFFER.strip()[:30] not in result.answer:
                result.answer += messages.UNCERTAINTY_OFFER
            guard["escalation"] = {
                "offered": True,
                "category": "unresolved_question",
                "priority": "low",
                "requires": ["consent", "contact_email_or_phone_or_signed_in_user"],
            }
        if reasons:
            guard["output_actions"] = sorted(set(reasons))
        result.guardrail = guard
        return result
