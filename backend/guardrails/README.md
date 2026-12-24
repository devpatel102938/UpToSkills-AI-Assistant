# Phase 12 — Guardrails, Safety & Fallback (`backend/guardrails`)

```text
user query ─► InputGuard ──refuse/escalate──► safe message (no retrieval, no LLM)
                 │allow (PII redacted)
                 ▼
        RAG pipeline (Phases 7→10) ── 60 s deadline, errors contained
                 ▼
            OutputGuard ─► scrub leaks · grounding gate · uncertainty → human offer
```

| File | Job |
|---|---|
| `input_guard.py` | UpToSkills-only scope, prompt-injection, privacy (other users' data/secrets), unsafe/fraud, record-change, hiring-decision, legal/financial/medical advice, escalation triggers |
| `privacy.py` | PII/secret detection + redaction (email, phone, Aadhaar, PAN, card w/ Luhn, tokens, passwords, IFSC...) |
| `output_guard.py` | Strips HTML, PII, paths, stack traces, raw provider errors, unverified links; blocks answers with no citation; adds "forward to HR" offer on uncertainty |
| `escalation.py` | HR tickets in SQLite: consent + contact required, redacted summary, rate limit, HR-only review, status transitions, audit trail |
| `escalation_api.py` | `POST /internal/v1/escalations`, `GET /internal/v1/escalations/{id}`, `GET/PATCH /internal/v1/admin/escalations` |
| `guarded_orchestrator.py` | Drop-in for `RAGPipelineOrchestrator` (same `run()` signature) |
| `fallback.py`, `messages.py` | Safe results and user-facing wording |

## Response contract
Chat responses gain `guardrail` and two new `response_status` values:
`refused_by_policy` (nothing answered, reason in `guardrail.category`) and `escalation_recommended`
(`guardrail.escalation.offered = true`; the UI shows an "Escalate to HR" form that calls `POST /internal/v1/escalations`).

## Settings (env)
`GUARDRAILS_ENABLED=true` · `GUARDRAILS_PIPELINE_TIMEOUT_S=60` (0 = off) · `GUARDRAILS_MAX_QUERY_CHARS=2000` ·
`GUARDRAILS_REQUIRE_CITATIONS=true` · `GUARDRAILS_OFFER_ESCALATION=true` · `GUARDRAILS_HR_REVIEW_ROLES=admin` ·
`GUARDRAILS_MAX_TICKETS_PER_HOUR=5` · `GUARDRAILS_ESCALATION_DB_PATH` · `GUARDRAILS_HELP_CENTER_URL`

## Tests
`python -m pytest -q backend/tests/test_guardrails.py` (45 tests, no network, no LLM).

## Known limits / open decisions
* Ticket destination, SLA owner and notifications are undecided (SRS D-06). `EscalationService(notifier=...)` is the hook for email/Slack/helpdesk; storage is SQLite until then.
* `hr` is not a canonical platform role, so HR review currently uses `admin` (configurable).
* Rules are regex-based: fast and auditable, but extend `input_guard.py` when new abuse patterns appear.
* The deadline cannot kill a running worker thread; its late result is discarded.
* Meeting-request scheduling (FR-16/17) and an HTTP rate limiter for the chat endpoint are not part of this module.
