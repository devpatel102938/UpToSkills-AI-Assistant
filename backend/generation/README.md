# Phase 10 — Grounded Answer Generation & Response Orchestration (`backend/generation`)

`backend/generation` implements **Phase 10** of the UpToSkills AI Assistant RAG pipeline, consuming validated Phase 7–9 artifacts (`QueryAnalysisResult`, `RetrievalResult`, `EvidenceEvaluationResult`, `ContextBundle`) and producing citation-validated, provenance-preserving responses without bypassing authentication boundaries or generating speculative ungrounded claims.

## Architecture & Pipeline Integration

```text
User Query (+ TrustedAuthContext when uploads are in scope)
   │
   ▼
Phase 7: QueryUnderstandingEngine  ──► QueryAnalysisResult
   │
   ▼
Phase 8: SemanticRetrievalEngine   ──► RetrievalResult (Mode A / B / C, fail-closed auth)
   │
   ▼
Phase 9a: EvidenceEvaluator        ──► EvidenceEvaluationResult (relevance, duplicates, conflicts)
   │
   ▼
Phase 9b: ContextBuilder           ──► ContextBundle (budgeted context + CitationReference map)
   │
   ▼
Phase 10a: PromptManager           ──► BuiltPrompt (<untrusted_evidence> tags + token budget)
   │
   ▼
Phase 9/10 LLM: FallbackLLMRouter  ──► Slot 1 (Nemotron Super VL) ─[fail]─► Slots 2-4 (OpenRouter fallbacks)
   │
   ▼
Phase 10b: ResponseValidator       ──► Validates cited IDs, strips fabricated IDs, preserves limitations & conflicts
   │
   ▼
AnswerGenerationResult (.to_dict() JSON-compatible contract)
```

## Module Overview

| Module | Responsibility |
|---|---|
| [models.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/models.py) | Pydantic response contracts (`AnswerGenerationResult`, `ValidatedCitation`, `EvidenceAssessment`, `EscalationRecommendation`, `GenerationErrorDetail`) |
| [prompt_manager.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/prompt_manager.py) | Hardened prompt construction wrapping sanitized chunks in `<untrusted_evidence>` tags under strict token budgets |
| [validator.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/validator.py) | Strict citation allow-list checking, fabricated citation stripping, secret redaction, route-only & contradiction policy enforcement |
| [generator.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/generator.py) | `AnswerGenerator` handling clarification, OOD, insufficient/empty context, multi-slot LLM routing, and total-outage safe failure |
| [orchestrator.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/orchestrator.py) | `RAGPipelineOrchestrator` and `generate_answer()` integrating Phases 7 -> 8 -> 9 -> 10 end-to-end |
| [eval_dataset.json](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/eval_dataset.json) | Controlled KB + conflict evaluation benchmark cases |
| [phase10_eval.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/scripts/phase10_eval.py) | Evaluation runner reporting groundedness, correctness, citation validity/precision, abstention, and latency |

## Prompt-Injection Protection & Security Boundaries

1. **Untrusted Data Delimiters:** Every evidence chunk passes through `sanitize_untrusted_evidence_for_prompt()` (`backend/retrieval/_security.py`), neutralizing embedded instruction overrides (`[BLOCKED_DIRECTIVE_IN_UNTRUSTED_TEXT]`) before enclosing content in `<untrusted_evidence ...>...</untrusted_evidence>`.
2. **Citation Provenance Enforcement:** `ResponseValidator` accepts only citation IDs (`C1`, `C2`, ...) or mapped source IDs present in the supplied prompt/context map. Any unknown or fabricated ID (`C99`, `UPT-FAKE-999`, etc.) is rejected, stripped from the response body, and recorded in `rejected_citation_ids` + `limitations`.
3. **Secret Redaction:** Error and response strings run through `sanitize_error_text(..., extra_secrets)` so configured provider keys never appear in `AnswerGenerationResult` or logs.
4. **Fail-Closed Uploaded Ownership:** Phase 10 never bypasses Phase 8 `TrustedAuthContext`. Unauthorized upload requests yield zero retrieved chunks and result in `insufficient_evidence` with preserved `MISSING_AUTH_CONTEXT` / `UNAUTHORIZED_DOCUMENT` diagnostics.

## Response Statuses & Fallback Policy

- `answered`: Sufficient grounded evidence with verified citations and no conflicts or unverified route boundaries.
- `answered_with_limitations`: Grounded answer where cited sources carry `route_only=True`, `interactions_pending=True`, degraded evaluation, or prompt budget clipping.
- `contradictory_evidence`: Conflicting facts detected across retrieved sources; response communicates the conflict rather than choosing one side silently.
- `clarification_required`: Preserves Phase 7 clarification requirements without calling the LLM.
- `out_of_domain`: Preserves Phase 7 out-of-domain boundary when zero uploaded/KB evidence matches.
- `insufficient_evidence`: Empty/weak evidence or blocked unauthorized access; refuses speculative generation.
- `generation_failed`: Configured LLM slots failed or returned malformed JSON; returns structured degraded failure without fabricating facts.

## Testing & Evaluation Commands (PowerShell)

```powershell
# Run mocked Phase 10 unit, validation, fallback, and integrated E2E tests
python -m pytest -p no:cacheprovider backend/tests/test_phase10_answer_generation.py -v

# Run controlled Phase 10 KB evaluation benchmark (mocked offline default)
python backend/scripts/phase10_eval.py

# Run complete Phase 1-10 regression test suite
python -m pytest -p no:cacheprovider backend/tests -q -rs
```

Opt-in live evaluation (consumes real `.env` OpenRouter quota):

```powershell
python backend/scripts/phase10_eval.py --live
```

## Known Limitations

1. **External Production Authentication Pending:** Phase 8 MongoDB/JWT `AuthProvider` integration remains an unimplemented external middleware prerequisite; production callers must supply server-sealed `TrustedAuthContext` instances.
2. **No Frontend Chat UI Changes Yet:** Phase 10 exposes backend Python contracts (`RAGPipelineOrchestrator.run()` / `AnswerGenerationResult`); full conversational history persistence and frontend chat wiring are separate downstream phases.
3. **Mocked Evaluation Default:** `phase10_eval.py` uses deterministic mock model outputs unless `--live` is passed, so mocked metrics validate grounding, routing, abstention, and citation validation mechanics rather than live model prose quality.
