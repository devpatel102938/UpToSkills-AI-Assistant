# Stage 2B Implementation Report — P1 RAG Reliability & Behaviour Remediation

**Date:** 2026-12-04<br>
**Branch:** `phase-9-evidence-context`<br>
**HEAD Commit:** `a76bbdb` (uncommitted working-tree changes preserved; no commits, merges, resets, or pushes performed)<br>
**Scope:** Stage 2B remediation of P1 defects (`DEF-03`, `DEF-04`, `DEF-06`, `DEF-07`, `DEF-08`, `DEF-09`, `DEF-13`, `DEF-14`), preserving accepted Stage 2A behavior (`DEF-01`, `DEF-02`, `DEF-05`) and deferring Stage 2C items (`DEF-10`, `DEF-11`, `DEF-12`, `DEF-15`).

---

## 1. Executive Summary

| Defect ID | Area | Status | Summary of Fix |
| :--- | :--- | :--- | :--- |
| **DEF-03** | Attendance & NL Query Understanding | **FIXED AND TESTED** | Resolved shorthand attendance lookups (`"Attendance in InternOps?"`, `"My attendance."`), `how many` questions, and `show me` commands without `intent="unknown"` false clarifications; distinguished personal live attendance requests (`_PERSONAL_ATTENDANCE_RE` -> `relation_kind="personal_data_request"`) from platform navigation while preserving `INTERNOPS-ATTENDANCE-001` `route_only=True` and Student App vs InternOps conflict detection. |
| **DEF-04** | Grouped Citation Parsing & Validation | **FIXED AND TESTED** | Updated `ResponseValidator.validate_and_ground` (`_INLINE_BRACKET_GROUP_RE`, `_split_citation_group`) to unpack comma/semicolon-grouped inline (`[C1, C2]`, `[C1, C2, C3]`) and `cited_ids` lists/strings cleanly, filter partial groups (`[C1, C99]` -> `[C1]`), preserve non-citation markdown brackets, and eliminate false `"C"`/`CITATION_REJECTED` errors while keeping Stage 2A `citations` vs `retrieved_sources` separation. |
| **DEF-06** | LLM Provider Reliability & Failover Cascade | **FIXED AND TESTED** | Shared a single `FallbackLLMRouter` across `EvidenceEvaluator` and `AnswerGenerator` in `RAGPipelineOrchestrator` so slot cooldown/circuit state carries over; suppressed `google.genai` internal HTTP retries via `types.HttpRetryOptions(attempts=1)` when available; classified quota exhaustion (`402`, `daily_limit`, `generaterequestsperday`, `resource_exhausted` + quota/limit tokens) as non-retryable `LLMQuotaExhaustedError`; capped HTTP `429` retries at `<= 1` when an enabled fallback slot exists and enforced per-slot wall-clock budgets. |
| **DEF-07** | Response Schema Validation | **FIXED AND TESTED** | Added lightweight `validate_json_schema` in `backend/llm/response_parser.py` invoked by both `_BaseSDKAdapter._finalize_response` and `FallbackLLMRouter._validate_provider_response`; attached `json_schema` contracts requiring `"answer"` (`PromptManager`) and `"evaluations"` (`EvidenceEvaluator`); rejected empty `"text"` responses; made `ResponseValidator.validate_and_ground` require non-empty string `"answer"` and `AnswerGenerator.generate` fail safely to `generation_failed` (`INVALID_RESPONSE_SCHEMA`, preserving `retrieved_sources`) rather than emitting raw JSON as prose. |
| **DEF-08** | Duplicate Limitation Presentation | **FIXED AND TESTED** | Implemented `normalize_limitation_key` and `deduplicate_limitations` in `backend/generation/validator.py`, merged duplicate source limitations across multiple cited records (`"SRC1, SRC2: ..."`), deduplicated model-echoed limitations/unverified aspects against attributed entries (`generator.py`), and deduplicated per-citation limitation strings in `prototype/assistant_qa/response_formatter.py` while keeping distinct restrictions intact and KB records untouched. |
| **DEF-09** | Security & Ownership Enforcement | **FIXED AND TESTED** | Removed import-time DB execution and UI rendering side effects from `backend/streamlit_app.py` by moving UI execution into `main()` (`if __name__ == "__main__":`) and adding fail-closed `resolve_streamlit_auth_context()` (`RAG_ENABLE_LEGACY_INGESTION_UI=true` in non-production + verified `TestingAuthProvider` user); enforced `_authorize_document_access` across `IngestionPipeline.delete_document`, `reprocess_document`, and `get_or_reextract` (blocking cross-user/unverified/unowned mutations while keeping ownerless `require_owner=False` unit fixtures intact); enforced `require_session=True` on `Hybrid`/`Uploaded` retrieval whenever `session_id` is supplied; added optional `auth_context` / `require_owner_filter` owner scoping on `VectorStoreManager.query_by_text`. |
| **DEF-13** | HTTPX / SDK Malformed Response Classification | **FIXED AND TESTED** | Fixed `classify_provider_exception` to classify `json.JSONDecodeError` (even without `"json"` in message text) and malformed HTTP/SDK parsing errors (`Expecting value`, `choices`, etc.) as `LLMMalformedResponseError`; added shared `_extract_openai_sdk_completion` and `_extract_openai_http_completion` helpers in `backend/llm/provider_factory.py` validating `body` dict, non-empty `choices`, and `message`; caught blocked Gemini `resp.text` `ValueError` cleanly as `LLMMalformedResponseError`. |
| **DEF-14** | Evaluation & Test Reliability | **FIXED AND TESTED** | Separated `citation_validity` (against retrieved `res.retrieved_sources` / `context_map_ids`) from `citation_precision` (against `expected_record_ids`) in `backend/scripts/phase10_eval.py`; aligned `backend/tests/test_extraction.py::test_audio_transcription_fallback` error assertion with `audio_transcriber.py`'s actual missing-module messages (`"not installed"`, `"no module named"`, `"faster_whisper"`, `"whisper"`). |

---

## 2. Baseline & Data Preservation Verification

Verified before edits and re-verified after all Stage 2B changes:

- **Git branch / HEAD:** `phase-9-evidence-context` at `a76bbdb` (no commits, pushes, resets, or merges).
- **`backend/storage/metadata.db` SHA-256:** `50D5EDFCBD92E5D01DEBEAAF5A0A547E7524BEA737C8CD2EAE65B617815FEBC6` (unchanged).
- **`.env` SHA-256:** `2B70CFA1B6FC1224C7F0E2D6150C6CDCCDCF5881144B871462BFD456AB5EC7C1` (unchanged; zero API key or provider config changes).
- **`data/UpToSkills_Data_Collection/uptoskills_collection.json` SHA-256:** `19C2DEE002C371B6DB5E9AA42C79CDE5591B6F443D3E81098ACC8B22B2E5AE95` (unchanged).
- **ChromaDB collections (`backend/storage/chroma`):** `uptoskills_kb_v0_4 = 426`, `uptoskills_rag = 36` (unchanged; no reindexing performed).
- **Stage 2C scope check:** Zero changes made to `DEF-10` (ChromaDB legacy vectors), `DEF-11` (`extract_docx`/Whisper empty-text persistence), `DEF-12` (`RAG_ENABLE_MULTIMODAL` / `_ExtractableExtensions`), or `DEF-15` (embedding startup prewarm).
- **Live LLM API calls:** None executed during Stage 2B. All LLM/provider tests used offline deterministic handlers and HTTP transports.

---

## 3. Detailed Changes by Defect

### `DEF-03` — Attendance & Shorthand Natural-Language Query Understanding
- **Modified:** [classifier.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/query/classifier.py), [understanding.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/query/understanding.py)
- Added `_PERSONAL_ATTENDANCE_RE`, `"how many|much|often"` in `_INFO_STRONG`, and `"show me"` command support in `_NAV_STRONG`.
- Handled personal attendance queries (`"How many days have I attended?"`, `"What is my attendance percentage?"`, `"My attendance count"`) inside `DomainAndModuleClassifier.classify` with `domain="internops"`, `module="attendance"`, `relation_kind="personal_data_request"`, `matched_record_route_only=True`, and `needs_clarification=True` explaining the live-user-data boundary and offering navigation vs uploaded document lookup.
- Added concise shorthand module resolution in `QueryUnderstandingEngine.analyze` when `domain` and `module` are unambiguous (`<= 7` tokens, not `needs_clarification`, not OOD), allowing `"Attendance in InternOps?"` and `"My attendance."` to resolve to `internops` / `attendance` (`intent="information"`, `needs_clarification=False`, `matched_record_route_only=True`).

### `DEF-04` & `DEF-08` — Grouped Citation Parsing & Limitation Deduplication
- **Modified:** [validator.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/validator.py), [generator.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/generator.py), [prompt_manager.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/prompt_manager.py), [response_formatter.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/prototype/assistant_qa/response_formatter.py)
- Replaced single-token bracket regex with `_INLINE_BRACKET_GROUP_RE` + `_split_citation_group`, unpacking `[C1, C2]`, `[C1, C2, C3]`, and grouped `cited_ids` entries without false rejections, rewriting partial groups cleanly (`[C1, C99]` -> `[C1]`), and leaving ordinary prose brackets untouched.
- Added `normalize_limitation_key` and `deduplicate_limitations`, grouping identical citation limitations under comma-joined source prefixes (`"INTERNOPS-ATTENDANCE-001, INTERNOPS-MEETINGS-001: ..."`) and stripping duplicate model-echoed strings across `validator.py` and `generator.py`.

### `DEF-06`, `DEF-07`, & `DEF-13` — LLM Routing Resilience, Schema Enforcement & HTTPX Classification
- **Modified:** [response_parser.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/llm/response_parser.py), [provider_registry.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/llm/provider_registry.py), [provider_factory.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/llm/provider_factory.py), [fallback_router.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/llm/fallback_router.py), [evidence_evaluator.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/retrieval/evidence_evaluator.py), [orchestrator.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/orchestrator.py)
- Added `validate_json_schema` and enforced it in both `_BaseSDKAdapter._finalize_response` and `FallbackLLMRouter._validate_provider_response`; attached schemas requiring `"answer"` (`PromptManager`) and `"evaluations"` (`EvidenceEvaluator`), and rejected empty text outputs (`EMPTY_RESPONSE`).
- Hardened `ResponseValidator.validate_and_ground` and `AnswerGenerator.generate` to fail cleanly to `generation_failed` (`INVALID_RESPONSE_SCHEMA`, keeping `retrieved_sources` intact) if `"answer"` is missing or non-string.
- Shared one `FallbackLLMRouter` instance across `EvidenceEvaluator` and `AnswerGenerator` in `RAGPipelineOrchestrator.__init__`.
- Suppressed `google.genai` internal retry loops using `HttpRetryOptions(attempts=1)` when supported; handled safety/empty `resp.text` `ValueError` as `LLMMalformedResponseError`.
- Added shared `_extract_openai_sdk_completion` and `_extract_openai_http_completion` helpers rejecting missing/empty `choices`, non-dict JSON, and `JSONDecodeError`; fixed `classify_provider_exception` to classify `json.JSONDecodeError` (`"Expecting value..."`) and response parsing failures as `LLMMalformedResponseError`, and quota exhaustion messages (`402`, `daily_limit`, `generaterequestsperday`, `resource_exhausted` + quota/limit) as non-retryable `LLMQuotaExhaustedError`; bounded HTTP `429` retries (`<= 1` when fallback exists) and per-slot wall-clock budgets.

### `DEF-09` — Security & Ownership Remediation
- **Modified:** [pipeline.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/ingestion/pipeline.py), [hybrid.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/retrieval/hybrid.py), [vector_store.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/ingestion/vector_store.py), [streamlit_app.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/streamlit_app.py)
- Added `_authorize_document_access` to `IngestionPipeline` enforced on `delete_document`, `reprocess_document`, and `get_or_reextract` (fail-closed whenever `require_owner=True`, `auth_context` is given, or `doc_meta.owner_user_id is not None`), while forwarding verified auth through `_handle_duplicate`.
- Enforced `require_session=bool(req.session_id.strip())` in `SemanticRetrievalEngine.retrieve` (`hybrid.py`) across both pre-embedding auth validation and `uploaded_retriever.retrieve`, rejecting cross-session mismatch requests fail-closed.
- Added optional `auth_context` and `require_owner_filter` owner scoping on `VectorStoreManager.query_by_text`.
- Refactored `backend/streamlit_app.py` to move all runtime page configuration, DB queries, and tabs into `main()` guarded by `if __name__ == "__main__":`, eliminating import-time SQLite/Chroma side effects; gated runtime UI access behind fail-closed `resolve_streamlit_auth_context()` and enforced `require_owner=True` + owner-scoped document listing, upload, reprocessing, deletion, extraction, and vector search.

### `DEF-14` — Evaluation & Test Reliability
- **Modified:** [phase10_eval.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/scripts/phase10_eval.py), [test_extraction.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/tests/test_extraction.py)
- Separated `citation_validity` (grounded against retrieved `res.retrieved_sources` / `context_map_ids` without rejected IDs) from `citation_precision` (matching `expected_record_ids`).
- Updated `test_audio_transcription_fallback` in `backend/tests/test_extraction.py` to accept missing-dependency error messages emitted by `audio_transcriber.py`.

---

## 4. Test Execution & Verification Summary

- **Diff / Whitespace Check:** `git diff --check` exited with code `0` (clean).
- **Complete Repository Test Run (after final edit):**
  - Command: `python -m pytest -v --tb=short` (in `E:\RAG\UpToSkills-RAG-Ingestion-Pipeline-Clean`)
  - Result: **`434 collected`, `434 passed`, `0 failed`, `0 skipped`, `0 errors` in `141.43s`** (`0:02:21`, exit code `0`).
  - Covered all backend test suites (`backend/tests/test_*.py`, including new Stage 2B tests in `test_query_understanding.py`, `test_phase10_answer_generation.py`, `test_llm_fallback_router.py`, `test_ownership_and_migration.py`, `test_phase8_retrieval.py`, `test_extraction.py`) and QA prototype tests (`prototype/assistant_qa/tests/test_assistant_qa.py`, `prototype/assistant_qa/tests/test_cli_chat.py`).

---

## 5. Next Action Required from Project Lead

Review Stage 2B changes (`git diff` across modified backend/prototype/test files) and confirm authorization before proceeding to **Stage 2C** (`DEF-10`, `DEF-11`, `DEF-12`, `DEF-15`).
