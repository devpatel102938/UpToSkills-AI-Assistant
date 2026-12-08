# MEDIA ARCHITECTURE AUDIT — Phase 0 Report

**Repository:** `E:\RAG\UpToSkills-RAG-Ingestion-Pipeline-Clean`
**Active Branch:** `w1-live-web-retrieval` (`28c69f6`, uncommitted working-tree changes present)
**Audit Date:** 2026-12-07
**Status:** Phase 0 Read-Only Audit Complete — **STOPPED prior to coding Phase 1+** pending sign-off on architectural & protected-boundary decisions below.

---

## 1. Executive Summary

The repository already contains substantial low-level validation, OCR, video frame extraction, and audio transcription primitives inside `backend/ingestion/`, as well as the multi-slot LLM fallback router (`backend/llm/`), Phase 7–10 RAG pipeline (`backend/query/`, `backend/retrieval/`, `backend/generation/`), W1 live-web contracts, and InternOps fail-closed security gates.

However, **six structural gaps and dependency boundaries** must be resolved cleanly before implementing Phases 1–11:

1. **No FastAPI server exists yet** (`fastapi` and `uvicorn` are installed, and `HttpAssistantAdapter` references `/api/v1/assistant/query` and `/api/v1/assistant/status`, but no backend HTTP routes exist).
2. **React frontend source files are not present in this workspace** (`frontend/` contains only 8 architecture `README.md` scaffolds; no `.tsx`/`.jsx`/`package.json` exists in `E:\RAG`).
3. **Ingestion pipeline persists to global storage & ChromaDB**, whereas attachment routing requires session/owner-isolated, on-demand, non-global-persisted media handling with lazy preview vs full extraction.
4. **Protected modules & M1 boundary**: `backend/generation/orchestrator.py` and 7 other files are M1-protected, `M1` is not yet merged, and `SourceType` across `backend/retrieval/` and `backend/generation/` currently permits only `"uploaded_document" | "platform_knowledge_base" | "official_website"`.
5. **Multimodal LLM vision support is absent**: `LLMMessage.content` (`backend/llm/models.py`) is strictly `str` (text-only), no local VLM is installed, and `RAG_ENABLE_LIVE_WEB=false` + offline test rules prohibit downloading models or calling external APIs during automated tests.
6. **Git branch/worktree state**: `feature/media-analysis-routing` does not exist yet, while `w1-live-web-retrieval` holds uncommitted changes from W1 + InternOps security work (`27` modified tracked files, `11` untracked files).

---

## 2. Git & Environment Baseline Snapshot

### 2.1 Git State (Inspected Read-Only)
- **Current branch:** `w1-live-web-retrieval` (`28c69f6`).
- **Existing local branches:** `main`, `phase-6-review`, `phase-7-query-understanding`, `phase-8-semantic-retrieval`, `phase-9-evidence-context`, `w1-live-web-retrieval`. (`feature/media-analysis-routing` does not exist.)
- **Worktrees:** Single worktree at `E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean`.
- **Pre-existing uncommitted work on `w1-live-web-retrieval`:**
  - Modified tracked (`27`): `backend/config.py`, `backend/eval/runner.py`, `backend/generation/{generator,models,prompt_manager,validator}.py`, `backend/query/{catalog,classifier,preprocessor}.py`, `backend/retrieval/{__init__,auth,context_builder,evidence_evaluator,hybrid,models,phase9_models,platform_kb}.py`, `backend/scripts/phase10_eval.py`, `backend/tests/{test_phase10_answer_generation,test_phase8_retrieval,test_query_understanding,test_stage4_benchmark}.py`, `prototype/assistant_qa/{app,assistant_client,response_formatter}.py`, `prototype/assistant_qa/tests/{test_assistant_qa,test_cli_chat}.py`.
  - Untracked (`11`): `backend/retrieval/{live_web,live_web_policy,web_cache,web_sources}.py`, `backend/tests/{test_internops_access_security,test_live_web_cache,test_live_web_policy,test_live_web_security,test_multi_source_evidence_fusion,test_w1_provenance_passthrough}.py`.
- **Configuration Safety:** `LIVE_WEB_ENABLED = False`, `ENABLE_MULTIMODAL = False` (runtime `RAG_ENABLE_MULTIMODAL` defaults `false`), `.env` has no `LIVE_WEB` override.

### 2.2 Baseline Regression Results (Verified Before Any New Changes)
| Suite Group | Command Scope | Outcome |
|---|---|---|
| Ingestion & Multimodal | `test_validator.py`, `test_extraction.py`, `test_multimodal_ocr.py`, `test_multimodal_video.py`, `test_audio_transcriber.py`, `test_tesseract_integration.py` | **63 passed in 87.94s** |
| W1, Query, Security, Phase 10 & Prototype | `test_internops_access_security.py`, `test_w1_provenance_passthrough.py`, `test_multi_source_evidence_fusion.py`, `test_live_web_security.py`, `test_live_web_cache.py`, `test_live_web_policy.py`, `test_query_understanding.py`, `test_phase10_answer_generation.py`, `test_assistant_qa.py`, `test_cli_chat.py` | **207 passed in 83.08s** |
| Retrieval, Evidence, Context & Stage 4 | `test_phase8_retrieval.py`, `test_phase9_evidence_and_context.py`, `test_stage4_benchmark.py` | **38 passed in 178.46s** |
| Syntax & Git Hygiene | `python -m compileall -q backend prototype` / `git diff --check` | **Exit 0 / Exit 0** |

### 2.3 Verified Runtime Capabilities (Python 3.13 + Binaries)
- **Web / API:** `fastapi==0.116.1`, `uvicorn==0.35.0`, `python-multipart==0.0.20`, `httpx==0.28.1`, `pydantic==2.14.4`.
- **Documents:** `pymupdf==2.1`, `python-docx==1.2.0`.
- **Images & OCR:** `pillow==11.3.0`, `pytesseract==0.3.13`, plus `E:\RAG\tesseract.exe` and `E:\RAG\tessdata` (verified automatically by `backend/config.py:resolve_tesseract_cmd()` and `backend/ingestion/text_extractor.py`).
- **Audio & Video:** `faster-whisper==1.2.1` (`WHISPER_MODEL_SIZE=tiny`, `WHISPER_DEVICE=cpu`, `WHISPER_COMPUTE_TYPE=int8`), `av==13.1.0`, `imageio-ffmpeg==0.8.1` (bundled `ffmpeg`), `opencv-python-headless==5.1.0.95`. (`ffprobe` is not installed separately on `PATH`.)

---

## 3. Existing Reusable Components vs Missing Functionality

### 3.1 Existing Reusable Components
| Capability | Existing Module / Symbol | Notes on Reuse |
|---|---|---|
| Category/Extension/MIME/Size Config | `backend/config.py` (`ALLOWED_EXTENSIONS`, `ALLOWED_MIME_TYPES`, `EXTENSION_TO_CATEGORY`, `MAX_SIZES_BYTES`, `resolve_tesseract_cmd`) | Supports `.pdf/.docx/.txt` (`25 MB`), `.png/.jpg/.jpeg/.webp` (`15 MB`), `.mp4/.mov/.avi/.mkv/.webm` (`100 MB`), `.mp3/.wav/.m4a/.aac/.ogg/.flac` (`50 MB`). |
| Magic-Byte, Corruption & Filename Validation | `backend/ingestion/validator.py` (`FileValidator`) | Already validates filename sanitization, SHA-256, 0-byte, category limits, PDF/DOCX/TXT, PNG/JPEG/WEBP (with `Image.verify()`), MP4/MOV/AVI/MKV/WEBM headers, MP3/WAV/M4A/AAC/OGG/FLAC headers. **Reuse directly** rather than reimplementing. |
| Image & Scanned-PDF OCR | `backend/ingestion/text_extractor.py` (`run_ocr`, `extract_image`, `extract_pdf`, `extract_docx`, `extract_txt`, `is_ocr_available`, `is_scanned_pdf`) | `run_ocr()` works with Tesseract + supports custom test OCR hooks via `set_ocr_engine()`. |
| Video Frame Sampling + OCR | `backend/ingestion/text_extractor.py` (`extract_video`) | Uses OpenCV + Tesseract (`frame_interval_seconds`, `max_frames`). |
| Audio & Video Speech Transcription | `backend/ingestion/audio_transcriber.py` (`transcribe_audio`, `transcribe_video`, `extract_audio_from_video`, `preprocess_audio_ffmpeg`, `WhisperModelManager`, `get_audio_duration`, `is_transcription_available`, `format_timestamp`) | Includes lazy singleton `WhisperModelManager` and PyAV >= 14 compatibility shim (`_safe_av_open`). |
| Text Preprocessing & Chunking | `backend/ingestion/preprocessing.py` (`preprocess_text`, `recursive_chunking`, `verify_chunk_tokens`) | Clean reuse for transient media text chunking without persisting to global ChromaDB. |
| Auth & InternOps Access Guardrails | `backend/retrieval/auth.py` (`TrustedAuthContext`, `validate_trusted_auth`, `has_valid_trusted_auth`, `is_private_internops_evidence`, `is_protected_internops_url`) | Enforces fail-closed ownership, session matching, and private InternOps protection. |
| Prompt Injection Guardrails | `backend/retrieval/_security.py` (`scan_prompt_injection`, `sanitize_untrusted_evidence_for_prompt`) | Neutralizes injection strings embedded in OCR text, transcripts, or document extracts. |
| RAG Stages 7–10 | `QueryUnderstandingEngine`, `SemanticRetrievalEngine`, `EvidenceEvaluator`, `ContextBuilder`, `AnswerGenerator`, `ResponseValidator`, `FallbackLLMRouter` | Existing KB-first + multi-source RAG pipeline. |
| QA Client / Formatter Contracts | `prototype/assistant_qa/assistant_client.py` (`AssistantClient`, `AssistantQuery`, `AssistantResponse`, `HttpAssistantAdapter`, `LocalAssistantAdapter`), `prototype/assistant_qa/response_formatter.py` | Clean decoupled DTO pattern + UI resource/status formatters (`response_formatter` keeps zero `backend.*` imports). |

### 3.2 Gaps / Missing Functionality Requiring Addition
1. **Isolated Attachment Validation & Sandbox Manager (`backend/media/media_validator.py`)**:
   - File signature checks exist in `FileValidator`, but we lack **media-specific runtime limits and safety guards**: attachment count limits, image pixel-dimension caps (decompression bomb defense via `Image.MAX_IMAGE_PIXELS` / `(W, H)` check), audio/video duration inspection *before* heavy decoding, declared-MIME vs magic-byte mismatch rejection (`content_type` vs inspected signature), timeout wrappers, and ephemeral session-scoped temp workspace with deterministic `cleanup()` (instead of saving into `backend/storage/uploads` + `metadata.db` + global `uptoskills_rag`).
2. **Word/Character Confidence & Non-Text Signal Extraction (`backend/media/image_analyzer.py`, `audio_analyzer.py`, `video_analyzer.py`)**:
   - `extract_image()` currently only calls `pytesseract.image_to_string()` (no word/mean OCR confidence score, image dimensions, visual-type heuristics, or UI/screenshot vs photo signals). Low-confidence OCR thresholds are missing.
   - `transcribe_audio()` exposes `language_probability`, but does not aggregate per-segment `avg_logprob` / `no_speech_prob` confidence or enforce transcription timeouts / max duration / concise entity extraction.
   - `extract_video()` processes frames linearly every `1.0s` (up to `60` frames) regardless of frame duplication or scene changes, and `transcribe_video()` only runs audio without combining metadata + keyframe/scene deduplication + audio transcript into one bounded summary.
   - Neither `audio_transcriber` nor `text_extractor` exposes a **lightweight preview pass** (metadata + quick check without running full Whisper/multi-frame OCR) for **Scenario A** (media without question) and **Scenario D** (skip heavy analysis when attachment is irrelevant).
3. **Deterministic Attachment Relevance & Intent Router (`backend/media/attachment_relevance.py`, `backend/media/media_router.py`)**:
   - Missing completely: classifying `relevant | partially_relevant | irrelevant | insufficient_information | processing_failed | pending_user_question` across Scenarios A–G (including multi-attachment per-file relevance filtering, resume/task-relevance without needing literal `"UpToSkills"` keywords per Scenario E, and rejecting unrelated query + attachment bypassing domain rules per Scenario F).
4. **Media Provenance & Context Integration Layer (`backend/media/models.py`, `backend/media/attachment_context.py`)**:
   - Missing structured attachment DTOs tracking `attachment_id`, `owner_user_id`, `session_id`, `media_type`, `processing_status`, `extraction_method`, `extracted_content`, `confidence`, `timestamp`, `evidence_ref`, `source_attribution`, and cross-user / cross-session access checks.
5. **FastAPI Service Layer (`backend/api/`)**:
   - Missing FastAPI app implementing `POST /api/v1/assistant/query` (supporting both `application/json` text-only backward compatibility and `multipart/form-data` with optional `query`, optional `files`, `session_id`) and `GET /api/v1/assistant/status`.
6. **Frontend Attachment API Spec / React Integration Spec**:
   - Existing `frontend/ai-assistant/` contains README placeholders only; needs explicit TypeScript/JSON contract documentation & attachment preview schema without modifying frontend files prematurely.

---

## 4. Proposed Component Boundaries & Architecture

To adhere strictly to **"do not rewrite or break existing RAG"**, **"do not modify M1-protected files"**, and **"use an isolated adapter until M1 integration is available"**:

```text
FastAPI (`backend/api/`) [JSON text-only + multipart/form-data]
        │
        ▼
Isolated Media-Aware Orchestrator (`backend/media/media_router.py`)
  ├── 1. Session & Auth Scope Verification (`TrustedAuthContext` / fail-closed session scoping)
  ├── 2. Media Validation (`backend/media/media_validator.py` -> wraps `FileValidator` + size/dim/duration/count/temp-cleanup guards)
  ├── 3. Query Presence & Existing Query Understanding (`QueryUnderstandingEngine` read-only call)
  ├── 4. Two-Stage Lazy Media Analysis + Deterministic Relevance Routing:
  │       ├── Lightweight metadata/header preview (Scenario A & pre-filter; skips heavy Whisper/OCR if unneeded)
  │       ├── `attachment_relevance.py` -> decides per-attachment status & whether deep extraction is needed
  │       └── On-demand Deep Extraction (`image_analyzer.py`, `audio_analyzer.py`, `video_analyzer.py`, + PDF/DOCX/TXT helper reuse)
  ├── 5. Existing RAG Reuse (when query warrants KB/uploaded-doc evidence; never touches `orchestrator.py`):
  │       ├── `SemanticRetrievalEngine.retrieve(...)` (fails closed on InternOps without auth; skipped for Scenario A / pure unrelated media)
  │       ├── Note: `RAG_ENABLE_LIVE_WEB=false` preserved; `LiveWebRetrievalCoordinator` hook kept disabled/fail-closed
  │       └── `EvidenceEvaluator` + `ContextBuilder` + `AnswerGenerator` (`FallbackLLMRouter`) + `ResponseValidator`
  └── 6. `AttachmentContextBuilder` + Unified Grounded Synthesis & Cleanup of ephemeral temp files
```

### Proposed New Modules
- `backend/media/__init__.py`
- `backend/media/models.py` — Typed contracts for `MediaCategory`, `AttachmentValidationResult`, `AttachmentRelevanceStatus`, `MediaAnalysisResult`, `MediaEvidenceItem`, `AttachmentRoutingSummary`, `MediaAssistedQueryRequest/Result`.
- `backend/media/media_validator.py` — Wraps `FileValidator` with MIME/magic consistency checks, image pixel bounds, media duration inspection, attachment count limits, ephemeral session-scoped temp workspace, and deterministic cleanup.
- `backend/media/image_analyzer.py` — Reuses `extract_image` / `run_ocr`, adds `image_to_data` confidence calculation, low-confidence suppression/flagging, dimensions, UI-screenshot vs photo heuristic signals, and prompt-injection scanning.
- `backend/media/audio_analyzer.py` — Reuses `audio_transcriber` (`transcribe_audio`, `get_audio_duration`, `WhisperModelManager`), adds duration cap, timeout guard, confidence aggregation, no-fabrication low-confidence handling, concise summary/entity hints, and prompt-injection scanning.
- `backend/media/video_analyzer.py` — Reuses `extract_audio_from_video`, `transcribe_video`, `extract_video`, adds duration/frame-budget caps, histogram/scene-change keyframe selection so duplicate static frames aren't OCR'd repeatedly, merged timestamped visual+speech summary, and timeout/cleanup control.
- `backend/media/media_analyzer.py` — Unified dispatcher across images, audio, video, and document attachments (`pdf`, `docx`, `txt` for attachments like uploaded resumes in Scenario E without persisting to global `uptoskills_rag`), supporting both `preview` (lightweight) and `full` (deep) modes plus per-task concurrency/timeout guards.
- `backend/media/attachment_relevance.py` — Deterministic relevance classifier & multi-attachment selector covering Scenarios A–G without relying on an LLM for security/routing.
- `backend/media/attachment_context.py` — Converts authorized relevant media evidence into structured provenance records + prompt-safe context blocks (isolating cross-user/cross-session data and blocking InternOps privilege escalation from uploaded screenshots).
- `backend/media/media_router.py` — Isolated adapter (`MediaAwareRAGAdapter`) orchestrating Scenarios A–G across `QueryUnderstandingEngine`, `SemanticRetrievalEngine`, `EvidenceEvaluator`, `ContextBuilder`, and `AnswerGenerator`.
- `backend/api/` (`__init__.py`, `app.py`, `schemas.py`) — FastAPI HTTP layer (`POST /api/v1/assistant/query`, `GET /api/v1/assistant/status`) supporting both legacy JSON payloads (`HttpAssistantAdapter` backward compatibility) and `multipart/form-data`.

---

## 5. Conceptual API Contract (Backward-Compatible Additive Design)

Aligned with `prototype/assistant_qa/assistant_client.py` (`HttpAssistantAdapter`):

- **Existing expectation in `HttpAssistantAdapter`:**
  - `POST /api/v1/assistant/query` accepting JSON `{query, requested_scope, top_k}` and returning `AssistantResponse`-compatible JSON.
  - `GET /api/v1/assistant/status` returning `BackendStatusSnapshot`-compatible JSON.
- **Additive Evolution:**
  - `POST /api/v1/assistant/query` inspects `Content-Type`:
    - `application/json`: processes text-only `query` with identical existing behavior and response fields (`attachment_analysis=None` or `{processed: false, ...}`).
    - `multipart/form-data`: accepts `query` (optional `Form`), `files` (optional `List[UploadFile]`), `requested_scope` (optional `Form`, default `"auto"`), `top_k` (optional `Form`, default `5`), `session_id` (optional `Form`), plus server-side verified `TrustedAuthContext` (never trusting client-supplied `user_id`).
  - **Response Payload (backward-compatible extension of `AssistantResponse`):** Keeps all `AssistantResponse` fields (`query`, `normalized_query`, `answer`, `response_status`, `grounded`, `success`, `citations`, `retrieved_sources`, `evidence`, `provider_info`, `errors`, etc.) AND exposes clean top-level/nested attachment fields (`status`, `attachment_analysis: {processed, pending_user_question, relevant_attachments, ignored_attachments, attachment_statuses}`, `sources`, `requires_clarification`). Internal IDs/file paths are never exposed in user-facing `answer` prose.

---

## 6. Dependencies & Hardware Fallback Audit

| Feature | Required Packages / Binaries | Local Status | CPU Fallback / Timeout Policy |
|---|---|---|---|
| Validation & Image Inspect | `Pillow` (`11.3.0`), `FileValidator` | Installed | CPU only, fast (<50 ms/image); max pixels guard against image bombs. |
| Image / Frame OCR | `pytesseract` (`0.3.13`), `E:\RAG\tesseract.exe` + `E:\RAG\tessdata` | Installed | CPU subprocess with hard timeout; skips or returns honest `ocr_unavailable` cleanly. |
| Audio / Video Speech | `faster-whisper` (`1.2.1`), `av` (`13.1.0`), `imageio-ffmpeg` (`0.8.1`) | Installed | Runs `WHISPER_DEVICE=cpu`, `WHISPER_COMPUTE_TYPE=int8`, `WHISPER_MODEL_SIZE=tiny`; lazy loaded on demand (`WhisperModelManager`), bounded by max duration & timeout. |
| Video Frame Sampling | `opencv-python-headless` (`5.1.0.95`) | Installed | Bounded interval + scene-diff threshold + max keyframes cap; CPU only. |
| FastAPI Server | `fastapi` (`0.116.1`), `uvicorn` (`0.35.0`), `python-multipart` (`0.0.20`) | Installed | Stateless async/threadpool request boundary cleanly capping upload count & total bytes. |
| Vision LLM Calls | Multimodal `LLMMessage` blocks / local VLM | **Not Available** | Deferred; `FallbackLLMRouter` stays text-only so zero large weights download automatically and offline tests stay mocked. |

---

## 7. Protected Files & Critical Integration Dependencies (STOP / Decision Points)

### 7.1 Protected Files Audit
- **M1-Protected (DO NOT MODIFY):**
  - `backend/generation/orchestrator.py`
  - `backend/generation/prompt_manager.py`
  - `backend/query/understanding.py`
  - `backend/query/classifier.py`
  - `backend/query/catalog.py`
  - `backend/ingestion/metadata.py`
  - `prototype/assistant_qa/app.py`
  - `prototype/assistant_qa/assistant_client.py`
- **Broadly Protected Packages:** `backend/query/`, `backend/retrieval/`, `backend/generation/`, `backend/ingestion/`, `backend/storage/`, `prototype/assistant_qa/`, KB JSON, ChromaDB, `metadata.db`, `web_cache.db`, `.env`.

### 7.2 Three Decisions Needed Before Coding Phase 1+

1. **Git Isolation Strategy (`w1-live-web-retrieval` vs `feature/media-analysis-routing`)**:
   - Currently `w1-live-web-retrieval` has uncommitted changes across 27 tracked + 11 untracked files.
   - Because Git rules forbid stashing, resetting, discarding, committing, or pushing another developer's uncommitted changes, creating `feature/media-analysis-routing` from `main` cleanly omits W1 + Phase A security work, whereas creating it in the active repo without handling uncommitted changes triggers branch-switch risk.
   - **Recommended Option**: Confirm whether you want us to (a) implement new isolated files (`backend/media/`, `backend/api/`, `backend/tests/test_media_*.py`) right here on the current working tree cleanly alongside existing changes, OR (b) after you commit/snapshot your W1 + Phase A work, branch `feature/media-analysis-routing` from `w1-live-web-retrieval`.

2. **How `"uploaded_media"` Provenance Maps to Protected Phase 8–10 Contracts**:
   - `SourceType` in `backend/retrieval/models.py` (`phase9_models.py`, `generation/models.py`) is locked to `Literal["uploaded_document", "platform_knowledge_base", "official_website"]`, and `ContextBuilder` / `EvidenceEvaluator` / `AnswerGenerator` (`PromptManager`) gate specifically on those 3 values.
   - **Option A (Zero Protected-File Edits — Strongly Recommended)**: Keep `source_type="uploaded_media"` strictly in `backend/media/` DTOs (`MediaEvidenceItem`, `AttachmentRoutingSummary`) and FastAPI `sources` / `attachment_analysis` responses, while inside `MediaAwareRAGAdapter` (isolated adapter) map session-authorized relevant media items through existing Phase 9/10 `EvaluatedEvidence`/`ContextBundle` (`source_type="uploaded_document"` internally for prompt injection/citation/ownership compatibility, or direct `ContextBundle` synthesis without writing to ChromaDB or `metadata.db`), preserving **100% zero edits to all protected files (`backend/retrieval/`, `backend/generation/`, `backend/query/`, `backend/ingestion/`)**.
   - **Option B (Modify `SourceType` in Protected Files)**: Explicitly approve additive edits to `backend/retrieval/models.py`, `evidence_evaluator.py`, `context_builder.py`, `generation/generator.py`, `generation/validator.py` (would still keep M1-protected files untouched, though requires modifying protected directories).

3. **Non-Text Image Interpretation Strategy (No VLM Installed)**:
   - Without an external VLM call or multimodal `LLMMessage` changes in protected `backend/llm/`, non-text photos (e.g., Scenario D cat image) will be analyzed via deterministic metadata + OCR + UI/photo heuristics (never fabricating detected objects). If OCR is empty and visual content cannot be read textually, Scenario A/B will honestly report layout/dimension/text-absence limitations unless an explicit pluggable vision provider callback is approved later.

---

## 8. Integration Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Global KB / ChromaDB pollution from chat attachments | Cross-user leak or permanent stale vectors | Keep attachment validation & extraction strictly in an ephemeral per-request/per-session sandbox (`backend/media/`) with deterministic cleanup; never call `IngestionPipeline` global Chroma/SQLite indexing for transient attachments. |
| InternOps screenshot authentication bypass | User uploads screenshot of `/internops/tasks` expecting restricted InternOps answers | Enforce `is_private_internops_evidence` + `is_protected_internops_url` checks on OCR text and attachment queries; never mint `TrustedAuthContext` or unlock InternOps KB docs from uploaded screenshots. |
| Prompt injection via OCR / audio transcripts | Malicious text in image/audio hijacking LLM | Run `scan_prompt_injection()` + `sanitize_untrusted_evidence_for_prompt()` on every extracted image/audio/video/doc snippet and wrap in `<untrusted_evidence>` boundaries. |
| Cross-user / cross-session attachment access | Accessing `attachment_id` or temp cache across users/sessions | Bind every validated attachment handle to `(owner_user_id, session_id)` and verify match fail-closed on every reuse or API lookup. |
| Heavy Whisper/OCR startup & latency | Blocking Streamlit/API requests or exhausting CPU | Keep Whisper/Tesseract/OpenCV lazily loaded only after lightweight metadata preview + deterministic `attachment_relevance` confirms analysis is necessary, with hard timeouts and frame/duration limits. |
| Breaking text-only FastAPI callers or Streamlit QA tests | Regression in `HttpAssistantAdapter` or `LocalAssistantAdapter` | Make `POST /api/v1/assistant/query` accept both JSON and `multipart/form-data`; keep `prototype/assistant_qa/` completely untouched. |

---

## 9. Recommended Implementation Sequence (Post-Audit Sign-Off)

1. **Phase 1 — Media Validation (`backend/media/models.py`, `backend/media/media_validator.py`)**: Reuse `FileValidator`, add declared-MIME vs magic-byte mismatch check, image pixel dimensions limit, media duration pre-check, attachment count & total payload caps, session-isolated temp workspace, and deterministic cleanup + tests.
2. **Phase 2 — Media Analysis (`image_analyzer.py`, `audio_analyzer.py`, `video_analyzer.py`, `media_analyzer.py`)**: Lazy preview + bounded deep extraction (OCR confidence + heuristics; Whisper segment confidence + timeout; scene-change keyframe selection + video audio transcription + merged bounded summary) + injection scanning + offline mocked tests.
3. **Phase 3 — Intelligent Attachment Router (`attachment_relevance.py`)**: Deterministic Scenarios A–G routing (`relevant`, `partially_relevant`, `irrelevant`, `insufficient_information`, `processing_failed`, `pending_user_question`), multi-attachment filtering, resume/task-relevance without literal UpToSkills keyword dependency, OOD preservation.
4. **Phase 4–6 — Isolated Adapter, Provenance & Answer Synthesis (`attachment_context.py`, `media_router.py`)**: Integrate `QueryUnderstandingEngine`, `SemanticRetrievalEngine`, `EvidenceEvaluator`, `ContextBuilder`, `AnswerGenerator`, `ResponseValidator` via isolated `MediaAwareRAGAdapter` without touching `orchestrator.py` or M1-protected files; enforce InternOps & cross-session security and conflict/partial synthesis.
5. **Phase 7 & 10 — FastAPI Contract & Frontend Spec (`backend/api/`, docs)**: Add backward-compatible `POST /api/v1/assistant/query` (JSON + multipart) and `GET /api/v1/assistant/status`, plus React TypeScript/upload/preview API contract docs (no React/Streamlit redesign).
6. **Phase 8, 9 & 11 — Full Offline Media Matrix (All 25 Scenarios) + Resource Limits Verification + Full Regression Suite Comparison**.
