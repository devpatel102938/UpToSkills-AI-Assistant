# UpToSkills AI Assistant — Requirements Gap Analysis (Stage 1 Finalized Baseline)

**Repository:** `E:\RAG\UpToSkills-RAG-Ingestion-Pipeline-Clean` (`phase-9-evidence-context` @ `a76bbdb`)
**Audit Date:** 2026-12-04<br>
**Scope Rule:** Strictly documentation-only read-only audit (`docs/audit/` updated; zero source/KB/SQLite/Chroma/`.env`/Git mutations).

---

## 1. Executive Summary

Incorporating both newly verified original planning artifacts—`UpToSkills_AI_Support_Assistant_SRS_and_Team_Plan.docx` (v1.0, `13 November 2026`, *Draft baseline*) and the project lead's **15-Phase Development Worktable** (`Screenshot 2026-11-30 193853.png` & `Screenshot 2026-11-30 193907.png`)—yields **91 deduplicated atomic entries** in [`REQUIREMENTS_TRACEABILITY_MATRIX.md`](REQUIREMENTS_TRACEABILITY_MATRIX.md):

| Status | Total (91) | Cat A: Original Scope (81) | Cat B: Inferred / QA Utilities (5) | Cat C: Audit Recommendations (5) |
|---|---:|---:|---:|---:|
| **`VERIFIED`** | **36** | 34 (`42.0%` of Cat A) | 2 | 0 |
| **`PARTIALLY_IMPLEMENTED`** | **26** | 24 (`29.6%` of Cat A) | 2 | 0 |
| **`IMPLEMENTED_UNVERIFIED`** | **3** | 3 (`3.7%` of Cat A) | 0 | 0 |
| **`NOT_IMPLEMENTED`** | **16** | 11 (`13.6%` of Cat A) | 0 | 5 |
| **`BLOCKED`** | **3** | 3 (`3.7%` of Cat A) | 0 | 0 |
| **`UNCLEAR`** | **6** | 5 (`6.2%` of Cat A) | 1 | 0 |
| **`NOT_APPLICABLE`** | **1** | 1 (`1.2%` of Cat A) | 0 | 0 |

**Bottom Line:**
1. **Phases 1–8** (Ingestion, Multimodal OCR/Audio, Curated KB, Query Understanding, Ownership-Isolated Retrieval) are implemented locally, **but Phase 9–11 QA quality (`Issues A–H` / `DEF-01..08`) fails live verification** because `406` automated backend tests relied heavily on synthetic fixtures and canned `MockLLMProviderAdapter` JSON payloads.
2. **SRS Commitments Missing in Current Code:** Beyond Phase 13–15 backend/API/React/deployment integration, **SRS `FR-08`/`UC-03` (Pre-onboarding guidance content)** is mostly missing (`route_only`), **SRS `FR-13..15`/`UC-05` (HR Escalation ticketing)** and **`FR-16..17`/`UC-06` (Meeting scheduling)** and **`FR-19` (User feedback)** are **`NOT_IMPLEMENTED`**.
3. **Architecture & Scope Drift Requires Lead Sign-Off:** Actual backend engineering used **Python + ChromaDB + SQLite + Z.AI GLM-4.5-Flash / Gemini 3.8 Flash** and expanded the KB to **51 Student App public/feature pages + 17 InternOps internal portal pages**, diverging from the **SRS Draft's React/Node.js/MongoDB** proposal (`D-01`–`D-10` still unresolved).

---

## 2. Original Project Objectives (Separated A / B / C)

### A. Documented Project Objectives (Draft SRS v1.0 & 15-Phase Worktable)
- **SRS v1.0 (`13 Nov 2026`, *Draft Baseline — Confirm Open Decisions `D-01..D-10`*)**: Build the *UpToSkills AI Support Assistant* web application for prospective applicants, selected/incoming interns, current interns, HR staff, and administrators (`Table 1`) covering UpToSkills overview, internship application steps (`FR-07`, `UC-02`), pre-onboarding procedures (`FR-08`, `UC-03`), authorized PDF/KB management (`FR-09..11`, `UC-04`), RAG Q&A with source citations (`FR-01..06`, `UC-01`), uncertainty fallback & HR escalation (`FR-12..15`, `UC-05`), meeting request scheduling (`FR-16..17`, `UC-06`), multi-turn session context (`FR-18`), helpfulness feedback (`FR-19`), and operational logging (`FR-20`), governed by `NFR-01..12` and organized into team workstreams `P0–P8`.
- **Authoritative 15-Phase Worktable (`Screenshots 2026-11-30`)**: Breaks the AI/RAG pipeline and product delivery cleanly into:
  `1. Document Upload & Validation` -> `2. Text Extraction & Transcription` -> `3. Text Preprocessing & Chunking` -> `4. Embedding Generation & Vector Storage` -> `5. Multimodal Ingestion & Pipeline Integration` -> `6. Knowledge Base Preparation & Indexing` -> `7. Query Understanding & Domain Classification` -> `8. Query Embedding & Semantic Retrieval` -> `9. Evidence Evaluation & Context Building` -> `10. Google Cloud LLM API Integration` -> `11. Grounded Answer Generation` -> `12. Guardrails, Safety & Fallback Mechanism` -> `13. Conversation & Backend Integration` -> `14. RAG Evaluation & Testing` -> `15. Production Readiness & Deployment`.
- **Supplementary Ingestion Workstream SRS (`E:\Downloads\Downloads\SRSRAG.docx`, `UTS-AI-SRS-ING-001`, 26 Nov 2026)**: Deployment baseline documenting Phases 1–5 (`170/170` historical tests) while preserving external management decision points on knowledge owners, hosting, and query integration.

### B. Additional Requirements Inferred / Scoped Outside Worktable
- `REQ-B-01`: Detachable Streamlit QA Testing Chatbot (`prototype/assistant_qa/app.py`).
- `REQ-B-02`: Standalone VS Code Terminal QA CLI (`prototype/assistant_qa/cli_chat.py`) distinguishing provider latency from total pipeline latency.
- `REQ-B-03`: Opt-in live smoke and evaluation harnesses (`phase9_live_smoke.py`, `phase10_eval.py`).
- `REQ-B-04`: Windows Tesseract resolution (`E:/RAG/tesseract.exe`), console UTF-8 stream handling, and MiniLM startup warm-up ergonomics.
- `REQ-B-05`: Cleanup decision for legacy disk orphan vectors (`24` in `uptoskills_rag`) and stray root worktree artifact.

### C. Audit Recommendations Introduced During Audit
- `REQ-C-01..REQ-C-05` enumerate concrete Stage 2 remediation recommendations (`DEF-01..DEF-15`) identified from code and live traces; they are strictly recommendations until approved.

---

## 3. Phase-by-Phase Implementation & Worktable Alignment

- **Worktable Phases 1–8 (`Ingestion`, `KB`, `Query`, `Retrieval`)**: Implemented in `backend/ingestion/`, `backend/query/`, `backend/retrieval/` matching exact Phase 1–8 titles (`Phase 8` uses shared MiniLM embedding + ChromaDB + fail-closed `TrustedAuthContext`, though `PlatformKBRetriever` has Issue B and production `AuthProvider` is `BLOCKED`).
- **Worktable Phase 9 (`Evidence Evaluation & Context Building`) & Phase 10 (`Google Cloud LLM API Integration`)**: Repository documentation merged both into **Repo `"Phase 9"`** (`backend/retrieval/evidence_evaluator.py`, `context_builder.py` + `backend/llm/`), and Phase 10 pivoted from Google-only to **Slot 1 Z.AI `glm-4.5-flash` + Slot 2 Google `gemini-3.8-flash`**. Both phases have confirmed P0/P1 defects (`Issues A, F, G`) and live Gemini quota exhaustion (`BLOCKED`).
- **Worktable Phase 11 (`Grounded Answer Generation`)**: Implemented as **Repo `"Phase 10"`** (`backend/generation/`). Meets core prompt/orchestrator design, fails P0/P1 on `[C1, C2]` parsing (`Issue D`), redundant limitations (`Issue H`), and missing `FR-08`/`UC-03` pre-onboarding content.
- **Worktable Phase 12 (`Guardrails, Safety & Fallback Mechanism`)**: Boundary/injection/abstention guards exist, **but `generator.py` drops `citation_map` on `generation_failed` (`Issue E`), and `FR-13..17`/`UC-05`/`UC-06` (`HR Escalation` & `Meeting Requests`, SRS `P6`/`P7`) are `NOT_IMPLEMENTED`**.
- **Worktable Phase 13 (`Conversation & Backend Integration`)**: **`NOT_IMPLEMENTED`** (`0%` of HTTP API, MongoDB `KnowledgeDocuments`/`ConversationSessions`/`Messages`/`EscalationTickets`/`MeetingRequests`, `FR-18` multi-turn memory, `FR-19` feedback, and React components).
- **Worktable Phase 14 (`RAG Evaluation & Testing`)**: Deterministic tests (`413` collected) verify code/ingestion mechanics; `phase10_eval.py` is mocked over `6/68` records with a metric flaw (`DEF-14`), and unmocked live QA + UAT remain unverified (`IMPLEMENTED_UNVERIFIED`).
- **Worktable Phase 15 (`Production Readiness & Deployment`)**: **`NOT_IMPLEMENTED`** (cold `13.2s` CPU load, `79.8s` failure cascades, unauth `streamlit_app.py`, missing HTTPS/CSP/RBAC/logging sink/backups/hosting/paid quotas).

---

## 4. Architecture & Technology Stack Alignment (SRS Draft vs Actual Implementation)

Per Section 4 of the Stage 1 Finalization request, deviations are recorded without making architecture decisions:

| Layer | Original SRS v1.0 Direction (*Draft TBD*) | Current Repository Implementation | Deviation / Unresolved Decision |
|---|---|---|---|
| **Frontend UI** | `React.js` responsive chat UI + feedback, escalation, meeting & admin forms (`P1`, `FR-01`, `FR-13`, `FR-16`, `FR-19`) | `frontend/` contains **README stubs only**; temporary QA prototypes built in **Streamlit** (`app.py`, `backend/streamlit_app.py`) & **CLI** (`cli_chat.py`) | React UI unstarted; HTTP contract (`HttpAssistantAdapter`: `/api/v1/assistant/query`) differs from SRS Table 7 (`/api/chat`). |
| **Backend & API** | `Node.js` (Express or agreed framework, `P2`) over HTTPS | **Python** RAG libraries (`backend/`); **no HTTP server** (no Node.js/Express and no FastAPI installed yet) | Major backend language shift (JS/Node -> Python); REST API framework & Node-vs-Python integration boundary unresolved. |
| **Operational DB** | `MongoDB` (`KnowledgeDocuments`, `ConversationSessions`, `Messages`, `EscalationTickets`, `MeetingRequests`, `Users/Roles`, `P5`) | **SQLite** (`backend/storage/metadata.db`: 4 tables incl. `schema_migrations` v2); **zero MongoDB** driver or code | Earlier MongoDB migration experiment ignored; Open Questions #1–2 (`D-04`, `D-05`) whether SQLite stays for ingestion or moves to MongoDB remain undecided. |
| **Vector Search & Embeddings** | *"Provider and vector store TBD"* (`D-03`, `D-04`: MongoDB Atlas Vector Search vs separate vector DB) | **ChromaDB** (`uptoskills_rag`, `uptoskills_kb_v0_4`) + local **`all-MiniLM-L6-v2`** (384-d cosine) | Works locally cleanly; Atlas vs standalone ChromaDB in production deployment remains unresolved (`D-04`). |
| **LLM Provider** | SRS: `"TBD"` (`D-03`); Worktable Phase 10: `"Google Cloud LLM API Integration"` | Dual-slot **`Z.AI glm-4.5-flash` (Slot 1)** + **`Google Gemini gemini-3.8-flash` (Slot 2)** (`backend/llm/`) | Shifted primary inference off Google Cloud to Z.AI PaaS due to Gemini `20`/day Free-Tier exhaustion; formal `D-03` approval & quota funding pending. |
| **Ingestion Format Scope** | SRS: `"PDF documents"` (`FR-09`, `FR-10`, `UC-04`, `D-08` scanned PDF TBD) | Supports **18 extensions** across PDF, DOCX, TXT, PNG/JPG/JPEG/WEBP OCR, 6 Audio & 5 Video formats (`RAG_ENABLE_MULTIMODAL=false` default) | Python pipeline exceeds SRS PDF-only scope cleanly, while admin PDF deactivation (`FR-11`) & scanned-PDF `D-08` policy remain unratified. |
| **Authentication** | SRS `D-05` TBD (`anonymous chat vs login`, HR/Admin sign-in required per `NFR-05`) | Phase 8 fail-closed `TrustedAuthContext` + `UnconfiguredAuthProvider` (`auth.py`); unauth `streamlit_app.py` | Production JWT/MongoDB `AuthProvider` (`REQ-P08-06`) blocked until `D-05` & Q#3–Q#4 decided. |

---

## 5. Knowledge Base & SRS Scope Alignment

- **Original SRS v1.0 Scope (`§1`, `§2.1`)**: Question answering strictly scoped to **UpToSkills overview, internship process, application procedures (`FR-07`, `UC-02`), and pre-onboarding instructions (`FR-08`, `UC-03`)**. Explicitly excludes hiring/selection/eligibility decisions, legal/financial advice, unrelated general Q&A, or mutating applicant/intern records (`§2.2`).
- **Actual Collection v0.4.0 Scope (`uptoskills_collection.json`, `68` records)**:
  - **Student Application / Public Website (`51` records)**: Covers application (`UPT-JOBFLOW-001`, `UPT-DISCOVER-001`), **plus broad non-internship features** (Arena coding, Leagues/Hall of Fame, Aura Rewards/Shop, Hackathons/Voting Events/Startupthon, Blogs/Blog Shorts, Enterprise Colleges/Corporates, Thrill, Support Hub/FAQs).
  - **InternOps Portal (`17` records)**: Covers **post-onboarding active intern operations** (`Tasks`, `Meetings`, `My Attendance`, `My Ratings`, `Portal Requests`, `Notice Board`, `My Certificates`, `Social Feed/Communities/Insights`, `Active Sessions`, `Completion Form`).
- **Critical Alignment Findings (Requires Project-Lead Confirmation per `D-01`/`D-02`):**
  1. **Broad Scope Expansion:** Adding public gamification/events/enterprise pages and internal InternOps portal workflows significantly expands original SRS v1.0 target users (`D-01`) and content (`D-02`) and requires project-lead sign-off.
  2. **Missing Core SRS Content (`FR-08`, `UC-03`):** Despite `68` records, **pre-onboarding instructions/checklists** requested in `FR-08`/`UC-03` are minimally covered (`UPT-STUDENT-ONBOARDING-001` is `route_only`), and `20/68` (`29.4%`) records (`My Attendance`, `My Leagues`, `Academics`, `My Certificate`, etc.) lack authenticated UI captures.
  3. **Chunk Skew:** `45.8%` (`195/426`) of Chroma vectors in `uptoskills_kb_v0_4` (`87 verification + 72 notes + 36 relationships`) are disclaimer boilerplate rather than substantive `observations` (`160`) or `overview` (`71`).

---

## 6. Functional & Non-Functional Requirement Coverage

*(Summarized cleanly against all `20` FRs and `12` NFRs from SRS v1.0 without double-counting)*:

- **FRs Substantially Built Locally (`VERIFIED`/`PARTIALLY_IMPLEMENTED`):** `FR-02` (query/size validation), `FR-03` (retrieval — Issue B), `FR-04` (grounded answers — Issues A/B), `FR-05` (citations — Issues D/E), `FR-06` (UpToSkills info — scope expanded), `FR-07` (application steps — Issue A + rank #9 detail), `FR-09`/`FR-10` (upload/extraction/chunking/indexing — `DEF-11`/`DEF-09` auth missing), `FR-12` (fallback — Issue E drops citations), `FR-20` (DTO metrics — no log sink).
- **FRs Missing or Stubbed (`NOT_IMPLEMENTED`/`route_only`):** `FR-01` (React web UI — temporary Streamlit/CLI only), `FR-08` (pre-onboarding checklist content missing/`route_only`), `FR-11` (admin deactivate/replace HTTP route missing), `FR-13..15` (HR escalation tickets & review), `FR-16..17` (meeting request & calendar status), `FR-18` (conversation context), `FR-19` (user feedback).
- **NFRs Status:** Strong on modular separation (`NFR-08`) and privacy sanitization (`NFR-06`, `NFR-10` except Issue H verbosity), partially enforced on secrets (`NFR-04` local `.env` OK, HTTPS/CSP missing) & safe outages (`NFR-07` Issue E/G), and **failing/unimplemented** on performance/availability/scaling (`NFR-01`, `NFR-02`, `NFR-09` — `13.2s` cold start, `79.8s` retry cascade), RBAC (`NFR-05` `BLOCKED`), web compatibility (`NFR-11`), and server observability (`NFR-12`).

---

## 7. Security, Authentication & Database Architecture Readiness

- **Phase 8 Safeguards Verified:** Immutable `TrustedAuthContext` (`_server_sealed=False` on client payloads, `_RESERVED_SENTINELS`), fail-closed `UnconfiguredAuthProvider`, 3-layer SQLite+Chroma+Python owner filtering, SQLite partial unique index `uq_doc_owner_hash`, atomic `claim_document_atomic`, 5-rule `_security.py` prompt-injection escaping, `SecretStr` + `sanitize_error_text` scrubbing.
- **Confirmed Security & Hygiene Defects:**
  - `DEF-09` (`P1`): `backend/streamlit_app.py` executes `MetadataManager(METADATA_DB_PATH)` at import time and runs unscoped/unauthenticated uploads, searches (`query_by_text`), reprocesses, and deletes; `IngestionPipeline.delete_document`/`reprocess_document` lack `auth_context` enforcement; `hybrid.py:325` omits `require_session=True`.
  - `DEF-10` (`P2`): Live `uptoskills_rag` holds `24` legacy orphaned single-chunk `doc_*` vectors + `1` ownerless `.docx` (`12` chunks) quarantined safely at query time but uncleaned on disk (`36` Chroma vectors vs `12` SQLite chunks).
- **Four Open Architectural Questions Preserved (Zero Decisions Made):**
  1. Is MongoDB definitively the operational database for users, sessions, conversations, escalations, meetings, and application data (`D-04`/`D-05`/`P5`)?
  2. Does SQLite (`metadata.db`) remain responsible for ingestion metadata and ownership, or is migration planned?
  3. Must production MongoDB/JWT authentication (`D-05`) be completed before deployment?
  4. Who (`Express/Node` vs `FastAPI` vs shared `AuthProvider` middleware) verifies JWT/session credentials and mints server-sealed `TrustedAuthContext`?

---

## 8. Retrieval, Answer Quality & Confirmed Defects Register (`DEF-01`–`DEF-15`)

*(Preserves exact Defect IDs from initial audit; adds verified SRS context)*:

- **DEF-01 (Issue A — P0):** `evidence_evaluator.py:40-43,123-140` — `"3–6 Months Internship"` collapses to `6` and conflicts on `>=1` shared word with `"3 Months of UptoSkills Pro"`.
- **DEF-02 (Issue B — P0):** `platform_kb.py:220-238` — Zero `section_type` weighting lets `45.8%` boilerplate chunks crowd out `observations` (`4/5` `Q3` Student Dashboard hits are `::verification`; `Q2` Jobflow Apply at rank #9).
- **DEF-03 (Issue C — P1):** `understanding.py:57-76`, `classifier.py:841-843` — Verified empirically (`task-3769`): `"How can I check my attendance?"` routes cleanly (`conf=0.8688`), while bare noun queries (`"My attendance."`, `"UpToSkills attendance."`) score `intent="unknown"` and trigger unnecessary clarification; `INTERNOPS-ATTENDANCE-001` is also `route_only` (`::notes::0` & `::verification::0` outrank `::observations::0`).
- **DEF-04 (Issue D — P1):** `validator.py:21,113-156` — `_INLINE_BRACKET_CITE_RE` fails on grouped `[C1, C2]` (losing valid citations or leaving fabricated `[C1, C99]` unstripped); `"C"` in `cited_ids` triggers false `CITATION_REJECTED`.
- **DEF-05 (Issue E — P0):** `generator.py:320-367` — `generation_failed` discards `context_bundle.citation_map` (`citations=[]`, `source_metadata=[]`) while claiming preserved references, and leaks verbose raw Gemini JSON error text.
- **DEF-06 (Issue F — P1):** Z.AI `17.9s–24.8s` + `429` (`code: 1302`), Gemini `20`/day Free Tier quota exhausted + `503`, and `extract_json_payload` lacks required key check (`"answer"` missing -> raw JSON printed as answer; `"evaluations"` missing -> silent skip).
- **DEF-07 (Issue G — P1):** `429` classified `retryable=True` (`max_retries=2` -> 3 calls = `50.87s` Slot 1 + `28.93s` Slot 2 = `79.80s` cascade; `>180s` worst-case without SLA deadline); `GoogleGeminiAdapter` misses `max_retries=0`; evaluator & generator don't share router health (`orchestrator.py:47,49`).
- **DEF-08 (Issue H — P2):** `validator.py:182-235` — Limitations repeated 3–5x across `ValidatedCitation`, `source_metadata`, `f"{source_id}: ..."`, LLM echoes, & boilerplate banners, forcing `answered_with_limitations`.
- **DEF-09 (P1 — Security/Ingestion):** `streamlit_app.py` import-time DB execution & unauth operations; `delete`/`reprocess` lack auth; `hybrid.py` skips `require_session=True`.
- **DEF-10 (P2 — Hygiene):** `24` legacy orphaned Chroma vectors in `uptoskills_rag` + stray root file `"istentClient..."`.
- **DEF-11 (P2 — Ingestion):** Corrupt `.docx` (`extract_docx`) & failed Whisper audio (`pipeline.py:768-784`) persist as `"success"` with empty text.
- **DEF-12 (P2 — Ingestion Config):** `RAG_ENABLE_MULTIMODAL=false` default; `_ExtractableExtensions.__eq__` override; `configure_tesseract` mutates cmd before verify.
- **DEF-13 (P2 — LLM Registry):** `httpx` `JSONDecodeError` & empty `resp.choices` misclassify as `LLMTransientError` instead of `LLMMalformedResponseError`.
- **DEF-14 (P2 — Eval/Test):** `phase10_eval.py:252` collapses `citation_validity` into `citation_precision` over a `6`-record mock run; `test_extraction.py:151` string mismatch on missing `faster_whisper`.
- **DEF-15 (P2 — Performance):** Cold CPU load of `all-MiniLM-L6-v2` adds `~13.2s` to first query.

---

## 9. Testing Coverage & Mocked vs Real Gap Assessment

- **Collected Suite (`413` tests):** `406` in `backend/tests/` (matching prior Phase 1–10 pass report) + `7` in `prototype/assistant_qa/tests/` (`7/7` executed & passed).
- **High-Fidelity Real Verification (`Phases 1–8`):** Real `all-MiniLM-L6-v2`, ChromaDB, SQLite, PyMuPDF/python-docx, Tesseract OCR (`E:/RAG/tesseract.exe`), FFmpeg+Whisper on WAV, and 68-record query routing (`110` tests).
- **Mock Illusion (`Phases 9–11 & 14`):** `test_llm_fallback_router.py` (9 tests), `test_phase9_evidence_and_context.py` LLM tests, `test_phase10_answer_generation.py` (9 tests), and default `phase10_eval.py` use **mocked LLM outputs (`MockLLMProviderAdapter`) and small KB subsets (`2–10` records)**—proving code/guardrail mechanics cleanly while hiding Issues A–H until real manual CLI/Streamlit QA ran. Video+real Whisper and non-WAV audio remain unverified live.

---

## 10. Risk Assessment & Missing / Unverified Summary

- **Unverified Requirements (`3` Cat A):** `REQ-P09-04` (LLM evidence eval mode), `REQ-P10-02` (`GoogleGeminiAdapter` `max_retries=0`, `Anthropic`/`Groq` adapters), `REQ-P14-03` (live unmocked E2E accuracy, API security, UI tests, HR UAT).
- **Blocked Requirements (`3` Cat A):** `REQ-D-05` & `REQ-P08-06` (MongoDB/JWT auth middleware), `REQ-P10-04` (Gemini `20`/day Free-Tier quota exhausted).
- **Top Risk:** Proceeding into Phase 12/13 API & React UI development while Phases 8–11 return false conflicts (`DEF-01`), boilerplate-heavy answers (`DEF-02`), 80s outages (`DEF-07`), and missing references (`DEF-05`) — **or** implementing MongoDB/Node/FastAPI endpoints before resolving `D-01`–`D-10` and `Q#1–Q#4`.

---

## 11. Updated Remediation & Implementation Roadmap *(Stage 2+ — Awaiting Approval)*

1. **Gate 0 — Governance Confirmation (Project Lead):**
   - Review & approve `REQUIREMENTS_TRACEABILITY_MATRIX.md`.
   - Resolve SRS Open Decisions `D-01`–`D-10` & Architectural Questions `#1–#4`: formally ratify Python backend + ChromaDB + SQLite vs MongoDB ownership (`D-04`, `D-05`), confirm expanded KB scope (`Student App` + `InternOps`) + `FR-08` pre-onboarding content expectations (`D-01`, `D-02`), confirm two-model `Z.AI GLM-4.5-Flash + Gemini 3.8 Flash` (`D-03`) & billing/quota tier, and decide `FR-13..17` HR escalation & meeting workflows (`D-06`, `D-07`).

2. **Stage 2A — `P0` Correctness & Reliability Fixes (Existing Phases 8–12 Core):**
   - **(`P0` — `DEF-01`)** Fix `evidence_evaluator.py` interval range parsing & local-subject scoping.
   - **(`P0` — `DEF-02`)** Fix `platform_kb.py` `section_type` weighting (`observations`/`overview` above `verification`/`notes`) & diversity.
   - **(`P0` — `DEF-05`)** Preserve retrieved `citation_map` references safely on `generation_failed` & truncate/sanitize raw provider JSON errors.

3. **Stage 2B — `P1` Query, Validator, Router & KB Quality Fixes (Phases 6–12 & 14):**
   - **(`P1` — `DEF-03`)** Fix `understanding.py` noun-phrase domain+module resolution (`"My attendance."`) and capture authenticated UI screenshots for `20` `route_only` pages (plus `FR-08` pre-onboarding checklist).
   - **(`P1` — `DEF-04, DEF-08`)** Support `[C1, C2]` grouped citations cleanly, enforce `"answer"`/`"evaluations"` JSON schema checks, and deduplicate limitations across `ValidatedCitation` and answer payload.
   - **(`P1` — `DEF-06, DEF-07, DEF-13, REQ-P10-04`)** Fast-failover on Slot-1 `429`, share `FallbackLLMRouter` state across evaluator & generator, set `GoogleGeminiAdapter` `max_retries=0`, fix `httpx` JSONDecodeError classification, add global request SLA timeout, and fund/upgrade Gemini API quota.
   - **(`P1` — `DEF-09, DEF-14`)** Fix `phase10_eval.py:252`, add a live multi-query benchmark across all 68 KB records, enforce `require_session=True` / `auth_context` on `delete`/`reprocess`, and isolate `streamlit_app.py` import side effects.

4. **Stage 2C — `P2` Ingestion & Runtime Hygiene:**
   - Guard corrupt DOCX / failed Whisper status cleanly (`DEF-11`), review `RAG_ENABLE_MULTIMODAL` default & `_ExtractableExtensions` (`DEF-12`), clean disk orphan vectors (`DEF-10`), add startup embedding pre-warm (`DEF-15`), and add real non-WAV audio & video+Whisper tests.

5. **Stage 3 — Phase 12–13 Missing Feature Delivery *(After Gate 0 Decisions)*:**
   - Implement MongoDB repositories + JWT/Session `AuthProvider` (`REQ-P08-06`, `REQ-P13-04`), multi-turn conversation history (`FR-18`), HR escalation (`FR-13..15`), meeting request (`FR-16..17`), feedback (`FR-19`), FastAPI/Node REST endpoints (`REQ-P13-02`), API rate limits/output guardrails (`REQ-P12-05`), and React frontend UI (`REQ-P13-03`).

6. **Stage 4 — Phase 14–15 Full E2E QA & Production Deployment:**
   - Execute full-stack API, security, performance SLA, and HR/intern UAT testing, retire temporary `backend/streamlit_app.py` & `prototype/`, configure HTTPS/CSP/logging/monitoring/backups, and finalize deployment handover (`REQ-P15-01..04`).
