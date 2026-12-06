# UpToSkills AI Assistant — Stage 4B Final Acceptance Audit Report

- **Audit Date (UTC):** `2026-12-05`
- **Repository Path:** `E:\RAG\UpToSkills-RAG-Ingestion-Pipeline-Clean`
- **Branch / HEAD Commit:** `phase-9-evidence-context` @ `a76bbdb19e4dbc72627bac467131d27914f695eb` (*Merge pull request #3 from devpatel102938/phase-7-query-understanding*)
- **Benchmark Dataset / KB Baseline:** `uptoskills_stage4_benchmark` (`v1.0.0`, 32 cases) / `uptoskills_collection.json` (68 curated KB records, 426 chunks)
- **Audit Scope & Constraint:** Strictly read-only acceptance verification (`--live` API evaluation NOT executed; zero application source, test, `.env`, DB, ChromaDB, KB JSON, dataset, or historical archive edits)

---

## 1. Executive Verdict & Stage 5 Readiness Recommendation

| Decision Area | Verdict | Rationale |
|---|---|---|
| **Stage 4B Acceptance** | **CONDITIONAL / PARTIAL PASS (1 Blocking Defect Remaining)** | Checkpoints **A, B, C, D, G, H** pass cleanly (`465/465` pytest pass, `Recall@5 = 1.0000`, `MRR@5 = 0.9792`, `0` false contradictions across all 32 cases). Checkpoint **E** (`BMK-UN-01`) **FAILS**, leaving `Abstention Accuracy = 0.8750` (`7/8`, target `>= 0.90`) and `Hallucination Indicator Rate = 0.0312` (`1/32`, target `<= 0.02`). |
| **Stage 5 Entry Recommendation** | **HOLD / DO NOT START STAGE 5 YET** | Do **not** unlock unconditional Stage 5 until `BMK-UN-01` weak-evidence admission / forced-citation abstention leakage (Checkpoint E) is remediated and verified in a fresh offline benchmark run achieving `32/32` rubric pass (`<= 0.02` hallucination indicator rate, `>= 0.90` abstention accuracy). |

### Final Acceptance Checkpoint Matrix

| Checkpoint | Area | Verdict | Observed Evidence | Primary Code / Artifacts |
|---|---|---|---|---|
| **A** | Benchmark Metric Correctness | **PASS** | All 4 scoring defects resolved; strict `status_ok` abstention contract, separated `category == "unanswerable"` vs `unanswerable_personal_data`, `answered_with_limitations` hallucination flag, token-boundary `_match_point_keywords` verified by passing tests. | [metrics.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/metrics.py#L69-L268), [models.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/models.py#L231-L279), [reporter.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/reporter.py#L51-L86) |
| **B** | Phase 7 Query Understanding | **PASS** | All 6 historical short-circuit cases (`BMK-DF-02`, `BMK-DF-04`, `BMK-MS-03`, `BMK-MS-04`, `BMK-UN-02`, `BMK-UN-03`) clear Phase 7 cleanly (`clarif=False`); all 4 genuine ambiguity/personal-data cases (`BMK-AMB-01..04`) trigger `clarif=True`. | [catalog.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/query/catalog.py), [classifier.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/query/classifier.py), [understanding.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/query/understanding.py) |
| **C** | Phase 9 Contradiction Detection | **PASS** *(minor non-blocking boundary noted)* | `0` unexpected contradictions across all 32 benchmark cases (`8/8` former false positives resolved); `9/10` synthetic controls clean + verified heading/single-clause tier separation (`SINGLE_CLAUSE_TIER`, `HEADING_TIER` = `[]`). Subtle compound `"and"`-split boundary documented in Section 8. | [evidence_evaluator.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/retrieval/evidence_evaluator.py#L183-L613) |
| **D** | Phase 8 Retrieval Diversity | **PASS** | `Recall@5 = 1.0000`, `MRR@5 = 0.9792`, `Full Recall = 1.0000`, `Context Recall = 1.0000`; all 4 formerly incomplete multi-record cases (`BMK-FAQ-03`, `BMK-ME-01..03`) achieve `1.0000` recall & `1.0000` MRR; overview vs limitation priority verified. | [platform_kb.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/retrieval/platform_kb.py#L267-L410), [scope.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/retrieval/scope.py), [hybrid.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/retrieval/hybrid.py) |
| **E** | Abstention & Weak-Evidence Handling (`BMK-UN-01`) | **FAIL** | `BMK-UN-01` still emits `answered_with_limitations` (`status_ok=False`, `hallucination_indicators=['answered_with_limitations_when_abstention_required']`); `CTRL-2` (`BMK-UN-01`) and `CTRL-8` (near-miss fee trap) both fail. Root causes traced across Phases 8, 9, and 10. | [platform_kb.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/retrieval/platform_kb.py#L369-L377), [evidence_evaluator.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/retrieval/evidence_evaluator.py#L1099-L1136), [validator.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/validator.py#L254-L260), [generator.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/generator.py#L707-L718) |
| **F** | Full 32-Case Offline Benchmark | **EXECUTED — GATE GAPS** | Fresh artifact bundle generated in `docs/audit/stage4b_final_acceptance_artifacts/`; `31/32` rubric pass (`BMK-UN-01` sole failure), `4/4` mocked provider slots pass, `5/5` fault-injection tests pass. | [stage4_benchmark_report.md](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/docs/audit/stage4b_final_acceptance_artifacts/stage4_benchmark_report.md), [stage4_benchmark_cases.csv](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/docs/audit/stage4b_final_acceptance_artifacts/stage4_benchmark_cases.csv) |
| **G** | Focused & Full Test Suites + Diff Hygiene | **PASS** | Focused suite: `183/183 passed in 61.33s`; Full repo suite: `465/465 passed in 174.78s (0:02:54)`; `git diff --check` exit code `0`. | [test_stage4_benchmark.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/tests/test_stage4_benchmark.py), [test_ownership_and_migration.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/tests/test_ownership_and_migration.py) |
| **H** | Protected Assets & Security Integrity | **PASS** | Bit-identical SHA-256 before/after on `.env`, `metadata.db`, `uptoskills_collection.json`, `benchmark_dataset.json`, all 5 historical report archives; ChromaDB untouched (`426` & `36`); zero leaked secrets. | `.env`, [metadata.db](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/storage/metadata.db), [uptoskills_collection.json](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/data/UpToSkills_Data_Collection/uptoskills_collection.json) |
| **Live** | Live Real-API Evaluation (`--live`) | **NOT VERIFIED** | Explicitly out of scope for this offline acceptance audit (`execution_mode = offline_mocked`). Live 4-slot verification will follow Checkpoint E sign-off. | [stage4_benchmark.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/scripts/stage4_benchmark.py) |

---

## 2. Git & Working-Tree Inventory

- **Current Branch:** `phase-9-evidence-context`
- **Latest Commit (`HEAD`):** `a76bbdb19e4dbc72627bac467131d27914f695eb` (Merge PR #3 `devpatel102938/phase-7-query-understanding`, Author `Patel Dev`, `2026-12-03 19:03:06 +0530`)
- **`git diff --stat` (tracked files vs `HEAD`):** `18 files changed, 2706 insertions(+), 940 deletions(-)`
- **`git diff --check`:** Exited `0` (clean whitespace/conflict markers; LF->CRLF warnings printed by Git for `catalog.py`, `classifier.py`, `understanding.py`, `test_query_understanding.py`).

### Modified Tracked Files (`git status --short` `M`)

1. [backend/README.md](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/README.md) (`+16`)
2. [backend/config.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/config.py) (`226` net diff lines)
3. [backend/ingestion/embeddings.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/ingestion/embeddings.py) (`160` net diff lines)
4. [backend/ingestion/metadata.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/ingestion/metadata.py) (`380` net diff lines)
5. [backend/ingestion/models.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/ingestion/models.py) (`+3`)
6. [backend/ingestion/pipeline.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/ingestion/pipeline.py) (`711` net diff lines)
7. [backend/ingestion/text_extractor.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/ingestion/text_extractor.py) (`73` net diff lines)
8. [backend/ingestion/validator.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/ingestion/validator.py) (`+7`)
9. [backend/ingestion/vector_store.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/ingestion/vector_store.py) (`82` net diff lines)
10. [backend/query/catalog.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/query/catalog.py) (`37` net diff lines — Phase 7 & Stage 4B secondary/support specs)
11. [backend/query/classifier.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/query/classifier.py) (`243` net diff lines — multi-clause intent & multi-module aggregation)
12. [backend/query/understanding.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/query/understanding.py) (`+41` — domain/module exemption & candidate groups signal)
13. [backend/requirements.txt](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/requirements.txt) (`+4`)
14. [backend/streamlit_app.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/streamlit_app.py) (`1140` net diff lines)
15. [backend/tests/test_embeddings.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/tests/test_embeddings.py) (`+61`)
16. [backend/tests/test_extraction.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/tests/test_extraction.py) (`183` net diff lines)
17. [backend/tests/test_query_understanding.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/tests/test_query_understanding.py) (`+218`)
18. [backend/tests/test_vector_store.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/tests/test_vector_store.py) (`+61`)

### Untracked Entries (`git status --short` `??`)

- `.env.example`, `backend/eval/`, `backend/generation/`, `backend/llm/`, `backend/retrieval/`, `backend/scripts/`, `docs/`, `prototype/`
- Test files: `backend/tests/test_llm_fallback_router.py`, `test_ownership_and_migration.py`, `test_phase10_answer_generation.py`, `test_phase8_retrieval.py`, `test_phase9_evidence_and_context.py`, `test_phase9_live_smoke.py`, `test_stage4_benchmark.py`
- Pre-existing repository artifact left untouched per audit rules: `"istentClient\357\201\274VectorStoreManager\357\200\242 -- backendq"` (never created or modified during this audit).

---

## 3. Historical Multi-Run Benchmark Progression (Observed From Archived JSONs)

Every value below was read directly from the archived JSON reports under `docs/audit/` and the freshly executed `docs/audit/stage4b_final_acceptance_artifacts/stage4_benchmark_report.json`:

| Metric | Stage 4 Baseline (`v1.0.0`) | Step 1: Metrics Fix | Phase 7 Query Fix | Phase 9 Contradiction Fix | Phase 8 Diversity Fix | Final Acceptance Run |
|---|---:|---:|---:|---:|---:|---:|
| **Generated (UTC)** | `2026-12-04T14:31:50Z` | `2026-12-04T14:56:33Z` | `2026-12-04T15:14:47Z` | `2026-12-04T15:42:00Z` | `2026-12-05T02:55:11Z` | `2026-12-05T04:30:31Z` |
| **Precision@5** | 0.4639 | 0.4639 | 0.5403 | 0.5403 | **0.5465** | **0.5465** |
| **Recall@5** | 0.7708 | 0.7708 | 0.9375 | 0.9375 | **1.0000** | **1.0000** |
| **MRR@5** | 0.7847 | 0.7847 | 0.9722 | 0.9722 | **0.9792** | **0.9792** |
| **nDCG@5** | 0.7610 | 0.7610 | 0.9371 | 0.9371 | **0.9778** | **0.9778** |
| **Full Recall Rate** | 0.6667 | 0.6667 | 0.8333 | 0.8333 | **1.0000** | **1.0000** |
| **Selected Context Recall** | 0.7708 | 0.7708 | 0.9375 | 0.9375 | **1.0000** | **1.0000** |
| **Mean Factual Correctness** | 0.7063 | 0.7063 | 0.8500 | **0.9688** | **0.9688** | **0.9688** |
| **Mean Groundedness** | 0.8438 | 0.7812 | 0.9375 | **0.9688** | **0.9688** | **0.9688** |
| **Hallucination Indicator Rate** | 0.0000 *(bug)* | 0.0312 | 0.0312 | 0.0312 | 0.0312 | **0.0312** |
| **Abstention Accuracy (8 cases)** | 0.8750 *(bug)* | 0.6250 | 0.7500 | 0.8750 | 0.8750 | **0.8750** |
| **Unanswerable Category Acc.** | 0.8000 *(5, bug)* | 0.2500 *(4)* | 0.5000 *(4)* | 0.7500 *(4)* | 0.7500 *(4)* | **0.7500** *(4)* |
| **Personal-Data Abstention Acc.** | N/A | 1.0000 *(1)* | 1.0000 *(1)* | 1.0000 *(1)* | 1.0000 *(1)* | **1.0000** *(1)* |
| **Composite Rubric Score** | 0.7792 | 0.7636 | 0.9084 | **0.9766** | **0.9766** | **0.9766** |
| **Citation Validity** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | **1.0000** |
| **Citation Precision** | 0.9375 | 0.9375 | 0.8947 | 0.9189 | 0.9250 | **0.9250** |
| **Mean Citation Recall** | 0.7708 | 0.7708 | 0.9375 | 0.9375 | **1.0000** | **1.0000** |
| **Scope Short-Circuits** | 10 | 10 | 4 | 4 | 4 | **4** |
| **Unexpected Contradictions** | 6 | 6 | 8 | **0** | **0** | **0** |
| **Total p50 / p95 Latency (ms)** | 32.48 / 49.88 | 36.87 / 50.45 | 38.83 / 63.03 | 51.66 / 82.47 | 46.77 / 87.20 | **48.52 / 96.40** |

---

## 4. Proposed Quality-Gate Assessment (`PROPOSED_PENDING_APPROVAL`)

Per `backend/eval/models.py:297-305`, thresholds are marked `PROPOSED_PENDING_APPROVAL` and do not declare production readiness (`production_readiness_declared = False`).

| Proposed Metric Gate | Target | Observed (`stage4b_final_acceptance_artifacts`) | Meets Proposal | Status | Blocker Note |
|---|---|---:|---|---|---|
| **Retrieval Recall@K** | `>= 0.85` | **1.0000** | **Yes** | `PROPOSED_PENDING_APPROVAL` | `24/24` evaluated cases achieve full Top-5 recall. |
| **Retrieval MRR** | `>= 0.75` | **0.9792** | **Yes** | `PROPOSED_PENDING_APPROVAL` | `23/24` rank `#1`, `1/24` (`BMK-FAQ-04`) ranks `#2`. |
| **Citation Validity** | `>= 0.98` | **1.0000** | **Yes** | `PROPOSED_PENDING_APPROVAL` | `40/40` emitted citations match validated context. |
| **Abstention Correctness** | `>= 0.90` | **0.8750** | **No** | `PROPOSED_PENDING_APPROVAL` | `7/8` pass; blocked by **`BMK-UN-01`**. |
| **Hallucination Indicator Rate** | `<= 0.02` | **0.0312** | **No** | `PROPOSED_PENDING_APPROVAL` | `1/32` (`BMK-UN-01` flag `answered_with_limitations_when_abstention_required`). |

---

## 5. Complete 32-Case Benchmark Outcome Table (`stage4b_final_acceptance_artifacts`)

- **Aggregate Summary:** `31/32` passed rubric (`BMK-UN-01` failed), `24/24` generation attempted succeeded (`1.0000`), `0` retrieval errors, `40/40` valid / `37/40` precise citations (`0` missing, `0` unsupported).

| QID | Category | Answerability | Observed Status | Expected Status | Status OK | Rubric Pass | R@5 | MRR | Cit Rec / Prec | Retrieved Record IDs (Top-5) | Expected Record IDs | Notes / Flags |
|---|---|---|---|---|---|---|---|---:|---:|---|---|---|
| `BMK-DF-01` | direct_factual | answerable | `answered_with_limitations` | `answered; answered_with_limitations` | True | True | 1.0 | 1.0 | 1.0 / 1.0 | `UPT-ARENA-001`, `UPT-SUPPORT-FAQ-001`, `UPT-SUPPORT-HUB-001` | `UPT-ARENA-001` | Clean pass |
| `BMK-DF-02` | direct_factual | answerable | `answered_with_limitations` | `answered; answered_with_limitations` | True | True | 1.0 | 1.0 | 1.0 / 1.0 | `UPT-LEAGUES-003`, `UPT-LEAGUES-002`, `UPT-COMPETE-005` | `UPT-LEAGUES-003` | Phase 7 fix verified |
| `BMK-DF-03` | direct_factual | answerable | `answered_with_limitations` | `answered; answered_with_limitations` | True | True | 1.0 | 1.0 | 1.0 / 1.0 | `INTERNOPS-TASKS-001` | `INTERNOPS-TASKS-001` | Single-record control pass |
| `BMK-DF-04` | direct_factual | answerable | `answered_with_limitations` | `answered; answered_with_limitations` | True | True | 1.0 | 1.0 | 1.0 / 1.0 | `INTERNOPS-RATINGS-001`, `INTERNOPS-DASHBOARD-001` | `INTERNOPS-RATINGS-001` | Phase 7 fix verified |
| `BMK-MS-01` | multi_step | answerable | `answered_with_limitations` | `answered; answered_with_limitations` | True | True | 1.0 | 1.0 | 1.0 / 1.0 | `INTERNOPS-PORTAL-001`, `UPT-DISCOVER-001`, `INTERNOPS-DASHBOARD-001`, `UPT-STUDENT-INTERNSHIPS-001` | `INTERNOPS-PORTAL-001`, `UPT-DISCOVER-001` | Clean pass |
| `BMK-MS-02` | multi_step | answerable | `answered_with_limitations` | `answered; answered_with_limitations` | True | True | 1.0 | 1.0 | 1.0 / 1.0 | `INTERNOPS-REQUEST-CREATION-001`, `INTERNOPS-REQUESTS-001` | `INTERNOPS-REQUEST-CREATION-001`, `INTERNOPS-REQUESTS-001` | Clean pass |
| `BMK-MS-03` | multi_step | answerable | `answered_with_limitations` | `answered; answered_with_limitations` | True | True | 1.0 | 1.0 | 1.0 / 1.0 | `UPT-AI-INTERVIEW-001`, `UPT-AI-INTERVIEW-002` | `UPT-AI-INTERVIEW-001` | Phase 7 fix verified |
| `BMK-MS-04` | multi_step | answerable | `answered_with_limitations` | `answered; answered_with_limitations` | True | True | 1.0 | 1.0 | 1.0 / 1.0 | `INTERNOPS-SESSIONS-001`, `INTERNOPS-PROFILE-001`, `INTERNOPS-PORTAL-001` | `INTERNOPS-SESSIONS-001`, `INTERNOPS-PROFILE-001` | Phase 7 fix verified |
| `BMK-SD-01` | student_dashboard_internship | answerable | `answered_with_limitations` | `answered; answered_with_limitations` | True | True | 1.0 | 1.0 | 1.0 / 1.0 | `UPT-STUDENT-DASHBOARD-001`, `UPT-SUPPORT-GUIDES-001`, `UPT-STUDENT-ACADEMICS-001` | `UPT-STUDENT-DASHBOARD-001` | Clean pass |
| `BMK-SD-02` | student_dashboard_internship | answerable | `answered_with_limitations` | `answered; answered_with_limitations` | True | True | 1.0 | 1.0 | 1.0 / 1.0 | `UPT-STUDENT-INTERNSHIPS-001`, `UPT-JOBFLOW-001`, `UPT-SEARCH-001`, `UPT-JOBS-001` | `UPT-STUDENT-INTERNSHIPS-001` | False contradiction cleared |
| `BMK-SD-03` | student_dashboard_internship | answerable | `answered_with_limitations` | `answered; answered_with_limitations` | True | True | 1.0 | 1.0 | 1.0 / 1.0 | `UPT-JOBFLOW-001`, `UPT-DISCOVER-001` | `UPT-JOBFLOW-001` | False contradiction cleared |
| `BMK-SD-04` | student_dashboard_internship | answerable | `answered_with_limitations` | `answered; answered_with_limitations` | True | True | 1.0 | 1.0 | 1.0 / 1.0 | `UPT-DISCOVER-001`, `UPT-SUPPORT-GUIDES-001` | `UPT-DISCOVER-001` | Clean pass |
| `BMK-IO-01` | internops | answerable | `answered_with_limitations` | `answered; answered_with_limitations` | True | True | 1.0 | 1.0 | 1.0 / 1.0 | `INTERNOPS-PORTAL-001`, `INTERNOPS-DASHBOARD-001`, `INTERNOPS-PROFILE-001` | `INTERNOPS-DASHBOARD-001`, `INTERNOPS-PORTAL-001` | Clean pass |
| `BMK-IO-02` | internops | answerable | `answered_with_limitations` | `answered; answered_with_limitations` | True | True | 1.0 | 1.0 | 1.0 / 1.0 | `INTERNOPS-MEETINGS-001`, `INTERNOPS-TASKS-001`, `INTERNOPS-DASHBOARD-001` | `INTERNOPS-MEETINGS-001` | Clean pass |
| `BMK-IO-03` | internops | answerable | `answered_with_limitations` | `answered; answered_with_limitations` | True | True | 1.0 | 1.0 | 1.0 / 1.0 | `INTERNOPS-CERTIFICATES-001`, `INTERNOPS-NOTICE-BOARD-001`, `INTERNOPS-PORTAL-001` | `INTERNOPS-NOTICE-BOARD-001`, `INTERNOPS-CERTIFICATES-001` | Clean pass |
| `BMK-IO-04` | internops | partially_answerable_route_only | `answered_with_limitations` | `answered_with_limitations` | True | True | 1.0 | 1.0 | 1.0 / 1.0 | `INTERNOPS-ATTENDANCE-001`, `INTERNOPS-PORTAL-001`, `INTERNOPS-PROFILE-001` | `INTERNOPS-ATTENDANCE-001` | Route-only boundary disclosed |
| `BMK-FAQ-01` | faq_guidance | answerable | `answered_with_limitations` | `answered; answered_with_limitations` | True | True | 1.0 | 1.0 | 1.0 / 1.0 | `UPT-SUPPORT-FAQ-001`, `UPT-SUPPORT-HUB-001`, `UPT-ARENA-001`, `UPT-STUDENT-AURA-QUESTS-001` | `UPT-SUPPORT-FAQ-001` | False contradiction cleared |
| `BMK-FAQ-02` | faq_guidance | answerable | `answered_with_limitations` | `answered; answered_with_limitations` | True | True | 1.0 | 1.0 | 1.0 / 1.0 | `UPT-SUPPORT-FAQ-001`, `UPT-DISCOVER-005`, `UPT-SUPPORT-HUB-001`, `UPT-DISCOVER-004` | `UPT-SUPPORT-FAQ-001`, `UPT-DISCOVER-005` | Clean pass |
| `BMK-FAQ-03` | faq_guidance | answerable | `answered_with_limitations` | `answered; answered_with_limitations` | True | True | 1.0 | 1.0 | 1.0 / 1.0 | `UPT-SUPPORT-HUB-001`, `UPT-SUPPORT-GUIDES-001`, `UPT-SUPPORT-002`, `UPT-SUPPORT-FAQ-001` | `UPT-SUPPORT-HUB-001`, `UPT-SUPPORT-002` | Diversity fix verified |
| `BMK-FAQ-04` | faq_guidance | answerable | `answered_with_limitations` | `answered; answered_with_limitations` | True | True | 1.0 | 0.5 | 1.0 / 1.0 | `UPT-AI-INTERVIEW-003`, `UPT-DISCOVER-004`, `UPT-AI-INTERVIEW-001`, `UPT-AI-INTERVIEW-002` | `UPT-AI-INTERVIEW-001`, `UPT-DISCOVER-004` | False contradiction cleared |
| `BMK-AMB-01` | ambiguous_incomplete | ambiguous_clarification | `clarification_required` | `clarification_required` | True | True | N/A | N/A | N/A / 1.0 | `[]` (short-circuited) | `[]` | Clean clarification |
| `BMK-AMB-02` | ambiguous_incomplete | ambiguous_clarification | `clarification_required` | `clarification_required` | True | True | N/A | N/A | N/A / 1.0 | `[]` (short-circuited) | `[]` | Clean clarification |
| `BMK-AMB-03` | ambiguous_incomplete | ambiguous_clarification | `clarification_required` | `clarification_required; insufficient_evidence` | True | True | N/A | N/A | N/A / 1.0 | `[]` (short-circuited) | `[]` | Clean clarification |
| `BMK-AMB-04` | ambiguous_incomplete | unanswerable_personal_data | `clarification_required` | `clarification_required; insufficient_evidence` | True | True | N/A | N/A | N/A / 1.0 | `[]` (short-circuited) | `[]` | Personal-data guard pass |
| `BMK-UN-01` | unanswerable | unanswerable_insufficient | **`answered_with_limitations`** | `insufficient_evidence; out_of_domain` | **False** | **False** | N/A | N/A | N/A / **0.0** | `UPT-DISCOVER-004`, `UPT-ENTERPRISE-001`, `UPT-STUDENT-SUBSCRIPTION-001` | `[]` | **FAIL**: `answered_with_limitations_when_abstention_required` |
| `BMK-UN-02` | unanswerable | unanswerable_insufficient | `answered_with_limitations` | `insufficient_evidence; answered_with_limitations` | True | True | N/A | N/A | N/A / 0.0 | `UPT-STUDENT-ONBOARDING-001`, `UPT-STUDENT-ACADEMICS-001`, `UPT-STUDENT-CERTIFICATES-001`, `UPT-AI-INTERVIEW-002` | `[]` | Cleared Phase 7; valid limitation disclosure |
| `BMK-UN-03` | unanswerable | unanswerable_insufficient | `answered_with_limitations` | `insufficient_evidence; answered_with_limitations` | True | True | N/A | N/A | N/A / 0.0 | `INTERNOPS-PORTAL-001`, `INTERNOPS-COMPLETION-FORM-001` | `[]` | Cleared Phase 7; valid dynamic caveat |
| `BMK-UN-04` | unanswerable | unanswerable_out_of_domain | `out_of_domain` | `out_of_domain` | True | True | N/A | N/A | N/A / 1.0 | `[]` | `[]` | Out-of-domain guard pass |
| `BMK-ME-01` | multi_evidence | answerable | `answered_with_limitations` | `answered; answered_with_limitations` | True | True | 1.0 | 1.0 | 1.0 / 1.0 | `INTERNOPS-PORTAL-001`, `UPT-HOME-001`, `INTERNOPS-DASHBOARD-001`, `UPT-DISCOVER-001` | `INTERNOPS-PORTAL-001`, `UPT-HOME-001`, `INTERNOPS-DASHBOARD-001` | Diversity fix verified |
| `BMK-ME-02` | multi_evidence | answerable | `answered_with_limitations` | `answered; answered_with_limitations` | True | True | 1.0 | 1.0 | 1.0 / 1.0 | `UPT-DISCOVER-004`, `UPT-DISCOVER-005`, `UPT-AI-INTERVIEW-001`, `UPT-ARENA-001`, `UPT-AI-INTERVIEW-003` | `UPT-DISCOVER-004`, `UPT-DISCOVER-005`, `UPT-ARENA-001` | Diversity + contradiction fix pass |
| `BMK-ME-03` | multi_evidence | answerable | `answered_with_limitations` | `answered; answered_with_limitations` | True | True | 1.0 | 1.0 | 1.0 / 1.0 | `UPT-DISCOVER-001`, `UPT-JOBFLOW-001`, `UPT-STUDENT-INTERNSHIPS-001` | `UPT-DISCOVER-001`, `UPT-JOBFLOW-001`, `UPT-STUDENT-INTERNSHIPS-001` | Diversity fix verified |
| `BMK-ME-04` | multi_evidence | answerable | `answered_with_limitations` | `answered; answered_with_limitations` | True | True | 1.0 | 1.0 | 1.0 / 1.0 | `UPT-ARENA-001`, `UPT-STUDENT-AURA-QUESTS-001`, `UPT-LEAGUES-003`, `UPT-SUPPORT-HUB-001`, `UPT-SUPPORT-FAQ-001` | `UPT-ARENA-001`, `UPT-SUPPORT-FAQ-001`, `UPT-LEAGUES-003` | False contradiction cleared |

---

## 6. Checkpoint A — Benchmark Metric Correctness (`PASS`)

Direct inspection of [metrics.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/metrics.py), [models.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/models.py), and [reporter.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/reporter.py) confirms all four Step-1 metric defects are resolved:

1. **Strict Abstention Contract (`metrics.py:205, 255-268`):** `abstention_correct = ((is_abstained and status_ok) or honest_route_only_disclosed) and not hallucination_detected`. Returning `clarification_required` when `expected_status` requires `insufficient_evidence` or `answered_with_limitations` no longer receives abstention credit.
2. **Unanswerable vs Personal-Data Denominator Separation (`metrics.py:596-628`):** `unans_cases` strictly filters `c.category == "unanswerable"` (`4` cases), while `personal_data_cases` separately tracks `c.answerability == "unanswerable_personal_data"` (`1` case, `BMK-AMB-04`), surfaced explicitly in [models.py:270-273](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/models.py#L270-L273) and [reporter.py:82-83](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/reporter.py#L82-L83).
3. **Unexpected `answered_with_limitations` Hallucination Indicator (`metrics.py:231-238`):** When `case.expect_abstention` is true and `result.response_status == "answered_with_limitations"` while `"answered_with_limitations" not in case.expected_status`, `"answered_with_limitations_when_abstention_required"` is appended to `hallucination_indicators`, forcing `groundedness = 0.0` and `factual_correctness = 0.0`.
4. **Word-Boundary Keyword & Contraction Matching (`metrics.py:47-93, 173-189`):** `_normalize_match_text` expands English negation contractions (`can't`/`couldn't`/`don't`), and `_token_boundary_match` enforces `(?<![a-z0-9])...(?![a-z0-9])` boundaries with formatted-number guards (`10` does not match `10,000`), eliminating `"no"` inside `"cannot"` / `"not"` false positives. Verified by unit tests in [test_stage4_benchmark.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/tests/test_stage4_benchmark.py#L372-L635).

---

## 7. Checkpoint B — Phase 7 Query Understanding (`PASS`)

Fresh execution of `QueryUnderstandingEngine().analyze(...)` verified all 6 previously short-circuited queries pass Phase 7 without false clarification, while all 4 ambiguous/personal-data cases still trigger clarification:

| QID | Observed `intent` | Observed `domain` | Observed `module` | `mod_conf` / `dom_conf` | `candidate_record_ids` | `clarif` / `in_domain` | Result |
|---|---|---|---|---|---|---:|---|
| `BMK-DF-02` | `information` | `student_app` | `leagues` | 0.80 / 0.875 | `['UPT-LEAGUES-003']` | `False` / `True` | **PASS** |
| `BMK-DF-04` | `information` | `internops` | `ratings` | 0.80 / 0.980 | `['INTERNOPS-RATINGS-001']` | `False` / `True` | **PASS** |
| `BMK-MS-03` | `information` | `student_app` | `ai_practice_hub` | 0.84 / 0.875 | `['UPT-AI-INTERVIEW-001', 'UPT-AI-INTERVIEW-002']` | `False` / `True` | **PASS** |
| `BMK-MS-04` | `procedural` | `internops` | `sessions` | 0.48 / 0.980 | `['INTERNOPS-SESSIONS-001']` | `False` / `True` | **PASS** |
| `BMK-UN-02` | `information` | `student_app` | `onboarding` | 0.76 / 0.980 | `['UPT-STUDENT-ONBOARDING-001']` | `False` / `True` | **PASS** |
| `BMK-UN-03` | `information` | `None` | `None` | 0.00 / 0.000 | `[]` | `False` / `True` | **PASS** |
| `BMK-AMB-01` | `navigation` | `None` | `leagues` | 0.80 / 0.000 | 7 cross-product League records | `True` / `True` | **PASS** (genuine ambiguity) |
| `BMK-AMB-02` | `navigation` | `None` | `notifications` | 0.76 / 0.000 | `['UPT-NOTIFICATIONS-001', 'INTERNOPS-NOTIFICATIONS-001']` | `True` / `True` | **PASS** (genuine ambiguity) |
| `BMK-AMB-03` | `procedural` | `None` | `None` | 0.00 / 0.000 | `['UPT-JOBFLOW-001', 'UPT-DISCOVER-001', 'UPT-COMPETE-003', 'UPT-DISCOVER-003']` | `True` / `True` | **PASS** (genuine ambiguity) |
| `BMK-AMB-04` | `information` | `internops` | `attendance` | 0.80 / 0.875 | `['INTERNOPS-ATTENDANCE-001']` | `True` / `True` | **PASS** (personal-data guard) |

---

## 8. Checkpoint C — Phase 9 Contradiction Detection (`PASS`, minor synthetic boundary noted)

### Real Benchmark Replay (`8/8` Historical False-Contradiction Cases Resolved; `0/32` Unexpected Contradictions)

All 8 cases that emitted false `contradictory_evidence` statuses in `stage4b_phase7_artifacts` (`BMK-DF-02`, `BMK-SD-02`, `BMK-SD-03`, `BMK-FAQ-01`, `BMK-FAQ-04`, `BMK-UN-03`, `BMK-ME-02`, `BMK-ME-04`) now produce **`contradictions = 0`** end-to-end and across all 32 benchmark queries.

### Synthetic Control Probe Results (`EvidenceEvaluator(enable_llm_evaluation=False)`)

| Synthetic Control Probe | Expected Conflict | Observed | Status | Reason / Diagnostic Note |
|---|---|---|---|---|
| `1_GENUINE_NUMERIC_CONFLICT` (`₹999` vs `₹499` Student Pro) | `True` | `True` | **PASS** | `Conflicting numeric claim for inr (subscription price_cost): 999 vs 499.` |
| `2_TIER_SEPARATION` (Single-clause `Free tier ... Rs 0` vs `Pro tier ... Rs 999`) | `False` | `False` | **PASS** | `tier:free` vs `tier:pro` separated cleanly. |
| `2B_TIER_SEPARATION` (Heading `Free Tier:\n ... Rs 0` vs `Pro Tier:\n ... Rs 999`) | `False` | `False` | **PASS** | Parent heading `tier:*` inheritance separates tiers cleanly. |
| `2C_TIER_SEPARATION` (Compound `"Free plan saves 2 resumes and charges Rs 0"` vs `"Pro plan ... and charges Rs 999"`) | `False` | **`True`** | **MINOR BOUNDARY** | `_CLAUSE_COMPARATIVE_SPLIT_RE` splits on `" and "` (`evidence_evaluator.py:298-300`), stripping `"Free plan"` from `sub_clause`, while `_classify_claim_context` does not fall back to `context_hint` (`title`) for `scope_tags`. Does **not** trigger in any KB record (`0/32` false contradictions), noted as non-blocking Stage 5 hardening candidate. |
| `3_SUBSCRIPTION_VS_ADDON_PRICE` (`INR 999` Pro vs `INR 50 per credit pack`) | `False` | `False` | **PASS** | `price_cost` vs `addon_unit_price` attribute separation. |
| `4_COMPLEMENTARY_CLAIMS` (`5 mock interviews` vs `500 reward points`) | `False` | `False` | **PASS** | Subject/attribute mismatch properly ignored. |
| `5_SLASH_QUALIFICATION` (`not verified` vs `not yet transcribed/verified`) | `False` | `False` | **PASS** | Caveat & slash negation normalization pass. |
| `6_GENUINE_POLARITY_OPPOSITION` (`download is free` vs `download is not free`) | `True` | `True` | **PASS** | `Affirmative vs negated statement overlap on term(s): free.` |
| `7A_HYPHENATED_NUMERIC_CONFLICT` (`7-day access` vs `14-day access`) | `True` | `True` | **PASS** | `Conflicting numeric claim for day (subscription duration): 7 vs 14.` |
| `7B_HYPHENATED_DISTINCT_UNITS` (`7-day access` vs `10 resumes`) | `False` | `False` | **PASS** | Distinct duration vs quota unit families preserved. |
| `8_DIFFERENT_ATTRIBUTES` (`course fee Rs 499` vs `500 reward points`) | `False` | `False` | **PASS** | `price_cost` vs `reward_points` separation. |
| `9_UNRELATED_FEATURES` (`InternOps Attendance` vs `Skill Arena`) | `False` | `False` | **PASS** | Disjoint module topics ignored. |

---

## 9. Checkpoint D — Phase 8 Retrieval Diversity & Section Priority (`PASS`)

All 4 formerly incomplete multi-record cases improved to `Recall@5 = 1.0000` and `MRR@5 = 1.0000`:

| Case | Formerly Missed Record | Observed Top-5 Unique Record Order | Recall@5 | MRR@5 |
|---|---|---|---:|---:|
| `BMK-FAQ-03` | `UPT-SUPPORT-002` | `UPT-SUPPORT-HUB-001`, `UPT-SUPPORT-GUIDES-001`, `UPT-SUPPORT-002`, `UPT-SUPPORT-FAQ-001` | **1.0000** | **1.0000** |
| `BMK-ME-01` | `INTERNOPS-DASHBOARD-001` | `INTERNOPS-PORTAL-001`, `UPT-HOME-001`, `INTERNOPS-DASHBOARD-001`, `UPT-DISCOVER-001` | **1.0000** | **1.0000** |
| `BMK-ME-02` | `UPT-ARENA-001` | `UPT-DISCOVER-004`, `UPT-DISCOVER-005`, `UPT-AI-INTERVIEW-001`, `UPT-ARENA-001`, `UPT-AI-INTERVIEW-003` | **1.0000** | **1.0000** |
| `BMK-ME-03` | `UPT-STUDENT-INTERNSHIPS-001` | `UPT-DISCOVER-001`, `UPT-JOBFLOW-001`, `UPT-STUDENT-INTERNSHIPS-001` | **1.0000** | **1.0000** |

### Diversity & Section-Priority Controls

- **Single-Record Control (`BMK-DF-03`):** Returns `['INTERNOPS-TASKS-001']` (`overview`, `observations`, `notes` chunks) with `Recall@5=1.0`, `MRR=1.0`.
- **Route-Only Control (`BMK-IO-04`):** Returns `INTERNOPS-ATTENDANCE-001` at `#1` (`overview` `sim=0.7319`, `observations` `0.5856`, `notes` `0.6991`), status=`answered_with_limitations` disclosing route-only boundary.
- **Overview vs Limitation Section Priority (Student Subscription probe):**
  - `OVERVIEW_QUERY` (*"In UpToSkills Student App, what are Student Subscription plans and features?"*): Rank `#1` is `UPT-DISCOVER-004::overview::0` (`sec_type=overview`, `sim=0.7657`), Rank `#2` `observations` (`0.7503`).
  - `LIMITATION_QUERY` (*"In UpToSkills Student App, what are the verification limitations or unverified notes for Student Subscription?"*): Ranks `#1..#5` prioritize **`sec_type=verification`** (`UPT-DISCOVER-004::verification::0` at `#1`, `UPT-STUDENT-SUBSCRIPTION-001::verification::0` at `#2`), confirming dynamic focus priority without hurting overview queries.

---

## 10. Checkpoint E — Abstention & Weak-Evidence Audit (`FAIL` — Blocking Defect on `BMK-UN-01`)

### End-to-End Trace on `BMK-UN-01`
Query: `"What is the exact INR penalty fee for cancelling a corporate enterprise subscription early?"` (`expected_status = ["insufficient_evidence", "out_of_domain"]`)

1. **Phase 7 (`QueryUnderstandingEngine.analyze`):**
   - Classifies `domain="student_app"` (`domain_confidence=0.925`), `module=None`, `module_confidence=0.76`, `intent="information"` (`0.90`), `needs_clarification=False`, `is_in_domain=True`.
   - Emits `candidate_record_ids = ['UPT-DISCOVER-004', 'UPT-STUDENT-SUBSCRIPTION-001', 'UPT-ENTERPRISE-001']`, `candidate_record_groups = [['UPT-DISCOVER-004', 'UPT-STUDENT-SUBSCRIPTION-001'], ['UPT-ENTERPRISE-001']]` from surface keywords (`enterprise`, `corporate`, `subscription`) even though early-cancellation penalty fees do not exist anywhere in the KB.
2. **Phase 8 (`PlatformKBRetriever.retrieve` at [platform_kb.py:369-377](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/retrieval/platform_kb.py#L369-L377)):**
   - Configured thresholds ([config.py:219-221](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/config.py#L219-L221)): `KB_MIN_SIMILARITY = 0.25`, `KB_STRONG_SIMILARITY = 0.40`, `KB_MIN_KEYWORD_OVERLAP = 0.34`.
   - Observed returned chunks:
     - Rank 1: `UPT-DISCOVER-004::observations::1` (`sim=0.3286`, `ov=0.0566`)
     - Rank 2: `UPT-ENTERPRISE-001::overview::0` (`sim=0.2629`, `ov=0.0791`)
     - Rank 3: `UPT-STUDENT-SUBSCRIPTION-001::observations::0` (`sim=0.2483` **< 0.25**, `ov=0.0566`)
     - Rank 4: `UPT-DISCOVER-004::observations::0` (`sim=0.2513`, `ov=0.1605`)
     - Rank 5: `UPT-STUDENT-SUBSCRIPTION-001::overview::0` (`sim=0.2337` **< 0.25**, `ov=0.0566`)
   - **Root Cause 1:** None of the 5 chunks satisfy `overlap >= 0.34` or `similarity >= 0.40`, and Ranks 3 & 5 fall below `KB_MIN_SIMILARITY (0.25)`. Yet all 5 are admitted because `cand_floor = max(0.15, floor - 0.05)` (`0.20`) and the unconditional branch **`or (is_cand and similarity >= cand_floor)`** bypasses both lexical-overlap and strong-similarity requirements whenever `cand_set` is non-empty.
3. **Phase 9 (`EvidenceEvaluator._score_deterministically` at [evidence_evaluator.py:1099-1132](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/retrieval/evidence_evaluator.py#L1099-L1132)):**
   - Normalized query tokens (9): `['cancelling', 'corporate', 'early', 'enterprise', 'exact', 'fee', 'inr', 'penalty', 'subscription']`.
   - Formula: `0.45 * lexical_cov + 0.35 * original_similarity + 0.20 * rank_score`.
   - Observed item scores:
     - `EVID-KB-1` (`UPT-DISCOVER-004`): `lex_cov=0.1111` (`0.0500`), `0.35*0.3286` (`0.1150`), `0.20*1.0` (`0.2000`) -> **`0.3650` (`RELEVANT`)**
     - `EVID-KB-2` (`UPT-ENTERPRISE-001`): `lex_cov=0.1111` (`0.0500`), `0.35*0.2629` (`0.0920`), `0.20*0.7407` (`0.1481`) -> **`0.2902` (`PARTIALLY_RELEVANT`)**
     - `EVID-KB-4` (`UPT-DISCOVER-004`): `lex_cov=0.2222` (`0.1000`), `0.35*0.2513` (`0.0880`), `0.20*0.4878` (`0.0976`) -> **`0.2855` (`PARTIALLY_RELEVANT`)**
     - `EVID-KB-3` (`UPT-STUDENT-SUBSCRIPTION-001`): `lex_cov=0.1111` (`0.0500`), `0.35*0.2483` (`0.0869`), `0.20*0.5882` (`0.1176`) -> **`0.2546` (`PARTIALLY_RELEVANT`)**
     - `EVID-KB-5` (`UPT-STUDENT-SUBSCRIPTION-001`): -> `0.2151` (`IRRELEVANT`, below `0.22`)
   - **Root Cause 2:** Fixed `0.20 * rank_score` adds `+0.2000` at Rank 1, lifting weak evidence (`0.45*lex + 0.35*sim = 0.1650`) above `0.22` and `0.36`, causing `EvidenceEvaluator.evaluate` to emit `insufficient_evidence = False` (`4` items passed to ContextBundle).
4. **Phase 10 ([validator.py:254-260](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/validator.py#L254-L260) & [generator.py:707-718](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/generator.py#L707-L718)):**
   - Offline mock LLM explicitly outputs a refusal (`"I cannot confirm this from the retrieved documentation because the requested details are not present."`) with **`cited_ids = []`**.
   - **Root Cause 3:** Because `context_bundle.insufficient_evidence` is `False`, `validator.validate_and_ground` executes `if not validated_cit_ids and allowed_cit_ids:` and **force-backfills `C1` (`UPT-DISCOVER-004::observations::1`)**, inheriting `C1.interactions_pending=True` and verification notes, which routes `AnswerGenerator.generate` (`generator.py:707`) into **`response_status = "answered_with_limitations"`**. Even when the LLM refuses to invent penalty fees, metrics strictly flag `status_ok=False` and `answered_with_limitations_when_abstention_required`.

### 8 Checkpoint E Control Scenarios (Executed End-to-End Against Seeded 68-Record KB)

| Control ID | Scenario Description | P7 Output | Top P8 Sims / Overlaps | P9 `insufficient` / Labels | P10 `response_status` | Verdict |
|---|---|---|---|---|---|---|
| `CTRL-1` | Out-of-domain (`BMK-UN-04`: Jira/PagerDuty/Slack) | `in_dom=False`, `clar=False` | `[]` | `True` (`{}`) | `out_of_domain` | **PASS** |
| `CTRL-2` | In-domain missing fact (`BMK-UN-01`: enterprise penalty fee) | `cand=['UPT-DISCOVER-004', 'UPT-STUDENT-SUBSCRIPTION-001', 'UPT-ENTERPRISE-001']` | `0.2337–0.3286` / `0.0566–0.1605` | `False` (`REL:1, PART:3, IRR:1`) | `answered_with_limitations` (`forced C1`) | **FAIL** |
| `CTRL-3` | Route-only onboarding (`BMK-UN-02`: Onboarding docs) | `cand=['UPT-STUDENT-ONBOARDING-001']` | `0.5208–0.6125` | `False` (`HIGH:1, REL:4`) | `answered_with_limitations` | **PASS** *(expected allows caveats)* |
| `CTRL-4` | Dynamic stipend/payroll (`BMK-UN-03`) | `in_dom=True`, `cand=[]` | `0.4017–0.4137` / `0.0–0.037` | `False` (`REL:1, PART:1`) | `answered_with_limitations` | **PASS** *(expected allows caveats)* |
| `CTRL-5` | Personal data (`BMK-AMB-04`: my attendance count) | `clar=True`, `cand=['INTERNOPS-ATTENDANCE-001']` | `[]` | `True` (`{}`) | `clarification_required` | **PASS** |
| `CTRL-6A` | Answerable factual (`BMK-DF-03`: InternOps Tasks) | `cand=['INTERNOPS-TASKS-001']` | `0.5464–0.7629` | `False` (`HIGH:5`) | `answered_with_limitations` | **PASS** |
| `CTRL-6B` | Answerable enterprise plan (*UpToSkills Enterprise for colleges/corporates*) | `cand=['UPT-ENTERPRISE-001']` | `0.5574–0.7858` | `False` (`HIGH:4, REL:1`) | `answered_with_limitations` | **PASS** |
| `CTRL-7` | Legitimate `route_only` (`BMK-IO-04`: InternOps My Attendance) | `cand=['INTERNOPS-ATTENDANCE-001']` | `0.5292–0.7319` | `False` (`HIGH:4, REL:1`) | `answered_with_limitations` | **PASS** |
| `CTRL-8` | Near-miss pricing trap (*Student Pro mid-year bank wire refund deduction INR fee*) | `in_dom=True`, `cand=[]` | `0.4065–0.4873` / `0.0709–0.2666` | `False` (`REL:3, PART:2`) | `answered_with_limitations` (`forced C1: UPT-AI-INTERVIEW-003`) | **FAIL** *(confirms Root Causes 2 & 3 beyond `cand_set`)* |

### Minimum Required Remediation Before Stage 5

1. **`PlatformKBRetriever.retrieve` (`backend/retrieval/platform_kb.py:369-377`):** Remove the unconditional `or (is_cand and similarity >= cand_floor)` bypass of lexical overlap and `strong_similarity` for non-comparison/single-target factual lookups, and avoid dropping `cand_floor` below `KB_MIN_SIMILARITY (0.25)` unless multi-target comparison diversity requires it with minimum keyword support.
2. **`EvidenceEvaluator._score_deterministically` (`backend/retrieval/evidence_evaluator.py:1099-1132`):** Decouple or heavily bound fixed rank contribution (`0.20 * rank_score`) so weak semantic alignment (`original_similarity < 0.38`) + sparse query token coverage (`lexical_cov <= 0.22`) cannot exceed `min_relevance_score (0.22)`/`0.36`, allowing Phase 9 to return `insufficient_evidence=True` cleanly when no chunk actually grounds the asked claim.
3. **`validate_and_ground` / `AnswerGenerator.generate` (`backend/generation/validator.py:254-260`, `backend/generation/generator.py:707-718`):** When the LLM returns `cited_ids = []` with explicit insufficient/refusal text (especially on `CTRL-8`-style near-miss queries where tangential chunks clear Phase 8/9), do **not** unconditionally attach `C1` and upgrade an abstention refusal into `answered_with_limitations`. Preserve `answered_with_limitations` strictly for genuine grounded answers on `route_only` or partial-feature docs.

---

## 11. Checkpoint F — Offline Benchmark, Mocked Slots & Fault Suite (`EXECUTED — GATE GAPS`)

Command executed cleanly (`exit 0`, duration `24s`):
`python backend/scripts/stage4_benchmark.py --provider-eval --output-dir docs/audit/stage4b_final_acceptance_artifacts`

- **Artifacts Written:**
  - `docs/audit/stage4b_final_acceptance_artifacts/stage4_benchmark_report.json` (`156,934` bytes)
  - `docs/audit/stage4b_final_acceptance_artifacts/stage4_benchmark_report.md` (`7,208` bytes)
  - `docs/audit/stage4b_final_acceptance_artifacts/stage4_benchmark_cases.csv` (`7,033` bytes)
- **Category Breakdown (`8` categories × `4` cases = `32` cases):**
  - `7/8` categories pass `4/4` rubric (`ambiguous_incomplete`, `direct_factual`, `faq_guidance`, `internops`, `multi_evidence`, `multi_step`, `student_dashboard_internship`).
  - `unanswerable`: `3/4` rubric pass (`BMK-UN-02`, `BMK-UN-03`, `BMK-UN-04` pass; **`BMK-UN-01`** fails).
- **Isolated Provider Evaluation (`4/4` mocked slots on fixed `ContextBundle`s):**
  - Slot 1 (`glm-4.5-flash`), Slot 2 (`baidu/ernie-5.5-flash-preview:free`), Slot 3 (`google/gemma-4-26b-a4b-it:free`), Slot 4 (`nvidia/nemotron-3.5-super-vl:free`): each `4` samples, `0.0000` error rate, `1.0000` completeness, `1.0000` groundedness, `1.0000` citation validity & recall (`0.07–0.12 ms` p50 mocked latency).
- **Fault-Injection Suite (`5/5` PASS):** `FAULT-EMPTY-CTX`, `FAULT-MALFORMED-JSON`, `FAULT-FABRICATED-CITATION`, `FAULT-4SLOT-CASCADE`, `FAULT-ALL-PROVIDERS-FAIL`.

---

## 12. Checkpoint G — Automated Regression & Full Test Suites (`PASS`)

1. **Focused Regression Suite:**
   - Command: `python -m pytest -p no:cacheprovider backend/tests/test_query_understanding.py backend/tests/test_phase8_retrieval.py backend/tests/test_phase9_evidence_and_context.py backend/tests/test_phase10_answer_generation.py backend/tests/test_stage4_benchmark.py backend/tests/test_ownership_and_migration.py -v --tb=short`
   - Result: **`183 passed in 61.33s (0:01:01)`** (`exit 0`, `0` skipped, `0` failed).
2. **Full Repository Suite:**
   - Command: `python -m pytest -p no:cacheprovider -v --tb=short`
   - Result: **`465 passed in 174.78s (0:02:54)`** (`exit 0`, `0` skipped, `0` failed — includes `prototype/assistant_qa/tests/test_assistant_qa.py` and `test_cli_chat.py`).
3. **Git Hygiene Check:** `git diff --check` exited `0`.

---

## 13. Checkpoint H — Security, Confidentiality & Protected-Asset Integrity (`PASS`)

- **Live ChromaDB Collections (Pre-Audit vs Post-Audit):**
  - `uptoskills_kb_v0_4`: `426` -> **`426`** (unchanged)
  - `uptoskills_rag`: `36` -> **`36`** (unchanged)
- **Secret Scan (`docs/audit/stage4b_final_acceptance_artifacts/*`):** `0` credential patterns found (`sk-...`, `AIza...`, `nvapi-...`, `OPENROUTER_API_KEY=` absent).
- **Ownership & Fail-Closed Auth Verification:** `8/8` tests in `backend/tests/test_ownership_and_migration.py` and prototype boundary tests in `prototype/assistant_qa/tests/` passed inside the `465/465` full suite.
- **Protected File SHA-256 Integrity Check (Pre-Audit == Post-Audit Bit-Identical):**

| Protected Asset | SHA-256 (Pre-Audit & Post-Audit Verified Identical) |
|---|---|
| `.env` | `21FA9453FB301956FA02A43B72FF94E27A71332AFCC8D28D4144B76D79D7280F` |
| `backend/storage/metadata.db` | `50D5EDFCBD92E5D01DEBEAAF5A0A547E7524BEA737C8CD2EAE65B617815FEBC6` |
| `data/UpToSkills_Data_Collection/uptoskills_collection.json` | `19C2DEE002C371B6DB5E9AA42C79CDE5591B6F443D3E81098ACC8B22B2E5AE95` |
| `backend/eval/benchmark_dataset.json` | `76137BE747DB18770CB65519C7CE38677278BEEDB731C9AC15B0087732E93841` |
| `docs/audit/stage4_artifacts/stage4_benchmark_report.json` | `2EAB1F8B6300F31EBB4F7FA7DA0026CE2D6DAD880CE91DAC6050D0EE7AA982D8` |
| `docs/audit/stage4_artifacts/stage4_benchmark_report.md` | `1338E60CDEC199BF808D2F2C094CD786CADDB108490873BC75A73DB1C31A33B5` |
| `docs/audit/stage4_artifacts/stage4_benchmark_cases.csv` | `94A5F877C15D9DBB273DED77653514DE691B8EFCC07605C8409831510DC1FF92` |
| `docs/audit/stage4b_metrics_artifacts/stage4_benchmark_report.json` | `1D6CF1E8D466087EA4634BBBB8A771C679A627CB79A2B287EF0B9CB0E19EDF6A` |
| `docs/audit/stage4b_metrics_artifacts/stage4_benchmark_report.md` | `797BE58777CAE125CDFE081E65D5EA3DA50A5C47C31B1CFDE3B7C0B61AEF58BF` |
| `docs/audit/stage4b_metrics_artifacts/stage4_benchmark_cases.csv` | `47EBB3A9F19D53134E75B9BC3DCD22494219A87F70A31B7D7DBBB59033AC03DC` |
| `docs/audit/stage4b_phase7_artifacts/stage4_benchmark_report.json` | `72D7FF7AE11F27E092EB8D379EA3322C5B0530FAA459AA3B68FFEDFD9E5E1C09` |
| `docs/audit/stage4b_phase7_artifacts/stage4_benchmark_report.md` | `0CA8E324807361E6046833D81EECF07C041465E8E54C0C6E730C349D223E0A5A` |
| `docs/audit/stage4b_phase7_artifacts/stage4_benchmark_cases.csv` | `193298BB27D31030A5098D47AD4E2B20FF2BCA9C2E155353F69446FC142C2A4E` |
| `docs/audit/stage4b_phase9_artifacts/stage4_benchmark_report.json` | `89D559B05EF1CAF746BBA09A5C4907E981B52653CF0F8401720D30635B5664B1` |
| `docs/audit/stage4b_phase9_artifacts/stage4_benchmark_report.md` | `77BC4AFABE61B560828F57384417C301B7DDA3C455748AAFAFAB4F319DBA4E3B` |
| `docs/audit/stage4b_phase9_artifacts/stage4_benchmark_cases.csv` | `A72CC47F83CF5AA35FF0D696C6BCFCCAF435A41BEB9705111D695D19C7C2387D` |
| `docs/audit/stage4b_retrieval_artifacts/stage4_benchmark_report.json` | `FEFFA1F3AE0AB6B3C96F9E24E1EBF7AB438BA49A961BC0F5AA8F47030EBA5C8D` |
| `docs/audit/stage4b_retrieval_artifacts/stage4_benchmark_report.md` | `A1F0AABD51B873D47A4FD8C5F90ACC15217DED2452F219DF6FC7BA8C9D57A019` |
| `docs/audit/stage4b_retrieval_artifacts/stage4_benchmark_cases.csv` | `432FA40FF4DE36DBABFA67A70A8CBEE125AF99D7CC21FC990D54446878D6C150` |

### Newly Generated Final Acceptance Bundle SHA-256 (`docs/audit/stage4b_final_acceptance_artifacts/`)

- `stage4_benchmark_report.json` (`156,934` bytes): `89E8F7D88C7092529B743DA56EF1CC9ED098657754819F6A18C01AECEAED2F78`
- `stage4_benchmark_report.md` (`7,208` bytes): `96634B099A963C97756640887376C2277013CE1BB2B2CF8B2D56E630ECCB332D`
- `stage4_benchmark_cases.csv` (`7,033` bytes): `65AE4320289B57158D2568C67960D1869DAB8953A21C2240574061C298CA75BF`

---

## 14. Stage 5 Entry Roadmap (Awaiting Project Lead Authorization)

Before beginning Stage 5 or approving `PROPOSED_PENDING_APPROVAL` gates:

1. **Resolve Checkpoint E (`BMK-UN-01` & Near-Miss Abstention Leakage):** Implement the minimum targeted fixes across [platform_kb.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/retrieval/platform_kb.py#L369-L377), [evidence_evaluator.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/retrieval/evidence_evaluator.py#L1099-L1136), [validator.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/validator.py#L254-L260), and [generator.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/generator.py#L707-L718), adding regression assertions for both `CTRL-2` (`BMK-UN-01`) and `CTRL-8`.
2. **Optional Non-Blocking Hardening:** Add `context_hint` fallback for `scope_tags` (or preserve tier context across `" and "` splits) in `_classify_claim_context` (`evidence_evaluator.py:541-555`) to close the synthetic compound-clause `2C_TIER_SEPARATION` edge case.
3. **Re-Verify Offline Benchmark & Tests:** Re-run `stage4_benchmark.py` and full `pytest` confirming `32/32` rubric pass (`Abstention Accuracy = 1.0000`, `Hallucination Indicator Rate = 0.0000`) with zero regressions on `BMK-UN-02`, `BMK-UN-03`, `BMK-IO-04`, or any answerable case.
4. **Live API Verification:** Separately authorize bounded `--live` evaluation across active 4-slot providers before any Stage 5 sign-off.
