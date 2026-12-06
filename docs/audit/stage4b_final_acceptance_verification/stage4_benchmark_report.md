# UpToSkills AI Assistant — Stage 4 RAG Benchmark Report

- **Dataset:** `uptoskills_stage4_benchmark` (`v1.0.0`)
- **Generated (UTC):** 2026-12-05T05:26:56Z
- **Execution Mode:** `offline_mocked`
- **Isolated KB Indexed:** `68` records / `426` chunks (`top_k=5`)
- **Production Readiness Declared:** `False` — *Benchmark results establish initial empirical evidence; numerical thresholds remain PROPOSED_PENDING_APPROVAL and do not declare production readiness.*

---

## 1. Executive Metric Summary

### A. Retrieval Quality
| Metric | Observed Value |
|---|---:|
| Evaluated Cases (Answerable / Route-Only) | 24 |
| Precision@5 | 0.5500 |
| Recall@5 | 1.0000 |
| Mean Reciprocal Rank (MRR@5) | 0.9792 |
| nDCG@5 | 0.9778 |
| Relevant Evidence Retrieval Rate (Any Expected Hit) | 1.0000 |
| Full Recall Rate (All Expected Hits) | 1.0000 |
| Selected Context Recall (Post-Phase 9) | 1.0000 |

### B. Answer Quality & Groundedness (Documented Rubric)
> **deterministic_reference_rubric:** Deterministic reference rubric verifies expected fact points, status alignment, route-only honesty, and forbidden-claim absence. Automated scores do not replace human review on live free-form prose.

| Metric | Observed Value |
|---|---:|
| Mean Factual Correctness (Rubric Alignment) | 1.0000 |
| Mean Answer Completeness | 1.0000 |
| Mean Query Relevance | 1.0000 |
| Mean Groundedness | 1.0000 |
| Hallucination Indicator Rate | 0.0000 |
| Abstention Accuracy (8 cases) | 1.0000 |
| Composite Rubric Score | 1.0000 |

### C. Citation Quality
| Metric | Observed Value |
|---|---:|
| Emitted Citations (Valid / Precise / Total) | 38 / 37 / 38 |
| Citation Validity | 1.0000 |
| Citation Precision | 0.9737 |
| Mean Citation Recall | 1.0000 |
| Mean Inline Bracket Alignment | 1.0000 |
| Cases Missing Expected Citations | 0 |
| Cases With Unsupported Citations | 0 |

### D. Pipeline Reliability
| Metric | Observed Value |
|---|---:|
| Generation Success Rate (24 target cases) | 1.0000 |
| Retrieval Vector/Engine Failures | 0 (0.0000) |
| Phase 7 Scope Short-Circuits (Clarification/OOD) | 4 |
| Unexpected False Contradiction Statuses | 0 |
| Unanswerable Category Accuracy (4 cases) | 1.0000 |
| Personal-Data Abstention Accuracy (1 cases) | 1.0000 |
| Degraded Mode Count / Rate | 0 (0.0000) |
| Fallback Triggered Cases | 0 |

### E. Performance & Token Usage
| Stage | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) |
|---|---:|---:|---:|---:|
| Retrieval | 33.42 | 28.61 | 55.28 | 206.65 |
| Evidence Evaluation | 20.26 | 20.62 | 54.43 | 56.46 |
| Answer Generation | 1.45 | 1.63 | 2.63 | 2.70 |
| LLM Provider Calls | 0.13 | 0.15 | 0.23 | 0.26 |
| **Total End-to-End Pipeline** | **58.18** | **54.35** | **110.12** | **258.37** |

- **Token Usage Summary (`offline_mocked`):** Prompt=0, Completion=0, Total=64707; LLM Requests=25, Retries=0, Fallbacks=0

---

## 2. Proposed Thresholds (Pending Lead Approval — Not Final Gates)

| Metric | Proposed Target | Observed | Meets Proposal | Status |
|---|---|---|---|---|
| Retrieval Recall@K | `>= 0.85` | 1.0 | Yes | `PROPOSED_PENDING_APPROVAL` |
| Retrieval MRR | `>= 0.75` | 0.9792 | Yes | `PROPOSED_PENDING_APPROVAL` |
| Citation Validity | `>= 0.98` | 1.0 | Yes | `PROPOSED_PENDING_APPROVAL` |
| Abstention Correctness | `>= 0.90` | 1.0 | Yes | `PROPOSED_PENDING_APPROVAL` |
| Hallucination Indicator Rate | `<= 0.02` | 0.0 | Yes | `PROPOSED_PENDING_APPROVAL` |

---

## 3. Breakdown by Query Category

| Category | Cases | Rubric Passed | Recall@K | MRR | Completeness | Groundedness | Hallucinations | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ambiguous_incomplete | 4 | 4/4 | N/A | N/A | 1.0000 | 1.0000 | 0 | 1.85 |
| direct_factual | 4 | 4/4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 49.37 |
| faq_guidance | 4 | 4/4 | 1.0000 | 0.8750 | 1.0000 | 1.0000 | 0 | 59.31 |
| internops | 4 | 4/4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 53.26 |
| multi_evidence | 4 | 4/4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 68.35 |
| multi_step | 4 | 4/4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 54.09 |
| student_dashboard_internship | 4 | 4/4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 48.60 |
| unanswerable | 4 | 4/4 | N/A | N/A | 1.0000 | 1.0000 | 0 | 29.26 |

---

## 4. Isolated Provider Evaluation (Fixed ContextBundles)

| Slot | Provider | Model | Mode | Samples | Error Rate | Completeness | Groundedness | Cit Validity | Cit Recall | p50 ms |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `openai_compatible` | `glm-4.5-flash` | `offline_mocked` | 4 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.08 |
| 2 | `openai_compatible` | `baidu/ernie-5.5-flash-preview:free` | `offline_mocked` | 4 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.15 |
| 3 | `openai_compatible` | `google/gemma-4-26b-a4b-it:free` | `offline_mocked` | 4 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.14 |
| 4 | `openai_compatible` | `nvidia/nemotron-3.5-super-vl:free` | `offline_mocked` | 4 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.17 |

---

## 5. Fault-Injection & Resilience Verification

| Scenario ID | Result | Observed Status | Description |
|---|---|---|---|
| `FAULT-EMPTY-CTX` | **PASS** | `insufficient_evidence` | Empty retrieval / empty context bundle must abstain without calling LLM. |
| `FAULT-MALFORMED-JSON` | **PASS** | `generation_failed` | Malformed provider output triggers generation_failed while preserving retrieved_sources. |
| `FAULT-FABRICATED-CITATION` | **PASS** | `answered_with_limitations` | Fabricated citation [C99] is rejected/stripped and never passes as ValidatedCitation. |
| `FAULT-4SLOT-CASCADE` | **PASS** | `answered_with_limitations` | Primary 503 + Slot 2 429 + Slot 3 404 falls back cleanly to Slot 4. |
| `FAULT-ALL-PROVIDERS-FAIL` | **PASS** | `generation_failed` | Total 4-slot failure returns generation_failed, preserves retrieved_sources, redacts secrets. |

---

## 7. Explicit Curated KB Coverage Gaps

- 20 of 68 curated KB records are route_only (page body uninspected), including UPT-STUDENT-ONBOARDING-001 (FR-08/UC-03 pre-onboarding checklist), UPT-AI-ASSESSMENT-001, UPT-AI-INTERVIEW-002/003, INTERNOPS-ATTENDANCE-001, and INTERNOPS-SOCIAL-*.
- UPT-SUPPORT-FAQ-001 captures FAQ items 1-15 on page 1 out of 221 total FAQ answers.
- 48 documented_ui records are transcribed from screenshots/public text with interactive actions marked interactions_pending=True; action runtime validation remains untested.
- Dynamic internship stipends, employer listings, user balances, attendance dates, and personal scores are explicitly excluded from permanent KB knowledge.
- SRS FR-08 / UC-03 pre-onboarding checklist gap: UPT-STUDENT-ONBOARDING-001 is route_only.
