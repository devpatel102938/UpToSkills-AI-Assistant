# UpToSkills AI Assistant — Stage 4 RAG Benchmark Report

- **Dataset:** `uptoskills_stage4_benchmark` (`v1.0.0`)
- **Generated (UTC):** 2026-12-04T14:56:33Z
- **Execution Mode:** `offline_mocked`
- **Isolated KB Indexed:** `68` records / `426` chunks (`top_k=5`)
- **Production Readiness Declared:** `False` — *Benchmark results establish initial empirical evidence; numerical thresholds remain PROPOSED_PENDING_APPROVAL and do not declare production readiness.*

---

## 1. Executive Metric Summary

### A. Retrieval Quality
| Metric | Observed Value |
|---|---:|
| Evaluated Cases (Answerable / Route-Only) | 24 |
| Precision@5 | 0.4639 |
| Recall@5 | 0.7708 |
| Mean Reciprocal Rank (MRR@5) | 0.7847 |
| nDCG@5 | 0.7610 |
| Relevant Evidence Retrieval Rate (Any Expected Hit) | 0.8333 |
| Full Recall Rate (All Expected Hits) | 0.6667 |
| Selected Context Recall (Post-Phase 9) | 0.7708 |

### B. Answer Quality & Groundedness (Documented Rubric)
> **deterministic_reference_rubric:** Deterministic reference rubric verifies expected fact points, status alignment, route-only honesty, and forbidden-claim absence. Automated scores do not replace human review on live free-form prose.

| Metric | Observed Value |
|---|---:|
| Mean Factual Correctness (Rubric Alignment) | 0.7063 |
| Mean Answer Completeness | 0.8438 |
| Mean Query Relevance | 0.7344 |
| Mean Groundedness | 0.7812 |
| Hallucination Indicator Rate | 0.0312 |
| Abstention Accuracy (8 cases) | 0.6250 |
| Composite Rubric Score | 0.7636 |

### C. Citation Quality
| Metric | Observed Value |
|---|---:|
| Emitted Citations (Valid / Precise / Total) | 32 / 30 / 32 |
| Citation Validity | 1.0000 |
| Citation Precision | 0.9375 |
| Mean Citation Recall | 0.7708 |
| Mean Inline Bracket Alignment | 1.0000 |
| Cases Missing Expected Citations | 8 |
| Cases With Unsupported Citations | 0 |

### D. Pipeline Reliability
| Metric | Observed Value |
|---|---:|
| Generation Success Rate (24 target cases) | 1.0000 |
| Retrieval Vector/Engine Failures | 0 (0.0000) |
| Phase 7 Scope Short-Circuits (Clarification/OOD) | 10 |
| Unexpected False Contradiction Statuses | 6 |
| Unanswerable Category Accuracy (4 cases) | 0.2500 |
| Personal-Data Abstention Accuracy (1 cases) | 1.0000 |
| Degraded Mode Count / Rate | 0 (0.0000) |
| Fallback Triggered Cases | 0 |

### E. Performance & Token Usage
| Stage | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) |
|---|---:|---:|---:|---:|
| Retrieval | 22.60 | 25.14 | 33.92 | 156.83 |
| Evidence Evaluation | 5.85 | 6.71 | 13.65 | 13.75 |
| Answer Generation | 1.14 | 1.43 | 2.21 | 2.31 |
| LLM Provider Calls | 0.10 | 0.13 | 0.15 | 0.35 |
| **Total End-to-End Pipeline** | **31.93** | **36.87** | **50.45** | **177.78** |

- **Token Usage Summary (`offline_mocked`):** Prompt=0, Completion=0, Total=54769; LLM Requests=21, Retries=0, Fallbacks=0

---

## 2. Proposed Thresholds (Pending Lead Approval — Not Final Gates)

| Metric | Proposed Target | Observed | Meets Proposal | Status |
|---|---|---|---|---|
| Retrieval Recall@K | `>= 0.85` | 0.7708 | No | `PROPOSED_PENDING_APPROVAL` |
| Retrieval MRR | `>= 0.75` | 0.7847 | Yes | `PROPOSED_PENDING_APPROVAL` |
| Citation Validity | `>= 0.98` | 1.0 | Yes | `PROPOSED_PENDING_APPROVAL` |
| Abstention Correctness | `>= 0.90` | 0.625 | No | `PROPOSED_PENDING_APPROVAL` |
| Hallucination Indicator Rate | `<= 0.02` | 0.0312 | No | `PROPOSED_PENDING_APPROVAL` |

---

## 3. Breakdown by Query Category

| Category | Cases | Rubric Passed | Recall@K | MRR | Completeness | Groundedness | Hallucinations | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ambiguous_incomplete | 4 | 4/4 | N/A | N/A | 1.0000 | 1.0000 | 0 | 1.30 |
| direct_factual | 4 | 2/4 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0 | 1.68 |
| faq_guidance | 4 | 2/4 | 0.8750 | 0.7083 | 1.0000 | 1.0000 | 0 | 43.03 |
| internops | 4 | 4/4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 38.23 |
| multi_evidence | 4 | 2/4 | 0.7500 | 1.0000 | 1.0000 | 1.0000 | 0 | 42.45 |
| multi_step | 4 | 2/4 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0 | 2.12 |
| student_dashboard_internship | 4 | 2/4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 36.87 |
| unanswerable | 4 | 1/4 | N/A | N/A | 0.7500 | 0.2500 | 1 | 2.12 |

---

## 4. Isolated Provider Evaluation (Fixed ContextBundles)

| Slot | Provider | Model | Mode | Samples | Error Rate | Completeness | Groundedness | Cit Validity | Cit Recall | p50 ms |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `openai_compatible` | `glm-4.5-flash` | `offline_mocked` | 4 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.11 |
| 2 | `openai_compatible` | `baidu/ernie-5.5-flash-preview:free` | `offline_mocked` | 4 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.09 |
| 3 | `openai_compatible` | `google/gemma-4-26b-a4b-it:free` | `offline_mocked` | 4 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.06 |
| 4 | `openai_compatible` | `nvidia/nemotron-3.5-super-vl:free` | `offline_mocked` | 4 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.06 |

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

## 6. Observed Gaps & Sub-Optimal Cases

| Question ID | Category | Status | Recall@K | Missed Points / Missing Citations / Indicators |
|---|---|---|---:|---|
| `BMK-DF-02` | direct_factual | `clarification_required` | 0.0000 | Missed retrieval: ['UPT-LEAGUES-003']; Status clarification_required not in ['answered', 'answered_with_limitations']; Missed 3 answer pt(s); Missing citations: ['UPT-LEAGUES-003'] |
| `BMK-DF-04` | direct_factual | `clarification_required` | 0.0000 | Missed retrieval: ['INTERNOPS-RATINGS-001']; Status clarification_required not in ['answered', 'answered_with_limitations']; Missed 2 answer pt(s); Missing citations: ['INTERNOPS-RATINGS-001'] |
| `BMK-MS-03` | multi_step | `clarification_required` | 0.0000 | Missed retrieval: ['UPT-AI-INTERVIEW-001']; Status clarification_required not in ['answered', 'answered_with_limitations']; Missed 3 answer pt(s); Missing citations: ['UPT-AI-INTERVIEW-001'] |
| `BMK-MS-04` | multi_step | `clarification_required` | 0.0000 | Missed retrieval: ['INTERNOPS-SESSIONS-001', 'INTERNOPS-PROFILE-001']; Status clarification_required not in ['answered', 'answered_with_limitations']; Missed 3 answer pt(s); Missing citations: ['INTERNOPS-SESSIONS-001'] |
| `BMK-SD-02` | student_dashboard_internship | `contradictory_evidence` | 1.0000 | Status contradictory_evidence not in ['answered', 'answered_with_limitations'] |
| `BMK-SD-03` | student_dashboard_internship | `contradictory_evidence` | 1.0000 | Status contradictory_evidence not in ['answered', 'answered_with_limitations'] |
| `BMK-FAQ-01` | faq_guidance | `contradictory_evidence` | 1.0000 | Status contradictory_evidence not in ['answered', 'answered_with_limitations'] |
| `BMK-FAQ-03` | faq_guidance | `answered_with_limitations` | 0.5000 | Missed retrieval: ['UPT-SUPPORT-002']; Missing citations: ['UPT-SUPPORT-002'] |
| `BMK-FAQ-04` | faq_guidance | `contradictory_evidence` | 1.0000 | Status contradictory_evidence not in ['answered', 'answered_with_limitations'] |
| `BMK-UN-01` | unanswerable | `answered_with_limitations` | 0.0000 | Status answered_with_limitations not in ['insufficient_evidence', 'out_of_domain']; Flags: ['answered_with_limitations_when_abstention_required'] |
| `BMK-UN-02` | unanswerable | `clarification_required` | 0.0000 | Status clarification_required not in ['insufficient_evidence', 'answered_with_limitations'] |
| `BMK-UN-03` | unanswerable | `clarification_required` | 0.0000 | Status clarification_required not in ['insufficient_evidence', 'answered_with_limitations']; Missed 1 answer pt(s) |
| `BMK-ME-01` | multi_evidence | `answered_with_limitations` | 0.6667 | Missed retrieval: ['INTERNOPS-DASHBOARD-001']; Missing citations: ['INTERNOPS-DASHBOARD-001'] |
| `BMK-ME-02` | multi_evidence | `contradictory_evidence` | 0.6667 | Missed retrieval: ['UPT-ARENA-001']; Status contradictory_evidence not in ['answered', 'answered_with_limitations']; Missing citations: ['UPT-ARENA-001'] |
| `BMK-ME-03` | multi_evidence | `answered_with_limitations` | 0.6667 | Missed retrieval: ['UPT-STUDENT-INTERNSHIPS-001']; Missing citations: ['UPT-STUDENT-INTERNSHIPS-001'] |
| `BMK-ME-04` | multi_evidence | `contradictory_evidence` | 1.0000 | Status contradictory_evidence not in ['answered', 'answered_with_limitations'] |

---

## 7. Explicit Curated KB Coverage Gaps

- 20 of 68 curated KB records are route_only (page body uninspected), including UPT-STUDENT-ONBOARDING-001 (FR-08/UC-03 pre-onboarding checklist), UPT-AI-ASSESSMENT-001, UPT-AI-INTERVIEW-002/003, INTERNOPS-ATTENDANCE-001, and INTERNOPS-SOCIAL-*.
- UPT-SUPPORT-FAQ-001 captures FAQ items 1-15 on page 1 out of 221 total FAQ answers.
- 48 documented_ui records are transcribed from screenshots/public text with interactive actions marked interactions_pending=True; action runtime validation remains untested.
- Dynamic internship stipends, employer listings, user balances, attendance dates, and personal scores are explicitly excluded from permanent KB knowledge.
- SRS FR-08 / UC-03 pre-onboarding checklist gap: UPT-STUDENT-ONBOARDING-001 is route_only.
