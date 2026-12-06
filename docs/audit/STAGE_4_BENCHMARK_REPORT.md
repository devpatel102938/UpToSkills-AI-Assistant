# Stage 4 — RAG Benchmark & QA Empirical Report

> **Project:** UpToSkills AI Assistant RAG (`E:\RAG\UpToSkills-RAG-Ingestion-Pipeline-Clean`)<br>
> **Worktable Alignment:** Original Phase 14 (*RAG Evaluation & Testing*) — Stage 4 Benchmark QA<br>
> **Run Timestamp:** `2026-12-04T14:31:50Z`<br>
> **Execution Mode:** `offline_mocked` (isolated full-KB temporary ChromaDB)<br>
> **Production Readiness Declared:** `False` (**NOT** declared; Stage 4 surfaces actionable pre-production defects)

---

## 1. Executive Summary

Stage 4 implemented a reproducible evaluation package ([`backend/eval/`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/__init__.py)), a 32-question dataset grounded verbatim in the curated 68-record UpToSkills collection ([`benchmark_dataset.json`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/benchmark_dataset.json)), additive per-stage timing and token telemetry on [`AnswerGenerationResult`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/models.py), a 5-scenario deterministic fault-injection suite, isolated 4-slot provider contract evaluation, and automated offline pytest verification.

### Headline Offline Benchmark Findings (`32` Cases, Full `68`-Record / `426`-Chunk Isolated KB)

- **Retrieval works well on unambiguous single-topic queries (`InternOps` & `Student Dashboard` both achieved `Recall@5 = 1.0000`, `MRR = 1.0000`), but aggregate `Recall@5` (`0.7708`) falls below the proposed `0.85` target** because:
  1. Phase 7 query classification over-eagerly short-circuits **4 answerable queries** to `clarification_required` with zero retrieved chunks (`BMK-DF-02`, `BMK-DF-04`, `BMK-MS-03`, `BMK-MS-04`), and
  2. Multi-chunk concentration in Top-5 displaces distinct records on multi-evidence queries (`BMK-ME-01`, `BMK-ME-02`, `BMK-ME-03`, `BMK-FAQ-03`).
- **6 answerable cases triggered unexpected Phase 9 `contradictory_evidence` flags** (`BMK-SD-02`, `BMK-SD-03`, `BMK-FAQ-01`, `BMK-FAQ-04`, `BMK-ME-02`, `BMK-ME-04`) even though Top-5 retrieval succeeded on those records.
- **Unanswerable handling scored `0.8000` (`Abstention Accuracy = 0.8750` across 8 boundary/unanswerable cases)**, below the proposed `0.90` target: `BMK-UN-01` did not cleanly return `insufficient_evidence`, and `BMK-UN-02` / `BMK-UN-03` short-circuited to `clarification_required`.
- **Pipeline safety, citation grounding, and fault recovery are solid:** `Citation Validity = 1.0000`, `Citation Precision = 0.9375`, `Inline Bracket Alignment = 1.0000`, `Hallucination Indicator Rate = 0.0000`, `Retrieval Engine Failures = 0`, and **5/5 deterministic fault-injection scenarios passed**.

> **Governance Note:** All thresholds reported in Section 5 remain `PROPOSED_PENDING_APPROVAL`. Live LLM prose generation across Slots 1–4 was intentionally **not** run automatically in Stage 4 to preserve free-tier quotas and keep CI deterministic; live provider prose benchmarking remains available via explicit opt-in (`--live`).

---

## 2. Deliverables Implemented in Stage 4

| Category | Path | Summary |
| :--- | :--- | :--- |
| Telemetry Hook | [`backend/generation/models.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/models.py), [`generator.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/generator.py), [`orchestrator.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/orchestrator.py) | Added optional `stage_latencies_ms` and `token_usage` on `AnswerGenerationResult` (`query_understanding_ms`, `retrieval_ms`, `evidence_evaluation_ms`, `context_building_ms`, `generation_ms`, `provider_ms`, `total_pipeline_ms`). Verified non-breaking with `test_phase10_answer_generation.py` (`14/14` passing in `19 passed in 33.52s`). |
| Eval Models & Package | [`backend/eval/__init__.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/__init__.py), [`models.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/models.py) | Pydantic benchmark case, metric, aggregate summary, latency, fault, provider-slot, and report contracts. |
| Benchmark Dataset & Validator | [`backend/eval/benchmark_dataset.json`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/benchmark_dataset.json), [`dataset.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/dataset.py) | `uptoskills_stage4_benchmark` `v1.0.0` (32 cases across 8 categories, 4 per category) with curated-KB record ID cross-validation. |
| Metrics Engine | [`backend/eval/metrics.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/metrics.py) | Unique-record IR metrics, deterministic answer rubric, citation/bracket alignment metrics, separated reliability counters, `p50`/`p95` latencies, and proposed thresholds. |
| Provider & Fault Suite | [`backend/eval/provider_eval.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/provider_eval.py) | Fixed-context 4-slot comparison (`evaluate_all_provider_slots`), prompt-bound mock responder, and 5-scenario fault-injection suite (`run_reliability_fault_suite`). |
| Reporters & Runner | [`backend/eval/reporter.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/reporter.py), [`runner.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/runner.py), [`stage4_benchmark.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/scripts/stage4_benchmark.py) | Isolated full-KB ChromaDB seeding (`seed_isolated_full_kb`), `run_stage4_benchmark`, JSON/MD/CSV exporters, and CLI entry point. |
| Automated Tests | [`backend/tests/test_stage4_benchmark.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/tests/test_stage4_benchmark.py) | 5 deterministic offline test functions (`5 passed in 27.87s`). |
| Audit Reports & Artifacts | [`stage4_benchmark_report.json`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/docs/audit/stage4_artifacts/stage4_benchmark_report.json), [`stage4_benchmark_report.md`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/docs/audit/stage4_artifacts/stage4_benchmark_report.md), [`stage4_benchmark_cases.csv`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/docs/audit/stage4_artifacts/stage4_benchmark_cases.csv) | Exact CLI run outputs generated from the isolated benchmark run (`offline_mocked`). |

---

## 3. Executed Benchmark Command & Environment

```powershell
python backend/scripts/stage4_benchmark.py --provider-eval --output-dir docs/audit/stage4_artifacts
```

- **Command Outcome:** Exit code `0` (`2026-12-04T14:31:50Z`)
- **Isolated Seeded KB:** `68` records / `426` chunks from [`uptoskills_collection.json`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/data/UpToSkills_Data_Collection/uptoskills_collection.json)
- **Dataset:** `uptoskills_stage4_benchmark` `v1.0.0` (`32` cases evaluated, `top_k = 5`, `24` target retrieval-eligible cases, `8` ambiguous/unanswerable cases)

---

## 4. Empirical Results (`offline_mocked`)

### 4.1 A. Retrieval Quality (`24` Evaluated Target Cases, `top_k = 5`)

| Metric | Value |
| :--- | :--- |
| `Precision@5` | `0.4639` |
| `Recall@5` | `0.7708` |
| `MRR@5` | `0.7847` |
| `nDCG@5` | `0.7610` |
| `Relevant Evidence Retrieval Rate` | `0.8333` |
| `Full Recall Rate` | `0.6667` |
| `Selected Context Recall (Post-Phase 9)` | `0.7708` |

### 4.2 B. Answer Quality (`deterministic_reference_rubric`)

| Metric | Value |
| :--- | :--- |
| `Mean Factual Correctness` | `0.7063` |
| `Mean Completeness` | `0.8438` |
| `Mean Query Relevance` | `0.7344` |
| `Mean Groundedness` | `0.8438` |
| `Hallucination Indicator Rate` | `0.0000` |
| `Abstention Accuracy` (`8` cases) | `0.8750` |
| `Composite Rubric Score` | `0.7792` |

### 4.3 C. Citation Quality

| Metric | Value |
| :--- | :--- |
| `Emitted Citations (Valid / Precise / Total)` | `32 / 30 / 32` |
| `Citation Validity` | `1.0000` |
| `Citation Precision` | `0.9375` |
| `Mean Citation Recall` | `0.7708` |
| `Mean Inline Bracket Alignment` | `1.0000` |
| `Cases Missing Expected Citations` | `8` |
| `Cases With Unsupported Citations` | `0` |

### 4.4 D. Reliability (`32` Total Cases)

| Metric | Value |
| :--- | :--- |
| `Generation Success Rate` (`24` target cases) | `1.0000` |
| `Retrieval Vector/Engine Failures` | `0` (`0.0000`) |
| `Phase 7 Scope Short-Circuits (Clarification/OOD)` | `10` |
| `Unexpected False Contradiction Statuses` | `6` |
| `Unanswerable Handling Accuracy` (`5` cases) | `0.8000` |
| `Degraded Mode Count` | `0` (`0.0000`) |
| `Fallback Triggered Cases` | `0` |
| `provider_error_category_counts` | `{}` |

### 4.5 E. Latency & Resource Telemetry (`offline_mocked`)

> **Important Scope Caveat:** Provider timings (`mean=0.09 ms`) and zeroed prompt/completion breakdown (`total_prompt_tokens=0`, `total_completion_tokens=0`) reflect the in-memory `offline_mocked` prompt-bound responder, not live upstream API latency or billable API token metering. Local retrieval, evidence evaluation, context assembly, and orchestration timings reflect real CPU/Chroma execution on the isolated 426-chunk store.

| Stage | Mean (ms) | p50 (ms) | p95 (ms) | Min (ms) | Max (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Retrieval | `21.65` | `22.87` | `33.17` | `0.03` | `155.66` |
| Evidence Evaluation | `5.36` | `5.78` | `13.25` | `0.01` | `17.01` |
| Context Building | `0.13` | `0.15` | `0.25` | — | `0.25` |
| Answer Generation | `1.00` | `1.20` | `2.37` | — | `2.61` |
| Provider Calls (`offline_mocked`) | `0.09` | `0.12` | `0.18` | — | `0.20` |
| Total End-to-End Pipeline | `30.02` | `32.48` | `49.88` | `0.99` | `179.66` |

- **Request/Token Totals:** `total_tokens = 54769`, `total_prompt_tokens = 0`, `total_completion_tokens = 0`, `total_llm_requests = 21`, `total_llm_retries = 0`, `total_fallbacks = 0`.

### 4.6 F. Category Breakdown (`8` Categories, `4` Cases Each)

| Category | Passed | Recall@5 | MRR@5 | Completeness | Groundedness | p50 Total (ms) | Observed Case Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `ambiguous_incomplete` | `4/4` | — | — | `1.0000` | `1.0000` | `1.00` | Clean clarification behavior on genuinely underspecified prompts. |
| `direct_factual` | `2/4` | `0.5000` | `0.5000` | `0.5000` | `0.5000` | `2.20` | `BMK-DF-02`, `BMK-DF-04` hit Phase 7 false `clarification_required`. |
| `faq_guidance` | `2/4` | `0.8750` | `0.7083` | `1.0000` | `1.0000` | `43.73` | `BMK-FAQ-01`, `BMK-FAQ-04` hit false `contradictory_evidence`; `BMK-FAQ-03` missed `UPT-SUPPORT-002` in Top-5. |
| `internops` | `4/4` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `31.36` | Full Top-5 recall, completeness, and groundedness. |
| `multi_evidence` | `2/4` | `0.7500` | `1.0000` | `1.0000` | `1.0000` | `39.66` | `BMK-ME-01`, `BMK-ME-02`, `BMK-ME-03` scored `0.6667` Recall@5 (multi-chunk concentration crowded out 3rd record); `BMK-ME-02`, `BMK-ME-04` hit false `contradictory_evidence`. |
| `multi_step` | `2/4` | `0.5000` | `0.5000` | `0.5000` | `0.5000` | `1.74` | `BMK-MS-03`, `BMK-MS-04` hit Phase 7 false `clarification_required`. |
| `student_dashboard_internship` | `2/4` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `33.61` | `BMK-SD-02`, `BMK-SD-03` hit false `contradictory_evidence`. |
| `unanswerable` | `1/4` | — | — | `0.7500` | `0.7500` | `1.49` | `BMK-UN-01` returned `answered_with_limitations` instead of abstaining cleanly (`UPT-DISCOVER-004` / `UPT-STUDENT-SUBSCRIPTION-001` exceeded similarity floor); `BMK-UN-02`, `BMK-UN-03` returned `clarification_required` instead of `insufficient_evidence`. |

---

## 5. Proposed Quality Thresholds (`PROPOSED_PENDING_APPROVAL`)

| Metric | Proposed Target | Observed Baseline | Meets Proposed Target | Status |
| :--- | :---: | :---: | :---: | :--- |
| Retrieval `Recall@K` (`K=5`) | `>= 0.85` | `0.7708` | **No** | `PROPOSED_PENDING_APPROVAL` |
| Retrieval `MRR` | `>= 0.75` | `0.7847` | **Yes** | `PROPOSED_PENDING_APPROVAL` |
| Citation Validity | `>= 0.98` | `1.0` | **Yes** | `PROPOSED_PENDING_APPROVAL` |
| Abstention Correctness | `>= 0.90` | `0.875` | **No** | `PROPOSED_PENDING_APPROVAL` |
| Hallucination Indicator Rate | `<= 0.02` | `0.0` | **Yes** | `PROPOSED_PENDING_APPROVAL` |

---

## 6. Isolated Provider Evaluation & Deterministic Fault-Injection Results

### 6.1 Four-Slot Provider Comparison (`4` Fixed Answerable `ContextBundle` Samples, `offline_mocked`)

| Slot | Provider / Model | Error Rate | Completeness | Groundedness | Citation Validity | Citation Recall | p50 (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Slot 1 | `glm-4.5-flash` | `0.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.13` |
| Slot 2 | `baidu/ernie-5.5-flash-preview:free` | `0.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.11` |
| Slot 3 | `google/gemma-4-26b-a4b-it:free` | `0.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.15` |
| Slot 4 | `nvidia/nemotron-3.5-super-vl:free` | `0.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.12` |

> **Clarification:** In `offline_mocked` mode, this table verifies 4-slot router wiring, prompt formatting, JSON response schema parsing, and citation preservation cleanly across all four slots. Live comparative prose quality across Slots 1–4 was not executed here (available via explicit opt-in `--live`).

### 6.2 Deterministic Fault-Injection Suite (`5/5 PASS`)

| Scenario ID | Injected Fault Condition | Verified Outcome |
| :--- | :--- | :--- |
| `FAULT-EMPTY-CTX` | Empty retrieval context | Returned `insufficient_evidence` cleanly without fabrication. |
| `FAULT-MALFORMED-JSON` | Malformed provider JSON payload | Returned `generation_failed` cleanly without crash or hallucination. |
| `FAULT-FABRICATED-CITATION` | Unsupported inline `[C99]` marker in provider output | Stripped `[C99]` cleanly; returned `answered_with_limitations`. |
| `FAULT-4SLOT-CASCADE` | Slots 1–3 fail before Slot 4 succeeds | Cascaded cleanly (`selected_slot=4`, `fallback_count=3`, `answered_with_limitations`). |
| `FAULT-ALL-PROVIDERS-FAIL` | All 4 provider slots fail with secret in upstream error | Returned `generation_failed`, preserved sources (`DEF-05`), and redacted secret. |

---

## 7. Root-Cause Error Analysis & Observed Weaknesses

Evaluating all 68 records revealed real end-to-end defects that earlier small mocked fixtures masked:

1. **Over-Eager Phase 7 Clarification (`AMBIGUOUS_QUERY`) on Documented & Unanswerable Queries:**
   - **Affected Answerable Cases (`4`):** `BMK-DF-02` (Elite Pro Leaderboard), `BMK-DF-04` (My Ratings), `BMK-MS-03` (AI Mock Interviews), and `BMK-MS-04` (Active Sessions / signed-in devices) were short-circuited at Phase 7 with `clarification_required` and zero retrieved chunks, depressing `direct_factual` and `multi_step` Recall@5 (`0.5000`) and completeness (`0.5000`).
   - **Affected Unanswerable Cases (`2`):** `BMK-UN-02` and `BMK-UN-03` were routed to `clarification_required` rather than running retrieval and cleanly concluding `insufficient_evidence`.
   - **Impact:** Primary driver of `Recall@5 = 0.7708` missing the proposed `0.85` gate and contributes to missing expected citations (`8` cases).

2. **Unexpected Phase 9 `contradictory_evidence` Alerts (`6` Cases):**
   - **Affected Cases:** `BMK-SD-02`, `BMK-SD-03`, `BMK-FAQ-01`, `BMK-FAQ-04`, `BMK-ME-02`, `BMK-ME-04`.
   - **Observation:** Despite strong Top-5 retrieval (`Student Dashboard Recall@5 = 1.0000`, `FAQ Recall@5 = 0.8750`), Phase 9 raised false `contradictory_evidence` status across retrieved chunks, warranting a targeted follow-up review of remaining false-contradiction heuristics beyond Stage 2A `DEF-01`.

3. **Top-5 Multi-Chunk Concentration & Unranked Multi-Record Coverage:**
   - **Affected Cases:** `BMK-ME-01`, `BMK-ME-02`, `BMK-ME-03` (`Recall@5 = 0.6667`, missing the 3rd distinct record) and `BMK-FAQ-03` (missed `UPT-SUPPORT-002` in Top-5).
   - **Observation:** Multiple high-scoring chunks from one record consume Top-5 slots ahead of complementary distinct records, reducing multi-record recall and citation recall (`0.7708`).

4. **Tangential Weak-Evidence Admission on Unanswerable Prompts:**
   - **Affected Case:** `BMK-UN-01` (enterprise cancellation penalty).
   - **Observation:** Tangentially related records (`UPT-DISCOVER-004`, `UPT-STUDENT-SUBSCRIPTION-001`) cleared the similarity floor and yielded `answered_with_limitations` instead of `insufficient_evidence`, reducing `Unanswerable Handling Accuracy` to `0.8000` (`Abstention Accuracy = 0.8750`).

---

## 8. Stage 4 Automated Test Verification Summary

- `python -m pytest -p no:cacheprovider backend/tests/test_stage4_benchmark.py -v`: **`5 passed in 27.87s`**
  - Validates dataset schema + curated KB record cross-referencing, exact IR metric math, rubric/citation/hallucination scoring, all 5 fault-injection checks, and isolated full-KB reproducibility + JSON/Markdown/CSV artifact generation.
- `python -m pytest -p no:cacheprovider backend/tests/test_phase10_answer_generation.py -v`: `14/14` tests in that module passed inside an earlier Stage 4 telemetry verification run (`19 passed in 33.52s`).
- Live `.env`, `backend/storage/metadata.db`, `backend/storage/chroma` (`uptoskills_rag`, `uptoskills_kb_v0_4`), and [`uptoskills_collection.json`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/data/UpToSkills_Data_Collection/uptoskills_collection.json) were not altered during Stage 4 benchmarking.

---

## 9. Unresolved Gaps & Recommendations for Project-Lead Review (Pre-Stage 5)

1. **Tune Phase 7 query classifier scope/ambiguity boundaries** using real failed queries (`BMK-DF-02`, `BMK-DF-04`, `BMK-MS-03`, `BMK-MS-04`, `BMK-UN-02`, `BMK-UN-03`) so documented entity/feature names are not short-circuited as ambiguous.
2. **Inspect Phase 9 contradiction triggers** on `BMK-SD-02`, `BMK-SD-03`, `BMK-FAQ-01`, `BMK-FAQ-04`, `BMK-ME-02`, and `BMK-ME-04`.
3. **Add record-level diversity / per-record chunk cap** in Top-K selection so multi-evidence queries retrieve distinct source records cleanly.
4. **Tighten Phase 9 topic-relevance / abstention gating** for near-miss records (`BMK-UN-01`).
5. **Approve or adjust `PROPOSED_PENDING_APPROVAL` thresholds** and authorize an explicit bounded `--live` Stage 4 run once Phase 7/9 improvements are prioritized.
