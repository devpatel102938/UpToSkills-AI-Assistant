# Stage 4 — RAG Benchmark & QA Methodology

> **Project:** UpToSkills AI Assistant RAG (`E:\RAG\UpToSkills-RAG-Ingestion-Pipeline-Clean`)<br>
> **Worktable Alignment:** Original Phase 14 (*RAG Evaluation & Testing*) — Stage 4 Benchmark QA<br>
> **Status:** Executed (`offline_mocked` isolated baseline); all numerical thresholds marked `PROPOSED_PENDING_APPROVAL`. Production readiness is **not** declared.

---

## 1. Purpose and Scope

Stage 4 establishes an objective, reproducible benchmark and QA framework to measure the actual end-to-end quality and operational behavior of the UpToSkills RAG system across retrieval, answer generation, citation faithfulness, abstention on unanswerable queries, latency, and four-slot LLM fallback reliability.

### Guardrails and Scope Boundaries

- **15-Phase Alignment:** Aligns strictly with existing **Phase 14 (RAG Evaluation & Testing)** without adding new implementation phases or initiating Stage 5 work.
- **No Metric Gaming:** Existing Phase 7 query understanding/classification and Phase 9 evidence evaluation/contradiction logic were **not** modified to inflate Stage 4 scores. Observed pipeline defects are measured and reported verbatim.
- **Zero Mutated Production State:** Benchmark execution uses an isolated temporary ChromaDB directory seeded solely in memory/temp storage via [`seed_isolated_full_kb`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/runner.py). Live `backend/storage/chroma` (`uptoskills_rag`, `uptoskills_kb_v0_4`), `backend/storage/metadata.db`, `.env`, and [`uptoskills_collection.json`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/data/UpToSkills_Data_Collection/uptoskills_collection.json) remain untouched.
- **Offline-First Safety:** Default benchmark and automated pytest execution runs strictly in `offline_mocked` mode with deterministic evidence-bound mock generation; live LLM evaluation is gated behind explicit opt-in (`--live`).

---

## 2. Reused Architecture & Minimal Pipeline Instrumentation

Rather than building a disconnected evaluation harness, Stage 4 executes directly against the production retrieval (`hybrid.py`), Phase 7 query understanding, Phase 9 evidence evaluation, context building, and Phase 10 answer generation orchestrator ([`backend/generation/orchestrator.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/orchestrator.py)).

To support per-stage latency and token telemetry without altering generation contracts, additive optional fields were introduced on `AnswerGenerationResult` ([`backend/generation/models.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/models.py), [`backend/generation/generator.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/generator.py), [`backend/generation/orchestrator.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/generation/orchestrator.py)):

- `stage_latencies_ms: Dict[str, float]`: Records per-stage timings (`query_understanding_ms`, `retrieval_ms`, `evidence_evaluation_ms`, `context_building_ms`, `generation_ms`, `provider_ms`, `total_pipeline_ms`).
- `token_usage: Dict[str, int]`: Propagates prompt, completion, and total token counts alongside request, retry, and fallback counters.

### Stage 4 Module Layout

| Module | Purpose |
| :--- | :--- |
| [`backend/eval/models.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/models.py) | Typed Pydantic contracts (`BenchmarkCase`, `BenchmarkDataset`, `RetrievalCaseMetrics`, `AnswerQualityMetrics`, `CitationQualityMetrics`, `PerformanceCaseMetrics`, `CaseEvaluationResult`, `LatencyStats`, aggregate summaries, `ThresholdProposal`, `FaultScenarioResult`, `ProviderSlotEvalResult`, `BenchmarkReport`). |
| [`backend/eval/benchmark_dataset.json`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/benchmark_dataset.json) | Versioned 32-case curated-KB dataset (`uptoskills_stage4_benchmark` `v1.0.0`). |
| [`backend/eval/dataset.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/dataset.py) | Schema loader and curated-KB record ID cross-validator (`load_benchmark_dataset`, `load_kb_record_inventory`). |
| [`backend/eval/metrics.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/metrics.py) | IR metrics, deterministic answer rubric (`evaluate_answer_quality`), citation evaluator (`evaluate_citation_quality`), reliability categorization, `p50`/`p95` latency stats, and `PROPOSED_PENDING_APPROVAL` threshold definitions. |
| [`backend/eval/provider_eval.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/provider_eval.py) | Isolated 4-slot provider evaluation (`evaluate_provider_slot`, `evaluate_all_provider_slots`), prompt-bound mock responder (`extract_prompt_citation_map`, `build_evidence_bound_mock_response`), and 5-scenario deterministic fault-injection suite (`run_reliability_fault_suite`). |
| [`backend/eval/reporter.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/reporter.py) | Deterministic JSON, Markdown, and CSV report generators (`render_markdown_report`, `write_benchmark_reports`). |
| [`backend/eval/runner.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/runner.py) | Isolated full-KB seeding (`seed_isolated_full_kb`) and end-to-end execution engine (`run_stage4_benchmark`). |
| [`backend/scripts/stage4_benchmark.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/scripts/stage4_benchmark.py) | CLI entry point (offline by default; supports `--provider-eval`, `--output-dir`, and opt-in `--live`). |
| [`backend/tests/test_stage4_benchmark.py`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/tests/test_stage4_benchmark.py) | Offline automated test suite validating dataset integrity, exact IR math, rubric/citation/hallucination scoring, 5 fault-injection checks, and full-KB reproducibility + report exports. |

---

## 3. Curated Knowledge Base & Versioned Benchmark Dataset

### 3.1 Knowledge Base Grounding

The isolated benchmark seeds the entire curated JSON corpus from [`uptoskills_collection.json`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/data/UpToSkills_Data_Collection/uptoskills_collection.json):

- **Total Curated Records:** `68` records chunked into `426` chunks inside an isolated temporary ChromaDB collection (`top_k = 5`).
- **Record Composition:**
  - `48` `documented_ui` records (`36` Student App, `12` InternOps)
  - `20` `route_only` records (`15` Student App, `5` InternOps)

[`load_benchmark_dataset`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/dataset.py) cross-checks every expected record reference in [`benchmark_dataset.json`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/benchmark_dataset.json) against [`load_kb_record_inventory`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/dataset.py) so invalid or non-existent KB IDs fail validation immediately. No facts, routes, or credentials were invented outside inspected records.

### 3.2 Dataset Structure (`uptoskills_stage4_benchmark` `v1.0.0`)

The dataset consists of **32 queries** evenly distributed across **8 categories** (**4 cases each**):

1. `direct_factual` (4 cases) — Direct single-record factual lookups on documented features/routes.
2. `multi_step` (4 cases) — Procedural UI/workflow navigation questions grounded in documented steps.
3. `student_dashboard_internship` (4 cases) — Student Dashboard and internship portal workflows (aligned with Stage 2A `DEF-02` regression checks).
4. `internops` (4 cases) — InternOps portal features and administrative routes.
5. `faq_guidance` (4 cases) — Support, FAQ, subscription, and user-guidance queries.
6. `ambiguous_incomplete` (4 cases) — Underspecified or ambiguous prompts expecting bounded clarification handling.
7. `unanswerable` (4 cases) — Out-of-scope or `route_only`/undocumented questions where grounded abstention (`insufficient_evidence`) is required rather than fabrication.
8. `multi_evidence` (4 cases) — Synthesis queries requiring multiple distinct KB records within Top-K.

- **Retrieval Metric Eligibility:** `24` answerable/route-only target cases carrying expected KB record IDs contribute to aggregate ranked retrieval metrics (`Precision@K`, `Recall@K`, `MRR@K`, `nDCG@K`); the remaining `8` cases (`ambiguous_incomplete` and `unanswerable`) are evaluated for abstention and scope-boundary accuracy.

---

## 4. Evaluation Dimensions and Metric Definitions

### 4.1 Retrieval Quality (Unique-Record Ranked Evaluation at Top-K, K=5)

Retrieval evaluation operates on deduplicated ranked KB record IDs returned within Top-5 so duplicate chunks from a single document do not artificially inflate Precision@K:

- **Precision@K:** Fraction of unique retrieved records in Top-K that belong to the expected ground-truth set.
- **Recall@K:** Fraction of expected ground-truth records retrieved in Top-K.
- **MRR@K (Mean Reciprocal Rank):** Mean across queries of `1 / rank` of the first relevant unique record in Top-K (`0` if none retrieved).
- **nDCG@K:** Normalized Discounted Cumulative Gain over the unique ranked record list within Top-K.
- **Relevant Evidence Retrieval Rate:** Share of retrieval-eligible queries retrieving at least one expected record in Top-K.
- **Full Recall Rate:** Share of retrieval-eligible queries retrieving **all** expected records in Top-K.
- **Selected Context Recall (Post-Phase 9):** Fraction of expected records that survive Phase 9 evidence filtering into the final `ContextBundle` passed to generation.

### 4.2 Answer Quality (`deterministic_reference_rubric`)

[`evaluate_answer_quality`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/metrics.py) computes a deterministic rubric without using an ungrounded LLM-as-judge:

- **Factual Correctness:** Alignment of generated answer claims/status against reference facts.
- **Completeness:** Coverage of expected answer key points or required abstention/clarification state.
- **Query Relevance:** Whether the pipeline addressed the user query in the expected mode instead of false short-circuiting or tangential fallback.
- **Groundedness:** Whether response claims remain supported by selected evidence (or clean abstention).
- **Hallucination Indicators (`hallucination_indicator_rate`):** Explicit flags when unsupported/fabricated citations or ungrounded claims appear despite missing evidence.
- **Abstention Accuracy:** Accuracy across boundary/unanswerable and ambiguous cases (`8` total abstention/boundary cases; `5` explicitly unanswerable cases tracked separately under reliability as well).
- **Composite Rubric Score:** Aggregate weighted score combining the rubric dimensions above.

### 4.3 Citation Quality

[`evaluate_citation_quality`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/metrics.py) verifies both structured citation metadata and inline `[C#]` markers in prose:

- **Citation Validity:** Fraction of emitted citations referencing legitimate `ContextBundle` evidence sources (`valid / total`).
- **Citation Precision:** Fraction of emitted citations mapped to expected ground-truth records (`precise / total`).
- **Mean Citation Recall:** Fraction of expected ground-truth records covered by emitted valid citations.
- **Inline Bracket Alignment:** Agreement between inline `[C#]` citations embedded in answer text and the structured citation list.
- **Missing Citations & Unsupported Citations:** Exact counts of cases omitting expected citations or emitting unsupported/hallucinated citation IDs.

### 4.4 Pipeline Reliability vs. Scope Short-Circuits

Stage 4 explicitly separates pipeline infrastructure failures from intentional guardrails and genuine logic defects:

- **Generation Success Rate:** Completion rate across target answerable cases (`24` target cases).
- **Retrieval Vector/Engine Failures:** ChromaDB or embedding/retrieval exceptions (distinguished cleanly from Phase 7 short-circuits).
- **Phase 7 Scope Short-Circuits:** Queries terminated at Phase 7 (`clarification_required` / out-of-domain), tracked separately so over-eager classification on answerable queries is directly visible.
- **Unexpected False Contradiction Statuses:** Answerable queries unexpectedly flagged as `contradictory_evidence` by Phase 9.
- **Unanswerable Handling Accuracy & Degraded Mode Rate:** Grounded abstention accuracy on unanswerable queries and rate of `generation_failed` / `degraded` responses.
- **Provider Error Category Counts & Fallback Rate:** Sanitized error counts by provider category and live fallback triggers.

### 4.5 Performance & Telemetry

Per-stage wall-clock latency (`mean`, `p50`, `p95`, `min`, `max` in milliseconds) is collected from `stage_latencies_ms` for:
`retrieval`, `evidence_evaluation`, `context_building`, `generation`, `provider_calls`, and `total_pipeline`, alongside token counts (`prompt`, `completion`, `total`), LLM requests, retries, and fallbacks.

> **Important Distinction (`offline_mocked` vs Live):** In `offline_mocked` mode, provider generation latencies reflect local in-memory deterministic execution (~0.1 ms) rather than upstream network/inference latency, and prompt/completion provider breakdown counters may report `0` while offline char/token accounting tracks `total_tokens`. True provider inference latency and live prose quality require opt-in `--live` execution.

---

## 5. Isolated Provider Evaluation & Deterministic Fault Injection

### 5.1 Four-Slot Provider Comparison (`evaluate_all_provider_slots`)

To evaluate router slots independently of retrieval variance, [`evaluate_all_provider_slots`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/eval/provider_eval.py) pins each configured slot against **fixed non-empty `ContextBundle` samples** (4 answerable samples):

1. **Slot 1 (Primary):** Z.AI — `glm-4.5-flash`
2. **Slot 2 (Fallback):** OpenRouter — `baidu/ernie-5.5-flash-preview:free`
3. **Slot 3 (Fallback):** OpenRouter — `google/gemma-4-26b-a4b-it:free`
4. **Slot 4 (Fallback):** OpenRouter — `nvidia/nemotron-3.5-super-vl:free`

In `offline_mocked` mode, `extract_prompt_citation_map` and `build_evidence_bound_mock_response` exercise real prompt rendering, schema validation, and citation extraction contracts without making external API calls.

### 5.2 Deterministic Fault-Injection Suite (`run_reliability_fault_suite`)

Five targeted fault-injection scenarios test guardrails and recovery under adverse runtime conditions:

1. `FAULT-EMPTY-CTX` — Verifies empty context triggers clean `insufficient_evidence` abstention without fabrication.
2. `FAULT-MALFORMED-JSON` — Verifies malformed/unparseable provider JSON safely degrades to `generation_failed` rather than crashing or hallucinating.
3. `FAULT-FABRICATED-CITATION` — Verifies fabricated inline citations (e.g., `[C99]`) are stripped and flagged (`answered_with_limitations`).
4. `FAULT-4SLOT-CASCADE` — Verifies cascading fallback through failed Slots 1–3 succeeds cleanly on Slot 4 (`selected_slot=4`, `fallback_count=3`, `answered_with_limitations`).
5. `FAULT-ALL-PROVIDERS-FAIL` — Verifies total 4-slot failure returns `generation_failed`, preserves retrieved source references (`DEF-05`), and redacts credentials/secrets from logs and error outputs.

---

## 6. Proposed Quality Thresholds (`PROPOSED_PENDING_APPROVAL`)

All numeric quality gates emitted in Stage 4 carry explicit `PROPOSED_PENDING_APPROVAL` governance status and are **not** binding production acceptance gates until reviewed and approved by the project lead:

| Metric | Proposed Target | Governance Status |
| :--- | :--- | :--- |
| Retrieval `Recall@K` (`K=5`) | `>= 0.85` | `PROPOSED_PENDING_APPROVAL` |
| Retrieval `MRR` | `>= 0.75` | `PROPOSED_PENDING_APPROVAL` |
| Citation Validity | `>= 0.98` | `PROPOSED_PENDING_APPROVAL` |
| Abstention Correctness | `>= 0.90` | `PROPOSED_PENDING_APPROVAL` |
| Hallucination Indicator Rate | `<= 0.02` | `PROPOSED_PENDING_APPROVAL` |

---

## 7. Reproducible Execution Commands

### Standard Offline Benchmark + Provider Eval + Report Export

```powershell
python backend/scripts/stage4_benchmark.py --provider-eval --output-dir docs/audit/stage4_artifacts
```

Generated artifacts:
- [`stage4_benchmark_report.json`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/docs/audit/stage4_artifacts/stage4_benchmark_report.json)
- [`stage4_benchmark_report.md`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/docs/audit/stage4_artifacts/stage4_benchmark_report.md)
- [`stage4_benchmark_cases.csv`](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/docs/audit/stage4_artifacts/stage4_benchmark_cases.csv)

### Stage 4 Automated Unit & Integration Tests

```powershell
python -m pytest -p no:cacheprovider backend/tests/test_stage4_benchmark.py -v
```

### Opt-In Bounded Live Provider Run (Not Executed Automatically)

```powershell
python backend/scripts/stage4_benchmark.py --live --provider-eval --output-dir docs/audit/stage4_artifacts
```
