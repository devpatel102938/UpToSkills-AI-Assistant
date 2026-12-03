# Phase 7 — Query Understanding & Domain Classification

The `backend/query/` package implements **Phase 7** of the UpToSkills AI Assistant RAG pipeline. It analyzes raw user queries before semantic retrieval (Phase 8) without invoking ChromaDB, embedding models, or LLMs.

## Responsibilities & Flow

```text
User Query
   │
   ▼
preprocess_query()          ── Preserves original_query, NFKC + whitespace cleanup, token view
   │
   ▼
IntentClassifier            ── Classifies navigation | information | procedural | support | unknown
   │
   ▼
DomainAndModuleClassifier   ── Classifies student_app | internops | ambiguous | conflict | OOD
   │                           Resolves canonical module/feature against Phase 6 JSON catalog
   ▼
compute_overall_confidence  ── Heuristic routing scores in [0.0, 1.0] + clarification evaluation
   │
   ▼
QueryAnalysisResult         ── Typed Pydantic contract for Phase 8 retrieval
```

## Key Design Decisions

1. **Read-Only Phase 6 JSON Grounding (`catalog.py`):**
   - `KnowledgeCatalog` reads `uptoskills_collection.json` directly via `backend.config.KB_SOURCE_PATH` (supporting `UPTOSKILLS_COLLECTION_JSON` / `RAG_KB_SOURCE_PATH` overrides).
   - Zero dependency on ChromaDB, `EmbeddingService`, or private Phase 6 helpers.
   - Tracks `verification_level` (`documented_ui` vs `route_only`) per record so `route_only` pages never expose fabricated internal features.
2. **Single Source of Truth (`backend/config.py`):**
   - All heuristic thresholds (`QUERY_MAX_LENGTH`, `QUERY_DOMAIN_CONFIDENCE_THRESHOLD`, `QUERY_INTENT_CONFIDENCE_THRESHOLD`, `QUERY_OVERALL_CONFIDENCE_THRESHOLD`, `QUERY_AMBIGUITY_MARGIN`, `QUERY_OUT_OF_DOMAIN_THRESHOLD`) are defined once in `backend/config.py` and read dynamically by `QueryConfig`.
3. **Heuristic Routing Scores (Not Calibrated Probabilities):**
   - `confidence`, `domain_confidence`, `intent_confidence`, and `module_confidence` are deterministic, explainable heuristic routing scores in `[0.0, 1.0]` derived from pattern matches and inter-domain score margins. They are **not** statistical probability estimates.
4. **Cross-Product Transitions, Comparisons, Ambiguity & Out-of-Domain Separation:**
   - **Documented Cross-Product Transitions** (`"How do I get to Intern Portal from the public website?"`): grounded in `product_relationships` (`UPT-DISCOVER-001` -> `INTERNOPS-PORTAL-001`), keeping `is_in_domain=True`, `needs_clarification=False`, `candidate_domains=['student_app', 'internops']`, and both canonical record IDs.
   - **Cross-Product Comparisons** (`"Compare Student Dashboard and InternOps Dashboard"`): preserve `candidate_record_ids` across both products with `needs_clarification=False`.
   - **Tasks & Shared Modules:** Tasks are grounded exclusively in `internops` (`INTERNOPS-TASKS-001`) without false Student App claims; shared components (`Skill Leagues panel`, `certificates`, `notifications`, `dashboard`, `profile`, `community`) clarify with accurate `candidate_domains` and `candidate_record_ids`.
   - **External-Product & Unrelated OOD Queries:** External tool queries lacking UpToSkills context (`"My tasks in Jira are blocked"`) and off-topic queries (`"What is the capital of Japan?"`) set `is_in_domain=False`, `domain=None`, `module=None`, `feature=None`, `candidate_record_ids=[]`, and `confidence=0.0`.
   - **Long Queries:** `preprocess_query` performs head+tail smart truncation so trailing questions are preserved while keeping `original_query` verbatim.

## Public Interface

```python
from backend.query import analyze_query, QueryUnderstandingEngine

result = analyze_query("Where can I see my assigned tasks in InternOps?")
payload = result.to_dict()
```

### Canonical Output Schema (`QueryAnalysisResult`)

| Field | Type | Description |
|---|---|---|
| `original_query` | `str` | Exact unmodified user input (`""` if `None`) |
| `normalized_query` | `str` | Normalized clean text preserving meaningful terms |
| `domain` | `'student_app' \| 'internops' \| None` | Resolved product identifier or `None` |
| `product_name` | `str \| None` | Human-readable product label when `domain` is set |
| `module` | `str \| None` | Canonical Phase 6 module identifier when known |
| `feature` | `str \| None` | Canonical granular feature identifier or `None` |
| `intent` | `'navigation' \| 'information' \| 'procedural' \| 'support' \| 'unknown'` | Classified user intent |
| `confidence` | `float` | Overall heuristic routing score `[0.0, 1.0]` |
| `domain_confidence` | `float` | Heuristic domain score `[0.0, 1.0]` |
| `intent_confidence` | `float` | Heuristic intent score `[0.0, 1.0]` |
| `module_confidence` | `float` | Heuristic module/feature score `[0.0, 1.0]` |
| `is_in_domain` | `bool` | Whether the query belongs to the UpToSkills domain |
| `is_valid_query` | `bool` | Whether preprocessing found valid searchable tokens |
| `needs_clarification` | `bool` | Whether clarification is needed before retrieval |
| `clarification_reason` | `str \| None` | Explanation when clarification is needed |
| `clarification_questions` | `list[str]` | Follow-up prompt candidates for UI/API layers |
| `candidate_domains` | `list[str]` | Plausible product domains during ambiguity/conflict |
| `candidate_record_ids` | `list[str]` | Matching Phase 6 canonical record IDs |
| `matched_record_route_only` | `bool \| None` | `True` when all matched Phase 6 records are `route_only` |
| `signals` | `dict[str, Any]` | Explainable rule hits and per-class heuristic scores |
