# Phase 8 — Semantic Retrieval Engine & Uploaded-Document Ownership

The `backend/retrieval/` package implements **Phase 8** of the UpToSkills AI Assistant RAG pipeline, delivering access-controlled retrieval across user uploads (`uptoskills_rag`) and curated platform knowledge (`uptoskills_kb_v0_4`) ready for Phase 9 Evidence Evaluation & Context Building.

## Status Summary (Implemented vs. External Integration Pending)

| Capability | Status | Details |
|---|---|---|
| Query embedding reuse | **Implemented & Tested** | Reuses Phase 4 singleton `EmbeddingService` (`all-MiniLM-L6-v2`, `384` dims, L2 normalized) |
| SQLite ownership schema & migration | **Implemented & Tested** | Versioned idempotent migration adding `owner_user_id`, `session_id`, `visibility`, `schema_migrations`, and `uq_doc_owner_hash` |
| Owner-scoped concurrent dedup | **Implemented & Tested** | Replaces `INSERT OR REPLACE` with `ON CONFLICT(document_id) DO UPDATE`, explicit `BEGIN IMMEDIATE` claims, and per-`(owner, sha256_hash)` locking |
| Legacy vector & SQLite quarantine | **Implemented & Tested** | Ownerless legacy rows/vectors stay untouched on disk and excluded from retrieval & cross-user dedup |
| Uploaded-doc RAG (`Mode A`) | **Implemented & Tested** | Fail-closed `TrustedAuthContext` gate, SQLite allow-list verification, ChromaDB `$and` filters, and Python post-filter verification |
| Platform KB RAG (`Mode B`) | **Implemented & Tested** | Uses `uptoskills_kb_v0_4`, respects Phase 7 `domain`, `candidate_domains`, `candidate_record_ids`, `relation_kind`, `route_only`, and `interactions_pending` |
| Hybrid RAG (`Mode C`) | **Implemented & Tested** | Searches both collections independently, preserves raw distances & provenance, builds non-destructive RRF index (`1 / (60 + rank)`) |
| Production user auth (MongoDB/JWT) | **External Integration Pending** | Repository has no MongoDB user/session provider yet; `UnconfiguredAuthProvider` fails closed until wired in backend API middleware |

## Database Responsibilities & Collections

- **MongoDB** *(planned / external middleware)*: Application/operational data, users, sessions, and conversations. Must supply verified user/session identity to construct server-sealed `TrustedAuthContext`.
- **ChromaDB** (`backend/storage/chroma`):
  - `uptoskills_rag`: User-uploaded document chunks (`384`-d cosine distance). Newly ingested owned chunks carry `owner_user_id`, optional `session_id`, `visibility`, `document_id`, and `source_type='uploaded_document'`.
  - `uptoskills_kb_v0_4`: Curated Phase 6 knowledge base (`68` canonical records / `426` chunks, `384`-d cosine distance). Kept strictly separate and read-only during retrieval.
- **SQLite** (`backend/storage/metadata.db`): Authoritative ingestion tracking (`document_metadata`, `document_extraction`, `document_chunks`, `schema_migrations`).
- **Filesystem**: Original uploaded binaries (`backend/storage/uploads/`) and JSON transcripts (`backend/storage/transcripts/`).

## Ownership, Authorization & Legacy Quarantine Model

### 1. Trusted Authentication Contract (`backend/retrieval/auth.py`)
- `TrustedAuthContext` uses an internal `_server_sealed` flag (`PrivateAttr`) that can only be set by a trusted `AuthProvider` implementation (not JSON deserialization or `TrustedAuthContext.from_client_payload(...)`).
- Default `UnconfiguredAuthProvider` fails closed (`AuthenticationNotConfiguredError`) because no production MongoDB/JWT provider is integrated yet.
- `TestingAuthProvider` is gated exclusively for non-production test environments (`APP_ENV`/`RAG_ENV != production`).
- `RetrievalRequest` intentionally excludes `user_id`, `owner_user_id`, and `auth_verified` fields so clients cannot pass self-asserted identity.

### 2. SHA-256 Deduplication Strategy (Per-User Scoped)
- Decision: Deduplication is scoped **per-user** (`owner_user_id + sha256_hash`, where `owner_user_id IS NOT NULL`) via the partial unique index:
  ```sql
  CREATE UNIQUE INDEX IF NOT EXISTS uq_doc_owner_hash
  ON document_metadata(owner_user_id, sha256_hash)
  WHERE owner_user_id IS NOT NULL;
  ```
- Rationale: Different users uploading identical bytes create independent, isolated documents/vectors, whereas repeated or concurrent identical uploads by the same user atomically resolve via `MetadataManager.claim_document_atomic` + `BEGIN IMMEDIATE` without orphaned files or `INSERT OR REPLACE` data loss. Multiple quarantined legacy records (`owner_user_id IS NULL`) remain valid without colliding on the partial index.

### 3. Legacy Vector Quarantine & Controlled Migration
- Legacy rows in `document_metadata` keep `owner_user_id = NULL` automatically during schema migration; no owner is inferred or assigned.
- Legacy vectors in `uptoskills_rag` lacking `owner_user_id` (both existing unowned SQLite doc chunks and Chroma-only orphaned test vectors) are never deleted and are unreachable because uploaded-document retrieval requires both a SQLite `owner_user_id IS NOT NULL AND owner_user_id = ?` allow-list match and a Chroma `owner_user_id == auth.user_id` filter + Python post-filter verification.
- Any future backfill of a legacy document must happen only through an explicit administrative audit linking an existing `document_id` to a verified user ID and updating both SQLite and that document's Chroma chunk metadata together.

## Retrieval Scope Selection & Distance Metric

- **Metric:** Empirically verified on both `uptoskills_rag` and `uptoskills_kb_v0_4` as cosine distance (`similarity = 1.0 - distance`) on normalized 384-d `all-MiniLM-L6-v2` vectors (even where `collection.metadata` on `uptoskills_kb_v0_4` omitted `"hnsw:space"` after `modify()`).
- **Scopes (`backend/retrieval/scope.py`):**
  - `uploaded_documents`: explicit upload queries (`"Explain PCA from my uploaded notes."`) or targeted non-platform queries with `document_ids`.
  - `platform_knowledge_base`: UpToSkills/InternOps queries (respecting `needs_clarification=True`, `cross_product_comparison`, `cross_product_transition`, and `product_conflict`).
  - `hybrid`: queries combining upload signals with UpToSkills platform documentation (`"Compare my uploaded internship agreement with UpToSkills internship requirements."`).
  - Fail-closed behavior rejects missing/forged auth (`MISSING_AUTH_CONTEXT`), unauthorized `document_ids` (`UNAUTHORIZED_DOCUMENT`), empty queries (`EMPTY_QUERY`), invalid Phase 7 contracts (`INVALID_PHASE7_OUTPUT`), and unresolved ambiguity (`AMBIGUOUS_QUERY`) before retrieval.

## Phase 9 Interface (`RetrievalResult`)

`SemanticRetrievalEngine.retrieve(...)` returns a Pydantic `RetrievalResult` (and JSON-ready `.to_dict()`) containing:
- `uploaded_document_results`: ranked `UploadedChunkEvidence` objects (`collection`, `document_id`, `chunk_id`, `owner_user_id`, `content`, `distance`, `similarity`, `metadata`).
- `platform_results`: ranked `PlatformChunkEvidence` objects (`collection`, `record_id`, `chunk_id`, `verification_level`, `route_only`, `interactions_pending`, `limitations`, `content`, `distance`, `similarity`).
- `hybrid_merge_index`: Reciprocal Rank Fusion (`1 / (60 + rank)`) attribution list when `hybrid` executes.
- `partial_failure` and structured `errors` distinguishing empty successful results (`retrieval_success=True, total_results=0`) from branch outages or authorization failures (`retrieval_success=False`).

Phase 8 does **not** perform LLM answer synthesis or final context formatting (handled downstream in Phase 9/10).

## Phase 9 — Evidence Evaluation & Context Building

Phase 9 consumes a Phase 8 `RetrievalResult` through two deterministic-first modules without altering Phase 8 provenance or generating user-facing answers:

- **`EvidenceEvaluator` ([evidence_evaluator.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/retrieval/evidence_evaluator.py))**:
  - Scans untrusted chunks for prompt-injection directives ([_security.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/retrieval/_security.py)).
  - Runs deterministic query-overlap scoring, duplicate detection (suppressing identical/redundant same-source copies unless facts contradict), contradiction detection (numeric claims, polarity oppositions, `product_conflict`), and label classification (`HIGHLY_RELEVANT`, `RELEVANT`, `PARTIALLY_RELEVANT`, `IRRELEVANT`, `DUPLICATE`, `CONTRADICTORY`, `INSUFFICIENT`).
  - Never compares raw distances across `uptoskills_rag` and `uptoskills_kb_v0_4`; preserves `fusion_score`, `original_rank`, `original_similarity`, `original_distance`, `route_only`, `interactions_pending`, and `limitations`.
  - When LLM evaluation is enabled (`use_llm=True` or `RAG_PHASE9_ENABLE_LLM_EVALUATION=true`), invokes `backend/llm.FallbackLLMRouter` across the configured four-slot failover chain (`glm-4.5-flash` -> OpenRouter fallbacks `baidu/ernie-5.5-flash-preview:free`, `google/gemma-4-26b-a4b-it:free`, `nvidia/nemotron-3.5-super-vl:free`) inside `<untrusted_evidence>` boundaries, rejects hallucinated evidence IDs, and falls back gracefully to deterministic evidence in an explicit degraded failure state (`evaluation_success=False, degraded_mode=True`) if all configured models fail.
- **`ContextBuilder` ([context_builder.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/retrieval/context_builder.py))**:
  - Filters `IRRELEVANT`, deduplicates `DUPLICATE`, excludes `INSUFFICIENT`, retains `CONTRADICTORY` evidence alongside `ContradictionIndicator` records, enforces hybrid cross-source minimums so neither collection silences the other, applies sentence-boundary-safe token budgets, and returns `ContextBundle` (with `.to_dict()`, `CitationReference` map, `source_distribution`, `token_estimate`, and `ContextBuildMetrics`).

### Running Phase 9 Tests

Mocked automated tests (no real API calls or quota usage):

```powershell
python -m pytest -p no:cacheprovider backend/tests/test_phase9_evidence_and_context.py backend/tests/test_llm_fallback_router.py -v
```

Opt-in live smoke test (offline dry-run without `--live`; real calls only when `--live` is passed):

```powershell
python backend/scripts/phase9_live_smoke.py
python backend/scripts/phase9_live_smoke.py --live
```

## Configuration (`backend/config.py`)

- `RETRIEVAL_DEFAULT_TOP_K` (`RAG_RETRIEVAL_DEFAULT_TOP_K`, default `5`)
- `RETRIEVAL_MAX_TOP_K` (`RAG_RETRIEVAL_MAX_TOP_K`, default `20`)
- `UPLOADED_DOC_MIN_SIMILARITY` (`RAG_UPLOADED_MIN_SIMILARITY`, default `0.20` configurable override; default uploaded search preserves ranked Top-K hits cleanly unless `min_similarity_uploaded` is explicitly provided)
- `HYBRID_TOP_K_PER_SOURCE` (`RAG_HYBRID_TOP_K_PER_SOURCE`, default `4`)

## Known Limitations

1. When `backend.streamlit_app` is imported (for example during `test_streamlit_app.py`), top-level `get_pipeline()` instantiates `MetadataManager(db_path=METADATA_DB_PATH)`, applying the non-destructive idempotent schema migration (`version=2`) to live `backend/storage/metadata.db`; existing legacy rows keep `owner_user_id = NULL` quarantined without data loss, and both ChromaDB collections (`uptoskills_rag`, `uptoskills_kb_v0_4`) remain untouched.
2. Live `backend/streamlit_app.py` does not yet integrate user authentication and remains scoped as the Phase 1–5 local ingestion diagnostics interface.
3. Production MongoDB session/JWT token verification must implement `backend.retrieval.AuthProvider` and pass server-sealed `TrustedAuthContext` instances from authenticated API routes.
