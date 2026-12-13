# Backend Module

Server-side functionality, API services, database integration, and backend business logic for UptoSkills.

## Guidelines
- All server-side endpoints, authentication, database models, and background tasks reside under `backend/`.
- Maintain strict separation from the `frontend/` codebase.

## RAG Ingestion Pipeline

The `backend/ingestion` package implements the enterprise RAG ingestion pipeline:
- **`FileValidator` (`backend/ingestion/validator.py`)**: Format & extension checks across Documents, Images, Videos, and Audio (`.mp3`, `.wav`, `.m4a`, `.aac`, `.ogg`, `.flac`), configurable category size limits, empty & corrupted file detection, magic bytes/signature verification, and safe filename sanitization.
- **`StorageManager` (`backend/ingestion/storage.py`)**: Generates unique document IDs (`doc_<uuid>`), routes files to categorized directories (`documents/`, `images/`, `videos/`, `audio/`), prevents accidental overwrites, and maintains persistent storage including transcript JSON exports.
- **`MetadataManager` (`backend/ingestion/metadata.py`)**: SQLite-backed indexed store for document tracking, instant SHA-256 duplicate detection, category filtering, search, and storage diagnostics. Houses `document_metadata` and `document_extraction` tables.
- **`TextExtractor` (`backend/ingestion/text_extractor.py`)**: Structured text extraction for PDF (PyMuPDF), DOCX (python-docx, 3D table structure), and TXT files.
- **`AudioTranscriber` (`backend/ingestion/audio_transcriber.py`)**: Speech-to-Text transcription via faster-whisper, FFmpeg preprocessing (resampling/conversion to 16kHz mono WAV), timestamped segmented transcript generation, and reusable video-audio extraction utilities.
- **`IngestionPipeline` (`backend/ingestion/pipeline.py`)**: Orchestrator coordinating validation, deduplication, storage, text extraction, audio transcription, and persistent metadata recording.

## Query Understanding (Phase 7)

The `backend/query` package implements Phase 7 query understanding before Phase 8 semantic retrieval:
- **`preprocess_query` (`backend/query/preprocessor.py`)**: Preserves original queries, applies NFKC and whitespace normalization, and detects invalid/empty input.
- **`KnowledgeCatalog` (`backend/query/catalog.py`)**: Reads canonical Phase 6 product, module, alias, and `route_only` metadata directly from `data/UpToSkills_Data_Collection/uptoskills_collection.json`.
- **`IntentClassifier` & `DomainAndModuleClassifier` (`backend/query/classifier.py`)**: Perform explainable intent classification, Student App vs. InternOps domain routing, module/feature matching, ambiguity/conflict detection, and out-of-domain filtering using single-source thresholds in `backend/config.py`.
- **`QueryUnderstandingEngine` (`backend/query/understanding.py`)**: Exposes `analyze_query()` returning `QueryAnalysisResult` (see `backend/query/README.md`).

## Semantic Retrieval & Ownership Engine (Phase 8)

The `backend/retrieval` package implements Phase 8 multi-source retrieval and uploaded-document isolation (see `backend/retrieval/README.md`):
- **`TrustedAuthContext` & `AuthProvider` (`backend/retrieval/auth.py`)**: Fail-closed server-sealed authorization contract (MongoDB/JWT provider integration pending).
- **`QueryEmbeddingService` (`backend/retrieval/embeddings.py`)**: Reuses Phase 4 `all-MiniLM-L6-v2` (384 dimensions, normalized) without duplicating model weights.
- **`UploadedDocumentRetriever`, `PlatformKBRetriever`, `SemanticRetrievalEngine` (`backend/retrieval/uploaded.py`, `platform_kb.py`, `hybrid.py`)**: Implements Mode A (`uploaded_documents`), Mode B (`platform_knowledge_base`), and Mode C (`hybrid`) over separate ChromaDB collections (`uptoskills_rag`, `uptoskills_kb_v0_4`) while enforcing strict owner isolation and legacy vector quarantine.

## Evidence Evaluation, Context Building & LLM Routing (Phase 9)

- **`EvidenceEvaluator` & `ContextBuilder` (`backend/retrieval/evidence_evaluator.py`, `context_builder.py`)**: Evaluates Phase 8 retrieval hits for relevance, duplicates, contradictions, and prompt injections before building budgeted, citation-mapped `ContextBundle` objects (see `backend/retrieval/README.md`).
- **`FallbackLLMRouter` (`backend/llm/`)**: Supports four configurable model slots (`nvidia/nemotron-3.5-super-vl:free`, `nvidia/nemotron-3.5-lightning:free`, `inclusionai/ling-3.2-flash:free`, and `particle-ai/particle-1:free` via `openai_compatible` sharing `OPENROUTER_API_KEY` and `https://openrouter.ai/api/v1`) with configurable priority failover, bounded jittered retries, cooldown/circuit breakers, and credential redaction (see `backend/llm/README.md`).

## Grounded Answer Generation & Response Orchestration (Phase 10)

- **`PromptManager`, `ResponseValidator`, `AnswerGenerator`, `RAGPipelineOrchestrator` (`backend/generation/`)**: Orchestrates `QueryAnalysisResult -> RetrievalResult -> EvidenceEvaluationResult -> ContextBundle -> AnswerGenerationResult`, enforcing strict citation allow-list validation, prompt-injection defense, `route_only` honesty, contradiction disclosure, abstention on insufficient/empty evidence, and multi-slot failover (see `backend/generation/README.md`).

## Optional PostgreSQL + pgvector Backend (Cutover & Operations)

ChromaDB (`uptoskills_kb_v0_4`, `uptoskills_rag`) + SQLite (`metadata.db`) remain the default local persistence backend (`RAG_STORAGE_BACKEND=chroma_sqlite`). When preparing PostgreSQL `17+` + `pgvector` deployment or CI verification, see:

- **PostgreSQL Architecture, Provisioning & Runtime Lifecycle:** [`backend/storage/README.md`](storage/README.md)
- **ChromaDB/SQLite -> PostgreSQL Migration Instructions:** [`backend/storage/README.md`](storage/README.md#3-migration-runbook-chromadb--sqlite---postgresql--pgvector)
- **Backup, Disaster Recovery & Rollback Runbook:** [`docs/operations/POSTGRESQL_BACKUP_AND_RESTORE.md`](../docs/operations/POSTGRESQL_BACKUP_AND_RESTORE.md)
- **Runtime Configuration & Dependency Constraints:** [`env.example`](../env.example) and [`backend/constraints.txt`](constraints.txt)
- **GitHub Actions PostgreSQL CI Workflow:** [`.github/workflows/postgres-ci.yml`](../.github/workflows/postgres-ci.yml)

### Running the Streamlit Interface
To test and inspect the ingestion pipeline interactively:
```bash
python -m streamlit run backend/streamlit_app.py
```

### Running Tests
Execute unit and integration test suite:
```bash
python -m pytest backend/tests -v
```
