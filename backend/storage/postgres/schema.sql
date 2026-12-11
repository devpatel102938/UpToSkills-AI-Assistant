-- ============================================================================
-- UpToSkills RAG Pipeline — PostgreSQL + pgvector Schema
-- Schema Name : rag (isolated from Node backend `public` application tables)
-- Target      : PostgreSQL 14+ with pgvector extension
-- Embeddings  : sentence-transformers/all-MiniLM-L6-v2 (verified dim = 384)
-- Distance    : cosine distance (<=>, matching ChromaDB hnsw:space = cosine)
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS vector;

CREATE SCHEMA IF NOT EXISTS rag;

-- ----------------------------------------------------------------------------
-- 1. Schema migration version tracking (replaces SQLite schema_migrations)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS rag.schema_migrations (
    version INTEGER PRIMARY KEY,
    description TEXT NOT NULL,
    checksum TEXT NOT NULL DEFAULT '',
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ----------------------------------------------------------------------------
-- 2. Uploaded / ingested documents metadata (replaces SQLite document_metadata)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS rag.documents (
    document_id TEXT PRIMARY KEY,
    original_filename TEXT NOT NULL,
    safe_filename TEXT NOT NULL,
    category TEXT NOT NULL CHECK (category IN ('documents', 'images', 'videos', 'audio', 'other')),
    file_type TEXT NOT NULL DEFAULT '',
    mime_type TEXT NOT NULL DEFAULT 'application/octet-stream',
    file_size_bytes BIGINT NOT NULL DEFAULT 0 CHECK (file_size_bytes >= 0),
    sha256_hash TEXT NOT NULL,
    storage_path TEXT NOT NULL DEFAULT '',
    upload_timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    status TEXT NOT NULL DEFAULT 'stored',
    extraction_status TEXT NOT NULL DEFAULT 'not_applicable',
    source_type TEXT NOT NULL DEFAULT 'uploaded_document',
    title TEXT NOT NULL DEFAULT '',
    source_url TEXT,
    owner_user_id TEXT,
    session_id TEXT,
    visibility TEXT NOT NULL DEFAULT 'private'
        CHECK (visibility IN ('private', 'shared', 'public', 'internops', 'quarantined')),
    document_version INTEGER NOT NULL DEFAULT 1 CHECK (document_version >= 1),
    is_orphan BOOLEAN NOT NULL DEFAULT FALSE,
    last_error TEXT,
    retry_count INTEGER NOT NULL DEFAULT 0 CHECK (retry_count >= 0),
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Preserves Phase 8 partial unique constraint for per-owner SHA-256 deduplication
CREATE UNIQUE INDEX IF NOT EXISTS uq_rag_doc_owner_hash
    ON rag.documents (owner_user_id, sha256_hash)
    WHERE owner_user_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_rag_docs_hash ON rag.documents (sha256_hash);
CREATE INDEX IF NOT EXISTS idx_rag_docs_cat ON rag.documents (category);
CREATE INDEX IF NOT EXISTS idx_rag_docs_owner ON rag.documents (owner_user_id);
CREATE INDEX IF NOT EXISTS idx_rag_docs_owner_hash ON rag.documents (owner_user_id, sha256_hash);
CREATE INDEX IF NOT EXISTS idx_rag_docs_owner_session ON rag.documents (owner_user_id, session_id);
CREATE INDEX IF NOT EXISTS idx_rag_docs_status ON rag.documents (status);
CREATE INDEX IF NOT EXISTS idx_rag_docs_upload_ts ON rag.documents (upload_timestamp DESC);

-- ----------------------------------------------------------------------------
-- 3. Extracted text payloads (replaces SQLite document_extraction)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS rag.document_extractions (
    document_id TEXT PRIMARY KEY REFERENCES rag.documents(document_id) ON DELETE CASCADE,
    file_type TEXT NOT NULL DEFAULT '',
    raw_text TEXT NOT NULL DEFAULT '',
    char_count INTEGER NOT NULL DEFAULT 0 CHECK (char_count >= 0),
    word_count INTEGER NOT NULL DEFAULT 0 CHECK (word_count >= 0),
    page_count INTEGER NOT NULL DEFAULT 0 CHECK (page_count >= 0),
    extraction_status TEXT NOT NULL DEFAULT 'success',
    extracted_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    payload_json JSONB,
    error_message TEXT
);

CREATE INDEX IF NOT EXISTS idx_rag_ext_status ON rag.document_extractions (extraction_status);

-- ----------------------------------------------------------------------------
-- 4. Uploaded document chunks + pgvector embeddings
--    Unifies SQLite `document_chunks` and ChromaDB `uptoskills_rag`.
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS rag.document_chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES rag.documents(document_id) ON DELETE CASCADE,
    collection_name TEXT NOT NULL DEFAULT 'uptoskills_rag',
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    total_chunks INTEGER NOT NULL DEFAULT 1 CHECK (total_chunks >= 1),
    text TEXT NOT NULL,
    text_sha256 TEXT NOT NULL DEFAULT '',
    page_number INTEGER NOT NULL DEFAULT 0,
    estimated_tokens INTEGER NOT NULL DEFAULT 0 CHECK (estimated_tokens >= 0),
    category TEXT NOT NULL DEFAULT 'documents',
    file_type TEXT NOT NULL DEFAULT '',
    filename TEXT NOT NULL DEFAULT '',
    source_type TEXT NOT NULL DEFAULT 'uploaded_document',
    owner_user_id TEXT,
    session_id TEXT,
    visibility TEXT NOT NULL DEFAULT 'private',
    document_version INTEGER NOT NULL DEFAULT 1 CHECK (document_version >= 1),
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(384),
    embedding_model TEXT NOT NULL DEFAULT 'all-MiniLM-L6-v2',
    embedding_dimension INTEGER NOT NULL DEFAULT 384 CHECK (embedding_dimension = 384),
    distance_metric TEXT NOT NULL DEFAULT 'cosine' CHECK (distance_metric = 'cosine'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_rag_doc_chunks_doc_idx
    ON rag.document_chunks (collection_name, document_id, chunk_index ASC);
CREATE INDEX IF NOT EXISTS idx_rag_doc_chunks_owner_scope
    ON rag.document_chunks (collection_name, owner_user_id, source_type, document_id);
CREATE INDEX IF NOT EXISTS idx_rag_doc_chunks_session
    ON rag.document_chunks (owner_user_id, session_id)
    WHERE session_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_rag_doc_chunks_meta_gin
    ON rag.document_chunks USING GIN (metadata_json jsonb_path_ops);

-- ----------------------------------------------------------------------------
-- 5. Quarantine table for legacy ChromaDB orphan vectors lacking SQLite parent
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS rag.orphan_legacy_vectors (
    chunk_id TEXT PRIMARY KEY,
    source_collection TEXT NOT NULL DEFAULT 'uptoskills_rag',
    document_id TEXT,
    filename TEXT NOT NULL DEFAULT '',
    file_type TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL DEFAULT 'documents',
    text TEXT NOT NULL DEFAULT '',
    text_sha256 TEXT NOT NULL DEFAULT '',
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(384) NOT NULL,
    embedding_model TEXT NOT NULL DEFAULT 'all-MiniLM-L6-v2',
    embedding_dimension INTEGER NOT NULL DEFAULT 384 CHECK (embedding_dimension = 384),
    quarantine_reason TEXT NOT NULL DEFAULT 'orphaned_no_sqlite_metadata',
    migrated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_rag_orphan_doc_id
    ON rag.orphan_legacy_vectors (source_collection, document_id);

-- ----------------------------------------------------------------------------
-- 6. Curated Platform Knowledge Base Records & Chunks (`uptoskills_kb_v0_4`)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS rag.kb_records (
    record_id TEXT PRIMARY KEY,
    collection_name TEXT NOT NULL DEFAULT 'uptoskills_kb_v0_4',
    product_id TEXT NOT NULL DEFAULT '',
    product_key TEXT NOT NULL CHECK (product_key IN ('student_app', 'internops')),
    product_name TEXT NOT NULL DEFAULT '',
    record_title TEXT NOT NULL DEFAULT '',
    source_url TEXT,
    status TEXT NOT NULL DEFAULT '',
    verification_level TEXT NOT NULL DEFAULT 'route_only',
    route_only BOOLEAN NOT NULL DEFAULT TRUE,
    interactions_pending BOOLEAN NOT NULL DEFAULT TRUE,
    privacy_checked BOOLEAN NOT NULL DEFAULT FALSE,
    unverified_summary TEXT NOT NULL DEFAULT '',
    inspected_on TEXT NOT NULL DEFAULT '',
    kb_version TEXT NOT NULL DEFAULT '0.4',
    source_sha256 TEXT NOT NULL DEFAULT '',
    chunk_count INTEGER NOT NULL DEFAULT 0 CHECK (chunk_count >= 0),
    record_version INTEGER NOT NULL DEFAULT 1 CHECK (record_version >= 1),
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_rag_kb_records_product
    ON rag.kb_records (collection_name, product_key);

CREATE TABLE IF NOT EXISTS rag.kb_chunks (
    chunk_id TEXT PRIMARY KEY,
    record_id TEXT NOT NULL REFERENCES rag.kb_records(record_id) ON DELETE CASCADE,
    collection_name TEXT NOT NULL DEFAULT 'uptoskills_kb_v0_4',
    chunk_index INTEGER NOT NULL DEFAULT 0 CHECK (chunk_index >= 0),
    chunks_in_record INTEGER NOT NULL DEFAULT 1 CHECK (chunks_in_record >= 1),
    product_id TEXT NOT NULL DEFAULT '',
    product_key TEXT NOT NULL CHECK (product_key IN ('student_app', 'internops')),
    product_name TEXT NOT NULL DEFAULT '',
    record_title TEXT NOT NULL DEFAULT '',
    section TEXT NOT NULL DEFAULT '',
    section_type TEXT NOT NULL DEFAULT '',
    source_url TEXT,
    status TEXT NOT NULL DEFAULT '',
    verification_level TEXT NOT NULL DEFAULT 'route_only',
    route_only BOOLEAN NOT NULL DEFAULT TRUE,
    interactions_pending BOOLEAN NOT NULL DEFAULT TRUE,
    privacy_checked BOOLEAN NOT NULL DEFAULT FALSE,
    kb_version TEXT NOT NULL DEFAULT '0.4',
    unverified_summary TEXT NOT NULL DEFAULT '',
    inspected_on TEXT NOT NULL DEFAULT '',
    estimated_tokens INTEGER NOT NULL DEFAULT 0 CHECK (estimated_tokens >= 0),
    text TEXT NOT NULL,
    text_sha256 TEXT NOT NULL DEFAULT '',
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(384) NOT NULL,
    embedding_model TEXT NOT NULL DEFAULT 'all-MiniLM-L6-v2',
    embedding_dimension INTEGER NOT NULL DEFAULT 384 CHECK (embedding_dimension = 384),
    distance_metric TEXT NOT NULL DEFAULT 'cosine' CHECK (distance_metric = 'cosine'),
    record_version INTEGER NOT NULL DEFAULT 1 CHECK (record_version >= 1),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_rag_kb_chunks_col_prod_rec
    ON rag.kb_chunks (collection_name, product_key, record_id, chunk_index ASC);
CREATE INDEX IF NOT EXISTS idx_rag_kb_chunks_record
    ON rag.kb_chunks (collection_name, record_id);
CREATE INDEX IF NOT EXISTS idx_rag_kb_chunks_meta_gin
    ON rag.kb_chunks USING GIN (metadata_json jsonb_path_ops);

CREATE TABLE IF NOT EXISTS rag.kb_collection_manifests (
    collection_name TEXT PRIMARY KEY,
    kb_version TEXT NOT NULL DEFAULT '0.4',
    embedding_model TEXT NOT NULL DEFAULT 'all-MiniLM-L6-v2',
    embedding_dimension INTEGER NOT NULL DEFAULT 384 CHECK (embedding_dimension = 384),
    source_sha256 TEXT NOT NULL DEFAULT '',
    records_indexed INTEGER NOT NULL DEFAULT 0,
    records_by_product JSONB NOT NULL DEFAULT '{}'::jsonb,
    indexed_records_by_product JSONB NOT NULL DEFAULT '{}'::jsonb,
    chunks_indexed INTEGER NOT NULL DEFAULT 0,
    built_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    manifest_json JSONB NOT NULL DEFAULT '{}'::jsonb
);

-- ----------------------------------------------------------------------------
-- 7. W1.2a Isolated Live Official Website Snapshot Cache (never enters KB/uploads)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS rag.web_cache_entries (
    canonical_url TEXT PRIMARY KEY,
    hostname TEXT NOT NULL,
    page_title TEXT NOT NULL DEFAULT '',
    extracted_text TEXT NOT NULL DEFAULT '',
    chunks_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    content_sha256 TEXT NOT NULL DEFAULT '',
    published_at TIMESTAMPTZ,
    etag TEXT,
    last_modified TEXT,
    fetched_at TIMESTAMPTZ NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    http_status INTEGER NOT NULL,
    validation_status TEXT NOT NULL,
    ttl_category TEXT NOT NULL DEFAULT 'static' CHECK (ttl_category IN ('static', 'events', 'latest')),
    source_metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_rag_web_cache_host ON rag.web_cache_entries (hostname);
CREATE INDEX IF NOT EXISTS idx_rag_web_cache_expires ON rag.web_cache_entries (expires_at);

-- ----------------------------------------------------------------------------
-- 8. Repeatable Data Migration State & Parity Checkpoints
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS rag.migration_checkpoints (
    migration_run_id TEXT NOT NULL,
    source_collection TEXT NOT NULL,
    batch_index INTEGER NOT NULL CHECK (batch_index >= 0),
    chunk_count INTEGER NOT NULL CHECK (chunk_count >= 0),
    batch_sha256 TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL CHECK (status IN ('started', 'completed', 'failed')),
    error_message TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (migration_run_id, source_collection, batch_index)
);

INSERT INTO rag.schema_migrations (version, description)
VALUES
    (1, 'Baseline PostgreSQL + pgvector schema for rag documents, extractions, chunks, kb_records, kb_chunks, orphan quarantine, web_cache, and migration checkpoints')
ON CONFLICT (version) DO NOTHING;
