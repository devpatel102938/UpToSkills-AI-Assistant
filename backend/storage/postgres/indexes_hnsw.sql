-- ============================================================================
-- Optional Approximate Nearest Neighbor (HNSW) Indexes for pgvector
-- ============================================================================
-- NOTE: For the initial dataset size (~426 KB chunks + ~36 uploaded chunks),
-- PostgreSQL sequential exact cosine search (<=>) guarantees 100% Top-K recall
-- parity with ChromaDB without ANN approximation variance and executes in <5 ms.
--
-- Apply this file ONLY after exact-search retrieval parity benchmarks pass and
-- dataset scale warrants ANN indexing (typically >5,000-10,000 chunks).
-- Cosine distance operator class `vector_cosine_ops` matches ChromaDB `hnsw:space=cosine`.
-- Parameters: m=16, ef_construction=100 mirror the inspected Chroma HNSW config.
-- Query-time recall tuning: SET LOCAL hnsw.ef_search = 100;
-- With selective scalar filters (product_key / owner_user_id), enable iterative
-- scan on pgvector 0.8+ (SET LOCAL hnsw.iterative_scan = relaxed_order;) to prevent
-- filtered under-filling.
-- ============================================================================

CREATE INDEX IF NOT EXISTS idx_rag_kb_chunks_hnsw_cosine
    ON rag.kb_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 100);

CREATE INDEX IF NOT EXISTS idx_rag_doc_chunks_hnsw_cosine
    ON rag.document_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 100);
