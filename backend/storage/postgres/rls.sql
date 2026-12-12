-- ============================================================================
-- Defense-in-Depth Row-Level Security (RLS) Policies for `rag` Schema
-- ============================================================================
-- SECURITY ARCHITECTURE NOTES:
-- 1. Primary enforcement remains Python server-side TrustedAuthContext +
--    explicit parameterized filters + fail-closed post-filters.
-- 2. Only server-verified transactions in `PostgresConnectionManager.transaction()`
--    set transaction-local GUCs (`is_local=true`):
--      SELECT set_config('app.current_user_id', '<verified_user_id>', true);
--      SELECT set_config('app.auth_verified', 'true', true);
--      SELECT set_config('app.auth_scope', '<internops|public>', true);
--      SELECT set_config('app.auth_roles', '<comma_separated_roles>', true);
--      SELECT set_config('app.tenant_id', '<tenant_id_or_empty>', true);
--    Never populate session settings from browser headers or client JSON.
-- 3. `FORCE ROW LEVEL SECURITY` ensures even non-superuser table owners are
--    evaluated against RLS. Dedicated migration/KB indexing runs as role
--    `uptoskills_rag_migrator` (verified via pg_has_role(CURRENT_USER, ...)),
--    which cannot be spoofed via session GUCs.
-- 4. Test real RLS enforcement ONLY using a `NOSUPERUSER NOBYPASSRLS` application
--    role (`uptoskills_rag_app`), never a PostgreSQL superuser.
-- ============================================================================

ALTER TABLE rag.documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE rag.documents FORCE ROW LEVEL SECURITY;

ALTER TABLE rag.document_extractions ENABLE ROW LEVEL SECURITY;
ALTER TABLE rag.document_extractions FORCE ROW LEVEL SECURITY;

ALTER TABLE rag.document_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE rag.document_chunks FORCE ROW LEVEL SECURITY;

ALTER TABLE rag.orphan_legacy_vectors ENABLE ROW LEVEL SECURITY;
ALTER TABLE rag.orphan_legacy_vectors FORCE ROW LEVEL SECURITY;

ALTER TABLE rag.kb_records ENABLE ROW LEVEL SECURITY;
ALTER TABLE rag.kb_records FORCE ROW LEVEL SECURITY;

ALTER TABLE rag.kb_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE rag.kb_chunks FORCE ROW LEVEL SECURITY;

-- ----------------------------------------------------------------------------
-- 1. Uploaded document ownership isolation (`rag.documents`)
-- ----------------------------------------------------------------------------
DROP POLICY IF EXISTS p_rag_docs_owner_isolation ON rag.documents;
CREATE POLICY p_rag_docs_owner_isolation ON rag.documents
    FOR ALL
    USING (
        (
            current_setting('app.auth_verified', true) = 'true'
            AND NULLIF(btrim(current_setting('app.current_user_id', true)), '') IS NOT NULL
            AND owner_user_id IS NOT NULL
            AND owner_user_id = current_setting('app.current_user_id', true)
            AND visibility <> 'quarantined'
            AND is_orphan = FALSE
        )
        OR EXISTS (
            SELECT 1 FROM pg_roles r
            WHERE r.rolname = 'uptoskills_rag_migrator'
              AND pg_has_role(CURRENT_USER, r.oid, 'member')
        )
    )
    WITH CHECK (
        (
            current_setting('app.auth_verified', true) = 'true'
            AND NULLIF(btrim(current_setting('app.current_user_id', true)), '') IS NOT NULL
            AND owner_user_id IS NOT NULL
            AND owner_user_id = current_setting('app.current_user_id', true)
            AND visibility <> 'quarantined'
            AND is_orphan = FALSE
        )
        OR EXISTS (
            SELECT 1 FROM pg_roles r
            WHERE r.rolname = 'uptoskills_rag_migrator'
              AND pg_has_role(CURRENT_USER, r.oid, 'member')
        )
    );

-- ----------------------------------------------------------------------------
-- 2. Uploaded extraction ownership isolation (`rag.document_extractions`)
-- ----------------------------------------------------------------------------
DROP POLICY IF EXISTS p_rag_doc_ext_owner_isolation ON rag.document_extractions;
CREATE POLICY p_rag_doc_ext_owner_isolation ON rag.document_extractions
    FOR ALL
    USING (
        EXISTS (
            SELECT 1 FROM rag.documents d
            WHERE d.document_id = rag.document_extractions.document_id
              AND current_setting('app.auth_verified', true) = 'true'
              AND NULLIF(btrim(current_setting('app.current_user_id', true)), '') IS NOT NULL
              AND d.owner_user_id IS NOT NULL
              AND d.owner_user_id = current_setting('app.current_user_id', true)
              AND d.visibility <> 'quarantined'
              AND d.is_orphan = FALSE
        )
        OR EXISTS (
            SELECT 1 FROM pg_roles r
            WHERE r.rolname = 'uptoskills_rag_migrator'
              AND pg_has_role(CURRENT_USER, r.oid, 'member')
        )
    )
    WITH CHECK (
        EXISTS (
            SELECT 1 FROM rag.documents d
            WHERE d.document_id = rag.document_extractions.document_id
              AND current_setting('app.auth_verified', true) = 'true'
              AND NULLIF(btrim(current_setting('app.current_user_id', true)), '') IS NOT NULL
              AND d.owner_user_id IS NOT NULL
              AND d.owner_user_id = current_setting('app.current_user_id', true)
              AND d.visibility <> 'quarantined'
              AND d.is_orphan = FALSE
        )
        OR EXISTS (
            SELECT 1 FROM pg_roles r
            WHERE r.rolname = 'uptoskills_rag_migrator'
              AND pg_has_role(CURRENT_USER, r.oid, 'member')
        )
    );

-- ----------------------------------------------------------------------------
-- 3. Uploaded chunk & vector ownership isolation (`rag.document_chunks`)
-- ----------------------------------------------------------------------------
DROP POLICY IF EXISTS p_rag_doc_chunks_owner_isolation ON rag.document_chunks;
CREATE POLICY p_rag_doc_chunks_owner_isolation ON rag.document_chunks
    FOR ALL
    USING (
        (
            current_setting('app.auth_verified', true) = 'true'
            AND NULLIF(btrim(current_setting('app.current_user_id', true)), '') IS NOT NULL
            AND owner_user_id IS NOT NULL
            AND owner_user_id = current_setting('app.current_user_id', true)
            AND visibility <> 'quarantined'
        )
        OR EXISTS (
            SELECT 1 FROM pg_roles r
            WHERE r.rolname = 'uptoskills_rag_migrator'
              AND pg_has_role(CURRENT_USER, r.oid, 'member')
        )
    )
    WITH CHECK (
        (
            current_setting('app.auth_verified', true) = 'true'
            AND NULLIF(btrim(current_setting('app.current_user_id', true)), '') IS NOT NULL
            AND owner_user_id IS NOT NULL
            AND owner_user_id = current_setting('app.current_user_id', true)
            AND visibility <> 'quarantined'
        )
        OR EXISTS (
            SELECT 1 FROM pg_roles r
            WHERE r.rolname = 'uptoskills_rag_migrator'
              AND pg_has_role(CURRENT_USER, r.oid, 'member')
        )
    );

-- ----------------------------------------------------------------------------
-- 4. Quarantined legacy vectors (`rag.orphan_legacy_vectors`) — migrator only
-- ----------------------------------------------------------------------------
DROP POLICY IF EXISTS p_rag_orphan_migrator_only ON rag.orphan_legacy_vectors;
CREATE POLICY p_rag_orphan_migrator_only ON rag.orphan_legacy_vectors
    FOR ALL
    USING (
        EXISTS (
            SELECT 1 FROM pg_roles r
            WHERE r.rolname = 'uptoskills_rag_migrator'
              AND pg_has_role(CURRENT_USER, r.oid, 'member')
        )
    )
    WITH CHECK (
        EXISTS (
            SELECT 1 FROM pg_roles r
            WHERE r.rolname = 'uptoskills_rag_migrator'
              AND pg_has_role(CURRENT_USER, r.oid, 'member')
        )
    );

-- ----------------------------------------------------------------------------
-- 5. Curated KB records & chunks (`rag.kb_records`, `rag.kb_chunks`)
--    Mirrors Python `is_private_internops_evidence()` (`backend/retrieval/auth.py`):
--    - Public `student_app` and public landing `INTERNOPS-PORTAL-001` are readable
--      for public / unauthenticated sessions unless marked private/authenticated.
--    - All private `INTERNOPS-*` records/routes require BOTH:
--        app.auth_verified = 'true' AND non-empty app.current_user_id AND
--        app.auth_scope = 'internops'.
--    - Writes are restricted strictly to the PostgreSQL migrator role.
-- ----------------------------------------------------------------------------
DROP POLICY IF EXISTS p_rag_kb_records_select_scope ON rag.kb_records;
CREATE POLICY p_rag_kb_records_select_scope ON rag.kb_records
    FOR SELECT
    USING (
        (
            current_setting('app.auth_verified', true) = 'true'
            AND NULLIF(btrim(current_setting('app.current_user_id', true)), '') IS NOT NULL
            AND lower(btrim(current_setting('app.auth_scope', true))) = 'internops'
        )
        OR (
            product_key = 'student_app'
            AND UPPER(record_id) NOT LIKE 'INTERNOPS-%'
            AND COALESCE(source_url, '') !~* '^https?://internops\.uptoskills\.com/.+'
            AND COALESCE(metadata_json->>'source_url', '') !~* '^https?://internops\.uptoskills\.com/.+'
            AND COALESCE(metadata_json->>'source_type', '') <> 'user_supplied_authenticated_screenshot'
            AND COALESCE(metadata_json->>'source_provenance_type', '') <> 'user_supplied_authenticated_screenshot'
            AND LOWER(COALESCE(metadata_json->>'access_context', '')) NOT LIKE '%authenticated internops%'
            AND LOWER(COALESCE(metadata_json->>'visibility', COALESCE(metadata_json->>'access_level', ''))) NOT IN ('private', 'authenticated')
        )
        OR (
            product_key = 'internops'
            AND UPPER(record_id) = 'INTERNOPS-PORTAL-001'
            AND (
                source_url IS NULL
                OR btrim(source_url) = ''
                OR source_url ~* '^https?://internops\.uptoskills\.com/?$'
            )
            AND (
                metadata_json->>'source_url' IS NULL
                OR btrim(metadata_json->>'source_url') = ''
                OR (metadata_json->>'source_url') ~* '^https?://internops\.uptoskills\.com/?$'
            )
            AND COALESCE(metadata_json->>'source_type', '') <> 'user_supplied_authenticated_screenshot'
            AND COALESCE(metadata_json->>'source_provenance_type', '') <> 'user_supplied_authenticated_screenshot'
            AND LOWER(COALESCE(metadata_json->>'visibility', COALESCE(metadata_json->>'access_level', ''))) NOT IN ('private', 'authenticated')
        )
        OR EXISTS (
            SELECT 1 FROM pg_roles r
            WHERE r.rolname = 'uptoskills_rag_migrator'
              AND pg_has_role(CURRENT_USER, r.oid, 'member')
        )
    );

DROP POLICY IF EXISTS p_rag_kb_records_write_migrator ON rag.kb_records;
CREATE POLICY p_rag_kb_records_write_migrator ON rag.kb_records
    FOR ALL
    USING (
        EXISTS (
            SELECT 1 FROM pg_roles r
            WHERE r.rolname = 'uptoskills_rag_migrator'
              AND pg_has_role(CURRENT_USER, r.oid, 'member')
        )
    )
    WITH CHECK (
        EXISTS (
            SELECT 1 FROM pg_roles r
            WHERE r.rolname = 'uptoskills_rag_migrator'
              AND pg_has_role(CURRENT_USER, r.oid, 'member')
        )
    );

DROP POLICY IF EXISTS p_rag_kb_chunks_select_scope ON rag.kb_chunks;
CREATE POLICY p_rag_kb_chunks_select_scope ON rag.kb_chunks
    FOR SELECT
    USING (
        (
            current_setting('app.auth_verified', true) = 'true'
            AND NULLIF(btrim(current_setting('app.current_user_id', true)), '') IS NOT NULL
            AND lower(btrim(current_setting('app.auth_scope', true))) = 'internops'
        )
        OR (
            product_key = 'student_app'
            AND UPPER(record_id) NOT LIKE 'INTERNOPS-%'
            AND COALESCE(source_url, '') !~* '^https?://internops\.uptoskills\.com/.+'
            AND COALESCE(metadata_json->>'source_url', '') !~* '^https?://internops\.uptoskills\.com/.+'
            AND COALESCE(metadata_json->>'source_type', '') <> 'user_supplied_authenticated_screenshot'
            AND COALESCE(metadata_json->>'source_provenance_type', '') <> 'user_supplied_authenticated_screenshot'
            AND LOWER(COALESCE(metadata_json->>'access_context', '')) NOT LIKE '%authenticated internops%'
            AND LOWER(COALESCE(metadata_json->>'visibility', COALESCE(metadata_json->>'access_level', ''))) NOT IN ('private', 'authenticated')
        )
        OR (
            product_key = 'internops'
            AND UPPER(record_id) = 'INTERNOPS-PORTAL-001'
            AND (
                source_url IS NULL
                OR btrim(source_url) = ''
                OR source_url ~* '^https?://internops\.uptoskills\.com/?$'
            )
            AND (
                metadata_json->>'source_url' IS NULL
                OR btrim(metadata_json->>'source_url') = ''
                OR (metadata_json->>'source_url') ~* '^https?://internops\.uptoskills\.com/?$'
            )
            AND COALESCE(metadata_json->>'source_type', '') <> 'user_supplied_authenticated_screenshot'
            AND COALESCE(metadata_json->>'source_provenance_type', '') <> 'user_supplied_authenticated_screenshot'
            AND LOWER(COALESCE(metadata_json->>'visibility', COALESCE(metadata_json->>'access_level', ''))) NOT IN ('private', 'authenticated')
        )
        OR EXISTS (
            SELECT 1 FROM pg_roles r
            WHERE r.rolname = 'uptoskills_rag_migrator'
              AND pg_has_role(CURRENT_USER, r.oid, 'member')
        )
    );

DROP POLICY IF EXISTS p_rag_kb_chunks_write_migrator ON rag.kb_chunks;
CREATE POLICY p_rag_kb_chunks_write_migrator ON rag.kb_chunks
    FOR ALL
    USING (
        EXISTS (
            SELECT 1 FROM pg_roles r
            WHERE r.rolname = 'uptoskills_rag_migrator'
              AND pg_has_role(CURRENT_USER, r.oid, 'member')
        )
    )
    WITH CHECK (
        EXISTS (
            SELECT 1 FROM pg_roles r
            WHERE r.rolname = 'uptoskills_rag_migrator'
              AND pg_has_role(CURRENT_USER, r.oid, 'member')
        )
    );
