# PostgreSQL + pgvector Storage Backend (`backend/storage`)

This package implements the optional PostgreSQL `17+` + `pgvector` persistence layer for the UpToSkills RAG pipeline. The default storage backend remains `chroma_sqlite` (`RAG_STORAGE_BACKEND=chroma_sqlite`) until operators provision PostgreSQL and execute controlled cutover.

---

## 1. Architecture

- **Engine & Extension:** PostgreSQL `17+` (`17.12` verified) with the `vector` (`pgvector` `1.0.0`) extension.
- **Schema Isolation (`rag`):** [schema.sql](postgres/schema.sql) isolates all RAG objects inside the `rag` schema (`EXPECTED_SCHEMA_VERSION = 1`, `10` tables: `schema_migrations`, `documents`, `document_extractions`, `document_chunks`, `orphan_legacy_vectors`, `kb_records`, `kb_chunks`, `kb_collection_manifests`, `web_cache_entries`, `migration_checkpoints`). Future Node M1–M4 tables remain separate in `public`.
- **Embeddings & Cosine Semantics:** Preserves `sentence-transformers/all-MiniLM-L6-v2` (`384` dimensions, L2-normalized) and pgvector cosine distance (`<=>`, `vector_cosine_ops`) converted to `similarity = round(max(0.0, min(1.0, 1.0 - dist)), 4)` in [pgvector_store.py](pgvector_store.py).
- **Exact Search Mode:** Initial cutover enforces `RAG_PGVECTOR_INDEX_TYPE=exact` (`seq scan` / exact `<=>` scoring) to guarantee `100%` Top-K parity with ChromaDB without ANN approximation drift.
- **Connection Pooling & Separation:** [PostgresConnectionManager](postgres_db.py) manages `psycopg_pool.ConnectionPool` instances and enforces strict DSN separation across `purpose="app"` (`RAG_APP_DATABASE_URL`), `purpose="admin"` (`RAG_ADMIN_DATABASE_URL`), and `purpose="migration"` (`RAG_MIGRATION_DATABASE_URL`), with zero fallback to legacy `RAG_DATABASE_URL`.
- **Defense-in-Depth Security & RLS:** [roles.sql](postgres/roles.sql) separates administrator, `uptoskills_rag_migrator`, and `uptoskills_rag_app` (`NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE`). [rls.sql](postgres/rls.sql) enforces `ENABLE` + `FORCE ROW LEVEL SECURITY` (`8` policies across `6` tables), driven by transaction-local (`is_local=true`) GUCs (`app.current_user_id`, `app.auth_verified`, `app.auth_scope`, `app.auth_roles`, `app.tenant_id`) reset on every transaction entry in `PostgresConnectionManager.transaction()`.
- **Filesystem Binary Boundary:** PostgreSQL (`rag.documents.storage_path`) stores metadata, hashes, extracted text, and relative paths, while raw uploaded files and audio transcripts stay managed on disk by [StorageManager](../ingestion/storage.py) (`STORAGE_BASE_DIR`, `TRANSCRIPTS_DIR`).

---

## 2. Database Provisioning & Role Setup

Use an administrative connection (`RAG_ADMIN_DATABASE_URL`) only during initial provisioning or RLS updates:

1. Provision an empty PostgreSQL `17+` database (e.g., `uptoskills_rag`) on an isolated host/cluster with TLS enabled.
2. Ensure the `vector` (`pgvector`) extension binary is installed on the database host.
3. Run administrative bootstrap to install `vector`, create schema `rag`, apply [schema.sql](postgres/schema.sql), record `schema_migrations = 1`, provision `uptoskills_rag_migrator` and `uptoskills_rag_app` without granting database-level `CREATE` to either role, apply [rls.sql](postgres/rls.sql), and verify `FORCE ROW LEVEL SECURITY` + role attributes:

```powershell
# Supply ephemeral credentials via environment variables (never commit or log secrets)
$env:RAG_ADMIN_DATABASE_URL = "postgresql://<ADMIN_USER>:<ADMIN_PASSWORD>@<PG_HOST>:5432/uptoskills_rag?sslmode=verify-full"
$env:RAG_PG_MIGRATOR_PASSWORD = "<STRONG_MIGRATOR_SECRET>"
$env:RAG_PG_APP_PASSWORD = "<STRONG_APP_SECRET>"

python -m backend.scripts.migrate_chroma_sqlite_to_postgres `
  --bootstrap-admin `
  --apply-rls `
  --migrator-role uptoskills_rag_migrator `
  --app-role uptoskills_rag_app
```

4. Unset `RAG_ADMIN_DATABASE_URL`, `RAG_PG_MIGRATOR_PASSWORD`, and `RAG_PG_APP_PASSWORD` immediately after provisioning completes.

### `--bootstrap-admin` vs. `--schema-ready`

- **`--bootstrap-admin`** is an **administrator-only** step (`RAG_ADMIN_DATABASE_URL`) that executes `CREATE EXTENSION`, `CREATE SCHEMA`, `schema.sql` DDL, role provisioning, and optional `--apply-rls`. It is mutually exclusive with `--schema-ready` and `--apply-rls` cannot be paired with `--schema-ready`.
- **`--schema-ready`** is the **non-privileged migrator** mode (`RAG_MIGRATION_DATABASE_URL` as `uptoskills_rag_migrator`) that performs zero DDL, validates that the `vector` extension, `rag` schema, all `10` tables, `schema_migrations >= 1`, and required table `SELECT`/`INSERT`/`UPDATE` privileges exist, and then runs data import/verification.

---

## 3. Migration Runbook (`ChromaDB + SQLite -> PostgreSQL + pgvector`)

Follow this snapshot-consistent sequence without modifying original ChromaDB or SQLite files:

1. **Create timestamped backup and export bundle:**
   ```powershell
   python -m backend.scripts.migrate_chroma_sqlite_to_postgres `
     --backup --backup-dir "<IMMUTABLE_BACKUP_DIR>" `
     --export --export-file "<IMMUTABLE_BACKUP_DIR>/export_bundle.json"
   ```
2. **Validate exported bundle offline (`--dry-run`):**
   ```powershell
   python -m backend.scripts.migrate_chroma_sqlite_to_postgres `
     --dry-run --bundle-file "<IMMUTABLE_BACKUP_DIR>/export_bundle.json"
   ```
3. **Bootstrap schema, roles, and RLS (if not already provisioned) using `RAG_ADMIN_DATABASE_URL`:**
   ```powershell
   python -m backend.scripts.migrate_chroma_sqlite_to_postgres `
     --bootstrap-admin --apply-rls `
     --migrator-role uptoskills_rag_migrator `
     --app-role uptoskills_rag_app
   ```
4. **Run data import and integrity verification using `RAG_MIGRATION_DATABASE_URL` (`uptoskills_rag_migrator`):**
   Always pass `--bundle-file` rather than re-opening live Chroma/SQLite source files, and use `--schema-ready`:
   ```powershell
   $env:RAG_MIGRATION_DATABASE_URL = "postgresql://uptoskills_rag_migrator:<MIGRATOR_PASSWORD>@<PG_HOST>:5432/uptoskills_rag?sslmode=verify-full"

   python -m backend.scripts.migrate_chroma_sqlite_to_postgres `
     --schema-ready --import-pg --verify `
     --bundle-file "<IMMUTABLE_BACKUP_DIR>/export_bundle.json" `
     --batch-size 100
   ```
   *(If interrupted mid-run, resume from checkpoints with `--resume-run-id <migration_run_id>`.)*
5. **Confirm integrity & quarantine parity:** `verify` checks document IDs, extraction IDs, KB chunk IDs, linked upload chunk IDs, `text_sha256`, `embedding_dimension = 384`, and guarantees unlinked Chroma vectors are quarantined in `rag.orphan_legacy_vectors` (inaccessible to `uptoskills_rag_app`).
6. **Verify restricted runtime retrieval & authorization under `RAG_APP_DATABASE_URL` (`uptoskills_rag_app`):**
   Confirm `RAG_STORAGE_BACKEND=postgres_pgvector` connects via `uptoskills_rag_app`, returns public `student_app` + public `INTERNOPS-PORTAL-001` records when `auth_context=None`, hides private `INTERNOPS-*` records and unowned/other-user documents, and rejects direct reads on `rag.orphan_legacy_vectors` / `rag.migration_checkpoints` with `InsufficientPrivilege`.

---

## 4. Runtime Configuration & Lifecycle

- **Dedicated Runtime Connection (`RAG_APP_DATABASE_URL`):** Application processes (`PostgresConfig.from_env(purpose="app")`) read **only** `RAG_APP_DATABASE_URL`. They fail closed if unset and never fall back to `RAG_ADMIN_DATABASE_URL`, `RAG_MIGRATION_DATABASE_URL`, or legacy `RAG_DATABASE_URL`. Runtime startup validates that the database user is `uptoskills_rag_app`, non-superuser, `NOBYPASSRLS`, `NOCREATEDB`, `NOCREATEROLE`, not `uptoskills_rag_migrator`, and not owner of the `rag` schema.
- **Connection Pool & Timeout Sizing:**
  - `RAG_PG_POOL_MIN_SIZE=1` (increase to `2` in warm production replicas)
  - `RAG_PG_POOL_MAX_SIZE=10` — keep `(workers × RAG_PG_POOL_MAX_SIZE) + admin/migration headroom <= PostgreSQL max_connections`
  - `RAG_PG_CONNECT_TIMEOUT_SECONDS=5` (must be `>= 1`)
  - `RAG_PG_POOL_TIMEOUT_SECONDS` (defaults to `max(1, connect_timeout)`, must be `> 0`)
  - `RAG_PG_STATEMENT_TIMEOUT_MS=30000` (must be `>= 1000`; applied via `-c statement_timeout=...`)
- **TLS Requirements:** Setting `RAG_ENV=production` (or connecting to any non-loopback host) enforces `RAG_PG_SSLMODE=verify-full` and rejects `disable`, `allow`, and `prefer`. Provide the database CA bundle path in `RAG_PG_SSLROOTCERT` (or `PGSSLROOTCERT`).
- **Startup, Health Check & Shutdown Hooks:**
  - Call `db.open()` during worker startup to warm `psycopg_pool.ConnectionPool` and fail fast on invalid roles or unreachable databases.
  - Use `db.health_check()` (or `PgVectorStoreManager.health_check()`, `PostgresMetadataManager.health_check()`) for diagnostics (`healthy`, `database`, `pgvector_version`, `schema_version`, `latency_ms`, `pool` stats). **Note: No HTTP `/health` endpoint is currently implemented in Python**; future API wrappers should expose a probe wired to `health_check()`.
  - Call `db.close(timeout=5.0)` during worker shutdown so pooled connections drain cleanly.
- **Production Auth Gate:** Multi-user uploaded-document retrieval, hybrid authenticated scopes, private InternOps retrieval, M1–M4 Node integration, and W1.2D runtime live-web retrieval (`RAG_ENABLE_LIVE_WEB=false`) remain fail-closed (`UnconfiguredAuthProvider`) until production server-side authentication is implemented and accepted.

---

## 5. Deferred HNSW Strategy

Do **not** enable `RAG_PGVECTOR_INDEX_TYPE=hnsw` or apply [indexes_hnsw.sql](postgres/indexes_hnsw.sql) during initial cutover:

- For the current corpus (`~426` KB chunks + uploaded chunks), exact cosine search (`<=>`) maintains `100%` Top-K parity with ChromaDB in single-digit milliseconds without planner index-scan variance.
- Re-evaluate HNSW only when corpus size exceeds **`5,000–10,000` chunks** **and** after completing all required prerequisites:
  1. Remove the secondary `, chunk_id ASC` sort tie-breaker in `ORDER BY` queries inside [pgvector_store.py](pgvector_store.py#L692) and [pgvector_store.py](pgvector_store.py#L864) so PostgreSQL selects the HNSW index scan cleanly.
  2. Enable `SET LOCAL hnsw.iterative_scan` support in `PostgresConnectionManager._apply_transaction_local_settings()` to prevent filtered under-filling (`product_key` / `owner_user_id`).
  3. Re-run Recall@K, latency, and `EXPLAIN (ANALYZE, BUFFERS)` benchmarks on an isolated database before production rollout.
