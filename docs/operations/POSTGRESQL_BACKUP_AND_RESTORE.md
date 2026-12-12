# PostgreSQL + pgvector Backup & Disaster Recovery Runbook

> **Implementation Status Notice:** This document defines the operational backup, verification, restoration, and rollback runbook for the UpToSkills RAG PostgreSQL persistence layer. **Automated cron/scheduler jobs, cloud backup pipelines, and CI scratch-restore jobs are not yet implemented in this repository**; the procedures below must be provisioned and tested in the target hosting environment before production cutover.

---

## 1. Recovery Scope & Assets Requiring Protection

A recoverable UpToSkills RAG deployment spans **four** asset groups:

| Asset | Purpose | Primary Store / Path |
| :--- | :--- | :--- |
| PostgreSQL `rag` database & schema | Document metadata, extractions, 384-d vectors (`kb_chunks`, `document_chunks`), `orphan_legacy_vectors`, `web_cache_entries`, checkpoints | Target PostgreSQL `17+` instance (`RAG_PG_SCHEMA=rag`) |
| Cluster role & privilege metadata | `uptoskills_rag_migrator`, `uptoskills_rag_app` (`NOSUPERUSER NOBYPASSRLS`) and non-credential role definitions | PostgreSQL global cluster catalog (`pg_dumpall --roles-only`) |
| Disk binaries & audio transcripts | Raw uploaded documents/media (`storage_path`) and transcript JSONs | `STORAGE_BASE_DIR` (`RAG_STORAGE_DIR`), `TRANSCRIPTS_DIR` (`RAG_TRANSCRIPTS_DIR`) |
| Legacy stores & migration bundles | Rollback source of truth and parity verification input (`export_bundle.json`) | `chroma_db/`, `backend/storage/chroma/`, `backend/storage/metadata.db`, immutable backup dir |

---

## 2. Backup Procedures (Templates — Use Non-Secret Env Vars)

Always set TLS (`verify-full` + root CA) and supply credentials via secret manager environment variables (`PGPASSFILE` or `PGPASSWORD` in an ephemeral backup session — never store passwords in command history or scripts):

### A. PostgreSQL Logical Backup (`pg_dump -Fc`)
Custom-format backups preserve compressed vector data, indexes, and selective restore capability (`pg_restore`):

```powershell
$env:PGSSLMODE = "verify-full"
$env:PGSSLROOTCERT = "<PATH_TO_CA_CERT_PEM>"
$env:PGPASSFILE = "<PATH_TO_EPHEMERAL_PGPASS_OR_SECRET_FILE>"

pg_dump `
  --host="<PG_HOST>" `
  --port="5432" `
  --username="<BACKUP_OR_ADMIN_USER>" `
  --dbname="<TARGET_DB_NAME>" `
  --schema="rag" `
  --format=custom `
  --no-owner `
  --verbose `
  --file="<BACKUP_DIR>/uptoskills_rag_<YYYYMMDDTHHMMSSZ>.dump"
```

### B. Global Role Metadata (`pg_dumpall --roles-only`)
PostgreSQL schema dumps do not include cluster-level roles (`pg_roles`):

```powershell
pg_dumpall `
  --host="<PG_HOST>" `
  --port="5432" `
  --username="<ADMIN_USER>" `
  --roles-only `
  --file="<BACKUP_DIR>/uptoskills_roles_<YYYYMMDDTHHMMSSZ>.sql"
```

*(Inspect role definitions before replaying onto shared instances; never commit role dumps or credential hashes into Git.)*

### C. WAL Archiving / Point-in-Time Recovery (PITR)
- For managed/production PostgreSQL instances, enable continuous WAL archiving (`archive_mode = on`) and automated snapshots so point-in-time recovery (`RPO <= 5 minutes`) covers transactions between scheduled daily `pg_dump -Fc` runs.

### D. Uploaded Files & Transcripts (`STORAGE_BASE_DIR`, `TRANSCRIPTS_DIR`)
- Snapshot `STORAGE_BASE_DIR` (default `backend/storage/uploads/`) and `TRANSCRIPTS_DIR` (default `backend/storage/transcripts/`) on the **same backup cadence** as PostgreSQL `pg_dump` runs, so `rag.documents.storage_path` rows stay synchronized with files on disk.

### E. Legacy ChromaDB, SQLite & Export Bundles (Mandatory Preservation)
- Retain pre-migration snapshots (`--backup --export`), original `chroma.sqlite3`, `metadata.db`, `uptoskills_collection.json`, and `export_bundle.json` read-only in immutable storage for at least **`14–30` days** after verified cutover. Do **not** delete legacy databases immediately upon switching `RAG_STORAGE_BACKEND=postgres_pgvector`.

---

## 3. Encryption, Off-Host Storage & Retention

- **Encryption at Rest & In Transit:** Encrypt all `.dump`, `.sql`, `export_bundle.json`, and uploaded file archives via KMS / AES-256 (`age`, `gpg`, or encrypted object-store buckets with CMEK/SSE-KMS) and transfer exclusively over TLS/authenticated storage endpoints.
- **Off-Host Storage:** Replicate backups outside the PostgreSQL database host/zone immediately after creation (cross-AZ/region object storage with Object Lock/versioning where supported).
- **Recommended Retention Baseline (Not Yet Automated):**
  - Daily `pg_dump -Fc` + binary storage snapshots: retain `14–30` days.
  - Weekly archives: retain `90` days.
  - WAL / PITR window: retain `7–14` days.
  - Pre-cutover legacy Chroma/SQLite/export bundles: retain `>= 30` days post-cutover sign-off.

---

## 4. Backup Integrity Verification & Scratch Restore Drill

Never assume a backup is usable until verified and test-restored against an **isolated scratch database** (never restore over production or pre-verified migration test databases blindly):

1. **Checksum & Table-of-Contents Validation:**
   ```powershell
   Get-FileHash "<BACKUP_DIR>/uptoskills_rag_<TS>.dump" -Algorithm SHA256
   pg_restore --list "<BACKUP_DIR>/uptoskills_rag_<TS>.dump" | Select-Object -First 40
   ```
2. **Scratch Database Provisioning & Restoration:**
   Provision a disposable empty database (e.g. `uptoskills_rag_restore_drill`), enable `vector`, restore roles (`roles.sql` or audited role definitions — avoid replaying conflicting cluster superusers), restore data with `pg_restore`, and reapply [rls.sql](../../backend/storage/postgres/rls.sql):
   ```powershell
   psql --host="<SCRATCH_HOST>" --username="<ADMIN_USER>" --dbname="uptoskills_rag_restore_drill" -c "CREATE EXTENSION IF NOT EXISTS vector;"
   pg_restore `
     --host="<SCRATCH_HOST>" `
     --port="5432" `
     --username="<ADMIN_USER>" `
     --dbname="uptoskills_rag_restore_drill" `
     --clean --if-exists --no-owner `
     "<BACKUP_DIR>/uptoskills_rag_<TS>.dump"
   ```
3. **Post-Restore Verification (Schema, RLS, Privileges & Parity):**
   - Run administrative RLS + role verification (`--apply-rls` / `verify_schema_ready()`).
   - Run migrator parity check if restoring baseline dataset:
     ```powershell
     python -m backend.scripts.migrate_chroma_sqlite_to_postgres `
       --schema-ready --verify --bundle-file "<BACKUP_DIR>/export_bundle.json"
     ```
   - Connect as `uptoskills_rag_app` and verify `health_check()['healthy'] == True`, `pgvector_version`, `schema_version == 1`, `kb_chunks` public vs `internops` row counts under RLS, and denial of `rag.orphan_legacy_vectors`.

---

## 5. Cutover Rollback & Recovery Procedures

### Immediate Configuration Rollback (`Sub-Minute Recovery to Legacy Backend`)
Use when canary/cutover encounters PostgreSQL availability, TLS, RLS, or latency regressions while ChromaDB + SQLite sources remain intact:

1. Switch runtime configuration back to:
   ```ini
   RAG_STORAGE_BACKEND=chroma_sqlite
   ```
2. Restart/redeploy application workers and confirm public KB retrieval succeeds against legacy stores.
3. Keep the failing PostgreSQL snapshot intact (`pg_dump -Fc`) for root-cause forensics before wiping or retrying cutover.

### Database Recovery (`postgres_pgvector` Point-in-Time / Snapshot Restore)
Use when PostgreSQL remains the active system of record after cutover:

1. Quiesce ingestion writes / drain worker pools (`db.close()`).
2. Restore to target timestamp (PITR) or restore the latest verified `pg_dump -Fc` snapshot into a clean replacement DB alongside synchronized `STORAGE_BASE_DIR` / `TRANSCRIPTS_DIR` snapshots.
3. Re-verify `roles.sql` privileges, `rls.sql` (`FORCE ROW LEVEL SECURITY` on `6` tables), `verify_schema_ready()`, and `health_check()` as `uptoskills_rag_app` before resuming traffic.

---

## 6. Automation Gaps Summary

| Capability | Current Status |
| :--- | :--- |
| Manual `pg_dump`, `pg_restore`, `--backup`, `--export`, `--schema-ready --verify` CLI | **Documented / CLI Implemented** |
| Scheduled automated backup cron / cloud snapshot jobs | **Not Yet Implemented** (must be provisioned by Ops) |
| Off-host encrypted archival sync (`STORAGE_BASE_DIR`, `TRANSCRIPTS_DIR`, dumps) | **Not Yet Implemented** |
| Automated periodic scratch-DB restore verification pipeline | **Not Yet Implemented** |
