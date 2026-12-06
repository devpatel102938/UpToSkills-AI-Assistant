# Legacy Vector Cleanup Preparation Report (`DEF-10`)

**Status:** DRY-RUN PREPARATION COMPLETE — **NO DESTRUCTIVE CLEANUP EXECUTED**
**Approval Gate:** Waiting for explicit project-lead sign-off before deleting any vectors.
**Inspection Tool:** [audit_orphan_vectors.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/backend/scripts/audit_orphan_vectors.py)

---

## 1. Forensic Inventory Summary (`uptoskills_rag`)

Read-only inspection of `backend/storage/chroma` (`uptoskills_rag`) cross-referenced against `backend/storage/metadata.db` (`document_metadata`, `document_chunks`, `document_extraction`) and `backend/storage/uploads/` confirms:

| Classification | Vector Count | Document Count | SQLite `document_metadata` | SQLite `document_chunks` | Disk File Exists | Ownership (`owner_user_id`) | Cleanup Disposition |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`linked_legacy_unowned`** | **12** | 1 (`doc_64365f36ae1c46b5`) | Yes (`JD for digitization engineer - CS-ExTC.docx`) | 12 | Yes (`backend/storage/uploads/documents/...`) | `None` (Pre-Phase 8 unowned) | **PRESERVE** (quarantined by Phase 8 fail-closed ownership filter; remains backed by valid DB + file) |
| **`orphaned_no_metadata`** | **24** | 24 | **No** (0 rows) | **No** (0 rows) | **No** (0 files) | `None` (also lacks `source_type` and `visibility`) | **CANDIDATE FOR CLEANUP AFTER BACKUP & APPROVAL** |
| **`linked_owned`** | **0** | 0 | — | — | — | — | — |
| **`owner_mismatch`** | **0** | 0 | — | — | — | — | — |
| **Total in `uptoskills_rag`** | **36** | **25** | 1 | 12 | 1 | 0 owned / 36 unowned | `uptoskills_kb_v0_4` (`426` vectors) is completely unaffected |

---

## 2. Classification of the 24 Orphaned Vectors

Every one of the 24 orphaned records is a single-chunk vector (`<document_id>_chunk_0`) with `owner_user_id = None` and no matching record anywhere in `metadata.db` or `backend/storage/uploads/`. By filename pattern and chunk size (`5`–`18` estimated tokens), they correspond to two earlier runs of 12 test-fixture documents (`notes.txt`, `document.txt`, `course_notes.txt`, `readme.txt`, `report.docx`, `cached.txt`, `missing_ext.txt`, `stats_test.txt`, `new_file.txt`) indexed into the live collection prior to isolated `tmp_path` test fixtures:

1. `doc_04d63a11dbf7477c_chunk_0` — `stats_test.txt` (`txt`, `doc_04d63a11dbf7477c`)
2. `doc_19426dc3d90d491e_chunk_0` — `document.txt` (`txt`, `doc_19426dc3d90d491e`)
3. `doc_1cbcae530bdf45c9_chunk_0` — `document.txt` (`txt`, `doc_1cbcae530bdf45c9`)
4. `doc_302e657d1507483e_chunk_0` — `missing_ext.txt` (`txt`, `doc_302e657d1507483e`)
5. `doc_3a7c846954a544c4_chunk_0` — `new_file.txt` (`txt`, `doc_3a7c846954a544c4`)
6. `doc_41744233e13e4ed5_chunk_0` — `notes.txt` (`txt`, `doc_41744233e13e4ed5`)
7. `doc_43a399c8b7e443ad_chunk_0` — `report.docx` (`docx`, `doc_43a399c8b7e443ad`)
8. `doc_4b3674f9245b4e7d_chunk_0` — `notes.txt` (`txt`, `doc_4b3674f9245b4e7d`)
9. `doc_4e34cabadd4c4332_chunk_0` — `document.txt` (`txt`, `doc_4e34cabadd4c4332`)
10. `doc_78c99a21d263470a_chunk_0` — `cached.txt` (`txt`, `doc_78c99a21d263470a`)
11. `doc_801c0e929b154e19_chunk_0` — `cached.txt` (`txt`, `doc_801c0e929b154e19`)
12. `doc_8161cd3f8bb2482f_chunk_0` — `notes.txt` (`txt`, `doc_8161cd3f8bb2482f`)
13. `doc_855cf1fcf4ee48e1_chunk_0` — `new_file.txt` (`txt`, `doc_855cf1fcf4ee48e1`)
14. `doc_9bf7cb25e9ac4676_chunk_0` — `notes.txt` (`txt`, `doc_9bf7cb25e9ac4676`)
15. `doc_9f1dede0174c4390_chunk_0` — `course_notes.txt` (`txt`, `doc_9f1dede0174c4390`)
16. `doc_aa3ce8186f244aa4_chunk_0` — `document.txt` (`txt`, `doc_aa3ce8186f244aa4`)
17. `doc_b036da49f918406c_chunk_0` — `course_notes.txt` (`txt`, `doc_b036da49f918406c`)
18. `doc_b412985f3b7f4849_chunk_0` — `notes.txt` (`txt`, `doc_b412985f3b7f4849`)
19. `doc_bf3644a5db9d4e42_chunk_0` — `stats_test.txt` (`txt`, `doc_bf3644a5db9d4e42`)
20. `doc_c69b3eec02064c31_chunk_0` — `readme.txt` (`txt`, `doc_c69b3eec02064c31`)
21. `doc_d1a6e301115b40be_chunk_0` — `missing_ext.txt` (`txt`, `doc_d1a6e301115b40be`)
22. `doc_d5614bcc96fa4fdc_chunk_0` — `notes.txt` (`txt`, `doc_d5614bcc96fa4fdc`)
23. `doc_f6a871f95e004a77_chunk_0` — `readme.txt` (`txt`, `doc_f6a871f95e004a77`)
24. `doc_f6fdfeafbc0e4ccb_chunk_0` — `report.docx` (`docx`, `doc_f6fdfeafbc0e4ccb`)

### Security & Ownership Assessment
- These 24 vectors cannot be returned to authenticated Phase 8 users because `UploadedDocumentRetriever.retrieve` filters strictly by `owner_user_id == auth.user_id` AND `document_id in allowed_doc_ids` from SQLite.
- Likewise, `doc_64365f36ae1c46b5` (`12` vectors) stays quarantined (`owner_user_id = None`) until explicitly migrated or assigned to an owner.
- Neither `uptoskills_kb_v0_4` (`426` vectors) nor `metadata.db` (`1` document, `12` chunks) requires cleanup or reindexing.

---

## 3. Mandatory Pre-Cleanup Backup & Verification Procedure

Do **not** execute deletion until the project lead approves cleanup and the following cold backups exist outside the live workspace storage folder:

### Step A — Cold Filesystem & SQLite Backup
1. Confirm zero active Streamlit/ingestion writer processes are running against `backend/storage/`.
2. Copy both `backend/storage/metadata.db` and `backend/storage/chroma/` to a timestamped archive folder outside `backend/storage/`:
   ```powershell
   $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
   $backupDir = "E:\RAG\backups\stage2c_$stamp"
   New-Item -ItemType Directory -Force -Path $backupDir | Out-Null
   Copy-Item -Path "backend\storage\metadata.db" -Destination "$backupDir\metadata.db"
   Copy-Item -Path "backend\storage\chroma" -Destination "$backupDir\chroma" -Recurse
   Get-FileHash "$backupDir\metadata.db" -Algorithm SHA256
   ```

### Step B — Vector Snapshot Export + Dry-Run Verification
Run the read-only audit script to save both the full `uptoskills_rag` snapshot (IDs, texts, metadata, and raw embeddings for 100% lossless rollback) and the JSON classification list:
```powershell
python backend/scripts/audit_orphan_vectors.py `
  --backup-snapshot-out "$backupDir\uptoskills_rag_snapshot.json" `
  --json-out "$backupDir\uptoskills_rag_dry_run.json"
```

### Step C — Explicit Deletion (Only After Project-Lead Approval)
1. Verify `$backupDir\uptoskills_rag_snapshot.json` lists `"count": 36` and `$backupDir\uptoskills_rag_dry_run.json` lists `"orphaned_no_metadata": 24` and preserves `"doc_64365f36ae1c46b5"`.
2. Delete ONLY the exact 24 chunk IDs listed in `orphaned_vectors[*].chunk_id` (`col.delete(ids=orphan_chunk_ids)`), NEVER dropping the `uptoskills_rag` collection and NEVER touching `uptoskills_kb_v0_4`.
3. Re-run `python backend/scripts/audit_orphan_vectors.py` and confirm:
   - `uptoskills_rag` count == `12` (all belonging to `doc_64365f36ae1c46b5`),
   - `uptoskills_kb_v0_4` count == `426`,
   - `orphaned_no_metadata` == `0`.
4. **Rollback Procedure (if needed):** Restore `$backupDir\chroma` and `$backupDir\metadata.db` or re-upsert the 24 deleted records from `$backupDir\uptoskills_rag_snapshot.json`.
