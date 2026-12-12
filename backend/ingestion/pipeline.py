"""
Ingestion Pipeline Orchestrator for UpToSkills AI Assistant.
Coordinates file validation, SHA-256 duplicate detection,
persistent categorized storage, metadata recording, and text/audio extraction.

Step order (new files):
  1. Validate format, size, header / corruption, sanitize filename.
  2. Detect duplicates via SHA-256. On duplicate, retrieve and return
     any existing persisted extraction so the caller never sees "no data".
  3. Store validated file bytes to categorized directory.
  4. Save document metadata row to SQLite (status='stored').
  5. Run text extraction for PDF/DOCX/TXT or audio transcription;
     persist result via MetadataManager.save_extraction(); update metadata status.
  6. Preprocess and chunk extracted content with token estimation.
  7. Return IngestionResult with separate upload_success and extraction_status.
"""

import inspect
import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from backend.config import ENABLE_DUPLICATE_DETECTION, is_multimodal_enabled
from backend.retrieval.auth import AuthorizationError, TrustedAuthContext, validate_trusted_auth
from backend.ingestion.audio_transcriber import (
    AUDIO_EXTENSIONS,
    VIDEO_EXTENSIONS,
    format_timestamp,
    transcribe_audio,
    transcribe_video,
)
from backend.ingestion.embeddings import EmbeddingService
from backend.ingestion.metadata import MetadataManager
from backend.ingestion.models import (
    DocumentMetadata,
    IngestionResult,
    ValidationResult,
    ValidationStatus,
)
from backend.ingestion.preprocessing import (
    attach_chunk_metadata,
    preprocess_text,
    recursive_chunking,
    remove_repeated_headers_footers,
    verify_chunk_tokens,
)
from backend.ingestion.storage import StorageManager
from backend.ingestion.text_extractor import (
    EXTRACTABLE_EXTENSIONS,
    IMAGE_EXTENSIONS,
    extract_image,
    extract_text,
    extract_video,
    is_ocr_available,
    is_scanned_pdf,
)
from backend.ingestion.validator import FileValidator
from backend.ingestion.vector_store import VectorStoreManager

logger = logging.getLogger("rag.pipeline")


def _call_with_auth(fn: Any, *args: Any, auth_context: Optional[TrustedAuthContext] = None, **kwargs: Any) -> Any:
    """Forwards `auth_context` to persistence adapters that accept it (e.g. Postgres)."""
    if auth_context is not None:
        try:
            sig = inspect.signature(fn)
            if "auth_context" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                kwargs["auth_context"] = auth_context
        except (TypeError, ValueError):
            pass
    return fn(*args, **kwargs)


class IngestionPipeline:
    """End-to-end coordinator for document upload, validation, storage, metadata, extraction, and vector indexing."""

    def __init__(
        self,
        validator: Optional[FileValidator] = None,
        storage_manager: Optional[StorageManager] = None,
        metadata_manager: Optional[MetadataManager] = None,
        embedding_service: Optional[EmbeddingService] = None,
        vector_store: Optional[VectorStoreManager] = None,
        enable_duplicate_detection: bool = ENABLE_DUPLICATE_DETECTION,
        enable_multimodal: Optional[bool] = None,
        require_owner: bool = False,
    ):
        self.validator = validator or FileValidator()
        self.storage = storage_manager or StorageManager()
        self.metadata = metadata_manager or MetadataManager()
        self.embeddings = embedding_service or EmbeddingService()
        self.vector_store = vector_store or VectorStoreManager(embedding_service=self.embeddings)
        self.enable_duplicate_detection = enable_duplicate_detection
        self.enable_multimodal = (
            is_multimodal_enabled() if enable_multimodal is None else bool(enable_multimodal)
        )
        self.require_owner = require_owner
        self._dedup_guard = threading.Lock()
        self._dedup_key_locks: Dict[Tuple[str, str], threading.RLock] = {}

    def _get_dedup_lock(self, owner_user_id: Optional[str], sha256_hash: str) -> threading.RLock:
        key = (owner_user_id or "__legacy_unowned__", sha256_hash)
        with self._dedup_guard:
            lock = self._dedup_key_locks.get(key)
            if lock is None:
                lock = threading.RLock()
                self._dedup_key_locks[key] = lock
            return lock

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_authenticated_file(
        self,
        filename: str,
        content: bytes,
        auth_context: TrustedAuthContext,
        session_id: Optional[str] = None,
        visibility: str = "private",
    ) -> IngestionResult:
        """
        Fail-closed entry point requiring a verified, server-sealed
        TrustedAuthContext before ingesting any user document.
        """
        validated_auth = validate_trusted_auth(auth_context)
        return self.process_file(
            filename=filename,
            content=content,
            auth_context=validated_auth,
            session_id=session_id,
            visibility=visibility,
        )

    def process_file(
        self,
        filename: str,
        content: bytes,
        auth_context: Optional[TrustedAuthContext] = None,
        session_id: Optional[str] = None,
        visibility: str = "private",
    ) -> IngestionResult:
        """
        Executes ingestion for a single file:
        1. Validates format, size, header/corruption, and sanitizes filename.
        2. Validates caller TrustedAuthContext (fail-closed if require_owner=True or context supplied).
        3. Claims unique document row atomically with owner-scoped SHA-256 deduplication.
        4. Persists file to category storage folder.
        5. Extracts text / transcribes audio / runs OCR; persists extraction result.
        6. Preprocesses, chunks, and attaches ownership/provenance metadata.
        7. Generates embeddings and indexes into ChromaDB with ownership metadata.
        """
        if self.require_owner or auth_context is not None:
            verified_ctx: Optional[TrustedAuthContext] = validate_trusted_auth(auth_context)
            eff_owner: Optional[str] = verified_ctx.user_id
            eff_session: Optional[str] = (
                session_id.strip()
                if isinstance(session_id, str) and session_id.strip()
                else verified_ctx.session_id
            )
        else:
            verified_ctx = None
            eff_owner = None
            eff_session = session_id.strip() if isinstance(session_id, str) and session_id.strip() else None

        eff_visibility = (visibility or "private").strip() or "private"

        # ── Step 1: Validation ────────────────────────────────────────────
        validation_res = self.validator.validate(filename, content)
        if not validation_res.is_valid:
            return IngestionResult(
                success=False,
                upload_success=False,
                extraction_status="not_applicable",
                validation_result=validation_res,
                message=validation_res.error_message or "Validation failed.",
            )

        sha256_hash = validation_res.sha256_hash or ""
        safe_name = validation_res.safe_filename or "document.bin"
        category = validation_res.category or "documents"

        dedup_lock = self._get_dedup_lock(eff_owner, sha256_hash)
        with dedup_lock:
            # ── Step 2 & 4 (Atomic Owner-Scoped Claim / Duplicate Check) ──
            doc_id = self.storage.generate_document_id()
            timestamp_iso = datetime.now(timezone.utc).isoformat()
            provisional_rel = f"{category}/{doc_id}_{safe_name}"
            meta = DocumentMetadata(
                document_id=doc_id,
                original_filename=filename,
                safe_filename=safe_name,
                category=category,
                file_type=validation_res.file_type or "",
                mime_type=validation_res.mime_type or "application/octet-stream",
                file_size_bytes=validation_res.file_size_bytes,
                sha256_hash=sha256_hash,
                storage_path=provisional_rel,
                upload_timestamp=timestamp_iso,
                status="stored",
                owner_user_id=eff_owner,
                session_id=eff_session,
                visibility=eff_visibility,
            )

            if self.enable_duplicate_detection and sha256_hash:
                claimed_meta, is_new = _call_with_auth(
                    self.metadata.claim_document_atomic,
                    meta,
                    auth_context=verified_ctx,
                )
                if not is_new:
                    return self._handle_duplicate(claimed_meta, validation_res, auth_context=verified_ctx)
            else:
                _call_with_auth(self.metadata.save, meta, auth_context=verified_ctx)

            # ── Step 3: Persist Physical File ─────────────────────────────
            try:
                abs_path, rel_path = self.storage.save_file(
                    document_id=doc_id,
                    safe_filename=safe_name,
                    category=category,
                    content=content,
                )
            except Exception:
                # Prevent orphaned metadata claim if physical write fails
                _call_with_auth(self.metadata.delete, doc_id, auth_context=verified_ctx)
                raise

            if rel_path != meta.storage_path:
                meta.storage_path = rel_path
                _call_with_auth(self.metadata.save, meta, auth_context=verified_ctx)
            logger.info("File stored: doc_id=%s path=%s owner=%s", doc_id, rel_path, eff_owner)

            # ── Step 5: Text Extraction / Audio Transcription + Persistence
            extracted_content, extraction_error, extraction_status = (
                self._run_extraction_and_persist(doc_id, abs_path, auth_context=verified_ctx)
            )

            self._apply_extraction_status_to_meta(
                meta=meta,
                category=category,
                extraction_status=extraction_status,
                extracted_content=extracted_content,
                extraction_error=extraction_error,
            )

            _call_with_auth(self.metadata.save, meta, auth_context=verified_ctx)

            # ── Step 6: Preprocessing and Chunking ────────────────────────
            preprocessed_content = []
            suffix = abs_path.suffix.lower()
            if self._has_indexable_content(extracted_content, extraction_status):
                preprocessed_content = self._build_chunks(doc_id, filename, extracted_content, suffix)

            # ── Step 7: Verify chunk token limits & attach ownership ──────
            if preprocessed_content:
                preprocessed_content = verify_chunk_tokens(preprocessed_content)
                self._attach_ownership_to_chunks(preprocessed_content, meta)

            # ── Step 8: Embedding Generation & Vector Storage ───────────
            embedding_status = "not_applicable"
            embedding_error = None
            vector_count = 0

            if preprocessed_content:
                try:
                    _call_with_auth(
                        self.metadata.save_chunks,
                        doc_id,
                        preprocessed_content,
                        auth_context=verified_ctx,
                    )
                    vector_count = _call_with_auth(
                        self.vector_store.update_document,
                        doc_id,
                        preprocessed_content,
                        owner_user_id=meta.owner_user_id,
                        session_id=meta.session_id,
                        visibility=meta.visibility,
                        source_type="uploaded_document",
                        auth_context=verified_ctx,
                    )
                    embedding_status = "indexed"
                    logger.info(
                        "Generated embeddings and indexed %d chunks for doc_id=%s",
                        vector_count,
                        doc_id,
                    )
                    meta.status = "indexed"
                    _call_with_auth(self.metadata.save, meta, auth_context=verified_ctx)
                except Exception as exc:
                    embedding_error = str(exc)
                    embedding_status = "failed"
                    logger.error(
                        "Embedding generation/vector storage failed for doc_id=%s: %s",
                        doc_id,
                        exc,
                    )

            return IngestionResult(
                success=True,
                upload_success=True,
                document_id=doc_id,
                validation_result=validation_res,
                metadata=meta,
                extracted_content=extracted_content,
                extraction_error=extraction_error,
                extraction_status=extraction_status,
                preprocessed_content=preprocessed_content,
                embedding_status=embedding_status,
                embedding_error=embedding_error,
                vector_count=vector_count,
                message="Document successfully validated, stored, and processed.",
            )

    @staticmethod
    def _attach_ownership_to_chunks(
        chunks: List[Dict[str, Any]],
        meta: DocumentMetadata,
    ) -> None:
        """Attaches authoritative SQLite ownership & provenance fields to chunks."""
        for chunk in chunks:
            chunk["source_type"] = "uploaded_document"
            chunk["visibility"] = meta.visibility or "private"
            if meta.owner_user_id is not None:
                chunk["owner_user_id"] = meta.owner_user_id
            if meta.session_id:
                chunk["session_id"] = meta.session_id

    def process_batch(
        self,
        files: List[Tuple[str, bytes]],
        auth_context: Optional[TrustedAuthContext] = None,
        session_id: Optional[str] = None,
        visibility: str = "private",
    ) -> List[IngestionResult]:
        """Processes multiple uploaded files in sequence under the same caller scope."""
        return [
            self.process_file(
                filename,
                content,
                auth_context=auth_context,
                session_id=session_id,
                visibility=visibility,
            )
            for filename, content in files
        ]

    def _authorize_document_access(
        self,
        doc_meta: Optional[DocumentMetadata],
        auth_context: Optional[TrustedAuthContext],
    ) -> Optional[str]:
        """Enforces fail-closed ownership checks on lifecycle mutations when required or owned."""
        owned_doc = doc_meta is not None and doc_meta.owner_user_id is not None
        if not (self.require_owner or auth_context is not None or owned_doc):
            return None

        verified = validate_trusted_auth(auth_context)
        if doc_meta is not None:
            if doc_meta.owner_user_id is None:
                raise AuthorizationError(
                    f"Legacy unowned document '{doc_meta.document_id}' cannot be accessed under user ownership enforcement."
                )
            if doc_meta.owner_user_id != verified.user_id:
                raise AuthorizationError(
                    f"Caller '{verified.user_id}' is not authorized to access document '{doc_meta.document_id}'."
                )
        return verified.user_id

    def get_or_reextract(
        self,
        document_id: str,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """
        Retrieve a document's persisted extraction/transcript, or re-run
        extraction/transcription from the stored file when the record is missing.

        Used by the Streamlit Document Inspector and query modules.

        Returns:
            (extraction_dict, error_string) — error_string is None on success.
        """
        validated_auth = validate_trusted_auth(auth_context) if auth_context is not None else None
        meta = _call_with_auth(self.metadata.get_by_id, document_id, auth_context=validated_auth)
        self._authorize_document_access(meta, validated_auth)

        # 1. Try DB first
        cached = _call_with_auth(self.metadata.get_extraction, document_id, auth_context=validated_auth)
        if cached is not None and cached.get("extraction_status") != "failed":
            if "transcript_path" not in cached and cached.get("category") in ("audio", "videos"):
                disk_t = self.storage.get_transcript_json(document_id)
                if disk_t:
                    cached.update(disk_t)
            return cached, None

        # 2. Check disk transcript JSON for audio or video
        disk_transcript = self.storage.get_transcript_json(document_id)
        if disk_transcript:
            _call_with_auth(
                self.metadata.save_extraction,
                document_id,
                disk_transcript,
                extraction_status="success",
                auth_context=validated_auth,
            )
            return disk_transcript, None

        # 3. No record — look up the stored file and re-extract / re-transcribe
        meta = _call_with_auth(self.metadata.get_by_id, document_id, auth_context=validated_auth)
        if meta is None:
            return None, f"Document '{document_id}' not found in metadata store."

        abs_path = self.storage.base_dir / meta.storage_path
        if not abs_path.exists():
            return None, f"Physical file missing on disk: {abs_path}"

        extracted, error, ext_status = self._run_extraction_and_persist(
            document_id,
            abs_path,
            auth_context=validated_auth,
        )
        if ext_status in ("success", "partial", "failed"):
            self._apply_extraction_status_to_meta(
                meta=meta,
                category=meta.category,
                extraction_status=ext_status,
                extracted_content=extracted,
                extraction_error=error,
            )
            _call_with_auth(self.metadata.save, meta, auth_context=validated_auth)

        return extracted, error

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _handle_duplicate(
        self,
        existing: DocumentMetadata,
        validation_res: ValidationResult,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> IngestionResult:
        """
        Build and return the IngestionResult for a duplicate upload.
        Retrieves existing extraction (or re-extracts from disk) so the caller
        receives extraction data instead of None.
        """
        dup_validation = ValidationResult(
            is_valid=False,
            is_duplicate=True,
            status=ValidationStatus.DUPLICATE,
            category=validation_res.category,
            file_type=validation_res.file_type,
            mime_type=validation_res.mime_type,
            file_size_bytes=validation_res.file_size_bytes,
            sha256_hash=validation_res.sha256_hash,
            safe_filename=validation_res.safe_filename,
            existing_document_id=existing.document_id,
            error_message=(
                f"Duplicate file: matches existing document "
                f"'{existing.original_filename}' (ID: {existing.document_id})."
            ),
            details={
                "duplicate_of": existing.document_id,
                "original_name": existing.original_filename,
                "stored_at": existing.upload_timestamp,
            },
        )

        validated_auth = validate_trusted_auth(auth_context) if auth_context is not None else None
        # Retrieve extraction — may trigger re-extraction if record missing
        extracted_content, extraction_error = self.get_or_reextract(
            existing.document_id,
            auth_context=validated_auth,
        )
        extraction_stats = _call_with_auth(
            self.metadata.get_extraction_stats,
            existing.document_id,
            auth_context=validated_auth,
        )
        db_ext_status = (extraction_stats or {}).get("extraction_status")
        if db_ext_status in ("failed", "partial") and extracted_content is not None:
            extraction_status = "failed" if db_ext_status == "failed" else "retrieved"
        elif extracted_content is not None and not extraction_error:
            extraction_status = "retrieved"
        elif extraction_error:
            extraction_status = "failed"
        else:
            extraction_status = "not_applicable"

        # Retrieve chunks and vector count from existing document
        chunks = _call_with_auth(
            self.metadata.get_chunks,
            existing.document_id,
            auth_context=validated_auth,
        )
        vector_count = _call_with_auth(
            self.vector_store.count_by_document,
            existing.document_id,
            auth_context=validated_auth,
        )

        # If chunks/vectors not yet generated for this existing doc, generate them only if indexable
        if not chunks and self._has_indexable_content(extracted_content, extraction_status):
            suffix = Path(existing.storage_path).suffix.lower()
            chunks = self._build_chunks(existing.document_id, existing.original_filename, extracted_content, suffix)
            if chunks:
                chunks = verify_chunk_tokens(chunks)
                self._attach_ownership_to_chunks(chunks, existing)
                _call_with_auth(
                    self.metadata.save_chunks,
                    existing.document_id,
                    chunks,
                    auth_context=validated_auth,
                )
                vector_count = _call_with_auth(
                    self.vector_store.update_document,
                    existing.document_id,
                    chunks,
                    owner_user_id=existing.owner_user_id,
                    session_id=existing.session_id,
                    visibility=existing.visibility,
                    source_type="uploaded_document",
                    auth_context=validated_auth,
                )

        embedding_status = "retrieved" if vector_count > 0 else "not_applicable"

        return IngestionResult(
            success=False,
            upload_success=False,
            document_id=existing.document_id,
            validation_result=dup_validation,
            metadata=existing,
            extracted_content=extracted_content,
            extraction_error=extraction_error,
            extraction_status=extraction_status,
            preprocessed_content=chunks if chunks else None,
            embedding_status=embedding_status,
            vector_count=vector_count,
            message=(
                f"Duplicate detected: File is identical to document '{existing.document_id}'. "
                "Existing extraction and vector data returned."
            ),
        )

    def delete_document(
        self,
        document_id: str,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> bool:
        """
        Completely deletes a document after enforcing ownership checks:
        1. Deletes associated vectors from vector store.
        2. Deletes chunks, extraction records, and metadata from relational store.
        3. Deletes physical file and any transcript JSON from disk.

        Returns True if records or files were removed.
        """
        validated_auth = validate_trusted_auth(auth_context) if auth_context is not None else None
        doc_meta = _call_with_auth(self.metadata.get_by_id, document_id, auth_context=validated_auth)
        self._authorize_document_access(doc_meta, validated_auth)
        deleted_file = False
        if doc_meta:
            deleted_file = self.storage.delete_file(doc_meta.storage_path)
            self.storage.delete_transcript_json(document_id)

        # 1. Delete from vector store
        _call_with_auth(self.vector_store.delete_document, document_id, auth_context=validated_auth)

        # 2. Delete from metadata store (metadata, extraction, and chunks)
        deleted_meta = _call_with_auth(self.metadata.delete, document_id, auth_context=validated_auth)
        return deleted_meta or deleted_file

    def reprocess_document(
        self,
        document_id: str,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> Optional[IngestionResult]:
        """
        Reprocesses an existing document without creating duplicate records:
        re-extracts, re-chunks, regenerates embeddings, and updates vector and metadata stores.
        """
        validated_auth = validate_trusted_auth(auth_context) if auth_context is not None else None
        doc_meta = _call_with_auth(self.metadata.get_by_id, document_id, auth_context=validated_auth)
        self._authorize_document_access(doc_meta, validated_auth)
        if not doc_meta:
            return None

        abs_path = self.storage.base_dir / doc_meta.storage_path
        if not abs_path.exists():
            return None

        extracted_content, extraction_error = self.get_or_reextract(document_id, auth_context=validated_auth)
        extraction_stats = _call_with_auth(
            self.metadata.get_extraction_stats,
            document_id,
            auth_context=validated_auth,
        )
        rep_status = (extraction_stats or {}).get("extraction_status") or (
            "failed" if extraction_error else ("success" if extracted_content else "not_applicable")
        )
        suffix = abs_path.suffix.lower()
        chunks = []
        if self._has_indexable_content(extracted_content, rep_status):
            chunks = self._build_chunks(document_id, doc_meta.original_filename, extracted_content, suffix)
            if chunks:
                chunks = verify_chunk_tokens(chunks)

        vector_count = 0
        embedding_status = "not_applicable"
        embedding_error = None
        if chunks:
            try:
                self._attach_ownership_to_chunks(chunks, doc_meta)
                _call_with_auth(
                    self.metadata.save_chunks,
                    document_id,
                    chunks,
                    auth_context=validated_auth,
                )
                vector_count = _call_with_auth(
                    self.vector_store.update_document,
                    document_id,
                    chunks,
                    owner_user_id=doc_meta.owner_user_id,
                    session_id=doc_meta.session_id,
                    visibility=doc_meta.visibility,
                    source_type="uploaded_document",
                    auth_context=validated_auth,
                )
                embedding_status = "indexed"
                doc_meta.status = "indexed"
                _call_with_auth(self.metadata.save, doc_meta, auth_context=validated_auth)
            except Exception as exc:
                embedding_error = str(exc)
                embedding_status = "failed"
        else:
            # Ensure stale chunks/vectors never linger when reprocess extraction fails or is empty
            _call_with_auth(self.vector_store.delete_document, document_id, auth_context=validated_auth)
            _call_with_auth(self.metadata.delete_chunks, document_id, auth_context=validated_auth)

        val_res = ValidationResult(
            is_valid=True,
            category=doc_meta.category,
            file_type=doc_meta.file_type,
            mime_type=doc_meta.mime_type,
            file_size_bytes=doc_meta.file_size_bytes,
            sha256_hash=doc_meta.sha256_hash,
            safe_filename=doc_meta.safe_filename,
        )

        return IngestionResult(
            success=True,
            upload_success=False,
            document_id=document_id,
            validation_result=val_res,
            metadata=doc_meta,
            extracted_content=extracted_content,
            extraction_error=extraction_error,
            extraction_status=rep_status,
            preprocessed_content=chunks if chunks else None,
            embedding_status=embedding_status,
            embedding_error=embedding_error,
            vector_count=vector_count,
            message=f"Document '{document_id}' successfully reprocessed and indexed.",
        )

    def _build_chunks(
        self,
        doc_id: str,
        filename: str,
        extracted_content: Dict[str, Any],
        suffix: str,
    ) -> List[Dict[str, Any]]:
        """Splits extracted document content into structured chunks with metadata."""
        file_type = extracted_content.get("file_type", "")
        chunks_result: List[Dict[str, Any]] = []

        if file_type == "pdf":
            pages = remove_repeated_headers_footers(
                extracted_content.get("pages", [])
            )
            all_chunks: List[Dict[str, Any]] = []
            for page in pages:
                text = preprocess_text(page.get("text", ""))
                if text:
                    chunks = recursive_chunking(text)
                    for chunk in chunks:
                        all_chunks.append({
                            "text": chunk,
                            "page_number": page.get("page_number"),
                            "is_scanned": page.get("is_scanned", False),
                            "extraction_method": page.get("extraction_method", "pymupdf"),
                        })

            if all_chunks:
                chunks_only = [item["text"] for item in all_chunks]
                chunks_result = attach_chunk_metadata(
                    chunks_only, doc_id, filename, file_type
                )
                for index, chunk in enumerate(chunks_result):
                    chunk["chunk_index"] = index
                    chunk["page_number"] = all_chunks[index]["page_number"]
                    chunk["is_scanned"] = all_chunks[index]["is_scanned"]
                    chunk["extraction_method"] = all_chunks[index]["extraction_method"]

        elif file_type == "docx":
            text_parts = extracted_content.get("paragraphs", [])
            table_parts: List[str] = []
            for t_idx, table in enumerate(extracted_content.get("tables", []), start=1):
                if isinstance(table, list):
                    for row_index, row in enumerate(table, start=1):
                        if isinstance(row, list):
                            row_text = " | ".join(str(cell).strip() for cell in row if str(cell).strip())
                        else:
                            row_text = str(row).strip()
                        if row_text:
                            table_parts.append(f"Table {t_idx} Row {row_index}: {row_text}")

            combined_text = "\n".join(text_parts)
            if table_parts:
                combined_text += "\n\n" + "\n".join(table_parts)

            text = preprocess_text(combined_text)
            if text:
                chunks = recursive_chunking(text)
                chunks_result = attach_chunk_metadata(
                    chunks, doc_id, filename, file_type
                )

        elif file_type == "txt":
            raw_text = extracted_content.get("raw_text") or extracted_content.get("text", "")
            text = preprocess_text(raw_text)
            if text:
                chunks = recursive_chunking(text)
                chunks_result = attach_chunk_metadata(
                    chunks, doc_id, filename, file_type
                )

        elif (
            file_type in ("image", "images")
            or extracted_content.get("category") == "images"
            or suffix in IMAGE_EXTENSIONS
        ):
            raw_text = extracted_content.get("raw_text") or extracted_content.get("text", "")
            text = preprocess_text(raw_text)
            if text:
                chunks = recursive_chunking(text)
                chunks_result = attach_chunk_metadata(
                    chunks, doc_id, filename, "image"
                )
                for index, chunk in enumerate(chunks_result):
                    chunk["chunk_index"] = index
                    chunk["category"] = "images"
                    chunk["media_type"] = "image"
                    chunk["page_number"] = 1
                    chunk["extraction_method"] = extracted_content.get(
                        "extraction_method", "tesseract_ocr"
                    )

        elif (
            file_type in ("audio", "video")
            or extracted_content.get("category") in ("audio", "videos")
            or suffix in AUDIO_EXTENSIONS
            or suffix in VIDEO_EXTENSIONS
        ):
            segments = extracted_content.get("segments", [])
            cat = extracted_content.get(
                "category", "videos" if suffix in VIDEO_EXTENSIONS else "audio"
            )

            if segments:
                all_chunks = []
                current_texts = []
                chunk_start = segments[0].get("start", 0.0)
                chunk_end = segments[0].get("end", 0.0)
                current_char_count = 0

                for seg in segments:
                    seg_text = seg.get("text", "").strip()
                    if not seg_text:
                        continue
                    if current_char_count + len(seg_text) > 400 and current_texts:
                        combined_text = " ".join(current_texts)
                        preprocessed = preprocess_text(combined_text)
                        if preprocessed:
                            all_chunks.append({
                                "text": preprocessed,
                                "start_time": chunk_start,
                                "end_time": chunk_end,
                                "timestamp": f"[{format_timestamp(chunk_start)} -> {format_timestamp(chunk_end)}]",
                            })
                        current_texts = [seg_text]
                        chunk_start = seg.get("start", 0.0)
                        chunk_end = seg.get("end", 0.0)
                        current_char_count = len(seg_text)
                    else:
                        current_texts.append(seg_text)
                        chunk_end = seg.get("end", 0.0)
                        current_char_count += len(seg_text) + 1

                if current_texts:
                    combined_text = " ".join(current_texts)
                    preprocessed = preprocess_text(combined_text)
                    if preprocessed:
                        all_chunks.append({
                            "text": preprocessed,
                            "start_time": chunk_start,
                            "end_time": chunk_end,
                            "timestamp": f"[{format_timestamp(chunk_start)} -> {format_timestamp(chunk_end)}]",
                        })

                if all_chunks:
                    chunk_texts = [c["text"] for c in all_chunks]
                    chunks_result = attach_chunk_metadata(
                        chunk_texts, doc_id, filename, file_type or cat
                    )
                    for idx, c in enumerate(chunks_result):
                        c["chunk_index"] = idx
                        c["category"] = cat
                        c["start_time"] = all_chunks[idx]["start_time"]
                        c["end_time"] = all_chunks[idx]["end_time"]
                        c["timestamp"] = all_chunks[idx]["timestamp"]
                        c["media_type"] = "video" if cat == "videos" else "audio"
            else:
                raw_text = extracted_content.get("raw_text") or extracted_content.get("text", "")
                text = preprocess_text(raw_text)
                if text:
                    chunks = recursive_chunking(text)
                    chunks_result = attach_chunk_metadata(
                        chunks, doc_id, filename, file_type or cat
                    )
                    for idx, c in enumerate(chunks_result):
                        c["chunk_index"] = idx
                        c["category"] = cat
                        c["media_type"] = "video" if cat == "videos" else "audio"

        return chunks_result

    @staticmethod
    def _has_indexable_content(
        extracted_content: Optional[Dict[str, Any]],
        extraction_status: str,
    ) -> bool:
        """Prevents failed, error-only, or completely empty extraction payloads from entering chunking/indexing."""
        if extraction_status in ("failed", "not_applicable") or not isinstance(extracted_content, dict):
            return False
        raw_text = str(extracted_content.get("raw_text") or extracted_content.get("text") or "").strip()
        segments = extracted_content.get("segments") or []
        has_segments = any(
            isinstance(seg, dict) and str(seg.get("text") or "").strip()
            for seg in segments
        )
        if not raw_text and not has_segments:
            return False
        if extracted_content.get("success") is False:
            return False
        return True

    @staticmethod
    def _classify_document_extraction(extracted: Dict[str, Any]) -> Tuple[str, Optional[str]]:
        """Classifies document extraction outcome into ('success' | 'partial' | 'failed', error_msg)."""
        raw_text = str(extracted.get("raw_text") or extracted.get("text") or "").strip()
        char_count = int(extracted.get("char_count", 0) or len(raw_text))
        explicit_err = extracted.get("error")
        if explicit_err:
            return ("partial", str(explicit_err)) if char_count > 0 else ("failed", str(explicit_err))

        if extracted.get("file_type") == "pdf":
            pages = extracted.get("pages") or []
            failed_scanned = [
                p.get("page_number")
                for p in pages
                if isinstance(p, dict)
                and p.get("is_scanned")
                and p.get("extraction_method") in ("ocr_failed", "ocr_unavailable", "ocr_empty")
            ]
            if failed_scanned:
                reason = f"OCR failed or unavailable for scanned PDF page(s): {failed_scanned}."
                return ("partial", reason) if char_count > 0 else ("failed", reason)
        return "success", None

    @staticmethod
    def _apply_extraction_status_to_meta(
        *,
        meta: DocumentMetadata,
        category: str,
        extraction_status: str,
        extracted_content: Optional[Dict[str, Any]],
        extraction_error: Optional[str],
    ) -> None:
        """Applies unified extraction status and auxiliary JSON metadata to `DocumentMetadata`."""
        if extraction_status == "success":
            if category in ("audio", "videos"):
                meta.status = "transcribed"
            elif category == "images":
                meta.status = "ocr_extracted"
            else:
                meta.status = "extracted"
        elif extraction_status == "partial":
            meta.status = "partially_extracted"
        elif extraction_status == "failed":
            meta.status = "extraction_failed"
        else:
            meta.status = "stored"

        if category in ("audio", "videos") and isinstance(extracted_content, dict):
            extra_meta: Dict[str, Any] = {
                "transcription_status": extraction_status,
                "transcript_path": extracted_content.get("transcript_path", f"transcripts/{meta.document_id}.json"),
                "duration": extracted_content.get("duration", 0.0),
                "language": extracted_content.get("language", "unknown"),
                "segment_count": extracted_content.get("segment_count", 0),
            }
            if extraction_error:
                extra_meta["error"] = extraction_error
            meta.metadata_json = json.dumps(extra_meta)
        elif category == "images" and isinstance(extracted_content, dict):
            extra_meta = {
                "ocr_status": extraction_status,
                "extraction_method": extracted_content.get("extraction_method", "tesseract_ocr"),
                "char_count": extracted_content.get("char_count", 0),
                "word_count": extracted_content.get("word_count", 0),
            }
            if extraction_error:
                extra_meta["error"] = extraction_error
            meta.metadata_json = json.dumps(extra_meta)
        elif extraction_error and extraction_status in ("partial", "failed"):
            meta.metadata_json = json.dumps({
                "extraction_status": extraction_status,
                "error": extraction_error,
            })

    def _run_extraction_and_persist(
        self,
        document_id: str,
        abs_path: Path,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], str]:
        """
        Run text extraction, audio transcription, or video processing for a supported file type and persist the result.

        Returns:
            (extracted_content, extraction_error, extraction_status)
            extraction_status is one of: 'success' | 'partial' | 'failed' | 'not_applicable'
        """
        def _save_ext(*a: Any, **kw: Any) -> Any:
            return _call_with_auth(self.metadata.save_extraction, *a, auth_context=auth_context, **kw)

        ext = Path(abs_path).suffix.lower()

        # Handle Audio Transcription
        if ext in AUDIO_EXTENSIONS:
            try:
                transcript = transcribe_audio(abs_path)
                if not transcript.get("success", False):
                    error_msg = transcript.get("error") or "Audio transcription failed."
                    logger.error("Audio transcription failed: doc_id=%s error=%s", document_id, error_msg)
                    _save_ext(
                        document_id,
                        {
                            "file_type": ext.lstrip("."),
                            "category": "audio",
                            "raw_text": "",
                            "char_count": 0,
                            "word_count": 0,
                            "segments": [],
                        },
                        extraction_status="failed",
                        error_message=error_msg,
                    )
                    return None, error_msg, "failed"

                # Save JSON transcript on disk
                _, rel_transcript_path = self.storage.save_transcript_json(document_id, transcript)
                transcript["transcript_path"] = rel_transcript_path
                ext_err = transcript.get("error")
                status_val = "partial" if ext_err else "success"
                _save_ext(
                    document_id,
                    transcript,
                    extraction_status=status_val,
                    error_message=ext_err,
                )
                logger.info(
                    "Audio transcription %s: doc_id=%s duration=%.2fs segments=%d",
                    status_val,
                    document_id,
                    transcript.get("duration", 0.0),
                    transcript.get("segment_count", 0),
                )
                return transcript, ext_err, status_val
            except Exception as exc:
                error_msg = str(exc)
                logger.error("Audio transcription failed: doc_id=%s error=%s", document_id, error_msg)
                _save_ext(
                    document_id,
                    {
                        "file_type": ext.lstrip("."),
                        "category": "audio",
                        "raw_text": "",
                        "char_count": 0,
                        "word_count": 0,
                        "segments": [],
                    },
                    extraction_status="failed",
                    error_message=error_msg,
                )
                return None, error_msg, "failed"

        # Handle Video Audio Extraction + Transcription
        elif ext in VIDEO_EXTENSIONS:
            if not self.enable_multimodal:
                return None, None, "not_applicable"

            try:
                transcript = transcribe_video(abs_path)
                if transcript.get("success"):
                    _, rel_transcript_path = self.storage.save_transcript_json(document_id, transcript)
                    transcript["transcript_path"] = rel_transcript_path
                    ext_err = transcript.get("error")
                    status_val = "partial" if ext_err else "success"
                    _save_ext(
                        document_id,
                        transcript,
                        extraction_status=status_val,
                        error_message=ext_err,
                    )
                    logger.info(
                        "Video transcription %s: doc_id=%s duration=%.2fs segments=%d",
                        status_val,
                        document_id,
                        transcript.get("duration", 0.0),
                        transcript.get("segment_count", 0),
                    )
                    return transcript, ext_err, status_val
                else:
                    # Video had no audio stream or failed audio extraction — try frame OCR fallback
                    try:
                        frame_ocr = extract_video(abs_path)
                        if frame_ocr.get("char_count", 0) > 0:
                            partial_reason = (
                                f"Audio transcription unavailable ({transcript.get('error') or 'no audio'}); "
                                "recovered text via video frame OCR."
                            )
                            _save_ext(
                                document_id,
                                frame_ocr,
                                extraction_status="partial",
                                error_message=partial_reason,
                            )
                            return frame_ocr, partial_reason, "partial"
                    except Exception:
                        pass

                    err_msg = transcript.get("error") or "Video transcription produced no text."
                    _save_ext(
                        document_id,
                        {
                            "file_type": ext.lstrip("."),
                            "category": "videos",
                            "raw_text": "",
                            "char_count": 0,
                            "word_count": 0,
                            "segments": [],
                        },
                        extraction_status="failed",
                        error_message=err_msg,
                    )
                    return None, err_msg, "failed"
            except Exception as exc:
                error_msg = str(exc)
                logger.error("Video processing failed: doc_id=%s error=%s", document_id, error_msg)
                _save_ext(
                    document_id,
                    {
                        "file_type": ext.lstrip("."),
                        "category": "videos",
                        "raw_text": "",
                        "char_count": 0,
                        "word_count": 0,
                        "segments": [],
                    },
                    extraction_status="failed",
                    error_message=error_msg,
                )
                return None, error_msg, "failed"

        # Handle Image OCR Extraction
        elif ext in IMAGE_EXTENSIONS:
            if not self.enable_multimodal:
                return None, None, "not_applicable"

            try:
                extracted = extract_image(abs_path)
                if extracted.get("extraction_method") in ("failed", "ocr_unavailable"):
                    err_msg = extracted.get("error") or (
                        "Tesseract OCR engine is not available."
                        if extracted.get("extraction_method") == "ocr_unavailable"
                        else "Image OCR extraction failed."
                    )
                    _save_ext(
                        document_id,
                        extracted,
                        extraction_status="failed",
                        error_message=err_msg,
                    )
                    return None, err_msg, "failed"
                ext_err = extracted.get("error")
                status_val = "partial" if ext_err and extracted.get("char_count", 0) > 0 else (
                    "failed" if ext_err else "success"
                )
                _save_ext(
                    document_id,
                    extracted,
                    extraction_status=status_val,
                    error_message=ext_err,
                )
                if status_val == "failed":
                    return None, str(ext_err), "failed"
                logger.info(
                    "Image OCR %s: doc_id=%s chars=%d words=%d",
                    status_val,
                    document_id,
                    extracted.get("char_count", 0),
                    extracted.get("word_count", 0),
                )
                return extracted, ext_err, status_val
            except Exception as exc:
                error_msg = str(exc)
                logger.error("Image OCR failed: doc_id=%s error=%s", document_id, error_msg)
                _save_ext(
                    document_id,
                    {
                        "file_type": ext.lstrip("."),
                        "category": "images",
                        "raw_text": "",
                        "char_count": 0,
                        "word_count": 0,
                    },
                    extraction_status="failed",
                    error_message=error_msg,
                )
                return None, error_msg, "failed"

        # Handle Document Text Extraction
        elif ext in EXTRACTABLE_EXTENSIONS:
            try:
                extracted = extract_text(abs_path)
                status_val, partial_or_err = self._classify_document_extraction(extracted)
                if status_val == "failed":
                    _save_ext(
                        document_id,
                        extracted,
                        extraction_status="failed",
                        error_message=partial_or_err,
                    )
                    logger.error("Document extraction failed: doc_id=%s error=%s", document_id, partial_or_err)
                    return None, partial_or_err, "failed"

                _save_ext(
                    document_id,
                    extracted,
                    extraction_status=status_val,
                    error_message=partial_or_err,
                )
                logger.info(
                    "Extraction %s: doc_id=%s chars=%d words=%d",
                    status_val,
                    document_id,
                    extracted.get("char_count", 0),
                    extracted.get("word_count", 0),
                )
                return extracted, partial_or_err, status_val
            except Exception as exc:
                error_msg = str(exc)
                # Persist a failed record so we don't silently retry on every dashboard load
                _save_ext(
                    document_id,
                    {"file_type": ext.lstrip("."), "raw_text": "", "char_count": 0, "word_count": 0},
                    extraction_status="failed",
                    error_message=error_msg,
                )
                logger.error("Extraction failed: doc_id=%s error=%s", document_id, error_msg)
                return None, error_msg, "failed"

        return None, None, "not_applicable"
