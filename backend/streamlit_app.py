"""
Streamlit Application for UpToSkills AI Assistant - RAG Document Ingestion (Phase 2).
Provides an interactive interface for file upload, validation, duplicate detection,
storage inspection, persistent extraction display, and a verification dashboard.
"""

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Optional

# Ensure backend package is discoverable regardless of current working directory
current_file = Path(__file__).resolve()
backend_dir = current_file.parent
project_root = backend_dir.parent

for p in (str(project_root), str(backend_dir)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pandas as pd
import streamlit as st

from backend.config import (
    ALLOWED_EXTENSIONS,
    CATEGORY_DIRECTORIES,
    DEFAULT_MAX_SIZES_MB,
    METADATA_DB_PATH,
    STORAGE_BASE_DIR,
)
from backend.ingestion.audio_transcriber import AUDIO_EXTENSIONS
from backend.ingestion.metadata import MetadataManager
from backend.ingestion.models import ValidationStatus
from backend.ingestion.pipeline import IngestionPipeline
from backend.ingestion.storage import StorageManager
from backend.ingestion.text_extractor import (
    EXTRACTABLE_EXTENSIONS,
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
)
from backend.ingestion.validator import FileValidator
from backend.retrieval.auth import (
    AuthenticationError,
    AuthorizationError,
    TestingAuthProvider,
    TrustedAuthContext,
)


def _configure_page_and_styles() -> None:
    """Applies Streamlit page configuration and styling strictly at runtime (never on import)."""
    st.set_page_config(
        page_title="UpToSkills RAG Ingestion Pipeline",
        page_icon="📁",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        .main-header {
            font-size: 2.1rem;
            font-weight: 700;
            color: #1E3A8A;
            margin-bottom: 0.2rem;
        }
        .sub-header {
            font-size: 1.05rem;
            color: #4B5563;
            margin-bottom: 1.5rem;
        }
        .status-badge-valid {
            background-color: #DEF7EC;
            color: #03543F;
            padding: 4px 8px;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.85rem;
        }
        .status-badge-duplicate {
            background-color: #FEF08A;
            color: #713F12;
            padding: 4px 8px;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.85rem;
        }
        .status-badge-invalid {
            background-color: #FDE8E8;
            color: #9B1C1C;
            padding: 4px 8px;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.85rem;
        }
        .metric-card {
            background: #F9FAFB;
            border: 1px solid #E5E7EB;
            padding: 1rem;
            border-radius: 8px;
            text-align: center;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def resolve_streamlit_auth_context(
    *,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> TrustedAuthContext:
    """
    Fail-closed session gate for the legacy developer ingestion UI.
    Requires explicit non-production opt-in (`RAG_ENABLE_LEGACY_INGESTION_UI=true`)
    and a non-empty user identifier to mint a server-sealed `TrustedAuthContext`.
    """
    env_name = os.getenv("RAG_ENV", "development").strip().lower()
    ui_enabled = os.getenv("RAG_ENABLE_LEGACY_INGESTION_UI", "false").strip().lower() in (
        "true",
        "1",
        "yes",
        "on",
    )
    if env_name == "production" or not ui_enabled:
        raise AuthorizationError(
            "Legacy developer ingestion UI is disabled by default (fail-closed). "
            "Set RAG_ENABLE_LEGACY_INGESTION_UI=true in a non-production environment to enable it."
        )
    clean_user = (user_id or "").strip()
    if not clean_user:
        raise AuthorizationError(
            "An authenticated user_id is required before accessing uploaded documents."
        )
    clean_session = (session_id or "").strip() or "streamlit_dev_session"
    return TestingAuthProvider().authenticate(user_id=clean_user, session_id=clean_session)


@st.cache_resource
def get_pipeline() -> IngestionPipeline:
    """Initializes and caches the ingestion pipeline components with ownership enforcement."""
    validator = FileValidator()
    storage = StorageManager(base_dir=STORAGE_BASE_DIR)
    metadata = MetadataManager(db_path=METADATA_DB_PATH)
    return IngestionPipeline(
        validator=validator,
        storage_manager=storage,
        metadata_manager=metadata,
        require_owner=True,
    )


def format_bytes(num_bytes: int) -> str:
    """Formats bytes into human-readable strings (KB, MB, GB)."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    elif num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    elif num_bytes < 1024 * 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    else:
        return f"{num_bytes / (1024 * 1024 * 1024):.2f} GB"


def render_extraction(
    extracted: dict,
    document_id: Optional[str] = None,
    key_prefix: Optional[str] = None,
) -> None:
    """
    Renders an extraction payload dict into Streamlit widgets.
    Handles PDF, DOCX, TXT, and Audio uniformly with stable, unique widget keys
    to prevent StreamlitDuplicateElementId errors when multiple files are rendered simultaneously.

    Parameters:
        extracted: Dictionary containing extraction metadata, raw text, pages, tables,
                   or audio transcript segments.
        document_id: Optional unique document ID (e.g., 'doc_abc123').
        key_prefix: Optional prefix for widget keys (e.g., 'upload_0' or 'inspect').
    """
    file_type = extracted.get("file_type", "")

    # Establish a stable, unique identifier for widget keys
    stable_id = (
        document_id
        or extracted.get("document_id")
        or extracted.get("doc_id")
        or ""
    )
    if not stable_id:
        content_repr = json.dumps(extracted, sort_keys=True, default=str)
        stable_id = hashlib.sha256(content_repr.encode("utf-8")).hexdigest()[:12]

    base_key = f"{key_prefix}_{stable_id}" if key_prefix else f"ext_{stable_id}"

    # Extraction statistics header
    char_count = extracted.get("char_count", 0)
    word_count = extracted.get("word_count", 0)
    st.caption(
        f"**Extraction stats:** {char_count:,} characters · {word_count:,} words"
        + (f" · {extracted['total_pages']} pages" if file_type == "pdf" and "total_pages" in extracted else "")
    )

    if file_type == "pdf":
        pages = extracted.get("pages", [])
        if extracted.get("is_scanned"):
            if extracted.get("ocr_applied"):
                st.warning("⚠️ Scanned PDF detected: Tesseract OCR fallback was successfully applied.")
            else:
                st.info("ℹ️ Scanned PDF detected: minimal digital text found.")

        if not any(p.get("text") for p in pages):
            st.info(
                "No extractable text found in this PDF (may be scanned without OCR)."
            )
        else:
            for page in pages:
                label = f"Page {page.get('page_number', '?')}"
                if page.get("extraction_method") == "ocr_fallback":
                    label += " [OCR Fallback]"
                if page.get("char_count", len(page.get("text", ""))):
                    label += f"  ({page.get('char_count', len(page.get('text', '')))} chars)"
                with st.expander(label, expanded=False):
                    st.text(page.get("text") or "No text found on this page.")

    elif file_type == "docx":
        paragraphs = extracted.get("paragraphs", [])
        tables = extracted.get("tables", [])

        if paragraphs:
            st.markdown("**Paragraphs**")
            for para in paragraphs:
                st.write(para)
        else:
            st.info("No paragraphs found in this document.")

        if tables:
            st.markdown("**Tables**")
            for t_idx, table in enumerate(tables, start=1):
                # table is List[List[str]] — rows × cols
                if table:
                    df = pd.DataFrame(table)
                    st.caption(f"Table {t_idx} — {len(table)} rows × {len(table[0])} columns")
                    st.dataframe(df, use_container_width=True, hide_index=True)

    elif file_type == "txt":
        raw = extracted.get("raw_text") or extracted.get("text", "")
        st.text_area(
            "Full text content:",
            raw,
            height=300,
            key=f"{base_key}_txt_content",
        )

    elif (
        file_type in ("image", "images", "png", "jpg", "jpeg", "webp", ".png", ".jpg", ".jpeg", ".webp")
        or file_type in IMAGE_EXTENSIONS
        or extracted.get("category") == "images"
    ):
        ocr_method = extracted.get("extraction_method", "tesseract_ocr")
        raw = extracted.get("raw_text") or extracted.get("text", "")
        st.caption(f"**Image OCR ({ocr_method}):** {char_count:,} chars · {word_count:,} words")
        if raw:
            st.markdown(f"**OCR Recognized Text ({ocr_method})**")
            st.text_area(
                "Recognized Text:",
                raw,
                height=200,
                key=f"{base_key}_image_ocr",
            )
        else:
            if extracted.get("error"):
                st.warning(f"⚠️ OCR Notice: {extracted.get('error')}")
            else:
                st.info("No readable text detected in this image (or OCR engine is unavailable).")

    elif (
        extracted.get("category") in ("audio", "videos")
        or file_type in ("mp3", "wav", "m4a", "aac", "ogg", "flac", "mp4", "mov", "avi", "mkv", "webm")
    ):
        is_video = extracted.get("category") == "videos" or file_type in ("mp4", "mov", "avi", "mkv", "webm")
        media_label = "Video" if is_video else "Audio"
        media_key = "video" if is_video else "audio"
        duration = extracted.get("duration", 0.0)
        language = extracted.get("language", "unknown")
        lang_prob = extracted.get("language_probability", 0.0)
        segments = extracted.get("segments", [])
        seg_count = extracted.get("segment_count", len(segments))

        st.caption(
            f"**{media_label} Transcript:** {char_count:,} chars · {word_count:,} words · {duration:.2f}s duration · "
            f"Language: `{language}` ({lang_prob*100:.1f}%) · {seg_count} segments"
        )

        raw = extracted.get("raw_text", "")
        if raw:
            st.markdown(f"**{media_label} Transcript Full Text**")
            st.text_area(
                f"Full {media_label} Transcript:",
                raw,
                height=180,
                label_visibility="collapsed",
                key=f"{base_key}_{media_key}_transcript",
            )
        else:
            st.info(f"No speech detected in {media_label.lower()} file.")

        if segments:
            st.markdown(f"**Timestamped Segments ({len(segments)})**")
            seg_data = []
            for s in segments:
                seg_data.append({
                    "Timestamp": s.get("timestamp", f"[{s.get('start', 0):.2f} -> {s.get('end', 0):.2f}]"),
                    "Text": s.get("text", ""),
                })
            st.dataframe(pd.DataFrame(seg_data), use_container_width=True, hide_index=True)

        # Download JSON button with stable key
        st.download_button(
            label=f"📥 Download {media_label} Transcript JSON",
            data=json.dumps(extracted, indent=2, ensure_ascii=False),
            file_name=f"transcript_{stable_id}_{file_type or media_label.lower()}.json",
            mime="application/json",
            key=f"{base_key}_dl_transcript_json",
        )

    else:
        raw = extracted.get("raw_text", "")
        if raw:
            st.text_area(
                "Extracted text:",
                raw,
                height=300,
                key=f"{base_key}_raw_text",
            )
        else:
            st.info("No extractable text available for this file type.")


def main() -> None:
    """Executes the legacy developer ingestion Streamlit UI strictly with fail-closed auth."""
    _configure_page_and_styles()

    with st.sidebar:
        st.image(
            "https://raw.githubusercontent.com/streamlit/brand/main/logo/streamlit-mark-color.png",
            width=48,
        )
        st.title("UpToSkills AI")
        st.caption("RAG Ingestion Pipeline • Legacy Dev Utility")
        st.markdown("---")
        dev_user_id = st.text_input("Developer User ID", value="", key="dev_auth_user_id")
        dev_session_id = st.text_input("Session ID", value="streamlit_dev_session", key="dev_auth_session_id")

    try:
        auth_ctx = resolve_streamlit_auth_context(
            user_id=dev_user_id,
            session_id=dev_session_id,
        )
    except (AuthenticationError, AuthorizationError) as auth_err:
        st.warning(str(auth_err))
        st.stop()
        return

    pipeline = get_pipeline()
    storage_mgr = pipeline.storage
    metadata_mgr = pipeline.metadata

    authorized_doc_ids = set(
        metadata_mgr.list_authorized_document_ids(owner_user_id=auth_ctx.user_id)
    )
    all_owner_docs = [
        d for d in metadata_mgr.list_documents(limit=500) if d.document_id in authorized_doc_ids
    ]
    owner_cat_counts: dict = {}
    for d in all_owner_docs:
        owner_cat_counts[d.category] = owner_cat_counts.get(d.category, 0) + 1
    owner_total_bytes = sum(d.file_size_bytes for d in all_owner_docs)

    with st.sidebar:
        st.success(f"Authenticated dev user: `{auth_ctx.user_id}`")
        st.markdown("---")

        st.subheader("Allowed Extensions & Limits")
        st.markdown(
            f"""
            - **Documents** ({DEFAULT_MAX_SIZES_MB['documents']} MB max):
              `{', '.join(sorted(ALLOWED_EXTENSIONS['documents']))}`
            - **Images** ({DEFAULT_MAX_SIZES_MB['images']} MB max):
              `{', '.join(sorted(ALLOWED_EXTENSIONS['images']))}`
            - **Videos** ({DEFAULT_MAX_SIZES_MB['videos']} MB max):
              `{', '.join(sorted(ALLOWED_EXTENSIONS['videos']))}`
            - **Audio** ({DEFAULT_MAX_SIZES_MB['audio']} MB max):
              `{', '.join(sorted(ALLOWED_EXTENSIONS['audio']))}`
            """
        )
        st.markdown("---")

        st.subheader("Storage Configuration")
        chroma_info = f"\nChroma: {pipeline.vector_store.persist_dir.name}\nModel: {pipeline.embeddings.model_name}"
        st.code(f"Uploads: {STORAGE_BASE_DIR.name}\nDB: {METADATA_DB_PATH.name}{chroma_info}", language="text")

        st.markdown("---")
        st.write(f"**Your Cataloged Files:** {len(all_owner_docs)}")
        st.write(f"**Your Storage Used:** {format_bytes(owner_total_bytes)}")

        if st.button("🔄 Refresh Data", use_container_width=True):
            st.rerun()

    st.markdown('<div class="main-header">UpToSkills RAG Ingestion Pipeline</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Owner-Scoped Legacy Developer Ingestion Utility — PDF, DOCX, TXT, Image OCR, Audio & Video</div>',
        unsafe_allow_html=True,
    )

    tab_upload, tab_dashboard, tab_audit = st.tabs(
        ["📤 Document Upload & Ingestion", "📊 Verification Dashboard", "🛡️ Validation & Architecture Audit"]
    )

    # ══════════════════════════════════════════════════════════════════════
    # TAB 1: Document Upload & Ingestion
    # ══════════════════════════════════════════════════════════════════════
    with tab_upload:
        st.markdown("### Upload Documents, Images, Videos, or Audio")
        st.info(
            "Supported formats: **PDF, DOCX, TXT**, **PNG, JPG, JPEG, WEBP**, **MP4, MOV, AVI, MKV, WEBM**, "
            "and **MP3, WAV, M4A, AAC, OGG, FLAC**. Uploads are bound strictly to your authenticated user identity."
        )

        all_allowed = []
        for ext_set in ALLOWED_EXTENSIONS.values():
            all_allowed.extend([ext.lstrip(".") for ext in ext_set])

        uploaded_files = st.file_uploader(
            "Select or drag and drop files to ingest",
            accept_multiple_files=True,
            type=all_allowed,
            help="Upload multiple files simultaneously. Files are processed individually and validated against corruption.",
        )

        if uploaded_files:
            st.write(f"**{len(uploaded_files)} file(s) ready for ingestion.**")

            if st.button("🚀 Process & Ingest Files", type="primary", use_container_width=True):
                progress_bar = st.progress(0)
                status_text = st.empty()
                results = []

                for i, uploaded_file in enumerate(uploaded_files):
                    filename = uploaded_file.name
                    content = uploaded_file.getvalue()
                    status_text.text(f"Processing ({i+1}/{len(uploaded_files)}): {filename}...")

                    result = pipeline.process_authenticated_file(
                        filename=filename,
                        content=content,
                        auth_context=auth_ctx,
                        session_id=auth_ctx.session_id,
                    )
                    results.append(result)
                    progress_bar.progress((i + 1) / len(uploaded_files))

                status_text.text("Batch processing complete!")

                new_count = sum(1 for r in results if r.upload_success)
                duplicate_count = sum(1 for r in results if r.validation_result.is_duplicate)
                invalid_count = sum(1 for r in results if not r.success and not r.validation_result.is_duplicate)
                extracted_count = sum(1 for r in results if r.extraction_status == "success")
                indexed_vectors = sum(r.vector_count for r in results)

                col1, col2, col3, col4, col5, col6 = st.columns(6)
                with col1:
                    st.metric("Total Processed", len(results))
                with col2:
                    st.metric("New Files Stored", new_count)
                with col3:
                    st.metric("Text Extracted", extracted_count)
                with col4:
                    st.metric("Vectors Indexed", indexed_vectors)
                with col5:
                    st.metric("Duplicates", duplicate_count)
                with col6:
                    st.metric("Validation Failures", invalid_count)

                st.markdown("---")
                st.markdown("### Ingestion Results")

                for idx, res in enumerate(results):
                    val = res.validation_result
                    if res.upload_success:
                        status_badge = "✅ STORED"
                    elif val.is_duplicate:
                        status_badge = "⚠️ DUPLICATE"
                    else:
                        status_badge = "❌ INVALID"

                    ext_badge = {
                        "success": "🟢 Extracted & Saved",
                        "retrieved": "🔵 Retrieved from DB",
                        "failed": "🔴 Extraction Failed",
                        "not_applicable": "—",
                    }.get(res.extraction_status, "—")

                    vec_badge = {
                        "indexed": f"🟣 ChromaDB ({res.vector_count} vectors)",
                        "retrieved": f"🔵 ChromaDB ({res.vector_count} vectors)",
                        "failed": "🔴 Embedding Failed",
                        "not_applicable": "—",
                    }.get(res.embedding_status, "—")

                    with st.expander(
                        f"{status_badge} · {ext_badge} · {vec_badge} — {val.safe_filename or 'File'}",
                        expanded=True,
                    ):
                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.write(f"**Original Filename:** `{res.metadata.original_filename if res.metadata else val.safe_filename}`")
                            st.write(f"**Document ID:** `{res.document_id or 'N/A'}`")
                            st.write(f"**Category:** `{val.category or 'N/A'}`")
                            st.write(f"**MIME Type:** `{val.mime_type or 'N/A'}`")
                        with col_b:
                            st.write(f"**File Size:** `{format_bytes(val.file_size_bytes)}`")
                            st.write(f"**SHA-256:** `{val.sha256_hash[:16]}...`" if val.sha256_hash else "**SHA-256:** `N/A`")
                            st.write(f"**Upload Status:** {res.message}")
                            st.write(f"**Extraction Status:** `{res.extraction_status}`")
                            st.write(f"**Embedding Status:** `{res.embedding_status}` ({res.vector_count} vectors)")

                        if val.sha256_hash:
                            st.caption(f"Full SHA-256 Digest: `{val.sha256_hash}`")
                        if res.embedding_error:
                            st.warning(f"Vector Indexing Error: {res.embedding_error}")

                        if val.category == "audio" and res.metadata:
                            try:
                                audio_data = storage_mgr.read_file(res.metadata.storage_path)
                                st.audio(audio_data, format=f"audio/{val.file_type.lstrip('.')}")
                            except Exception:
                                pass
                        elif val.category == "videos" and res.metadata:
                            try:
                                video_data = storage_mgr.read_file(res.metadata.storage_path)
                                st.video(video_data)
                            except Exception:
                                pass
                        elif val.category == "images" and res.metadata:
                            try:
                                img_data = storage_mgr.read_file(res.metadata.storage_path)
                                st.image(img_data, caption=val.safe_filename, use_container_width=True)
                            except Exception:
                                pass

                        st.markdown("---")
                        st.markdown("#### 📄 Extracted Content / Transcript")
                        if res.extraction_error:
                            st.error(f"Extraction / transcription failed: {res.extraction_error}")
                        elif res.extracted_content:
                            render_extraction(
                                res.extracted_content,
                                document_id=res.document_id,
                                key_prefix=f"upload_{idx}",
                            )
                        elif res.extraction_status == "not_applicable":
                            st.info("Text extraction is not applicable for this file type.")
                        else:
                            st.warning("No extracted text or transcript available.")

                        if res.preprocessed_content:
                            st.markdown("---")
                            st.markdown(f"#### 🧩 Preprocessed Chunks ({len(res.preprocessed_content)})")
                            with st.expander(f"View {len(res.preprocessed_content)} chunks with token estimates", expanded=False):
                                for c_idx, chunk in enumerate(res.preprocessed_content):
                                    page_info = f" · Page {chunk['page_number']}" if chunk.get("page_number") else ""
                                    time_info = f" · Timestamp: {chunk['timestamp']}" if chunk.get("timestamp") else ""
                                    token_info = f" · ~{chunk.get('estimated_tokens', '?')} tokens"
                                    within_limit = "✅ Within limit" if chunk.get("within_token_limit", True) else "⚠️ Exceeds limit"
                                    st.markdown(f"**Chunk {c_idx + 1}** ({within_limit}{page_info}{time_info}{token_info})")
                                    st.text(chunk.get("text", ""))

    # ══════════════════════════════════════════════════════════════════════
    # TAB 2: Verification Dashboard
    # ══════════════════════════════════════════════════════════════════════
    with tab_dashboard:
        st.markdown("### Your Ingested Documents Registry")

        kpi_col1, kpi_col2, kpi_col3, kpi_col4, kpi_col5, kpi_col6 = st.columns(6)
        with kpi_col1:
            st.metric("Your Ingested", len(all_owner_docs))
        with kpi_col2:
            st.metric("Your Storage", format_bytes(owner_total_bytes))
        with kpi_col3:
            st.metric("Documents", owner_cat_counts.get("documents", 0))
        with kpi_col4:
            st.metric("Images", owner_cat_counts.get("images", 0))
        with kpi_col5:
            st.metric("Videos", owner_cat_counts.get("videos", 0))
        with kpi_col6:
            st.metric("Audio", owner_cat_counts.get("audio", 0))

        st.markdown("---")

        filt_col1, filt_col2 = st.columns([1, 3])
        with filt_col1:
            category_filter = st.selectbox(
                "Filter by Category",
                options=["All", "Documents", "Images", "Videos", "Audio"],
                index=0,
            )
        with filt_col2:
            search_query = st.text_input(
                "Search Documents",
                placeholder="Search by original filename or Document ID...",
            )

        docs = [
            d
            for d in metadata_mgr.list_documents(
                category=category_filter,
                search=search_query,
                limit=200,
            )
            if d.document_id in authorized_doc_ids
        ]

        if docs:
            table_data = []
            for d in docs:
                stats = metadata_mgr.get_extraction_stats(d.document_id)
                vec_cnt = pipeline.vector_store.count_by_document(d.document_id)
                table_data.append(
                    {
                        "Document ID": d.document_id,
                        "Original Filename": d.original_filename,
                        "Category": d.category,
                        "Type": d.file_type,
                        "Size": format_bytes(d.file_size_bytes),
                        "SHA-256": d.sha256_hash[:12] + "...",
                        "Upload Date": d.upload_timestamp[:19].replace("T", " "),
                        "Upload Status": d.status,
                        "Extraction": stats["extraction_status"] if stats else "not extracted",
                        "Words": str(stats["word_count"]) if (stats and stats.get("word_count") is not None) else "—",
                        "Vectors": str(vec_cnt) if vec_cnt > 0 else "—",
                    }
                )

            df = pd.DataFrame(table_data)
            st.dataframe(df, use_container_width=True, hide_index=True)

            st.markdown("---")
            st.subheader("🔍 Single Document Deep Inspector")

            doc_options = {f"{d.original_filename} ({d.document_id})": d for d in docs}
            selected_label = st.selectbox("Select document to inspect:", options=list(doc_options.keys()))

            if selected_label:
                selected_doc = doc_options[selected_label]
                disk_exists = storage_mgr.file_exists(selected_doc.storage_path)

                insp_col1, insp_col2 = st.columns([2, 1])
                with insp_col1:
                    st.write(f"**Document ID:** `{selected_doc.document_id}`")
                    st.write(f"**Original Filename:** `{selected_doc.original_filename}`")
                    st.write(f"**Safe Stored Name:** `{selected_doc.safe_filename}`")
                    st.write(f"**Category:** `{selected_doc.category}`")
                    st.write(f"**MIME Type:** `{selected_doc.mime_type}`")
                    st.write(f"**Size on Disk:** {format_bytes(selected_doc.file_size_bytes)}")
                    st.write(f"**Storage Relative Path:** `{selected_doc.storage_path}`")
                    st.write(f"**Upload Timestamp (UTC):** `{selected_doc.upload_timestamp}`")
                    st.write("**SHA-256 Digest:**")
                    st.code(selected_doc.sha256_hash, language="text")

                with insp_col2:
                    st.markdown("**File Persistence Status:**")
                    if disk_exists:
                        st.success("✅ File exists on filesystem")
                    else:
                        st.error("❌ Physical file missing on disk")

                    ext_stats = metadata_mgr.get_extraction_stats(selected_doc.document_id)
                    if ext_stats:
                        st.markdown("**Extraction Summary:**")
                        st.write(f"Status: `{ext_stats['extraction_status']}`")
                        st.write(f"Characters: `{ext_stats['char_count']:,}`")
                        st.write(f"Words: `{ext_stats['word_count']:,}`")
                        if ext_stats.get("page_count"):
                            st.write(f"Pages: `{ext_stats['page_count']}`")
                        st.write(f"Extracted at: `{ext_stats['extracted_at'][:19]}`")

                    doc_vec_count = pipeline.vector_store.count_by_document(selected_doc.document_id)
                    st.markdown("**Vector Store Status:**")
                    if doc_vec_count > 0:
                        st.success(f"✅ {doc_vec_count} vectors indexed in `{pipeline.vector_store.collection_name}`")
                    else:
                        st.info("No vectors indexed for this document.")

                    st.markdown("**Document Management:**")
                    col_btn1, col_btn2 = st.columns(2)
                    with col_btn1:
                        if st.button("🔄 Reprocess", key=f"reprocess_btn_{selected_doc.document_id}", use_container_width=True):
                            with st.spinner("Reprocessing & indexing..."):
                                rep = pipeline.reprocess_document(selected_doc.document_id, auth_context=auth_ctx)
                                if rep and rep.success:
                                    st.success(f"Reprocessed: {rep.vector_count} vectors indexed.")
                                    st.rerun()
                                else:
                                    st.error("Reprocessing failed.")
                    with col_btn2:
                        if st.button("🗑️ Delete", key=f"delete_btn_{selected_doc.document_id}", use_container_width=True):
                            with st.spinner("Deleting..."):
                                if pipeline.delete_document(selected_doc.document_id, auth_context=auth_ctx):
                                    st.success(f"Deleted '{selected_doc.document_id}'.")
                                    st.rerun()
                                else:
                                    st.error("Deletion failed.")

                    if disk_exists:
                        try:
                            file_bytes = storage_mgr.read_file(selected_doc.storage_path)
                            if selected_doc.category == "images":
                                st.image(file_bytes, caption=selected_doc.original_filename, use_container_width=True)
                            elif selected_doc.category == "videos":
                                st.video(file_bytes)
                            elif selected_doc.category == "audio":
                                st.audio(file_bytes, format=f"audio/{selected_doc.file_type.lstrip('.')}")
                            elif selected_doc.file_type == ".pdf":
                                st.caption(f"PDF Header: {file_bytes[:16].decode('latin-1', errors='ignore')}")
                        except Exception as preview_err:
                            st.caption(f"Preview unavailable: {preview_err}")

                st.markdown("---")
                st.markdown("#### 📄 Extracted Text / Transcript")

                is_extractable = (
                    selected_doc.file_type in EXTRACTABLE_EXTENSIONS
                    or selected_doc.file_type in AUDIO_EXTENSIONS
                    or selected_doc.file_type in IMAGE_EXTENSIONS
                    or selected_doc.file_type in VIDEO_EXTENSIONS
                    or selected_doc.category in ("documents", "audio", "images", "videos")
                )
                if not is_extractable:
                    st.info("Text extraction is not applicable for this file type.")
                else:
                    extracted, error = pipeline.get_or_reextract(selected_doc.document_id, auth_context=auth_ctx)
                    if error:
                        st.error(f"Could not retrieve or re-extract content: {error}")
                    elif extracted:
                        render_extraction(
                            extracted,
                            document_id=selected_doc.document_id,
                            key_prefix="inspect",
                        )
                    else:
                        st.warning("No extraction data available.")

                    chunks_in_db = metadata_mgr.get_chunks(selected_doc.document_id)
                    st.markdown("---")
                    st.markdown(f"#### 🧩 Processed Chunks & Vectors ({len(chunks_in_db)})")
                    if chunks_in_db:
                        with st.expander(f"View {len(chunks_in_db)} indexed chunk records in SQLite & ChromaDB", expanded=False):
                            for ch_i, chunk_item in enumerate(chunks_in_db):
                                page_str = f" · Page {chunk_item['page_number']}" if chunk_item.get("page_number") else ""
                                tok_str = f" · ~{chunk_item.get('estimated_tokens', '?')} tokens"
                                st.markdown(f"**Chunk ID:** `{chunk_item['chunk_id']}` (Index {chunk_item.get('chunk_index', ch_i)}{page_str}{tok_str})")
                                st.text_area("Chunk Text", chunk_item.get("text", ""), height=100, key=f"inspect_chk_{selected_doc.document_id}_{ch_i}", label_visibility="collapsed")
                    else:
                        st.caption("No chunk records persisted for this document.")
        else:
            st.info("No authorized documents found matching the filter criteria.")

        st.markdown("---")
        st.subheader("🔍 Owner-Scoped Vector Retrieval Sandbox")
        st.caption("Semantic search scoped strictly to your authenticated uploaded documents.")
        q_col1, q_col2 = st.columns([4, 1])
        with q_col1:
            query_input = st.text_input("Enter semantic query:", placeholder="e.g. What are the key machine learning topics?", key="vector_sandbox_query")
        with q_col2:
            top_k_val = st.number_input("Top K", min_value=1, max_value=10, value=3, step=1, key="vector_sandbox_top_k")

        if st.button("🔎 Run Vector Search", key="vector_sandbox_search_btn", type="primary"):
            if not query_input.strip():
                st.warning("Please enter a query text.")
            else:
                with st.spinner("Embedding query & searching your documents in ChromaDB..."):
                    results = pipeline.vector_store.query_by_text(
                        query_input.strip(),
                        top_k=top_k_val,
                        auth_context=auth_ctx,
                    )
                    if not results:
                        st.info("No matching vectors found for your documents.")
                    else:
                        st.success(f"Found {len(results)} matching chunks (cosine similarity ranking):")
                        for hit_idx, hit in enumerate(results, start=1):
                            score_pct = f"{hit['score'] * 100:.1f}%" if "score" in hit else "N/A"
                            dist_val = f"{hit['distance']:.4f}" if "distance" in hit else "N/A"
                            doc_id_val = hit.get("document_id", "N/A")
                            chunk_id_val = hit.get("chunk_id", "N/A")
                            meta_fn = hit.get("metadata", {}).get("filename", "")
                            fn_str = f" · File: `{meta_fn}`" if meta_fn else ""
                            with st.expander(f"#{hit_idx} · Match Score: {score_pct} (Cosine Dist: {dist_val}) · Doc: `{doc_id_val}`{fn_str}", expanded=(hit_idx == 1)):
                                st.write(f"**Chunk ID:** `{chunk_id_val}`")
                                st.markdown("**Chunk Text:**")
                                st.write(hit.get("text", ""))
                                if hit.get("metadata"):
                                    st.caption(f"Metadata: {hit['metadata']}")

    # ══════════════════════════════════════════════════════════════════════
    # TAB 3: System & Validation Audit
    # ══════════════════════════════════════════════════════════════════════
    with tab_audit:
        st.markdown("### Phase 5 System Architecture & Multimodal Ingestion Specifications")
        st.markdown(
            """
            #### 1. Ingestion Boundaries
            - **Owner-Scoped Legacy UI:** Uploads, document inspection, reprocessing, deletion, and vector search enforce fail-closed ownership verification.
            """
        )

        st.markdown("#### 2. Configured Validation Rules")
        rule_data = [
            {"Category": "Documents", "Extensions": ", ".join(ALLOWED_EXTENSIONS["documents"]), "Max Size": f"{DEFAULT_MAX_SIZES_MB['documents']} MB", "Magic Check": "%PDF- header, Word ZIP archive structure, UTF-8 text integrity"},
            {"Category": "Images", "Extensions": ", ".join(ALLOWED_EXTENSIONS["images"]), "Max Size": f"{DEFAULT_MAX_SIZES_MB['images']} MB", "Magic Check": "PNG magic signature, JPEG SOI marker, RIFF/WEBP + Pillow verification"},
            {"Category": "Videos", "Extensions": ", ".join(ALLOWED_EXTENSIONS["videos"]), "Max Size": f"{DEFAULT_MAX_SIZES_MB['videos']} MB", "Magic Check": "MP4 ftyp atom, MOV atom, RIFF AVI chunk, MKV/WEBM EBML header"},
            {"Category": "Audio", "Extensions": ", ".join(ALLOWED_EXTENSIONS["audio"]), "Max Size": f"{DEFAULT_MAX_SIZES_MB['audio']} MB", "Magic Check": "ID3/MPEG sync, RIFF/WAVE header, OggS signature, fLaC marker, ftyp atom, ADTS sync word"},
        ]
        st.table(pd.DataFrame(rule_data))

        st.markdown("#### 3. Storage & Multimodal Diagnostics")
        diag_col1, diag_col2 = st.columns(2)
        with diag_col1:
            st.write(f"**Uploads Directory:** `{STORAGE_BASE_DIR}`")
            st.write(f"**Directory Exists:** {STORAGE_BASE_DIR.exists()}")
            for cat in CATEGORY_DIRECTORIES.values():
                cat_dir = STORAGE_BASE_DIR / cat
                st.write(f"• `{cat}/`: {'Exists' if cat_dir.exists() else 'Missing'}")
            st.write(f"**ChromaDB Persist Dir:** `{pipeline.vector_store.persist_dir}`")
            st.write(f"**Collection Name:** `{pipeline.vector_store.collection_name}`")
        with diag_col2:
            st.write(f"**Metadata Database:** `{METADATA_DB_PATH}`")
            st.write(f"**Database File Exists:** {METADATA_DB_PATH.exists()}")
            st.write(f"**Database Writable:** {os.access(METADATA_DB_PATH.parent, os.W_OK)}")
            from backend.ingestion.text_extractor import is_ocr_available, get_tesseract_cmd
            from backend.ingestion.audio_transcriber import get_ffmpeg_path, is_transcription_available
            ocr_ready = is_ocr_available()
            tess_bin = get_tesseract_cmd() or "Not found on PATH"
            st.write(f"**OCR Engine:** {'✅ Available' if ocr_ready else '⚠️ Not Available'} (`{tess_bin}`)")
            try:
                get_ffmpeg_path()
                st.write("**FFmpeg Binary:** ✅ Detected")
            except Exception:
                st.write("**FFmpeg Binary:** ❌ Not Found")
            st.write(f"**Whisper Engine:** {'✅ Available' if is_transcription_available() else '❌ Missing'}")
            st.write(f"**Embedding Model:** `{pipeline.embeddings.model_name}` ({pipeline.embeddings.dimension}d, {pipeline.embeddings.device})")
            st.write(f"**Authorized Owner Documents:** {len(all_owner_docs)}")


if __name__ == "__main__":
    main()
