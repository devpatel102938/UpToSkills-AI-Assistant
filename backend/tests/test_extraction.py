"""
Unit and integration tests for text extraction, audio transcription fallback,
and persistent extraction metadata storage.
"""

import io
import struct
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from backend.ingestion.audio_transcriber import (
    AUDIO_EXTENSIONS,
    get_audio_duration,
    is_transcription_available,
    transcribe_audio,
)
from backend.ingestion.metadata import MetadataManager
from backend.ingestion.pipeline import IngestionPipeline
from backend.ingestion.text_extractor import (
    EXTRACTABLE_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    extract_docx,
    extract_pdf,
    extract_text,
    extract_txt,
)
from backend.tests.conftest import (
    create_sample_docx,
    create_sample_pdf,
    create_sample_txt,
)


def create_sample_wav(duration_seconds: float = 1.0, sample_rate: int = 8000) -> bytes:
    """Creates a minimal valid PCM WAV in-memory bytes."""
    buf = io.BytesIO()
    num_frames = int(duration_seconds * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        # Generate silence / simple tone frames
        data = struct.pack(f"<{num_frames}h", *([0] * num_frames))
        wf.writeframes(data)
    return buf.getvalue()


def test_supported_extensions_constants():
    assert ".pdf" in EXTRACTABLE_EXTENSIONS
    assert ".docx" in EXTRACTABLE_EXTENSIONS
    assert ".txt" in EXTRACTABLE_EXTENSIONS
    assert ".mp3" in AUDIO_EXTENSIONS
    assert ".wav" in AUDIO_EXTENSIONS
    assert EXTRACTABLE_EXTENSIONS < SUPPORTED_EXTENSIONS


def test_extract_txt(tmp_path):
    txt_file = tmp_path / "sample.txt"
    txt_file.write_text("Hello UpToSkills AI Assistant!\nSecond line of text.", encoding="utf-8")

    result = extract_txt(txt_file)
    assert result["file_type"] == "txt"
    assert "Hello UpToSkills" in result["raw_text"]
    assert result["char_count"] > 0
    assert result["word_count"] == 8


def test_extract_pdf(tmp_path):
    pdf_bytes = create_sample_pdf()
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(pdf_bytes)

    result = extract_pdf(pdf_file)
    assert result["file_type"] == "pdf"
    assert result["total_pages"] >= 1
    assert "pages" in result
    assert "raw_text" in result
    assert "char_count" in result
    assert "word_count" in result


def test_extract_docx(tmp_path):
    from docx import Document

    doc = Document()
    doc.add_paragraph("First paragraph for testing UpToSkills.")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Header 1"
    table.rows[0].cells[1].text = "Header 2"

    docx_file = tmp_path / "sample.docx"
    doc.save(str(docx_file))

    result = extract_docx(docx_file)
    assert result["file_type"] == "docx"
    assert "paragraphs" in result
    assert "tables" in result
    assert "raw_text" in result
    assert result["char_count"] > 0
    assert len(result["paragraphs"]) == 1
    assert len(result["tables"]) == 1


def test_extract_text_dispatcher(tmp_path):
    txt_file = tmp_path / "test.txt"
    txt_file.write_text("Testing dispatcher", encoding="utf-8")

    res = extract_text(txt_file)
    assert res["file_type"] == "txt"
    assert res["raw_text"] == "Testing dispatcher"

    # Unsupported format
    unsupported = tmp_path / "test.xyz"
    unsupported.write_text("random")
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_text(unsupported)


def test_audio_duration_calculation(tmp_path):
    wav_bytes = create_sample_wav(duration_seconds=1.5, sample_rate=8000)
    wav_file = tmp_path / "sample.wav"
    wav_file.write_bytes(wav_bytes)

    duration = get_audio_duration(wav_file)
    assert abs(duration - 1.5) < 0.1

    # Non-existent file
    assert get_audio_duration(tmp_path / "missing.wav") == 0.0


def test_audio_transcription_engine_check():
    avail = is_transcription_available()
    assert isinstance(avail, bool)


def test_audio_transcription_fallback(tmp_path):
    wav_bytes = create_sample_wav(duration_seconds=0.5)
    wav_file = tmp_path / "speech.wav"
    wav_file.write_bytes(wav_bytes)

    result = transcribe_audio(wav_file)
    assert "category" in result
    assert result["category"] == "audio"
    assert result["file_type"] == "wav"
    assert "duration" in result
    assert "segments" in result

    # When whisper/faster-whisper is not installed, it returns success: False with helpful error
    if not is_transcription_available():
        assert result["success"] is False
        err_lower = (result.get("error") or "").lower()
        assert any(tok in err_lower for tok in ("not installed", "no module named", "faster_whisper", "whisper"))


def test_audio_transcription_mocked(tmp_path):
    wav_bytes = create_sample_wav(duration_seconds=2.0)
    wav_file = tmp_path / "speech_mock.wav"
    wav_file.write_bytes(wav_bytes)

    mock_segment = MagicMock()
    mock_segment.start = 0.0
    mock_segment.end = 2.0
    mock_segment.text = "Welcome to the UpToSkills course."

    mock_info = MagicMock()
    mock_info.duration = 2.0
    mock_info.language = "en"
    mock_info.language_probability = 0.98

    mock_whisper_cls = MagicMock()
    mock_instance = mock_whisper_cls.return_value
    mock_instance.transcribe.return_value = ([mock_segment], mock_info)

    with patch.dict("sys.modules", {"faster_whisper": MagicMock(WhisperModel=mock_whisper_cls)}):
        result = transcribe_audio(wav_file)
        assert result["success"] is True
        assert result["raw_text"] == "Welcome to the UpToSkills course."
        assert result["duration"] == 2.0
        assert result["language"] == "en"
        assert len(result["segments"]) == 1
        assert result["segments"][0]["text"] == "Welcome to the UpToSkills course."


def test_metadata_extraction_persistence(metadata_manager):
    doc_id = "doc_ext_test_1"
    sample_content = {
        "file_type": "txt",
        "raw_text": "Sample persistent text.",
        "char_count": 23,
        "word_count": 3,
    }

    # Save extraction
    assert metadata_manager.save_extraction(
        document_id=doc_id,
        extraction_status="success",
        extracted_content=sample_content,
    )

    # Retrieve stats
    stats = metadata_manager.get_extraction_stats(doc_id)
    assert stats is not None
    assert stats["extraction_status"] == "success"
    assert stats["char_count"] == 23
    assert stats["word_count"] == 3

    # Retrieve full extraction payload
    payload = metadata_manager.get_extraction(doc_id)
    assert payload is not None
    assert payload["raw_text"] == "Sample persistent text."

    # Delete cascades
    assert metadata_manager.delete(doc_id)
    assert metadata_manager.get_extraction(doc_id) is None
    assert metadata_manager.get_extraction_stats(doc_id) is None


def test_pipeline_get_or_reextract(pipeline):
    txt_bytes = create_sample_txt()
    res = pipeline.process_file("course_notes.txt", txt_bytes)
    assert res.success
    assert res.document_id is not None

    # Retrieve from DB via get_or_reextract
    extracted, err = pipeline.get_or_reextract(res.document_id)
    assert err is None
    assert extracted is not None
    assert extracted["file_type"] == "txt"
    assert extracted["char_count"] > 0


# ======================================================================
# Stage 2C (DEF-11 & DEF-12): Extraction Reliability & Multimodal Config
# ======================================================================


def test_stage2c_def11_corrupt_docx_detected_and_never_indexed(tmp_path):
    import zipfile
    from backend.ingestion.storage import StorageManager
    from backend.ingestion.validator import FileValidator
    from backend.ingestion.vector_store import VectorStoreManager
    from backend.ingestion.embeddings import EmbeddingService

    # 1. FileValidator catches corrupted XML / bad CRC DOCX before storage
    bad_xml_zip = io.BytesIO()
    with zipfile.ZipFile(bad_xml_zip, "w") as zf:
        zf.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types></Types>')
        zf.writestr("word/document.xml", "NOT_XML_BINARY_GARBAGE")
    validator = FileValidator()
    val_res = validator.validate("corrupt.docx", bad_xml_zip.getvalue())
    assert val_res.is_valid is False
    assert "corrupted docx" in (val_res.error_message or "").lower()

    # 2. Direct extract_docx raises ValueError on corrupt/unreadable DOCX
    corrupt_docx = tmp_path / "broken_direct.docx"
    corrupt_docx.write_bytes(create_sample_docx())  # zip archive missing relationships/styles XML for python-docx
    with pytest.raises(ValueError, match="Corrupt or unreadable DOCX"):
        extract_docx(corrupt_docx)

    # 3. Pipeline upload passing zip header check but failing python-docx extract_docx -> failed, 0 chunks/vectors
    storage = StorageManager(base_dir=tmp_path / "storage")
    meta = MetadataManager(db_path=tmp_path / "meta.db")
    emb = EmbeddingService()
    vstore = VectorStoreManager(persist_dir=tmp_path / "chroma", collection_name="test_s2c_docx", embedding_service=emb)
    pipe = IngestionPipeline(validator=validator, storage_manager=storage, metadata_manager=meta, embedding_service=emb, vector_store=vstore)

    res = pipe.process_file("minimal_unreadable.docx", create_sample_docx())
    assert res.extraction_status == "failed"
    assert res.extraction_error is not None
    assert res.vector_count == 0
    assert meta.get_chunks(res.document_id) == []
    assert vstore.count_by_document(res.document_id) == 0


def test_stage2c_def11_failed_audio_and_partial_pdf_status(tmp_path):
    from backend.tests.conftest import create_sample_wav
    from backend.ingestion.storage import StorageManager
    from backend.ingestion.validator import FileValidator
    from backend.ingestion.vector_store import VectorStoreManager
    from backend.ingestion.embeddings import EmbeddingService

    storage = StorageManager(base_dir=tmp_path / "storage")
    meta = MetadataManager(db_path=tmp_path / "meta.db")
    emb = EmbeddingService()
    vstore = VectorStoreManager(persist_dir=tmp_path / "chroma", collection_name="test_s2c_media", embedding_service=emb)
    pipe = IngestionPipeline(validator=FileValidator(), storage_manager=storage, metadata_manager=meta, embedding_service=emb, vector_store=vstore, enable_multimodal=True)

    # 1. Failed audio transcription MUST report extraction_status="failed", not "success"
    with patch("backend.ingestion.pipeline.transcribe_audio", return_value={"success": False, "file_type": "wav", "category": "audio", "raw_text": "", "char_count": 0, "word_count": 0, "segments": [], "error": "Whisper unavailable"}):
        res_aud = pipe.process_file("broken_speech.wav", create_sample_wav(duration_s=0.3))
    assert res_aud.extraction_status == "failed"
    assert "Whisper unavailable" in (res_aud.extraction_error or "")
    assert res_aud.metadata is not None and res_aud.metadata.status == "extraction_failed"
    assert res_aud.vector_count == 0
    assert vstore.count_by_document(res_aud.document_id) == 0

    # 2. Multi-page PDF where Page 1 succeeds and Scanned Page 2 fails OCR -> extraction_status="partial"
    partial_pdf_dict = {
        "file_type": "pdf",
        "total_pages": 2,
        "raw_text": "Verified syllabus overview on page one explaining grading and attendance rules.",
        "char_count": 78,
        "word_count": 12,
        "pages": [
            {"page_number": 1, "text": "Verified syllabus overview on page one explaining grading and attendance rules.", "char_count": 78, "word_count": 12, "extraction_method": "pymupdf", "is_scanned": False},
            {"page_number": 2, "text": "", "char_count": 0, "word_count": 0, "extraction_method": "ocr_unavailable", "is_scanned": True},
        ],
        "is_scanned": True,
        "ocr_applied": False,
        "pdf_metadata": {},
        "metadata": {},
    }
    with patch("backend.ingestion.pipeline.extract_text", return_value=partial_pdf_dict):
        res_part = pipe.process_file("mixed_syllabus.pdf", create_sample_pdf())
    assert res_part.extraction_status == "partial"
    assert "[2]" in (res_part.extraction_error or "")
    assert res_part.vector_count >= 1
    stats = meta.get_extraction_stats(res_part.document_id)
    assert stats is not None and stats["extraction_status"] == "partial"

    # 3. Scanned PDF where ALL pages fail OCR and 0 text extracted -> extraction_status="failed", 0 vectors
    all_failed_pdf_dict = {
        "file_type": "pdf",
        "total_pages": 1,
        "raw_text": "",
        "char_count": 0,
        "word_count": 0,
        "pages": [
            {"page_number": 1, "text": "", "char_count": 0, "word_count": 0, "extraction_method": "ocr_unavailable", "is_scanned": True},
        ],
        "is_scanned": True,
        "ocr_applied": False,
        "pdf_metadata": {},
        "metadata": {},
    }
    distinct_scan_pdf = create_sample_pdf() + b"\n%scan-fail-case\n"
    with patch("backend.ingestion.pipeline.extract_text", return_value=all_failed_pdf_dict):
        res_scan_fail = pipe.process_file("unreadable_scan.pdf", distinct_scan_pdf)
    assert res_scan_fail.extraction_status == "failed"
    assert res_scan_fail.vector_count == 0
    assert vstore.count_by_document(res_scan_fail.document_id) == 0

    # 4. Video where audio transcription fails and frame OCR recovers partial text -> "partial"
    from backend.tests.conftest import create_sample_mp4

    frame_ocr_fallback = {
        "file_type": "video",
        "total_frames_processed": 1,
        "extracted_frames": [{"timestamp_seconds": 0.0, "text": "Slide title captured by frame OCR."}],
        "text": "Slide title captured by frame OCR.",
        "raw_text": "Slide title captured by frame OCR.",
        "char_count": 34,
        "word_count": 6,
        "extraction_method": "opencv_tesseract_ocr",
    }
    with (
        patch("backend.ingestion.pipeline.transcribe_video", return_value={"success": False, "error": "No audio stream"}),
        patch("backend.ingestion.pipeline.extract_video", return_value=frame_ocr_fallback),
    ):
        res_vid_part = pipe.process_file("silent_slides.mp4", create_sample_mp4())
    assert res_vid_part.extraction_status == "partial"
    assert "No audio stream" in (res_vid_part.extraction_error or "")
    assert res_vid_part.vector_count >= 1


def test_stage2c_def12_extension_equality_and_multimodal_env_consistency(monkeypatch, tmp_path):
    from backend.config import is_multimodal_enabled
    from backend.ingestion.storage import StorageManager
    from backend.ingestion.validator import FileValidator
    from backend.ingestion.vector_store import VectorStoreManager
    from backend.ingestion.embeddings import EmbeddingService

    # Symmetric strict-subset set equality (no _ExtractableExtensions hack)
    assert EXTRACTABLE_EXTENSIONS == {".pdf", ".docx", ".txt"}
    assert EXTRACTABLE_EXTENSIONS != SUPPORTED_EXTENSIONS
    assert SUPPORTED_EXTENSIONS != EXTRACTABLE_EXTENSIONS
    assert EXTRACTABLE_EXTENSIONS < SUPPORTED_EXTENSIONS

    # Consistent dynamic RAG_ENABLE_MULTIMODAL parsing (defaults to False)
    monkeypatch.delenv("RAG_ENABLE_MULTIMODAL", raising=False)
    assert is_multimodal_enabled() is False

    monkeypatch.setenv("RAG_ENABLE_MULTIMODAL", " false ")
    assert is_multimodal_enabled() is False

    monkeypatch.setenv("RAG_ENABLE_MULTIMODAL", " On ")
    assert is_multimodal_enabled() is True

    monkeypatch.setenv("RAG_ENABLE_MULTIMODAL", "true")
    p_enabled = IngestionPipeline(
        validator=FileValidator(),
        storage_manager=StorageManager(base_dir=tmp_path / "st1"),
        metadata_manager=MetadataManager(db_path=tmp_path / "m1.db"),
        embedding_service=EmbeddingService(),
        vector_store=VectorStoreManager(persist_dir=tmp_path / "ch1", collection_name="c_mm1"),
    )
    assert p_enabled.enable_multimodal is True

    monkeypatch.setenv("RAG_ENABLE_MULTIMODAL", "0")
    p_disabled = IngestionPipeline(
        validator=FileValidator(),
        storage_manager=StorageManager(base_dir=tmp_path / "st2"),
        metadata_manager=MetadataManager(db_path=tmp_path / "m2.db"),
        embedding_service=EmbeddingService(),
        vector_store=VectorStoreManager(persist_dir=tmp_path / "ch2", collection_name="c_mm2"),
    )
    assert p_disabled.enable_multimodal is False