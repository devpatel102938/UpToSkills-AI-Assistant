"""
Unit tests for EmbeddingModelManager and EmbeddingService (Phase 4).
Tests embedding model loading, singleton caching, text embedding generation,
L2 normalization, chunk embedding enrichment, empty string edge cases, and dimension compliance.
"""

import math
import pytest
from unittest.mock import MagicMock, patch

from backend.config import EMBEDDING_MODEL_NAME
from backend.ingestion.embeddings import EmbeddingModelManager, EmbeddingService


@pytest.fixture(autouse=True)
def clean_model_singleton():
    """Ensure singleton is reset before and after each test."""
    EmbeddingModelManager.reset()
    yield
    EmbeddingModelManager.reset()


def test_embedding_model_singleton():
    """EmbeddingModelManager returns the same model instance across repeated calls."""
    m1 = EmbeddingModelManager.get_model()
    m2 = EmbeddingModelManager.get_model()
    assert m1 is m2
    assert EmbeddingModelManager.is_loaded()


def test_embedding_model_device_info():
    """Model manager provides accurate device and dimension metadata."""
    model = EmbeddingModelManager.get_model()
    dim = EmbeddingModelManager.get_dimension()
    assert dim == 384  # all-MiniLM-L6-v2 default dimension
    assert isinstance(dim, int)


def test_embedding_service_initialization():
    """EmbeddingService initializes with default or custom configuration."""
    service = EmbeddingService(model_name=EMBEDDING_MODEL_NAME, normalize=True)
    assert service.dimension == 384
    assert service.model_name == EMBEDDING_MODEL_NAME
    assert service.normalize is True


def test_embed_single_text():
    """Embedding a single string produces a 384-dimensional unit vector."""
    service = EmbeddingService()
    text = "UpToSkills Artificial Intelligence RAG document ingestion pipeline."
    vector = service.embed_text(text)

    assert isinstance(vector, list)
    assert len(vector) == 384
    assert all(isinstance(val, float) for val in vector)

    # Verify L2 normalization: sum of squares should be approximately 1.0
    l2_norm = math.sqrt(sum(v * v for v in vector))
    assert pytest.approx(l2_norm, abs=1e-3) == 1.0


def test_embed_empty_or_whitespace_text():
    """Embedding empty or whitespace-only text returns a zero vector without error."""
    service = EmbeddingService()
    zero_vec_empty = service.embed_text("")
    zero_vec_ws = service.embed_text("   \n\t  ")

    assert len(zero_vec_empty) == 384
    assert all(v == 0.0 for v in zero_vec_empty)
    assert len(zero_vec_ws) == 384
    assert all(v == 0.0 for v in zero_vec_ws)


def test_embed_texts_batch():
    """Embedding a batch of texts returns matching list of vectors."""
    service = EmbeddingService()
    texts = [
        "First chunk discussing machine learning concepts.",
        "Second chunk discussing database vector indexing.",
        "Third chunk about speech-to-text transcription.",
    ]
    vectors = service.embed_texts(texts)

    assert len(vectors) == 3
    for vec in vectors:
        assert len(vec) == 384
        l2_norm = math.sqrt(sum(v * v for v in vec))
        assert pytest.approx(l2_norm, abs=1e-3) == 1.0

    # Vectors for different texts should not be identical
    assert vectors[0] != vectors[1]


def test_embed_chunks_dict():
    """Embedding chunk dictionaries returns vectors corresponding to chunk text."""
    service = EmbeddingService()
    chunks = [
        {"chunk_id": "doc1_c0", "text": "This is chunk 0 about software engineering."},
        {"chunk_id": "doc1_c1", "text": "This is chunk 1 about system architecture."},
    ]
    vectors = service.embed_chunks(chunks)
    assert len(vectors) == 2
    assert len(vectors[0]) == 384
    assert len(vectors[1]) == 384


def test_attach_embeddings_to_chunks():
    """attach_embeddings_to_chunks mutates/enriches chunk dicts with 'embedding' key."""
    service = EmbeddingService()
    chunks = [
        {"chunk_id": "doc1_c0", "text": "Deep learning models and neural networks."},
        {"chunk_id": "doc1_c1", "text": "ChromaDB vector database for embeddings."},
    ]
    enriched = service.attach_embeddings_to_chunks(chunks)

    assert len(enriched) == 2
    for c in enriched:
        assert "embedding" in c
        assert isinstance(c["embedding"], list)
        assert len(c["embedding"]) == 384


def test_attach_embeddings_empty_list():
    """Attaching embeddings to an empty chunk list returns empty list safely."""
    service = EmbeddingService()
    res = service.attach_embeddings_to_chunks([])
    assert res == []


def test_stage2c_def15_prewarm_idempotent_threadsafe_and_device_fallback(monkeypatch):
    import subprocess
    import sys
    from concurrent.futures import ThreadPoolExecutor
    from backend.ingestion.embeddings import prewarm_embedding_model, resolve_embedding_device
    from backend.retrieval.embeddings import QueryEmbeddingService, prewarm_query_embeddings

    EmbeddingModelManager.reset()
    assert EmbeddingModelManager.is_loaded() is False

    # Importing embedding modules in a fresh Python process must NOT eagerly load SentenceTransformer
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import backend.config, backend.ingestion.embeddings as ie, backend.retrieval.embeddings as qe; "
                "assert not ie.EmbeddingModelManager.is_loaded(); "
                "assert not qe.QueryEmbeddingService.is_model_cached()"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0

    # Unsupported CUDA falls back cleanly to CPU without failing
    monkeypatch.setitem(__import__("sys").modules, "torch", MagicMock(cuda=MagicMock(is_available=lambda: False)))
    assert resolve_embedding_device("cuda") == "cpu"

    load_calls = {"count": 0}
    fake_model = MagicMock()
    fake_model.get_sentence_embedding_dimension.return_value = 384
    fake_model.encode.return_value = [[1.0] + [0.0] * 383]

    def _fake_st_ctor(*args, **kwargs):
        load_calls["count"] += 1
        return fake_model

    monkeypatch.setitem(
        __import__("sys").modules,
        "sentence_transformers",
        MagicMock(SentenceTransformer=_fake_st_ctor),
    )

    # Concurrent cold start initializes model strictly once
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: prewarm_embedding_model(warmup_encode=True), range(4)))

    assert load_calls["count"] == 1
    assert sum(1 for r in results if r["loaded_now"]) == 1
    assert sum(1 for r in results if r["already_loaded"]) == 3

    # Shared QueryEmbeddingService prewarm reuses the exact same cached singleton
    q_info = prewarm_query_embeddings()
    assert q_info["already_loaded"] is True
    assert load_calls["count"] == 1
    assert QueryEmbeddingService.is_model_cached() is True