"""
Reusable Query Embedding Service for Phase 8 Semantic Retrieval.

Reuses the Phase 4 singleton `EmbeddingModelManager` and `EmbeddingService`
(`all-MiniLM-L6-v2`, 384 dimensions, L2 normalized) so no duplicate models are
loaded into memory and query/document vector spaces stay strictly aligned.
"""

from __future__ import annotations

import math
import time
from typing import List, Optional, Tuple

from backend.config import EMBEDDING_DIMENSION, EMBEDDING_MODEL_NAME
from backend.ingestion.embeddings import EmbeddingModelManager, EmbeddingService, resolve_embedding_device


class QueryEmbeddingError(RuntimeError):
    """Raised on empty query, model load failure, or embedding dimension mismatch."""


class EmbeddingDimensionMismatchError(QueryEmbeddingError):
    """Raised when produced or expected vector dimension disagrees with collection spec."""


class QueryEmbeddingService:
    """
    Public Phase 8 query-embedding interface wrapping Phase 4 `EmbeddingService`
    with explicit validation, normalization checks, and latency telemetry.
    """

    def __init__(
        self,
        embedding_service: Optional[EmbeddingService] = None,
        expected_dimension: Optional[int] = None,
    ) -> None:
        self._service = embedding_service or EmbeddingService()
        self.expected_dimension = int(expected_dimension or EMBEDDING_DIMENSION)

        if not self._service.normalize_embeddings:
            raise QueryEmbeddingError(
                "QueryEmbeddingService requires embedding normalization enabled "
                "for cosine distance compatibility."
            )

    @property
    def model_name(self) -> str:
        return self._service.model_name or EMBEDDING_MODEL_NAME

    @property
    def dimension(self) -> int:
        return self.expected_dimension

    @property
    def normalize_embeddings(self) -> bool:
        return self._service.normalize_embeddings

    @staticmethod
    def is_model_cached(
        model_name: Optional[str] = None,
        device: Optional[str] = None,
    ) -> bool:
        """Reports whether the singleton SentenceTransformer is currently warm."""
        return EmbeddingModelManager.is_loaded(model_name=model_name, device=device)

    def prewarm(self, *, warmup_encode: bool = True) -> dict:
        """Warms the shared query/document embedding singleton at most once."""
        return EmbeddingModelManager.prewarm(
            model_name=self.model_name,
            device=resolve_embedding_device(self._service.device),
            normalize_embeddings=self.normalize_embeddings,
            warmup_encode=warmup_encode,
        )

    def embed_query(self, query: str) -> List[float]:
        """Generates and validates a normalized 384-d query embedding."""
        vector, _ = self.embed_query_with_metrics(query)
        return vector

    def embed_query_with_metrics(self, query: str) -> Tuple[List[float], float]:
        """
        Embeds a single non-empty query string and validates dimensionality
        and unit normalization. Returns (vector, latency_ms).
        """
        if not isinstance(query, str) or not query.strip():
            raise QueryEmbeddingError("Cannot embed an empty or non-string query.")

        cleaned = " ".join(query.split())
        t0 = time.perf_counter()
        try:
            vector = self._service.embed_text(cleaned)
        except Exception as exc:
            raise QueryEmbeddingError(f"Query embedding generation failed: {exc}") from exc
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if not isinstance(vector, list) or len(vector) != self.expected_dimension:
            actual_dim = len(vector) if isinstance(vector, list) else 0
            raise EmbeddingDimensionMismatchError(
                f"Query embedding dimension mismatch: expected {self.expected_dimension}, "
                f"got {actual_dim}."
            )

        norm = math.sqrt(sum(float(x) * float(x) for x in vector))
        if norm <= 0.0 or not math.isfinite(norm):
            raise QueryEmbeddingError("Generated query embedding has non-finite or zero norm.")
        if abs(norm - 1.0) > 1e-3:
            vector = [float(x) / norm for x in vector]

        return [float(x) for x in vector], elapsed_ms

    def embed_queries(self, queries: List[str]) -> List[List[float]]:
        """Batch-embeds non-empty queries with strict dimension validation."""
        if not queries:
            return []
        cleaned = [" ".join(str(q).split()) for q in queries]
        if any(not q for q in cleaned):
            raise QueryEmbeddingError("Batch contains an empty query.")
        try:
            vectors = self._service.embed_texts(cleaned)
        except Exception as exc:
            raise QueryEmbeddingError(f"Batch query embedding failed: {exc}") from exc

        for idx, vec in enumerate(vectors):
            if len(vec) != self.expected_dimension:
                raise EmbeddingDimensionMismatchError(
                    f"Batch query embedding #{idx} dimension mismatch: expected "
                    f"{self.expected_dimension}, got {len(vec)}."
                )
        return [[float(x) for x in v] for v in vectors]


def prewarm_query_embeddings(
    embedding_service: Optional[EmbeddingService] = None,
    *,
    warmup_encode: bool = True,
) -> dict:
    """Convenience helper to warm the shared query embedding model on demand."""
    return QueryEmbeddingService(embedding_service=embedding_service).prewarm(
        warmup_encode=warmup_encode
    )
