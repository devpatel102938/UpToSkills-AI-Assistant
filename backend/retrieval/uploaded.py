"""
Mode A Retriever: Authorized Uploaded-Document RAG over ChromaDB (`uptoskills_rag`)
cross-verified against SQLite document ownership (`document_metadata`).

Security guarantees (fail-closed):
- Rejects missing, unverified, or client-forged TrustedAuthContext.
- Queries SQLite first to authorize candidate `document_id`s for `owner_user_id`
  and optional `session_id` (legacy rows with owner_user_id IS NULL are excluded).
- Explicitly denies unauthorized or nonexistent requested `document_ids`.
- Enforces mandatory ChromaDB `where` filtering on `owner_user_id`,
  `source_type='uploaded_document'`, and authorized `document_id`s.
- Performs mandatory Python post-filtering on returned hits as defense-in-depth.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from backend.config import CHROMA_COLLECTION_NAME, CHROMA_PERSIST_DIR
from backend.ingestion.metadata import MetadataManager
from backend.retrieval._chroma import get_persistent_chroma_client
from backend.retrieval.auth import AuthorizationError, TrustedAuthContext, validate_trusted_auth
from backend.retrieval.models import UploadedChunkEvidence

logger = logging.getLogger("rag.retrieval.uploaded")


class UploadedRetrievalError(RuntimeError):
    """Raised when ChromaDB or SQLite access fails during uploaded retrieval."""


class UploadedDocumentRetriever:
    """Retrieves semantically matching uploaded chunks strictly for their owner."""

    def __init__(
        self,
        metadata_manager: Optional[MetadataManager] = None,
        persist_dir: Optional[Union[str, Path]] = None,
        collection_name: Optional[str] = None,
        chroma_client: Optional[Any] = None,
    ) -> None:
        self.metadata = metadata_manager or MetadataManager()
        self.persist_dir = Path(persist_dir or CHROMA_PERSIST_DIR).resolve()
        self.collection_name = collection_name or CHROMA_COLLECTION_NAME
        self._client = chroma_client
        self._collection: Optional[Any] = None

    def _get_existing_collection(self) -> Optional[Any]:
        if self._collection is not None:
            return self._collection
        if self._client is None:
            self._client = get_persistent_chroma_client(self.persist_dir, UploadedRetrievalError)
        try:
            self._collection = self._client.get_collection(self.collection_name)
        except Exception as exc:
            # Missing collection (before any upload) returns None cleanly
            msg = str(exc).lower()
            if "does not exist" in msg or "not found" in msg:
                return None
            raise UploadedRetrievalError(f"Could not access ChromaDB collection '{self.collection_name}': {exc}") from exc
        return self._collection

    def retrieve(
        self,
        *,
        query_embedding: List[float],
        auth_context: Optional[TrustedAuthContext],
        top_k: int = 5,
        document_ids: Optional[Sequence[str]] = None,
        session_id: Optional[str] = None,
        min_similarity: Optional[float] = None,
        require_session: bool = False,
    ) -> Tuple[List[UploadedChunkEvidence], Dict[str, Any]]:
        """
        Executes fail-closed owner-scoped semantic search on `uptoskills_rag`.

        Raises:
            AuthorizationError: If caller auth context is missing/unverified/invalid
                or if any explicitly requested `document_id` or `session_id` is unauthorized.
            UploadedRetrievalError: On database/ChromaDB execution error.
        """
        t0 = time.perf_counter()
        auth = validate_trusted_auth(auth_context, require_session=require_session)

        clean_req_session = session_id.strip() if isinstance(session_id, str) and session_id.strip() else None
        # If caller explicitly requests a session while holding a session-bound auth token,
        # enforce exact match so one session cannot traverse another session's isolated scope.
        if (
            clean_req_session
            and auth.session_id
            and require_session
            and clean_req_session != auth.session_id
        ):
            raise AuthorizationError(
                "Requested session_id does not match the caller's verified session."
            )
        effective_session = clean_req_session or (auth.session_id if require_session else None)

        try:
            if document_ids is not None:
                clean_req_docs = [d.strip() for d in document_ids if isinstance(d, str) and d.strip()]
                if not clean_req_docs:
                    raise AuthorizationError("Explicit document_ids filter cannot be empty.")
                allowed_doc_ids, denied_ids = self.metadata.authorize_document_ids(
                    owner_user_id=auth.user_id,
                    requested_document_ids=clean_req_docs,
                    session_id=effective_session,
                )
                if denied_ids:
                    raise AuthorizationError(
                        f"Caller '{auth.user_id}' is not authorized to access document(s): {denied_ids}."
                    )
            else:
                allowed_doc_ids = self.metadata.list_authorized_document_ids(
                    owner_user_id=auth.user_id,
                    session_id=effective_session,
                )
        except AuthorizationError:
            raise
        except Exception as exc:
            raise UploadedRetrievalError(f"SQLite authorization check failed: {exc}") from exc

        if not allowed_doc_ids:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return [], {
                "authorized_document_count": 0,
                "quarantine_enforced": True,
                "latency_ms": elapsed_ms,
            }

        try:
            collection = self._get_existing_collection()
            total_in_col = collection.count() if collection is not None else 0
            if total_in_col == 0:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return [], {
                    "authorized_document_count": len(allowed_doc_ids),
                    "quarantine_enforced": True,
                    "latency_ms": elapsed_ms,
                }

            clauses: List[Dict[str, Any]] = [
                {"owner_user_id": {"$eq": auth.user_id}},
                {"source_type": {"$eq": "uploaded_document"}},
                {"document_id": {"$in": allowed_doc_ids}},
            ]
            if effective_session:
                clauses.append({"session_id": {"$eq": effective_session}})
            where_filter: Dict[str, Any] = {"$and": clauses}

            n_results = min(max(top_k * 3, top_k), total_in_col)
            raw = collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except UploadedRetrievalError:
            raise
        except Exception as exc:
            raise UploadedRetrievalError(f"ChromaDB uploaded-document query failed: {exc}") from exc

        allowed_set = set(allowed_doc_ids)
        threshold = 0.0 if min_similarity is None else float(min_similarity)

        ids_list = (raw.get("ids") or [[]])[0]
        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        dists_list = (raw.get("distances") or [[]])[0]

        seen_chunks: set[str] = set()
        candidates: List[Tuple[float, float, str, str, Dict[str, Any]]] = []

        for cid, doc_text, meta, dist in zip(ids_list, docs_list, metas_list, dists_list):
            if not cid or cid in seen_chunks:
                continue
            meta_dict = dict(meta or {})
            hit_owner = meta_dict.get("owner_user_id")
            hit_doc_id = str(meta_dict.get("document_id") or "")
            hit_source = meta_dict.get("source_type")
            hit_session = meta_dict.get("session_id")

            # Defense-in-depth post-filter quarantine verification
            if hit_owner != auth.user_id:
                logger.warning(
                    "Security post-filter blocked cross-owner/unowned vector chunk=%s owner=%r caller=%r",
                    cid,
                    hit_owner,
                    auth.user_id,
                )
                continue
            if hit_doc_id not in allowed_set:
                logger.warning(
                    "Security post-filter blocked unauthorized doc_id=%s chunk=%s",
                    hit_doc_id,
                    cid,
                )
                continue
            if hit_source != "uploaded_document":
                continue
            if effective_session and hit_session != effective_session:
                continue

            distance = float(dist)
            similarity = round(max(0.0, min(1.0, 1.0 - distance)), 4)
            if similarity < threshold:
                continue

            seen_chunks.add(cid)
            candidates.append((distance, similarity, cid, doc_text or "", meta_dict))

        # Sort by ascending cosine distance (highest cosine similarity first)
        candidates.sort(key=lambda item: item[0])

        results: List[UploadedChunkEvidence] = []
        for rank, (distance, similarity, cid, doc_text, meta_dict) in enumerate(
            candidates[:top_k], start=1
        ):
            raw_page = meta_dict.get("page_number")
            page_no = int(raw_page) if isinstance(raw_page, (int, float)) and int(raw_page) > 0 else None
            results.append(
                UploadedChunkEvidence(
                    source_type="uploaded_document",
                    collection=self.collection_name,
                    document_id=str(meta_dict.get("document_id", "")),
                    chunk_id=str(cid),
                    owner_user_id=str(meta_dict["owner_user_id"]),
                    session_id=str(meta_dict["session_id"]) if meta_dict.get("session_id") else None,
                    visibility=str(meta_dict.get("visibility", "private")),
                    chunk_index=int(meta_dict.get("chunk_index", 0)),
                    filename=str(meta_dict.get("filename", "")),
                    file_type=str(meta_dict.get("file_type", "")),
                    category=str(meta_dict.get("category", "")),
                    page_number=page_no,
                    timestamp=str(meta_dict["timestamp"]) if meta_dict.get("timestamp") else None,
                    content=doc_text,
                    distance=round(distance, 6),
                    similarity=similarity,
                    rank=rank,
                    metadata=meta_dict,
                )
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return results, {
            "authorized_document_count": len(allowed_doc_ids),
            "quarantine_enforced": True,
            "latency_ms": elapsed_ms,
        }
