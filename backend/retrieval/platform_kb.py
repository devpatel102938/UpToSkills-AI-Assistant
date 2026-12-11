"""
Mode B Retriever: Curated Platform Knowledge-Base RAG over ChromaDB (`uptoskills_kb_v0_4`).

Preserves all Phase 6 canonical verification boundaries (`route_only`,
`interactions_pending`, `limitations`), supports Phase 7 domain filters,
`candidate_record_ids` prioritization, and multi-product comparison/transition
queries using the shared cosine distance metric (`similarity = 1.0 - distance`).
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from backend.config import (
    CHROMA_PERSIST_DIR,
    KB_COLLECTION_NAME,
    KB_MIN_KEYWORD_OVERLAP,
    KB_MIN_SIMILARITY,
    KB_STRONG_SIMILARITY,
)
from backend.retrieval._chroma import get_persistent_chroma_client
from backend.retrieval.auth import AuthenticationError, AuthorizationError, TrustedAuthContext, validate_trusted_auth
from backend.retrieval.models import PlatformChunkEvidence

logger = logging.getLogger("rag.retrieval.platform_kb")

_LEXICAL_WEIGHT = 0.25
_CANDIDATE_RECORD_BOOST = 0.08
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS: Set[str] = {
    "a", "about", "after", "an", "and", "any", "are", "as", "at", "be",
    "become", "by", "can", "do", "does", "for", "from", "get", "give",
    "given", "got", "how", "i", "if", "in", "is", "it", "me", "more",
    "my", "of", "on", "or", "other", "tell", "the", "them", "they", "to",
    "what", "when", "where", "which", "who", "will", "with", "you", "your",
}

_LIMITATION_QUERY_RE = re.compile(
    r"\b(?:verif(?:y|ied|ication)|unverified|limitation|limitations|pending|"
    r"tested|untested|caveat|caveats|discrepanc(?:y|ies)|confirm|confirmed|"
    r"route[\s_-]*only|screenshot|reliable|uncertain)\b",
    re.IGNORECASE,
)
_RELATIONSHIP_QUERY_RE = re.compile(
    r"\b(?:relat(?:e|ed|es|ing|ion|ionship|ionships)|connect(?:ed|s|ion)?|"
    r"link(?:ed|s|ing)?|between|entry\s+points?|cross[-_\s]*link|from\s+.+\s+to)\b",
    re.IGNORECASE,
)
_NAVIGATION_QUERY_RE = re.compile(
    r"\b(?:navigat(?:e|ion)|route|url|where\s+(?:is|can|do)|find|open|access|go\s+to|menu|sidebar)\b",
    re.IGNORECASE,
)

_KNOWN_SECTION_TYPES: Set[str] = {
    "observations",
    "overview",
    "relationships",
    "notes",
    "verification",
}
_SUBSTANTIVE_SECTION_TYPES: Set[str] = {
    "observations",
    "overview",
    "relationships",
    "unclassified",
}
_SECTION_WEIGHT_TABLE: Dict[str, Dict[str, float]] = {
    "general": {
        "observations": 0.16,
        "overview": 0.09,
        "relationships": -0.04,
        "notes": -0.10,
        "verification": -0.16,
        "unclassified": 0.0,
    },
    "navigation": {
        "observations": 0.15,
        "overview": 0.12,
        "relationships": -0.01,
        "notes": -0.10,
        "verification": -0.16,
        "unclassified": 0.0,
    },
    "relationships": {
        "relationships": 0.12,
        "overview": 0.10,
        "observations": 0.08,
        "notes": -0.08,
        "verification": -0.14,
        "unclassified": 0.0,
    },
    "limitations": {
        "verification": 0.11,
        "notes": 0.09,
        "overview": 0.07,
        "observations": 0.05,
        "relationships": -0.02,
        "unclassified": 0.0,
    },
}


@dataclass(frozen=True)
class _ScoredKBChunk:
    rank_score: float
    dist: float
    similarity: float
    overlap: float
    is_cand: bool
    section_type: str
    record_id: str
    chunk_id: str
    doc_text: str
    meta: Dict[str, Any]


def _stem_keyword(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ches", "shes", "sses", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _tokenize_keywords(text: str) -> Set[str]:
    return {
        _stem_keyword(w)
        for w in _WORD_RE.findall((text or "").lower())
        if len(w) > 1 and w not in _STOPWORDS
    }


def _classify_query_focus(query_text: str) -> str:
    """Determines whether the user emphasizes limitations, relationships, navigation, or features."""
    q = query_text or ""
    if _LIMITATION_QUERY_RE.search(q):
        return "limitations"
    if _RELATIONSHIP_QUERY_RE.search(q):
        return "relationships"
    if _NAVIGATION_QUERY_RE.search(q):
        return "navigation"
    return "general"


def _resolve_section_type(meta: Dict[str, Any], chunk_id: str, doc_text: str) -> str:
    """
    Resolves `section_type` cleanly, inferring from `section`, `chunk_id`, or text markers
    when legacy ChromaDB vectors lack an explicit `section_type` metadata attribute.
    """
    raw_st = str(meta.get("section_type") or "").strip().lower()
    if raw_st in _KNOWN_SECTION_TYPES:
        return raw_st

    section_l = str(meta.get("section") or "").strip().lower()
    cid_l = str(chunk_id or "").lower()
    if "::verification" in cid_l or any(
        k in section_l for k in ("verification", "unknown", "limitation", "pending")
    ):
        return "verification"
    if "::notes" in cid_l or any(
        k in section_l for k in ("note", "caveat", "discrepancy", "dynamic")
    ):
        return "notes"
    if "::relationships" in cid_l or any(
        k in section_l for k in ("relat", "alias", "entry point")
    ):
        return "relationships"
    if "::overview" in cid_l or any(
        k in section_l for k in ("overview", "purpose", "scope", "navigation_path", "navigation path")
    ):
        return "overview"
    if "::observations" in cid_l or section_l:
        return "observations"

    body_l = (doc_text or "").lower()
    if "verification status:" in body_l:
        return "verification"
    if "related records:" in body_l:
        return "relationships"
    return "unclassified"


def _section_priority_adjustment(
    *,
    focus: str,
    section_type: str,
    route_only: bool,
    is_cand: bool,
) -> float:
    """Computes query-intent-aware ranking adjustment for a resolved section type."""
    adj = _SECTION_WEIGHT_TABLE.get(focus, _SECTION_WEIGHT_TABLE["general"]).get(
        section_type, 0.0
    )
    if route_only and focus in ("general", "navigation"):
        if is_cand:
            if section_type == "overview":
                adj = max(adj, 0.09)
            elif section_type == "notes":
                adj = -0.06
            elif section_type == "verification":
                adj = -0.11
        else:
            # Prefer documented UI observations/overviews over unverified route_only stubs
            adj -= 0.03
    if not is_cand and focus != "limitations" and section_type in ("verification", "notes"):
        adj -= 0.05
    return adj


class PlatformKBRetrievalError(RuntimeError):
    """Raised when `uptoskills_kb_v0_4` is unavailable or fails during retrieval."""


class PlatformKBEmptyError(PlatformKBRetrievalError):
    """Raised when the curated platform knowledge base collection does not exist or is empty."""


class PlatformKBRetriever:
    """Semantic retriever for curated Student Application and InternOps documentation."""

    def __init__(
        self,
        persist_dir: Optional[Union[str, Path]] = None,
        collection_name: Optional[str] = None,
        chroma_client: Optional[Any] = None,
        min_similarity: Optional[float] = None,
        strong_similarity: Optional[float] = None,
        *,
        storage_backend: Optional[str] = None,
        pg_kb_store: Optional[Any] = None,
        pg_db: Optional[Any] = None,
    ) -> None:
        from backend.storage.factory import resolve_storage_backend

        self._backend = resolve_storage_backend(
            storage_backend,
            has_legacy_override=(persist_dir is not None or chroma_client is not None),
            has_pg_override=(pg_kb_store is not None or pg_db is not None),
        )
        self.persist_dir = Path(persist_dir or CHROMA_PERSIST_DIR).resolve()
        self.collection_name = collection_name or KB_COLLECTION_NAME
        self._client = chroma_client
        self._collection: Optional[Any] = None
        if pg_kb_store is not None:
            self._pg_store = pg_kb_store
        elif self._backend == "postgres_pgvector":
            from backend.storage.pgvector_store import PgVectorPlatformKBStore

            self._pg_store = PgVectorPlatformKBStore(
                db=pg_db,
                collection_name=self.collection_name,
            )
        else:
            self._pg_store = None
        self.min_similarity = float(KB_MIN_SIMILARITY if min_similarity is None else min_similarity)
        self.strong_similarity = float(
            KB_STRONG_SIMILARITY if strong_similarity is None else strong_similarity
        )

    def _get_existing_collection(self) -> Any:
        if self._pg_store is not None:
            return None
        if self._collection is not None:
            return self._collection
        if self._client is None:
            self._client = get_persistent_chroma_client(self.persist_dir, PlatformKBEmptyError)
        try:
            self._collection = self._client.get_collection(self.collection_name)
        except Exception as exc:
            raise PlatformKBEmptyError(
                f"Curated KB collection '{self.collection_name}' is unavailable: {exc}"
            ) from exc
        return self._collection

    def _run_query(
        self,
        collection: Any,
        query_embedding: List[float],
        n_results: int,
        where: Optional[Dict[str, Any]] = None,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> Tuple[List[str], List[str], List[Dict[str, Any]], List[float]]:
        if self._pg_store is not None:
            import inspect

            sig = inspect.signature(self._pg_store.query_chunks)
            if "auth_context" in sig.parameters:
                return self._pg_store.query_chunks(
                    query_embedding=query_embedding,
                    n_results=n_results,
                    where=where,
                    auth_context=auth_context,
                )
            return self._pg_store.query_chunks(
                query_embedding=query_embedding,
                n_results=n_results,
                where=where,
            )
        kwargs: Dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        raw = collection.query(**kwargs)
        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]
        return ids, docs, [dict(m or {}) for m in metas], [float(d) for d in dists]

    def _invoke_run_query(
        self,
        collection: Any,
        query_embedding: List[float],
        n_results: int,
        where: Optional[Dict[str, Any]] = None,
        *,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> Tuple[List[str], List[str], List[Dict[str, Any]], List[float]]:
        """Safely forwards `auth_context` while preserving legacy 4-arg `_run_query` monkeypatches."""
        import inspect

        sig = inspect.signature(self._run_query)
        if "auth_context" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            return self._run_query(
                collection,
                query_embedding,
                n_results,
                where,
                auth_context=auth_context,
            )
        return self._run_query(collection, query_embedding, n_results, where)

    def retrieve(
        self,
        *,
        query_text: str,
        query_embedding: List[float],
        top_k: int = 5,
        product_filters: Optional[Sequence[str]] = None,
        candidate_record_ids: Optional[Sequence[str]] = None,
        candidate_record_groups: Optional[Sequence[Sequence[str]]] = None,
        relation_kind: Optional[str] = None,
        min_similarity: Optional[float] = None,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> Tuple[List[PlatformChunkEvidence], Dict[str, Any]]:
        """
        Searches `uptoskills_kb_v0_4` honoring Phase 7 domain routing and canonical
        `candidate_record_ids`, preserving `route_only` & `interactions_pending`.
        """
        t0 = time.perf_counter()
        validated_auth = validate_trusted_auth(auth_context) if auth_context is not None else None
        if self._pg_store is not None:
            collection = None
            try:
                import inspect

                count_sig = inspect.signature(self._pg_store.count)
                if "auth_context" in count_sig.parameters:
                    total = self._pg_store.count(auth_context=validated_auth)
                else:
                    total = self._pg_store.count()
            except (AuthenticationError, AuthorizationError):
                raise
            except Exception as exc:
                raise PlatformKBRetrievalError(
                    f"Curated KB pgvector store '{self.collection_name}' query failed: {exc}"
                ) from exc
        else:
            collection = self._get_existing_collection()
            total = collection.count() if collection is not None else 0
        if total == 0:
            raise PlatformKBEmptyError(
                f"Curated KB collection '{self.collection_name}' is empty (0 indexed chunks)."
            )

        clean_products = [p for p in (product_filters or []) if p in ("student_app", "internops")]
        clean_cand_ids = [r for r in (candidate_record_ids or []) if r]
        cand_set = set(clean_cand_ids)
        is_cross_product = relation_kind in ("cross_product_comparison", "cross_product_transition")

        # Gather bounded candidate pools without loading full collection into memory
        pool: Dict[str, Tuple[str, Dict[str, Any], float]] = {}

        def _absorb(ids, docs, metas, dists) -> None:
            for cid, doc, meta, dist in zip(ids, docs, metas, dists):
                if cid not in pool or dist < pool[cid][2]:
                    pool[cid] = (doc or "", meta, dist)

        base_k = min(total, max(top_k * 10, 50))
        try:
            if len(clean_products) == 1 and not is_cross_product:
                _absorb(*self._invoke_run_query(
                    collection,
                    query_embedding,
                    base_k,
                    {"product_key": clean_products[0]},
                    auth_context=validated_auth,
                ))
            elif len(clean_products) == 2 or is_cross_product:
                # Query each product branch separately so one product never crowds out the other
                per_prod_k = min(total, max(top_k * 6, 30))
                target_prods = clean_products if clean_products else ["student_app", "internops"]
                for pkey in target_prods:
                    _absorb(*self._invoke_run_query(
                        collection,
                        query_embedding,
                        per_prod_k,
                        {"product_key": pkey},
                        auth_context=validated_auth,
                    ))
            else:
                _absorb(*self._invoke_run_query(
                    collection,
                    query_embedding,
                    base_k,
                    auth_context=validated_auth,
                ))

            # Targeted lookup on Phase 7 canonical candidate records ensures all substantive
            # sections of matched records enter the rerank pool cleanly.
            if clean_cand_ids:
                cand_k = min(total, max(len(clean_cand_ids) * 8, top_k * 4))
                where_cand: Dict[str, Any] = {"record_id": {"$in": clean_cand_ids}}
                if len(clean_products) == 1 and not is_cross_product:
                    where_cand = {
                        "$and": [
                            {"product_key": clean_products[0]},
                            {"record_id": {"$in": clean_cand_ids}},
                        ]
                    }
                _absorb(*self._invoke_run_query(
                    collection,
                    query_embedding,
                    cand_k,
                    where_cand,
                    auth_context=validated_auth,
                ))
        except (AuthenticationError, AuthorizationError):
            raise
        except Exception as exc:
            raise PlatformKBRetrievalError(f"Platform KB semantic query failed: {exc}") from exc

        if not pool:
            return [], {
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "candidate_pool_size": 0,
            }

        floor = self.min_similarity if min_similarity is None else float(min_similarity)
        effective_cand_groups = [
            [rid for rid in grp if rid]
            for grp in (candidate_record_groups or [])
            if any(rid for rid in grp)
        ]
        is_multi_target_lookup = is_cross_product or len(effective_cand_groups) >= 2
        focus = _classify_query_focus(query_text)
        q_tokens = _tokenize_keywords(query_text)
        min_cand_kw_hits = min(3, max(1, len(q_tokens))) if q_tokens else 1
        cids = list(pool.keys())
        doc_tokens_list = [_tokenize_keywords(pool[cid][0]) for cid in cids]
        n_docs = max(len(doc_tokens_list), 1)
        weights = {
            tok: math.log(1.0 + n_docs / (1 + sum(1 for d in doc_tokens_list if tok in d)))
            for tok in q_tokens
        }
        total_weight = sum(weights.values()) or 1.0

        scored: List[_ScoredKBChunk] = []
        for cid, d_toks in zip(cids, doc_tokens_list):
            doc_text, meta, dist = pool[cid]
            similarity = max(0.0, min(1.0, 1.0 - dist))
            matched_kw_count = sum(1 for t in q_tokens if t in d_toks)
            overlap = (
                sum(weights[t] for t in q_tokens if t in d_toks) / total_weight
                if q_tokens
                else 0.0
            )
            rid = str(meta.get("record_id") or "")
            is_cand = rid in cand_set

            # Only verified cross-product lookups may soften the base similarity floor;
            # candidate routing cannot bypass weak-evidence guards with low overlap and
            # sub-strong similarity on ungrounded/single-intent queries.
            cand_floor = max(0.20, floor - 0.03) if (is_cand and is_cross_product) else floor
            multi_target_cand_supported = (
                is_cand
                and is_multi_target_lookup
                and similarity >= max(cand_floor, self.strong_similarity - 0.05)
                and matched_kw_count >= min_cand_kw_hits
                and overlap >= 0.12
            )
            relevant = (
                similarity >= cand_floor
                and (
                    overlap >= KB_MIN_KEYWORD_OVERLAP
                    or similarity >= self.strong_similarity
                    or multi_target_cand_supported
                )
            )
            if relevant:
                sec_type = _resolve_section_type(meta, cid, doc_text)
                sec_adj = _section_priority_adjustment(
                    focus=focus,
                    section_type=sec_type,
                    route_only=bool(meta.get("route_only")),
                    is_cand=is_cand,
                )
                rank_score = (
                    similarity
                    + _LEXICAL_WEIGHT * overlap
                    + (_CANDIDATE_RECORD_BOOST if is_cand else 0.0)
                    + sec_adj
                )
                scored.append(
                    _ScoredKBChunk(
                        rank_score=rank_score,
                        dist=dist,
                        similarity=similarity,
                        overlap=overlap,
                        is_cand=is_cand,
                        section_type=sec_type,
                        record_id=rid,
                        chunk_id=str(cid),
                        doc_text=doc_text,
                        meta=meta,
                    )
                )

        scored.sort(key=lambda item: (item.rank_score, item.similarity), reverse=True)

        selected = _select_ranked_results(
            scored=scored,
            top_k=top_k,
            focus=focus,
            is_cross_product=is_cross_product,
            candidate_record_ids=clean_cand_ids,
            candidate_record_groups=candidate_record_groups,
            min_similarity=floor,
            strong_similarity=self.strong_similarity,
        )

        results: List[PlatformChunkEvidence] = []
        for rank, item in enumerate(selected, start=1):
            meta = item.meta
            limitations = [
                s.strip()
                for s in str(meta.get("unverified_summary") or "").split("|")
                if s.strip()
            ]
            resolved_st = "" if meta.get("section_type") in (None, "") and item.section_type == "unclassified" else (
                str(meta.get("section_type")) if meta.get("section_type") else item.section_type
            )
            results.append(
                PlatformChunkEvidence(
                    source_type="platform_knowledge_base",
                    collection=self.collection_name,
                    record_id=item.record_id,
                    chunk_id=item.chunk_id,
                    title=str(meta.get("record_title") or ""),
                    product_key=str(meta["product_key"]) if meta.get("product_key") else None,
                    product_name=str(meta["product_name"]) if meta.get("product_name") else None,
                    section=str(meta.get("section") or ""),
                    section_type=resolved_st,
                    source_url=str(meta["source_url"]) if meta.get("source_url") else None,
                    verification_level=str(meta.get("verification_level") or "route_only"),
                    route_only=bool(meta.get("route_only")),
                    interactions_pending=bool(meta.get("interactions_pending")),
                    limitations=limitations,
                    lexical_overlap=round(item.overlap, 4),
                    priority_matched=item.is_cand,
                    content=item.doc_text,
                    distance=round(item.dist, 6),
                    similarity=round(item.similarity, 4),
                    rank=rank,
                    metadata=meta,
                )
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return results, {
            "latency_ms": elapsed_ms,
            "candidate_pool_size": len(pool),
            "query_focus": focus,
        }


def _token_jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    return (len(a & b) / len(union)) if union else 0.0


def _select_ranked_results(
    *,
    scored: List[_ScoredKBChunk],
    top_k: int,
    focus: str,
    is_cross_product: bool,
    candidate_record_ids: Sequence[str],
    candidate_record_groups: Optional[Sequence[Sequence[str]]] = None,
    min_similarity: float = KB_MIN_SIMILARITY,
    strong_similarity: float = KB_STRONG_SIMILARITY,
) -> List[_ScoredKBChunk]:
    """
    Selects top-k KB chunks balancing relevance, record-aware diversity, duplicate
    restraint, multi-module candidate representation, and cross-product coverage
    without pulling irrelevant records or breaking multi-chunk single-record answers.
    """
    if len(scored) <= top_k:
        return list(scored)

    chosen: List[_ScoredKBChunk] = []
    chosen_ids: Set[str] = set()
    record_counts: Dict[str, int] = {}
    boilerplate_counts: Dict[str, int] = {}
    distinct_recs_by_prod: Dict[str, Set[str]] = {}

    scored_tokens: Dict[str, Set[str]] = {
        it.chunk_id: _tokenize_keywords(it.doc_text) for it in scored
    }
    top_rank_score = scored[0].rank_score if scored else 0.0
    available_products = {
        str(it.meta.get("product_key"))
        for it in scored
        if it.meta.get("product_key") in ("student_app", "internops")
    }

    def _pick(item: _ScoredKBChunk) -> None:
        chosen.append(item)
        chosen_ids.add(item.chunk_id)
        if item.record_id:
            record_counts[item.record_id] = record_counts.get(item.record_id, 0) + 1
            pk = str(item.meta.get("product_key") or "")
            if pk in ("student_app", "internops"):
                distinct_recs_by_prod.setdefault(pk, set()).add(item.record_id)
        if item.section_type in ("verification", "notes"):
            boilerplate_counts[item.section_type] = (
                boilerplate_counts.get(item.section_type, 0) + 1
            )

    # Build normalized candidate groups so each distinct matched module/feature or
    # cross-product comparison endpoint can secure one competitive substantive representative.
    effective_groups: List[List[str]] = [
        [rid for rid in grp if rid]
        for grp in (candidate_record_groups or [])
        if any(rid for rid in grp)
    ]
    has_explicit_groups = bool(effective_groups)
    if not effective_groups and is_cross_product and candidate_record_ids:
        effective_groups = [[rid] for rid in candidate_record_ids if rid]

    unique_cand_recs = {rid for rid in candidate_record_ids if rid}
    multi_target_mode = is_cross_product or (
        len(effective_groups) >= 2 if has_explicit_groups else len(unique_cand_recs) >= 2
    )

    if (is_cross_product or len(effective_groups) >= 2) and len(scored) > 1 and top_k >= 2:
        seed_candidates: List[_ScoredKBChunk] = []
        seeded_ids: Set[str] = set()
        for grp in effective_groups:
            grp_set = set(grp)
            if any(it.record_id in grp_set for it in seed_candidates):
                continue
            matches = [
                it for it in scored
                if it.record_id in grp_set and it.chunk_id not in seeded_ids
            ]
            if not matches:
                continue
            if focus != "limitations":
                substantive = [it for it in matches if it.section_type in _SUBSTANTIVE_SECTION_TYPES]
                best = substantive[0] if substantive else matches[0]
            else:
                best = matches[0]

            # Never pull irrelevant low-similarity noise solely for diversity.
            if not is_cross_product:
                is_substantive_enough = (
                    best.overlap >= KB_MIN_KEYWORD_OVERLAP
                    or best.similarity >= strong_similarity
                    or not bool(best.meta.get("route_only"))
                )
                if not (
                    best.similarity >= min_similarity
                    and is_substantive_enough
                    and best.rank_score >= top_rank_score - 0.45
                ):
                    continue

            seed_candidates.append(best)
            seeded_ids.add(best.chunk_id)

        # Preserve relevance order among represented candidates rather than catalog list order.
        seed_candidates.sort(key=lambda it: (it.rank_score, it.similarity), reverse=True)
        for best in seed_candidates:
            if len(chosen) >= top_k:
                break
            _pick(best)

    while len(chosen) < top_k:
        remaining = [it for it in scored if it.chunk_id not in chosen_ids]
        if not remaining:
            break
        substantive_remaining = sum(
            1 for it in remaining if it.section_type in _SUBSTANTIVE_SECTION_TYPES
        )

        best_item: Optional[_ScoredKBChunk] = None
        best_utility = -1e9
        for item in remaining:
            utility = item.rank_score
            seen_rec = record_counts.get(item.record_id, 0)
            if seen_rec > 0:
                if multi_target_mode:
                    base = 0.06 if item.is_cand else 0.09
                    step = 0.12 if item.is_cand else 0.15
                    penalty = base + step * (seen_rec - 1)
                else:
                    # Single-target queries retain multiple substantive chunks of the strong
                    # primary record unless near-duplicate overlap triggers below.
                    step = 0.025 if item.is_cand else 0.055
                    penalty = step * seen_rec
                utility -= penalty

            # Penalize near-duplicate / heavily overlapping chunks against already chosen items
            item_toks = scored_tokens.get(item.chunk_id, set())
            if item_toks and chosen:
                max_jac = max(_token_jaccard(item_toks, scored_tokens.get(ch.chunk_id, set())) for ch in chosen)
                if max_jac >= 0.72:
                    utility -= 0.22 if seen_rec > 0 else 0.15

            # Encourage cross-product representation balance across distinct records
            if is_cross_product and len(available_products) == 2 and seen_rec == 0:
                pk = str(item.meta.get("product_key") or "")
                if pk in ("student_app", "internops"):
                    other_pk = "internops" if pk == "student_app" else "student_app"
                    own_cnt = len(distinct_recs_by_prod.get(pk, set()))
                    other_cnt = len(distinct_recs_by_prod.get(other_pk, set()))
                    if own_cnt < other_cnt:
                        utility += 0.06

            if focus != "limitations" and item.section_type in ("verification", "notes"):
                seen_bp = sum(boilerplate_counts.values())
                if substantive_remaining > 0:
                    if seen_bp > 0:
                        utility -= 0.12 + 0.08 * seen_bp
                    if not item.is_cand:
                        utility -= 0.06

            if utility > best_utility:
                best_utility = utility
                best_item = item

        if best_item is None:
            break
        _pick(best_item)

    return chosen
