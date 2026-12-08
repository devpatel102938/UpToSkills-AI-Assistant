"""
W1.2c-B Step 1 Offline Tests: End-to-End Citation & Provenance Preservation
Across Phase 9 -> Phase 10 (`EvaluatedEvidence` -> `ContextEvidence` ->
`CitationReference` -> `ValidatedCitation` / `RetrievedSourceReference` ->
`AnswerGenerationResult` + adapter conversion compatibility).

Uses deterministic fixtures and mocked LLM responses without live HTTP fetches
or persistent ChromaDB/KB mutations.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional

import pytest

from backend.generation.generator import AnswerGenerator, _build_retrieved_sources, _source_metadata_from_references
from backend.generation.models import AnswerGenerationResult, ValidatedCitation
from backend.generation.validator import ResponseValidator
from backend.llm.models import LLMProviderResponse, LLMRouterResult, RoutingMetadata
from backend.retrieval import (
    ContextBuilder,
    EvidenceEvaluator,
    LiveWebChunkEvidence,
    PlatformChunkEvidence,
    RetrievalResult,
    TestingAuthProvider,
    UploadedChunkEvidence,
    build_rrf_merge_index,
)
from backend.retrieval.phase9_models import (
    CitationReference,
    ContextBundle,
    ContextEvidence,
    EvaluatedEvidence,
)
from prototype.assistant_qa.assistant_client import LocalAssistantAdapter


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _FakeSuccessRouter:
    """Mock LLM router returning deterministic JSON responses without network calls."""

    def __init__(self, payload: Dict[str, Any]) -> None:
        self._payload = payload

    def generate(self, request: Any) -> LLMRouterResult:
        return LLMRouterResult(
            success=True,
            content=json.dumps(self._payload),
            parsed_json=self._payload,
            response=LLMProviderResponse(
                provider="openrouter",
                model="nvidia/nemotron-3.5-super-vl:free",
                content=json.dumps(self._payload),
                parsed_json=self._payload,
                usage_tokens={"prompt_tokens": 120, "completion_tokens": 35, "total_tokens": 155},
                latency_ms=12.0,
            ),
            routing=RoutingMetadata(
                selected_slot=1,
                selected_provider="openrouter",
                selected_model="nvidia/nemotron-3.5-super-vl:free",
                attempted_providers=["openrouter"],
                attempted_models=["nvidia/nemotron-3.5-super-vl:free"],
                success=True,
                total_latency_ms=12.0,
            ),
        )


class _FakeFailureRouter:
    """Mock LLM router simulating total provider outage."""

    def generate(self, request: Any) -> LLMRouterResult:
        return LLMRouterResult(
            success=False,
            content="",
            parsed_json=None,
            routing=RoutingMetadata(
                attempted_providers=["openrouter"],
                attempted_models=["nvidia/nemotron-3.5-super-vl:free"],
                success=False,
                final_error_category="transient",
                final_error_message="Simulated provider outage",
            ),
        )


def test_01_kb_provenance_backward_compatibility() -> None:
    cit_ref = CitationReference(
        citation_id="C1",
        evidence_id="EVID-KB-1-rec1",
        source_type="platform_knowledge_base",
        collection="uptoskills_kb_v0_4",
        chunk_id="rec1_c0",
        record_id="UPT-ARENA-001",
        title="Arena Overview",
        source_url="/arena",
        verification_level="verified_content",
        route_only=False,
        interactions_pending=False,
    )
    ctx_ev = ContextEvidence(
        citation_id="C1",
        evidence_id="EVID-KB-1-rec1",
        source_type="platform_knowledge_base",
        collection="uptoskills_kb_v0_4",
        chunk_id="rec1_c0",
        record_id="UPT-ARENA-001",
        title="Arena Overview",
        content="Arena provides daily coding challenges and leagues.",
        relevance_label="HIGHLY_RELEVANT",
        relevance_score=0.85,
        original_similarity=0.82,
        original_distance=0.18,
        original_rank=1,
        metadata={"section": "Overview"},
    )
    bundle = ContextBundle(
        query="What is Arena?",
        normalized_query="what is arena",
        retrieval_scope="platform_knowledge_base",
        selected_evidence=[ctx_ev],
        evidence_count=1,
        citation_map=[cit_ref],
    )
    gen = AnswerGenerator(
        llm_router=_FakeSuccessRouter(  # type: ignore[arg-type]
            {"answer": "Arena provides daily coding challenges and leagues [C1].", "cited_ids": ["C1"]}
        )
    )
    res = gen.generate(bundle)

    assert res.response_status == "answered"
    assert len(res.citations) == 1
    assert res.citations[0].source_id == "UPT-ARENA-001"
    assert res.citations[0].source_url == "/arena"
    assert res.citations[0].supporting_sources == []
    assert res.citations[0].supporting_evidence_refs == []
    assert res.source_metadata[0]["source_id"] == "UPT-ARENA-001"


def test_02_official_website_provenance_preservation_end_to_end() -> None:
    content = "UpToSkills Events page publishes official hackathons and Startupthon 2026 schedules."
    web_hit = LiveWebChunkEvidence(
        chunk_id="web_events_c0",
        content=content,
        source_url="https://uptoskills.com/events",
        source_title="Events — UpToSkills",
        hostname="uptoskills.com",
        published_at="2026-12-03T10:00:00+00:00",
        retrieved_at="2026-12-06T12:00:00+00:00",
        freshness_status="cached_fresh",
        cache_hit=True,
        content_hash=_sha256(content),
        section="Schedule",
        similarity=0.81,
        distance=0.19,
        rank=1,
        retrieval_metadata={"section": "Schedule"},
    )
    ret_res = RetrievalResult(
        query="What official events schedule is published?",
        normalized_query="what official events schedule is published",
        retrieval_scope="platform_knowledge_base",
        retrieval_success=True,
        live_web_results=[web_hit],
        total_results=1,
    )
    eval_res = EvidenceEvaluator().evaluate(ret_res)
    bundle = ContextBuilder().build(eval_res)
    gen = AnswerGenerator(
        llm_router=_FakeSuccessRouter(  # type: ignore[arg-type]
            {"answer": "UpToSkills Events lists hackathon and Startupthon schedules [C1].", "cited_ids": ["C1"]}
        )
    )
    res = gen.generate(bundle, evaluation_result=eval_res)

    assert res.response_status == "answered"
    cit = res.citations[0]
    assert cit.source_type == "official_website"
    assert cit.source_url == "https://uptoskills.com/events"
    assert cit.hostname == "uptoskills.com"
    assert cit.published_at == "2026-12-03T10:00:00+00:00"
    assert cit.retrieved_at == "2026-12-06T12:00:00+00:00"
    assert cit.cache_hit is True
    assert cit.freshness_status == "cached_fresh"
    assert cit.freshness_score == pytest.approx(0.9)
    assert cit.authority_tier == "official_website"
    assert cit.validation_status == "valid"

    meta = res.source_metadata[0]
    assert meta["hostname"] == "uptoskills.com"
    assert meta["freshness_status"] == "cached_fresh"
    assert meta["authority_tier"] == "official_website"

    ui_dto = LocalAssistantAdapter._convert_result(res)
    assert ui_dto.citations[0].source_url == "https://uptoskills.com/events"


def test_03_uploaded_document_provenance_preservation_without_owner_leak() -> None:
    auth_alice = TestingAuthProvider().authenticate(user_id="alice")
    up_hit = UploadedChunkEvidence(
        collection="uptoskills_rag",
        document_id="doc_u1",
        chunk_id="doc_u1_c0",
        owner_user_id="alice",
        filename="project_rubric.pdf",
        page_number=4,
        content="Weekly intern project evaluation rubric requires code review submission.",
        distance=0.18,
        similarity=0.82,
        rank=1,
        metadata={"owner_user_id": "alice", "section": "Rubric"},
    )
    ret_res = RetrievalResult(
        query="What does project rubric require weekly?",
        normalized_query="what does project rubric require weekly",
        retrieval_scope="uploaded_documents",
        retrieval_success=True,
        uploaded_document_results=[up_hit],
        total_results=1,
        uploaded_search_executed=True,
    )
    eval_res = EvidenceEvaluator().evaluate(ret_res)
    bundle = ContextBuilder().build(eval_res)
    gen = AnswerGenerator(
        llm_router=_FakeSuccessRouter(  # type: ignore[arg-type]
            {"answer": "The weekly rubric requires code review submission [C1].", "cited_ids": ["C1"]}
        )
    )
    res = gen.generate(bundle, evaluation_result=eval_res, auth_context=auth_alice, enforce_upload_ownership=True)

    cit = res.citations[0]
    assert cit.source_type == "uploaded_document"
    assert cit.document_id == "doc_u1"
    assert cit.filename == "project_rubric.pdf"
    assert cit.page_number == 4
    assert cit.authority_tier == "private_upload"
    assert cit.validation_status == "valid"
    assert cit.freshness_status == "static"
    assert cit.freshness_score == pytest.approx(0.75)
    assert "owner_user_id" not in json.dumps(res.source_metadata)
    assert "alice" not in json.dumps(res.source_metadata)


def test_04_and_05_supporting_refs_and_supporting_sources_propagation() -> None:
    ev_item = EvaluatedEvidence(
        evidence_id="EVID-KB-1-kb_c1",
        source_type="platform_knowledge_base",
        collection="uptoskills_kb_v0_4",
        chunk_id="kb_c1",
        record_id="UPT-INTERNOPS-1",
        title="InternOps Portal",
        source_url="https://internops.uptoskills.com/",
        verification_level="verified_content",
        content="InternOps portal manages daily intern tasks and progress approval.",
        original_similarity=0.83,
        original_distance=0.17,
        original_rank=1,
        relevance_label="HIGHLY_RELEVANT",
        relevance_score=0.84,
        hostname="internops.uptoskills.com",
        authority_tier="curated_kb",
        validation_status="valid",
        freshness_status="curated",
        freshness_score=0.8,
        supporting_sources=[
            "platform_knowledge_base:https://internops.uptoskills.com/",
            "official_website:https://internops.uptoskills.com/",
        ],
        supporting_evidence_refs=["EVID-WEB-1-web_c1"],
    )
    from backend.retrieval.phase9_models import EvidenceEvaluationResult

    eval_res = EvidenceEvaluationResult(
        original_query="What is InternOps?",
        normalized_query="what is internops",
        retrieval_scope="platform_knowledge_base",
        evaluation_success=True,
        evaluated_items=[ev_item],
        label_counts={"HIGHLY_RELEVANT": 1},
    )
    bundle = ContextBuilder().build(eval_res)

    assert bundle.selected_evidence[0].supporting_evidence_refs == ["EVID-WEB-1-web_c1"]
    assert bundle.citation_map[0].supporting_evidence_refs == ["EVID-WEB-1-web_c1"]
    assert len(bundle.citation_map[0].supporting_sources) == 2

    gen = AnswerGenerator(
        llm_router=_FakeSuccessRouter(  # type: ignore[arg-type]
            {"answer": "InternOps manages daily intern tasks [C1].", "cited_ids": ["C1"]}
        )
    )
    res = gen.generate(bundle, evaluation_result=eval_res)

    assert res.citations[0].supporting_evidence_refs == ["EVID-WEB-1-web_c1"]
    assert len(res.citations[0].supporting_sources) == 2
    assert res.retrieved_sources[0].supporting_evidence_refs == ["EVID-WEB-1-web_c1"]
    assert len(res.retrieved_sources[0].supporting_sources) == 2
    assert res.source_metadata[0]["supporting_evidence_refs"] == ["EVID-WEB-1-web_c1"]


def test_06_and_07_validated_and_retrieved_source_metadata_preserved_on_failure() -> None:
    content = "Startupthon mentors review pitch decks and shortlist finalists."
    web_hit = LiveWebChunkEvidence(
        chunk_id="web_fail_c0",
        content=content,
        source_url="https://uptoskills.com/startupthon",
        source_title="Startupthon — UpToSkills",
        hostname="uptoskills.com",
        published_at="2026-12-01T00:00:00+00:00",
        retrieved_at="2026-12-06T12:00:00+00:00",
        freshness_status="live",
        cache_hit=False,
        content_hash=_sha256(content),
        similarity=0.80,
        distance=0.20,
        rank=1,
    )
    ret = RetrievalResult(
        query="How does Startupthon shortlist finalists?",
        normalized_query="how does startupthon shortlist finalists",
        retrieval_scope="platform_knowledge_base",
        retrieval_success=True,
        live_web_results=[web_hit],
        total_results=1,
    )
    eval_res = EvidenceEvaluator().evaluate(ret)
    bundle = ContextBuilder().build(eval_res)

    failed_res = AnswerGenerator(llm_router=_FakeFailureRouter()).generate(  # type: ignore[arg-type]
        bundle, evaluation_result=eval_res
    )
    assert failed_res.response_status == "generation_failed"
    assert failed_res.citations == []
    assert len(failed_res.retrieved_sources) == 1
    r_src = failed_res.retrieved_sources[0]
    assert r_src.hostname == "uptoskills.com"
    assert r_src.published_at == "2026-12-01T00:00:00+00:00"
    assert r_src.retrieved_at == "2026-12-06T12:00:00+00:00"
    assert r_src.freshness_status == "live"
    assert r_src.freshness_score == pytest.approx(1.0)
    assert r_src.authority_tier == "official_website"
    assert r_src.validation_status == "valid"
    assert failed_res.source_metadata[0]["provenance_role"] == "retrieved_evidence_before_failure"
    assert failed_res.source_metadata[0]["authority_tier"] == "official_website"


def test_08_generator_fallback_source_url_uses_evidence_url_and_never_invents() -> None:
    ev_with_url = ContextEvidence(
        citation_id="C1",
        evidence_id="EVID-WEB-1-w1",
        source_type="official_website",
        collection="official_website",
        chunk_id="w1",
        title="Arena — UpToSkills",
        content="Arena coding battles run daily.",
        relevance_label="HIGHLY_RELEVANT",
        relevance_score=0.80,
        original_similarity=0.80,
        original_distance=0.20,
        original_rank=1,
        source_url="https://uptoskills.com/arena",
        hostname="uptoskills.com",
        authority_tier="official_website",
        validation_status="valid",
        metadata={"section": "Battles"},  # Intentionally omits source_url from metadata!
    )
    ev_without_url = ContextEvidence(
        citation_id="C2",
        evidence_id="EVID-UP-1-u1",
        source_type="uploaded_document",
        collection="uptoskills_rag",
        document_id="doc_u1",
        chunk_id="u1",
        filename="notes.txt",
        content="Notes without external URL.",
        relevance_label="RELEVANT",
        relevance_score=0.60,
        original_similarity=0.60,
        original_distance=0.40,
        original_rank=1,
        source_url=None,
        authority_tier="private_upload",
        validation_status="valid",
        metadata={},
    )
    bundle_empty_cits = ContextBundle(
        query="Arena?",
        normalized_query="arena",
        retrieval_scope="hybrid",
        selected_evidence=[ev_with_url, ev_without_url],
        evidence_count=2,
        citation_map=[],
    )
    retrieved = _build_retrieved_sources(bundle_empty_cits)

    assert len(retrieved) == 2
    assert retrieved[0].source_url == "https://uptoskills.com/arena"
    assert retrieved[0].hostname == "uptoskills.com"
    assert retrieved[1].source_url is None


def test_09_empty_optional_metadata_compatibility() -> None:
    cit_ref = CitationReference(
        citation_id="C1",
        evidence_id="EVID-KB-1-min",
        source_type="platform_knowledge_base",
        collection="uptoskills_kb_v0_4",
        chunk_id="min_c0",
    )
    bundle = ContextBundle(
        query="Minimal test",
        normalized_query="minimal test",
        selected_evidence=[
            ContextEvidence(
                citation_id="C1",
                evidence_id="EVID-KB-1-min",
                source_type="platform_knowledge_base",
                collection="uptoskills_kb_v0_4",
                chunk_id="min_c0",
                content="Minimal valid evidence block content.",
                relevance_label="RELEVANT",
                relevance_score=0.50,
                original_similarity=0.50,
                original_distance=0.50,
                original_rank=1,
            )
        ],
        evidence_count=1,
        citation_map=[cit_ref],
    )
    res = AnswerGenerator(
        llm_router=_FakeSuccessRouter({"answer": "Minimal grounded answer [C1].", "cited_ids": ["C1"]})  # type: ignore[arg-type]
    ).generate(bundle)

    assert res.citations[0].source_url is None
    assert res.citations[0].hostname is None
    assert res.citations[0].supporting_sources == []
    assert "hostname" not in res.source_metadata[0]
    assert "supporting_sources" not in res.source_metadata[0]


def test_10_and_14_duplicate_attribution_preserved_without_fake_citation_entries() -> None:
    dup_text = "UpToSkills Arena rewards monthly top performers with Aura points and verified badges."
    kb = PlatformChunkEvidence(
        collection="uptoskills_kb_v0_4",
        record_id="UPT-ARENA-REWARD",
        chunk_id="kb_dup_c0",
        title="Arena Rewards — UpToSkills",
        section="Rewards",
        source_url="https://uptoskills.com/leagues/pro-rewards",
        verification_level="verified_content",
        route_only=False,
        interactions_pending=False,
        content=dup_text,
        distance=0.18,
        similarity=0.82,
        rank=1,
    )
    web = LiveWebChunkEvidence(
        chunk_id="web_dup_c0",
        content=dup_text,
        source_url="https://uptoskills.com/arena",
        source_title="Arena — UpToSkills",
        hostname="uptoskills.com",
        published_at="2026-12-05T08:00:00+00:00",
        retrieved_at="2026-12-06T12:00:00+00:00",
        freshness_status="live",
        cache_hit=False,
        content_hash=_sha256(dup_text),
        similarity=0.82,
        distance=0.18,
        rank=1,
    )
    ret = RetrievalResult(
        query="What rewards do Arena top performers earn?",
        normalized_query="what rewards do arena top performers earn",
        retrieval_scope="platform_knowledge_base",
        retrieval_success=True,
        platform_results=[kb],
        live_web_results=[web],
        hybrid_merge_index=build_rrf_merge_index([], [kb], live_web_results=[web]),
        total_results=2,
        platform_search_executed=True,
    )
    eval_res = EvidenceEvaluator().evaluate(ret)
    bundle = ContextBuilder().build(eval_res)

    # Deduplicated cleanly into ONE canonical ContextBundle entry and ONE CitationReference (no fake second entry)
    assert eval_res.duplicate_count == 1
    assert len(bundle.selected_evidence) == 1
    assert len(bundle.citation_map) == 1

    res = AnswerGenerator(
        llm_router=_FakeSuccessRouter(  # type: ignore[arg-type]
            {"answer": "Arena top performers receive Aura points and verified badges [C1].", "cited_ids": ["C1"]}
        )
    ).generate(bundle, evaluation_result=eval_res)

    assert len(res.citations) == 1
    cit = res.citations[0]
    # Canonical URL stays pinned strictly to surviving verified source
    assert cit.source_url in ("https://uptoskills.com/arena", "https://uptoskills.com/leagues/pro-rewards")
    assert len(cit.supporting_sources) == 2
    assert any("platform_knowledge_base:" in s for s in cit.supporting_sources)
    assert any("official_website:" in s for s in cit.supporting_sources)
    assert len(cit.supporting_evidence_refs) == 1


def test_11_invalid_and_fabricated_citation_ids_rejected() -> None:
    bundle = ContextBundle(
        query="Arena?",
        normalized_query="arena",
        selected_evidence=[
            ContextEvidence(
                citation_id="C1",
                evidence_id="EVID-KB-1-k1",
                source_type="platform_knowledge_base",
                collection="uptoskills_kb_v0_4",
                chunk_id="k1",
                record_id="UPT-ARENA-1",
                title="Arena",
                source_url="https://uptoskills.com/arena",
                content="Arena offers daily coding challenges.",
                relevance_label="HIGHLY_RELEVANT",
                relevance_score=0.80,
                original_similarity=0.80,
                original_distance=0.20,
                original_rank=1,
            )
        ],
        evidence_count=1,
        citation_map=[
            CitationReference(
                citation_id="C1",
                evidence_id="EVID-KB-1-k1",
                source_type="platform_knowledge_base",
                collection="uptoskills_kb_v0_4",
                chunk_id="k1",
                record_id="UPT-ARENA-1",
                title="Arena",
                source_url="https://uptoskills.com/arena",
            )
        ],
    )
    gen = AnswerGenerator(
        llm_router=_FakeSuccessRouter(  # type: ignore[arg-type]
            {
                "answer": "Arena offers coding challenges [C1] with secret payouts [C99] and [UPT-FAKE-1].",
                "cited_ids": ["C1", "C99", "UPT-FAKE-1"],
            }
        )
    )
    res = gen.generate(bundle)

    assert [c.citation_id for c in res.citations] == ["C1"]
    assert set(res.rejected_citation_ids) == {"C99", "UPT-FAKE-1"}
    assert "[C99]" not in res.answer
    assert "[UPT-FAKE-1]" not in res.answer


@pytest.mark.parametrize(
    "bad_ref",
    [
        CitationReference(
            citation_id="C2",
            evidence_id="EVID-WEB-1-badhost",
            source_type="official_website",
            collection="official_website",
            chunk_id="badhost",
            source_url="https://evil.example.com/arena",
            hostname="evil.example.com",
        ),
        CitationReference(
            citation_id="C2",
            evidence_id="EVID-WEB-1-pending",
            source_type="official_website",
            collection="official_website",
            chunk_id="pending",
            source_url="https://recruitus.uptoskills.com/jobs",
            hostname="recruitus.uptoskills.com",
        ),
        CitationReference(
            citation_id="C2",
            evidence_id="EVID-WEB-1-mismatch",
            source_type="official_website",
            collection="official_website",
            chunk_id="mismatch",
            source_url="https://uptoskills.com/arena",
            hostname="internops.uptoskills.com",
        ),
        CitationReference(
            citation_id="C2",
            evidence_id="EVID-KB-1-xss",
            source_type="platform_knowledge_base",
            collection="uptoskills_kb_v0_4",
            chunk_id="xss",
            source_url="javascript:alert(1)",
        ),
        CitationReference(
            citation_id="C2",
            evidence_id="EVID-WEB-1-invalidflag",
            source_type="official_website",
            collection="official_website",
            chunk_id="invalidflag",
            source_url="https://uptoskills.com/arena",
            hostname="uptoskills.com",
            validation_status="invalid_provenance",
        ),
    ],
)
def test_12_fabricated_or_unverified_urls_cannot_become_validated_citations(
    bad_ref: CitationReference,
) -> None:
    valid_ref = CitationReference(
        citation_id="C1",
        evidence_id="EVID-KB-1-ok",
        source_type="platform_knowledge_base",
        collection="uptoskills_kb_v0_4",
        chunk_id="ok",
        record_id="UPT-ARENA-1",
        title="Arena",
        source_url="https://uptoskills.com/arena",
    )
    bundle = ContextBundle(
        query="Arena?",
        normalized_query="arena",
        selected_evidence=[
            ContextEvidence(
                citation_id="C1",
                evidence_id="EVID-KB-1-ok",
                source_type="platform_knowledge_base",
                collection="uptoskills_kb_v0_4",
                chunk_id="ok",
                record_id="UPT-ARENA-1",
                content="Arena verified info.",
                relevance_label="HIGHLY_RELEVANT",
                relevance_score=0.8,
                original_similarity=0.8,
                original_distance=0.2,
                original_rank=1,
                source_url="https://uptoskills.com/arena",
            ),
            ContextEvidence(
                citation_id="C2",
                evidence_id=bad_ref.evidence_id,
                source_type=bad_ref.source_type,
                collection=bad_ref.collection,
                chunk_id=bad_ref.chunk_id,
                content="Unverified external or dangerous source claim.",
                relevance_label="RELEVANT",
                relevance_score=0.6,
                original_similarity=0.6,
                original_distance=0.4,
                original_rank=2,
                source_url=bad_ref.source_url,
                hostname=bad_ref.hostname,
                validation_status=bad_ref.validation_status,
            ),
        ],
        evidence_count=2,
        citation_map=[valid_ref, bad_ref],
    )
    validator = ResponseValidator()
    clean_ans, cits, rejected, _, _ = validator.validate_and_ground(
        raw_payload={"answer": "Verified [C1] and unverified [C2].", "cited_ids": ["C1", "C2"]},
        raw_text="",
        context_bundle=bundle,
    )

    assert [c.citation_id for c in cits] == ["C1"]
    assert "C2" in rejected
    assert "[C2]" not in clean_ans


def test_13_existing_included_citation_allowlist_remains_enforced() -> None:
    bundle = ContextBundle(
        query="Events?",
        normalized_query="events",
        selected_evidence=[
            ContextEvidence(
                citation_id="C1",
                evidence_id="EVID-1",
                source_type="platform_knowledge_base",
                collection="uptoskills_kb_v0_4",
                chunk_id="k1",
                content="First chunk.",
                relevance_label="HIGHLY_RELEVANT",
                relevance_score=0.8,
                original_similarity=0.8,
                original_distance=0.2,
                original_rank=1,
            ),
            ContextEvidence(
                citation_id="C2",
                evidence_id="EVID-2",
                source_type="platform_knowledge_base",
                collection="uptoskills_kb_v0_4",
                chunk_id="k2",
                content="Omitted second chunk.",
                relevance_label="RELEVANT",
                relevance_score=0.6,
                original_similarity=0.6,
                original_distance=0.4,
                original_rank=2,
            ),
        ],
        evidence_count=2,
        citation_map=[
            CitationReference(
                citation_id="C1",
                evidence_id="EVID-1",
                source_type="platform_knowledge_base",
                collection="uptoskills_kb_v0_4",
                chunk_id="k1",
                record_id="R1",
            ),
            CitationReference(
                citation_id="C2",
                evidence_id="EVID-2",
                source_type="platform_knowledge_base",
                collection="uptoskills_kb_v0_4",
                chunk_id="k2",
                record_id="R2",
            ),
        ],
    )
    _, cits, rejected, _, _ = ResponseValidator().validate_and_ground(
        raw_payload={"answer": "Only C1 was in prompt [C1, C2].", "cited_ids": ["C1", "C2"]},
        raw_text="",
        context_bundle=bundle,
        included_citation_ids=["C1"],
    )

    assert [c.citation_id for c in cits] == ["C1"]
    assert rejected == ["C2"]
