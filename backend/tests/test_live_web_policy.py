"""
Offline mocked tests for W1.2b KB-First Retrieval Routing, Domain/Source Routing,
In-Memory Semantic Scoring, and M1-Compatible Orchestration Interface.
"""

from __future__ import annotations

import hashlib
import math
import socket
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List

import chromadb
import httpx

from backend import config as _cfg
from backend.query.models import QueryAnalysisResult
from backend.retrieval.live_web import AllowlistedWebFetcher, LiveWebsiteRetriever
from backend.retrieval.live_web_policy import (
    LiveWebRetrievalCoordinator,
    M1CompatibleRetrievalInput,
    evaluate_live_web_decision,
    resolve_official_web_sources,
)
from backend.retrieval.models import PlatformChunkEvidence, RetrievalResult
from backend.retrieval.phase9_models import EvaluatedEvidence, EvidenceEvaluationResult
from backend.retrieval.web_cache import WebCacheManager


def _fake_dns(ip_addr: str = "93.184.216.34"):
    return lambda host, port, type=0: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip_addr, port))]


def _make_query_analysis(
    query: str,
    *,
    is_in_domain: bool = True,
    domain: str | None = "student_app",
    module: str | None = None,
    feature: str | None = None,
    needs_clarification: bool = False,
) -> QueryAnalysisResult:
    return QueryAnalysisResult(
        original_query=query,
        normalized_query=query,
        domain=domain,  # type: ignore[arg-type]
        module=module,
        feature=feature,
        intent="information",
        confidence=0.85 if is_in_domain else 0.0,
        domain_confidence=0.85 if domain else 0.0,
        intent_confidence=0.85,
        module_confidence=0.85 if module else 0.0,
        is_in_domain=is_in_domain,
        is_valid_query=True,
        needs_clarification=needs_clarification,
        clarification_reason="Ambiguous target" if needs_clarification else None,
        candidate_domains=[domain] if domain else [],
    )


def _make_eval_item(
    record_id: str,
    *,
    title: str = "Arena",
    source_url: str | None = "https://uptoskills.com/arena",
    relevance_label: str = "HIGHLY_RELEVANT",
    relevance_score: float = 0.78,
    route_only: bool = False,
    limitations: List[str] | None = None,
    inspected_on: str | None = "2026-12-05",
) -> EvaluatedEvidence:
    return EvaluatedEvidence(
        evidence_id=f"EVID-KB-1-{record_id}_0",
        source_type="platform_knowledge_base",
        collection="uptoskills_kb_v0_4",
        chunk_id=f"{record_id}_0",
        record_id=record_id,
        title=title,
        source_url=source_url,
        route_only=route_only,
        interactions_pending=False,
        limitations=list(limitations or []),
        content=f"{title}: documented curated KB content.",
        original_similarity=0.65,
        original_distance=0.35,
        original_rank=1,
        relevance_label=relevance_label,  # type: ignore[arg-type]
        relevance_score=relevance_score,
        metadata={"inspected_on": inspected_on} if inspected_on else {},
    )


def _eval_result(
    query: str,
    items: List[EvaluatedEvidence],
    *,
    insufficient: bool = False,
    scope: str = "platform_knowledge_base",
    needs_clarification: bool = False,
) -> EvidenceEvaluationResult:
    return EvidenceEvaluationResult(
        original_query=query,
        normalized_query=query,
        retrieval_scope=scope,  # type: ignore[arg-type]
        evaluation_success=True,
        insufficient_evidence=insufficient,
        needs_clarification=needs_clarification,
        evaluated_items=items,
    )


class _DeterministicEmbeddingStub:
    """Lightweight deterministic 384-d cosine-compatible embedding double for offline tests."""

    @staticmethod
    def _embed(text: str) -> List[float]:
        low = text.lower()
        dims = [0.0] * 384
        dims[0] = 1.0 if ("arena" in low or "xp" in low) else 0.1
        dims[1] = 1.0 if ("faq" in low or "college" in low or "faculty" in low) else 0.1
        dims[2] = 1.0 if ("corporate" in low or "hr" in low or "hire" in low) else 0.1
        dims[3] = 1.0 if ("event" in low or "hackathon" in low or "2026" in low) else 0.1
        norm = math.sqrt(sum(v * v for v in dims))
        return [v / norm for v in dims]

    def embed_query(self, query: str) -> List[float]:
        return self._embed(query)

    def embed_queries(self, queries: List[str]) -> List[List[float]]:
        return [self._embed(q) for q in queries]


def _mock_coordinator(
    tmp_path: Path,
    html_body: str,
    *,
    enabled: bool = True,
    call_counter: dict | None = None,
) -> LiveWebRetrievalCoordinator:
    def _dispatch(req: httpx.Request) -> httpx.Response:
        if call_counter is not None:
            call_counter["calls"] = call_counter.get("calls", 0) + 1
            call_counter.setdefault("urls", []).append(str(req.url))
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html", "Last-Modified": "Sat, 06 Dec 2026 08:00:00 GMT"},
            text=html_body,
        )

    cache = WebCacheManager(db_path=tmp_path / "web_cache.db")
    retriever = LiveWebsiteRetriever(
        enabled=enabled,
        cache=cache,
        fetcher=AllowlistedWebFetcher(
            transport=httpx.MockTransport(_dispatch),
            dns_resolver=_fake_dns(),
        ),
    )
    return LiveWebRetrievalCoordinator(
        enabled=enabled,
        web_retriever=retriever,
        embedding_service=_DeterministicEmbeddingStub(),  # type: ignore[arg-type]
    )


def test_kb_sufficient_skips_live_retrieval_without_http_calls(tmp_path):
    # 1. Sufficient curated KB evidence skips live retrieval cleanly
    q = "How much XP can I earn daily in Arena?"
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    qa = _make_query_analysis(q, module="arena")
    kb_ev = _make_eval_item("UPT-ARENA-001", title="Arena", relevance_label="HIGHLY_RELEVANT", relevance_score=0.82)
    eval_res = _eval_result(q, [kb_ev])
    calls = {"calls": 0}
    coord = _mock_coordinator(tmp_path, "<html><body>Arena</body></html>", enabled=True, call_counter=calls)

    out = coord.execute(
        M1CompatibleRetrievalInput(effective_query=q, query_analysis=qa, evaluation_result=eval_res),
        now=now,
    )
    assert out.decision.should_fetch is False
    assert out.decision.reason == "LIVE_RETRIEVAL_NOT_REQUIRED"
    assert out.live_web_results == []
    assert calls["calls"] == 0


def test_insufficient_route_only_incomplete_faq_freshness_and_stale_triggers(tmp_path):
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)

    # 2. No usable KB evidence triggers decision to fetch
    q_insuff = "What does UpToSkills offer for HR and corporate recruiters?"
    d_insuff = evaluate_live_web_decision(
        query_text=q_insuff,
        query_analysis=_make_query_analysis(q_insuff, module="enterprise"),
        evaluation_result=_eval_result(q_insuff, [], insufficient=True),
        enabled=True,
        now=now,
    )
    assert d_insuff.should_fetch is True
    assert d_insuff.reason == "INSUFFICIENT_KB_EVIDENCE"
    assert "https://uptoskills.com/" in d_insuff.candidate_urls
    assert "https://uptoskills.com/partner-with-us" in d_insuff.candidate_urls

    # 3. Route-only KB results trigger additional retrieval
    q_route = "Explain all details of Campus Ambassador responsibilities and stipend rules."
    kb_route = _make_eval_item(
        "UPT-DISCOVER-003",
        title="Campus Ambassador Programme",
        source_url="https://uptoskills.com/campus-ambassador",
        relevance_label="PARTIALLY_RELEVANT",
        relevance_score=0.42,
        route_only=True,
    )
    d_route = evaluate_live_web_decision(
        query_text=q_route,
        query_analysis=_make_query_analysis(q_route),
        evaluation_result=_eval_result(q_route, [kb_route]),
        enabled=True,
        now=now,
    )
    assert d_route.should_fetch is True
    assert d_route.reason == "INCOMPLETE_KB_COVERAGE"
    assert d_route.candidate_urls[0] == "https://uptoskills.com/campus-ambassador"

    # 4. Incomplete FAQ coverage (`UPT-SUPPORT-FAQ-001` entries 1-15 of 221) triggers additional retrieval
    q_faq = "What FAQ policies apply to faculty and colleges?"
    kb_faq = _make_eval_item(
        "UPT-SUPPORT-FAQ-001",
        title="Help Center — Frequently Asked Questions",
        source_url="https://uptoskills.com/help/faqs",
        relevance_label="RELEVANT",
        relevance_score=0.60,
        limitations=["The page exposes 221 answers but only entries 1–15 were returned."],
    )
    d_faq = evaluate_live_web_decision(
        query_text=q_faq,
        query_analysis=_make_query_analysis(q_faq, module="support"),
        evaluation_result=_eval_result(q_faq, [kb_faq]),
        enabled=True,
        now=now,
    )
    assert d_faq.should_fetch is True
    assert d_faq.reason == "INCOMPLETE_KB_COVERAGE"
    assert "https://uptoskills.com/help/faqs" in d_faq.candidate_urls

    # 5. Latest/current queries trigger freshness evaluation even when KB is otherwise sufficient
    q_latest = "What are the latest Arena XP rewards currently active?"
    kb_fresh = _make_eval_item("UPT-ARENA-001", title="Arena", relevance_score=0.80, inspected_on="2026-12-06")
    d_latest = evaluate_live_web_decision(
        query_text=q_latest,
        query_analysis=_make_query_analysis(q_latest, module="arena"),
        evaluation_result=_eval_result(q_latest, [kb_fresh]),
        enabled=True,
        now=now,
    )
    assert d_latest.should_fetch is True
    assert d_latest.reason == "FRESHNESS_REQUIRED"
    assert d_latest.explicit_latest is True

    # 6. Stale information on time-sensitive topic (`> LIVE_WEB_STALENESS_DAYS`) triggers refresh
    q_stale = "What Startupthon events are scheduled?"
    old_date = (now - timedelta(days=_cfg.LIVE_WEB_STALENESS_DAYS + 3)).strftime("%Y-%m-%d")
    kb_stale = _make_eval_item(
        "UPT-COMPETE-005",
        title="Startupthon",
        source_url="https://uptoskills.com/startupthon",
        relevance_score=0.65,
        inspected_on=old_date,
    )
    d_stale = evaluate_live_web_decision(
        query_text=q_stale,
        query_analysis=_make_query_analysis(q_stale, module="events"),
        evaluation_result=_eval_result(q_stale, [kb_stale]),
        enabled=True,
        now=now,
    )
    assert d_stale.should_fetch is True
    assert d_stale.reason == "STALE_KB_EVIDENCE"


def test_blocking_guards_ood_clarification_private_upload_and_disabled_flag(tmp_path):
    calls = {"calls": 0}
    coord = _mock_coordinator(tmp_path, "<html><body>Unused</body></html>", enabled=True, call_counter=calls)
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)

    # 7. Unrelated / OOD query rejected with zero HTTP requests
    r_ood = coord.execute(
        M1CompatibleRetrievalInput(
            effective_query="What is the weather forecast tomorrow?",
            query_analysis=_make_query_analysis("What is the weather forecast tomorrow?", is_in_domain=False, domain=None),
        ),
        now=now,
    )
    assert r_ood.decision.should_fetch is False
    assert r_ood.decision.reason == "OUT_OF_DOMAIN"
    assert calls["calls"] == 0

    # 8. Unresolved clarification does not trigger retrieval
    r_clar = coord.execute(
        M1CompatibleRetrievalInput(
            effective_query="Where can I view Skill Leagues?",
            query_analysis=_make_query_analysis("Where can I view Skill Leagues?", domain=None, needs_clarification=True),
        ),
        now=now,
    )
    assert r_clar.decision.should_fetch is False
    assert r_clar.decision.reason == "CLARIFICATION_REQUIRED"
    assert calls["calls"] == 0

    # 9. Private-upload-only query does not trigger public web fetch
    r_up = coord.execute(
        M1CompatibleRetrievalInput(
            effective_query="Summarize my uploaded resume PDF",
            query_analysis=_make_query_analysis("Summarize my uploaded resume PDF", is_in_domain=False, domain=None),
            retrieval_result=RetrievalResult(
                query="Summarize my uploaded resume PDF",
                retrieval_scope="uploaded_documents",
                retrieval_success=True,
            ),
        ),
        now=now,
    )
    assert r_up.decision.should_fetch is False
    assert r_up.decision.reason == "PRIVATE_UPLOAD_ONLY"
    assert calls["calls"] == 0

    # 10. Disabled feature flag (`RAG_ENABLE_LIVE_WEB=false`) blocks HTTP requests cleanly
    calls_off = {"calls": 0}
    coord_off = _mock_coordinator(tmp_path, "<html><body>Unused</body></html>", enabled=False, call_counter=calls_off)
    assert _cfg.LIVE_WEB_ENABLED is False
    r_off = coord_off.execute(
        M1CompatibleRetrievalInput(
            effective_query="Latest UpToSkills events",
            query_analysis=_make_query_analysis("Latest UpToSkills events", module="events"),
            evaluation_result=_eval_result("Latest UpToSkills events", [], insufficient=True),
        ),
        now=now,
    )
    assert r_off.decision.should_fetch is False
    assert r_off.decision.reason == "LIVE_WEB_DISABLED"
    assert "FRESHNESS_REQUIRED" in r_off.decision.secondary_reasons
    assert calls_off["calls"] == 0


def test_domain_source_routing_recruitus_internops_kb_preference_and_rejection():
    # 11. RecruitUs pending-verification restriction is preserved
    r_rec = resolve_official_web_sources(
        "What hiring workflows does recruitus offer on UpToSkills?",
        query_analysis=_make_query_analysis("What hiring workflows does recruitus offer on UpToSkills?"),
    )
    assert all("recruitus.uptoskills.com" not in u for u in r_rec.candidate_urls)
    assert any("recruitus.uptoskills.com" in k for k in r_rec.rejected_urls)

    # 12. InternOps public-path restriction is preserved (only `/` entry allowed, private tabs rejected)
    r_ops = resolve_official_web_sources(
        "How do I access InternOps portal and check attendance?",
        query_analysis=_make_query_analysis("How do I access InternOps portal?", domain="internops", module="portal"),
        explicit_urls=[
            "https://internops.uptoskills.com/",
            "https://internops.uptoskills.com/dashboard",
            "https://internops.uptoskills.com/attendance",
            "https://internops.uptoskills.com/tasks",
        ],
    )
    assert "https://internops.uptoskills.com/" in r_ops.candidate_urls
    assert "https://internops.uptoskills.com/dashboard" in r_ops.rejected_urls
    assert "https://internops.uptoskills.com/attendance" in r_ops.rejected_urls
    assert "https://internops.uptoskills.com/tasks" in r_ops.rejected_urls

    # 13 & 14. Existing relevant KB source URLs preferred first; arbitrary unverified URLs rejected
    kb_hit = PlatformChunkEvidence(
        collection="uptoskills_kb_v0_4",
        record_id="UPT-LEAGUES-003",
        chunk_id="UPT-LEAGUES-003_0",
        title="Elite Pro Rewards & Leaderboard",
        source_url="https://uptoskills.com/leagues/pro-rewards",
        route_only=False,
        interactions_pending=False,
        content="Pro monthly cash rewards",
        distance=0.25,
        similarity=0.75,
        rank=1,
    )
    kb_auth_hit = PlatformChunkEvidence(
        collection="uptoskills_kb_v0_4",
        record_id="UPT-AI-ASSESSMENT-001",
        chunk_id="UPT-AI-ASSESSMENT-001_0",
        title="AI Assessment",
        source_url="https://uptoskills.com/student-dashboard/ai-practice/assessment",
        route_only=True,
        interactions_pending=True,
        content="Authenticated assessment route",
        distance=0.40,
        similarity=0.60,
        rank=2,
    )
    r_pref = resolve_official_web_sources(
        "What are the latest Pro Rewards prizes?",
        query_analysis=_make_query_analysis("What are the latest Pro Rewards prizes?", module="leagues"),
        retrieval_result=RetrievalResult(
            query="What are the latest Pro Rewards prizes?",
            retrieval_scope="platform_knowledge_base",
            retrieval_success=True,
            platform_results=[kb_hit, kb_auth_hit],
        ),
        explicit_urls=[
            "https://evil-domain.example/pro-rewards",
            "https://blog.uptoskills.com/arbitrary",
        ],
    )
    assert r_pref.candidate_urls[0] == "https://uptoskills.com/leagues/pro-rewards"
    assert r_pref.kb_preferred_urls == ["https://uptoskills.com/leagues/pro-rewards"]
    assert "https://uptoskills.com/student-dashboard/ai-practice/assessment" in r_pref.rejected_urls
    assert "https://evil-domain.example/pro-rewards" in r_pref.rejected_urls
    assert "https://blog.uptoskills.com/arbitrary" in r_pref.rejected_urls


def test_in_memory_semantic_scoring_provenance_and_existing_kb_preservation(tmp_path):
    # 15 & 16. Live chunks scored via QueryEmbeddingService retain provenance & leave Chroma/KB intact
    kb_sha_before = hashlib.sha256(Path(_cfg.KB_SOURCE_PATH).read_bytes()).hexdigest()
    chroma = chromadb.PersistentClient(path=str(_cfg.CHROMA_PERSIST_DIR))
    kb_count_before = chroma.get_collection(_cfg.KB_COLLECTION_NAME).count()

    html = """
    <html><head><title>Help Center FAQs — UpToSkills</title>
    <meta property="article:published_time" content="2026-12-06T07:00:00Z" /></head>
    <body><main>
      <h1>Faculty and College Placement Cell Collaboration</h1>
      <p>UpToSkills supports faculty and college placement teams with campus assessment drives, student tracking, and analytics.</p>
      <h2>General Arena Unrelated Paragraph</h2>
      <p>Daily Arena coding challenges help students improve problem solving skills across languages.</p>
    </main></body></html>
    """
    calls = {"calls": 0}
    coord = _mock_coordinator(tmp_path, html, enabled=True, call_counter=calls)
    q = "What UpToSkills features exist for faculty and colleges?"
    kb_faq = _make_eval_item(
        "UPT-SUPPORT-FAQ-001",
        title="Help Center — Frequently Asked Questions",
        source_url="https://uptoskills.com/help/faqs",
        relevance_label="RELEVANT",
        relevance_score=0.50,
        limitations=["The page exposes 221 answers but only entries 1–15 were returned."],
    )
    res = coord.execute(
        M1CompatibleRetrievalInput(
            effective_query=q,
            query_analysis=_make_query_analysis(q, module="enterprise"),
            evaluation_result=_eval_result(q, [kb_faq]),
        ),
        top_k=5,
        now=datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc),
    )

    assert res.decision.should_fetch is True
    assert res.decision.reason == "INCOMPLETE_KB_COVERAGE"
    assert calls["calls"] >= 1
    assert len(res.live_web_results) >= 1
    top_hit = res.live_web_results[0]
    assert "Faculty and College" in top_hit.content
    assert top_hit.source_type == "official_website"
    assert top_hit.source_url == "https://uptoskills.com/help/faqs"
    assert top_hit.hostname == "uptoskills.com"
    assert top_hit.published_at == "2026-12-06T07:00:00Z"
    assert top_hit.retrieved_at
    assert top_hit.freshness_status == "live"
    assert 0.0 < top_hit.similarity <= 1.0
    assert top_hit.rank == 1

    # Confirm ChromaDB and KB JSON remain untouched
    assert hashlib.sha256(Path(_cfg.KB_SOURCE_PATH).read_bytes()).hexdigest() == kb_sha_before
    assert chroma.get_collection(_cfg.KB_COLLECTION_NAME).count() == kb_count_before
