"""
Offline tests for W1.2a Isolated Web Cache (`web_cache.db`) & Storage Separation:
- Cache hit (fresh), cache expiration, conditional ETag/Last-Modified 304 refresh
- Stale cache fallback preserving original fetched timestamp & explicit `stale` status
- Strict storage separation from ChromaDB (`uptoskills_kb_v0_4`, `uptoskills_rag`) & `metadata.db`
"""

from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
import socket

import chromadb
import httpx

from backend import config as _cfg
from backend.retrieval.live_web import AllowlistedWebFetcher, LiveWebsiteRetriever
from backend.retrieval.models import RetrievalResult
from backend.retrieval.web_cache import WebCacheManager


def _fake_dns(ip_addr: str):
    family = socket.AF_INET6 if ":" in ip_addr else socket.AF_INET
    return lambda host, port, type=0: [(family, socket.SOCK_STREAM, 6, "", (ip_addr, port))]


def _sample_html(body_line: str) -> str:
    return (
        "<html><head>"
        "<title>Elite Pro Rewards & Leaderboard — UpToSkills</title>"
        '<meta property="article:published_time" content="2026-12-01T00:00:00Z" />'
        "</head><body><main>"
        "<h1>Elite Pro Monthly Rewards</h1>"
        f"<p>{body_line} Active Elite Pro members on UpToSkills compete across daily, weekly, and monthly leaderboards.</p>"
        "</main></body></html>"
    )


def test_web_cache_hit_expiration_conditional_refresh_and_stale_fallback(tmp_path):
    db_path = tmp_path / "web_cache" / "web_cache.db"
    cache = WebCacheManager(db_path=db_path)

    http_calls = {"count": 0, "if_none_match": []}
    mode = {"behavior": "v1"}

    def _handler(req: httpx.Request) -> httpx.Response:
        http_calls["count"] += 1
        http_calls["if_none_match"].append(req.headers.get("if-none-match"))
        if mode["behavior"] == "v1":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html", "ETag": '"etag-v1"', "Last-Modified": "Mon, 01 Dec 2026 00:00:00 GMT"},
                text=_sample_html("Top 3 Pro monthly winners receive cash rewards of Rs 5000, Rs 3000, and Rs 2000."),
            )
        if mode["behavior"] == "304":
            return httpx.Response(
                304,
                headers={"ETag": '"etag-v1"'},
            )
        if mode["behavior"] == "fail":
            return httpx.Response(503, text="Upstream temporarily unavailable")
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html", "ETag": '"etag-v2"'},
            text=_sample_html("Updated Elite Pro monthly prize breakdown published on official announcement page."),
        )

    retriever = LiveWebsiteRetriever(
        enabled=True,
        cache=cache,
        fetcher=AllowlistedWebFetcher(
            transport=httpx.MockTransport(_handler),
            dns_resolver=_fake_dns("93.184.216.34"),
        ),
    )

    t0 = datetime(2026, 12, 6, 10, 0, 0, tzinfo=timezone.utc)

    # First fetch populates SQLite cache (`freshness_status="live"`, `cache_hit=False`)
    r1 = retriever.retrieve_url("https://uptoskills.com/leagues/pro-rewards", now=t0)
    assert r1.success is True
    assert r1.freshness_status == "live"
    assert r1.cache_hit is False
    assert http_calls["count"] == 1
    assert r1.chunks[0].source_type == "official_website"
    assert r1.chunks[0].hostname == "uptoskills.com"
    assert r1.chunks[0].published_at == "2026-12-01T00:00:00Z"
    assert r1.chunks[0].retrieved_at == t0.isoformat()

    # Verify Backward Compatibility with RetrievalResult
    rr = RetrievalResult(
        query="Pro rewards",
        retrieval_success=True,
        live_web_results=r1.chunks,
    )
    assert len(rr.live_web_results) == len(r1.chunks)
    assert rr.live_web_results[0].source_type == "official_website"

    # 20. Cache hit within 2h events TTL -> 0 HTTP requests
    t_hit = t0 + timedelta(minutes=30)
    r2 = retriever.retrieve_url("https://uptoskills.com/leagues/pro-rewards", now=t_hit)
    assert r2.success is True
    assert r2.freshness_status == "cached_fresh"
    assert r2.cache_hit is True
    assert r2.chunks[0].retrieved_at == t0.isoformat()
    assert http_calls["count"] == 1

    # 22. Cache expired -> conditional 304 refresh sends If-None-Match & preserves content
    t_exp = t0 + timedelta(hours=3)
    mode["behavior"] = "304"
    r3 = retriever.retrieve_url("https://uptoskills.com/leagues/pro-rewards", now=t_exp)
    assert r3.success is True
    assert r3.freshness_status == "cached_fresh"
    assert r3.cache_hit is True
    assert http_calls["count"] == 2
    assert http_calls["if_none_match"][-1] == '"etag-v1"'
    assert r3.chunks[0].retrieved_at == t_exp.isoformat()
    assert r3.chunks[0].retrieval_metadata.get("conditional_refresh_304") is True

    # 23. Expired again -> upstream failure (503) falls back cleanly to stale cache WITHOUT updating timestamp
    t_fail = t_exp + timedelta(hours=3)
    mode["behavior"] = "fail"
    r4 = retriever.retrieve_url("https://uptoskills.com/leagues/pro-rewards", now=t_fail)
    assert r4.success is True
    assert r4.freshness_status == "stale"
    assert r4.cache_hit is True
    assert r4.error_code == "STALE_CACHE_FALLBACK"
    assert r4.chunks[0].freshness_status == "stale"
    # Critical invariant: never mislabel stale timestamp as fresh
    assert r4.chunks[0].retrieved_at == t_exp.isoformat()

    # 21. Cache expiration with live 200 update -> replaces content & becomes live
    t_upd = t_fail + timedelta(minutes=10)
    mode["behavior"] = "v2"
    r5 = retriever.retrieve_url("https://uptoskills.com/leagues/pro-rewards", explicit_latest=True, now=t_upd)
    assert r5.success is True
    assert r5.freshness_status == "live"
    assert r5.cache_hit is False
    assert "Updated Elite Pro monthly prize breakdown" in r5.chunks[0].content


def test_storage_separation_and_existing_kb_immutability(tmp_path):
    # 24. Confirm live web cache uses isolated DB and does NOT modify ChromaDB, metadata.db, or KB JSON
    kb_json_before = hashlib.sha256(Path(_cfg.KB_SOURCE_PATH).read_bytes()).hexdigest()
    chroma_client = chromadb.PersistentClient(path=str(_cfg.CHROMA_PERSIST_DIR))
    kb_count_before = chroma_client.get_collection(_cfg.KB_COLLECTION_NAME).count()
    rag_count_before = chroma_client.get_collection(_cfg.CHROMA_COLLECTION_NAME).count()

    meta_tables_before = []
    if Path(_cfg.METADATA_DB_PATH).is_file():
        with sqlite3.connect(str(_cfg.METADATA_DB_PATH)) as con:
            meta_tables_before = sorted(
                r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            )

    cache = WebCacheManager(db_path=tmp_path / "isolated_web_cache.db")
    retriever = LiveWebsiteRetriever(
        enabled=True,
        cache=cache,
        fetcher=AllowlistedWebFetcher(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    headers={"Content-Type": "text/html"},
                    text=_sample_html("Live public announcement verified without mutating curated KB."),
                )
            ),
            dns_resolver=_fake_dns("93.184.216.34"),
        ),
    )
    res = retriever.retrieve_url("https://uptoskills.com/leagues/pro-rewards")
    assert res.success is True
    assert cache.count() == 1

    # Verify Chroma collections, metadata.db tables, and uptoskills_collection.json stayed untouched
    assert hashlib.sha256(Path(_cfg.KB_SOURCE_PATH).read_bytes()).hexdigest() == kb_json_before
    assert chroma_client.get_collection(_cfg.KB_COLLECTION_NAME).count() == kb_count_before
    assert chroma_client.get_collection(_cfg.CHROMA_COLLECTION_NAME).count() == rag_count_before
    if Path(_cfg.METADATA_DB_PATH).is_file():
        with sqlite3.connect(str(_cfg.METADATA_DB_PATH)) as con:
            meta_tables_after = sorted(
                r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            )
        assert meta_tables_after == meta_tables_before
        assert "web_cache_entries" not in meta_tables_after
