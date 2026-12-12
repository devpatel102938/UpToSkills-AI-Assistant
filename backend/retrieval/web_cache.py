"""
Dedicated SQLite Cache for Approved Official Live Website Content (`web_cache.db`).

Strict Isolation Guarantees:
- Uses an isolated SQLite database (`WEB_CACHE_DB_PATH`) separate from
  `metadata.db` (`MetadataManager`) so M1 and upload schemas are untouched.
- Never writes website content or vectors into ChromaDB (`uptoskills_kb_v0_4`
  or `uptoskills_rag`) or `uptoskills_collection.json`.
- Distinguishes fresh cache hits from expired/stale entries cleanly and preserves
  original fetch timestamps when falling back to stale data on upstream failures.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from backend import config as _cfg
from backend.retrieval.web_sources import TTLCategory, resolve_ttl_seconds


def _utc_now(now: Optional[datetime] = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _parse_iso_utc(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass(frozen=True)
class CachedWebEntry:
    """Persisted validated webpage snapshot in `web_cache.db`."""

    canonical_url: str
    hostname: str
    page_title: str
    extracted_text: str
    chunks: List[Dict[str, Any]]
    content_sha256: str
    published_at: Optional[str]
    etag: Optional[str]
    last_modified: Optional[str]
    fetched_at: str
    expires_at: str
    http_status: int
    validation_status: str
    ttl_category: TTLCategory = "static"
    source_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CacheLookupResult:
    """Outcome of a URL cache lookup distinguishing fresh vs expired/stale state."""

    entry: CachedWebEntry
    is_expired: bool


class WebCacheManager:
    """Thread-safe WAL SQLite (legacy) or PostgreSQL store for extracted public website chunks."""

    def __new__(
        cls,
        db_path: Optional[Union[str, Path]] = None,
        *,
        storage_backend: Optional[str] = None,
        pg_db: Optional[Any] = None,
    ):
        from backend.storage.factory import resolve_storage_backend

        backend = resolve_storage_backend(
            storage_backend,
            has_legacy_override=(db_path is not None),
            has_pg_override=(pg_db is not None),
        )
        if backend == "postgres_pgvector":
            from backend.storage.postgres_metadata import PostgresWebCacheManager

            return PostgresWebCacheManager(db=pg_db)
        return super().__new__(cls)

    def __init__(
        self,
        db_path: Optional[Union[str, Path]] = None,
        *,
        storage_backend: Optional[str] = None,
        pg_db: Optional[Any] = None,
    ) -> None:
        self.db_path = Path(db_path or _cfg.WEB_CACHE_DB_PATH).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
        except Exception:
            pass
        return conn

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS web_cache_entries (
                    canonical_url TEXT PRIMARY KEY,
                    hostname TEXT NOT NULL,
                    page_title TEXT NOT NULL DEFAULT '',
                    extracted_text TEXT NOT NULL DEFAULT '',
                    chunks_json TEXT NOT NULL DEFAULT '[]',
                    content_sha256 TEXT NOT NULL DEFAULT '',
                    published_at TEXT,
                    etag TEXT,
                    last_modified TEXT,
                    fetched_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    http_status INTEGER NOT NULL,
                    validation_status TEXT NOT NULL,
                    ttl_category TEXT NOT NULL DEFAULT 'static',
                    source_metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_web_cache_host ON web_cache_entries(hostname);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_web_cache_expires ON web_cache_entries(expires_at);"
            )
            conn.commit()

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> CachedWebEntry:
        try:
            chunks = json.loads(row["chunks_json"] or "[]")
            if not isinstance(chunks, list):
                chunks = []
        except ValueError:
            chunks = []
        try:
            meta = json.loads(row["source_metadata_json"] or "{}")
            if not isinstance(meta, dict):
                meta = {}
        except ValueError:
            meta = {}
        raw_cat = str(row["ttl_category"] or "static")
        ttl_cat: TTLCategory = raw_cat if raw_cat in ("static", "events", "latest") else "static"
        return CachedWebEntry(
            canonical_url=str(row["canonical_url"]),
            hostname=str(row["hostname"]),
            page_title=str(row["page_title"] or ""),
            extracted_text=str(row["extracted_text"] or ""),
            chunks=chunks,
            content_sha256=str(row["content_sha256"] or ""),
            published_at=row["published_at"],
            etag=row["etag"],
            last_modified=row["last_modified"],
            fetched_at=str(row["fetched_at"]),
            expires_at=str(row["expires_at"]),
            http_status=int(row["http_status"]),
            validation_status=str(row["validation_status"]),
            ttl_category=ttl_cat,
            source_metadata=meta,
        )

    def get(
        self,
        canonical_url: str,
        *,
        now: Optional[datetime] = None,
        ttl_override_seconds: Optional[int] = None,
    ) -> Optional[CacheLookupResult]:
        """
        Fetches a previously stored cache entry and determines whether it is still fresh.
        Returns None when no valid cached record exists.
        """
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM web_cache_entries WHERE canonical_url = ? LIMIT 1;",
                (canonical_url,),
            ).fetchone()
        if row is None:
            return None

        entry = self._row_to_entry(row)
        if entry.validation_status != "valid" or not entry.chunks:
            return None

        ref_now = _utc_now(now)
        fetched_dt = _parse_iso_utc(entry.fetched_at)
        expires_dt = _parse_iso_utc(entry.expires_at)
        if ttl_override_seconds is not None:
            override_exp = fetched_dt + timedelta(seconds=max(1, int(ttl_override_seconds)))
            effective_exp = min(expires_dt, override_exp)
        else:
            effective_exp = expires_dt

        return CacheLookupResult(
            entry=entry,
            is_expired=(ref_now >= effective_exp),
        )

    def put_validated(
        self,
        *,
        canonical_url: str,
        hostname: str,
        page_title: str,
        extracted_text: str,
        chunks: List[Dict[str, Any]],
        content_sha256: str,
        published_at: Optional[str] = None,
        etag: Optional[str] = None,
        last_modified: Optional[str] = None,
        http_status: int = 200,
        ttl_category: TTLCategory = "static",
        ttl_seconds: Optional[int] = None,
        now: Optional[datetime] = None,
        source_metadata: Optional[Dict[str, Any]] = None,
    ) -> CachedWebEntry:
        """Persists a validated webpage snapshot with strict fresh TTL bounds."""
        ref_now = _utc_now(now)
        effective_ttl = (
            max(1, int(ttl_seconds))
            if ttl_seconds is not None
            else resolve_ttl_seconds(ttl_category)
        )
        fetched_iso = ref_now.isoformat()
        expires_iso = (ref_now + timedelta(seconds=effective_ttl)).isoformat()
        chunks_str = json.dumps(chunks, ensure_ascii=False)
        meta_str = json.dumps(source_metadata or {}, ensure_ascii=False)

        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO web_cache_entries (
                    canonical_url, hostname, page_title, extracted_text, chunks_json,
                    content_sha256, published_at, etag, last_modified, fetched_at,
                    expires_at, http_status, validation_status, ttl_category, source_metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'valid', ?, ?)
                ON CONFLICT(canonical_url) DO UPDATE SET
                    hostname = excluded.hostname,
                    page_title = excluded.page_title,
                    extracted_text = excluded.extracted_text,
                    chunks_json = excluded.chunks_json,
                    content_sha256 = excluded.content_sha256,
                    published_at = excluded.published_at,
                    etag = excluded.etag,
                    last_modified = excluded.last_modified,
                    fetched_at = excluded.fetched_at,
                    expires_at = excluded.expires_at,
                    http_status = excluded.http_status,
                    validation_status = 'valid',
                    ttl_category = excluded.ttl_category,
                    source_metadata_json = excluded.source_metadata_json;
                """,
                (
                    canonical_url,
                    hostname,
                    page_title,
                    extracted_text,
                    chunks_str,
                    content_sha256,
                    published_at,
                    etag,
                    last_modified,
                    fetched_iso,
                    expires_iso,
                    int(http_status),
                    ttl_category,
                    meta_str,
                ),
            )
            conn.commit()

        return CachedWebEntry(
            canonical_url=canonical_url,
            hostname=hostname,
            page_title=page_title,
            extracted_text=extracted_text,
            chunks=chunks,
            content_sha256=content_sha256,
            published_at=published_at,
            etag=etag,
            last_modified=last_modified,
            fetched_at=fetched_iso,
            expires_at=expires_iso,
            http_status=int(http_status),
            validation_status="valid",
            ttl_category=ttl_category,
            source_metadata=dict(source_metadata or {}),
        )

    def refresh_from_not_modified(
        self,
        canonical_url: str,
        *,
        ttl_category: Optional[TTLCategory] = None,
        ttl_seconds: Optional[int] = None,
        etag: Optional[str] = None,
        last_modified: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Optional[CachedWebEntry]:
        """
        Extends expiration window after an HTTP 304 Not Modified conditional response
        without discarding valid extracted chunks or headers.
        """
        existing = self.get(canonical_url, now=now)
        if existing is None:
            return None
        entry = existing.entry
        ref_now = _utc_now(now)
        cat = ttl_category or entry.ttl_category
        eff_ttl = (
            max(1, int(ttl_seconds))
            if ttl_seconds is not None
            else resolve_ttl_seconds(cat)
        )
        new_fetched = ref_now.isoformat()
        new_expires = (ref_now + timedelta(seconds=eff_ttl)).isoformat()
        new_etag = etag if etag else entry.etag
        new_lm = last_modified if last_modified else entry.last_modified

        with self._get_connection() as conn:
            conn.execute(
                """
                UPDATE web_cache_entries
                SET fetched_at = ?, expires_at = ?, etag = ?, last_modified = ?, http_status = 200
                WHERE canonical_url = ?;
                """,
                (new_fetched, new_expires, new_etag, new_lm, canonical_url),
            )
            conn.commit()

        return CachedWebEntry(
            canonical_url=entry.canonical_url,
            hostname=entry.hostname,
            page_title=entry.page_title,
            extracted_text=entry.extracted_text,
            chunks=entry.chunks,
            content_sha256=entry.content_sha256,
            published_at=entry.published_at,
            etag=new_etag,
            last_modified=new_lm,
            fetched_at=new_fetched,
            expires_at=new_expires,
            http_status=200,
            validation_status=entry.validation_status,
            ttl_category=cat,
            source_metadata=entry.source_metadata,
        )

    def delete(self, canonical_url: str) -> int:
        with self._get_connection() as conn:
            cur = conn.execute(
                "DELETE FROM web_cache_entries WHERE canonical_url = ?;",
                (canonical_url,),
            )
            conn.commit()
            return int(cur.rowcount or 0)

    def count(self) -> int:
        with self._get_connection() as conn:
            row = conn.execute("SELECT COUNT(*) FROM web_cache_entries;").fetchone()
            return int(row[0]) if row else 0
