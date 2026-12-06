"""
Shared ChromaDB PersistentClient initializer for Phase 8 retrievers.
Handles Chroma's process-wide SharedSystemClient settings matching cleanly
so Phase 4/5 (allow_reset=True) and Phase 6 (default Settings) clients coexist
in the same Python process without settings-mismatch errors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Type

import chromadb
from chromadb.config import Settings


def get_persistent_chroma_client(
    persist_dir: Path,
    error_cls: Type[Exception] = RuntimeError,
) -> Any:
    """Opens or reuses a ChromaDB PersistentClient for `persist_dir`."""
    last_exc: Optional[Exception] = None
    for candidate_settings in (
        Settings(anonymized_telemetry=False, allow_reset=True),
        Settings(anonymized_telemetry=False, allow_reset=False),
        Settings(),
    ):
        try:
            return chromadb.PersistentClient(
                path=str(persist_dir),
                settings=candidate_settings,
            )
        except ValueError as exc:
            last_exc = exc
            continue
    raise error_cls(
        f"Could not initialize ChromaDB client at '{persist_dir}': {last_exc}"
    ) from last_exc
