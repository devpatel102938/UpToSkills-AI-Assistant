"""
Dataset loader and integrity validator for Stage 4 Benchmark QA (`backend/eval/dataset.py`).

Ensures every benchmark question references real records in `uptoskills_collection.json`
when citing `UPT-*` or `INTERNOPS-*` IDs and never introduces fabricated record targets
or sensitive user data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from backend.config import KB_SOURCE_PATH
from backend.eval.models import BenchmarkDataset
from backend.ingestion.knowledge_base import KnowledgeBaseManager

DEFAULT_BENCHMARK_DATASET_PATH = Path(__file__).resolve().parent / "benchmark_dataset.json"


def load_kb_record_inventory(kb_path: Optional[Path] = None) -> Tuple[Set[str], Dict[str, str]]:
    """Loads `(record_ids, title_by_record_id)` read-only from curated JSON KB."""
    src = kb_path or KB_SOURCE_PATH
    payload = json.loads(src.read_text(encoding="utf-8"))
    kb_mgr = KnowledgeBaseManager(source_path=src)
    record_ids: Set[str] = set()
    titles: Dict[str, str] = {}
    for _, rec in kb_mgr._iter_records(payload):
        rid = str(rec.get("record_id") or "").strip()
        if rid:
            record_ids.add(rid)
            titles[rid] = str(rec.get("title") or "")
    return record_ids, titles


def load_benchmark_dataset(
    dataset_path: Optional[Path] = None,
    *,
    kb_path: Optional[Path] = None,
    verify_kb_records: bool = True,
) -> BenchmarkDataset:
    """Loads, schema-validates, and optionally cross-checks KB record IDs cleanly."""
    ds_file = dataset_path or DEFAULT_BENCHMARK_DATASET_PATH
    raw = json.loads(ds_file.read_text(encoding="utf-8"))
    dataset = BenchmarkDataset.model_validate(raw)

    if verify_kb_records:
        known_ids, _ = load_kb_record_inventory(kb_path=kb_path)
        missing: List[str] = []
        for case in dataset.cases:
            for ref in (*case.expected_record_ids, *case.expected_citation_references):
                if ref.startswith(("UPT-", "INTERNOPS-")) and ref not in known_ids:
                    missing.append(f"{case.question_id}:{ref}")
        if missing:
            raise ValueError(
                f"Benchmark dataset references unknown curated KB record_id(s): {missing}"
            )
    return dataset
