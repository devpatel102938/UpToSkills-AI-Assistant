"""
Phase 6 acceptance tests: Knowledge Base Preparation & Indexing.

Each test is named after the acceptance criterion it proves (ac1 ... ac9).

  AC1  All 68 canonical records are accounted for.
  AC2  No prohibited personal or private information enters the shared KB.
  AC3  Student Application and InternOps queries retrieve the correct product.
  AC4  A question about a documented feature retrieves the expected record.
  AC5  An unverified feature does not produce invented information.
  AC6  Duplicate records do not create duplicate knowledge entries.
  AC7  ChromaDB retrieval works using the existing embedding model.
  AC8  Data persists after restarting the application.
  AC9  The query-processing team can access the retrieval interface.

The tests use the real uptoskills_collection.json and a real ChromaDB, with a
small deterministic embedder so they run in seconds and need no model download.
`test_ac7_real_minilm_*` uses the real all-MiniLM-L6-v2 model when
sentence-transformers is installed.

Where is the collection?  Set UPTOSKILLS_COLLECTION_JSON, or place the folder at
<project>/data/UpToSkills_Data_Collection/ (or <project>/UpToSkills_Data_Collection/).

Run:  pytest tests/test_knowledge_base.py -v -rs
"""

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

from backend.ingestion import knowledge_base as kbmod
from backend.ingestion.knowledge_base import (
    EMBEDDING_MODEL_NAME,
    KnowledgeBaseManager,
    find_privacy_violations,
    get_retriever,
    retrieve_knowledge,
)

# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

EXPECTED_TOTAL = 68
EXPECTED_STUDENT = 51
EXPECTED_INTERNOPS = 17


def _find_source() -> Path:
    here = Path(__file__).resolve()
    candidates = []
    if os.getenv("UPTOSKILLS_COLLECTION_JSON"):
        candidates.append(Path(os.environ["UPTOSKILLS_COLLECTION_JSON"]))
    candidates.append(kbmod.KB_SOURCE_PATH)
    for base in (here.parents[1], here.parents[2], Path.cwd()):
        candidates.append(base / "UpToSkills_Data_Collection" / "uptoskills_collection.json")
        candidates.append(base / "data" / "UpToSkills_Data_Collection" / "uptoskills_collection.json")
    for c in candidates:
        if c.is_file():
            return c
    raise RuntimeError(
        "uptoskills_collection.json not found. Set UPTOSKILLS_COLLECTION_JSON or place the "
        "collection folder under data/. Looked in:\n  " + "\n  ".join(str(c) for c in candidates)
    )


def hash_embed(texts):
    """Deterministic bag-of-words embedding: no model download, similar words -> similar vectors."""
    out = []
    for text in texts:
        vec = [0.0] * 4096  # wide enough that unrelated words rarely collide
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if len(word) > 2:
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % 4096] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        out.append([v / norm for v in vec])
    return out


def make_manager(tmp_path, source=None, name="kb", min_similarity=0.10, strong_similarity=0.30, **kw):
    return KnowledgeBaseManager(
        source_path=source or _find_source(),
        persist_dir=tmp_path / name,
        collection_name=f"test_{name}",
        embed_function=hash_embed,
        min_similarity=min_similarity,
        strong_similarity=strong_similarity,
        **kw,
    )


def rec(record_id, title="A test feature", observations=None, unknowns=None, status="ui_documented", **extra):
    r = {
        "record_id": record_id,
        "title": title,
        "source": {"type": "test", "url": f"https://example.test/{record_id.lower()}", "inspected_on": "2026-11-29"},
        "status": status,
        "observations": observations or {"labels": ["Alpha panel", "Beta panel", "Gamma panel"]},
        "unknowns": unknowns or ["Behaviour of the Alpha panel was not tested."],
    }
    r.update(extra)
    return r


def make_source(tmp_path, student, internops, declared=None, filename="collection.json"):
    """Writes a small synthetic collection file and returns its path."""
    data = {
        "collection_name": "test",
        "version": "test",
        "collection_summary": declared
        or {
            "student_application_records": len(student),
            "internops_records": len(internops),
            "total_records": len(student) + len(internops),
        },
        "products": [
            {"product_id": "UPT-STUDENT-APP", "product_name": "Student", "records": student},
            {"product_id": "INTERNOPS-PORTAL", "product_name": "InternOps", "records": internops},
        ],
    }
    path = tmp_path / filename
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def all_chunks(kb):
    got = kb._get_collection().get(include=["documents", "metadatas"])
    return got["ids"], got["documents"], got["metadatas"]


def source_records():
    data = json.loads(_find_source().read_text(encoding="utf-8"))
    return [(p["product_id"], r) for p in data["products"] for r in p["records"]]


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """One full build of the real collection, shared by the read-only tests."""
    base = tmp_path_factory.mktemp("kb_built")
    kb = make_manager(base)
    report = kb.build_knowledge_base()
    return kb, report


@pytest.fixture
def kb(built):
    return built[0]


# ======================================================================
# AC1 - All 68 canonical records are accounted for
# ======================================================================


def test_ac1_all_68_records_accounted_for(built):
    kb, report = built

    assert report.errors == []
    assert report.success is True
    assert report.records_expected == EXPECTED_TOTAL
    assert report.records_found == EXPECTED_TOTAL
    assert report.records_by_product == {"student_app": EXPECTED_STUDENT, "internops": EXPECTED_INTERNOPS}
    assert report.records_indexed == EXPECTED_TOTAL
    assert report.records_excluded == []
    assert report.duplicate_records == []
    assert report.all_records_accounted is True

    # ChromaDB itself holds every record id from the source file, nothing more
    _, _, metas = all_chunks(kb)
    stored = {m["record_id"] for m in metas}
    expected = {r["record_id"] for _, r in source_records()}
    assert stored == expected
    assert len(stored) == EXPECTED_TOTAL


def test_ac1_every_record_has_overview_and_verification_chunk(kb):
    _, _, metas = all_chunks(kb)
    kinds = {}
    for m in metas:
        kinds.setdefault(m["record_id"], set()).add(m["section_type"])
    for rid, found in kinds.items():
        assert {"overview", "verification"} <= found, f"{rid} is missing {{'overview','verification'}} - has {found}"


def test_ac1_source_that_miscounts_its_records_fails_loudly(tmp_path):
    src = make_source(
        tmp_path, [rec("S-001")], [rec("I-001")],
        declared={"student_application_records": 1, "internops_records": 1, "total_records": 3},
    )
    report = make_manager(tmp_path, source=src).build_knowledge_base()

    assert report.success is False
    assert any("declares 3 records" in e for e in report.errors)


def test_ac1_missing_source_file_reports_error(tmp_path):
    report = make_manager(tmp_path, source=tmp_path / "nope.json").build_knowledge_base()

    assert report.success is False
    assert report.errors and "source collection" in report.errors[0].lower()


def test_ac1_chunks_fit_the_embedding_window(kb):
    ids, docs, metas = all_chunks(kb)
    assert max(len(d) for d in docs) <= kb.max_chunk_chars + 40
    assert all(m["estimated_tokens"] <= kbmod.KB_MAX_CHUNK_TOKENS for m in metas)
    assert len(ids) == len(set(ids))


# ======================================================================
# AC2 - No prohibited personal or private information
# ======================================================================


def test_ac2_no_prohibited_information_in_stored_chunks(kb):
    ids, docs, metas = all_chunks(kb)

    for cid, doc, meta in zip(ids, docs, metas):
        assert find_privacy_violations(doc) == [], f"{cid} text: {find_privacy_violations(doc)}"
        assert find_privacy_violations(" ".join(str(v) for v in meta.values())) == [], f"{cid} metadata"

    blob = "\n".join(docs)
    for forbidden in ("9319772294", "+91", "@", ".png", ".jpg", ".mp4", "image(2026"):
        assert forbidden not in blob, f"'{forbidden}' leaked into the knowledge base"


def test_ac2_dynamic_snapshot_values_are_not_stored(kb):
    blob = "\n".join(all_chunks(kb)[1])
    for dynamic_value in (
        "Digital Marketing Trainee",   # live internship listing titles
        "Corporate Legal Intern",
        "PODAR Internship cum Job Fest",  # one job-fair card captured on inspection day
        "350K",                        # marketing statistics
        "Showing 9 of 35 positions",   # open-positions counter
    ):
        assert dynamic_value not in blob, f"dynamic value '{dynamic_value}' stored as a stable fact"


def test_ac2_private_fields_and_stray_pii_are_removed_at_build_time(tmp_path):
    dirty = rec(
        "S-001",
        observations={
            "footer": {
                "displayed_contact_phone": "+91-9876543210",       # excluded key
                "displayed_contact_email": "someone@example.com",  # excluded key
                "label": "Contact Info",
            },
            "free_text": "Write to jane.doe@example.com or call 9876543210 for help.",  # stray PII
        },
        notes=["Screenshot image(20261128-123036).png was supplied."],
        privacy_boundary=["Exclude names and emails."],
    )
    dirty["source"]["references"] = ["image(20261128-123036).png"]
    src = make_source(tmp_path, [dirty], [rec("I-001")])
    kb = make_manager(tmp_path, source=src)

    report = kb.build_knowledge_base()

    blob = "\n".join(all_chunks(kb)[1])
    assert report.success is True
    assert report.fields_excluded_for_privacy >= 3
    assert report.privacy_redactions >= 2
    for leaked in ("9876543210", "example.com", "jane.doe", ".png", "image(2026"):
        assert leaked not in blob
    assert "Contact Info" in blob  # harmless labels survive


def test_ac2_privacy_gate_rejects_a_chunk_that_slips_through(tmp_path):
    kb = make_manager(tmp_path, source=make_source(tmp_path, [rec("S-001")], [rec("I-001")]))
    chunk = {
        "chunk_id": "X::observations::0",
        "text": "[Header] x\nContact the coordinator at private.person@example.org for details of the programme.",
        "metadata": {"estimated_tokens": 30, "record_id": "X"},
    }

    problems = kb._gate_chunk(chunk, set(), {})

    assert any(p.startswith("privacy") and "email" in p for p in problems)


# ======================================================================
# AC3 - Student Application vs InternOps
# ======================================================================


def test_ac3_every_chunk_carries_the_product_of_its_source_record(kb):
    expected = {r["record_id"]: kbmod.PRODUCT_KEYS[pid] for pid, r in source_records()}
    _, _, metas = all_chunks(kb)

    for m in metas:
        assert m["product_key"] == expected[m["record_id"]]
        assert m["record_id"].startswith("INTERNOPS-") == (m["product_key"] == "internops")


@pytest.mark.parametrize(
    "query, product",
    [
        ("task workspace daily activity task history", "internops"),
        ("meetings search status filter table", "internops"),
        ("certificates empty state", "internops"),
        ("notifications", "internops"),
        ("notifications", "student_app"),
        ("my internships filters company location", "student_app"),
        ("ai interview credits", "student_app"),
        ("sidebar navigation", "student_app"),
    ],
)
def test_ac3_product_filter_returns_only_that_product(kb, query, product):
    result = kb.retrieve(query, top_k=8, product=product)

    assert result["status"] == "ok"
    assert result["product_filter"] == product
    assert result["results"], "expected at least one hit"
    assert {h["product_key"] for h in result["results"]} == {product}


@pytest.mark.parametrize(
    "query, product",
    [
        ("In InternOps, what is on the task workspace?", "internops"),
        ("InternOps portal meetings page filters", "internops"),
        ("InternOps certificates page", "internops"),
        ("In the student application, how do I see my internships?", "student_app"),
        ("student dashboard sidebar navigation", "student_app"),
    ],
)
def test_ac3_product_named_in_the_query_is_detected_and_respected(kb, query, product):
    result = kb.retrieve(query, top_k=6)

    assert result["detected_product"] == product
    assert {h["product_key"] for h in result["results"]} == {product}
    assert result["ambiguous_products"] is False


def test_ac3_ambiguous_query_is_flagged_and_products_stay_labelled(kb):
    result = kb.retrieve("notifications panel unread read filter", top_k=10)   # exists in BOTH products

    assert result["detected_product"] is None
    products = {r["product_key"] for r in result["records"]}
    assert products == {"student_app", "internops"}
    assert result["ambiguous_products"] is True
    assert "both" in result["grounding_notice"].lower()
    assert all(h["product_name"] in kbmod.PRODUCT_LABELS.values() for h in result["results"])


def test_ac3_unknown_product_is_rejected(kb):
    result = kb.retrieve("anything", product="not_a_product")

    assert result["status"] == "error"
    assert result["results"] == []


# ======================================================================
# AC4 - A documented feature retrieves the expected record
# ======================================================================


@pytest.mark.parametrize(
    "query, expected_record",
    [
        ("Create New Request form fields priority subject attachments", "INTERNOPS-REQUEST-CREATION-001"),
        ("InternOps meetings page search status date filter table columns", "INTERNOPS-MEETINGS-001"),
        ("InternOps my certificates empty state", "INTERNOPS-CERTIFICATES-001"),
        ("InternOps ratings weekly scorecard detailed reviews", "INTERNOPS-RATINGS-001"),
        ("InternOps notice board categories search", "INTERNOPS-NOTICE-BOARD-001"),
        ("AI Interview proctoring face gaze fullscreen tab screen share trust score", "UPT-AI-INTERVIEW-001"),
        ("global search overlay content type filters", "UPT-SEARCH-001"),
        ("Jobflow interns tab experience date posted on-site remote hybrid filters", "UPT-JOBFLOW-001"),
        ("hackathons event detail tabs About Challenges Prizes FAQs Certificate", "UPT-COMPETE-003"),
        ("FAQ categories Getting Started For Students Freshers Faculty", "UPT-SUPPORT-FAQ-001"),
        ("subscription plans Rookie Pro comparison", "UPT-DISCOVER-004"),
        ("job fairs search filters upcoming success stories", "UPT-JOB-FAIRS-001"),
    ],
)
def test_ac4_documented_feature_retrieves_expected_record(kb, query, expected_record):
    result = kb.retrieve(query, top_k=5)

    assert result["status"] == "ok" and result["answerable"] is True
    top_records = [r["record_id"] for r in result["records"][:3]]
    assert expected_record in top_records, f"{expected_record} not in top records {top_records}"


def test_ac4_public_site_to_internops_entry_question_finds_the_portal_record(kb):
    result = kb.retrieve("How do I get to InternOps from the public internship landing page?", top_k=5)

    assert "INTERNOPS-PORTAL-001" in [r["record_id"] for r in result["records"][:3]]


def test_ac4_hits_carry_source_and_section_for_citation(kb):
    hit = kb.retrieve("InternOps meetings page", top_k=3, product="internops")["results"][0]

    assert hit["record_id"].startswith("INTERNOPS-")
    assert hit["source_url"] and hit["source_url"].startswith("https://")
    assert hit["section"] and hit["text"].startswith("[InternOps Portal |")


# ======================================================================
# AC5 - Unverified features never produce invented information
# ======================================================================


@pytest.mark.parametrize(
    "query, record_id",
    [
        ("What is on the InternOps My Attendance page?", "INTERNOPS-ATTENDANCE-001"),
        ("InternOps Communities page body", "INTERNOPS-SOCIAL-COMMUNITIES-001"),
        ("student dashboard academics page", "UPT-STUDENT-ACADEMICS-001"),
        ("student dashboard certificates page", "UPT-STUDENT-CERTIFICATES-001"),
    ],
)
def test_ac5_route_only_feature_is_marked_unverified(kb, query, record_id):
    result = kb.retrieve(query, top_k=6)

    record = next(r for r in result["records"] if r["record_id"] == record_id)
    assert record["route_only"] is True
    assert record["verification_level"] == "route_only"
    assert record["limitations"], "unverified feature must list what is not verified"
    assert record_id in result["grounding_notice"]
    assert "not documented" in result["grounding_notice"].lower()


def test_ac5_route_only_records_contain_no_page_content(kb):
    chunks = kb.get_record("INTERNOPS-ATTENDANCE-001")
    text = "\n".join(c["text"] for c in chunks)

    assert "Do not describe page content" in text
    assert "Page content is not documented" in text
    # the only attendance detail allowed is the generic dashboard status labels
    assert not re.search(r"\d+\s*%|\bpresent:\s*\d", text, re.I)


def test_ac5_undocumented_menu_surfaces_its_limit_instead_of_content(kb):
    result = kb.retrieve("What does the People menu in InternOps contain?", top_k=8)

    joined = "\n".join(h["text"] for h in result["results"])
    assert "People submenu" in joined, "the documented gap about the People menu should be retrievable"


@pytest.mark.parametrize(
    "query",
    ["recipe for chocolate cake", "weather forecast for Paris tomorrow", "who won the cricket world cup final"],
)
def test_ac5_out_of_scope_question_returns_no_match(kb, query):
    result = kb.retrieve(query)

    assert result["status"] == "no_match"
    assert result["answerable"] is False
    assert result["results"] == []
    assert "do not answer from memory" in result["grounding_notice"].lower()


def test_ac5_every_record_states_what_is_not_verified(kb):
    for rid in ("UPT-COMPETE-007", "INTERNOPS-TASKS-001", "UPT-AI-INTERVIEW-002"):
        verification = [c for c in kb.get_record(rid) if c["metadata"]["section_type"] == "verification"]
        assert verification, rid
        assert "Not verified" in verification[0]["text"] or "No additional unknowns" in verification[0]["text"]


# ======================================================================
# AC6 - Duplicates do not create duplicate knowledge
# ======================================================================


def test_ac6_rebuild_twice_gives_identical_collection(tmp_path):
    kb = make_manager(tmp_path)

    first = kb.build_knowledge_base(rebuild=True)
    ids_first = set(all_chunks(kb)[0])
    second = kb.build_knowledge_base(rebuild=True)

    assert first.collection_count == second.collection_count == len(ids_first)
    assert set(all_chunks(kb)[0]) == ids_first


def test_ac6_upsert_without_rebuild_does_not_duplicate(tmp_path):
    kb = make_manager(tmp_path)
    kb.build_knowledge_base(rebuild=True)
    before = kb.get_collection_count()

    again = kb.build_knowledge_base(rebuild=False)

    assert again.success is True
    assert again.collection_count == before


def test_ac6_no_duplicate_ids_or_texts_in_the_real_collection(kb):
    ids, docs, _ = all_chunks(kb)
    bodies = [d.split("\n", 1)[1] for d in docs if len(d.split("\n", 1)[-1]) >= 80]

    assert len(ids) == len(set(ids))
    assert len(bodies) == len(set(" ".join(b.lower().split()) for b in bodies))


def test_ac6_duplicate_record_id_is_skipped_and_reported(tmp_path):
    src = make_source(
        tmp_path,
        [rec("S-001"), rec("s-001", title="Same record, different case")],
        [rec("I-001")],
    )
    kb = make_manager(tmp_path, source=src)

    report = kb.build_knowledge_base()

    assert report.records_found == 3
    assert report.records_indexed == 2
    assert [d["record_id"] for d in report.duplicate_records] == ["s-001"]
    assert report.all_records_accounted is True
    assert {m["record_id"] for m in all_chunks(kb)[2]} == {"S-001", "I-001"}


def test_ac6_identical_content_under_two_ids_is_stored_once(tmp_path):
    shared = {"panel": "The shared panel lists Alpha, Beta and Gamma controls and nothing else is documented here."}
    src = make_source(
        tmp_path,
        [rec("S-001", title="Same", observations=shared)],
        [rec("I-001", title="Same", observations=shared)],
    )
    kb = make_manager(tmp_path, source=src)

    report = kb.build_knowledge_base()

    assert report.chunks_duplicate >= 1
    assert any("duplicate text" in r for item in report.rejected_chunks for r in item["reasons"])
    panel_chunks = [d for d in all_chunks(kb)[1] if "shared panel lists Alpha" in d]
    assert len(panel_chunks) == 1


def test_ac6_upsert_removes_chunks_of_records_deleted_from_source(tmp_path):
    src = make_source(tmp_path, [rec("S-001"), rec("S-002")], [rec("I-001")])
    kb = make_manager(tmp_path, source=src)
    kb.build_knowledge_base()
    assert {m["record_id"] for m in all_chunks(kb)[2]} == {"S-001", "S-002", "I-001"}

    make_source(tmp_path, [rec("S-001")], [rec("I-001")])  # S-002 withdrawn
    kb.build_knowledge_base(rebuild=False)

    assert {m["record_id"] for m in all_chunks(kb)[2]} == {"S-001", "I-001"}


# ======================================================================
# AC7 - ChromaDB retrieval with the existing embedding model
# ======================================================================


def test_ac7_collection_is_cosine_and_records_the_embedding_model(kb):
    meta = kb._get_collection().metadata

    assert meta.get("hnsw:space", "cosine") == "cosine"  # newer Chroma may move this into its config
    assert meta["embedding_model"] == EMBEDDING_MODEL_NAME
    assert all(m["embedding_model"] == EMBEDDING_MODEL_NAME for m in all_chunks(kb)[2][:25])


def test_ac7_default_embedder_uses_the_phase4_model_and_settings(tmp_path):
    calls = {}

    class FakeModel:
        def __init__(self, name, device=None):
            calls["name"], calls["device"] = name, device

        def encode(self, texts, batch_size, normalize_embeddings, show_progress_bar):
            calls["batch_size"], calls["normalize"] = batch_size, normalize_embeddings
            return types.SimpleNamespace(tolist=lambda: [[0.1, 0.2, 0.3] for _ in texts])

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = FakeModel
    previous = sys.modules.get("sentence_transformers")
    sys.modules["sentence_transformers"] = fake_module
    try:
        kb = KnowledgeBaseManager(persist_dir=tmp_path / "x", collection_name="x")  # no embed_function
        vectors = kb._embed(["hello"])
    finally:
        if previous is None:
            del sys.modules["sentence_transformers"]
        else:
            sys.modules["sentence_transformers"] = previous

    assert vectors == [[0.1, 0.2, 0.3]]
    assert calls["name"] == EMBEDDING_MODEL_NAME
    assert calls["device"] == kbmod.EMBEDDING_DEVICE
    assert calls["batch_size"] == kbmod.EMBEDDING_BATCH_SIZE
    assert calls["normalize"] == kbmod.EMBEDDING_NORMALIZE


def test_ac7_real_minilm_retrieval_end_to_end(tmp_path):
    pytest.importorskip("sentence_transformers")
    kb = KnowledgeBaseManager(
        source_path=_find_source(), persist_dir=tmp_path / "real", collection_name="test_real_minilm"
    )  # default embedder = the Phase 4 MiniLM model

    report = kb.build_knowledge_base()

    assert report.success is True and report.records_indexed == EXPECTED_TOTAL
    probe = kb._embed(["probe"])
    assert len(probe[0]) == 384  # all-MiniLM-L6-v2 dimension

    task = kb.retrieve("What can I do in the InternOps task workspace?", top_k=5)
    assert "INTERNOPS-TASKS-001" in [r["record_id"] for r in task["records"][:3]]
    assert {h["product_key"] for h in task["results"]} == {"internops"}

    interview = kb.retrieve("Does the AI interview check for tab switching or screen sharing?", top_k=5)
    assert "UPT-AI-INTERVIEW-001" in [r["record_id"] for r in interview["records"][:3]]

    # If this fails, run `python -m backend.ingestion.knowledge_base calibrate`
    # and set KB_MIN_SIMILARITY between the out-of-scope and in-scope scores.
    assert kb.retrieve("recipe for chocolate cake")["status"] == "no_match"


# ======================================================================
# AC8 - Data persists after restart
# ======================================================================


def test_ac8_new_manager_reads_the_persisted_knowledge_base(tmp_path):
    first = make_manager(tmp_path)
    report = first.build_knowledge_base()
    del first

    restarted = make_manager(tmp_path, source=tmp_path / "source_not_needed.json")  # no build, no source
    status = restarted.status()
    result = restarted.retrieve("InternOps task workspace", top_k=3, product="internops")

    assert restarted.is_ready() is True
    assert status["ready"] is True
    assert status["chunk_count"] == report.collection_count
    assert status["records_indexed"] == EXPECTED_TOTAL
    assert result["status"] == "ok" and result["results"]
    assert restarted.manifest_path.is_file()


def test_ac8_data_survives_a_separate_python_process(tmp_path):
    kb = make_manager(tmp_path)
    report = kb.build_knowledge_base()
    script = (
        "import sys; from backend.ingestion.knowledge_base import KnowledgeBaseManager\n"
        f"m = KnowledgeBaseManager(persist_dir={str(tmp_path / 'kb')!r}, collection_name='test_kb')\n"
        "rows = m.get_record('INTERNOPS-ATTENDANCE-001')\n"
        "print(m.get_collection_count(), len(rows))\n"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))

    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=120)

    assert proc.returncode == 0, proc.stderr
    count, record_chunks = proc.stdout.split()
    assert int(count) == report.collection_count
    assert int(record_chunks) >= 3


def test_ac8_status_flags_a_changed_source_file(tmp_path):
    src = make_source(tmp_path, [rec("S-001")], [rec("I-001")])
    kb = make_manager(tmp_path, source=src)
    kb.build_knowledge_base()
    assert kb.status()["source_changed_since_build"] is False

    make_source(tmp_path, [rec("S-001"), rec("S-002")], [rec("I-001")])

    assert kb.status()["source_changed_since_build"] is True


# ======================================================================
# AC9 - Retrieval interface for the query-processing team
# ======================================================================

RESULT_KEYS = {
    "query", "status", "answerable", "product_filter", "detected_product", "ambiguous_products",
    "results", "records", "grounding_notice", "message",
}
HIT_KEYS = {
    "rank", "chunk_id", "record_id", "title", "product_key", "product_name", "section", "score",
    "similarity", "text", "source_url", "verification_level", "route_only", "limitations",
}


def test_ac9_retrieval_result_has_a_stable_schema(kb):
    result = kb.retrieve("InternOps notice board", top_k=3)

    assert RESULT_KEYS <= set(result)
    assert len(result["results"]) <= 3
    for hit in result["results"]:
        assert HIT_KEYS <= set(hit)
    assert [h["rank"] for h in result["results"]] == list(range(1, len(result["results"]) + 1))
    scores = [h["score"] for h in result["results"]]
    assert scores == sorted(scores, reverse=True)
    json.dumps(result)  # must be JSON-serialisable for the API layer


def test_ac9_module_level_entry_point_works_on_the_persisted_kb(built):
    kb, _ = built
    previous = kbmod._default_manager
    try:
        get_retriever(
            persist_dir=kb.persist_dir, collection_name=kb.collection_name,
            embed_function=hash_embed, min_similarity=0.10, strong_similarity=0.30,
        )

        result = retrieve_knowledge("InternOps meetings", top_k=2)

        assert result["status"] == "ok"
        assert result["results"][0]["product_key"] == "internops"
    finally:
        kbmod._default_manager = previous


def test_ac9_edge_cases_return_clear_statuses(tmp_path, kb):
    assert kb.retrieve("   ")["status"] == "empty_query"
    assert kb.retrieve("")["results"] == []

    empty = make_manager(tmp_path, name="never_built")
    result = empty.retrieve("InternOps tasks")
    assert empty.is_ready() is False
    assert result["status"] == "kb_empty"
    assert "do not answer from memory" in result["grounding_notice"].lower()


def test_ac9_format_context_gives_the_answer_step_rules_and_sources(kb):
    result = kb.retrieve("InternOps My Attendance page", top_k=4)

    context = KnowledgeBaseManager.format_context(result)

    assert context.startswith("GROUNDING RULES:")
    assert "INTERNOPS-ATTENDANCE-001" in context
    assert KnowledgeBaseManager.format_context(kb.retrieve("recipe for chocolate cake")).lower().startswith("the knowledge base has no documentation")


# ======================================================================
# PR Review Fixes - Privacy, Safe Rebuild, Readiness & Isolation
# ======================================================================


def test_ac2_excludes_and_redacts_personal_names_intern_codes_and_private_account_data(tmp_path):
    dirty = rec(
        "I-001",
        title="Profile for Karina Patel INT-2026-0042",
        observations={
            "student_name": "Rohan Verma",
            "intern_code": "INT-2026-0099",
            "account_number": "123456789012",
            "account_balance": "Rs. 4500",
            "auth_token": "secret-token-value-123",
            "greeting": "Hey Karina Patel! Welcome to InternOps. Also generic: Hey [display name]!",
            "profile_summary": (
                "Intern name: Priya Nair, Intern code: UPS-INT-088, IFSC: HDFC0001234, "
                "Account balance: ₹5,400, Profile completion: 85%, "
                "Authorization Bearer abcdef1234567890xyz, password: SuperSecret123, "
                "jwt eyJhbGciOiJIUzI1NiJ9.payloaddata1234.sigdata12345678."
            ),
            "ui_labels": ["First Name", "Last Name", "Intern code", "Display name"],
        },
    )
    dirty["source"]["evidence_file"] = "evidence/private.png"
    src = make_source(tmp_path, [rec("S-001")], [dirty])
    kb = make_manager(tmp_path, source=src)

    report = kb.build_knowledge_base()
    blob = "\n".join(all_chunks(kb)[1])

    assert report.success is True
    assert report.fields_excluded_for_privacy >= 5
    assert report.privacy_redactions >= 8
    for leaked in (
        "Karina Patel", "Rohan Verma", "Priya Nair",
        "INT-2026-0042", "INT-2026-0099", "UPS-INT-088",
        "123456789012", "HDFC0001234", "SuperSecret123",
        "eyJhbGciOi", "abcdef1234567890xyz", "5,400", "85%", "4500",
    ):
        assert leaked not in blob, f"Sensitive value '{leaked}' leaked into stored chunks"
    # Harmless generic labels and template placeholders remain intact
    assert "Hey [display name]!" in blob
    assert "First Name" in blob
    assert "Intern code" in blob


@pytest.mark.parametrize(
    "leaked_text, expected_kind",
    [
        ("Greeting shown as Hey Karina Patel! on dashboard", "personal name"),
        ("Assigned code INTERN-2026-0042 for attendance tracking", "intern code"),
        ("Bearer AbCdEf1234567890GhIjKl passed in request header", "bearer token"),
        ("password: MySecretPassword123 stored in form", "account credential"),
        ("IFSC code is HDFC0001234 for stipend payout", "IFSC code"),
    ],
)
def test_ac2_privacy_gate_rejects_names_codes_and_account_data(tmp_path, leaked_text, expected_kind):
    kb = make_manager(tmp_path, source=make_source(tmp_path, [rec("S-001")], [rec("I-001")]))
    chunk = {
        "chunk_id": "X::observations::0",
        "text": f"[Header] x\n{leaked_text}",
        "metadata": {"estimated_tokens": 30, "record_id": "X"},
    }

    problems = kb._gate_chunk(chunk, set(), {})

    assert any(p.startswith("privacy") and expected_kind in p for p in problems), problems


def test_ac6_failed_rebuild_on_invalid_source_preserves_working_index(tmp_path):
    src = make_source(tmp_path, [rec("S-001", title="Original Student Feature")], [rec("I-001")])
    kb = make_manager(tmp_path, source=src)
    ok_report = kb.build_knowledge_base(rebuild=True)
    assert ok_report.success is True
    ids_before = set(all_chunks(kb)[0])
    manifest_before = kb.manifest_path.read_text(encoding="utf-8")

    # Overwrite source with invalid declared counts and rebuild
    make_source(
        tmp_path,
        [rec("S-001")],
        [rec("I-001")],
        declared={"student_application_records": 99, "internops_records": 1, "total_records": 100},
    )
    failed_report = kb.build_knowledge_base(rebuild=True)

    assert failed_report.success is False
    assert set(all_chunks(kb)[0]) == ids_before
    assert kb.manifest_path.read_text(encoding="utf-8") == manifest_before
    assert kb.is_ready() is True
    assert kb.retrieve("Original Student Feature", top_k=3)["status"] == "ok"


def test_ac6_failed_rebuild_on_embedding_error_preserves_working_index(tmp_path):
    src = make_source(tmp_path, [rec("S-001", title="Working Student Feature")], [rec("I-001")])
    kb = make_manager(tmp_path, source=src)
    ok_report = kb.build_knowledge_base(rebuild=True)
    assert ok_report.success is True
    ids_before = set(all_chunks(kb)[0])
    manifest_before = kb.manifest_path.read_text(encoding="utf-8")

    # Simulate an embedder crash during rebuild
    kb._embed_function = lambda _texts: (_ for _ in ()).throw(RuntimeError("embedder offline"))
    failed_report = kb.build_knowledge_base(rebuild=True)

    assert failed_report.success is False
    assert any("Embedding failed" in e for e in failed_report.errors)
    assert set(all_chunks(kb)[0]) == ids_before
    assert kb.manifest_path.read_text(encoding="utf-8") == manifest_before
    kb._embed_function = hash_embed
    assert kb.is_ready() is True
    assert kb.retrieve("Working Student Feature", top_k=3)["status"] == "ok"


def test_ac6_failed_rebuild_on_upsert_error_preserves_working_index(tmp_path, monkeypatch):
    src = make_source(tmp_path, [rec("S-001", title="Stable Feature")], [rec("I-001")])
    kb = make_manager(tmp_path, source=src)
    ok_report = kb.build_knowledge_base(rebuild=True)
    assert ok_report.success is True
    ids_before = set(all_chunks(kb)[0])
    manifest_before = kb.manifest_path.read_text(encoding="utf-8")

    # Update source and fail on first upsert attempt before succeeding during rollback
    make_source(tmp_path, [rec("S-001", title="Updated Feature"), rec("S-002")], [rec("I-001")])
    from chromadb.api.models.Collection import Collection

    orig_upsert = Collection.upsert
    calls = {"n": 0}

    def fail_first_upsert(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("simulated disk write failure")
        return orig_upsert(self, *args, **kwargs)

    monkeypatch.setattr(Collection, "upsert", fail_first_upsert)
    failed_report = kb.build_knowledge_base(rebuild=True)

    assert failed_report.success is False
    assert any("Indexing failed" in e for e in failed_report.errors)
    assert set(all_chunks(kb)[0]) == ids_before
    assert kb.manifest_path.read_text(encoding="utf-8") == manifest_before
    assert kb.is_ready() is True
    assert kb.retrieve("Stable Feature", top_k=3)["status"] == "ok"


def test_ac8_readiness_checks_verify_actual_index_and_detect_corruption(tmp_path):
    src = make_source(tmp_path, [rec("S-001")], [rec("I-001")])
    kb = make_manager(tmp_path, source=src)
    assert kb.is_ready() is False

    report = kb.build_knowledge_base()
    assert report.success is True
    st = kb.status()
    assert st["ready"] is True
    assert st["readiness_issues"] == []
    assert st["verified_records_count"] == 2
    assert st["chunk_count"] == report.collection_count

    # Deleting a chunk from ChromaDB directly invalidates readiness even with count > 0
    col = kb._get_existing_collection()
    victim_id = col.get()["ids"][0]
    col.delete(ids=[victim_id])
    assert kb.get_collection_count() > 0
    st_corrupt = kb.status()
    assert st_corrupt["ready"] is False
    assert kb.is_ready() is False
    assert any("mismatch" in issue.lower() for issue in st_corrupt["readiness_issues"])

    # Rebuild fixes it, then missing manifest invalidates readiness
    assert kb.build_knowledge_base(rebuild=True).success is True
    assert kb.is_ready() is True
    kb.manifest_path.unlink()
    assert kb.is_ready() is False
    assert any("manifest" in issue.lower() for issue in kb.status()["readiness_issues"])


def test_ac7_real_minilm_persistence_readiness_and_isolation(tmp_path):
    pytest.importorskip("sentence_transformers")
    persist_dir = tmp_path / "minilm_isolated"
    col_name = "test_minilm_persist"

    kb = KnowledgeBaseManager(source_path=_find_source(), persist_dir=persist_dir, collection_name=col_name)
    report = kb.build_knowledge_base(rebuild=True)
    assert report.success is True
    assert report.embedding_dimension == 384

    reloaded = KnowledgeBaseManager(
        source_path=tmp_path / "nonexistent.json",
        persist_dir=persist_dir,
        collection_name=col_name,
    )
    st = reloaded.status()
    assert reloaded.is_ready() is True
    assert st["ready"] is True
    assert st["embedding_dimension"] == 384
    assert st["verified_records_count"] == EXPECTED_TOTAL
    assert reloaded.retrieve("InternOps ratings scorecard", top_k=3, product="internops")["status"] == "ok"
    assert reloaded.retrieve("AI Interview practice credits", top_k=3, product="student_app")["status"] == "ok"


@pytest.mark.parametrize(
    "status_text, expected_level, expected_interactions_pending",
    [
        (
            "authenticated_dashboard_route_identified; visible_my_internships_ui_documented_from_user_screenshot; interactions_pending",
            "documented_ui",
            True,
        ),
        (
            "route_identified; visible_panel_controls_documented",
            "documented_ui",
            False,
        ),
        (
            "route_and_personal_sidebar_location_confirmed; dedicated_attendance_page_body_not_inspected",
            "route_only",
            False,
        ),
        (
            "dashboard_route_identified; authenticated_page_content_not_exposed",
            "route_only",
            False,
        ),
        (
            "route_identified_as_ai_assessment_ui_structure_pending_screenshot",
            "route_only",
            False,
        ),
    ],
)
def test_ac5_verification_classifier_distinguishes_route_only_from_documented_ui(
    status_text, expected_level, expected_interactions_pending
):
    assert kbmod._classify_verification(status_text) == expected_level
    assert kbmod._has_interaction_limitations(status_text) is expected_interactions_pending


def test_ac5_my_internships_ui_documented_while_interactions_remain_unverified(kb):
    # Record-level inspection of UPT-STUDENT-INTERNSHIPS-001
    chunks = kb.get_record("UPT-STUDENT-INTERNSHIPS-001")
    assert chunks
    joined = "\n".join(c["text"] for c in chunks)
    assert "Page content is not documented" not in joined
    assert "Do not describe page content" not in joined
    assert "Application Status" in joined
    assert "Company" in joined and "Location" in joined
    assert "Card-style internship record area" in joined
    assert all(c["metadata"]["verification_level"] == "documented_ui" for c in chunks)
    assert all(c["metadata"]["route_only"] is False for c in chunks)
    assert all(c["metadata"]["interactions_pending"] is True for c in chunks)

    # Retrieval + grounding notice check for My Internships
    res = kb.retrieve(
        "My Internships Company Location Application Status filters card layout",
        top_k=3,
    )
    assert res["status"] == "ok" and res["answerable"] is True
    rec_entry = next(r for r in res["records"] if r["record_id"] == "UPT-STUDENT-INTERNSHIPS-001")
    assert rec_entry["verification_level"] == "documented_ui"
    assert rec_entry["route_only"] is False
    assert rec_entry["interactions_pending"] is True
    assert rec_entry["limitations"]

    notice = res["grounding_notice"]
    route_only_records = [r["record_id"] for r in res["records"] if r["route_only"]]
    assert "UPT-STUDENT-INTERNSHIPS-001" not in route_only_records
    for sent in notice.split("."):
        if "route/navigation only" in sent.lower():
            assert "UPT-STUDENT-INTERNSHIPS-001" not in sent
    assert "visible UI/content only, while interaction behaviour remains unverified" in notice
    assert "UPT-STUDENT-INTERNSHIPS-001" in notice

    # Genuinely route-only record keeps strict route-only grounding notice
    att_res = kb.retrieve("What is on the InternOps My Attendance page?", top_k=6)
    att_rec = next(r for r in att_res["records"] if r["record_id"] == "INTERNOPS-ATTENDANCE-001")
    assert att_rec["verification_level"] == "route_only"
    assert att_rec["route_only"] is True
    assert "route/navigation only" in att_res["grounding_notice"].lower()
    assert "page content is not documented" in att_res["grounding_notice"].lower()