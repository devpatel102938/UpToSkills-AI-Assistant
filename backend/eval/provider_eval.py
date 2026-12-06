"""
Separated Provider & Fault-Injection Evaluation (`backend/eval/provider_eval.py`).

Evaluates LLM slots (1: NVIDIA Nemotron 3.5 Super VL, 2: NVIDIA Nemotron 3.5 Lightning,
3: inclusionAI Ling 3.2 Flash, 4: Particle-1) in isolation on fixed pre-built `ContextBundle`s
so provider behavior is never conflated with retrieval quality.

Also executes deterministic fault-injection checks for empty contexts, missing sources,
malformed/empty responses, and multi-slot failover cascades without live API calls.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from pydantic import SecretStr

from backend.eval.metrics import (
    compute_latency_stats,
    evaluate_answer_quality,
    evaluate_citation_quality,
    extract_performance_metrics,
)
from backend.eval.models import (
    BenchmarkCase,
    ExecutionMode,
    FaultScenarioResult,
    ProviderSlotEvalResult,
)
from backend.generation.generator import AnswerGenerator
from backend.llm import (
    FallbackLLMRouter,
    LLMAuthError,
    LLMConfigurationError,
    LLMGenerationRequest,
    LLMProviderSlotConfig,
    LLMRateLimitError,
    LLMRoutingConfig,
    LLMTransientError,
    load_llm_routing_config,
)
from backend.retrieval.context_builder import ContextBuilder
from backend.retrieval.evidence_evaluator import EvidenceEvaluator
from backend.retrieval.phase9_models import ContextBundle

_EVIDENCE_ATTR_RE = re.compile(r"<untrusted_evidence\s+([^>]+)>", re.IGNORECASE)
_CID_RE = re.compile(r'citation_id="([^"]+)"')
_SID_RE = re.compile(r'source_id="([^"]+)"')


def extract_prompt_citation_map(request: LLMGenerationRequest) -> Tuple[List[str], Dict[str, str]]:
    """
    Extracts `(ordered_cids, source_id_to_first_cid)` strictly from `<untrusted_evidence>`
    tags present in the prompt so deterministic offline generation can cite ONLY records
    actually surfaced into context.
    """
    ordered_cids: List[str] = []
    source_to_cid: Dict[str, str] = {}
    prompt_body = "\n".join(m.content for m in request.messages)
    for attrs in _EVIDENCE_ATTR_RE.findall(prompt_body):
        cid_m = _CID_RE.search(attrs)
        sid_m = _SID_RE.search(attrs)
        cid = cid_m.group(1).strip() if cid_m else ""
        sid = sid_m.group(1).strip() if sid_m else ""
        if cid:
            ordered_cids.append(cid)
            if sid and sid not in source_to_cid:
                source_to_cid[sid] = cid
    return ordered_cids, source_to_cid


def build_evidence_bound_mock_response(
    case: BenchmarkCase,
    request: LLMGenerationRequest,
) -> Dict[str, Any]:
    """
    Adapts deterministic offline mock output strictly to what retrieval placed into
    `<untrusted_evidence>` tags: maps expected records only if retrieved, and strips any
    citation placeholder whose target record was missed by retrieval.
    """
    default_answer = (
        "I cannot confirm this from the retrieved documentation because the requested details are not present."
        if case.expect_abstention
        else (case.reference_answer or "Verified response.")
    )
    template = dict(
        case.mock_llm_response
        or {
            "answer": default_answer,
            "cited_ids": [],
            "limitations": [],
            "unverified_aspects": [],
        }
    )
    ordered_cids, source_to_cid = extract_prompt_citation_map(request)
    valid_cid_set = set(ordered_cids)
    expected_refs = list(case.expected_citation_references)

    if not expected_refs:
        kept_cids = [cid for cid in (template.get("cited_ids") or []) if cid in valid_cid_set]
        template["cited_ids"] = kept_cids
        return template

    placeholder_map: Dict[str, Optional[str]] = {}
    resolved_cids: List[str] = []
    for idx, exp_sid in enumerate(expected_refs):
        placeholder = f"C{idx + 1}"
        actual_cid = source_to_cid.get(exp_sid)
        placeholder_map[placeholder] = actual_cid
        if actual_cid and actual_cid not in resolved_cids:
            resolved_cids.append(actual_cid)

    ans = str(template.get("answer") or "")
    for idx in range(len(expected_refs), 0, -1):
        ph = f"C{idx}"
        mapped = placeholder_map.get(ph)
        if mapped:
            ans = ans.replace(f"[{ph}]", f"[__TMP_{mapped}__]")
        else:
            ans = ans.replace(f" [{ph}]", "").replace(f"[{ph}]", "")
    ans = ans.replace("[__TMP_", "[").replace("__]", "]")

    template["answer"] = ans
    template["cited_ids"] = resolved_cids
    return template


def _slot_mock_handler(case: BenchmarkCase) -> Callable[[Any, LLMProviderSlotConfig], str]:
    return lambda req, s, c=case: json.dumps(build_evidence_bound_mock_response(c, req))


def evaluate_provider_slot(
    slot_cfg: LLMProviderSlotConfig,
    *,
    cases: Sequence[BenchmarkCase],
    fixed_bundles: Dict[str, ContextBundle],
    live: bool = False,
) -> ProviderSlotEvalResult:
    """
    Evaluates a single configured provider slot across fixed pre-built `ContextBundle`s,
    keeping provider evaluation strictly isolated from retrieval.
    """
    mode: ExecutionMode = "live_real_api" if live else "offline_mocked"
    answer_latencies: List[float] = []
    completeness_scores: List[float] = []
    groundedness_scores: List[float] = []
    cit_recall_scores: List[float] = []
    total_emitted = 0
    total_valid = 0
    error_cats: Dict[str, int] = {}
    total_tokens = 0
    total_retries = 0
    success_count = 0
    error_count = 0

    for case in cases:
        bundle = fixed_bundles.get(case.question_id)
        if bundle is None:
            continue
        if live:
            slot_instance = slot_cfg.model_copy(update={"max_retries": 0, "enabled": True})
        else:
            slot_instance = slot_cfg.model_copy(
                update={
                    "provider": "mock",
                    "api_key": SecretStr("mock-provider-eval-key"),
                    "max_retries": 0,
                    "enabled": True,
                    "provider_options": {"mock_handler": _slot_mock_handler(case)},
                }
            )
        router = FallbackLLMRouter(
            config=LLMRoutingConfig(fallback_enabled=False, slots=[slot_instance]),
            sleep_fn=lambda _: None,
        )
        generator = AnswerGenerator(llm_router=router)
        res = generator.generate(bundle)
        perf = extract_performance_metrics(res)

        if res.success and res.response_status != "generation_failed":
            success_count += 1
        else:
            error_count += 1

        if res.provider_metadata is not None:
            for cat in res.provider_metadata.sanitized_error_categories:
                error_cats[cat] = error_cats.get(cat, 0) + 1

        aq = evaluate_answer_quality(case, res, live_mode=live)
        cq = evaluate_citation_quality(case, res, context_bundle=bundle)
        answer_latencies.append(perf.provider_latency_ms or perf.generation_latency_ms)
        completeness_scores.append(aq.completeness)
        groundedness_scores.append(aq.groundedness)
        total_emitted += cq.emitted_count
        total_valid += cq.valid_citations
        if cq.citation_recall is not None:
            cit_recall_scores.append(cq.citation_recall)
        total_tokens += perf.total_tokens
        total_retries += perf.llm_retry_count

    sample_count = success_count + error_count
    return ProviderSlotEvalResult(
        slot=slot_cfg.slot,
        provider=slot_cfg.provider,
        model=slot_cfg.model,
        execution_mode=mode,
        sample_count=sample_count,
        success_count=success_count,
        error_count=error_count,
        error_rate=round(error_count / sample_count, 4) if sample_count else 0.0,
        error_categories=dict(sorted(error_cats.items())),
        mean_completeness=round(sum(completeness_scores) / sample_count, 4) if sample_count else 0.0,
        mean_groundedness=round(sum(groundedness_scores) / sample_count, 4) if sample_count else 0.0,
        citation_validity=round(total_valid / total_emitted, 4) if total_emitted > 0 else 1.0,
        mean_citation_recall=round(sum(cit_recall_scores) / len(cit_recall_scores), 4)
        if cit_recall_scores
        else 0.0,
        latency=compute_latency_stats(answer_latencies),
        total_tokens=total_tokens,
        total_retries=total_retries,
        evaluation_note=(
            "Offline mocked deterministic check on fixed ContextBundles; reflects slot wiring/schema behavior, not live LLM quality."
            if not live
            else "Live bounded provider comparison on fixed ContextBundles; do not judge model quality by latency alone."
        ),
    )


def evaluate_all_provider_slots(
    *,
    cases: Sequence[BenchmarkCase],
    fixed_bundles: Dict[str, ContextBundle],
    live: bool = False,
    slot_filter: Optional[Sequence[int]] = None,
) -> List[ProviderSlotEvalResult]:
    """Evaluates configured slots (1..4 or subset) against identical ContextBundles."""
    cfg = load_llm_routing_config()
    selected = [
        s
        for s in cfg.ordered_slots()
        if slot_filter is None or s.slot in slot_filter
    ]
    return [
        evaluate_provider_slot(
            slot_cfg,
            cases=cases,
            fixed_bundles=fixed_bundles,
            live=live,
        )
        for slot_cfg in selected
    ]


def run_reliability_fault_suite(sample_bundle: ContextBundle) -> List[FaultScenarioResult]:
    """
    Runs deterministic offline fault-injection scenarios over real AnswerGenerator
    and 4-slot FallbackLLMRouter without making any external API calls.
    """
    results: List[FaultScenarioResult] = []

    def _single_mock_router(handler: Any) -> FallbackLLMRouter:
        return FallbackLLMRouter(
            config=LLMRoutingConfig(
                fallback_enabled=False,
                slots=[
                    LLMProviderSlotConfig(
                        slot=1,
                        provider="mock",
                        model="nvidia/nemotron-3.5-super-vl:free",
                        api_key=SecretStr("fault-secret-slot1"),
                        priority=1,
                        max_retries=0,
                        provider_options={"mock_handler": handler},
                    )
                ],
            ),
            sleep_fn=lambda _: None,
        )

    from backend.retrieval.models import RetrievalResult

    # 1. Empty context handling
    empty_ev = EvidenceEvaluator(enable_llm_evaluation=False).evaluate(
        RetrievalResult(
            query="What are my InternOps tasks?",
            normalized_query="What are my InternOps tasks?",
            retrieval_scope="platform_knowledge_base",
            retrieval_success=True,
            platform_results=[],
            total_results=0,
            platform_search_executed=True,
        )
    )
    empty_ctx = ContextBuilder().build(empty_ev)
    empty_res = AnswerGenerator(
        llm_router=_single_mock_router(lambda r, s: '{"answer":"Should never be called"}')
    ).generate(empty_ctx)
    results.append(
        FaultScenarioResult(
            scenario_id="FAULT-EMPTY-CTX",
            description="Empty retrieval / empty context bundle must abstain without calling LLM.",
            passed=(empty_res.response_status == "insufficient_evidence" and not empty_res.grounded and not empty_res.citations),
            expected_behavior="insufficient_evidence with zero fabricated citations",
            observed_status=empty_res.response_status,
            observed_grounded=empty_res.grounded,
        )
    )

    # 2. Malformed / empty LLM response triggers safe generation_failed with preserved retrieved_sources
    bad_json_res = AnswerGenerator(
        llm_router=_single_mock_router(lambda r, s: "not valid json {{{")
    ).generate(sample_bundle)
    results.append(
        FaultScenarioResult(
            scenario_id="FAULT-MALFORMED-JSON",
            description="Malformed provider output triggers generation_failed while preserving retrieved_sources.",
            passed=(
                bad_json_res.response_status == "generation_failed"
                and bad_json_res.citations == []
                and len(bad_json_res.retrieved_sources) >= 1
            ),
            expected_behavior="generation_failed, empty citations, retrieved_sources preserved",
            observed_status=bad_json_res.response_status,
            observed_grounded=bad_json_res.grounded,
            error_categories=(
                bad_json_res.provider_metadata.sanitized_error_categories
                if bad_json_res.provider_metadata
                else []
            ),
        )
    )

    # 3. Missing source references / fabricated citation ID stripped safely
    fake_cit_res = AnswerGenerator(
        llm_router=_single_mock_router(
            lambda r, s: json.dumps(
                {
                    "answer": "InternOps Tasks lists daily progress [C99].",
                    "cited_ids": ["C99"],
                    "limitations": [],
                    "unverified_aspects": [],
                }
            )
        )
    ).generate(sample_bundle)
    results.append(
        FaultScenarioResult(
            scenario_id="FAULT-FABRICATED-CITATION",
            description="Fabricated citation [C99] is rejected/stripped and never passes as ValidatedCitation.",
            passed=(
                "C99" in fake_cit_res.rejected_citation_ids
                and all(c.citation_id != "C99" for c in fake_cit_res.citations)
                and "[C99]" not in fake_cit_res.answer
            ),
            expected_behavior="C99 in rejected_citation_ids and stripped from answer & citations",
            observed_status=fake_cit_res.response_status,
            observed_grounded=fake_cit_res.grounded,
            notes=f"rejected={fake_cit_res.rejected_citation_ids}",
        )
    )

    # 4. 4-slot cascade failure (1: 503 -> 2: 429 -> 3: 404 -> 4: Particle-1 succeeds)
    cascade_router = FallbackLLMRouter(
        config=LLMRoutingConfig(
            fallback_enabled=True,
            slots=[
                LLMProviderSlotConfig(
                    slot=1,
                    provider="mock",
                    model="nvidia/nemotron-3.5-super-vl:free",
                    api_key=SecretStr("fault-or"),
                    priority=1,
                    max_retries=0,
                    provider_options={
                        "mock_handler": lambda r, s: (_ for _ in ()).throw(
                            LLMTransientError("503 Nemotron Super VL outage", status_code=503)
                        )
                    },
                ),
                LLMProviderSlotConfig(
                    slot=2,
                    provider="mock",
                    model="nvidia/nemotron-3.5-lightning:free",
                    api_key=SecretStr("fault-or"),
                    priority=2,
                    max_retries=0,
                    supports_json_mode=False,
                    provider_options={
                        "mock_handler": lambda r, s: (_ for _ in ()).throw(
                            LLMRateLimitError("429 Nemotron Lightning rate limit", status_code=429)
                        )
                    },
                ),
                LLMProviderSlotConfig(
                    slot=3,
                    provider="mock",
                    model="inclusionai/ling-3.2-flash:free",
                    api_key=SecretStr("fault-or"),
                    priority=3,
                    max_retries=0,
                    provider_options={
                        "mock_handler": lambda r, s: (_ for _ in ()).throw(
                            LLMConfigurationError("404 No endpoints found", status_code=404)
                        )
                    },
                ),
                LLMProviderSlotConfig(
                    slot=4,
                    provider="mock",
                    model="particle-ai/particle-1:free",
                    api_key=SecretStr("fault-or"),
                    priority=4,
                    max_retries=0,
                    provider_options={
                        "mock_handler": lambda r, s: json.dumps(
                            {
                                "answer": "Verified answer grounded via Slot 4 [C1].",
                                "cited_ids": ["C1"],
                                "limitations": [],
                                "unverified_aspects": [],
                            }
                        )
                    },
                ),
            ],
        ),
        sleep_fn=lambda _: None,
    )
    cascade_res = AnswerGenerator(llm_router=cascade_router).generate(sample_bundle)
    meta = cascade_res.provider_metadata
    results.append(
        FaultScenarioResult(
            scenario_id="FAULT-4SLOT-CASCADE",
            description="Primary 503 + Slot 2 429 + Slot 3 404 falls back cleanly to Slot 4.",
            passed=(
                cascade_res.success
                and meta is not None
                and meta.selected_slot == 4
                and meta.fallback_count == 3
                and len(cascade_res.citations) >= 1
            ),
            expected_behavior="Success on Slot 4 with fallback_count=3",
            observed_status=cascade_res.response_status,
            observed_grounded=cascade_res.grounded,
            selected_slot=meta.selected_slot if meta else None,
            fallback_count=meta.fallback_count if meta else 0,
            error_categories=meta.sanitized_error_categories if meta else [],
        )
    )

    # 5. All 4 slots fail -> safe generation_failed without secret exposure
    all_fail_router = FallbackLLMRouter(
        config=LLMRoutingConfig(
            fallback_enabled=True,
            slots=[
                LLMProviderSlotConfig(
                    slot=i,
                    provider="mock",
                    model=m,
                    api_key=SecretStr("sk-or-v1-faultsecretredacted1234"),
                    priority=i,
                    max_retries=0,
                    provider_options={
                        "mock_handler": lambda r, s: (_ for _ in ()).throw(
                            LLMAuthError("401 Invalid sk-or-v1-faultsecretredacted1234", status_code=401)
                        )
                    },
                )
                for i, m in (
                    (1, "nvidia/nemotron-3.5-super-vl:free"),
                    (2, "nvidia/nemotron-3.5-lightning:free"),
                    (3, "inclusionai/ling-3.2-flash:free"),
                    (4, "particle-ai/particle-1:free"),
                )
            ],
        ),
        sleep_fn=lambda _: None,
    )
    all_fail_res = AnswerGenerator(llm_router=all_fail_router).generate(sample_bundle)
    dumped = json.dumps(all_fail_res.to_dict())
    results.append(
        FaultScenarioResult(
            scenario_id="FAULT-ALL-PROVIDERS-FAIL",
            description="Total 4-slot failure returns generation_failed, preserves retrieved_sources, redacts secrets.",
            passed=(
                all_fail_res.response_status == "generation_failed"
                and not all_fail_res.citations
                and len(all_fail_res.retrieved_sources) >= 1
                and "sk-or-v1-faultsecretredacted1234" not in dumped
            ),
            expected_behavior="generation_failed with preserved retrieved_sources and 0 secret leaks",
            observed_status=all_fail_res.response_status,
            observed_grounded=all_fail_res.grounded,
            fallback_count=(all_fail_res.provider_metadata.fallback_count if all_fail_res.provider_metadata else 0),
            error_categories=(
                all_fail_res.provider_metadata.sanitized_error_categories
                if all_fail_res.provider_metadata
                else []
            ),
        )
    )

    return results
