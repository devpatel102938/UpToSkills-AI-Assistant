"""
Terminal / VS Code Interactive QA CLI for the UpToSkills RAG Assistant.

Connects directly through `AssistantClient` and `LocalAssistantAdapter` from
`prototype/assistant_qa/assistant_client.py` to test real Phase 7-10 execution
with configured primary and fallback LLM slots — without
Streamlit and without `MockAssistantAdapter`.

Architecture & Safety Rules:
- Zero `backend.*` imports in this CLI module (all backend coupling stays
  isolated inside `LocalAssistantAdapter`).
- Processes every question independently with no server/CLI conversation memory.
- Preserves Phase 8 fail-closed authentication and document ownership checks.

Run from repository root:
    python prototype/assistant_qa/cli_chat.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
import time
from typing import Callable, List, Literal, Optional, Sequence, Tuple

# Ensure repository root is importable when run as `python prototype/assistant_qa/cli_chat.py`
_CLI_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CLI_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from prototype.assistant_qa.assistant_client import (
    AssistantCitation,
    AssistantClient,
    AssistantQuery,
    AssistantResponse,
    BackendStatusSnapshot,
    LocalAssistantAdapter,
)
from prototype.assistant_qa.config import DEFAULT_TOP_K, DISABLED_SCOPE_REASONS, ENABLED_SCOPES
from prototype.assistant_qa.response_formatter import format_error_lines, resolve_display_status

CliScope = Literal["auto", "platform_knowledge_base"]

_DIVIDER = "=" * 78
_SUB_DIVIDER = "-" * 78
_SECRET_SCRUB_PATTERNS = (
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]{6,}", re.IGNORECASE),
    re.compile(
        r"((?:x-api-key|api[_-]?key|authorization)\s*[:=]\s*['\"]?)[A-Za-z0-9._\-+/=]{6,}",
        re.IGNORECASE,
    ),
    re.compile(r"([?&](?:key|api_key|token|access_token)=)[^&\s'\"]+", re.IGNORECASE),
    re.compile(r"\b(?:sk|sk-proj|sk-ant|gsk|xai|hf|r8)_[A-Za-z0-9_\-]{8,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{16,}\b"),
)


def _configure_console_streams() -> None:
    """Avoid UnicodeEncodeError on Windows terminals using legacy code pages."""
    for stream in (sys.stdout, sys.stderr):
        reconfig = getattr(stream, "reconfigure", None)
        if callable(reconfig):
            try:
                reconfig(errors="replace")
            except Exception:
                pass


def _sanitize_cli_error(text: object) -> str:
    """Redacts token-like credentials if an unexpected adapter exception bubbles up."""
    cleaned = str(text or "")
    for pattern in _SECRET_SCRUB_PATTERNS:
        cleaned = pattern.sub(
            lambda m: f"{m.group(1)}[REDACTED]" if m.lastindex else "[REDACTED]",
            cleaned,
        )
    return cleaned


def is_exit_command(raw_input: str) -> bool:
    """Returns True when the user submits the explicit `exit` command."""
    return (raw_input or "").strip().lower() == "exit"


def extract_latency_breakdown(
    response: AssistantResponse,
    cli_wall_ms: float,
) -> Tuple[Optional[float], float, float]:
    """
    Separates LLM provider/router latency from end-to-end RAG pipeline latency.

    Returns:
        `(provider_latency_ms_or_none, pipeline_latency_ms, cli_wall_ms)`
    """
    p = response.provider_info
    prov_invoked = bool(
        p.provider
        or p.model
        or p.fallback_count > 0
        or p.total_retry_count > 0
        or p.sanitized_error_categories
        or p.latency_ms > 0.0
    )
    provider_ms: Optional[float] = round(float(p.latency_ms), 2) if prov_invoked else None

    raw_pipeline = float(getattr(response, "pipeline_latency_ms", 0.0) or 0.0)
    wall_ms = round(max(0.0, float(cli_wall_ms)), 2)
    pipeline_ms = round(raw_pipeline, 2) if raw_pipeline > 0.0 else wall_ms
    return provider_ms, pipeline_ms, wall_ms


def _format_citation_line(cit: AssistantCitation) -> str:
    label = cit.title or cit.filename or cit.source_id or cit.collection or "Untitled Source"
    parts: List[str] = [
        f"[{cit.citation_id}] source_id={cit.source_id or 'N/A'}",
        f"title={label}",
        f"type={cit.source_type}",
    ]
    if cit.section:
        parts.append(f"section={cit.section}")
    if cit.page_number is not None:
        parts.append(f"page={cit.page_number}")
    if cit.verification_level:
        parts.append(f"verification={cit.verification_level}")
    if cit.source_url:
        parts.append(f"url={cit.source_url}")
    flags: List[str] = []
    if cit.route_only:
        flags.append("route_only")
    if cit.interactions_pending:
        flags.append("interactions_pending")
    if flags:
        parts.append(f"flags={','.join(flags)}")
    return "  - " + " | ".join(parts)


def format_cli_banner(
    status: BackendStatusSnapshot,
    *,
    scope: CliScope,
    top_k: int,
) -> str:
    """Builds startup diagnostics banner without leaking secrets or altering backend state."""
    scope_desc = dict(ENABLED_SCOPES).get(scope, scope)
    lines: List[str] = [
        _DIVIDER,
        "UpToSkills AI Assistant — VS Code Terminal QA CLI (Real Local RAG Pipeline)",
        _DIVIDER,
        f"Adapter Mode        : {status.adapter_mode} (LocalAssistantAdapter; MockAdapter disabled)",
        f"Backend Available   : {status.backend_available}",
        f"Active Scope        : {scope} ({scope_desc})",
        f"Top-K Retrieval     : {top_k}",
        f"Fallback Enabled    : {status.fallback_enabled}",
        "Auth Protection     : Phase 8 fail-closed enforced (uploaded/hybrid scopes protected; no auth forged)",
        "Conversation State  : Stateless QA (each question runs independently; no conversation memory)",
    ]
    if status.slots:
        lines.append("Configured LLM Slots:")
        for slot in status.slots:
            role = "Primary" if slot.priority == 1 else f"Priority {slot.priority}"
            key_state = "key set" if slot.has_api_key else "NO KEY"
            enabled_state = "enabled" if slot.enabled else "disabled"
            lines.append(
                f"  - Slot {slot.slot} ({role}): {slot.provider} / {slot.model} [{enabled_state}, {key_state}]"
            )
    for w in status.warnings:
        lines.append(f"Warning             : {_sanitize_cli_error(w)}")
    if not status.supports_upload_scopes:
        lines.append(f"Scope Boundary Note : {DISABLED_SCOPE_REASONS['uploaded_documents']}")
    lines.append("Commands            : Enter a question to ask | Type 'exit' to close.")
    lines.append(_DIVIDER)
    return "\n".join(lines)


def format_cli_turn(
    question: str,
    response: AssistantResponse,
    *,
    cli_wall_ms: float,
) -> str:
    """Formats a single independent QA turn with explicit provider vs pipeline latency split."""
    status_label, _ = resolve_display_status(response)
    provider_ms, pipeline_ms, wall_ms = extract_latency_breakdown(response, cli_wall_ms)

    p = response.provider_info
    provider_str = p.provider or "Not invoked (short-circuit / abstained)"
    model_str = p.model or "Not invoked"

    if provider_ms is None:
        provider_latency_str = "Not invoked (0.00 ms)"
    else:
        provider_latency_str = f"{provider_ms:.2f} ms (LLM calls / retries / fallback only)"

    raw_pipeline = float(getattr(response, "pipeline_latency_ms", 0.0) or 0.0)
    if raw_pipeline > 0.0:
        if abs(wall_ms - pipeline_ms) > 1.0:
            total_latency_str = (
                f"{pipeline_ms:.2f} ms (Phase 7-10 pipeline end-to-end; CLI wall: {wall_ms:.2f} ms)"
            )
        else:
            total_latency_str = f"{pipeline_ms:.2f} ms (Phase 7-10 pipeline end-to-end)"
    else:
        total_latency_str = f"{wall_ms:.2f} ms (measured end-to-end round-trip)"

    lines: List[str] = [
        "",
        _SUB_DIVIDER,
        f"Question              : {response.query or question}",
        f"Response Status       : {status_label} ({response.response_status}, grounded={response.grounded}, success={response.success})",
        "",
        "Answer:",
        response.answer.strip() if response.answer else "(No answer text returned)",
        "",
        f"Citations & Sources ({len(response.citations)}):",
    ]

    if response.citations:
        for cit in response.citations:
            lines.append(_format_citation_line(cit))
    elif response.response_status == "generation_failed" and response.retrieved_sources:
        lines.append("  - None (answer generation failed; no generated-answer citations verified)")
    else:
        lines.append("  - None attached")

    if response.retrieved_sources and (
        response.response_status == "generation_failed" or not response.citations
    ):
        lines.append("")
        lines.append(
            f"Retrieved Evidence Sources (Not Answer Citations) ({len(response.retrieved_sources)}):"
        )
        for src in response.retrieved_sources:
            lines.append(_format_citation_line(src))

    if response.evidence.contradiction_present and response.evidence.contradictions:
        lines.append("")
        lines.append(f"Contradictions Detected ({len(response.evidence.contradictions)}):")
        for c in response.evidence.contradictions:
            src_a = c.get("source_a") or c.get("evidence_id_a") or "source_a"
            src_b = c.get("source_b") or c.get("evidence_id_b") or "source_b"
            reason = c.get("reason") or ""
            lines.append(f"  - {src_a} vs {src_b}: {reason}")

    if response.evidence.clarification_questions:
        lines.append("")
        lines.append("Clarification Questions:")
        for q in response.evidence.clarification_questions:
            lines.append(f"  - {q}")

    if response.escalation_recommended and response.escalation_reason:
        lines.append("")
        lines.append(f"Escalation Note       : {response.escalation_reason}")

    lines.extend(
        [
            "",
            f"Provider & Model      : {provider_str} / {model_str}",
            f"Fallback Count        : {p.fallback_count} (total_retries={p.total_retry_count}, degraded_mode={p.degraded_mode})",
            f"Provider Latency      : {provider_latency_str}",
            f"Total Response Latency: {total_latency_str}",
        ]
    )

    err_lines = format_error_lines(response)
    if err_lines or p.sanitized_error_categories:
        lines.append(f"Errors ({len(err_lines)}):")
        for err in err_lines:
            lines.append(f"  - {_sanitize_cli_error(err)}")
        if p.sanitized_error_categories and not err_lines:
            lines.append(f"  - Error categories: {', '.join(p.sanitized_error_categories)}")
    else:
        lines.append("Errors                : None")

    lines.append(_SUB_DIVIDER)
    return "\n".join(lines)


def build_local_client() -> AssistantClient:
    """Instantiates the real LocalAssistantAdapter wired to Phase 7-10 + .env providers."""
    return LocalAssistantAdapter()


def process_question(
    client: AssistantClient,
    question: str,
    *,
    scope: CliScope = "auto",
    top_k: int = DEFAULT_TOP_K,
    use_llm_evaluation: Optional[bool] = None,
) -> Tuple[AssistantResponse, float]:
    """Submits one independent question through `AssistantClient.ask` and times round-trip."""
    req = AssistantQuery(
        query=question,
        requested_scope=scope,
        top_k=top_k,
        use_llm_evaluation=use_llm_evaluation,
    )
    t0 = time.perf_counter()
    response = client.ask(req)
    cli_wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if response.is_mock_mode:
        raise RuntimeError("MockAssistantAdapter responses are prohibited in cli_chat.py.")
    return response, cli_wall_ms


def run_chat_loop(
    client: AssistantClient,
    *,
    scope: CliScope = "auto",
    top_k: int = DEFAULT_TOP_K,
    use_llm_evaluation: Optional[bool] = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    """Runs the continuous stateless terminal QA loop until `exit`, EOF, or Ctrl+C."""
    try:
        status = client.get_status()
    except Exception as exc:
        output_fn(f"Error inspecting assistant status: {_sanitize_cli_error(exc)}")
        return 1

    if status.adapter_mode == "mock":
        output_fn("Refusing to start: MockAssistantAdapter is prohibited in cli_chat.py.")
        return 1

    output_fn(format_cli_banner(status, scope=scope, top_k=top_k))

    while True:
        try:
            raw_question = input_fn("\nAsk UpToSkills RAG > ")
        except (EOFError, KeyboardInterrupt):
            output_fn("\nClosing UpToSkills QA CLI.")
            return 0

        if is_exit_command(raw_question):
            output_fn("Closing UpToSkills QA CLI.")
            return 0

        cleaned = (raw_question or "").strip()
        if not cleaned:
            output_fn("Please enter a non-empty question, or type 'exit' to quit.")
            continue

        try:
            response, cli_wall_ms = process_question(
                client,
                cleaned,
                scope=scope,
                top_k=top_k,
                use_llm_evaluation=use_llm_evaluation,
            )
            output_fn(format_cli_turn(cleaned, response, cli_wall_ms=cli_wall_ms))
        except Exception as exc:
            output_fn(
                f"\n[CLI Error] Failed to process question safely: "
                f"{type(exc).__name__}: {_sanitize_cli_error(exc)}"
            )


def _valid_top_k(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"top-k must be an integer (got {value!r}).") from exc
    if not (1 <= parsed <= 20):
        raise argparse.ArgumentTypeError("top-k must be between 1 and 20.")
    return parsed


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive VS Code Terminal CLI for testing the real UpToSkills RAG Assistant.",
    )
    parser.add_argument(
        "--scope",
        choices=["auto", "platform_knowledge_base"],
        default="auto",
        help="Retrieval scope passed to AssistantQuery (default: auto; enforces Phase 8 auth fail-closed).",
    )
    parser.add_argument(
        "--top-k",
        type=_valid_top_k,
        default=max(1, min(20, DEFAULT_TOP_K)),
        help="Number of chunks to retrieve per source (1-20, default: 5).",
    )
    parser.add_argument(
        "--once",
        type=str,
        default=None,
        help="Run a single independent question non-interactively and exit.",
    )
    return parser.parse_args(argv)


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    client: Optional[AssistantClient] = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    _configure_console_streams()
    try:
        args = parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    try:
        active_client = client if client is not None else build_local_client()
    except Exception as exc:
        output_fn(
            f"[Startup Error] Could not initialize LocalAssistantAdapter: "
            f"{type(exc).__name__}: {_sanitize_cli_error(exc)}"
        )
        return 1

    if args.once is not None:
        question = args.once.strip()
        if not question:
            output_fn("[Error] --once question cannot be empty.")
            return 2
        if is_exit_command(question):
            output_fn("Closing UpToSkills QA CLI.")
            return 0
        try:
            response, cli_wall_ms = process_question(
                active_client,
                question,
                scope=args.scope,
                top_k=args.top_k,
            )
            output_fn(format_cli_turn(question, response, cli_wall_ms=cli_wall_ms))
            return 0
        except Exception as exc:
            output_fn(
                f"[CLI Error] Failed to process question safely: "
                f"{type(exc).__name__}: {_sanitize_cli_error(exc)}"
            )
            return 1

    return run_chat_loop(
        active_client,
        scope=args.scope,
        top_k=args.top_k,
        input_fn=input_fn,
        output_fn=output_fn,
    )


if __name__ == "__main__":
    raise SystemExit(main())
