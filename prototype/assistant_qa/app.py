"""
Standalone Streamlit QA Chatbot for the UpToSkills AI Assistant.

Temporary, detachable interface communicating exclusively through `AssistantClient`
(and `response_formatter.py`). Contains ZERO `backend.*` imports and ZERO direct
ChromaDB, SQLite, or LLM SDK calls.

Run from repository root:
    python -m streamlit run prototype/assistant_qa/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional

# Ensure repository root is importable when launched via `streamlit run prototype/assistant_qa/app.py`
_APP_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _APP_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st

from prototype.assistant_qa.assistant_client import (
    AssistantClient,
    AssistantQuery,
    AssistantResponse,
    BackendStatusSnapshot,
    HttpAssistantAdapter,
    LocalAssistantAdapter,
    MockAssistantAdapter,
)
from prototype.assistant_qa.config import (
    APP_DESCRIPTION,
    APP_TITLE,
    DEFAULT_ADAPTER_MODE,
    DEFAULT_TOP_K,
    DEVELOPMENT_MODE_BANNER,
    DISABLED_SCOPE_REASONS,
    ENABLED_SCOPES,
    HTTP_API_BASE_URL,
    HTTP_TIMEOUT_SECONDS,
    LIMITATIONS_SUMMARY,
    PROTOTYPE_LABEL,
    SAMPLE_QUESTIONS,
    WELCOME_MESSAGE,
)
from prototype.assistant_qa.response_formatter import (
    format_display_answer,
    format_resource_line,
)


@st.cache_resource(show_spinner=False)
def _get_cached_local_client() -> AssistantClient:
    """
    Creates and caches the lightweight lazy local RAG adapter across reruns without
    loading embeddings, PyTorch, or ChromaDB during initial dashboard startup.
    """
    return LocalAssistantAdapter(prewarm_embeddings=False)


def _reset_local_client_cache() -> None:
    """Clears cached local adapter state and stored initialization errors for retry."""
    st.session_state.pop("_qa_local_init_error", None)
    try:
        _get_cached_local_client.clear()
    except Exception:
        pass


def _resolve_client(adapter_choice: str, http_url: str) -> AssistantClient:
    """Selects the active AssistantClient without embedding RAG logic in UI code."""
    override = st.session_state.get("_qa_test_client_override")
    if override is not None:
        return override
    if adapter_choice == "mock":
        return MockAssistantAdapter()
    if adapter_choice == "http":
        return HttpAssistantAdapter(base_url=http_url, timeout_seconds=HTTP_TIMEOUT_SECONDS)
    return _get_cached_local_client()


def _render_assistant_details(response: AssistantResponse, msg_index: int) -> None:
    """Renders only the clean answer and optional single-line resource attribution."""
    _ = msg_index
    st.markdown(format_display_answer(response))
    resource_line = format_resource_line(response)
    if resource_line:
        st.markdown(resource_line)


def _render_sidebar(default_mode: str) -> tuple[str, str, str, int, Optional[BackendStatusSnapshot]]:
    with st.sidebar:
        st.title(APP_TITLE)
        st.caption(f"{PROTOTYPE_LABEL} • Development Mode")
        st.info(DEVELOPMENT_MODE_BANNER)

        if st.button("New Conversation / Clear Chat", use_container_width=True, key="sidebar_clear_chat"):
            st.session_state["qa_messages"] = []
            st.session_state.pop("_pending_sample_query", None)
            st.rerun()

        st.markdown("---")
        st.subheader("Adapter & Execution Mode")

        mode_options = ["local", "mock", "http"]
        mode_labels: Dict[str, str] = {
            "local": "Real RAG Pipeline (Local Adapter)",
            "mock": "MOCK MODE (Offline UI Preview Only)",
            "http": "HTTP API Client (Future Endpoint)",
        }
        default_idx = mode_options.index(default_mode) if default_mode in mode_options else 0
        adapter_choice = st.radio(
            "Backend Transport:",
            options=mode_options,
            index=default_idx,
            format_func=lambda k: mode_labels[k],
            key="qa_adapter_choice",
        )

        http_url = HTTP_API_BASE_URL
        if adapter_choice == "http":
            http_url = st.text_input(
                "HTTP Backend Base URL:",
                value=HTTP_API_BASE_URL or "http://localhost:8000",
                key="qa_http_base_url",
            )
        elif adapter_choice == "mock":
            st.error(
                "MOCK MODE ACTIVE: Responses are simulated UI placeholders and do NOT call configured LLMs or ChromaDB."
            )

        st.markdown("---")
        st.subheader("Knowledge Source Scope")
        scope_keys = [k for k, _ in ENABLED_SCOPES]
        scope_map = dict(ENABLED_SCOPES)
        selected_scope = st.selectbox(
            "Active Scope:",
            options=scope_keys,
            format_func=lambda k: scope_map[k],
            key="qa_selected_scope",
        )
        top_k = st.slider(
            "Top-K Retrieved Chunks:",
            min_value=1,
            max_value=10,
            value=DEFAULT_TOP_K,
            key="qa_top_k",
        )

        with st.expander("Unavailable Scopes (Security Boundary)", expanded=False):
            for scope_name, reason in DISABLED_SCOPE_REASONS.items():
                st.markdown(f"- **`{scope_name}`:** {reason}")

        client: Optional[AssistantClient] = None
        try:
            client = _resolve_client(adapter_choice, http_url)
            status_snapshot = client.get_status()
            if adapter_choice != "local":
                st.session_state.pop("_qa_local_init_error", None)
        except Exception as exc:
            err_msg = f"Failed to initialize {adapter_choice} backend client: {type(exc).__name__}: {exc}"
            if adapter_choice == "local":
                st.session_state["_qa_local_init_error"] = err_msg
            status_snapshot = BackendStatusSnapshot(
                adapter_mode=adapter_choice,  # type: ignore[arg-type]
                backend_available=False,
                warnings=[err_msg],
            )

        st.markdown("---")
        st.subheader("Provider Configuration Status")
        if status_snapshot.adapter_mode == "mock":
            st.warning("MOCK MODE — provider slots bypassed.")
        elif not status_snapshot.slots:
            st.warning("No provider slot details available.")
        else:
            for slot in status_snapshot.slots:
                key_badge = "API key set" if slot.has_api_key else "API key missing"
                role_name = "Primary" if slot.priority == 1 else f"Priority {slot.priority}"
                st.markdown(
                    f"- **Slot {slot.slot} ({role_name}):** `{slot.provider}` / `{slot.model}` — {key_badge}"
                )
        for w in status_snapshot.warnings:
            st.caption(f"Note: {w}")

        st.markdown("---")
        with st.expander("Prototype Limitations", expanded=False):
            for item in LIMITATIONS_SUMMARY:
                st.markdown(f"- {item}")

    return adapter_choice, http_url, selected_scope, top_k, status_snapshot


def render_app() -> None:
    """Main Streamlit chatbot entry point."""
    st.set_page_config(
        page_title=f"{APP_TITLE} — QA Prototype",
        page_icon="💬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if "qa_messages" not in st.session_state:
        st.session_state["qa_messages"] = []

    adapter_choice, http_url, selected_scope, top_k, _ = _render_sidebar(DEFAULT_ADAPTER_MODE)

    # Header bar
    col_title, col_action = st.columns([4, 1])
    with col_title:
        st.title(APP_TITLE)
        st.caption(f"{APP_DESCRIPTION} ({PROTOTYPE_LABEL})")
    with col_action:
        if st.button("Clear Chat", use_container_width=True, key="main_clear_chat"):
            st.session_state["qa_messages"] = []
            st.session_state.pop("_pending_sample_query", None)
            st.rerun()

    if adapter_choice == "mock":
        st.warning("MOCK MODE is active — outputs are simulated UI previews, not real LLM answers.")

    if adapter_choice == "local" and st.session_state.get("_qa_local_init_error"):
        st.error(st.session_state["_qa_local_init_error"])
        st.button(
            "Retry Initialization",
            key="retry_local_init",
            on_click=_reset_local_client_cache,
        )

    st.caption(
        "Session History Notice: Displayed messages remain strictly in local Streamlit session state. "
        "The RAG pipeline evaluates each question independently without backend conversation memory."
    )

    # Welcome prompt & sample QA starters
    if not st.session_state["qa_messages"]:
        with st.chat_message("assistant"):
            st.markdown(WELCOME_MESSAGE)

    with st.expander("Sample Questions (10 UpToSkills QA Categories)", expanded=(len(st.session_state["qa_messages"]) == 0)):
        cols = st.columns(2)
        for idx, sample in enumerate(SAMPLE_QUESTIONS):
            col = cols[idx % 2]
            btn_label = f"{sample['category']}: {sample['label']}"
            if col.button(btn_label, key=f"sample_q_{idx}", use_container_width=True):
                st.session_state["_pending_sample_query"] = sample["query"]

    # Replay existing local session chat history cleanly
    for idx, entry in enumerate(st.session_state["qa_messages"]):
        with st.chat_message("user"):
            st.markdown(entry["query"])
        with st.chat_message("assistant"):
            _render_assistant_details(AssistantResponse.model_validate(entry["response"]), idx)

    # New question submission from st.chat_input() or sample button
    chat_prompt = st.chat_input("Ask a question about UpToSkills...")
    pending_prompt = st.session_state.pop("_pending_sample_query", None)
    submitted_query = chat_prompt or pending_prompt

    if submitted_query and submitted_query.strip():
        clean_q = submitted_query.strip()
        with st.chat_message("user"):
            st.markdown(clean_q)

        response: Optional[AssistantResponse] = None
        init_failed_msg: Optional[str] = None
        with st.chat_message("assistant"):
            try:
                client = _resolve_client(adapter_choice, http_url)
                if not client.is_ready():
                    with st.spinner(
                        "Initializing local RAG backend and loading embedding model (first query only)..."
                    ):
                        client.ensure_ready()
                st.session_state.pop("_qa_local_init_error", None)
                with st.spinner("Retrieving curated evidence and generating grounded answer..."):
                    response = client.ask(
                        AssistantQuery(
                            query=clean_q,
                            requested_scope=selected_scope,  # type: ignore[arg-type]
                            top_k=top_k,
                        )
                    )
                _render_assistant_details(response, len(st.session_state["qa_messages"]))
            except Exception as exc:
                init_failed_msg = f"Local RAG assistant initialization failed: {exc}"
                if adapter_choice == "local":
                    st.session_state["_qa_local_init_error"] = init_failed_msg
                st.error(init_failed_msg)
                st.button(
                    "Retry Initialization",
                    key="chat_retry_local_init",
                    on_click=_reset_local_client_cache,
                )

        if response is not None and init_failed_msg is None:
            st.session_state["qa_messages"].append(
                {
                    "query": clean_q,
                    "response": response.model_dump(),
                }
            )


render_app()
