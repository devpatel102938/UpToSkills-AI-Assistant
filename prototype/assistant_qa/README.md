# UpToSkills AI Assistant — Standalone Streamlit QA Prototype

Temporary, completely detachable Streamlit chatbot UI built to test and inspect real question answering over the existing Phase 1–10 UpToSkills RAG pipeline before building the permanent React frontend.

---

## Architecture & Detachability

```text
Streamlit Chat UI (app.py)
   ├── response_formatter.py  (zero backend imports)
   ├── config.py              (zero backend imports)
   └── AssistantClient        (assistant_client.py)
          ├── LocalAssistantAdapter  ──► backend.generation.RAGPipelineOrchestrator (Phases 7-10)
          ├── HttpAssistantAdapter   ──► Future REST endpoint (/api/v1/assistant/query)
          └── MockAssistantAdapter   ──► Explicit opt-in MOCK MODE preview only
```

- **Strict Decoupling:** `app.py`, `response_formatter.py`, `config.py`, and `HttpAssistantAdapter` contain **zero** `backend.*` imports and zero direct ChromaDB, SQLite, or LLM SDK calls. Only `LocalAssistantAdapter` inside [assistant_client.py](file:///E:/RAG/UpToSkills-RAG-Ingestion-Pipeline-Clean/prototype/assistant_qa/assistant_client.py) imports the existing backend orchestrator.
- **Safe Removal:** Deleting the `prototype/` directory removes all temporary UI code and prototype tests without modifying any `backend/` file.

---

## Security & Authentication Model

- Preserves Phase 8 fail-closed ownership checks (`TrustedAuthContext`).
- Never forges `TrustedAuthContext`, never trusts client-supplied user IDs, and never exposes `.env` secrets or API keys.
- `uploaded_documents` and `hybrid` scopes remain explicitly disabled in the UI until a production MongoDB/JWT `AuthProvider` exists to issue verified `TrustedAuthContext` tokens.
- Default scope queries the curated platform knowledge base (`uptoskills_kb_v0_4`, 68 records / 426 chunks) cleanly via `platform_knowledge_base` or `auto` (which fails closed if upload phrasing is detected).

---

## Conversation Memory Notice

Displayed messages are kept in **local Streamlit `st.session_state`** strictly for UI rendering. Every submitted question runs independently through the existing backend pipeline without persistent backend conversation memory.

---

## Launching the Prototype (PowerShell)

Run from the repository root (`E:\RAG\UpToSkills-RAG-Ingestion-Pipeline-Clean`):

```powershell
python -m streamlit run prototype/assistant_qa/app.py
```

Optional isolated dependency installation:

```powershell
pip install -r prototype/assistant_qa/requirements.txt
```

---

## Replacing `LocalAssistantAdapter` with `HttpAssistantAdapter` Later

Once a FastAPI/HTTP backend endpoint is deployed matching the `AssistantResponse` / `AnswerGenerationResult` JSON contract:

1. Expose:
   - `POST /api/v1/assistant/query` accepting `{"query", "requested_scope", "top_k"}` and returning `AnswerGenerationResult.to_dict()` / `AssistantResponse`.
   - `GET /api/v1/assistant/status` returning safe slot/provider status (`BackendStatusSnapshot`).
2. Start the prototype with environment variables:
   ```powershell
   $env:QA_PROTO_ADAPTER_MODE = "http"
   $env:QA_PROTO_HTTP_BASE_URL = "http://localhost:8000"
   python -m streamlit run prototype/assistant_qa/app.py
   ```
   Or select **HTTP API Client (Future Endpoint)** in the Streamlit sidebar.
3. The permanent React frontend can call those same HTTP endpoints using the exact same `AnswerGenerationResult` schema without any changes to the RAG engine.

---

## Running Focused Prototype Tests

```powershell
python -m pytest -p no:cacheprovider prototype/assistant_qa/tests/test_assistant_qa.py -v
```
