# AGENTS.md — Policy Q&A RAG v1

## Source of Truth
- Follow `SPEC.md` strictly; implement one feature at a time without extra frameworks (no LangChain).
- Use `google-genai` (`gemini-embedding-001`, `gemini-3.8-flash`) and `chromadb` directly.

## Project Layout & Config
- Package lives at `src/policy_qa_rag/`; tests live at `tests/`.
- Load all config/secrets via `pydantic-settings` from `.env` (never hardcode keys).

## Commands (Windows)
- Sync deps: `uv sync`
- Lint: `.\.venv\Scripts\python.exe -m ruff check .`
- Test: `.\.venv\Scripts\python.exe -m pytest -v`