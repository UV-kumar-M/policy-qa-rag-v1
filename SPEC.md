# SPEC: Policy Q&A RAG v1 (`policy-qa-rag-v1`)

## 1. Objective
Build a cited Policy Q&A RAG assistant over `data/policy_docs/*.md` using `google-genai` and `chromadb` directly (no LangChain).

## 2. Project Identity & Stack
- Project name (`pyproject.toml`): `policy-qa-rag-v1`
- Python package: `src/policy_qa_rag/` (replace all `ai_project_skeleton` references)
- Python 3.12, `uv`, `pydantic-settings`, `google-genai`, `chromadb`, `pytest`, `ruff`
- Model selection is configurable via `.env` (`pydantic-settings`): `embed_model`, `llm_model`, and `llm_fallback_models` have sensible non-empty defaults, so users can swap or prioritize Gemini models without code changes.
- Secrets & config via `pydantic-settings` from `.env` (no secrets in code).

## 3. Modules & Contracts (`src/policy_qa_rag/`)
1. **`config.py`**:
   - `Settings(BaseSettings)` loading from `.env` (`extra="ignore"`).
   - Fields: `gemini_api_key: str = ""`, `embed_model`, `llm_model`, `llm_fallback_models: list[str]`, `chroma_dir: str = "chroma_db"`, `docs_dir: str = "data/policy_docs"`, `collection_name: str = "policy_docs"`, `top_k: int = 3`, `min_score: float = 0.68`, `chunk_size: int = 400`, `chunk_overlap: int = 80`. All three model fields have non-empty defaults and are overridable from `.env`.
2. **`chunker.py`**:
   - `parse_frontmatter(text: str) -> tuple[dict[str, str], str]`: extracts `department` and `section` from YAML frontmatter and returns `(metadata, body)`.
   - `chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]`: splits text into overlapping chunks.
   - `load_and_chunk_docs(docs_dir: Path | str, chunk_size: int, chunk_overlap: int) -> list[dict]`: returns `{id: "<stem>_chunk_<idx>", text: str, metadata: {source, department, section, chunk_index}}`.
3. **`store.py`**:
   - Uses `google-genai` (`embed_content`) and `chromadb.PersistentClient` with `metadata={"hnsw:space": "cosine"}`.
   - `ingest(docs_dir=..., settings=...) -> int`: loads/chunks docs, embeds in batches, upserts into ChromaDB, returns chunk count.
   - `retrieve(query: str, k: int | None = None, where: dict | None = None, min_score: float | None = None, settings=...) -> list[dict]`: computes `score = round(1.0 - distance, 4)`, filters `score >= min_score`, returns sorted hits `{chunk_id, score, metadata, text}`.
4. **`rag.py`**:
   - `answer(query: str, k: int | None = None, where: dict | None = None, min_score: float | None = None, settings=...) -> dict`: returns `{answer: str, citations: list[str], hits: list[dict], refused: bool}`.
   - If `hits` is empty, return `refused=True` with `"I don't know — no policy documents scored high enough to answer this question."`.
   - Otherwise prompt the ordered, deduplicated candidate models `[llm_model, *llm_fallback_models]` to answer **only** from retrieved chunks and cite exact `[chunk_id]` tags; extract cited IDs into `citations`. Retry transient 5xx/429 errors per model with 2s/4s backoff, log and move to the next fallback on 503/429/404, and re-raise on non-retryable 4xx errors or once all candidates fail.
5. **`smoke_test.py`**:
   - Runs 15 questions (12 answerable across HR, IT, Finance, Facilities + 3 unanswerable out-of-scope questions).
   - Logs query, retrieved `(chunk_id, score)`, answer, and `PASS`/`FAIL` to stdout and `logs/smoke_test.log`, ending with `Summary: X/15 PASSED`.

## 4. Acceptance Criteria
- Zero leftover references to `ai_project_skeleton` in `pyproject.toml`, `src/`, `tests/`, or `AGENTS.md`.
- `.\.venv\Scripts\python.exe -m ruff check .` passes with 0 errors.
- `.\.venv\Scripts\python.exe -m pytest -v` passes >= 11 offline unit tests (mocked Gemini/Chroma).
- Live `smoke_test.py` achieves >= 11/15 pass rate.
- No single-model lock-in: `embed_model`, `llm_model`, and `llm_fallback_models` are `.env`-configurable with non-empty defaults.