# Policy Q&A RAG v1

A cited Policy Q&A assistant over 20 synthetic HR, IT, Finance, and Facilities Markdown
policy docs in `data/policy_docs/*.md`. It uses `google-genai` and `chromadb` directly
(no LangChain): docs are chunked, embedded, and stored in ChromaDB; answers are generated
from retrieved chunks with exact `[chunk_id]` citations, and out-of-scope questions are
refused.

## Architecture

- `config.py` — `pydantic-settings` loads `.env`. `embed_model`, `llm_model`, and
  `llm_fallback_models` have non-empty defaults and are overridable; generation tries the
  primary model, then the fallback chain on 503/429/404 or exhausted transient retries.
- `chunker.py` — parses YAML frontmatter and splits docs into overlapping chunks with
  source/department/section metadata.
- `store.py` — embeds with `google-genai` and upserts/retrieves scored hits in persistent
  ChromaDB.
- `rag.py` — builds the grounded prompt, calls the candidate models, extracts citations,
  and refuses when no hits meet `min_score` or the model itself answers "I don't know"
  (citations are cleared for such refusals).
- `smoke_test.py` — ingests the corpus and runs 15 live questions (12 answerable, 3
  out-of-scope), logging each query, retrieved `(chunk_id, score)`, answer, and PASS/FAIL.
  Answerable questions must be non-refused, cite at least one chunk, and contain an
  expected keyword; out-of-scope questions must be refused.

## Setup

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

```powershell
uv sync
```

Create `.env` with `GEMINI_API_KEY=your-api-key`. Optional overrides include
`EMBED_MODEL`, `LLM_MODEL`, `LLM_FALLBACK_MODELS` (JSON array or comma-separated),
`CHROMA_DIR`, `DOCS_DIR`, `COLLECTION_NAME`, `TOP_K`, `MIN_SCORE`, `CHUNK_SIZE`, and
`CHUNK_OVERLAP`.

Commands:

```powershell
uv run python -m ruff check .
uv run python -m pytest -v
uv run python -m policy_qa_rag.smoke_test
```

The 21 unit tests are offline (Gemini/ChromaDB mocked) and all pass; they cover chunking,
configuration, retrieval, fallback/refusal handling, and smoke-test scoring. The smoke test
needs a valid API key and network access; its latest run finished **15/15 PASSED**, with
full output in `logs/smoke_test.log`.
