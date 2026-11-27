# Policy Q&A RAG v1

Cited Policy Q&A RAG assistant over `data/policy_docs/*.md` using `google-genai` and `chromadb` directly.

## Setup
```powershell
uv sync
copy .env.example .env
# Set GEMINI_API_KEY in .env
```

## Commands
```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pytest -v
```
