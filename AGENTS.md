# AGENTS.md
- Package manager: `uv` (`uv sync`, `uv run python -m pytest`).
- Layout: `src/ai_skeleton/` for source, `tests/` for tests.
- Secrets: Load via `Settings` (`pydantic-settings`) from `.env` or environment; never hardcode keys.
- Quality gates: Run `uv run python -m ruff check .` and `uv run python -m pytest` before committing.