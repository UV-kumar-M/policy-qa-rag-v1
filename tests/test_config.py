from pathlib import Path

import pytest

from policy_qa_rag.config import Settings

SETTINGS_ENV_VARS = (
    "GEMINI_API_KEY",
    "EMBED_MODEL",
    "LLM_MODEL",
    "CHROMA_DIR",
    "DOCS_DIR",
    "COLLECTION_NAME",
    "TOP_K",
    "MIN_SCORE",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
)


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in SETTINGS_ENV_VARS:
        monkeypatch.delenv(name, raising=False)

    settings = Settings(_env_file=None)

    assert settings.gemini_api_key == ""
    assert settings.embed_model == "gemini-embedding-001"
    assert settings.llm_model == "gemini-3.8-flash"
    assert settings.chroma_dir == "chroma_db"
    assert settings.docs_dir == "data/policy_docs"
    assert settings.collection_name == "policy_docs"
    assert settings.top_k == 3
    assert settings.min_score == 0.68
    assert settings.chunk_size == 400
    assert settings.chunk_overlap == 80


def test_settings_load_from_dotenv_and_ignore_unknown_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in SETTINGS_ENV_VARS:
        monkeypatch.delenv(name, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=test-key\nEMBED_MODEL=custom-embed\nTOP_K=7\nUNRELATED_KEY=ignored\n",
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.gemini_api_key == "test-key"
    assert settings.embed_model == "custom-embed"
    assert settings.top_k == 7
    assert settings.llm_model == "gemini-3.8-flash"
