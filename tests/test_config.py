from pathlib import Path

import pytest

from policy_qa_rag.config import Settings

SETTINGS_ENV_VARS = (
    "GEMINI_API_KEY",
    "EMBED_MODEL",
    "LLM_MODEL",
    "LLM_FALLBACK_MODELS",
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
    assert isinstance(settings.embed_model, str)
    assert settings.embed_model
    assert isinstance(settings.llm_model, str)
    assert settings.llm_model
    assert isinstance(settings.llm_fallback_models, list)
    assert settings.llm_fallback_models
    assert all(isinstance(model, str) and model for model in settings.llm_fallback_models)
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
        "GEMINI_API_KEY=test-key\n"
        "EMBED_MODEL=custom-embed\n"
        "LLM_MODEL=custom-llm\n"
        'LLM_FALLBACK_MODELS=["fallback-a","fallback-b"]\n'
        "TOP_K=7\n"
        "UNRELATED_KEY=ignored\n",
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.gemini_api_key == "test-key"
    assert settings.embed_model == "custom-embed"
    assert settings.llm_model == "custom-llm"
    assert settings.llm_fallback_models == ["fallback-a", "fallback-b"]
    assert settings.top_k == 7
