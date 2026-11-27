"""Configuration loaded from .env via pydantic-settings."""

import json

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        enable_decoding=False,
    )

    gemini_api_key: str = ""
    embed_model: str = "gemini-embedding-001"
    llm_model: str = "gemini-3.6-flash"
    llm_fallback_models: list[str] = Field(
        default_factory=lambda: ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
    )
    chroma_dir: str = "chroma_db"
    docs_dir: str = "data/policy_docs"
    collection_name: str = "policy_docs"
    top_k: int = 3
    min_score: float = 0.68
    chunk_size: int = 400
    chunk_overlap: int = 80

    @field_validator("llm_fallback_models", mode="before")
    @classmethod
    def _parse_fallback_models(cls, value: object) -> object:
        """Accept a JSON array or comma-separated model IDs from ``.env``."""
        if not isinstance(value, str):
            return value
        text = value.strip()
        if text.startswith("["):
            return json.loads(text)
        return [model.strip() for model in text.split(",") if model.strip()]
