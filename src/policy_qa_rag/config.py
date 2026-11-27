from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )

    gemini_api_key: str = ""
    embed_model: str = "gemini-embedding-001"
    llm_model: str = "gemini-3.8-flash"
    chroma_dir: str = "chroma_db"
    docs_dir: str = "data/policy_docs"
    collection_name: str = "policy_docs"
    top_k: int = 3
    min_score: float = 0.68
    chunk_size: int = 400
    chunk_overlap: int = 80
