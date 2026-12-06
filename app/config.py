
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # Automatically reads values from the .env file
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore"
    )

    openai_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    cache_size: int = 256
    max_text_chars: int = 20000
    semantic_weight: float = 0.3

@lru_cache
def get_settings() -> Settings:
    return Settings()