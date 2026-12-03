from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    model_config = {"env_prefix": "INFERGY_", "env_file": ".env"}

    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/infergy"
    redis_url: str = "redis://localhost:6379/0"

    workos_api_key: str = ""
    workos_client_id: str = ""

    openai_api_key: str = ""
    anthropic_api_key: str = ""
    gemini_api_key: str = ""

    electricity_maps_api_key: str = ""
    watttime_username: str = ""
    watttime_password: str = ""

    api_key_prefix: str = "inf_live_"
    api_key_test_prefix: str = "inf_test_"

    cors_origins: list[str] = ["http://localhost:3000"]

    environment: str = "development"
    debug: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
