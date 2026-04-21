"""
Application settings loaded from environment variables / .env file.

Uses pydantic-settings so every field is validated at start-up.
Override in tests via:

    from app.config import get_settings
    app.dependency_overrides[get_settings] = lambda: Settings(llama_server_url="http://mock")
"""
from functools import lru_cache

from pydantic import AnyHttpUrl, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # --- llama-server --------------------------------------------------------
    llama_server_url: AnyHttpUrl = Field(
        default="http://127.0.0.1:8080/v1/chat/completions",
        description="Full URL of the llama-server OpenAI-compatible endpoint.",
    )
    llama_model: str = Field(
        default="qwen3-8b",
        description="Model name forwarded to llama-server in the `model` field.",
    )
    llama_http_timeout: float = Field(
        default=120.0,
        ge=1.0,
        description="Seconds to wait for a llama-server response before timing out.",
    )

    # --- chat defaults -------------------------------------------------------
    default_system_prompt: str = Field(
        default=(
            "You are a helpful assistant. "
            "Answer clearly and concisely. "
            "Provide step-by-step explanations only when the user explicitly asks "
            "for them or when they are necessary."
        ),
        description="System prompt injected into every chat request unless overridden.",
    )

    # --- app -----------------------------------------------------------------
    app_env: str = Field(default="development", description="development | production")
    log_level: str = Field(default="INFO", description="Python logging level.")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    return Settings()
