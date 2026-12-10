"""Application configuration loaded from environment variables."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the Night Watch FastAPI service."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    groq_api_key: str = ""
    llm_chain: str = (
        "groq:openai/gpt-oss-120b,"
        "groq:qwen/qwen3.8-27b,"
        "groq:openai/gpt-oss-20b,"
        "gemini:gemini-3.5-flash-lite,"
        "gemini:gemini-3.6-flash,"
        "gemini:gemini-3.8-flash,"
        "gemini:gemini-4-hydrogen"
    )
    llm_total_timeout_s: float = 6.5
    llm_attempt_timeout_s: float = 3.0
    llm_cooldown_s: float = 60.0
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"

    @property
    def parsed_llm_chain(self) -> list[tuple[str, str]]:
        """Parse comma-separated `provider:model_id` entries into pairs."""
        chain: list[tuple[str, str]] = []
        for raw_entry in self.llm_chain.split(","):
            entry = raw_entry.strip()
            if not entry or ":" not in entry:
                continue
            provider, model_id = entry.split(":", 1)
            provider = provider.strip()
            model_id = model_id.strip()
            if provider and model_id:
                chain.append((provider, model_id))
        return chain


settings = Settings()
