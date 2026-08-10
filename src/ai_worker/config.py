from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Global fallback — used only when a request payload carries no
    # tenant-specific BYOK override (see models.OpenAIRequest.api_key).
    openai_api_key: str
    openai_model: str = "gpt-4o-mini"

    redis_host: str = "redis"
    redis_port: int = 6379
    redis_password: str | None = None

    # Unprefixed literal Redis list names — must stay in sync with
    # ProcessOpenAIRequest.php / ListenOpenAIResponses.php on the Laravel
    # side. Laravel's app-name cache/queue prefix does not apply to these
    # (they're raw `Redis` facade calls, not routed through Laravel's
    # cache/queue abstractions).
    redis_request_queue: str = "openai_requests"
    redis_response_queue: str = "openai_responses"

    log_level: str = "INFO"

    openai_timeout_seconds: float = 30.0
    openai_max_retries: int = 3

    # Bounded BRPOP timeout (seconds) rather than an infinite block, so the
    # worker loop wakes up periodically to check for a shutdown signal
    # instead of ignoring SIGTERM until the next message arrives.
    brpop_timeout_seconds: int = 5


def load_settings() -> Settings:
    return Settings()
