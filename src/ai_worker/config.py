from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Global fallback — used only when a request payload carries no
    # tenant-specific BYOK override (see models.OpenAIRequest.api_key).
    #
    # Optional since 2026-09-05: a worker pointed at a local model has no
    # credential to supply, and requiring one would mean inventing a fake
    # value in .env just to get the process to boot.
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    # Where the OpenAI-compatible API lives. None means api.openai.com.
    #
    # This one line is what lets the whole agent run against a model on this
    # machine. Ollama, llama.cpp's server, vLLM and LM Studio all speak
    # /v1/chat/completions INCLUDING tool calling, so the SDK, the retry
    # policy, the tool loop and the grant flow are all unchanged — only the
    # host differs.
    #
    # It is the same call the routing feature already made: a local optimiser
    # is the default so a freshly cloned kit routes with no key and no bill,
    # and the paid provider is an adapter behind the same interface. Paying a
    # per-token bill to develop against is a bad trade, and it is a worse one
    # when the thing being developed is a tool loop that retries.
    openai_base_url: str | None = None

    # Forces every turn onto one model, ignoring the per-agent and per-tenant
    # choices Laravel resolved.
    #
    # A development escape hatch, off by default, and it exists because of a
    # real asymmetry rather than a preference: model NAMES are namespaced by
    # endpoint. An agent profile pinned to `gpt-4o-mini` is meaningful against
    # api.openai.com and meaningless against an Ollama that has one 3B pulled,
    # so honouring it there guarantees a 404 on every turn. The alternative is
    # editing every agent profile in the landlord to develop locally and
    # editing them all back afterwards.
    #
    # Deliberately NOT tied to openai_base_url being set: a self-hosted
    # endpoint in production may well serve the exact model names the profiles
    # ask for, and silently overriding an operator's per-agent choice would be
    # the worse surprise.
    openai_model_override: str | None = None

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

    # "plain" (default) appends the caller's extras as key=value to a readable
    # line; "json" emits one JSON object per line, matching the Laravel side's
    # `json` log channel. Use json wherever logs are collected rather than read
    # by eye.
    log_format: str = "plain"

    openai_timeout_seconds: float = 30.0
    openai_max_retries: int = 3

    # Bounded BRPOP timeout (seconds) rather than an infinite block, so the
    # worker loop wakes up periodically to check for a shutdown signal
    # instead of ignoring SIGTERM until the next message arrives.
    brpop_timeout_seconds: int = 5

    # How many requests this worker handles at once.
    #
    # This used to be effectively 1: a single loop that popped a request, made
    # a blocking OpenAI call taking seconds, then popped the next one. Since
    # `openai_requests` is a single list shared by EVERY tenant, that meant one
    # tenant's slow completion blocked all the others behind it.
    #
    # Threads (not asyncio) because the OpenAI and redis-py clients used here
    # are both synchronous, and the work is entirely I/O-bound waiting on the
    # OpenAI API — the GIL is released for the duration of those calls.
    #
    # Raising this consumes proportionally more OpenAI rate limit. Note that
    # tenants with their own BYOK key draw on their own quota, so the ceiling
    # that matters is the global fallback key's.
    worker_concurrency: int = 4

    # Liveness beacon read by the Laravel side's readiness probe
    # (GET /api/health/ready -> CheckSystemHealthUseCase::checkAiBus).
    #
    # Without it, a dead worker and an idle one look identical from outside:
    # both leave `openai_requests` sitting still. Queue depth only tells the
    # two apart once requests have already piled up, i.e. once tenants are
    # already waiting.
    #
    # The key is written with a TTL, so it disappears on its own when this
    # process stops — no shutdown hook to forget, and a SIGKILL is reported
    # just as reliably as a clean exit. Keep the TTL comfortably above the
    # interval so a slow tick does not read as an outage.
    heartbeat_key: str = "ai_worker:heartbeat"

    # Set when a provider call fails in a way that will not fix itself (no
    # credits, bad key) and DELETED on the next success, so the key means "the
    # last call was unrecoverable" rather than "one once was". Read by the
    # Laravel health check — a cross-repo contract, like the heartbeat above:
    # renaming it on one side silently blinds the other.
    #
    # The TTL is only a backstop for the case where somebody fixes the billing
    # out of band and no traffic arrives to clear the key.
    provider_error_key: str = "ai_worker:provider_error"
    provider_error_ttl_seconds: int = 86400
    heartbeat_interval_seconds: int = 10
    heartbeat_ttl_seconds: int = 45

    # --- Agent tools (roadmap 4.11) -------------------------------------
    #
    # The shared secret presented on every tool callback. Must match
    # starter_kit_backend's AGENT_TOOLS_WORKER_KEY exactly. Empty on both
    # sides is the shipped default: Laravel then sends no `tools` key, this
    # worker takes the no-tools path, and a turn is byte-identical to one
    # from before agent tools existed.
    agent_tools_worker_key: str = ""

    # Wall-clock ceiling for one turn. A budget counted only in calls does
    # not bound a turn whose tools are each slow.
    turn_budget_seconds: float = 90.0

    # Per tool call. Deliberately short: the backend query behind it is a
    # local round trip, so anything near this is a symptom rather than a
    # slow answer worth waiting for.
    tool_http_timeout: float = 10.0


def load_settings() -> Settings:
    return Settings()
