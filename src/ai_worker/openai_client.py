import logging
import time

import openai
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from .config import Settings
from .models import OpenAIRequest
from .provider_errors import MissingCredential

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."

_RETRYABLE_ERRORS = (
    openai.APIConnectionError,
    openai.RateLimitError,
    openai.APITimeoutError,
)


def _build_system_prompt(request: OpenAIRequest) -> str:
    # When the agent has tools, Laravel has already composed persona + tool
    # block into system_prompt, so this returns it whole. The name/description
    # fallback below therefore only fires for tool-less agents — which is why
    # Laravel applies its own copy of it before composing (see
    # ProcessOpenAIRequest::composeSystemPrompt).
    if request.system_prompt:
        return request.system_prompt
    if request.assistant_name:
        return f"You are {request.assistant_name}. {request.assistant_description or ''}".strip()
    return DEFAULT_SYSTEM_PROMPT


def build_messages(request: OpenAIRequest) -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": _build_system_prompt(request)}]
    messages.extend(h.model_dump() for h in request.history)
    messages.append({"role": "user", "content": request.message})
    return messages


def build_client(request: OpenAIRequest, settings: Settings) -> openai.OpenAI:
    """
    A fresh client per request rather than one global client — cheap, and
    necessary since `api_key` AND the endpoint may differ per tenant (BYOK,
    resolved server-side by Laravel).

    The base URL is what makes the provider swappable: any OpenAI-compatible
    server — Ollama and llama.cpp locally, vLLM or a paid API in production —
    is reached through this same client, with the tool loop and retry policy
    untouched.

    ## The endpoint and the credential are ONE decision

    A per-request `base_url` names a host chosen by the tenant, which this
    platform does not control. The platform's own key must therefore never
    travel there: if whoever chose the endpoint did not also supply a key, that
    endpoint gets a placeholder and nothing else. Falling through to
    `settings.openai_api_key` would hand the key every other tenant's traffic
    bills to — in an `Authorization: Bearer` header, with no log line anywhere —
    to a server named in one tenant's own configuration row.

    The placeholder exists because a local server needs no credential and most
    reject a missing one anyway. It is substituted only when an endpoint was
    actually chosen. Against api.openai.com an absent key still fails at
    construction, immediately, rather than shipping the system prompt and ten
    messages of history to OpenAI before being rejected — and rather than
    recording that rejection as the provider refusing this workspace.

    `max_retries=0` is not a policy change. Retries belong to the `Retrying`
    block in `complete()`, and the SDK's own default of 2 multiplied with it:
    the documented `OPENAI_MAX_RETRIES=3` really meant up to nine HTTP
    attempts, and "drop the retries when running locally" could not do what it
    said while the SDK was quietly retrying underneath.
    """
    base_url = request.base_url or settings.openai_base_url

    if request.base_url:
        api_key = request.api_key or "not-needed"
    else:
        api_key = request.api_key or settings.openai_api_key

        if not api_key:
            if settings.openai_base_url:
                api_key = "not-needed"
            else:
                # The only remaining destination is api.openai.com and it
                # cannot be called. Refusing here keeps the prompt off the
                # wire; the SDK accepts an empty string quite happily and
                # would have sent it.
                raise MissingCredential(
                    "No API key is configured, and no local endpoint to use "
                    "instead. Set OPENAI_API_KEY or OPENAI_BASE_URL."
                )

    return openai.OpenAI(
        api_key=api_key,
        base_url=base_url or None,
        max_retries=0,
    )


# Per endpoint: which model names it serves, and when that was last asked.
# Module-level and shared by every consumer thread on purpose: it is a cache
# of a fact about an endpoint, not turn state. A race costs one extra listing.
_served_models: dict[str, tuple[float, frozenset[str]]] = {}
SERVED_MODELS_TTL_SECONDS = 300.0


def served_models(client: openai.OpenAI) -> frozenset[str] | None:
    """
    The model names this endpoint answers to, or None when it cannot say.

    Cached per base_url for a few minutes: the list changes when an operator
    pulls a model, not per message. Ollama names a model `name:latest` and
    answers to the bare `name` too, so both spellings are included.
    """
    now = time.monotonic()

    try:
        key = str(client.base_url)
        cached = _served_models.get(key)

        if cached and now - cached[0] < SERVED_MODELS_TTL_SECONDS:
            return cached[1]

        ids = [model.id for model in client.models.list(timeout=5)]
    except Exception as exc:  # noqa: BLE001 - any failure means "cannot say"
        logger.warning("could not list the endpoint's models", extra={"error": str(exc)})
        return None

    names = frozenset(ids) | frozenset(i.removesuffix(":latest") for i in ids)
    _served_models[key] = (now, names)
    return names


def resolve_model(
    request: OpenAIRequest,
    settings: Settings,
    client: openai.OpenAI | None = None,
) -> str:
    """
    Agent profile -> tenant BYOK default -> this worker's own .env.

    OPENAI_MODEL_OVERRIDE replaces the result when the endpoint cannot serve
    it: model names belong to an endpoint, so a profile pinned to
    `gpt-4o-mini` cannot be served by a local Ollama whatever the operator
    intended. Off by default, so production keeps the per-agent choice.

    Given the client, the override applies ONLY to a model the endpoint does
    not serve. That is what lets one local Ollama run the panel helper on a 7B
    model while every other agent, pinned to an OpenAI name, falls back to the
    3B — and what keeps an operator's deliberate choice of a local model from
    being silently swapped. When the endpoint cannot list its models, the
    override wins as before.
    """
    wanted = request.model or settings.openai_model

    if not settings.openai_model_override:
        return wanted

    if client is not None and wanted:
        served = served_models(client)
        if served is not None and wanted in served:
            return wanted

    return settings.openai_model_override


def complete(
    client: openai.OpenAI,
    model: str,
    messages: list[dict],
    settings: Settings,
    tools: list[dict] | None = None,
):
    """
    One OpenAI round, with retries, returning the whole message.

    `tools` is OMITTED from the call when None rather than sent as null or as
    an empty list: an empty list is not the same request, and "this agent has
    no tools" must reproduce the pre-4.11 behaviour byte for byte.
    """
    kwargs: dict = {
        "model": model,
        "messages": messages,
        "timeout": settings.openai_timeout_seconds,
    }

    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"

    retrying = Retrying(
        reraise=True,
        stop=stop_after_attempt(settings.openai_max_retries),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(_RETRYABLE_ERRORS),
    )

    response = retrying(client.chat.completions.create, **kwargs)
    return response.choices[0].message


def generate_reply(request: OpenAIRequest, settings: Settings) -> str:
    """The no-tools path. Unchanged behaviour, and the only path taken when an
    agent has no tools attached."""
    client = build_client(request, settings)
    message = complete(
        client,
        resolve_model(request, settings, client),
        build_messages(request),
        settings,
    )

    return message.content or ""
