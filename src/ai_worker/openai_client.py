import logging

import openai
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from .config import Settings
from .models import OpenAIRequest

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
    necessary since `api_key` may differ per tenant (BYOK, resolved server-side
    by Laravel).
    """
    return openai.OpenAI(api_key=request.api_key or settings.openai_api_key)


def resolve_model(request: OpenAIRequest, settings: Settings) -> str:
    """Agent profile -> tenant BYOK default -> this worker's own .env."""
    return request.model or settings.openai_model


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
    message = complete(
        build_client(request, settings),
        resolve_model(request, settings),
        build_messages(request),
        settings,
    )

    return message.content or ""
