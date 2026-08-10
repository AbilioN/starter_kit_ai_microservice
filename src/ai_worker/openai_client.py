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
    if request.system_prompt:
        return request.system_prompt
    if request.assistant_name:
        return f"You are {request.assistant_name}. {request.assistant_description or ''}".strip()
    return DEFAULT_SYSTEM_PROMPT


def _build_messages(request: OpenAIRequest) -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": _build_system_prompt(request)}]
    messages.extend(h.model_dump() for h in request.history)
    messages.append({"role": "user", "content": request.message})
    return messages


def _call_openai(client: openai.OpenAI, model: str, messages: list[dict], timeout: float, max_retries: int) -> str:
    retrying = Retrying(
        reraise=True,
        stop=stop_after_attempt(max_retries),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(_RETRYABLE_ERRORS),
    )
    response = retrying(client.chat.completions.create, model=model, messages=messages, timeout=timeout)
    return response.choices[0].message.content or ""


def generate_reply(request: OpenAIRequest, settings: Settings) -> str:
    """
    Constructs a fresh OpenAI client per request rather than reusing one
    global client — cheap, and necessary since `api_key` may differ per
    tenant (BYOK, resolved server-side by Laravel).
    """
    api_key = request.api_key or settings.openai_api_key
    model = request.model or settings.openai_model
    messages = _build_messages(request)

    client = openai.OpenAI(api_key=api_key)

    return _call_openai(client, model, messages, settings.openai_timeout_seconds, settings.openai_max_retries)
