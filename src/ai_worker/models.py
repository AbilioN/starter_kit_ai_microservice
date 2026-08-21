from typing import Literal

from pydantic import BaseModel, ConfigDict


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class OpenAIRequest(BaseModel):
    """
    Mirrors the $requestData array built by ProcessOpenAIRequest::handle()
    in starter_kit_backend. Keep both sides in sync manually — there's no
    shared schema registry between the two repos.
    """

    # Forward-compatible: a future Laravel-side field we don't know about
    # yet shouldn't break parsing of otherwise-valid requests.
    model_config = ConfigDict(extra="ignore")

    id: str
    chat_id: str
    user_id: str
    message: str
    tenant_id: str | None = None
    timestamp: str

    # The HTTP request that started this, carried through Laravel's queue so
    # the chat message and the reply it eventually produces share one id in
    # the logs across all three processes. Optional: console-dispatched jobs
    # have no originating request.
    request_id: str | None = None
    status: str = "pending"

    # BYOK overrides, resolved server-side by Laravel from
    # infrastructure_providers (type=ai) — all nullable, fall back to this
    # worker's own .env defaults when absent.
    api_key: str | None = None
    model: str | None = None
    system_prompt: str | None = None

    # Used to build a default system prompt when no explicit
    # system_prompt override is set.
    assistant_name: str | None = None
    assistant_description: str | None = None

    history: list[HistoryMessage] = []


class OpenAIResponse(BaseModel):
    """
    Mirrors what ListenOpenAIResponses::checkForResponses() validates on
    the Laravel side (requires id/chat_id/user_id, reads `response` as the
    reply text).
    """

    id: str
    chat_id: str
    user_id: str
    response: str
