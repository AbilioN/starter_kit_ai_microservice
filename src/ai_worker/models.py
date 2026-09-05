from typing import Literal

from pydantic import BaseModel, ConfigDict


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ToolFunction(BaseModel):
    name: str
    description: str
    parameters: dict


class ToolSpec(BaseModel):
    """One entry of the OpenAI `tools` array, built server-side from the
    tenant's catalogue. Passed through verbatim — this worker never edits,
    filters or adds to it."""

    type: Literal["function"] = "function"
    function: ToolFunction


class ToolGrant(BaseModel):
    """The one-turn credential. An opaque token plus where to spend it.

    Deliberately carries no claims: the tenant, the actor and this turn's
    tool allowlist all live server-side. This worker cannot read them, and
    therefore cannot be talked into changing them."""

    token: str
    endpoint: str
    expires_at: str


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

    # An OpenAI-compatible endpoint for THIS tenant, so a workspace can be
    # pointed at a self-hosted model without the worker knowing anything about
    # it. Same fallback chain as the two above: request -> this worker's .env
    # -> the SDK's default.
    base_url: str | None = None

    # Used to build a default system prompt when no explicit
    # system_prompt override is set.
    assistant_name: str | None = None
    assistant_description: str | None = None

    history: list[HistoryMessage] = []

    # --- Agent tools (roadmap 4.11) -------------------------------------
    #
    # ABSENT, not empty, when this agent has no tools — Laravel omits the key
    # entirely. The distinction is load-bearing: `tools=[]` is not the same
    # request to the OpenAI API as no `tools` parameter at all, and "no tools"
    # must reproduce today's behaviour exactly.
    tools: list[ToolSpec] | None = None
    tool_grant: ToolGrant | None = None

    # Sent by Laravel rather than configured here, so the two sides cannot
    # drift. Defaults match config/agent_tools.php.
    max_tool_calls: int = 6
    max_rounds: int = 3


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
