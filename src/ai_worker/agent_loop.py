"""
The tool-calling turn loop (roadmap 4.11).

A turn is no longer one OpenAI call: the model may answer with `tool_calls`,
which this loop executes by calling back into Laravel over HTTP, appends, and
then asks the model again — up to a bounded number of rounds.

State is per turn, held in locals. Never on an instance: the worker runs
`WORKER_CONCURRENCY` consumer threads, and a budget on an attribute would leak
across turns and across tenants.
"""

import json
import logging
import time

import httpx

from . import text_tool_calls
from .config import Settings
from .models import OpenAIRequest
from .openai_client import build_client, build_messages, complete, resolve_model

logger = logging.getLogger(__name__)


class ToolTransportError(Exception):
    """Non-recoverable. Abandons the turn, and the caller sends ERROR_REPLY.

    Reserved for "the plumbing is broken": an expired grant, an unreachable
    backend. Letting the model handle one of those just burns tokens on a
    conversation that cannot succeed.
    """


def run_turn(request: OpenAIRequest, settings: Settings, http: httpx.Client) -> str:
    if not request.tools or request.tool_grant is None:
        # Exactly the pre-4.11 path.
        client = build_client(request, settings)
        return complete(
            client,
            resolve_model(request, settings, client),
            build_messages(request),
            settings,
        ).content or ""

    client = build_client(request, settings)
    model = resolve_model(request, settings, client)
    messages = build_messages(request)
    tools = [tool.model_dump() for tool in request.tools]

    calls_left = request.max_tool_calls
    deadline = time.monotonic() + settings.turn_budget_seconds

    # Whether ANY lookup actually returned this turn. It changes what the model
    # should be told when the budget runs out: "you have some of the picture"
    # and "you have none of it" are different instructions, and conflating them
    # is how a turn ends in a confident invention.
    any_tool_succeeded = False

    # Every call made this turn, as (name, arguments). A final reply that
    # restates one ("I prepared ```{...}```, confirm it on the card") is a
    # description of that call, not a request to make it again.
    made: set[tuple[str, str]] = set()

    for round_number in range(1, request.max_rounds + 1):
        reply = complete(client, model, messages, settings, tools=tools)
        calls = list(reply.tool_calls or [])

        if not calls:
            # A small local model sometimes writes the call as text instead
            # (see text_tool_calls). Recovered, it takes the same path as a
            # real call; otherwise the text is the reply.
            calls = [
                call for call in text_tool_calls.recover(reply.content, request.tools, round_number)
                if _signature(call) not in made
            ]
            if not calls:
                return reply.content or ""
            logger.warning(
                "recovered a tool call the model wrote as text",
                extra={"round": round_number, "tools": [c.function.name for c in calls], "request_id": request.request_id},
            )

        logger.info(
            "agent round requested tools",
            extra={
                "round": round_number,
                "tools": [call.function.name for call in calls],
                "request_id": request.request_id,
            },
        )

        # The text a model writes beside its calls ("let me check the
        # permissions first") is never shown to anyone, so it is not sent
        # back either. Sending it costs more than nothing: Ollama's qwen2.5
        # template renders an assistant turn as its content OR its calls,
        # never both, so with the text present the model's own history shows
        # it narrating and a tool result arriving from nowhere — and on
        # 2026-12-08 the 7B then started writing its calls as prose and JSON.
        messages.append(_assistant_message(calls))
        made.update(_signature(call) for call in calls)

        for call in calls:
            if calls_left <= 0 or time.monotonic() > deadline:
                # "Answer with what you have" is sound advice when something
                # was retrieved and dangerous when nothing was. Seen for real
                # on 2026-09-05: a slow local model spent the whole budget on
                # its FIRST completion, so the very first tool call was refused
                # here, and the model — told to answer with what it had —
                # cheerfully reported that the workspace had no custom fields.
                # It had three. A wrong answer delivered confidently is worse
                # than an error.
                messages.append(_tool_message(call.id, {
                    "ok": False,
                    "error": {
                        "code": "budget_exhausted",
                        "recoverable": True,
                        "message": (
                            "No further lookups are available; answer with what you have."
                            if any_tool_succeeded else
                            "No lookup could be performed, so you have no data for this "
                            "question. Say that you could not retrieve the information "
                            "and do not guess an answer."
                        ),
                    },
                }))
                continue

            calls_left -= 1
            outcome = _post_tool_call(http, request, call, settings)

            if not outcome.get("ok") and not outcome["error"].get("recoverable", True):
                raise ToolTransportError(outcome["error"]["code"])

            if outcome.get("ok"):
                any_tool_succeeded = True

            messages.append(_tool_message(call.id, outcome))

    # Rounds exhausted. One final call WITHOUT tools, so the model is forced to
    # produce prose instead of asking for a lookup we would have nothing to
    # answer with — otherwise a turn that used its last round on a tool call
    # returns no text at all, and the user sees a generic error for what was
    # actually a working conversation.
    return complete(client, model, messages, settings).content or ""


def _signature(call) -> tuple[str, str]:
    """A call's name and arguments, compared without key order or empty values."""
    try:
        arguments = json.loads(call.function.arguments or "{}")
    except ValueError:
        return call.function.name, call.function.arguments or ""
    if not isinstance(arguments, dict):
        return call.function.name, json.dumps(arguments, sort_keys=True)
    kept = {key: value for key, value in arguments.items() if value not in ("", None)}
    return call.function.name, json.dumps(kept, sort_keys=True, ensure_ascii=False)


def _assistant_message(calls: list) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.function.name, "arguments": call.function.arguments},
            }
            for call in calls
        ],
    }


def _tool_message(call_id: str, body: dict) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": json.dumps(body)}


def _post_tool_call(http: httpx.Client, request: OpenAIRequest, call, settings: Settings) -> dict:
    grant = request.tool_grant

    try:
        arguments = json.loads(call.function.arguments or "{}")
    except json.JSONDecodeError:
        # The model produced something that is not JSON. Recoverable: it gets
        # told, and can correct itself on the next round.
        return {
            "ok": False,
            "error": {
                "code": "validation_error",
                "recoverable": True,
                "message": "Arguments must be a JSON object.",
            },
        }

    try:
        response = http.post(
            grant.endpoint,
            json={"call_id": call.id, "name": call.function.name, "arguments": arguments},
            headers={
                "X-Agent-Worker-Key": settings.agent_tools_worker_key,
                "X-Agent-Grant": grant.token,
                # Shares the turn's id with Laravel, Horizon and this worker's
                # own lines, so one identifier ties the whole conversation
                # together. AssignRequestContext honours a valid inbound value.
                "X-Request-Id": request.request_id or "",
                "Accept": "application/json",
            },
            timeout=settings.tool_http_timeout,
        )
        body = response.json()
    except httpx.TimeoutException:
        return _abort("timeout", "The backend did not answer in time.")
    except (httpx.HTTPError, ValueError) as exc:
        # Connection-level failures and unparseable bodies only. A tool call is
        # NOT safely retryable in general: the server-side counter has already
        # incremented, and a future mutating tool would run twice.
        logger.warning("tool call transport failure", extra={"error": str(exc)})
        return _abort("transport_error", "The backend could not be reached.")

    if not isinstance(body, dict) or "ok" not in body:
        return _abort("transport_error", "The backend returned an unexpected response.")

    return body


def _abort(code: str, message: str) -> dict:
    return {"ok": False, "error": {"code": code, "recoverable": False, "message": message}}
