import json
import types

import httpx
import pytest

from ai_worker import agent_loop
from ai_worker.config import Settings
from ai_worker.models import OpenAIRequest


@pytest.fixture
def settings():
    return Settings(
        openai_api_key="sk-test",
        agent_tools_worker_key="worker-key",
        turn_budget_seconds=30.0,
    )


def _request(**overrides) -> OpenAIRequest:
    payload = {
        "id": "openai_1",
        "chat_id": "chat-1",
        "user_id": "user-1",
        "message": "how many users?",
        "timestamp": "2026-08-28T00:00:00Z",
        "request_id": "req-1",
        "tools": [{
            "type": "function",
            "function": {
                "name": "count_users",
                "description": "Count users.",
                "parameters": {"type": "object", "properties": {}},
            },
        }],
        "tool_grant": {
            "token": "a" * 64,
            "endpoint": "http://app/api/internal/agent/tool-call",
            "expires_at": "2026-08-28T00:05:00Z",
        },
    }
    payload.update(overrides)
    return OpenAIRequest.model_validate(payload)


def _tool_call(name="count_users", arguments="{}", call_id="call_1"):
    return types.SimpleNamespace(
        id=call_id,
        function=types.SimpleNamespace(name=name, arguments=arguments),
    )


def _message(content=None, tool_calls=None):
    return types.SimpleNamespace(content=content, tool_calls=tool_calls or [])


class FakeHttp:
    """Stands in for httpx.Client. Records what the loop sent."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append({"url": url, "json": json, "headers": headers})
        body = self._responses.pop(0)

        if isinstance(body, Exception):
            raise body

        return types.SimpleNamespace(json=lambda: body)


def test_an_agent_without_tools_takes_the_pre_4_11_path(settings, monkeypatch):
    # Not `tools=[]`: Laravel omits the key entirely, and the OpenAI call must
    # carry no `tools` parameter at all — an empty list is a different request.
    seen = {}

    def _complete(client, model, messages, settings, tools=None):
        seen["tools"] = tools
        return _message(content="plain answer")

    monkeypatch.setattr(agent_loop, "complete", _complete)
    monkeypatch.setattr(agent_loop, "build_client", lambda r, s: object())

    reply = agent_loop.run_turn(_request(tools=None, tool_grant=None), settings, FakeHttp([]))

    assert reply == "plain answer"
    assert seen["tools"] is None


def test_a_tool_call_is_executed_and_fed_back(settings, monkeypatch):
    rounds = [
        _message(tool_calls=[_tool_call()]),
        _message(content="You have 143 users."),
    ]
    captured_messages = []

    def _complete(client, model, messages, settings, tools=None):
        captured_messages.append(list(messages))
        return rounds.pop(0)

    monkeypatch.setattr(agent_loop, "complete", _complete)
    monkeypatch.setattr(agent_loop, "build_client", lambda r, s: object())

    http = FakeHttp([{"ok": True, "result": {"count": 143}, "row_count": 1, "truncated": False}])

    assert agent_loop.run_turn(_request(), settings, http) == "You have 143 users."

    # The credential and the turn's id travel on the callback.
    assert http.calls[0]["headers"]["X-Agent-Grant"] == "a" * 64
    assert http.calls[0]["headers"]["X-Agent-Worker-Key"] == "worker-key"
    assert http.calls[0]["headers"]["X-Request-Id"] == "req-1"

    # The tool result reached the model as a `tool` message, not as system text.
    second_round = captured_messages[1]
    assert second_round[-1]["role"] == "tool"
    assert json.loads(second_round[-1]["content"])["result"] == {"count": 143}


def test_a_non_recoverable_failure_aborts_the_turn(settings, monkeypatch):
    monkeypatch.setattr(agent_loop, "complete",
                        lambda *a, **k: _message(tool_calls=[_tool_call()]))
    monkeypatch.setattr(agent_loop, "build_client", lambda r, s: object())

    http = FakeHttp([{
        "ok": False,
        "error": {"code": "grant_invalid", "recoverable": False, "message": "gone"},
    }])

    with pytest.raises(agent_loop.ToolTransportError):
        agent_loop.run_turn(_request(), settings, http)


def test_a_recoverable_failure_is_handed_to_the_model(settings, monkeypatch):
    rounds = [
        _message(tool_calls=[_tool_call()]),
        _message(content="You do not have permission to see that."),
    ]
    seen = []

    def _complete(client, model, messages, settings, tools=None):
        seen.append(list(messages))
        return rounds.pop(0)

    monkeypatch.setattr(agent_loop, "complete", _complete)
    monkeypatch.setattr(agent_loop, "build_client", lambda r, s: object())

    http = FakeHttp([{
        "ok": False,
        "error": {"code": "permission_denied", "recoverable": True, "message": "no access"},
    }])

    reply = agent_loop.run_turn(_request(), settings, http)

    assert reply == "You do not have permission to see that."
    assert json.loads(seen[1][-1]["content"])["error"]["code"] == "permission_denied"


def test_the_last_round_ends_with_a_tool_less_call(settings, monkeypatch):
    # Without this, a model that asks for a tool on the final permitted round
    # leaves the turn with no text at all — and the user sees a generic error
    # for what was actually a working conversation.
    tools_per_call = []

    def _complete(client, model, messages, settings, tools=None):
        tools_per_call.append(tools)
        if tools is None:
            return _message(content="Here is what I found.")
        return _message(tool_calls=[_tool_call(call_id=f"call_{len(tools_per_call)}")])

    monkeypatch.setattr(agent_loop, "complete", _complete)
    monkeypatch.setattr(agent_loop, "build_client", lambda r, s: object())

    http = FakeHttp([{"ok": True, "result": {"count": 1}, "row_count": 1, "truncated": False}] * 3)

    reply = agent_loop.run_turn(_request(max_rounds=2), settings, http)

    assert reply == "Here is what I found."
    assert tools_per_call[-1] is None, "the final call must omit tools"
    assert len(tools_per_call) == 3, "two tool rounds, then one tool-less"


def test_the_call_budget_stops_further_lookups(settings, monkeypatch):
    rounds = [
        _message(tool_calls=[_tool_call(call_id="c1"), _tool_call(call_id="c2")]),
        _message(content="done"),
    ]
    seen = []

    def _complete(client, model, messages, settings, tools=None):
        seen.append(list(messages))
        return rounds.pop(0)

    monkeypatch.setattr(agent_loop, "complete", _complete)
    monkeypatch.setattr(agent_loop, "build_client", lambda r, s: object())

    http = FakeHttp([{"ok": True, "result": {"count": 1}, "row_count": 1, "truncated": False}])

    assert agent_loop.run_turn(_request(max_tool_calls=1), settings, http) == "done"

    # Only one call left the worker; the second was answered locally so the
    # model is told to wrap up rather than silently getting nothing back.
    assert len(http.calls) == 1
    assert json.loads(seen[1][-1]["content"])["error"]["code"] == "budget_exhausted"


def test_a_timeout_aborts_rather_than_retrying(settings, monkeypatch):
    # A tool call is not safely retryable: the server-side counter has already
    # incremented, and a future mutating tool would run twice.
    monkeypatch.setattr(agent_loop, "complete",
                        lambda *a, **k: _message(tool_calls=[_tool_call()]))
    monkeypatch.setattr(agent_loop, "build_client", lambda r, s: object())

    http = FakeHttp([httpx.TimeoutException("too slow")])

    with pytest.raises(agent_loop.ToolTransportError):
        agent_loop.run_turn(_request(), settings, http)

    assert len(http.calls) == 1


def test_malformed_model_arguments_are_recoverable(settings, monkeypatch):
    rounds = [
        _message(tool_calls=[_tool_call(arguments="{not json")]),
        _message(content="Let me try again."),
    ]
    seen = []

    def _complete(client, model, messages, settings, tools=None):
        seen.append(list(messages))
        return rounds.pop(0)

    monkeypatch.setattr(agent_loop, "complete", _complete)
    monkeypatch.setattr(agent_loop, "build_client", lambda r, s: object())

    http = FakeHttp([])

    assert agent_loop.run_turn(_request(), settings, http) == "Let me try again."
    assert http.calls == [], "nothing should reach the backend"
    assert json.loads(seen[1][-1]["content"])["error"]["code"] == "validation_error"


def test_a_call_written_as_text_is_executed_like_a_real_one(settings, monkeypatch):
    # qwen2.5 7B, 2026-12-08: the reply was the literal text get_help("roles").
    help_tool = {
        "type": "function",
        "function": {
            "name": "get_help",
            "description": "Help.",
            "parameters": {"type": "object", "properties": {"topic": {"type": "string"}}},
        },
    }
    rounds = [
        _message(content='get_help("roles")'),
        _message(content="Go to Management > Roles."),
    ]
    captured = []

    def _complete(client, model, messages, settings, tools=None):
        captured.append(list(messages))
        return rounds.pop(0)

    monkeypatch.setattr(agent_loop, "complete", _complete)
    monkeypatch.setattr(agent_loop, "build_client", lambda r, s: object())
    http = FakeHttp([{"ok": True, "result": {"text": "Roles live under Management."}, "row_count": 1, "truncated": False}])

    reply = agent_loop.run_turn(_request(tools=[help_tool]), settings, http)

    assert reply == "Go to Management > Roles."
    assert http.calls[0]["json"]["name"] == "get_help"
    assert http.calls[0]["json"]["arguments"] == {"topic": "roles"}
    # The history the model sees next round holds a real call, not the text.
    assistant = captured[1][-2]
    assert assistant["content"] is None
    assert assistant["tool_calls"][0]["function"]["name"] == "get_help"


def _role_tool():
    return {
        "type": "function",
        "function": {
            "name": "create_role",
            "description": "Prepare a role.",
            "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        },
    }


def test_the_text_beside_a_tool_call_is_not_sent_back(settings, monkeypatch):
    # Ollama's qwen2.5 template renders content OR tool calls: with the text
    # present the model saw itself narrating, never calling.
    rounds = [
        _message(content="Let me count them first.", tool_calls=[_tool_call()]),
        _message(content="You have 143 users."),
    ]
    captured = []

    def _complete(client, model, messages, settings, tools=None):
        captured.append(list(messages))
        return rounds.pop(0)

    monkeypatch.setattr(agent_loop, "complete", _complete)
    monkeypatch.setattr(agent_loop, "build_client", lambda r, s: object())
    http = FakeHttp([{"ok": True, "result": {"count": 143}, "row_count": 1, "truncated": False}])

    agent_loop.run_turn(_request(), settings, http)

    assistant = captured[1][-2]
    assert assistant["content"] is None
    assert assistant["tool_calls"][0]["function"]["name"] == "count_users"


def test_a_reply_restating_a_call_already_made_is_the_reply(settings, monkeypatch):
    restated = 'Preparei `create_role`:\n```json\n{"name": "Leitor"}\n```\nConfirme no cartão.'
    rounds = [
        _message(tool_calls=[_tool_call("create_role", '{"name": "Leitor"}')]),
        _message(content=restated),
    ]
    monkeypatch.setattr(agent_loop, "complete", lambda c, m, msgs, s, tools=None: rounds.pop(0))
    monkeypatch.setattr(agent_loop, "build_client", lambda r, s: object())
    http = FakeHttp([{"ok": True, "result": {"status": "awaiting_confirmation"}, "row_count": 1, "truncated": False}])

    reply = agent_loop.run_turn(_request(tools=[_role_tool()]), settings, http)

    assert reply == restated
    assert len(http.calls) == 1


def test_a_call_written_as_json_in_prose_runs_and_the_model_answers_again(settings, monkeypatch):
    rounds = [
        _message(content='Vou chamar `create_role`.\n```json\n{"name": "Leitor"}\n```\nConfirme no cartão.'),
        _message(content="Preparei o papel Leitor: confirme no cartão abaixo."),
    ]
    monkeypatch.setattr(agent_loop, "complete", lambda c, m, msgs, s, tools=None: rounds.pop(0))
    monkeypatch.setattr(agent_loop, "build_client", lambda r, s: object())
    http = FakeHttp([{"ok": True, "result": {"status": "awaiting_confirmation"}, "row_count": 1, "truncated": False}])

    reply = agent_loop.run_turn(_request(tools=[_role_tool()]), settings, http)

    assert reply == "Preparei o papel Leitor: confirme no cartão abaixo."
    assert http.calls[0]["json"]["arguments"] == {"name": "Leitor"}
