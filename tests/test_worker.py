import json

import pytest

from ai_worker import worker
from ai_worker.config import Settings
from ai_worker.models import OpenAIRequest


class FakeRedisClient:
    def __init__(self):
        self.pushed: list[dict] = []
        self.provider_errors: list[dict] = []
        self.provider_errors_cleared = 0

    def push_response(self, payload: dict) -> None:
        self.pushed.append(payload)

    # Part of the RedisQueueClient contract since 2026-09-05: the worker records
    # an unrecoverable provider refusal so the Laravel health check can see a
    # billing outage, and clears it on the next success. Recorded rather than
    # ignored, so a test can assert which of the two happened.
    def record_provider_error(self, tenant_id, payload: dict) -> None:
        self.provider_errors.append({**payload, "_tenant": tenant_id})

    def clear_provider_error(self, tenant_id) -> None:
        self.provider_errors_cleared += 1


@pytest.fixture
def settings() -> Settings:
    return Settings(openai_api_key="sk-global-fallback")


def _valid_raw(**overrides) -> str:
    payload = {
        "id": "openai_1",
        "chat_id": "chat-1",
        "user_id": "user-1",
        "message": "hello",
        "timestamp": "2026-08-08T00:00:00Z",
    }
    payload.update(overrides)
    return json.dumps(payload)


def test_valid_request_pushes_generated_reply(settings, monkeypatch):
    redis_client = FakeRedisClient()
    monkeypatch.setattr(worker, "run_turn", lambda request, settings, http: "the reply")

    worker.handle_one(_valid_raw(), settings, redis_client)

    assert redis_client.pushed == [
        {"id": "openai_1", "chat_id": "chat-1", "user_id": "user-1", "response": "the reply"}
    ]


def test_malformed_json_is_dropped_without_crashing(settings):
    redis_client = FakeRedisClient()

    worker.handle_one("{not json", settings, redis_client)

    assert redis_client.pushed == []


def test_missing_required_field_with_routing_info_still_gets_error_reply(settings):
    redis_client = FakeRedisClient()
    raw = json.dumps({"id": "openai_1", "chat_id": "chat-1", "user_id": "user-1"})  # no `message`/`timestamp`

    worker.handle_one(raw, settings, redis_client)

    assert redis_client.pushed == [
        {"id": "openai_1", "chat_id": "chat-1", "user_id": "user-1", "response": worker.ERROR_REPLY}
    ]


def test_missing_id_is_dropped_silently(settings):
    redis_client = FakeRedisClient()
    raw = json.dumps({"chat_id": "chat-1", "user_id": "user-1", "message": "hi"})

    worker.handle_one(raw, settings, redis_client)

    assert redis_client.pushed == []


def test_openai_failure_pushes_error_reply_instead_of_crashing(settings, monkeypatch):
    redis_client = FakeRedisClient()

    def _raise(request, settings, http):
        raise RuntimeError("boom")

    monkeypatch.setattr(worker, "run_turn", _raise)

    worker.handle_one(_valid_raw(), settings, redis_client)

    assert redis_client.pushed == [
        {"id": "openai_1", "chat_id": "chat-1", "user_id": "user-1", "response": worker.ERROR_REPLY}
    ]


def test_byok_fields_are_passed_through_to_run_turn(settings, monkeypatch):
    redis_client = FakeRedisClient()
    captured: dict = {}

    def _capture(request: OpenAIRequest, settings, http):
        captured["api_key"] = request.api_key
        captured["model"] = request.model
        return "ok"

    monkeypatch.setattr(worker, "run_turn", _capture)

    raw = _valid_raw(api_key="sk-tenant-key", model="gpt-4o")
    worker.handle_one(raw, settings, redis_client)

    assert captured == {"api_key": "sk-tenant-key", "model": "gpt-4o"}


def test_history_is_parsed_in_order():
    from ai_worker.openai_client import build_messages

    request = OpenAIRequest.model_validate({
        "id": "openai_1",
        "chat_id": "chat-1",
        "user_id": "user-1",
        "message": "current message",
        "timestamp": "2026-08-08T00:00:00Z",
        "assistant_name": "AI Assistant",
        "assistant_description": "General purpose",
        "history": [
            {"role": "user", "content": "first turn"},
            {"role": "assistant", "content": "first reply"},
        ],
    })

    messages = build_messages(request)

    assert messages[0]["role"] == "system"
    assert "AI Assistant" in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": "first turn"}
    assert messages[2] == {"role": "assistant", "content": "first reply"}
    assert messages[3] == {"role": "user", "content": "current message"}
