import pytest
from pydantic import ValidationError

from ai_worker.models import HistoryMessage, OpenAIRequest, OpenAIResponse


def _base_payload(**overrides) -> dict:
    payload = {
        "id": "openai_abc123",
        "chat_id": "chat-uuid",
        "user_id": "user-uuid",
        "message": "hello",
        "timestamp": "2026-08-08T00:00:00Z",
    }
    payload.update(overrides)
    return payload


def test_request_parses_with_only_required_fields():
    request = OpenAIRequest.model_validate(_base_payload())

    assert request.id == "openai_abc123"
    assert request.tenant_id is None
    assert request.api_key is None
    assert request.model is None
    assert request.system_prompt is None
    assert request.history == []


def test_request_parses_full_byok_payload():
    request = OpenAIRequest.model_validate(_base_payload(
        tenant_id="tenant-a",
        api_key="sk-tenant-key",
        model="gpt-4o",
        system_prompt="You are a pirate.",
        assistant_name="AI Assistant",
        assistant_description="General purpose",
        history=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello!"}],
    ))

    assert request.api_key == "sk-tenant-key"
    assert request.model == "gpt-4o"
    assert request.history == [
        HistoryMessage(role="user", content="hi"),
        HistoryMessage(role="assistant", content="hello!"),
    ]


def test_request_ignores_unknown_fields_for_forward_compatibility():
    request = OpenAIRequest.model_validate(_base_payload(some_future_field="whatever"))

    assert request.id == "openai_abc123"


def test_request_missing_required_field_raises():
    payload = _base_payload()
    del payload["chat_id"]

    with pytest.raises(ValidationError):
        OpenAIRequest.model_validate(payload)


def test_response_round_trip():
    response = OpenAIResponse(id="openai_abc123", chat_id="chat-uuid", user_id="user-uuid", response="hi there")

    assert response.model_dump() == {
        "id": "openai_abc123",
        "chat_id": "chat-uuid",
        "user_id": "user-uuid",
        "response": "hi there",
    }
