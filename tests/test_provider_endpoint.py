"""
Which credential goes to which endpoint.

The base_url change made the provider swappable, and with it made it possible
to send this platform's own OpenAI key to a host named in a tenant's own
configuration row. These are the tests that stop that coming back.
"""

import pytest

from ai_worker.config import Settings
from ai_worker.models import OpenAIRequest
from ai_worker.openai_client import build_client, resolve_model
from ai_worker.provider_errors import MissingCredential, classify


def _request(**overrides) -> OpenAIRequest:
    payload = {
        "id": "openai_1",
        "chat_id": "chat-1",
        "user_id": "user-1",
        "message": "hello",
        "timestamp": "2026-09-05T00:00:00Z",
    }
    payload.update(overrides)
    return OpenAIRequest.model_validate(payload)


# _env_file=None or these read the developer's real .env and assert nothing.
def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_the_platform_key_never_travels_to_a_tenants_own_endpoint():
    """The one that matters.

    A self-hosted OpenAI-compatible server needs no credential, so a tenant
    configuring `base_url` and no key is the NATURAL shape — and falling
    through to the global key would put the credential every other tenant's
    traffic bills to in an Authorization header aimed at a host this platform
    does not control."""
    client = build_client(
        _request(base_url="https://llm.customer-a.example/v1"),
        _settings(openai_api_key="sk-the-platforms-real-key"),
    )

    assert "sk-the-platforms-real-key" not in str(client.api_key)
    assert client.api_key == "not-needed"


def test_a_tenant_that_brings_its_own_key_still_uses_it():
    client = build_client(
        _request(base_url="https://llm.customer-a.example/v1", api_key="sk-tenant-a"),
        _settings(openai_api_key="sk-the-platforms-real-key"),
    )

    assert client.api_key == "sk-tenant-a"


def test_the_platform_key_is_still_used_for_the_platforms_own_endpoint():
    client = build_client(_request(), _settings(openai_api_key="sk-the-platforms-real-key"))

    assert client.api_key == "sk-the-platforms-real-key"
    assert "openai.com" in str(client.base_url)


def test_a_missing_key_against_openai_fails_loudly_instead_of_sending_the_prompt():
    """Substituting a placeholder here would make every message a real request
    to api.openai.com carrying the system prompt and ten messages of history
    before being rejected — content leaving a machine whose operator believed
    it was running locally — and the 401 would then be recorded as the provider
    refusing this workspace."""
    with pytest.raises(MissingCredential):
        build_client(_request(), _settings(openai_api_key=""))


def test_a_worker_with_no_key_is_reported_as_unrecoverable_not_as_a_blip():
    # Otherwise the chat says "please try again later" forever and readiness
    # stays green, for a worker nobody ever gave a credential to.
    outcome = classify(MissingCredential("No API key is configured"))

    assert outcome.unrecoverable is True
    assert outcome.code == "missing_api_key"


def test_a_worker_configured_for_a_local_model_needs_no_key():
    client = build_client(
        _request(),
        _settings(openai_api_key="", openai_base_url="http://ollama:11434/v1"),
    )

    assert client.api_key == "not-needed"
    assert "ollama" in str(client.base_url)


def test_retries_are_owned_by_one_place_only():
    """tenacity wraps the call in complete(); the SDK retried underneath it, so
    OPENAI_MAX_RETRIES=3 really meant up to nine HTTP attempts and "drop the
    retries when running locally" could not do what it said."""
    client = build_client(_request(), _settings(openai_api_key="sk-x"))

    assert client.max_retries == 0


def test_the_model_override_wins_so_a_local_endpoint_is_not_asked_for_gpt_4o():
    # Every seeded agent profile pins an OpenAI model name, and a model name
    # belongs to an endpoint — without this a local Ollama is asked for
    # gpt-4o-mini and 404s on every turn.
    assert resolve_model(
        _request(model="gpt-4o-mini"),
        _settings(openai_model_override="qwen2.5-3b-local"),
    ) == "qwen2.5-3b-local"


class _ListingClient:
    """Stands in for openai.OpenAI: only what served_models() touches."""

    def __init__(self, ids, base_url="http://ollama:11434/v1/", fail=False):
        self.base_url = base_url
        self.calls = 0
        self._ids = ids
        self._fail = fail
        outer = self

        class _Models:
            def list(self, timeout=None):
                outer.calls += 1
                if outer._fail:
                    raise RuntimeError("connection refused")
                return [type("M", (), {"id": i})() for i in outer._ids]

        self.models = _Models()


@pytest.fixture(autouse=True)
def _clear_served_models_cache():
    from ai_worker import openai_client

    openai_client._served_models.clear()
    yield
    openai_client._served_models.clear()


def test_the_override_keeps_a_model_the_endpoint_serves():
    # One local Ollama, two agents: the panel helper asks for the 7B it serves,
    # every other agent asks for gpt-4o-mini, which it does not. Only the
    # second must be replaced.
    client = _ListingClient(["qwen2.5-7b-local:latest", "qwen2.5-3b-local:latest"])
    settings = _settings(openai_model_override="qwen2.5-3b-local")

    assert resolve_model(_request(model="qwen2.5-7b-local"), settings, client) == "qwen2.5-7b-local"
    assert resolve_model(_request(model="gpt-4o-mini"), settings, client) == "qwen2.5-3b-local"


def test_the_endpoints_model_list_is_asked_once_per_endpoint():
    client = _ListingClient(["qwen2.5-7b-local:latest"])
    settings = _settings(openai_model_override="qwen2.5-3b-local")

    for _ in range(3):
        resolve_model(_request(model="qwen2.5-7b-local"), settings, client)

    assert client.calls == 1


def test_when_the_endpoint_cannot_list_its_models_the_override_wins():
    client = _ListingClient([], fail=True)
    settings = _settings(openai_model_override="qwen2.5-3b-local")

    assert resolve_model(_request(model="qwen2.5-7b-local"), settings, client) == "qwen2.5-3b-local"


def test_without_an_override_the_endpoint_is_never_asked():
    client = _ListingClient(["anything"])

    assert resolve_model(_request(model="gpt-4o-mini"), _settings(), client) == "gpt-4o-mini"
    assert client.calls == 0
