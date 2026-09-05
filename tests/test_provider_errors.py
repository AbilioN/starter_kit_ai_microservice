import json

import pytest

from ai_worker import worker
from ai_worker.config import Settings
from ai_worker.provider_errors import TRANSIENT_REPLY, UNRECOVERABLE_REPLY, classify


class FakeRedisClient:
    def __init__(self):
        self.pushed: list[dict] = []
        self.provider_errors: list[dict] = []
        self.provider_errors_cleared = 0
        self.cleared: list = []

    def push_response(self, payload: dict) -> None:
        self.pushed.append(payload)

    def record_provider_error(self, tenant_id, payload: dict) -> None:
        self.provider_errors.append({**payload, "_tenant": tenant_id})

    def clear_provider_error(self, tenant_id) -> None:
        self.provider_errors_cleared += 1
        self.cleared.append(tenant_id)


@pytest.fixture
def settings() -> Settings:
    return Settings(openai_api_key="sk-global-fallback")


def _raw(**overrides) -> str:
    payload = {
        "id": "openai_1",
        "chat_id": "chat-1",
        "user_id": "user-1",
        "message": "hello",
        "timestamp": "2026-09-05T00:00:00Z",
    }
    payload.update(overrides)
    return json.dumps(payload)


# The real shape, copied from the worker log on the day the account ran dry.
CREDITS_EXHAUSTED = (
    "Error code: 429 - {'error': {'message': 'You have no credits remaining. "
    "Add credits to continue using the API at "
    "https://platform.openai.com/settings/organization/billing/.', "
    "'type': 'insufficient_quota', 'param': None, 'code': 'credit_balance_exhausted'}}"
)


class RateLimitError(Exception):
    pass


class AuthenticationError(Exception):
    pass


class APITimeoutError(Exception):
    pass


def test_an_exhausted_credit_balance_is_not_something_to_retry():
    outcome = classify(RateLimitError(CREDITS_EXHAUSTED))

    assert outcome.unrecoverable is True
    assert outcome.code == "credit_balance_exhausted"
    # The specific thing that was wrong before: telling somebody to try again
    # when trying again can never work.
    assert "try again" not in outcome.reply.lower()
    assert outcome.reply == UNRECOVERABLE_REPLY


def test_a_bad_key_is_not_something_to_retry_either():
    assert classify(AuthenticationError("Incorrect API key provided")).unrecoverable is True


def test_a_timeout_still_says_try_again():
    # Erring towards transient is deliberate. A misclassified blip costs one
    # unnecessary alert; calling every blip unrecoverable would page people
    # until they stopped reading the pages.
    outcome = classify(APITimeoutError("Request timed out."))

    assert outcome.unrecoverable is False
    assert outcome.reply == TRANSIENT_REPLY


def test_an_unrecoverable_failure_is_recorded_so_the_health_check_can_see_it(settings, monkeypatch):
    redis_client = FakeRedisClient()

    def _fail(request, settings, http):
        raise RateLimitError(CREDITS_EXHAUSTED)

    monkeypatch.setattr(worker, "run_turn", _fail)
    worker.handle_one(_raw(), settings, redis_client)

    # Without this the outage is invisible: queues drain, the worker answers in
    # milliseconds, the heartbeat stays fresh, and every probe reads healthy
    # while every reply is an error.
    assert len(redis_client.provider_errors) == 1
    assert redis_client.provider_errors[0]["code"] == "credit_balance_exhausted"
    assert redis_client.pushed[0]["response"] == UNRECOVERABLE_REPLY


def test_a_transient_failure_is_not_recorded(settings, monkeypatch):
    redis_client = FakeRedisClient()

    def _fail(request, settings, http):
        raise APITimeoutError("Request timed out.")

    monkeypatch.setattr(worker, "run_turn", _fail)
    worker.handle_one(_raw(), settings, redis_client)

    assert redis_client.provider_errors == []
    assert redis_client.pushed[0]["response"] == TRANSIENT_REPLY


def test_a_successful_call_is_the_all_clear(settings, monkeypatch):
    # The key means "the last call failed", not "one once did" — which is what
    # makes it safe to degrade on, and what stops somebody having to silence
    # the alert by hand after topping the account up.
    redis_client = FakeRedisClient()
    monkeypatch.setattr(worker, "run_turn", lambda request, settings, http: "the reply")

    worker.handle_one(_raw(), settings, redis_client)

    assert redis_client.provider_errors_cleared == 1


def test_a_model_override_wins_over_the_agent_profiles_choice():
    # Model names belong to an endpoint: a profile pinned to gpt-4o-mini is
    # meaningful against api.openai.com and unservable by a local Ollama, so
    # honouring it there would 404 every turn.
    from ai_worker.models import OpenAIRequest
    from ai_worker.openai_client import resolve_model

    request = OpenAIRequest(
        id="1", chat_id="c", user_id="u", message="hi",
        timestamp="2026-09-05T00:00:00Z", model="gpt-4o-mini",
    )

    # _env_file=None so the developer's own .env cannot decide the outcome.
    # It could: Settings reads .env by default, and this test passed until the
    # moment a real OPENAI_MODEL_OVERRIDE was set on this machine.
    without = Settings(_env_file=None, openai_api_key="k")
    assert resolve_model(request, without) == "gpt-4o-mini"

    with_override = Settings(_env_file=None, openai_api_key="k", openai_model_override="qwen2.5:3b")
    assert resolve_model(request, with_override) == "qwen2.5:3b"


def test_the_base_url_reaches_the_client():
    from ai_worker.models import OpenAIRequest
    from ai_worker.openai_client import build_client

    request = OpenAIRequest(
        id="1", chat_id="c", user_id="u", message="hi",
        timestamp="2026-09-05T00:00:00Z",
    )

    client = build_client(request, Settings(_env_file=None, openai_api_key="", openai_base_url="http://ollama:11434/v1"))
    assert "ollama:11434" in str(client.base_url)

    # A per-tenant endpoint wins, which is what lets one workspace run against
    # its own hosted model while the rest use the default.
    request.base_url = "http://tenant-model:8000/v1"
    assert "tenant-model:8000" in str(build_client(request, Settings(_env_file=None, openai_api_key="")).base_url)


def test_a_credential_never_survives_into_the_recorded_detail():
    """`detail` is written to Redis and read back by operators, and reached an
    UNAUTHENTICATED health endpoint verbatim until this existed. OpenAI's own
    401 body quotes the key as a prefix plus its last four characters."""
    outcome = classify(AuthenticationError(
        "Error code: 401 - {'error': {'message': 'Incorrect API key provided: "
        "sk-proj-Ab9xYz1234. You can find your API key at ...', "
        "'code': 'invalid_api_key'}} in organization org-abc123"
    ))

    assert "sk-proj-Ab9xYz1234" not in outcome.detail
    assert "org-abc123" not in outcome.detail
    assert "[redacted]" in outcome.detail
    # Still diagnosable — the code is what an operator acts on.
    assert outcome.code == "invalid_api_key"


def test_prose_quoting_a_billing_code_is_not_a_billing_outage():
    """The provider's own `code` field decides. Scanning the whole body read a
    400 validation error as an exhausted credit balance, then reported it under
    a code matching none of the four anybody would grep for."""
    outcome = classify(RateLimitError(
        "Error code: 400 - {'error': {'message': \"Invalid value for 'content': "
        "insufficient_quota\", 'code': 'invalid_value'}}"
    ))

    assert outcome.unrecoverable is False
    assert outcome.code == "invalid_value"


def test_one_tenants_success_does_not_clear_another_tenants_outage(settings, monkeypatch):
    """The failure is per tenant — BYOK key, own endpoint — and `openai_requests`
    is ONE list drained by four threads. Clearing globally meant any healthy
    tenant erased a broken tenant's outage within milliseconds, so the
    five-minute health sweep would essentially never see it."""
    redis_client = FakeRedisClient()

    def _only_tenant_a_fails(request, settings, http):
        if request.tenant_id == "tenant-a":
            raise RateLimitError(CREDITS_EXHAUSTED)
        return "fine"

    monkeypatch.setattr(worker, "run_turn", _only_tenant_a_fails)

    worker.handle_one(_raw(id="r1", tenant_id="tenant-a"), settings, redis_client)
    worker.handle_one(_raw(id="r2", tenant_id="tenant-b"), settings, redis_client)

    assert redis_client.provider_errors[0]["_tenant"] == "tenant-a"
    # B's success clears B, and only B.
    assert redis_client.cleared == ["tenant-b"]


def test_a_redis_blip_on_the_all_clear_does_not_answer_the_user_twice(settings, monkeypatch):
    """The DELETE is bookkeeping, not delivery. Inside the same try it turned
    one dropped socket into a second, contradictory "try again later" pushed
    into a chat that had just been answered correctly — and Laravel does not
    dedupe on request id, so the user saw both."""
    redis_client = FakeRedisClient()

    def _boom(tenant_id):
        raise ConnectionError("redis went away")

    monkeypatch.setattr(worker, "run_turn", lambda request, settings, http: "the real answer")
    monkeypatch.setattr(redis_client, "clear_provider_error", _boom)

    worker.handle_one(_raw(), settings, redis_client)

    assert len(redis_client.pushed) == 1
    assert redis_client.pushed[0]["response"] == "the real answer"
