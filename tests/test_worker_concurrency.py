"""Covers the behaviour added when the worker stopped being a single serial
loop: requests for different chats must be processed in parallel, requests for
the SAME chat must still be answered in order, and shutdown must be clean."""

import json
import threading
import time

import pytest

from ai_worker import worker
from ai_worker.config import Settings


class FakeRedisClient:
    """Serves a fixed set of requests to the consumers, then blocks like a real
    BRPOP would (returning None on timeout) so the loops keep spinning."""

    def __init__(self, raws: list[str]):
        self._raws = list(raws)
        self._pop_lock = threading.Lock()
        self.pushed: list[dict] = []
        self._push_lock = threading.Lock()
        self.provider_errors: list[dict] = []
        self.provider_errors_cleared = 0

    def pop_request(self, timeout: int) -> str | None:
        with self._pop_lock:
            if self._raws:
                return self._raws.pop(0)
        time.sleep(0.01)
        return None

    def push_response(self, payload: dict) -> None:
        with self._push_lock:
            self.pushed.append(payload)

    # Part of the RedisQueueClient contract since 2026-09-05: the worker records
    # an unrecoverable provider refusal so the Laravel health check can see a
    # billing outage, and clears it on the next success.
    def record_provider_error(self, tenant_id, payload: dict) -> None:
        with self._push_lock:
            self.provider_errors.append({**payload, "_tenant": tenant_id})

    def clear_provider_error(self, tenant_id) -> None:
        with self._push_lock:
            self.provider_errors_cleared += 1


@pytest.fixture(autouse=True)
def _reset_shutdown():
    worker._shutdown.clear()
    yield
    worker._shutdown.set()


@pytest.fixture
def settings() -> Settings:
    return Settings(openai_api_key="sk-test", worker_concurrency=4, brpop_timeout_seconds=1)


def _raw(id_: str, chat_id: str) -> str:
    return json.dumps({
        "id": id_,
        "chat_id": chat_id,
        "user_id": "user-1",
        "message": "hello",
        "timestamp": "2026-08-11T00:00:00Z",
    })


def _run_until(redis_client, settings, expected: int, timeout: float = 10.0):
    threads = [
        threading.Thread(
            target=worker._consume_loop,
            args=(f"c{i}", settings, redis_client, None),
            daemon=True,
        )
        for i in range(settings.worker_concurrency)
    ]
    for t in threads:
        t.start()

    deadline = time.time() + timeout
    while len(redis_client.pushed) < expected and time.time() < deadline:
        time.sleep(0.02)

    worker._shutdown.set()
    for t in threads:
        t.join(timeout=5)


def test_different_chats_are_processed_in_parallel(settings, monkeypatch):
    """Four 0.5s calls across four different chats must finish in roughly the
    time of ONE of them, not four. Serially this took ~2s — that serialisation
    is exactly what blocked one tenant behind another."""
    def _slow_reply(request, settings, http):
        time.sleep(0.5)
        return f"reply to {request.id}"

    monkeypatch.setattr(worker, "run_turn", _slow_reply)

    redis_client = FakeRedisClient([_raw(f"req-{i}", f"chat-{i}") for i in range(4)])

    start = time.time()
    _run_until(redis_client, settings, expected=4)
    elapsed = time.time() - start

    assert len(redis_client.pushed) == 4
    # Serial would be >= 2.0s; generous ceiling to stay stable on a loaded CI box.
    assert elapsed < 1.5, f"took {elapsed:.2f}s — consumers are not running in parallel"


def test_same_chat_replies_keep_their_order(settings, monkeypatch):
    """Two messages in one conversation must be answered in send order even
    though several consumers are free to pick them up."""
    def _reply(request, settings, http):
        # The first message is deliberately the slow one: without per-chat
        # serialisation the second reply would overtake it.
        time.sleep(0.4 if request.id == "req-a" else 0.05)
        return f"reply to {request.id}"

    monkeypatch.setattr(worker, "run_turn", _reply)

    redis_client = FakeRedisClient([_raw("req-a", "chat-x"), _raw("req-b", "chat-x")])

    _run_until(redis_client, settings, expected=2)

    assert [p["id"] for p in redis_client.pushed] == ["req-a", "req-b"]


def test_a_failing_request_does_not_kill_the_consumer(settings, monkeypatch):
    """One poisoned request must not shrink the consumer pool for the rest of
    the process's life."""
    calls: list[str] = []

    def _sometimes_explode(request, settings, http):
        calls.append(request.id)
        if request.id == "req-bad":
            raise RuntimeError("boom")
        return "ok"

    monkeypatch.setattr(worker, "run_turn", _sometimes_explode)

    redis_client = FakeRedisClient([_raw("req-bad", "chat-1"), _raw("req-good", "chat-2")])

    _run_until(redis_client, settings, expected=2)

    ids = {p["id"] for p in redis_client.pushed}
    assert ids == {"req-bad", "req-good"}
    bad = next(p for p in redis_client.pushed if p["id"] == "req-bad")
    assert bad["response"] == worker.ERROR_REPLY


def test_redis_failure_does_not_kill_the_consumer(settings, monkeypatch):
    """A Redis blip on pop must be survived, not silently drop a consumer."""
    state = {"calls": 0}

    class FlakyRedis(FakeRedisClient):
        def pop_request(self, timeout: int):
            state["calls"] += 1
            if state["calls"] == 1:
                raise ConnectionError("redis went away")
            return super().pop_request(timeout)

    monkeypatch.setattr(worker, "run_turn", lambda request, settings, http: "ok")

    redis_client = FlakyRedis([_raw("req-1", "chat-1")])
    settings_one = settings.model_copy(update={"worker_concurrency": 1})

    _run_until(redis_client, settings_one, expected=1)

    assert [p["id"] for p in redis_client.pushed] == ["req-1"]


def test_shutdown_stops_every_consumer(settings, monkeypatch):
    monkeypatch.setattr(worker, "run_turn", lambda request, settings, http: "ok")

    redis_client = FakeRedisClient([])
    threads = [
        threading.Thread(target=worker._consume_loop, args=(f"c{i}", settings, redis_client, None), daemon=True)
        for i in range(settings.worker_concurrency)
    ]
    for t in threads:
        t.start()

    time.sleep(0.1)
    worker._shutdown.set()

    for t in threads:
        t.join(timeout=5)
        assert not t.is_alive(), "consumer ignored the shutdown event"
