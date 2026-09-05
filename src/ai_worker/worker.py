import contextlib
import json
import logging
import os
import signal
import threading
import types
from datetime import datetime, timezone

from pydantic import ValidationError

import httpx

from .agent_loop import run_turn
from .config import Settings
from .models import OpenAIRequest
from .provider_errors import TRANSIENT_REPLY, classify
from .redis_client import RedisQueueClient

logger = logging.getLogger(__name__)

# Kept as a name so the validation path below still reads clearly; the
# provider-failure path picks its reply from provider_errors.classify().
ERROR_REPLY = TRANSIENT_REPLY

_shutdown = threading.Event()

# Striped locks keeping replies for the SAME conversation in order.
#
# Without this, two messages sent quickly to the same agent could be handled by
# two threads and their replies pushed in completion order rather than send
# order — the second answer landing above the first in the transcript. Striping
# (rather than a lock per chat_id) keeps the memory bounded and needs no
# eviction; unrelated chats colliding on a stripe only lose a little
# parallelism, never correctness.
#
# LIMIT: this holds within ONE process. Running several worker containers
# against the same queue restores the possible reordering, because the lock is
# in-memory. Ordering across processes would need per-chat sharding of the
# queue or a distributed lock — see
# docs/07-queue-isolation-and-worker-concurrency.md.
_CHAT_LOCK_STRIPES = 64
_chat_locks = [threading.Lock() for _ in range(_CHAT_LOCK_STRIPES)]


def _chat_lock(chat_id: str | None):
    if not chat_id:
        # Nothing to order against — malformed payloads with no routing info.
        return contextlib.nullcontext()
    return _chat_locks[hash(chat_id) % _CHAT_LOCK_STRIPES]


def _handle_shutdown_signal(signum: int, frame: types.FrameType | None) -> None:
    logger.info("shutdown signal received", extra={"signum": signum})
    _shutdown.set()


def install_signal_handlers() -> None:
    signal.signal(signal.SIGTERM, _handle_shutdown_signal)
    signal.signal(signal.SIGINT, _handle_shutdown_signal)


def handle_one(
    raw: str,
    settings: Settings,
    redis_client: RedisQueueClient,
    http: httpx.Client | None = None,
) -> None:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        logger.error("malformed JSON on queue, dropping", extra={"raw": raw[:500]})
        return

    chat_id = data.get("chat_id") if isinstance(data, dict) else None

    with _chat_lock(chat_id):
        _handle_parsed(data, settings, redis_client, http)


def _handle_parsed(
    data,
    settings: Settings,
    redis_client: RedisQueueClient,
    http: httpx.Client | None = None,
) -> None:
    try:
        request = OpenAIRequest.model_validate(data)
    except ValidationError as exc:
        logger.error("invalid request payload", extra={"errors": exc.errors()})
        # Best-effort error reply if we at least have enough to route it —
        # otherwise there's nowhere useful to send an error to.
        if isinstance(data, dict) and all(k in data for k in ("id", "chat_id", "user_id")):
            redis_client.push_response({
                "id": data["id"],
                "chat_id": data["chat_id"],
                "user_id": data["user_id"],
                "response": ERROR_REPLY,
            })
        return

    # ONLY the provider call is inside this try, and that is load-bearing.
    # Delivery and bookkeeping are Redis, and a Redis exception reaching
    # classify() is wrong twice over: it is not a provider failure, and
    # redis-py exports a class literally named AuthenticationError, which the
    # name-based branch would read as the AI provider refusing this workspace.
    # A wrong REDIS_PASSWORD would have degraded the AI health check.
    try:
        # run_turn short-circuits to the pre-4.11 single call when the payload
        # carries no tools, so this is the same behaviour for every agent that
        # has none attached.
        reply = run_turn(request, settings, http or httpx.Client())
    except Exception as exc:
        # Two very different failures used to reach the person in the chat as
        # the same sentence. "Please try again later" is right for a timeout
        # and a lie for an exhausted credit balance — and the lie is what let a
        # real outage run for hours looking like a glitch, with every health
        # probe green because the plumbing was fine.
        outcome = classify(exc)

        logger.exception(
            "OpenAI call failed",
            extra={
                "id": request.id,
                "request_id": request.request_id,
                "tenant_id": request.tenant_id,
                "code": outcome.code,
                "unrecoverable": outcome.unrecoverable,
            },
        )

        if outcome.unrecoverable:
            redis_client.record_provider_error(request.tenant_id, {
                "code": outcome.code,
                "detail": outcome.detail,
                "at": datetime.now(timezone.utc).isoformat(),
            })

        redis_client.push_response({
            "id": request.id,
            "chat_id": request.chat_id,
            "user_id": request.user_id,
            "response": outcome.reply,
        })
        return

    redis_client.push_response({
        "id": request.id,
        "chat_id": request.chat_id,
        "user_id": request.user_id,
        "response": reply,
    })

    # A call that worked is the only honest all-clear for a previously recorded
    # unrecoverable failure — but it is bookkeeping, not delivery. In the same
    # try as the push above, one dropped socket on this DELETE fell into the
    # handler and pushed a SECOND, contradictory "try again later" into a chat
    # that had just been answered correctly; ProcessOpenAIResponse does not
    # dedupe on request id, so the user saw both. Wrapped the way
    # _heartbeat_loop already wraps its own write.
    try:
        redis_client.clear_provider_error(request.tenant_id)
    except Exception:
        logger.warning(
            "could not clear the provider-error flag",
            extra={"id": request.id, "tenant_id": request.tenant_id},
            exc_info=True,
        )

    logger.info(
        "request processed",
        extra={"id": request.id, "chat_id": request.chat_id, "request_id": request.request_id},
    )


def _consume_loop(
    name: str,
    settings: Settings,
    redis_client: RedisQueueClient,
    http: httpx.Client | None = None,
) -> None:
    """One consumer. Several of these run concurrently, each blocking on its own
    BRPOP against the same list — Redis hands each queued request to exactly one
    of them, so no dispatcher or work-splitting is needed."""
    logger.info("consumer started", extra={"consumer": name})

    while not _shutdown.is_set():
        try:
            raw = redis_client.pop_request(timeout=settings.brpop_timeout_seconds)
        except Exception:
            # A Redis blip must not silently kill a consumer and shrink the
            # pool for the rest of the process's life. Log, pause, reconnect on
            # the next iteration.
            logger.exception("failed to pop from request queue", extra={"consumer": name})
            _shutdown.wait(timeout=1.0)
            continue

        if raw is None:
            continue

        try:
            handle_one(raw, settings, redis_client, http)
        except Exception:
            # handle_one already handles the expected failures; this is the
            # last line of defence so one bad request cannot take a consumer
            # down with it.
            logger.exception("unhandled error while processing request", extra={"consumer": name})

    logger.info("consumer stopped", extra={"consumer": name})


def _heartbeat_loop(settings: Settings, redis_client: RedisQueueClient) -> None:
    """Refreshes the liveness key until shutdown.

    Its own thread rather than a tick inside the consumer loop: a consumer
    parked in a blocking OpenAI call would stop beating exactly when the worker
    is busiest, reporting an outage during peak load — the one moment a false
    alarm is most expensive.
    """
    payload_base = {"pid": os.getpid(), "concurrency": max(1, settings.worker_concurrency)}

    while not _shutdown.is_set():
        try:
            redis_client.write_heartbeat(
                {**payload_base, "at": datetime.now(timezone.utc).isoformat()}
            )
        except Exception:
            # A Redis blip must not kill the beacon thread; the key's TTL will
            # lapse and the readiness probe will say so, which is the correct
            # outcome anyway.
            logger.exception("failed to write heartbeat")

        _shutdown.wait(timeout=settings.heartbeat_interval_seconds)


def run(settings: Settings, redis_client: RedisQueueClient) -> None:
    install_signal_handlers()

    concurrency = max(1, settings.worker_concurrency)
    logger.info(
        "worker starting",
        extra={
            "request_queue": settings.redis_request_queue,
            "response_queue": settings.redis_response_queue,
            "concurrency": concurrency,
        },
    )

    # One keep-alive client for the whole process, shared by the consumers:
    # httpx.Client is thread-safe, and a fresh connection per tool call would
    # add a handshake to every lookup.
    http = httpx.Client(timeout=settings.tool_http_timeout)

    threads = [
        threading.Thread(
            target=_consume_loop,
            args=(f"consumer-{i + 1}", settings, redis_client, http),
            name=f"consumer-{i + 1}",
            daemon=True,
        )
        for i in range(concurrency)
    ]

    heartbeat = threading.Thread(
        target=_heartbeat_loop,
        args=(settings, redis_client),
        name="heartbeat",
        daemon=True,
    )

    for thread in threads:
        thread.start()

    heartbeat.start()

    # The main thread stays parked here so it remains the one receiving
    # signals; the consumers exit on their own once the event is set. Joining
    # (rather than returning immediately) means SIGTERM waits for in-flight
    # OpenAI calls to finish instead of dropping their replies on the floor.
    try:
        while not _shutdown.is_set():
            _shutdown.wait(timeout=1.0)
    except KeyboardInterrupt:
        _shutdown.set()

    for thread in threads:
        thread.join(timeout=settings.openai_timeout_seconds + settings.brpop_timeout_seconds + 5)

    heartbeat.join(timeout=settings.heartbeat_interval_seconds + 1)

    http.close()

    logger.info("worker stopped")
