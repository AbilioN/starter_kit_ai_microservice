import json
import logging
import signal
import types

from pydantic import ValidationError

from .config import Settings
from .models import OpenAIRequest
from .openai_client import generate_reply
from .redis_client import RedisQueueClient

logger = logging.getLogger(__name__)

ERROR_REPLY = "Sorry, I encountered an error processing your request. Please try again later."

_shutdown_requested = False


def _handle_shutdown_signal(signum: int, frame: types.FrameType | None) -> None:
    global _shutdown_requested
    logger.info("shutdown signal received", extra={"signum": signum})
    _shutdown_requested = True


def install_signal_handlers() -> None:
    signal.signal(signal.SIGTERM, _handle_shutdown_signal)
    signal.signal(signal.SIGINT, _handle_shutdown_signal)


def handle_one(raw: str, settings: Settings, redis_client: RedisQueueClient) -> None:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        logger.error("malformed JSON on queue, dropping", extra={"raw": raw[:500]})
        return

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

    try:
        reply = generate_reply(request, settings)
        redis_client.push_response({
            "id": request.id,
            "chat_id": request.chat_id,
            "user_id": request.user_id,
            "response": reply,
        })
        logger.info("request processed", extra={"id": request.id, "chat_id": request.chat_id})
    except Exception:
        logger.exception("OpenAI call failed", extra={"id": request.id})
        redis_client.push_response({
            "id": request.id,
            "chat_id": request.chat_id,
            "user_id": request.user_id,
            "response": ERROR_REPLY,
        })


def run(settings: Settings, redis_client: RedisQueueClient) -> None:
    install_signal_handlers()
    logger.info(
        "worker starting",
        extra={"request_queue": settings.redis_request_queue, "response_queue": settings.redis_response_queue},
    )

    while not _shutdown_requested:
        raw = redis_client.pop_request(timeout=settings.brpop_timeout_seconds)
        if raw is None:
            continue
        handle_one(raw, settings, redis_client)

    logger.info("worker stopped")
