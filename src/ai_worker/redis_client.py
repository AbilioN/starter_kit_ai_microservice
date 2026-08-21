import json
import logging

import redis

from .config import Settings

logger = logging.getLogger(__name__)


class RedisQueueClient:
    """
    Thin wrapper around the two raw Redis lists Laravel and this worker
    share. Laravel LPUSHes onto `openai_requests` and RPOPs from
    `openai_responses` (see ProcessOpenAIRequest.php / ListenOpenAIResponses.php)
    — that's LPUSH+RPOP, i.e. FIFO. To preserve that same FIFO ordering on
    the request side, this worker must pop with BRPOP (not BLPOP, which
    would process newest-first) and must push responses with LPUSH so
    Laravel's RPOP sees them in the order they were produced.
    """

    def __init__(self, settings: Settings):
        self._settings = settings
        self._client = redis.Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            password=settings.redis_password or None,
            decode_responses=True,
            # Every consumer thread parks a connection inside BRPOP for up to
            # brpop_timeout_seconds, so the pool has to hold at least one per
            # thread, plus headroom for the LPUSHes going the other way.
            # redis-py is thread-safe: each command checks a connection out of
            # this pool, so one client instance is shared by all threads.
            max_connections=settings.worker_concurrency + 4,
        )

    def pop_request(self, timeout: int) -> str | None:
        result = self._client.brpop([self._settings.redis_request_queue], timeout=timeout)
        if result is None:
            return None
        _key, value = result
        return value

    def write_heartbeat(self, payload: dict) -> None:
        """Refresh the liveness key. Written with a TTL so it expires by itself
        if this process dies, however it dies."""
        self._client.setex(
            self._settings.heartbeat_key,
            self._settings.heartbeat_ttl_seconds,
            json.dumps(payload),
        )

    def push_response(self, payload: dict) -> None:
        self._client.lpush(self._settings.redis_response_queue, json.dumps(payload))
        logger.info("pushed response", extra={"id": payload.get("id")})
