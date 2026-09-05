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

    def record_provider_error(self, tenant_id: str | None, payload: dict) -> None:
        """
        Remember that the provider refused for a reason nobody here can retry
        away, so the Laravel health check can say so and alerting can page
        somebody. Without this the outage is invisible: the queues stay empty,
        the heartbeat stays fresh, and every probe reads healthy.

        ## Why a hash, keyed by tenant

        The credential and the endpoint are resolved PER TENANT (BYOK, from
        `infrastructure_providers`), so "the provider is refusing" is a fact
        about one workspace, not about this installation. One flat key made the
        two indistinguishable and broke it in both directions: a single shared
        `openai_requests` list drained by four threads meant any other tenant's
        next success DELETEd the key milliseconds after an exhausted BYOK
        balance set it — a five-minute health sweep would essentially never see
        it — while one tenant's typo'd key degraded readiness for a platform
        that was healthy for everyone else, with nothing in the payload to say
        whose.

        One field per tenant answers both, and gives the operator the thing the
        old shape could not: which workspace to contact.
        """
        key = self._settings.provider_error_key

        self._client.hset(key, self._scope(tenant_id), json.dumps(payload))
        # Refreshed on every write. A safety net for an entry no success ever
        # clears — a tenant that stops sending traffic entirely — not the
        # primary way one goes away.
        self._client.expire(key, self._settings.provider_error_ttl_seconds)

        logger.error(
            "provider error recorded",
            extra={"code": payload.get("code"), "tenant_id": tenant_id},
        )

    def clear_provider_error(self, tenant_id: str | None) -> None:
        """A successful call is the only honest all-clear — for THAT tenant.

        Clearing globally is what let a healthy tenant's traffic erase a broken
        tenant's outage."""
        self._client.hdel(self._settings.provider_error_key, self._scope(tenant_id))

    @staticmethod
    def _scope(tenant_id: str | None) -> str:
        """A single-tenant install, or a payload written before the field
        existed, still needs somewhere to put its one answer."""
        return tenant_id or "_default"

    def push_response(self, payload: dict) -> None:
        self._client.lpush(self._settings.redis_response_queue, json.dumps(payload))
        logger.info("pushed response", extra={"id": payload.get("id")})
