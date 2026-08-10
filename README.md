# starter_kit_ai_microservice

Python worker that consumes chat messages from `starter_kit_backend` (a
Laravel 12 admin/API backend) via Redis, calls the OpenAI API, and pushes
the reply back. This is the fourth repo in the `starter_kit` workspace —
see the root `CLAUDE.md` in `starter_kit/` for the overall architecture.

No HTTP server, no database access, no direct coupling to the Laravel app
beyond a shared Redis instance. Everything this worker needs (which OpenAI
key/model/system-prompt to use for a given tenant, the assistant's
persona, recent conversation history) is resolved by Laravel and embedded
directly into the request payload — this worker only ever talks to Redis
and the OpenAI API.

## Why Python

The legacy version of this integration (before this repo existed) was
already a Python worker — code comments and `test_openai_communication.sh`
in `starter_kit_backend` explicitly say so. Reusing Python keeps
continuity with that working design. OpenAI's official SDK is first-class
in Python (Go only has unofficial community clients). This is an I/O-bound
service (blocked on Redis pop + OpenAI HTTP latency), so Go's
concurrency/throughput edge isn't decisive here — `redis-py` +
`pydantic-settings` + `tenacity` make a small, reliable worker fast to
build correctly.

## Running

### Locally (no Docker)

```bash
cp .env.example .env   # fill in OPENAI_API_KEY at minimum
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
PYTHONPATH=src python -m ai_worker
```

Requires a reachable Redis (e.g. `starter_kit_backend`'s `docker compose up
-d redis`, then set `REDIS_HOST=localhost` in your local `.env` since
`REDIS_HOST=redis` only resolves inside the Docker network).

### Via Docker

```bash
# 1. Bring up the backend stack first — this worker joins its network.
cd ../starter_kit_backend && docker compose up -d

# 2. Then bring up this worker.
cd ../starter_kit_ai_microservice && docker compose up -d --build
```

`docker-compose.yml` here declares the backend's network as `external:
true` (`starter_kit_backend_starter_kit_backend_network`) rather than
adding this service into the backend repo's own compose file — keeps this
a genuinely separate deployable unit. Inside that network, Redis is
reachable at hostname `redis`.

### Tests

```bash
pip install -r requirements-dev.txt
pytest
```

No real network calls are made in tests — Redis and the OpenAI client are
mocked/monkeypatched.

## The Redis contract

Two plain Redis lists, both **unprefixed literal names** — Laravel's
app-name cache/queue key prefix (`config/cache.php` in the backend) only
applies to Laravel's own internal cache/queue connections, not to these
raw `Redis` facade calls on the PHP side. Keep both repos in sync manually
if either queue name ever changes.

### `openai_requests` — Laravel → this worker

Laravel (`ProcessOpenAIRequest::handle()`) does `LPUSH`; this worker does
`BRPOP` (blocking pop with a timeout, not `BLPOP` — `LPUSH` + `RPOP`-family
is FIFO, `LPUSH` + `BLPOP` would process newest-first). Payload (see
`src/ai_worker/models.py::OpenAIRequest`):

```json
{
  "id": "openai_...",
  "chat_id": "uuid",
  "user_id": "uuid",
  "message": "the user's latest message",
  "tenant_id": "uuid or null",
  "timestamp": "ISO8601",
  "status": "pending",

  "api_key": "sk-... or null — BYOK override, resolved per-tenant by Laravel",
  "model": "gpt-4o or null — BYOK override",
  "system_prompt": "string or null — BYOK override",

  "assistant_name": "e.g. 'AI Assistant' — used to build a default system prompt when system_prompt is null",
  "assistant_description": "e.g. 'Assistente de IA para conversas gerais'",

  "history": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```

`api_key`/`model` absent → this worker falls back to its own `.env`
(`OPENAI_API_KEY`/`OPENAI_MODEL`) — that's the global default used for
tenants with no BYOK `infrastructure_providers` row configured on the
Laravel side. `system_prompt` absent → built from
`assistant_name`/`assistant_description` (`"You are {name}. {description}"`),
or a generic fallback if even those are absent.

### `openai_responses` — this worker → Laravel

This worker does `LPUSH`; Laravel (`ListenOpenAIResponses` console command,
`php artisan listen:openai-responses`) does `RPOP`. Payload (see
`OpenAIResponse`):

```json
{"id": "openai_...", "chat_id": "uuid", "user_id": "uuid", "response": "the assistant's reply text"}
```

`id`/`chat_id`/`user_id` are required on the Laravel side for routing the
response back into the right chat — this worker always includes them, even
in error-reply payloads (a friendly "Sorry, I encountered an error..."
message is pushed on any failure, never a silent drop, as long as those
three fields were recoverable from the original request).

Laravel does **not** trust `tenant_id` echoed back in the response (this
worker's payload doesn't even carry one) — it re-resolves the tenant from
its own Redis bookkeeping key (`openai_request:{id}`, written by
`ProcessOpenAIRequest` and never touched by this worker) before dispatching
`ProcessOpenAIResponse`.

## Per-tenant BYOK

Each tenant can be configured with its own OpenAI API key/model/system
prompt via GodAdmin (`starter_kit_backend`'s `/god/infrastructure-providers`,
type `ai`, assigned to a tenant or a subscription plan default under
`/god/tenants/{id}`) — the exact same `infrastructure_providers` mechanism
already used there for per-tenant Pusher/S3. This worker has no knowledge
of that system at all; it just receives the resolved `api_key`/`model`/
`system_prompt` (or `null`s) in each request payload.
