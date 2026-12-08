# Claude Coding Guide (starter_kit_ai_microservice)

This repository is the **AI worker**: a small Python 3.12 process that takes chat
requests off a Redis list, calls an OpenAI-compatible API, runs the tool-calling
loop, and pushes the reply back onto a second Redis list. The Laravel backend
(`starter_kit_backend`) is the only thing on the other end of both lists.

There is no HTTP server here, no database, and no framework. The whole service is
`src/ai_worker/`, ten modules and about 1,300 lines. Everything this worker
needs in order to answer one message — which credential, which endpoint, which
model, the persona, the last ten messages, this turn's tool list and the one-turn
credential to call them with — arrives inside the request payload. It resolves
nothing for itself, and that is what keeps it free of any coupling to the Laravel
app beyond a shared Redis instance.

> **Where the other documents are.** Comments in this repo cite paths such as
> `docs/07-queue-isolation-and-worker-concurrency.md` (`src/ai_worker/worker.py:41`)
> , and the `README.md` opens by pointing at
> "the root `CLAUDE.md` in `starter_kit/`". Those live in a coordination folder that
> is not part of this repository and does not arrive with a clone. Everything a
> change here actually depends on is restated below or in `docs/01-tenant-knowledge.md`.
> Do not add another citation to a file this repo does not contain.

---

## Stack

| Piece | What it is for |
|---|---|
| `redis-py` (`redis>=5,<6`) | The two raw lists shared with Laravel, plus the two status keys. Plain client, no prefixing, no Laravel awareness. |
| `openai>=1.30,<2` | The provider SDK. Used against any OpenAI-compatible server, not only api.openai.com. |
| `httpx` | The tool callback into Laravel. Declared explicitly in `requirements.txt` even though the SDK already pulls it, because `agent_loop` imports it directly. |
| `pydantic` / `pydantic-settings` | The request and response payloads (`models.py`) and the settings object (`config.py`). |
| `tenacity` | The retry policy around one provider round (`openai_client.py:142`). |
| `pytest` / `pytest-mock` | The suite. No network is touched. |

Python was kept rather than chosen: the integration that preceded this repo was
already a Python worker, the OpenAI SDK is first-class here, and the work is
entirely I/O-bound, so the concurrency argument for a compiled language does not
apply.

## Directory layout

```
src/ai_worker/
  __main__.py        load settings, configure logging, build the Redis client, run
  config.py          every setting, each with the reason for its default
  models.py          OpenAIRequest / OpenAIResponse — the wire contract with Laravel
  redis_client.py    the two lists and the two status keys, and nothing else
  worker.py          consumer threads, per-chat ordering, the heartbeat thread
  agent_loop.py      one tool-calling turn: rounds, budgets, the callback into Laravel
  openai_client.py   client construction, model resolution, one retried round
  text_tool_calls.py a tool call a small model wrote as text, recovered only when unmistakable
  provider_errors.py telling a transient failure apart from one nobody can retry away
  logging_config.py  the two formatters
tests/               pytest, one file per concern
```

`worker.py` owns the process; `agent_loop.py` owns a turn; `openai_client.py` owns
a single round. Keep it that way. State that belongs to a turn — the remaining
call budget, the deadline, whether any lookup succeeded — lives in locals inside
`run_turn` and never on an instance, because `WORKER_CONCURRENCY` threads share
every module-level object and a budget on an attribute would leak across turns and
across tenants (`src/ai_worker/agent_loop.py:8`).

---

## The contracts with the Laravel backend

These are the important half of this document. **There is no shared schema
registry between the two repos**: every field, every key name and every direction
below is a literal spelled out independently on both sides, and changing one alone
fails silently in both directions. Nothing errors; the signal simply goes dark.

### The two lists, and their direction

| List | Laravel | This worker |
|---|---|---|
| `openai_requests` | `LPUSH` (`starter_kit_backend/app/Jobs/ProcessOpenAIRequest.php:170`) | `BRPOP` (`src/ai_worker/redis_client.py:37`) |
| `openai_responses` | `RPOP` (`starter_kit_backend/app/Console/Commands/ListenOpenAIResponses.php:81`) | `LPUSH` (`src/ai_worker/redis_client.py:102`) |

`LPUSH` paired with an `RPOP`-family read is FIFO. **Pop requests with `BRPOP`, not
`BLPOP`**, or the queue becomes newest-first and a backlog is served in reverse;
push responses with `LPUSH` so Laravel's `RPOP` sees them in the order they were
produced. The names are settings (`src/ai_worker/config.py:57`) purely so tests can
point elsewhere, and they must match `ProcessOpenAIRequest.php` and
`ListenOpenAIResponses.php` exactly.

### `REDIS_PREFIX` must stay empty on the Laravel side

These are raw `Redis::` facade calls on the PHP side, not Laravel queues, but
Laravel's `phpredis` client transparently prefixes **every** key that goes through
that facade with `REDIS_PREFIX`. A non-empty prefix therefore splits
`openai_requests` and `openai_responses` into a keyspace this worker's plain
`redis-py` client never looks at. Neither side raises anything: Laravel pushes into
a list nobody drains, this worker blocks on a list nobody fills, and the chat just
never answers. The backend keeps the value empty with a comment saying so
(`starter_kit_backend/.env.example:67-71`). If messages vanish between the two
processes, check this before anything else.

Horizon cannot see these lists either. They are not Laravel queues, so nothing in
the Horizon dashboard reports on them, and the only observation of them anywhere is
the Laravel readiness probe reading their depth and the age of the tail
(`starter_kit_backend/config/health.php:19-53`).

### The request payload

Built by `ProcessOpenAIRequest::handle()` (`starter_kit_backend/app/Jobs/ProcessOpenAIRequest.php:101-167`)
and parsed by `OpenAIRequest` (`src/ai_worker/models.py:38`). The model is
`extra="ignore"` (`src/ai_worker/models.py:47`) so a field Laravel adds tomorrow
does not break parsing today; adding a field on the Laravel side is therefore safe
without a deploy here, while renaming or removing one is not.

Required for routing: `id`, `chat_id`, `user_id`, `message`, `timestamp`.

- **`request_id`** (`src/ai_worker/models.py:60`) is the id of the HTTP request that
  started the conversation. Laravel assigns it per request, carries it into the
  queued job, and puts it in this payload; this worker logs it on every line it
  writes about the turn and forwards it as `X-Request-Id` on every tool callback
  (`src/ai_worker/agent_loop.py:166-168`). **One id therefore ties a chat message to
  its Horizon job, to the worker line that answered it, and to each lookup it
  made.** It is optional because a console-dispatched job has no originating
  request. Never invent one, never overwrite one.
- `api_key`, `base_url`, `model`, `system_prompt` are the per-tenant BYOK overrides
  Laravel resolved from `infrastructure_providers` (type=`ai`). All nullable; the
  fallbacks are this worker's `.env`.
- `assistant_name` / `assistant_description` build a default system prompt when
  `system_prompt` is null (`src/ai_worker/openai_client.py:21-31`). For a
  tool-enabled agent this never fires, because Laravel has already composed the
  persona and tool block into `system_prompt`.
- `history` is the last ten messages, oldest first, excluding the current one.
- **`tools` and `tool_grant` are absent, not empty, when an agent has no tools**
  (`src/ai_worker/models.py:83-90`). The distinction is load-bearing on both sides:
  `tools=[]` is not the same request to a provider as no `tools` parameter at all,
  and `run_turn` short-circuits to the plain single call when either is missing
  (`src/ai_worker/agent_loop.py:36`), so an agent with no tools produces a request
  byte-identical to one from before the tool loop existed.
- `max_tool_calls` and `max_rounds` are sent by Laravel rather than configured
  here, so the two sides cannot drift.

### The response payload

`{"id", "chat_id", "user_id", "response"}` and nothing else
(`src/ai_worker/models.py:98-108`). Laravel requires the first three
(`ListenOpenAIResponses.php:88`) and reads `response` as the reply text.

Two rules hold on this side. **Always answer when those three fields were
recoverable, even on failure** — a dropped request is a chat that hangs forever
with no error anywhere, so a malformed payload that still carries routing
information gets an error reply (`src/ai_worker/worker.py:93-99`), and only a
payload with nothing to route by is dropped. And **do not echo `tenant_id` back**:
Laravel deliberately does not trust it, and re-reads the tenant from its own
bookkeeping key `openai_request:{id}` (`ProcessOpenAIRequest.php:177-190`) before
re-establishing the tenant database connection. That key is written and read
entirely by Laravel. This worker must never write it and never rely on it.

There are **two** error replies and which one arrives is the whole point
(`src/ai_worker/provider_errors.py:22-33`). Do not assert on one fixed error string
anywhere.

### `ai_worker:heartbeat`

A string key with a TTL, refreshed every `HEARTBEAT_INTERVAL_SECONDS` (10) with a
TTL of `HEARTBEAT_TTL_SECONDS` (45), holding `{"pid", "concurrency", "at"}`
(`src/ai_worker/config.py:104,116-117`, `src/ai_worker/redis_client.py:44`,
`src/ai_worker/worker.py:220-233`). Laravel reads it at
`starter_kit_backend/config/health.php:51` and ages the `at` field.

**Its absence is the only thing that distinguishes a dead worker from an idle one.**
Both leave `openai_requests` sitting still, and queue depth only tells them apart
once requests have already piled up, which is once tenants are already waiting.

Three properties are deliberate and must survive any refactor. It is **written with
a TTL** rather than deleted on shutdown, so a `SIGKILL` is reported as reliably as a
clean exit and there is no shutdown hook to forget. It runs on **its own thread**,
because a consumer parked in a blocking provider call would stop beating exactly
when the worker is busiest, reporting an outage at peak load. And a Redis failure
while writing it is logged and swallowed (`src/ai_worker/worker.py:227-231`): the
key lapses on its own and the probe says so, which is the correct outcome anyway,
whereas killing the beacon thread makes the next blip permanent.

Keep the TTL comfortably above the interval, or a slow tick reads as an outage.

### `ai_worker:provider_error`

A Redis **hash**, one field per tenant, each holding `{code, detail, at}`
(`src/ai_worker/redis_client.py:53-88`). Written when a provider call fails in a way
nobody can retry away, and deleted for that tenant on that tenant's next success
(`src/ai_worker/redis_client.py:89-94`). The TTL (24h,
`src/ai_worker/config.py:114-115`) is only a backstop for a tenant that stops
sending traffic entirely, not the normal way an entry goes away. Laravel reads it
with `HGETALL` at `starter_kit_backend/config/health.php:46` and
`CheckSystemHealthUseCase::providerError()`.

**This is the only signal in the whole system that can see a billing outage.**
Through one, the queues drain, this worker answers in milliseconds and the heartbeat
stays fresh, so every other probe reads healthy while every reply is an error. That
is not hypothetical: on 2026-09-05 the account ran out of credits and every reply for
hours read as a transient glitch with `GET /api/health/ready` saying `ok`
(`src/ai_worker/provider_errors.py:10-14`).

**It is a hash keyed by tenant because the credential and the endpoint are resolved
per tenant.** "The provider is refusing" is a fact about one workspace, not about
this installation. A single flat key was wrong in both directions: `openai_requests`
is one list drained by four threads, so any other tenant's next success deleted the
key milliseconds after an exhausted BYOK balance set it, and conversely one tenant's
typo'd key degraded readiness for a platform healthy for everyone else, with nothing
to say whose. `_scope()` maps a null tenant to `_default`
(`src/ai_worker/redis_client.py:96-100`) so a single-tenant install still has
somewhere to put its one answer.

**`detail` is redacted before it is written** (`src/ai_worker/provider_errors.py:166`).
A provider's 401 body quotes the key as a prefix plus its last four characters and a
429 body names the organisation; `GET /api/health/ready` has no authentication.
Laravel publishes only `code` and `at`, and this side redacts as well, because
either half alone is one refactor away from leaking a live credential.

The Laravel side has **no env override** for either key name, on purpose. Renaming
one here alone leaves the check reading a key nobody writes.

### The tool callback

When a payload carries `tools` and a `tool_grant`, `agent_loop.run_turn` executes the
model's tool calls by `POST`ing to `tool_grant.endpoint`
(`src/ai_worker/agent_loop.py:140-185`) with three contract headers (plus `Accept: application/json`):

- `X-Agent-Worker-Key` — the shared secret, matching the backend's
  `AGENT_TOOLS_WORKER_KEY`. **Empty on both sides is the shipped default**, and with
  it Laravel sends no `tools` key at all and the backend route 404s outright
  (`starter_kit_backend/app/Http/Middleware/AgentWorkerAuth.php:25-27`), so an
  installation that has not opted in is indistinguishable from one where the feature
  was never built.
- `X-Agent-Grant` — the one-turn credential. **It carries no claims** by design
  (`src/ai_worker/models.py:26-35`): the tenant, the actor and this turn's tool
  allowlist all live server-side, so this worker cannot read them and therefore
  cannot be talked into changing them. Pass the token through opaque; never parse it,
  never cache it, never reuse it across turns.
- `X-Request-Id` — the same id described above.

The response envelope is the backend's own, not the app's API envelope: `{"ok": true, ...}`
or `{"ok": false, "error": {"code", "recoverable", "message"}}`. A non-recoverable
error aborts the turn as `ToolTransportError`; a recoverable one is handed back to
the model as a tool message so it can correct itself
(`src/ai_worker/agent_loop.py:105-111`).

**A tool call written as text is recovered, narrowly** (`src/ai_worker/text_tool_calls.py`,
2026-12-08). qwen2.5 7B on Ollama sometimes answers with the literal text
`get_help("roles")` instead of a tool call, or names the tool in prose and puts its
arguments in a JSON block — then tells the person to confirm a card that does not
exist. Three shapes are recovered and nothing else: the whole reply is one call with
literal arguments (`ast.literal_eval`, never `eval`); the whole reply is Qwen's
`<tool_call>` JSON; or the reply holds exactly one JSON object that exactly one tool
named in the reply accepts (required keys present, no undeclared key). The name is
always one of this turn's tools, and a recovered call goes through the same grant,
allowlist, schema and permission checks as a real one, so recovery adds no capability.
A recovered call identical to one already made this turn is a description of it, not a
new call, so a final reply restating a proposal stays the reply.

**The text a model writes beside its tool calls is not sent back.** Nobody ever sees
it, and Ollama's qwen2.5 template renders an assistant turn as its content *or* its
calls, never both: with the text present, the model's own history shows it narrating
and a tool result arriving from nowhere. That is the likeliest reason the 7B started
writing its calls as prose mid-turn — in a clean conversation it called the tool
correctly four times out of four at any temperature, and a replayed turn made a real
call more often without the text — but the sample was small; treat it as a probable
cause, not a proven one.

**A tool call is not retried.** Connection-level failures return
`recoverable: false` (`src/ai_worker/agent_loop.py:175-180`) because the server-side
call counter has already incremented and a future mutating tool would run twice.

---

## Running it

### Docker, which is how it actually runs

```bash
# 1. The backend stack first — this worker joins its network.
cd ../starter_kit_backend && docker compose up -d

# 2. Then this worker.
cd ../starter_kit_ai_microservice && docker compose up -d --build
```

`docker-compose.yml:62-64` declares the backend's network as `external: true`
(`starter_kit_backend_starter_kit_backend_network`) rather than adding this service
to the backend's own compose file, which keeps this a genuinely separate deployable
unit. `external: true` expects the network to exist already, so the ordering above is
not a preference.

### The image bakes the source in

`Dockerfile:8` is `COPY src/ ./src/`. There is **no bind mount** in
`docker-compose.yml`. So:

```bash
docker compose up -d --build ai-worker    # after any code change
docker compose up -d ai-worker            # after any .env change (recreates)
```

**`docker compose restart` silently keeps running the old code.** It reports success,
the container comes back healthy, the heartbeat resumes, and every symptom you were
chasing is still there. This has cost real debugging time more than once and it is
the single most common way to waste an hour in this repo. A per-tenant provider row
on the Laravel side is a different matter entirely: it is read per request, so that
path really is instant and needs no restart of anything.

### Locally, without Docker

```bash
cp .env.example .env
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
PYTHONPATH=src python -m ai_worker
```

Needs a reachable Redis. `REDIS_HOST=redis` only resolves inside the Docker network,
so set `REDIS_HOST=localhost` when running on the host against the backend's
published Redis.

### Shutdown

`SIGTERM` and `SIGINT` set an event; consumers finish the request in hand and exit
(`src/ai_worker/worker.py:53-60`, `src/ai_worker/worker.py:280-289`). `BRPOP` uses a
bounded timeout (`BRPOP_TIMEOUT_SECONDS`, default 5) rather than blocking forever
precisely so the loop wakes up to notice. The main thread stays parked so it remains
the one receiving signals, and joins the consumers, which is what makes a `SIGTERM`
wait for in-flight provider calls instead of dropping their replies on the floor.

---

## Provider swappability

`build_client` (`src/ai_worker/openai_client.py:41-99`) constructs a fresh client per
request, because both the credential and the endpoint may differ per tenant. **The
`base_url` is what makes the provider swappable rather than just the key**: any
OpenAI-compatible server — Ollama, llama.cpp's server, vLLM, LM Studio, a hosted
gateway, this project's own future GPU service — serves `/v1/chat/completions`
including tool calling, so only the host changes and the SDK, the retry policy, the
tool loop and the one-turn grant are all untouched. There is no adapter to write.

The chain is: the request's `base_url` (this tenant, or its plan's default, resolved
by Laravel from `infrastructure_providers`), then this worker's `OPENAI_BASE_URL`,
then api.openai.com.

### The endpoint and the credential are one decision

**The platform's own key must never travel to an endpoint a tenant named.** A
per-request `base_url` points at a host this platform does not control; falling
through to `settings.openai_api_key` would put the credential every other tenant's
traffic bills to into an `Authorization: Bearer` header aimed at that host, with no
log line anywhere. So when `request.base_url` is set and no key came with it, the
client gets the placeholder `"not-needed"`
(`src/ai_worker/openai_client.py:77-78`), which is also the natural shape, since a
self-hosted server usually needs no credential and most reject a missing one. This
rule has its own test file (`tests/test_provider_endpoint.py`); do not weaken it.

When there is no endpoint override and no key at all, `build_client` raises
`MissingCredential` **before anything reaches the wire**
(`src/ai_worker/openai_client.py:90-93`), rather than shipping the system prompt and
ten messages of history to api.openai.com to be rejected. `MissingCredential` is
matched by identity in `classify()`, never by class name
(`src/ai_worker/provider_errors.py:58-61`), because `redis-py` exports a class
literally named `AuthenticationError` and name matching read a wrong `REDIS_PASSWORD`
as the AI provider refusing a workspace.

### Model resolution, and the one inversion

`resolve_model` (`src/ai_worker/openai_client.py`) is agent profile → tenant
BYOK default → this worker's `OPENAI_MODEL`, **and `OPENAI_MODEL_OVERRIDE` replaces
that result whenever the endpoint does not serve it.** That inversion is deliberate:
model names are namespaced by endpoint, so a profile pinned to `gpt-4o-mini` is
meaningful against api.openai.com and a guaranteed 404 against an Ollama with one 3B
model pulled. It is off by default so production keeps the operator's per-agent
choice, and it is deliberately not tied to `OPENAI_BASE_URL` being set, since a
self-hosted endpoint in production may well serve the exact names the profiles ask
for.

**It replaces only a model the endpoint cannot serve** (since 2026-12-08). The worker
asks the endpoint's `/v1/models` once per `base_url` and caches the answer for five
minutes; a requested model on that list is kept. That is what lets one local Ollama
run the panel helper on `qwen2.5-7b-local` while every agent pinned to an OpenAI name
falls back to the 3B — before, the override swapped the helper's 7B too. If the
listing fails, the override wins, exactly as it always did.

Laravel applies the mirror image of the same reasoning: when the tenant named its own
`base_url`, the provider row's `model` outranks the agent profile's
(`starter_kit_backend/app/Jobs/ProcessOpenAIRequest.php:142-144`).

### `max_retries=0` on the SDK is not a policy change

Retries belong to the `Retrying` block in `complete()`
(`src/ai_worker/openai_client.py:142-147`). The SDK's own default of 2 multiplied
with it, so the documented `OPENAI_MAX_RETRIES=3` really meant up to nine HTTP
attempts, and the advice to "drop the retries when running locally" could not do what
it said while the SDK retried underneath. `OPENAI_MAX_RETRIES` is now the whole story.
Keep it that way.

### Ollama is a development convenience, not the production answer

`docker compose --profile local-ai up -d` starts Ollama on the shared network
(`docker-compose.yml:35-50`). It sits behind a profile so a fresh clone does not
download several gigabytes because somebody typed `docker compose up`.

It exists because **developing a tool loop against a metered API is a bad trade: the
loop retries, and every retry is billed.** The same call the routing feature made —
a local optimiser as the default so a freshly cloned kit works with no key and no
bill.

It is not what production runs. Production will be a hosted model or this project's
own GPU service, and different tenants will legitimately land on different ones, so
the swap must stay a configuration change at three scopes that fall through in order:
one tenant's `infrastructure_providers` row, that plan's default row, then this
worker's `.env`. Nothing about local development may become load-bearing for the
shipped product.

Two local-only facts that are easy to lose, both recorded at length in `README.md`.
The **thread count** is not a tuning detail: llama.cpp busy-spins at a barrier
between layers, so handing it every core leaves nothing to run the OS, Ollama's own
server and the rest of the stack, and the collapse happens at every barrier —
measured here at 0.27 tok/s on 8 threads against 9.69 on 4. It must be set in a
Modelfile, because `/v1/chat/completions` has no `num_thread` field. And **all three
timeouts are tuned for a hosted API**: `OPENAI_TIMEOUT_SECONDS` (30),
`OPENAI_MAX_RETRIES` (3) and, the one nobody guesses, `TURN_BUDGET_SECONDS` (90),
which caps the *whole* turn — a slow first completion spends it before the first tool
call is made.

---

## Concurrency and ordering

`WORKER_CONCURRENCY` (default 4) consumer threads each block on their own `BRPOP`
against the same list, so Redis hands each request to exactly one of them and no
dispatcher is needed (`src/ai_worker/worker.py:176-209`). Threads rather than asyncio
because both clients used here are synchronous and the work is entirely I/O-bound, so
the GIL is released for the duration of every call.

This used to be effectively 1, and since `openai_requests` is a single list shared by
every tenant, one tenant's slow completion blocked all the others behind it. Raising
the number consumes proportionally more of the **global fallback key's** rate limit;
tenants with their own BYOK key draw on their own quota.

**Replies for the same conversation must stay in order.** Two messages sent quickly to
the same agent would otherwise be answered by two threads and pushed in completion
order, landing the second answer above the first in the transcript. Striped locks
(64 stripes, hashed on `chat_id`) prevent that (`src/ai_worker/worker.py:26-50`).
Striping keeps memory bounded with no eviction; unrelated chats colliding on a stripe
lose a little parallelism and never correctness.

**The limit is one process.** Running several worker containers against the same
queue restores the possible reordering, because the lock is in memory. Ordering across
processes needs per-chat sharding of the queue or a distributed lock, and neither
exists today.

## Failure handling

`_handle_parsed` (`src/ai_worker/worker.py:81-173`) is the shape to preserve, and two
of its properties were each paid for once.

**Only the provider call is inside the `try`** (`src/ai_worker/worker.py:102-112`).
Delivery and bookkeeping are Redis, and a Redis exception reaching `classify()` is
wrong twice over: it is not a provider failure, and `redis-py`'s own
`AuthenticationError` would be read as the AI provider refusing the workspace, so a
wrong `REDIS_PASSWORD` degraded the AI health check.

**Clearing the provider-error flag is wrapped separately**
(`src/ai_worker/worker.py:161-168`). While it sat in the same `try` as the push above
it, one dropped socket on that `HDEL` fell into the handler and pushed a second,
contradictory "try again later" into a chat that had just been answered correctly.
Laravel does not deduplicate on request id, so the user saw both.

`classify()` (`src/ai_worker/provider_errors.py:74-124`) errs towards transient on
purpose: a misclassified transient failure costs one unnecessary alert, while calling
every blip unrecoverable pages people until they stop reading the pages, which is the
same silent outage by a longer road. It reads the provider's own `code` **field**
when there is one, and only falls back to scanning the body when there is none — a
body scan alone read a 400 whose prose quoted `insufficient_quota` as a billing
outage and then reported it under an unrelated code that matched nothing anybody
would grep for.

## Logging

`configure_logging` installs one of two formatters (`src/ai_worker/logging_config.py:58`).
Both print the caller's `extra=` keys, which is the entire value of a line here: the
stock formatter drops them silently, so `extra={"request_id": ...}` looks like it
works while producing logs that correlate with nothing
(`src/ai_worker/logging_config.py:5-14`). `LOG_FORMAT=json` emits one object per
line, matching the Laravel side's `json` channel, and is what to use wherever logs
are collected rather than read by eye.

**Put `request_id` in `extra` on every line about a turn.** That is what makes the
three processes greppable as one conversation.

## Testing

```bash
pip install -r requirements-dev.txt
pytest
```

`pytest.ini` sets `pythonpath = src`, so no install step and no `PYTHONPATH` export.
CI runs the same command on Python 3.12 with `OPENAI_API_KEY` set to a dummy
(`.github/workflows/tests.yml:26-29`).

Conventions:

- **No network, ever.** Redis is a hand-written fake class per test file and the
  provider call is monkeypatched. A test that would open a socket does not belong here.
- The fakes implement the whole `RedisQueueClient` surface the worker uses —
  `push_response`, `record_provider_error`, `clear_provider_error`, and
  `pop_request`/`write_heartbeat` where relevant — and **record** rather than ignore,
  so a test can assert which of the two error paths ran. Adding a method to
  `RedisQueueClient` means adding it to those fakes.
- **`Settings(...)` in a test reads the developer's real `.env`** unless
  `_env_file=None` is passed, because `config.py:5` points `env_file` at it. A test
  asserting on a default will pass on CI and fail on a machine that set that variable.
  `tests/test_provider_endpoint.py:29` does this correctly; prefer that form for
  anything asserting on resolution or fallbacks.
- Thread tests clear and set `worker._shutdown` in an autouse fixture
  (`tests/test_worker_concurrency.py:50-54`). Module-level state means a test that
  forgets this hangs the next one.
- Assert on behaviour, not on copy. The reply strings live in
  `provider_errors.py`; tests import `TRANSIENT_REPLY` / `UNRECOVERABLE_REPLY` rather
  than restating them.

---

## Guardrails

1. **Never edit one side of a cross-repo contract alone.** The two list names, the
   five required request-payload fields, `request_id`, `ai_worker:heartbeat`,
   `ai_worker:provider_error` and its `{code, detail, at}` shape, and the three
   callback headers. Every one of them fails silently.
2. **`docker compose up -d --build`, never `restart`.** The source is baked into the
   image.
3. **Resolve nothing here that Laravel already resolved.** No database, no landlord
   lookups, no tenant awareness beyond passing `tenant_id` through to the
   provider-error hash. If this worker needs to know something new, it arrives in the
   payload.
4. **The platform key never goes to a tenant-named endpoint**, and an absent
   credential fails before the request is built rather than after it is rejected.
5. **Never log or store a credential.** `redact()` runs over every `detail` before it
   reaches Redis, and it must stay a list of exact patterns rather than a guess.
6. **Turn state stays in locals.** Four threads share every module-level object.
7. **Answer, or drop deliberately.** A request with routing information always
   produces a response; only a payload with nothing to route by is dropped, and it is
   logged when it is.
8. **Keep the no-tools path byte-identical** to a pre-tool-loop request: `tools`
   omitted rather than sent empty, and `run_turn` short-circuiting.
9. Comments here carry the reason a thing is the way it is, often naming the incident
   that produced it. **When changing such code, update the comment or leave it
   alone** — a stale reason is worse than none, because the next reader will trust it.

---

## Branch policy — `crm` is the working stable (since 2026-09-06)

All development happens on the **`crm`** branch. `main` and `dev` are frozen: they
are touched only on a specific instruction, and what reaches them is picked commit by
commit rather than merged wholesale. The kit is being forked into a CRM product, so
not everything built now is meant to ship to the branches a fresh clone or a deploy
would take. Treat `crm` as what `dev` used to be.

Commit to `crm` unless told otherwise, and never merge `crm` into `main` or `dev` on
your own initiative.
