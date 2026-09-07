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
  "base_url": "https://... or null — the tenant's own OpenAI-compatible endpoint",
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
response back into the right chat — this worker always includes them, even in
error-reply payloads, never a silent drop, as long as those three fields were
recoverable from the original request.

There are **two** error replies, and which one arrives is the point. A
transient failure still gets "Sorry, I encountered an error… please try again
later". A failure nobody can retry away — an exhausted credit balance, a
rejected key — gets a message that says so and does *not* suggest retrying,
because retrying cannot work and the only useful action is telling whoever
runs the workspace. The same failure also writes the `ai_worker:provider_error`
hash below. Do not assert on one fixed error string.

Laravel does **not** trust `tenant_id` echoed back in the response (this
worker's payload doesn't even carry one) — it re-resolves the tenant from
its own Redis bookkeeping key (`openai_request:{id}`, written by
`ProcessOpenAIRequest` and never touched by this worker) before dispatching
`ProcessOpenAIResponse`.

### The two status keys Laravel reads

Both are **cross-repo contracts**, not internal details. Each is a literal
spelled identically on both sides, and renaming one alone fails silently in
both directions — nothing errors, the signal just goes dark.

| Key | Type | Written | Removed | Laravel reads it in |
|---|---|---|---|---|
| `ai_worker:heartbeat` | string, TTL | every `HEARTBEAT_INTERVAL_SECONDS` | expires | `config/health.php` `heartbeat_key` |
| `ai_worker:provider_error` | **hash**, TTL | when the provider refuses unrecoverably | that tenant's next success | `config/health.php` `provider_error_key` |

The heartbeat's absence is the only thing distinguishing a dead worker from an
idle one, since Horizon cannot see these raw lists.

`ai_worker:provider_error` is the only thing that can see a **billing** outage.
Through one, the queues drain, this worker answers in milliseconds and the
heartbeat stays fresh — every other signal reads healthy while every reply is
an error.

It is a hash with **one field per tenant**, because the credential and the
endpoint are resolved per tenant: "the provider is refusing" is a fact about
one workspace, not the installation. A single flat key got this wrong in both
directions — `openai_requests` is one list drained by several threads, so any
other tenant's next success deleted the key milliseconds after an exhausted
BYOK balance set it, and conversely one tenant's typo'd key degraded readiness
for a platform healthy for everyone else, with nothing to say whose.

Each field holds `{code, detail, at}`. **Laravel publishes only `code` and
`at`** — `GET /api/health/ready` has no authentication, and a provider's 401
body quotes the key as a prefix plus its last four characters while a 429 names
the organisation. This worker redacts `detail` before writing it too.

## Per-tenant BYOK

Each tenant can be configured with its own OpenAI API key/model/system
prompt via GodAdmin (`starter_kit_backend`'s `/god/infrastructure-providers`,
type `ai`, assigned to a tenant or a subscription plan default under
`/god/tenants/{id}`) — the exact same `infrastructure_providers` mechanism
already used there for per-tenant Pusher/S3. This worker has no knowledge
of that system at all; it just receives the resolved `api_key`/`model`/
`base_url`/`system_prompt` (or `null`s) in each request payload.

`base_url` is what makes the provider swappable rather than just the key: a
workspace can be pointed at a self-hosted model, and this worker never learns
that anything is different.

## Running against a model on this machine

**The agent does not need a paid API to be developed against, and it should
not be.** A tool loop retries, every retry is billed, and the thing being
iterated on is exactly the part that loops. So the kit ships a local option
the same way it ships a local route optimiser: no key, no bill, out of the box.

Any **OpenAI-compatible** server works — Ollama, llama.cpp's server, vLLM,
LM Studio. They all serve `/v1/chat/completions` **including tool calling**, so
only the host changes: the SDK, the retry policy, the tool loop, the one-turn
grant and the whole Redis contract are untouched.

```bash
docker compose --profile local-ai up -d
docker compose exec ollama ollama pull qwen2.5:3b-instruct-q4_K_M

# Derive a model that leaves the machine some cores. On CPU this is not a
# tuning detail — it is the difference between 9.7 tok/s and 0.27. See
# "Speed: do not give it all the cores" below.
docker compose exec ollama sh -c 'printf "FROM qwen2.5:3b-instruct-q4_K_M\nPARAMETER num_thread 4\n" > /tmp/Modelfile'
docker compose exec ollama ollama create qwen2.5-3b-local -f /tmp/Modelfile

# in .env — OVERRIDE, not OPENAI_MODEL: the override wins over whatever model
# the tenant's agent profile asks for, which is what you want locally.
OPENAI_BASE_URL=http://ollama:11434/v1
OPENAI_MODEL_OVERRIDE=qwen2.5-3b-local
OPENAI_TIMEOUT_SECONDS=180
TURN_BUDGET_SECONDS=600

# NOT `restart` — this worker COPYs src/ into its image, so a restart keeps
# running the old code.
docker compose up -d --build ai-worker
```

### Which model

The constraint is **tool calling**, not general fluency. A model that writes
beautiful prose and cannot emit a well-formed function call is useless here,
and plenty of small models are exactly that.

| Model | Size (Q4) | Use it when |
|---|---|---|
| `qwen2.5:3b-instruct-q4_K_M` | ~2 GB | **The default on CPU.** Verified here answering a real tool-calling turn in Portuguese in ~43s, with `num_thread` set (below). |
| `qwen2.5:7b-instruct-q4_K_M` | ~4.7 GB | With a GPU, or plenty of idle cores. Better tool calling on long tool lists, and stronger Portuguese, Spanish and French. |
| `llama3.1:8b-instruct-q4_K_M` | ~4.9 GB | A second opinion when Qwen misbehaves on a specific prompt. |

### Speed: do not give it all the cores

The first instinct when a local model crawls is that the machine is too small.
Measured here, on an Intel Core Ultra 7 258V with the whole stack up, that
instinct was wrong by a factor of 36:

| `num_thread` | Prefill | Generation |
|---|---|---|
| 8 (every core) | 3.35 tok/s | **0.27 tok/s** |
| 6 | 29.78 tok/s | 11.20 tok/s |
| **4** | **32.77 tok/s** | **9.69 tok/s** |
| 2 | 18.58 tok/s | 9.02 tok/s |

**Handing llama.cpp every core is what makes it slow.** Its worker threads
busy-spin at a barrier between layers, so a thread the host deschedules does
not just stall itself — every other thread burns a full core spinning until it
comes back. Leave nothing for the OS, for Ollama's own server, or for the
other containers of the dev stack, and that happens at every barrier. Leave
half the cores free and the collapse disappears.

The cliff is at *all* of them, not at the P-core count: 6 threads is as fast as
4 on this 4 P-core + 4 LP-E chip. Four is the recommendation because it holds
its speed while the rest of the stack is working, which is the state a
development machine is actually in.

Concretely, the agent's second round — persona, tool block and tool result,
~1,030 tokens — went from **a 500 at Ollama's 5-minute ceiling** to **39
seconds**, and a full tool-calling turn end to end takes ~43s. Not fast. Fast
enough to develop against, for nothing.

**Set it in a Modelfile, not in the request.** This worker speaks the
OpenAI-compatible `/v1/chat/completions`, whose schema has no `num_thread`
field, so a per-request option cannot reach the engine from here. Baking it
into a derived model is what applies it with no code change:

```bash
docker compose --profile local-ai up -d
docker compose exec ollama ollama pull qwen2.5:3b-instruct-q4_K_M

docker compose exec ollama sh -c 'printf "FROM qwen2.5:3b-instruct-q4_K_M\nPARAMETER num_thread 4\n" > /tmp/Modelfile'
docker compose exec ollama ollama create qwen2.5-3b-local -f /tmp/Modelfile

# in .env
OPENAI_BASE_URL=http://ollama:11434/v1
OPENAI_MODEL_OVERRIDE=qwen2.5-3b-local
```

Adjust the 4 to about **half the cores** `nproc` reports.

### If you do have a GPU

A GPU is still far faster, and worth reaching for. Note one WSL trap: **inside
Docker Desktop on WSL the GPU is unreachable** — the container gets no
`/dev/dri`, WSL exposes only `/dev/dxg`, and Ollama reports `library=cpu` with
no flag to change it. Run Ollama natively on the host instead and point the
worker at it; the base URL is exactly what makes that a config change:

```bash
ollama serve            # natively on Windows/macOS, not in Docker
OPENAI_BASE_URL=http://host.docker.internal:11434/v1
```

### The three timeouts that are tuned for a hosted API

All three bite in order, and the third is the one nobody guesses:

| Setting | Default | Why it fails locally |
|---|---|---|
| `OPENAI_TIMEOUT_SECONDS` | 30 | One completion takes longer than that; the retry restarts the whole prompt and never converges. |
| `OPENAI_MAX_RETRIES` | 3 | Multiplies the above. |
| `TURN_BUDGET_SECONDS` | 90 | Caps the **whole** tool-calling turn. A slow first completion spends it before the first tool call is made, so the call is refused and the model answers from nothing. |

Working local values, measured against a turn that really runs:
`OPENAI_TIMEOUT_SECONDS=180`, `TURN_BUDGET_SECONDS=600`. One round of ~1,030
tokens takes ~39s, so the stock 30s HTTP timeout expires mid-completion and
the retry restarts a prompt that was going to succeed.

That last one produced a real wrong answer here before it was found: asked
which custom fields existed, the model confidently said none. There were three.
The budget-exhausted message now distinguishes "you have part of the picture"
from "you have none of it" and tells the model to say so rather than guess —
but the setting still has to be raised.

### What it does NOT need: training

The obvious instinct is to fine-tune a model on the tenant's functions. Do not.

The tool list is **per tenant and changes at runtime** — a workspace creating a
custom field changes the `enum` of `list_custom_fields` in the same second — so
anything baked into weights is stale before it is deployed. Tool calling plus a
system prompt is the mechanism, and it is already built: Laravel composes the
persona and the tool block, and the model is handed the catalogue on every
turn.

Language is the same story. A decent instruct model replies in the language it
was addressed in without being told; where it matters, one line of the agent
profile's persona settles it, and the backend already knows the reader's locale
(`SetLocale`'s cascade) if it needs to be explicit.

---

## Branch policy — `crm` is the working stable (since 2026-09-06)

All development happens on the **`crm`** branch. `main` and `dev` are frozen:
they are touched **only on a specific instruction**, and what reaches them is
picked commit by commit rather than merged wholesale.

The kit is being forked into a CRM product, so not everything built now is
meant to ship to the branches a fresh clone or a deploy would take. Treat `crm`
as what `dev` used to be.

Commit to `crm` unless told otherwise, and never merge `crm` into `main` or
`dev` on your own initiative.
