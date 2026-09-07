# Per-Tenant Knowledge, and What This Worker Must Honour

**Created:** 2026-09-07

Every tenant is a different business. One runs an events venue, one a restaurant,
one a travel agency. Their assistant is the same code and must give different
answers, because *"can we take a party of forty on Saturday?"* is answered by that
tenant's own capacity rules, its own booking policy and its own calendar.

This document covers the parts of that design which constrain **this repository**.
It is not the whole feature: the tenant-facing half lives elsewhere — the
document table, the audience rules and the permission slugs in
`starter_kit_backend`, the panel screens in `starter_kit_nuxt_admin` — and this
worker never learns any of it. What follows is the
set of rules a change here can break.

## What exists today

Checked against source on 2026-09-07. Be precise about this line, because the
temptation in this area is to write code against a design rather than against the
system.

| | State |
|---|---|
| Standing instructions layered into the system prompt | **Built**, backend-side (`starter_kit_backend/app/Jobs/ProcessOpenAIRequest.php:95-98`, `:235-259`). Reaches this worker as `system_prompt`, already composed. |
| Tenant documents, with an `internal` / `published` audience | **Built**, backend-side (`AgentDocumentController`, `app/Models/AgentDocument.php:52`, migration `2026_09_06_000001_add_audience_to_agent_documents.php`). |
| PDF text extraction into `agent_documents.content` | **Built** (`app/Infrastructure/Services/PdfDocumentTextExtractor.php`). |
| Retrieval as a tool, keyword matching over `content` | **Built** (`app/Application/UseCases/AgentDocument/SearchAgentDocumentsUseCase.php`). Reaches this worker as one more entry in `tools`. |
| **Embeddings, chunks, vector search** | **Designed, not built.** Nothing in this repository: no embedding call, no chunk model, no fingerprint, no `/v1/embeddings` client. Nothing in the backend either — `TenantInfrastructureResolver::mapAiConfig()` (`:208-221`) resolves `api_key`, `model`, `system_prompt` and `base_url`, and no embedding settings. |

So today this worker's involvement in tenant knowledge is complete and consists of
one sentence: **it executes whatever tools it is handed, and retrieval is one of
them.** The rest of this document is the set of rules that must hold when the
embedding half arrives, written down now because the failure it prevents is silent.

---

## 1. Retrieval is a tool, and that is why nothing here changes

The instinct is to put the tenant's documents into the system prompt. That spends
context on every message, does not scale past a few pages, and forces the choice of
*which* documents before the question is known.

Instead, `search_documents` sits in the same `tools` array as `count_users` and
`list_custom_fields`, and the model interleaves them inside the loop this worker
already runs (`src/ai_worker/agent_loop.py:59-111`). Asked whether forty people fit
on Saturday, a turn looks like:

```
round 1  ->  search_documents("capacity small hall")  ->  "seats 40 seated"
         ->  list_appointments(saturday)              ->  one booking, 12 guests
round 2  ->  the model composes the answer from both
```

Neither tool knows the other exists, and this worker knows what neither of them
does. **The tool mechanism does not change when knowledge arrives**, which is the
whole reason it was built this way: the permission check runs server-side before
`execute()`, where prompt-stuffed text would have bypassed authorisation entirely,
and a tool call is logged with its arguments where prepended prose is not.

### The honesty rule applies to retrieval unchanged

`run_turn` already distinguishes two things when a lookup cannot happen
(`src/ai_worker/agent_loop.py:86-99`): "you have part of the picture, answer with
what you have" and "you have none of it, say so and do not guess". That distinction
was added on 2026-09-05 after a slow local model spent its whole budget on the first
completion, had its first tool call refused, was told to answer with what it had,
and confidently reported that the workspace had no custom fields. It had three.

Retrieval must travel that same path, because **"I found nothing in your documents"
and "I could not search your documents" are different answers and only one of them
is safe to paraphrase.** A search that returns no hits is a successful lookup with
an empty result; a search that could not run is not. Do not collapse them.

---

## 2. The load-bearing rule: a vector only means anything inside its own model's space

**An embedding is only meaningful inside the vector space of the model that produced
it.** A vector from `nomic-embed-text` (768 dimensions) and one from OpenAI's
`text-embedding-3-small` (1536) are not comparable, and neither are two models of
*equal* dimension.

Comparing across them **does not raise an error**. It returns plausible similarity
scores that are noise. The tenant sees an assistant that has quietly become worse at
finding things, with nothing in any log to say why. That is the exact shape of every
expensive bug this product has already paid for: the SQLite-versus-MySQL column
types, the stale `.env` in the scheduler, the flat `provider_error` key that any
other tenant's success deleted. **It has to be made structurally impossible, not
carefully avoided.**

### Vectors are a derived cache; the extracted text is the source of truth

`agent_documents.content` is authoritative and is kept forever — its own migration
says the agent never reads the stored file, it reads `content`
(`starter_kit_backend/database/migrations/tenant/2026_08_29_000001_create_agent_documents_table.php:18-19`).
Vectors are rebuildable from it at any time, so losing them is a cost, never a data
loss. Never invert that: no design where the vector is the only copy of anything.

Every chunk row carries a fingerprint:

```
fingerprint = sha1(embedding_model_id . '|' . dimensions)
```

**On every row, not in a config value beside them.** A config value can be edited
while the rows stay; a stamp on the row cannot lie about what produced it. A search
embeds the query with the currently configured model, computes that model's
fingerprint, and filters to it — so cross-space comparison is not discouraged, it is
unrepresentable in the query.

### The endpoint is deliberately not in the hash

This is the part that is easy to get wrong in the safe-looking direction. Hashing the
provider as well feels more careful and is worse for the case this product will
actually hit: development runs an embedding model on CPU Ollama and production will
run **the same model** on a GPU service. Same weights, same vector space. Forcing a
full re-index of every tenant because the host changed would be a self-inflicted
cost, and an expensive one under BYOK, where the tenant pays for it.

**What identifies a vector space is the model, not the machine.**

Two consequences follow, and both belong in whatever builds this:

- `embedding_model_id` **defaults to the model name and is operator-overridable**,
  because a name is not a guarantee. Two endpoints can both answer to
  `nomic-embed-text` and serve a quantised variant or somebody's fine-tune. When an
  operator knows the weights differ they change the id and the re-index follows; when
  they know it is the same model on faster hardware they change nothing.
- `dimensions` stays in the hash as the one check that costs nothing, and **a
  returned vector whose length disagrees with the stored fingerprint is a loud
  refusal**, never a coerced or truncated write. It is the cheapest possible
  detection of a model that changed underneath a name that did not.

If no chunk matches the current fingerprint, the corpus is simply not indexed for
this model. The tool says exactly that, and per §1 the model is told it could not
search rather than being allowed to conclude the documents are empty.

---

## 3. The chat model and the embedding model are separate settings

Today `infrastructure_providers` (type=`ai`) carries one `base_url`, one `model`, one
`api_key`, and this worker consumes exactly that trio. That is not enough for
embeddings, because the two workloads have opposite cost profiles: chat is
interactive, latency-sensitive, expensive per token and low volume; embedding is
batch, latency-tolerant, cheap and bulk — an entire corpus at once, then nothing for
weeks.

The sensible configuration for a paying tenant is frequently **hosted chat, local
embeddings**. Collapsing them into one setting forbids that, and worse, makes
changing the chat model silently invalidate the whole index.

So the `ai` provider config gains `embedding_base_url`, `embedding_model` and
`embedding_api_key`, resolved through the same tenant → plan → worker-default chain
as the chat trio. In this repository that means a second set of settings beside
`OPENAI_BASE_URL` / `OPENAI_MODEL` / `OPENAI_API_KEY` (`src/ai_worker/config.py:13-46`),
not a reuse of them.

**The rule from `build_client` applies to the embedding client unchanged**
(`src/ai_worker/openai_client.py:41-99`): a per-request `base_url` names a host this
platform does not control, so the platform's own key must never travel there. An
endpoint chosen without a key gets the placeholder, not the credential every other
tenant's traffic bills to. Whatever builds the embedding client must go through the
same construction path or repeat that check exactly; it must not be a second, simpler
client that quietly falls back to `settings.openai_api_key`.

### What a change actually costs

This table has to be visible to the operator, or nobody will dare change anything:

| Change | Re-index? |
|---|---|
| Chat model (`gpt-4o-mini` → a local Qwen) | **No.** Different workload entirely. |
| Chat endpoint, or `OPENAI_BASE_URL` | **No.** |
| Persona or the tenant's standing instructions | **No.** |
| Adding or editing a document | Only that document's chunks. |
| Moving the same embedding model to faster hardware | **No.** The fingerprint tracks the model, not the host. |
| **Changing the embedding model itself** | **Yes, the whole corpus.** |

A chat-side change takes effect on the next message with no re-index, no migration
and no restart of anything, because the provider row is read per request. The one
operational exception is this repository's own code and `.env`: the image bakes
`src/` in, so a code change needs `docker compose up -d --build` and a `.env` change
needs the container recreated. A `restart` keeps the old code.

---

## 4. Re-indexing builds alongside, then flips

Deleting and rebuilding leaves search broken for as long as the rebuild takes. This
product already has a rule for exactly this shape, from the backup work: a restore
goes into a **new** database and then flips `tenants.database_name`, because replaying
into the live one turns a bad restore into a second outage.

The same stance here:

1. Chunks for the new fingerprint are written **alongside** the old ones. Old vectors
   keep serving every query throughout.
2. When the last chunk lands, one setting flips to the new active fingerprint. **That
   flip is the only atomic moment.**
3. The old fingerprint's rows are pruned afterwards, on a later pass — which means a
   bad new model is a flip back rather than a re-index.

Because the unit of work is one chunk and each carries its own stamp, the job is
naturally resumable: it embeds only chunks lacking a row for the target fingerprint.
A worker killed halfway costs the chunks in flight, not the run. If any part of that
job ever lands in this repository, it inherits the rule from
`src/ai_worker/agent_loop.py:8-10`: state per unit of work, held in locals, never on
a shared instance — and, if it ever pushes a per-chat result, the striped ordering
lock in `src/ai_worker/worker.py:28-50`.

If a tenant switches embeddings to their own key, re-indexing bills them in
proportion to corpus size, and it is the one operation in this feature whose cost is
both non-trivial and easy to trigger by accident from a dropdown. The confirmation
must state the chunk count and estimated token count **before** starting, and local
re-indexing must stay free and obvious so that trying a different embedding model is
a cheap experiment rather than a purchase.

---

## 5. Do not fine-tune on a tenant's tools

The obvious instinct is to fine-tune a model on each tenant's functions. It is
refused, and the reason is mechanical rather than a preference.

**The tool list is per tenant and changes at runtime.** A workspace that attaches a
tool, or an operator that edits a catalogue row, changes what this worker is offered
in the same second: the backend resolves the catalogue live on every message
(`ResolveAgentToolsUseCase`), which is why attaching a tool takes effect on the very
next one. Anything baked into weights is stale before it
ships. Fine-tuning also costs money per tenant, needs training data no small business
has, and would have to be redone for every restaurant.

Tool calling plus the composed system prompt is the mechanism, and it is already
built: Laravel composes the persona, the tenant's standing instructions and the tool
block, and hands the model the catalogue on every turn. This worker passes `tools`
through verbatim and never edits, filters or adds to it
(`src/ai_worker/models.py:17-23`).

Language is the same story. A decent instruct model replies in the language it was
addressed in; where it matters, one line of the agent profile's persona settles it.
Do not add language handling here.

---

## 6. Measured locally, 2026-09-05

Ollama serves `/v1/embeddings` — the *same* OpenAI-compatible path the chat already
uses, so an embedding client needs no new transport, only a `base_url`. These numbers
are why the "embeddings need infrastructure to run and pay for" objection no longer
holds:

| | |
|---|---|
| `nomic-embed-text` | 768 dimensions, 3,072 bytes per chunk as float32 |
| Throughput, 8 threads | 12 chunks/minute |
| Throughput, `num_thread 4` | **964 chunks/minute** |

That 80× is the same thread-count cliff documented in `README.md` under "Speed: do
not give it all the cores": llama.cpp busy-spins at a barrier between layers, so
handing it every core leaves nothing for the OS, for Ollama's own server or for the
rest of the stack, and the collapse happens at every barrier. **It must be set in a
Modelfile**, because `/v1/embeddings` has no `num_thread` field any more than
`/v1/chat/completions` does.

At 964 a minute a 40-page PDF indexes in about twelve seconds, locally, for nothing.

Storage and scoring are a backend concern and are deliberately unremarkable: packed
float32 `BLOB`s in the tenant's own MySQL, scored in PHP, measured at 154 ms for
5,000 chunks against a 10-second tool-call timeout. Database-per-tenant is what makes
that sufficient, because a corpus is never "the platform's documents", it is one
business's. **Do not propose a vector database for this repository**; there is
nothing here for one to do.

---

## 7. What this worker must not do

- **Never store a tenant's text.** This process is stateless between requests by
  design, and the extracted content lives in the tenant's own database, inside the
  tenant's own backup, under the existing isolation. Nothing about knowledge may
  introduce a cache here that outlives a turn.
- **Never pool anything across tenants.** One tenant's documents, turns and answers
  never inform another's, and no corpus is ever shared. The `openai_requests` list is
  shared; nothing derived from its contents may be.
- **Never resolve which endpoint or model a tenant gets.** That chain is Laravel's
  (tenant row → plan default → this worker's `.env`), and it stays GodAdmin-side
  because a tenant admin chooses a persona and uploads documents while which GPU
  answers them is an operational decision with a bill attached. There is exactly
  one deliberate exception, and it is off by default: `OPENAI_MODEL_OVERRIDE`
  wins over all three (`src/ai_worker/openai_client.py:102-115`), a development
  escape hatch whose own docstring calls the inversion out. Add no second one.
- **Never treat a returned vector's length as adaptable.** Mismatch is a refusal.
- **Never let a hybrid search fail closed into silence.** Keyword search stays, and
  embeddings are added beside it, so the feature degrades to today's behaviour when
  an embedding provider is down rather than failing the turn. Exact tokens — a
  booking reference, a product code, an unusual proper noun — are what embeddings are
  worst at, so the keyword half is not legacy.
