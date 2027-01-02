# External embeddings for cloudflare and hybrid

Draft for [#1113](https://github.com/doobidoo/mcp-memory-service/issues/1113). Nothing in here is
built yet.

It covers the `cloudflare` backend, and `hybrid` with Cloudflare as the secondary. `hybrid` with an
HTTP secondary already has its own model check
([#1476](https://github.com/doobidoo/mcp-memory-service/pull/1476)) and stays as it is.

## The problem

Calling another embedding API is the easy part. The hard part is that two models can both return 768
numbers and still be useless to compare, and right now nothing notices. On current main, a local
database written with one 768-dimension model opens without complaint under another one, and the
score of an exact match drops from 1.0 to 0.5.

So most of this document is about three things: knowing which model a store was built with, refusing
to start when it doesn't match, and moving from one model to another without ending up with half of
each.

This is what we already settled in the issue, and I'm building on it:

- Workers AI stays the default. External mode is a separate opt-in, and setting the URL alone does
  nothing.
- In external mode, hybrid uses one model for both sides.
- If the API fails, that's an error. We never switch provider quietly.
- The model name and dimension are recorded in D1. A mismatch raises `EmbeddingModelMismatchError`.
- Migration happens offline with every writer stopped, and it extends `regenerate_embeddings.py`.
- Users create and delete Vectorize indexes themselves. The tool never does.

## Turning it on

I'd go with the name you suggested in
[#669](https://github.com/doobidoo/mcp-memory-service/issues/669), `CLOUDFLARE_EMBEDDING_SOURCE`:

- `workers_ai` is the default and works like today, with `CLOUDFLARE_EMBEDDING_MODEL`.
- `external_api` uses `MCP_EXTERNAL_EMBEDDING_URL`, `_MODEL` and `_API_KEY` for both sides.

Any other value stops startup. So does `external_api` without a URL, because
`ExternalEmbeddingModel` would otherwise quietly try its built-in localhost address. With
`workers_ai`, a configured external URL is ignored with the same warning as today. With an HTTP
secondary the setting does nothing and logs a warning.

External mode also needs the API to be up when the service starts, because that's how we learn the
dimension. `sqlite_vec` already works this way.

You listed rate limits of external APIs as open in #669. `ExternalEmbeddingModel` has no retry
today, so I'd add a few short ones for 429s, timeouts and 5xx, and then raise the error. Both sides
and `sqlite_vec` get that for free.

Search needs a fix as well. `CloudflareStorage.retrieve()` catches every error and returns an empty
list, so with the API down you'd be told there are no matching memories. If the query can't be
embedded it should raise `StorageError`, like the SQLite side does.

The guard in `storage/mixins/embeddings.py` stays, but lets the external API through when the source
is `external_api`. It should keep looking at the config and not at the storage class. With
`MCP_HYBRID_SYNC_OWNER` set, some processes open the hybrid database as plain
`SqliteVecMemoryStorage`, and they need the same model as everyone else.

One thing to clean up on the way: `server_impl.py` (twice) and `factory.py` build
`CloudflareStorage` by listing every argument, so a new setting is easy to miss. They should use
`cloudflare_config()` like the CLI does. `scripts/sync/check_drift.py` has its own list too.

## Recording the model

### In D1

D1 gets a small `metadata` table with `key` and `value`, the same shape as the local one. One row,
`embedding_identity`, holds the marker as JSON:

```json
{"state": "ready", "model": "nomic-embed-text", "dim": 768, "index": "mcp-memory-nomic"}
```

It's a single row so that it changes in one statement and can't be half written. The first write is
an insert that does nothing if the row exists, followed by a read. Two instances starting at the
same moment then agree.

In Workers AI mode nothing asks the model for its dimension today, so `dim` comes from the index.

Model names are compared exactly, like in `remote_http.py`. That means `nomic-embed-text` from
Ollama and `nomic-ai/nomic-embed-text-v1.5` from vLLM count as different models, and every machine
has to use the same spelling. I'd rather be strict here than guess. Even the same model isn't always
compatible with itself: Workers AI runs `bge-base-en-v1.5` with mean pooling by default, and
Cloudflare says those vectors don't work with CLS pooling.

The `index` field is my addition, see [question 1](#open-questions).

### On startup

`CloudflareStorage.initialize()` checks the dimension of the index first, then the marker:

| Marker | Mode | What happens |
| --- | --- | --- |
| none | Workers AI | Write the configured model, log that it was assumed, start |
| none, store is empty | external | Write the model, start |
| none, store has memories | external | Refuse |
| `ready`, same model | either | Start |
| `ready`, different model, store is empty | either | Write the new model, start |
| `ready`, different model, store has memories | either | Refuse |
| `migrating` | either | Refuse, even if the target is the model we're configured for |

"Empty" means no live rows in D1. The row about a different model and an empty
store matters more than it looks. Someone installs hybrid, starts it once, and only then turns on
the external API. Without that row they'd be refused with nothing stored.

A wrong index dimension has to raise `EmbeddingModelMismatchError` too. Hybrid only stops for that
error. For anything else it drops Cloudflare and carries on with the local database, so a plain
`ValueError` would end up as one warning in the log.

If D1 can't be reached, hybrid keeps running locally like today. That's fine here, because nothing
gets written to Vectorize in that case.

The HTTP server exits when it's refused. The stdio server stays up and every tool call returns the
error. `memory status` also shows the error on these two backends.

Four scripts would write the wrong model into a store without a marker, so they need fixing in the
first PR. `delete_orphaned_vectors_fixed.py` and `find_cloudflare_duplicates.py` pass the local
model name to `CloudflareStorage`. `migrate_to_cloudflare.py` and
`add_relationship_type_column_cloudflare.py` pass none and get the default.

### In the local database

The D1 row says nothing about the SQLite file on each machine, and other `sqlite_vec` processes can
open that file without ever talking to Cloudflare. So I'd put the same row in the local `metadata`
table, without the index name.

It's written in external mode and by the scripts that re-embed. Any process that opens the file
checks it if it's there. If it isn't, `sqlite_vec` behaves like today, and external mode refuses if
the database already has memories.

Two things in the current code get in the way. An empty database that was created with a
384-dimension model can't be opened with a 768 one, which is exactly the "installed first,
configured later" case again. If there are no memories, we should just recreate the vector
table and rewrite the marker.
And `SqliteVecMemoryStorage.initialize()` turns every exception into a plain `RuntimeError`, so the
mismatch error has to be let through.

`migrate_embeddings.py` already saves an `embedding_model` key, but nothing reads it and
`regenerate_embeddings.py` doesn't update it. It can't be trusted, so this is a new key.

### On each vector

Every vector we upsert also gets the model name in its metadata (`_memory_vector_metadata()`). The
name and the vector travel in the same upsert, so they always match. This is what makes resuming
possible.

## Migrating

### What the user does

1. Update every machine to the new release and start each one once with the old settings. That
   records the current model.
2. Wait until `/api/sync/status` shows nothing pending, then stop everything that writes to this D1
   database, on every machine.
3. Create the new index: `npx wrangler vectorize create <name> --dimensions=<n> --metric=cosine`
4. On one machine, set the source, the API values and the new index name.
5. Run `regenerate_embeddings.py --dry-run`, then run it for real.
6. On each other machine, change the same settings and run the script. The Cloudflare side is
   already done, so it only redoes the local database.
7. Start everything again and try a few searches.
8. Delete the old index once you're happy.

The script migrates to whatever is configured, so going back to Workers AI is the same command. The
local database then goes back to the local model.

Nothing changes for people who run this script on plain `sqlite_vec` or with the HTTP secondary.

If the dimension stays the same, step 3 can be skipped and the vectors are overwritten in place. I'd
still recommend a new index, because then the old vectors stay untouched and you can back out for
free until the migration is finished. The catch is the free plan: it includes 5 million stored
dimensions, and two 768-dimension indexes reach that at roughly 3,250 memories.

Vectorize stops at 1536 dimensions, so `text-embedding-3-large` won't fit at its full 3072.

### What the script does

1. Check that the API answers, and that the index exists with the right dimension and cosine
   distance. `--dry-run` also counts what needs a new vector, and stops here.
2. Set the marker to `migrating`, but only if it hasn't changed since we read it. If it already says
   `migrating` to the same target, we're resuming. If it names another target, stop, unless the user
   passes `--switch-target`.
3. Go through the live rows in D1 page by page. Read their vectors back with `get_by_ids`, skip the
   ones that already carry the new model name, and embed and upsert the rest.
4. Do that again until a pass finds nothing to do. Vectorize needs a few seconds before a new vector
   can be read back, so the script pauses between passes. If it never settles, give up with an error
   and stay in `migrating`.
5. Set the marker to `ready`, again only if it's still the one we wrote.

The last pass doubles as the verification, because it has just read back a new vector for every live
memory. If the store is already on the target model and nothing is missing, the marker isn't touched
at all.

Then the local database. All vectors are computed first. After that, a single transaction recreates
`memory_embeddings`, fills it, clears `embedding_pending` and writes the local marker. This part
always redoes everything, because local vectors don't carry a model name. Graph edges are kept.

A few things the script has to get right:

- It has to go by the rows in D1. The local database can have different ones.
- Large memories are in R2, and their D1 row only holds `[R2 Content: <key>]`. The script has to
  load the real text, or it will embed that placeholder.
- It has to use `vector_id`. For restored memories that isn't the content hash.
- Cloudflare blocks the API for five minutes after 1,200 requests in five minutes, and
  `_retry_request()` gives up after about seven seconds. The script has to pace itself. At 20 ids
  per `get_by_ids`, 10,000 memories take a bit over 1,000 requests.
- The external API takes 32 texts per request, and one bad text fails all of them. The script has to
  retry those one by one to find out which memory it was.

If the model really rejects a memory, for example because it's too long, the others still go
through. The script lists what failed, exits non-zero and stays in `migrating`. That alone would be
a trap, since nothing starts in that state and you couldn't even delete the memory. So there's
`--skip-failed`, which removes the old vectors of those memories and finishes. They stay stored and
tag search still finds them, but semantic search doesn't. Locally they simply have no vector.
Setting `embedding_pending` would be wrong here, because that hides them from tag search too.

### If it gets interrupted

Run it again. It works out what's left by asking Vectorize: a memory is done when its vector carries
the new model name. No name counts as not done.

Running it twice is safe, because a memory always has the same vector id and an upsert replaces
what's there. The worst case is that some memories get embedded a second time.

| Interrupted | What's left | Starting the service | Running the script again |
| --- | --- | --- | --- |
| Before `migrating` is set | Nothing changed | Works with the old settings | Starts from the beginning |
| During the Cloudflare part | Some new vectors, some old | Refuses | Does only what's missing |
| Upsert arrived, answer got lost | Same | Refuses | Skips it or writes it again |
| Before `ready` is set | All vectors new | Refuses | Finds nothing to do and finishes |
| During the local part | Cloudflare done, local unchanged | Refuses | Redoes the local part |

The local part doesn't need its own `migrating` state. Until the transaction commits, SQLite still
has the complete old table.

There's a throwaway prototype behind this. It uses the real storage classes, with Cloudflare faked
at the HTTP layer:

- The Cloudflare part was killed at every request, before and after the server handled it, in place
  and into a new index. All 704 runs were fine after one rerun. `--abort`, `--switch-target` and
  `--skip-failed` were tested with interrupted runs too.
- The local part was killed at every SQL statement, 36 times in total. The database was always
  completely old or completely new.

It hasn't run against a real Cloudflare account yet.

### Backing out

Usually the best way out is forward: run the script again.

When migrating into a new index, `--abort` puts the old marker back. The old index was never
touched, so nothing has to be embedded again and the old settings work as before. For this the
script keeps the old marker inside the new one, as `previous`. It only does that while the old index
is still clean. When migrating in place, or when there was no marker to begin with, there's no
`previous` and `--abort` refuses.

In place, the way back is to put the old settings in and run the script with `--switch-target`. It
embeds everything that doesn't carry the old model's name, so the store ends up on one model again.

The "only if it's still the one we wrote" in step 5 matters here. Without it, a script still running
on another machine sets `ready` right over the abort. The prototype had exactly that bug.

Once a migration is finished, going back is a normal migration and costs a full one. Vectors from
before the first PR have no model name, so they're all embedded again, even if the old index still
exists.

### What I decided against

Keeping a list of finished ids in D1 looks simpler, but the list and the vectors can disagree: an
upsert can get lost, or a writer nobody stopped can overwrite a vector afterwards. Saving only the
last finished id has the same problem, and one memory that fails blocks everything behind it. If
reading vectors back turns out too slow on a real index, the list is my fallback.

## Limits

- Old releases don't know about the marker. If someone starts one after the migration, it still
  writes Workers AI vectors. `--dry-run` finds those memories and running the script again fixes
  them.
- The check only runs at startup. A laptop that slept through the migration wakes up and keeps
  writing with the old model. Same fix. `health_probe()` could look at the marker later on, but I'd
  leave that out for now.
- We record the name of a model, not its weights. If a model changes under the same name, nothing
  notices, and the script sees nothing to do. Migrating into a new, empty index redoes everything.
- Nomic models expect `search_document:` and `search_query:` in front of the text. We don't add them
  for `sqlite_vec` today and this doesn't change that. Adding them later means embedding everything
  again.
- Search thresholds may need adjusting, because scores differ between models.

## The two PRs

The first one has the setting, the external path in `CloudflareStorage`, the retries, both markers,
the model name on each vector, the startup checks, the script fixes and the user docs.

It also has to teach the scripts that write local vectors about the local marker, because they open
the file directly and skip the startup check. Otherwise someone runs `migrate_embeddings.py` with
another 768-dimension model, the marker still names the old one, and we have the mixed state you
wanted to rule out between the two PRs. So `migrate_embeddings.py` writes the marker, and the three
`repair_*` scripts that fill in vectors refuse if their model is a different one.

The second one is the migration itself. `regenerate_embeddings.py` needs a few changes for it:

- It opens storage through `create_storage_instance()`, which starts the sync for hybrid and would
  be refused by the new check. It has to open both sides itself.
- It can't change the dimension, and it doesn't work on `cloudflare` at all.
- It exits with 0 even when memories failed.

Until the second PR is out, people with memories in Cloudflare can't switch. The error should say
so, tell them to go back to `workers_ai`, and link here until there's a proper guide. People coming
from `sqlite_vec` with an external API aren't stuck: `migrate_embeddings.py --keep-graph` embeds
their database once more and writes the marker.

Tests for the first PR:

- every row of the startup table, for `cloudflare` and `hybrid`
- start once with the defaults, then switch to external mode while nothing is stored
- a wrong index dimension stops hybrid and doesn't leave it running locally
- the URL without the setting changes nothing
- in external mode both sides call the API, and Workers AI is never called
- when the API fails, a write fails and stores no vector, and a search raises an error
- `migrate_embeddings.py` updates the marker, and the `repair_*` scripts refuse a different model
- a plain SQLite process under `MCP_HYBRID_SYNC_OWNER` uses the external model

And for the second:

- interrupt it at every request, run it again, check every vector
- large, restored and deleted memories, and named stores
- an interrupted local part leaves the database as it was
- `--abort`, including while another run is still going
- a memory the model rejects, with and without `--skip-failed`
- `--switch-target` back to the old model, in place

All of them use real sqlite-vec storage. `_cloudflare_fakes.py` already runs the D1 statements as
real SQL, so it only needs a fake Vectorize that can be slow and can fail on a chosen request.

## Open questions

1. Can I add the index name to the marker? You didn't want to read meaning out of it, and this
   doesn't, it only checks whether it's the same. Here's the case I'm worried about: machine A moves
   to a new 768-dimension index. Machine B gets the new model but keeps the old index name. Model
   and dimension match, so B starts and writes new vectors into the old index. I'd refuse when the
   name is different. Only for a marker we assumed during an upgrade I'd log a warning, so upgrades
   stay quiet. Those markers would carry `"assumed": true`.

2. Is the marker in the local database okay? It adds a check to `SqliteVecMemoryStorage`, but only
   where the row exists. The downside is for people who already use `sqlite_vec` with an external
   API and want to move to hybrid. Their database has no marker, so they have to embed it once more
   even though the vectors are fine. We could avoid that by letting `sqlite_vec` record its external
   model on first start, like you decided for Workers AI. But then those users also get the strict
   check when they change models.

3. What should happen to `migrate_embeddings.py`? After the second PR, `regenerate_embeddings.py`
   can change the dimension too. But the old script also makes a backup and clears the graph edges
   by default, so they aren't quite the same. I'd keep both for now.

4. How many ids does `get_by_ids` take? Other projects report a limit of 20, and I couldn't find a
   number in Cloudflare's docs. That needs a try on a real index before
   the second PR, and so does how long a new vector takes to show up.

## Links

- Vectorize [limits](https://developers.cloudflare.com/vectorize/platform/limits/),
  [pricing](https://developers.cloudflare.com/vectorize/platform/pricing/) and
  [client API](https://developers.cloudflare.com/vectorize/reference/client-api/)
- [`get_by_ids` over REST](https://developers.cloudflare.com/api/resources/vectorize/subresources/indexes/methods/get_by_ids/),
  with metadata in the example response
- [Cloudflare API rate limits](https://developers.cloudflare.com/fundamentals/api/reference/limits/)
- [bge-base-en-v1.5 on Workers AI](https://developers.cloudflare.com/workers-ai/models/bge-base-en-v1.5/)
- [nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5)
- [ADR-0014](../adr/0014-embedding-version.md), which defines the model identity as name and dimension
- [External embeddings today](../deployment/external-embeddings.md)
