# memtrunk-memory

Self-hosted long-term memory service for MemTrunk. It has a capture inbox, on-device enrichment,
hybrid recall (lexical, dense and concept) with an optional rerank stage, injection and
consolidation. It owns its database (`MEMORY_DATABASE_URL`), its Alembic history, its settings and
its tests. It imports nothing from the application that hosts it. The host application pushes
what it decides and registers extensions. Memory sends its own events out through an outbox. This file is for operators who run the memory service and for developers who work on the package.

The package is pre-1.0. The public surface, `memtrunk_memory.api`, is not stable yet. The version
number lives in `pyproject.toml`.

## Contents

- [Layout](#layout)
- [Run and test](#run-and-test)
- [Run the service](#run-the-service)
- [Project sharing](#project-sharing)
- [Saved recall blocks and erases](#saved-recall-blocks-and-erases)
- [Facts and sessions](#facts-and-sessions)
  - [The entity graph](#the-entity-graph)
- [Summarizer chain writes](#summarizer-chain-writes)
- [The digest queue](#the-digest-queue)
  - [Memory off during a job](#memory-off-during-a-job)
  - [Memory off and a direct remember write](#memory-off-and-a-direct-remember-write)
  - [A delete of a user with memory off](#a-delete-of-a-user-with-memory-off)
- [Lock files](#lock-files)
- [Configuration](#configuration)
  - [Subagent turn facts](#subagent-turn-facts)
- [The local engine](#the-local-engine)
  - [The embedding provider](#the-embedding-provider)
  - [The warm local service](#the-warm-local-service)
  - [Recall depth and cost](#recall-depth-and-cost)
  - [Local selection](#local-selection)
  - [Install into a coding CLI](#install-into-a-coding-cli)
  - [Which commands download the model](#which-commands-download-the-model)
  - [A turn is always recallable](#a-turn-is-always-recallable)
  - [Local consolidation](#local-consolidation)
  - [`memtrunk status`](#memtrunk-status)
  - [Measured times](#measured-times)

## Layout

| Path | What |
|------|------|
| `memtrunk_memory/` | The package. `api.py` is its single public surface. `_facade/` holds the per-domain exports |
| `memtrunk_memory/app.py`, `auth.py`, `roles.py`, `__main__.py` | The standalone service: FastAPI app, credentials, `MEMORY_ROLE`, the `memtrunk-memory` command |
| `memtrunk_memory/shared/models.py` | `MemoryBase` and every ORM model |
| `memtrunk_memory/migrations/` | Memory's own Alembic history. The head is `0025_facts_hnsw_index` |
| `Dockerfile` | The service image (hash-locked install, uid 10001, `/healthz` probe) |
| `alembic.ini` | Alembic config. Run it from this directory |
| `tests/` | The package's own suite and its `conftest.py` |
| `requirements.lock`, `requirements-dev.lock` | Hash-locked runtime and dev sets |

## Run and test

```bash
cd memory
uv venv --python 3.14
uv pip install -c requirements-dev.lock -e ".[dev]"
uv pip install -e "$(git rev-parse --show-toplevel)/embedder" --no-deps
uv pip install -e "$(git rev-parse --show-toplevel)" --no-deps
python -m pytest -n auto --dist=worksteal -q
python -m alembic heads        # exactly one head: 0025_facts_hnsw_index
```

The two extra install lines add the sibling packages `embedder_service` and `memtrunk_benchmarks`
from the root of the checkout.
Six test files import `memtrunk_benchmarks`. One test skips itself when `embedder_service` is missing.

The suite runs on SQLite (`create_all` over `MemoryBase.metadata`). The Alembic history is
PostgreSQL-only. `tests/test_package_self_contained.py` is the self-containment gate. It fails
when a file under this directory imports the host, reaches a path outside this directory, or
drifts from `pyproject.toml`, `.env.example` or `alembic.ini`.

A statement with bound parameters that relies on a partial or expression index needs a check
through a pooler. PgBouncer reuses one prepared statement for each query text. From the sixth
execution, PostgreSQL can switch to a generic plan, and a generic plan cannot match such an index.
Run the statement at least 40 times through PgBouncer and confirm that the plan keeps the index.
`_custom_plan` in `memtrunk_memory/repositories/session_memory.py` pins a custom plan for the
read of the latest semantic text. `tests/test_memory_custom_plan_pg.py` proves the pin.

## Run the service

```bash
python -m memtrunk_memory db upgrade                      # create memory's database if needed, then migrate it
MEMORY_SERVICE_AUTH_TOKEN=... python -m memtrunk_memory   # serve on :8084 (MEMORY_SERVICE_PORT or PORT)
python -m memtrunk_memory keys create --user-id U         # mint a service API key (printed once)
python -m memtrunk_memory subagent-turn-facts purge       # dry run: plan to delete hidden turn-fact rows
python -m memtrunk_memory subagent-turn-facts backfill    # dry run: plan to mine turn facts of old runs
python -m memtrunk_memory entities prune                  # dry run: count graph rows that no memory supports
docker build -t memtrunk-memory .                         # the image runs the same command
```

The service binds to `127.0.0.1` by default. `HOST` sets another address, and `HOST=0.0.0.0` accepts
connections from other machines. The Docker image sets `HOST=0.0.0.0`.

`MEMORY_ROLE` is `api` (the HTTP routes), `worker` (the background workers, which start only under
a singleton advisory lock on the database) or `all` (the default). `GET /healthz` is open. Every
`/v1/*` route and `/metrics` need `Authorization: Bearer <MEMORY_SERVICE_AUTH_TOKEN or one of
MEMORY_SERVICE_AUTH_TOKENS>`. `POST /mcp` and `POST /v1/ingest` also accept a service API key.
Use ASCII characters only in a token. The service refuses a bearer value that is not ASCII.

## Project sharing

With the setting `memoryProjectSharingEnabled` on, the members of a project pool recall each other's
memory for that project. The setting is off by default. Two members share only when both belong to
the same organization. The members of one project key can belong to several organizations, and each
organization shares as its own group.

- **A person without an organization shares with nobody.** The manual join (`projects.share`)
  answers with status 400 and the text `Project memory sharing needs an organization. You do not
  belong to one.` The automatic join (`projects.share_fan_out`) answers `joined: false`. A leave
  always works, also while the setting is off.
- **A join needs only your own organization.** The other members of the project key decide nothing,
  so the answer to a join tells nothing about them.
- **The setting keeps the pools.** While it is off, nobody shares and nobody can join. The stored
  pool rows stay, and they work again when an admin turns the setting on.
- **Recall decides for each request.** It compares the organizations in the mirrored principals. A
  pool row that an older version stored for a person without an organization stays in the table and
  has no effect. It works again when that person joins an organization, so the person shares with
  the pool members of that organization.
- **A manual leave covers each linked key.** A path key and a git key can name one project. A leave
  removes the person from the pool of each key that the link map of the person joins to the project.
  Without a mirrored principal, it removes the one key. A leave covers the keys that are linked at
  that time. If you link another key later, leave it again.
- **A manual leave lasts.** The automatic join does not add the person to those pools again. A manual
  join does, for the key that the person names. A project delete keeps the leave, and a user purge removes it. A leave that an older
  version ran left no record, so the automatic join can still undo that one.
- **The member list follows the same rule.** `projectShareMemberIds` in the overview names only
  members of the same organization. A caller with `can_read_all` gets every stored member.
  `sharedProjects` lists each stored membership, also one without an effect, so that the person can
  leave.

A change applies from the next time memory is sent. A memory that a member already received can also
stay in the memory of that member. A saved reply can repeat it, and project sharing can pass that
copy on. A leave, a consent change or an erase of the first owner does not remove the copy.

The path of a home folder holds the name of an account. So a memory of another member shows `~` in
place of a home folder at the start of a path, in the item, the recalled block and a hop. This covers
`/home/<name>`, `/Users/<name>` and `C:\Users\<name>`, also as a `file://` path and as the Windows
folder in WSL or Git Bash. A path also starts after a one-letter option, as in `-I/home/<name>`, and
after a `\n`, `\r` or `\t` that is written as two characters. Your own memory, the stored text and the
rest of the shared text do not change.

- Other paths stay, for example `/srv/home/<name>`, a network path and the path of a web address
  with a host. `/Users/Shared` and `C:\Users\Public` stay, because they belong to no person.
- A path that starts with a slash and follows `}`, `)`, `]` or `%` stays, because a variable or an
  expression can name its start.
  A variable in place of the name stays too, such as `$USER` or `%USERNAME%`.
- A web path without a host, such as `/home/feed`, reads like a folder, so it is shortened too. The
  folder of a service account, such as `/home/<service>`, is shortened too. The same applies to
  `/home` behind another sign, for example in `src/**/home/index.ts` or `'@/home/Card'`.
- A Windows name with a space is shortened as a whole when a separator follows it, or the quote
  that closes the path. Else only its first word becomes `~`.
- Some names stay in part. A Windows name with a comma keeps the text from the comma. A Unix name
  with a space keeps the text from the space. A Windows name of more than four words keeps all but
  its first word.
- A path that is joined to a longer option stays, such as `-isystem/home/<name>`. JSON text that
  escapes its slashes stays too, such as `\/home\/<name>`.
- A name that stands elsewhere in the text stays.

A host that stores recall results can tell its own rows from the rows of other members:

- Each item of `memory_recall` has the boolean field `shared`. It is true when the row is of another
  member of the pool, and false for a row of the caller. A row without an owner counts as shared when
  the search has more than one member. No item holds the id or the name of the other member. The
  `sessionId` of a shared item is `null`, and its `project` is the project of the request. A
  `knowledgeType` of a shared item that is not a known type is `null`. A recalled block and a hop
  then show the role on that line. An item of the caller keeps its values.
- `POST /v1/admin/memories/owned` with `{"ids": [...]}` returns `{"ids": [...]}`: the ids that the
  actor owns now, lowest first. Send 1 to 200 positive integers. The answer is always for the actor,
  also for an actor with `can_read_all`. An unknown id, a deleted id, an id of another person and a
  hidden row are all left out.

A client can ask for its own rows only:

- Send `own_rows_only: true` to `POST /v1/recall`, or pass the argument `own_rows_only` to the tool
  `memory_recall`. The default is false. An in-process host passes `own_rows_only=True` to
  `build_recalled_memory_deadlined` or `execute_mcp_recall`.
- The search, the ranking and the character budget of that recall then read only rows of the caller.
  A hop with the loop context of that recall does too.
- The reply holds `own_rows_only: true`, and the tool result holds `ownRowsOnly: true`, also when
  the recall returns nothing. That is how a client sees that the service knows the option. A service
  without it does not add the field.
- With `memoryLedgerEnabled` on, recall saves its blocks, see
  [Saved recall blocks and erases](#saved-recall-blocks-and-erases). A saved block of a recall over
  the pool is not sent with the option, also when it shows only your own rows. The same applies to
  the saved blocks of a session after a hop over the pool, and after a request without the option
  that can run one. It also applies to a block that a host saved without `sources`.
- A request without the option does not use the saved blocks of a session that a recall with the
  option wrote, also without a pool.
- A normal request that reads the saved blocks drops those that it cannot use. It runs its own
  recall when it has a query. A side request sends no saved block then, and drops nothing. The copy
  of a parent block to a subagent follows the same rule. This rule drops no block between two
  requests of the same kind, except after a hop that a host saved without `sources`.
- A hop does not tell if its request had the option. So when a request with the option ran no recall
  of its own, a request without it can send the block that such a hop saved. It also runs its own
  recall when it has a query and the session has had none.
- `POST /v1/recall` refuses a field that it does not know, with status 422. The error names the
  fields. The tool `memory_recall` ignores an argument that it does not know.

## Saved recall blocks and erases

With the setting `memoryLedgerEnabled` on, recall saves each recalled block in process memory. Later
requests of the same session send that block again. With project sharing, one block can hold rows of
more than one user. A block with an agent report also has a [consent rule](https://github.com/pythonlessons/memtrunk/blob/main/docs/how-it-works.md#optional-settings-for-the-blocks).

An erase of a user clears each saved block that holds rows of that user. Other blocks stay. The clear
runs when the erase ends. A recall or a hop that is still running in the same process at that time
sends and saves nothing of these rows. [Erases and other processes](#erases-and-other-processes)
states what the other processes do.

- Session removal, project delete, user purge, principal delete and principal prune clear. A dry run
  of the purge clears nothing.
- A principal push that takes a user out of their organization clears too, because the user no
  longer shares with the old pool members.
- The same functions of `memtrunk_memory.api` clear too. A function that takes your database session
  clears after your outer commit. If your session joins a transaction that you commit on the
  connection, commit the session and then the connection. On SQLite, call
  `reset_owner(user_id=...)` after that commit too.
- The retention sweep, the archive sweep and the document sync do not clear saved blocks.

### Erases and other processes

On PostgreSQL an erase reaches each process of the database. The transaction that erases also stores
an erase mark for the user. A request that uses saved blocks reads the marks before it reads memory
rows. When the mark of an owner of a saved block changed, the request drops the block and runs its
own recall. A side request then sends no saved block and writes nothing. A failed read of the marks
has the same effect, and that request saves no block.

- A mark is a row of the table `memory_setting` with the key `memoryEraseMark.<number>`. The number
  is from 0 to 63 and comes from a hash of the user id. Two users can share a number. An erase of
  one then also costs the other one a new recall.
- A block with unknown owners is dropped after each erase.
- The read is one statement in each request that uses saved blocks, in a transaction of its own.

Limits:

- A recall that reads its rows before another process commits the erase can send that block one
  time. The next request drops it.
- A process with an older version writes no mark and reads none. While such a process runs, restart
  each process that serves recall after an erase.
- SQLite has no marks. The clear works in the process that runs the erase only.
- A host that deletes memory rows in its own way must call
  `clear_saved_blocks_on_commit(session, user_id)` of `memtrunk_memory.api`, and then commit that
  session. Call it in the transaction that deletes, so that both commit together.
  `reset_owner(user_id=...)` works in one process only.
- Under REPEATABLE READ or SERIALIZABLE, an erase can fail with a serialization error. This happens
  when another erase with the same mark number commits after your transaction started to read. Run
  your erase again.
- The sessions of the host must use the engine that you gave to `use_memory_engine`, or a copy of it
  from `execution_options`. An erase through another engine stores no mark.
- The engine must give each session its own connection. On one shared connection, a rollback of one
  session also undoes the work of another.
- The marks need a connection that reads its own writes. Do not send the reads of memory to a replica
  that lags behind.
- A session that joins a transaction of your connection keeps its mark rows locked until you commit
  that transaction. Commit soon after the erase. Until then, another erase with the same number
  waits, and it can reach its statement timeout.

### The recall switches and a saved block

A saved block records the project of each of its rows. This covers your own rows, the rows of other
members, the rows that a hop added and the rows that a subagent copied. A search over a pool also
keeps the numbers of rows that no block shows. A row of another member can be under a project key
that your switches do not cover. So memory also records the project of each pool that the session
searched. Before the block goes out again, memory checks each of these projects with the recall
switches of the request.

- When recall is off for one of these projects, memory sends no part of the saved block.
- A normal request then drops the block, unless recall is off for the project of the request. If it
  has a query, it runs its own recall.
- A side request sends no saved block and writes nothing.
- A request for a project with recall off gets no memory, as before.
- A row with no project needs no record.
- A session also keeps the numbers of found rows that a block does not show. When a normal request
  keeps a saved block, memory removes each of these numbers whose project has recall off. A request
  that already holds the list of numbers keeps it. A number that goes into that old list later also
  goes into the new list.
- Memory does not send a block with unknown projects while recall is off for any of your projects.
  `append_hop_entry` without `sources` saves such a block.
- The check runs no statement, because the request reads the switches already.
- A saved block goes out only when this rule and the rule of
  [`own_rows_only`](#project-sharing) both allow it.

### The entity tools

`memory_entities` and `memory_graph` show an entity when a note that mentions it is in a project
with recall on, or has no project. The count and the two times of the entity hold those notes only.
While a project is off, the two times come from the `ts` of these notes. With no project off, the
tools show the stored times. A stored time can be the time of a write, so the two can differ.
`memory_graph` shows a relation when a note that states it passes the same rule, and both ends show.
The page size counts after this filter. The console reads do not filter by the switches.

Each call of these tools reads your recall switches, also a call with no project. These limits apply
while recall is off for any of your projects:

- An entity with no mention does not show.
- The name and the type of an entity can come from a note of a project that is off. So can the weight
  and the validity times of a relation.
- `memory_status` counts all your entities and relations.

### The pool check

A saved block records, for each row of another member, the member, the project of the pool and the
project of the row. Before such a row goes out again, memory reads the setting, the pool, the
principals and the project consent of the member. It uses the rule of a new recall. The check needs
no event, so it also sees a change that another process committed.

- When one record no longer holds, the whole saved block is dropped. If the request has a query, it
  then runs its own recall. A side request sends no saved block and writes nothing.
- A recall checks once just before its block goes out. When that check fails, the request gets no
  block. `memory_recall` then returns no items.
- A hop reads the pool of the request again before it searches. It can only search fewer members
  and keys than its caller names. When a row that it found fails the check, it shows the rows of the
  caller only.
- The loop context names that pool in `pool_project`. It holds the field only when the search has
  more than one member. A hop without the field shows the rows of the caller only. A host that
  forwards the loop fields to the hop route, or that calls `run_hop`, must pass `pool_project`.
- While `memoryCrossProject` is on, a recall pools nobody. A saved block with shared rows is dropped
  then.
- A check that cannot run counts as failed. A block with rows of the caller only needs no check and
  no extra statement. A hop with `pool_project` whose caller names
  other members reads that pool in each case.

| How you run memtrunk | Saves blocks | What you do after an erase |
|---|---|---|
| One HTTP service process, `MEMORY_ROLE` `all` or `api` | Yes | Nothing. The service refuses more than one worker |
| Several processes that serve the API, on PostgreSQL | Yes, each its own | Nothing |
| Several processes that serve the API, on SQLite | Yes, each its own | Restart each process that did not run the erase |
| `MEMORY_ROLE` `worker` | No | Nothing |
| The warm local service, `memtrunk mcp` and the hook commands | No | Nothing |
| Your own program that calls `memtrunk_memory.api` | Yes, when it calls the recall or hop functions with a pin key | On PostgreSQL nothing. On SQLite, restart each process that did not run the erase |

An erase can also run in a process that does not serve recall, such as an admin script. On PostgreSQL
its mark reaches the processes that serve recall. On SQLite, restart each of them.

If your program runs a hop itself, pass a new `RowSources` object for each hop to `run_hop`. Give the
same object to `append_hop_entry`. Without it, a hop shows no agent report, and a save is refused while
report recall is on or if an erase ran in the last 10 minutes. A block saved without it is cleared by
each later erase. With auth on, such a block is not sent again, because nothing can check its pool.
On PostgreSQL it is not sent again either, because it holds no erase marks. The next request drops
the saved blocks of the session and runs its own recall.

### A user purge in batches

A user purge deletes in batches, and each batch commits on its own. The chunks, concepts and entity
mentions of a memory go in the transaction that deletes the memory. So a purge that stops part-way
leaves none of them behind. Run it again to delete the rest.

An add-on can store rows of its own from the captured turns, the memories and the injection events.
The purge calls `erase_user` of its erasure provider in the transaction that deletes the last rows
of each of these three tables. A purge does not stop capture or recall. A turn, a memory or an event
that a live writer adds after the purge drained its table stays. A count after the purge shows it.
A second purge deletes it and calls `erase_user` again.

## Facts and sessions

A session is one user, one project and one session id. The wording of a stored fact comes from one
session. The limits below give the exceptions.

### A restated fact

- When a session states a stored fact of its own again, memory adds the new source to the fact.
- When another session states it, memory stores that claim as its own row in the tier `restated`.
  Memory closes that row behind the stored fact. The row keeps its own text and source. The stored
  fact still gets more confidence and importance. A source that is missing, or that has no session, counts as
  another session.
- A second restatement by the same session folds into the row of that session. So each other
  session that restates a fact usually adds one row. A sweep that merges two facts can leave two
  rows of one session. A claim with no known session adds a new row each time.
- The duplicate sweep follows the same rule. The fact that stays keeps its own sources. A duplicate
  of another session becomes a restatement.
- An erase or another change can commit while a writer waits for a model call. When a stored row that
  a claim repeats or corrects is then gone, the writer stores nothing. A digest runs again and sees
  the new state, and the stage that mines old digests keeps them for a later run. A report or a
  subagent run allows one paid attempt, so it stores no facts. A row that a correction or the sweep
  closed is not gone.

An erase of a session then works as follows.

- When you erase the session of the fact, the oldest restatement takes its place. The other
  restatements then point to it, and the new fact counts each of them as a repetition. A closed
  fact stays closed, so an erase does not undo a correction.
- When you erase a session that restated the fact, only its own row goes. The stored fact stays.
- A project delete and a delete of the rows with no project hand facts over in the same way. A
  restatement takes over in its own project only.

No search shows a restatement, and lists and counts hide it. `GET /v1/admin/memories?tier=restated`
shows it, and `GET /v1/admin/export` holds it. An importer must not send `restated` as a tier. The
ingest API accepts only `working`, `episodic`, `semantic`, `procedural` and `knowledge`. The session
list of a project leaves restatements out of its counts. A session that holds only restatements
stays in the list, so that you can erase it.

### Secrets in derived memories

Each row that a model reply gives passes `scrub_for_storage` (`shared/text_scrub.py`) before the
quality gate, the embedding, the duplicate check, a prompt and the insert. A writer of a claim, a
digest or a name calls `scrub_derived_text`, which returns an empty string when only a redaction
remains. The writer then drops the record. A new writer of a derived row must call it.

When a masked token or key starts the value of a secret key name, an `X-API-Key` header or an
`Authorization` header, the scrub hides the rest of that value too, up to white space, a quote or
the end of the value. For example, `token=<token>,latency_ms=12,route=/v1/messages` becomes
`token=***redacted***`. Punctuation at the end stays, and the next key name is read on its own. The
rest also stays when it holds only further `name=value` pairs whose names hold letters, `_` and `-`
and whose values are under 8 characters with no `.`, as `&page=2`. The forms and the limits are in
[Secrets in stored memories](https://github.com/pythonlessons/memtrunk/blob/main/docs/how-it-works.md#secrets-in-stored-memories).

### Known facts in a prompt

The digest, the facts of an agent report and the subagent turn facts can show stored facts to the
model, so that it does not state one again. A prompt shows facts of its own session only.

- A fact qualifies when each of its sources is in that session. A fact with no source counts by its
  own session. A restatement is never shown.
- The first digest of a session has no known facts, so it needs no embedding for the lookup.
- `memoryKnownFactsEnabled` (default on) turns the block on or off. `memoryKnownFactsK` (default 20,
  0 to 100) is the most facts in it. `memoryKnownFactsMaxChars` (default 4000, 0 to 40000) is its
  character budget.
- The lookup compares the query with each qualified fact. It reads at most the newest 500 facts that
  name the session.

The model does not see the claims of other sessions. So a correction across sessions depends on the
duplicate check. For example, one session says that the port is 4000, and a later one says that it
is 5000. Both claims stay latest in these cases:

- `memoryDedupAdjudicatorEnabled` is off, or no summarizer can serve the check.
- The two claims are too far apart for `memoryDedupCandidateFloor`.
- The verdict is below `memoryDedupAdjudicatorConfidenceBar`.

### Limits

- Rows that exist before the upgrade do not change. A fact that already has sources of two sessions
  still makes an erase of one of them refuse. No prompt shows it.
- A session erase takes a session of any size up to 100,000 memory rows in one call. This number
  counts the rows of the named sessions and the rows that derive from them.
  - An erase of 100,000 rows with 10,000 relations, 5,000 restated rows and 50,000 entity mentions
    took 31 seconds on a busy test machine with PostgreSQL 16. Its longest statement took 1.1
    seconds of the 5 second statement limit. The rows had short texts and no vectors. The erase
    holds the erase lock of the user in that time.
  - A test erase of 500,000 rows had 50,000 relations, 25,000 restated rows, 250,000 entity
    mentions, short texts and no vectors. On a busy test machine, PostgreSQL 16 completed it with
    the default 5 second statement limit in 121 seconds. Its longest statement took 3.3 seconds. A
    second run with no limit took 136 seconds, and its longest statement took 4.7 seconds. SQLite
    took 33 seconds with its database file on a RAM disk. Each setup ran once. The bound stays at
    100,000 rows, because some PostgreSQL statements took more than half of the statement limit.
  - The project accepts this bound
    ([issue 193](https://github.com/pythonlessons/memtrunk/issues/193)). A larger bound needs a new
    measurement.
  - The time of an erase follows the erased rows, and also the entity mentions of the entities that
    it touches, the mentions of other rows included. A slower database can reach the statement
    limit below 100,000 rows. The erase then fails and deletes nothing.
    `MEMORY_DB_STATEMENT_TIMEOUT_MS` sets the limit.
  - PostgreSQL 13 and older versions do not hash the id set, so a large erase is slow there.
- A session erase refuses and deletes nothing in these cases:
  - The call reaches more than 100,000 memory rows.
  - A row of the named sessions names a source that exists and that the erase does not remove.
  - A row that only derives from them names a source that the erase does not remove. This also
    counts a source that is already gone.
  - A row that derives from them is in another project.
  - The source list of a row or a relation that the erase reaches is not a list of memory ids.
- [The entity graph](#the-entity-graph) says what a delete does to the graph.
- An erase of a session with many restated facts takes long. On PostgreSQL, on a busy machine with
  random vectors, one session with 1500 restated facts took 11 seconds. A session with 4900 took 51
  seconds. Without the two vector indexes, they took 2 and 6 seconds. On SQLite, they took 1 and 3
  seconds. The erase holds the erase lock of the user in that time. A worker of that user that
  finishes then discards its result. [A restated fact](#a-restated-fact) names the work that runs
  again.
- PostgreSQL can end a session erase or a project delete because of a deadlock. Memory then runs it
  again, three attempts in all. A host that calls `remove_session_memory`,
  `session_memory_delete_by_project` or `capture_inbox_delete_by_project` runs its own transaction,
  so it must run that whole transaction again itself.
- The two stages that mine old digests can still store a fact with sources of several sessions. They
  read only digests from before the current writer.
- An erase does not undo a correction.
- The rows of restatements grow with the number of sessions. In a synthetic SQLite test, 200
  sessions stated the same 20 facts. The store got 3980 more rows and grew by 9 MB.

### The entity graph

The graph holds entities, mentions and relations. A mention links an entity to a memory. A relation
links two entities, and it lists the digests that state it.

Each delete of memory rows changes the graph in the same transaction. This covers the session erase,
the project delete, the retention sweep, the sync of a knowledge document and the purge of hidden
rows. The user purge deletes every graph row of the user.

- The mentions of the deleted rows go.
- A relation keeps the sources that still exist for the user. With no such source, the relation
  goes. A missing source does not make a session erase refuse for a relation.
- A relation that loses a source gets the default weight of 0.5, because memory keeps only the
  highest weight of all sources. A validity start becomes the time of the earliest remaining source.
  An empty start stays empty. The creation time becomes the earliest time at which memory stored a
  remaining source. A closed relation stays closed, with its end and its successor.
- An entity with no mention and no relation goes.
- A kept entity gets its mention count again. Its first and last seen times become the earliest and
  the latest time of the memories that still mention it. An entity that only relations name keeps
  its times.
  - Each delete reads all mentions of the entities that it touches, so its time grows with them. In
    a test on a busy machine, a retention delete of 500 rows touched 20 entities with 110,000
    mentions each. It took 2 seconds on PostgreSQL 16, and its longest statement took 0.3 seconds.
    Right after a bulk load with no `VACUUM`, one statement took 4.3 seconds of the 5 second limit.
  - After a large import on PostgreSQL, run `VACUUM (ANALYZE)` on `session_memory`, `memory_entity`,
    `memory_entity_mention` and `memory_relation`. Do this before the first erase or retention
    sweep.

A kept entity keeps its name and its type, because no row stores which memory gave them. So both can
come from a deleted memory. The name can differ from the text of the remaining memories in letter
case, in spacing and in punctuation at its start or end. Case folding also treats some letters as
equal, for example `ß` and `ss`. For a name of more than 200 characters, memory compares only the
first 200.

On PostgreSQL, one lock for each user covers the graph of that user. A delete and an entity writer
of the same user take turns, and two users do not wait for each other. A project delete, a session
erase and a user purge also wait for the erase lock of the user. A writer of derived rows holds it
until its commit. A wait for one of these two locks can take 30 seconds, or the statement timeout
when that is longer. The enrichment writes the entities of at most 10 memories of one user in one
transaction. When a lock, a time limit or a deadlock ends such a transaction, it runs again, three
attempts in all. A memory that the enrichment handles while an erase of its user runs gets no
entity.

#### Remove old graph rows

A delete of an earlier version could leave graph rows that no memory supports. One command counts
them, and it deletes them only with `--delete`:

```bash
python -m memtrunk_memory entities prune [--user ID ...]
python -m memtrunk_memory entities prune [--user ID ...] --delete
```

- It removes a relation that names memory rows of which none exists, a mention of a memory that does
  not exist, and an entity that then has no mention and no relation.
- A relation with one existing source stays as it is, with its source list. A relation with an empty
  source list also stays.
- It changes a row that a stored memory supports in one case only. An entity that loses a mention of
  a memory that does not exist gets its count and its times again.
- Without `--user`, it covers every user. It prints user ids and counts, never a name.
- It can run while the service runs. It works in batches of 500 rows of one user. It skips a user
  whose erase runs, and then it exits with code 2. Run it again for that user.
- A SQLite file with no table rebuild yet (`shared/platform/sqlite_ids.py`) can give a deleted id
  to a new memory. An old relation that names such an id looks supported, so it stays.

## Summarizer chain writes

A summarizer chain is the ordered list of model candidates of one user for one task.
`PUT /v1/admin/summarizer` replaces the whole chain of one task.

`GET /v1/admin/summarizer` gives each task a `version`. Send that value as `expectedVersion` in the
write. If the chain changed after you read it, the service answers 409 and stores nothing. Read the
chain again, then save again. Of two writes with the same version that each store a candidate, only
one works. A write without `expectedVersion` replaces the chain with no version check. An empty chain
has a version too. It is the same for each empty chain. So an old empty version works again when a
chain is empty again. A write of an empty list on an empty chain changes nothing, so the same version
still works.

A write that omits `apiKey` keeps the stored key of the candidate with the same `id` in the same
task, when the key source stays `raw`. The key is kept only for the same `provider` and `baseUrl`.
A missing `baseUrl` and an empty one are the same. Otherwise the strings must be equal. If such a
candidate holds a key and one of the two changes, the service answers 422 and stores nothing. So a
client that changes the URL or the provider sends the key again. An empty `apiKey` clears the key.

## The digest queue

With consolidation on, the worker digests the sessions that went idle. Each session has one job in
a queue. These settings bound the work of a job. A stored value outside the bounds counts as the
nearest bound.

| Setting | Default | Meaning |
| --- | --- | --- |
| `consolidationMaxChunksPerRun` | `12` | 0 to 100. The chunks that one run of a job digests. A chunk is one model call, or more when an answer is cut. 0 is no limit. |
| `consolidationDeadReviveMax` | `5` | 0 to 50. The later chances of a dead job. 0 turns them off. |
| `consolidationDeadReviveBackoffSec` | `3600` | 60 to 86400. The delay before the first later chance, in seconds. |

**A long session takes several runs.** The digest reads a session in chunks, and each chunk is one
model call unless its answer is cut. One run takes the oldest turns up to the chunk limit, and it stores one digest. The job
then goes back to the queue behind the jobs that already wait. So a very long session gets several
digests. The roll-up of `memorySynthesisEnabled` runs on the last run of a project only. A failed chunk keeps
its turns for a later run. After two or more failures, a run of the failing project takes a later
part of its turns, so one bad chunk cannot hide the turns behind it. When only failing chunks are
left, the job goes to the dead-letter queue.

**One digest covers one project.** A session can hold turns of several projects. One run reads the
turns of one of them, a project with Deep memory on. It takes the one with the oldest unread turn
among those that are due, else the one with the oldest unread turn. So each check of a switch asks
about the project of every turn in the run. Turns of a project with Deep memory off
are not digested. The job then takes the next open project, or it waits behind the closed switch. A
session with turns outside a run is digested only when the turns of the run are due: they are older
than `memoryConsolidationIdleSec`, or they fill a window. This stops one small digest for each new
turn. A roll-up reads and replaces only the earlier digests of its project. Two keys of one
repository, such as a folder and its subfolder, count as two projects here.

**A failing project does not hold back the others.** A job counts its failures and keeps the
project of the last one. While the count is above 0, the next due open project behind that one
goes first. A success of another project keeps the count, the project and the revives. So a project
whose digest always fails still ends in the dead state. The other project first takes all of its
waiting turns. Then the failing project goes again, also when new turns arrive for the other one.
After a free failure from a stall, a lost connection, a statement timeout or an unavailable
summarizer, the next run takes the failing project if it is due, also after a failure of the other.
So the free retries of the failing project stay in a row and end. The next counted failure resets
this free streak. One limit: while the failing project alternates with a project that fills its
window each time, a third, older project can wait until the job is dead.
The session has one count for all its projects, and a success of the project of the last failure
sets it to 0. A dead job stops the digests of each project of its session.

**A turn with no project belongs to the project before it.** Such a turn is unattributed, and no
switch names it. It belongs to the project of the nearest earlier turn of its session that has one,
and it goes with the runs of that project. So a turn that follows the text of one project does not
go into the digest of another. A turn of a subagent places no other turn, because it can run in
another project. A turn with no project and no such earlier turn belongs to none. No digest reads
it, for example each turn of a session with no project at all.
The overview of the waiting work counts each turn under the same project, and it splits the counts
by the same Deep memory rule.

The worker finds the earlier turn among the stored turns, the digests, the archived turns and the
captured turns with no memory row. So a short turn that gets no memory row still places the turns
after it. An archived turn and a captured turn only place, and no digest reads them. A turn with no
project can move to the project before it when the rows and the captured turns of its project are
gone. **Retention keeps a waiting turn in its place.** Before a batch of the retention sweep deletes
turns or captured turns, or a batch of the archive sweep deletes archived turns, it stores on each
waiting turn with no project that belongs to one of them the place of that turn, in the same
transaction. A failed read or write deletes nothing. While an erase of a user runs, the batch leaves
the rows of that user when one of them needs a place stored, and a later sweep tries again.

The place of a waiting turn is its own project, else its stored place, else the project of the
nearest earlier turn or digest. A turn with a stored place also places the turns after it. At one
time they rank in this order: a turn with a project, a digest, a turn with a stored place only. A
digest run that meets a new place for one of its turns stores nothing, and a later run reads the
turns in their new place. A captured turn with no memory row counts as later than each stored turn
of the same time, so it does not place them.

**A stored place is not the project of the turn.** Its project stays empty. So recall, the console,
the counts of the stored rows, the exports and the project pool treat the turn as before. The
digest, the Deep memory switches, the retention and the erase read the place. So do the session
list of a project and the overview of the waiting work, and both show only your own data. An export
holds no place, so turns that you import again have none.

In `active-days` mode the day of the turn counts for that place. So the turn can expire sooner or
later than before. The day also moves the cutoff of that project, so other turns of the project can
expire sooner.

The stored place is the column `placedProject`, so each install must upgrade its database. Do these
steps in this order:

1. Stop each process that uses the database. For a local install, also run `memtrunk service stop`.
2. Run `memtrunk-memory db upgrade` with the new version. For a local install, run
   `memtrunk db upgrade`. The Docker Compose stack runs it for you.
3. Start the new version.

Do not run an old and a new process together, because an old process ignores the stored place. These
limits apply:

- A turn with no project that arrives while or after a sweep deletes its earlier turn can take the
  place of the last turn or digest before it that is left. A turn is left while its memory row, its
  archived row or its captured turn exists. When no turn or digest has the deleted place, it goes to
  an older project, or to none. So does a turn that arrives when a digest and a turn with a stored
  place have one time. It goes to the project of the digest. A sweep can store a place only on a turn
  that exists, and the worker reads places only from rows that exist. So when no turn or digest holds
  that place, a later turn cannot get it. A client that sends the project with each turn does not
  have this limit.
- When turns of two projects have the same time, their times do not say which came first. Their order
  then depends on which rows of each turn exist. So a delete can move a later turn with no project
  from one of the two projects to the other. Send a distinct time with each turn.
- An older version stored no place when it deleted a captured turn. A captured turn that it deleted
  places nothing, and the upgrade cannot bring it back.
- A turn that moved in an older version keeps its wrong place. Nothing can tell it apart.
- An erase of a project in an earlier build of this version could write another project on a turn
  that it kept, see below. That turn looks like each other turn of that project, so it stays so.

**An erase of a project takes these turns.** A project delete also deletes the waiting turns with no
project that belong to the project. A session removal does the same in the sessions that you name.
A turn waits until a digest reads it, also a turn that a digest withheld and a turn in the archive.
The delete is final.

- The stored turns, the archived turns and the captured turns with no memory row decide the project
  of a turn, as for a digest run.
- When the stored turns alone put a turn in the erased project, and the other turns name another one,
  the erase stores that other project as the place of the turn. It deletes nothing of it, and the
  project of the turn stays empty.
- An erase also takes each waiting turn whose stored place is the project. A turn with that stored
  place that a digest read stays, and it loses the place.
- A turn that a digest read stays in the group with no project.
- An erase names one project key. The turns of a linked key stay, and so do the turns that they place.
- The session list of a project counts these turns in the sessions that it lists. It also lists a
  session whose only turns of the project have it as their place, within its limit of 200 sessions.
  The project counts
  include them too. The group with no project also counts them, because its erase deletes them. So
  the project counts can add up to more than the number of memories.
- When the read of these turns for a count fails or takes more than about 2 seconds, the count
  shows the stored turns only, and the service logs the type of the error.

To delete the memory rows and the captured turns of a project, a host calls
`session_memory_delete_by_project` and `capture_inbox_delete_by_project` of `memtrunk_memory.api` in
one transaction, and then commits it. Call both. After the captured turn delete alone, the memory
rows of the waiting turns stay and now have the project. So recall of that project, and of its share
pool, can read them. Each call takes the erase lock of the user and the waiting turns. A host calls
both before it deletes any turn of the project itself. The claim cannot see a deleted turn. So a
later turn can still move to an older project, and a second run does not repair it. To delete the
labels of those memories too, call `capture_inbox_delete_by_project`, then
`delete_memory_labels_for_project`, then `session_memory_delete_by_project`. A host that deleted
rows before the first of these calls can get a deadlock on PostgreSQL. It then runs the whole
transaction again.

**A cut answer splits its chunk.** A model answer that reaches its output limit is cut. The engine
then splits the chunk in two halves and digests each half. A chunk of one long turn splits the text
of that turn. No request asks for a larger output than the first one, so no request needs more time.

- The second half reads the end of the first half as context, and the facts and procedures of the
  first half as known facts. The two digests merge into one.
- One chunk sends at most 8 requests to one model. A part under 8,000 characters does not split.
  Such a part, and a part with no request left, takes the complete parts of its cut answer when they
  hold a summary. If they do not, the part fails.
- When a half of several turns fails, the digest holds the other half, and a later run takes the
  turns of the failed half. When a part of one turn fails, the whole chunk fails.
- `digestTruncationRetryEnabled` (default true) turns the split off. A cut digest answer then sends
  no further request, and its complete parts count.
- The roll-up, fact extraction and the duplicate check do not split. They send a cut request once
  more with a larger limit, while the same setting is on.

**A further request stays under the daily cap.** The engine checks the caps before it starts a job.
The estimate of the job covers the first request of each chunk to the first model. A further request
comes after a cut answer or a failed quality check.

- Before it goes out, it reserves its estimate in the daily spend, with its full output. Then it
  records its cost. With a price that is not known, a further request records the smallest digest
  estimate, in addition to the estimate that its job records.
- The record of the cost gives the rest of the reservation back. A refused request, or one that
  opens no connection, gives all of it back. When a process dies, its open reservations stay until
  the UTC day ends, and the next run of such a job sends no further request.
- The limit is `dailyDigestSpendCapUsd`, less the estimates of the admitted jobs that are not
  charged yet, also of a job that waits to start. A request of the fallback summarizer also stays
  under the cap of that summarizer, without those estimates.
- When the cap refuses a further request, the chunk takes nothing from a cut answer. A half that has
  a digest and holds whole turns stays.
- The job then waits until the next UTC day, also when the run stored a part, and new turns of the
  session do not end the wait. So a run of the same day does not read the turns that the refusal
  left. A run on a later day reads them under the same [spend caps](#local-consolidation).
  When the fallback summarizer is at its cap in that run, the HTTP service gives a user with no
  stored digest summarizer a digest with no facts, as before. No later run reads those turns.
- The wait is set when the job ends. When the process dies before that, the job gets no wait. An
  admin requeue of a dead job ends the wait.
- When a reservation fails on a database error, the digest call sends no further request to any
  model. The job handles the error as another database fault, so it is no cap stop.
- A job that stores nothing because of the cap counts a failure with `SummarizerDailyCapError`. It
  waits until the next UTC day, so one day costs it one attempt. A job that stores nothing because
  its run did not end before counts a failure with `SummarizerReclaimedJobError`. Its next run
  splits as normal.
- The first request of a chunk to a model is not checked again, also not on a second model after a
  failover. So a job can pass the cap by what these requests cost above its estimate. Synthesis and
  the other calls keep their present checks.

**A dead job gets later chances.** A job is dead after `consolidationDeadLetterThreshold` failures.
It becomes claimable again when its delay is over. The delay is
`consolidationDeadReviveBackoffSec`, and it doubles with each revive, up to 24 hours. A revived job
gets one attempt. One attempt can still make a few model calls, because the free retries of a
stall or a lost connection stay. A tick revives at most 20 jobs, the oldest death first. An admin
requeue and new turns of a finished session set the count of the revives to 0. So does a success,
but not a success of another project than the failing one. The dead-letter view
shows `reviveCount` and `nextReviveAt`. The user gets one alert at the first death, and one when
no retry is left.

**The model calls count for the daily spend.** Each digest call adds its cost to the daily spend of
the user, also when the digest fails or is discarded. So does each fact call and each procedure
call of the stage that mines old digests. A group holds the old digests of one project of one
user. That stage starts no group for a user at `dailyDigestSpendCapUsd`, or when it cannot read the
spend. It also starts none when the cap of the fallback summarizer leaves the user with no model for
the facts or for the procedures. The digests of that user wait with no limit of
attempts, and they do not hold back the digests of other users. A group that started can still make
its second call, also past a cap.

The background worker reads at most 16 pages of 32 old digests in one tick. When these pages do not
fill the batch, the next tick reads on from there. So a digest behind many waiting ones can be mined
some ticks later. After a full batch, the next tick reads on after the last digest of the batch. A
digest that the batch moved past and that stays unmined waits until the read returns to the oldest
digest. Only a process that runs the background worker has this page limit and keeps a read
position. Every other process starts at the oldest digest and has no page limit, for example the
one-tick local hooks and the stdio MCP server.

**Text of a client program is not digested.** A client such as Claude Code sends its own user
turns, for example helper prompts and continuation texts. The digest does not read them. The turn
stays stored and searchable, and retention can expire it. The answers of the assistant are still
digested. A turn that a person typed and that starts like such a text is not digested either.

**A Deep memory switch and a recall switch hold for linked projects.** The project links of a user
map a path to a git key, so one repository can have several project keys. A subfolder of a linked
directory belongs to the same repository. The linked directory of a project is the project itself,
or its nearest parent folder that has a link. Each switch follows this order:

1. A setting that is at least as near as the linked directory wins, on or off. This is a setting of
   the project, or of a parent folder at or below the linked directory.
2. A key that is linked through that directory and that is off, by its own setting or by a parent
   folder, turns the project off. A setting of a subfolder of such a key does not count.
3. Else the nearest parent folder decides, then the default. The default of recall is on. The
   default of Deep memory is the default of the admin, and off without one.

A linked key that is on turns nothing on. An admin forbid stays above all. The local engine has no
project links. Capture has its own switch, and this rule does not change it.

A recalled block, `memory_recall`, an evidence hop, live sessions and `memory_status` follow this
rule for the project of the request. A [saved block](#the-recall-switches-and-a-saved-block) follows
it for the project of each of its rows. `memory_entities` and `memory_graph` follow it for the
project that the call names, and for the [notes behind each result](#the-entity-tools). A direct
write follows it for the project of the write. In a shared project, the rule uses the links of each
member for that member. These limits apply:

- A hop takes the recall switches of the caller from its recall. So a later change counts from the
  next recall. A hop reads the switches of the other members again.
- The enrichment of new turns reads each project key alone. So it can still store and embed a turn
  of a project that this rule turns off. A new recall leaves that project out. The
  `awaitingEmbedding` counts of the overview follow the enrichment.

**A turn behind a closed switch expires.** With consolidation on, a turn expires only when a digest
covers it. A turn of a project with Deep memory off never gets a digest. It now expires by
`memoryRetentionDays`, `memoryRetentionMode` and `memoryRetentionAction`, like any other turn. A
turn with no project expires with the project that it belongs to, and one that belongs to none
expires too. In a session of several projects, one sweep expires the old turns of each closed one.
A failed read or delete for one user keeps the turns of that user, and the sweep goes on with the
other users. It stops the reads after 5 failures in a row, and the next sweep tries again. The sweep
then raises the first error, so the worker counts the failed tick.

**The order of the users and the projects.** One sweep has a budget of 200,000 deleted rows and of
60 seconds, so it can end before it reaches each one. A batch that deletes few rows takes only those
rows from the budget. So the pairs of user and project of the normal expiry wait in a line, and the
users with parked turns wait in a second line. A parked turn is a turn that waits behind a closed
switch. One of them takes its number when it starts to wait, and the lowest number goes first. It
leaves the line when the sweep takes it, also when a read or a delete of it then fails. One that the
sweep did not reach keeps its number. One with no due turn leaves the line. Among equal numbers,
the oldest cutoff goes first for a pair, and the oldest due turn for a parked user. A parked turn
with no project counts for this only when no other turn of the user is due. In `calendar-days` mode
one statement serves all rows of the normal expiry, so that mode has no line of pairs.

With consolidation on, a sweep has three steps, so that both kinds of work get a part of it:

1. The normal expiry gets at most 100,000 rows and 30 seconds.
2. The parked turns get what is left.
3. The normal expiry goes on with what the parked turns left.

In one turn a pair or a parked user deletes at most 20,000 rows, and after 10 seconds it starts no
new batch. One that is not done goes to the end of the list of that sweep. A batch is 2,000 rows.

- A pair that the sweep takes always runs one batch. A failed delete ends its turn, and the other
  pairs go on. After 5 failed pairs in a row the sweep takes no more pairs.
- The delete work of a parked user is a list: the turns with no project and then the turns of the
  project, for one project and up to 500 sessions. A turn of a user always runs one item of this
  list, also when slow reads used its time. So past its time limit, a sweep ends the reads of one
  user and runs one item of that user at most. The order of the items of one user is random. The
  sweep finds the project of a turn with no project when the user of that turn runs, and not
  before. After 5 such reads fail in a row, the sweep starts no more of them. A user that waits for
  such a read keeps its number.

**The bound.** Take a line of N pairs, and sweeps that each take at least m pairs from it, with m at
least 1. The cutoff read of each of these sweeps must return the pair. Then a sweep takes the pair
within ceil(N / m) sweeps. For a line of N parked users, the bound is ceil(N / min(m, 5)) sweeps,
and the first read of each of these sweeps must find the user. The service keeps the lines in memory
only. The first sweep of a process that takes from a line orders it at random. With a restart
before each sweep there is no fixed bound, but each one has the same chance for each place.

**A large backlog.** An import of old memories can give one user a very large number of old turns.
With no other work that waits, one sweep deletes up to 200,000 of them, if 60 seconds are enough.
While the line does not fit in one sweep, the user gets about one turn for each round of the line.
Then the time until the last old row of one project is gone is at most about
`ceil(B / S) * ceil(N / m) * G`:

- B is the number of old rows of the user in that project.
- S is the rows of one turn: 20,000, or fewer when 10 seconds or the sweep end first.
- N is the number of pairs or users in the line, and m is the number that one sweep takes. For a
  parked user, use min(m, 5) in place of m.
- G is the time from one sweep to the next one.

**The early sweep.** The sweep runs every `memorySweepEveryNTicks` ticks of the worker, which is
about one hour on a quiet install with the default settings. A sweep that ends at its budget with
work left plans an early one. It runs on the first tick 5 minutes or more after that end. A normal
sweep that comes first runs in its place, so a shorter normal interval gives no early sweep. An
early sweep runs the live memory only. The archive and the capture inbox keep the normal interval.
The early sweeps go on while work is left, and only for one of two reasons:

- The last one deleted rows.
- It took some of the pairs and users that waited after the last normal sweep, and others of them
  still wait.

So early sweeps that delete nothing do not go on without end. An install that deletes rows in each
sweep keeps its early sweeps, about every 5 minutes, while work is left. A restart starts with the
normal interval.

**The sweep holds up the enrichment.** It runs inside the tick of the worker, so no new turn is
enriched while it runs. The live memory part takes about 60 seconds at most, plus the batch in
progress, the one batch that a taken pair or user still runs, and the reads before the first delete.
While early sweeps run, that is about 60 of each 360 seconds. A normal sweep also runs the capture
inbox and the archive first. An error in one of them does not stop the sweeps after it, and the
worker still counts the failed tick.

These turns stay:

- A turn whose job waits for another reason, such as no summarizer, a spend cap or a fault.
- A turn whose job failed, is dead or is in progress, and a turn with no job yet.
- A turn of a user whose memory is off, also by the org or by an admin forbid.
- A turn of a project that only the user's own Deep memory switch for all projects closes.
- With `AUTH_ENABLED=true`, each turn of a user that the principal mirror does not hold.
- A turn whose captured turn is still in the inbox. `memoryCaptureRetentionDays` ends that.
- A turn of a project while a newer turn with no project, which belongs to that project, still waits
  in the session. Else that newer turn would pass to an earlier project.

The sweep reads the switches again before it deletes. So a switch that a person turned on again
keeps the turns, and the sweep makes their job due.

### Memory off during a job

A user, an admin or an org can turn memory off while a job runs. These jobs read the memory state
again directly before they send a model request:

- The digest job reads it before each request. That includes each chunk, a retry, a failover
  candidate and a request to a remote embedder service.
- The stages that mine facts and procedures from stored digests do the same.
- The report stages read it before their embedding and adjudicator requests. Their paid report
  requests read the consent of the stage instead.
- The hook that an extension runs after a digest reads it before each request that goes through the
  async model clients of this package.
- The duplicate sweep reads the memory state of the user before its scan, before each request and
  after its last adjudicator request. It does not read the Deep memory switch of a project.
- The `dedup_labels` hook of an extension reads the state before each request that goes through the
  async model clients of this package. In a digest job, a mining stage or a report stage, it reads
  what that job reads. In the duplicate sweep, it reads the state of the user.
- The enrichment worker reads it before each request to a remote embedder service. It reads the
  state of each user whose text is in the request. With auth on, it also checks the project recall
  switches of captured turns on each attempt. It does not read a Deep memory switch.

The enrichment worker also leaves out the rows of a user with memory off when it selects its work.
These are captured turns, memory rows that wait for a new vector and memory rows that wait for
chunks. For this worker, memory is off in these cases: the account is disabled, or the admin or the
user turned memory off. It is also off when the org has memory off, is inactive or has no mirror
row. A Deep memory forbid alone does not stop enrichment. With auth off, the worker leaves no user
out.

When memory is off, or when the read fails, the job sends no further request. The enrichment worker
is an exception, because one run of it serves many users. A request that already left still
completes, and the calls that ran stay charged. Nothing is erased.

- A digest job that did not store its digest goes back to the queue, and it counts no failed
  attempt.
- A mining stage leaves its digests for a later run.
- A report stage stores nothing.
- The duplicate sweep gives the reason in the `reason` field of its report. When it refuses before
  its first write, it applies no verdict and marks no row. When it refuses a request of the label
  hook during a write, it drops that write and stops. The earlier writes stay. In a dry run, a
  refused label write drops only the labels. The preview stays, and the report gives no `reason`.
- A hook that sends no request reads nothing. So a switch that goes off while the sweep writes does
  not stop the writes of such a sweep.
- The enrichment worker stores nothing for a refused request, and it charges no retry and no
  quarantine. A later request reads the state again. One request can carry the text of several
  users. So one user with memory off stops that whole request, and a later tick can send the rows
  of the other users.
- The captured turns of a user with memory off stay in the inbox, and the worker can select them
  again when memory is on. The capture inbox sweep still deletes a turn that is older than
  `memoryCaptureRetentionDays`, unless the turn is exempt.

This list does not cover every request path.

### Memory off and a direct remember write

A direct remember write stores durable memories at once, with no job. `memory_remember`,
`remember_durable_memory` and an ingest request with `remember` set make such a write. The service
reads the memory state of the user before it embeds the text. When memory is off for the user, it
refuses the write. It then embeds nothing and stores nothing.

- Memory is off in the same cases as for the enrichment worker above. A user with no mirror row is
  not off.
- A Deep memory forbid alone does not refuse the write.
- With auth off, the service does not read this state, so it refuses no write for it.
- When the read fails, the write fails. The service then embeds nothing and stores nothing.
- The service reads the state once. A switch that goes off after that read does not stop the write.
- For a refusal, `memory_remember` returns a tool error. `POST /v1/ingest` and
  `POST /v1/admin/ingest` answer with status 400.

A direct capture (`remember=false`) also needs memory on. With auth on, the service refuses a
capture when memory is off or the user has no mirror row. This applies even when the caller skips
its own consent check. A Deep memory forbid alone does not block capture. The separate checks for
capture consent still apply.

The live capture route `POST /v1/capture`, and `capture_turns` of `memtrunk_memory.api`, also need
memory on with auth on. The caller still decides the consent, redaction and no-persist. This check
only refuses more.

- The service stores no turn of a user for whom memory is off. It counts such a turn as
  `rejected`. It stores the other turns of the batch.
- Memory is off in the same cases as for the enrichment worker above. A user with no mirror row is
  not off, so this differs from a direct capture.
- A Deep memory forbid alone does not block a turn.
- With auth off, the service does not read this state.
- When the read fails, the service stores no turn of the batch. The route answers 503, and
  `capture_turns` returns `None`. Send the same turns again.
- The service reads the state once for each batch and takes no consent lock. A switch that goes off
  after that read does not stop the write.

### A delete of a user with memory off

A principal delete or prune removes the project switches, stored recall queries and rows of the
erasure provider. The captured turns and stored memories stay. With `AUTH_ENABLED=true`, the service
keeps a closed principal row if memory is off, an admin forbids Deep memory, or the user turned
recall off for any project. The service uses the same memory switch as the enrichment worker.
Otherwise, the service removes the principal row.

- The closed row holds the user id and no other data of the user. Its switches are all off, it
  names no organization, and its `role` is `memtrunk:deleted`.
- The closed row stops the duplicate sweep and enrichment for the whole user. This holds turns
  even in other projects because the service keeps no project names in the closed row.
- Live capture stores no new turn of a closed user, in any project and also with no project. This
  applies also to a user who is closed only for a project opt-out or a Deep memory forbid. The
  service does not keep a dropped turn.
- A restricted user that a short prune list removed by mistake gets a closed row too. That user
  loses each new live turn until the next push of the principal. The same applies to a member of an
  organization that a short list removed, until the next push of the organization.
- The decay scan skips the stored memory of a deleted off user, as for any off user.
- The reads of a live principal treat the closed row as missing. The checks that decide whether
  memory is off still read it.
- A second delete or prune leaves the row, and the prune does not count it.
- A new registration replaces the closed row. Send full snapshots in order, including current restrictions.
  The service cannot detect a stale snapshot. It uses the defaults for missing project switches. With memory on, enrichment can then
  select waiting turns unless the new switches exclude them.
- A push cannot store the role `memtrunk:deleted`. Memory stores `member` instead.
- A user that an older version deleted or pruned has no row, so this behavior does not protect the
  stored data of that user. See
  [the repair steps](https://github.com/pythonlessons/memtrunk/blob/main/docs/upgrading.md#repair-a-user-that-an-older-version-deleted-or-pruned).

## Lock files

Both are `uv pip compile` outputs with `--generate-hashes`. They target Linux and Python 3.14.
Each file starts with the exact command that made it. To refresh them, run:

```bash
uv pip compile pyproject.toml --generate-hashes --python-platform linux --python-version 3.14 \
  -o requirements.lock
uv pip compile pyproject.toml --extra dev -c requirements.lock --generate-hashes \
  --python-platform linux --python-version 3.14 -o requirements-dev.lock
```

The lock files cover the package and its `dev` extra. They leave out the optional extra `local`,
so the Docker image and the audit stay free of the model runtime. The package itself needs nothing
outside this directory. The test suite also needs the two sibling packages from the install lines
in the section "Run and test".

## Configuration

`MemorySettings` (`memtrunk_memory/shared/settings.py`) reads every key, and `.env.example` lists
each one. The database defaults to SQLite under `./data`. `MEMTRUNK_CONFIG_DIR` moves that
directory. On PostgreSQL, set `MEMORY_DATABASE_URL`. Behind PgBouncer, also set
`MEMORY_DATABASE_DIRECT_URL`. Some [optional settings](https://github.com/pythonlessons/memtrunk/blob/main/docs/how-it-works.md#optional-settings-for-the-blocks) change the recall and live-sessions blocks.

On SQLite, a new memory never gets the id of a deleted memory. A file from an older release gets
this by a rebuild of its memory table. See the [upgrade notes](https://github.com/pythonlessons/memtrunk/blob/main/docs/upgrading.md#upgrade-notes).

The service has no embedder until you set one, so its recall is lexical only. Dense recall needs
a model. The setting `MEMORY_EMBEDDING_PROVIDER` takes one of four values. Any other value is a
configuration error. The local engine of the hooks and of `memtrunk mcp` picks its own default.
[The local engine](#the-local-engine) describes it.

- `remote` (the default) sends the embed requests to the embedder service at
  `MEMORY_EMBEDDER_URL`.
- `local` embeds in the memory process with the model of the embedder service. It needs
  `pip install "memtrunk-memory[local]"`. The root package `memtrunk` already includes it.
- `fake` gives in-process doubles for tests.
- `none` turns embedding off.

The provider `local` reports the same model name and the same 384 dimensions as the service. A
store moves between `local` and `remote` with no re-embed.

The first use of `local` downloads the model (about 158 MB) from huggingface.co. The process
prints one line on stderr before the download starts. The line names the endpoint that the
download uses. Set `HF_ENDPOINT` to use a mirror. Set `HF_HUB_OFFLINE=1` to stop the download.
The download library prints its own progress lines on stderr too.

The model cache is `~/.memtrunk/models`, one per user and never relative to the working
directory. `MEMORY_LOCAL_EMBEDDER_CACHE_DIR` moves it and must be an absolute path. The provider
creates the directory for you alone. It refuses a cache that another user owns or can write to.
When another user can enter the cache, it also refuses any directory or file below it that another
user can write. With no home directory, set `MEMORY_LOCAL_EMBEDDER_CACHE_DIR` to an absolute path.
Otherwise the process logs one line and recall stays lexical.

The provider pins the SHA-256 of the five files that the load reads. It checks each file before
every load, for a cached file and for a new download. A file that differs is never loaded. The
process logs one line that names the file and the cache directory. The line says to remove the
directory `models--hotchpotch--bekko-embedding-v1-a25m` inside the cache and run again. Other
models in the cache stay. A hook prints this line on its stderr, runs lexical and exits with
status 0. A stamp file in the cache lets the provider skip the hash of a file whose
size, modification time and inode did not change. The check protects against a damaged or
half-written file, a file that another user planted, and a download that returns other bytes. It
does not protect against a process that runs as you and can write to the cache.

With no network and no cache, or with no `fastembed`, the process logs one line and recall stays
lexical. After a failed load, the process tries again after 60 seconds.

The first embed call loads the model, and it blocks until the load ends. On a laptop, importing
`fastembed` takes about 0.3 seconds and loading a cached model takes about 1 second. The hash
check adds about 0.1 to 0.2 seconds when the stamp is missing. A loaded model uses about 0.5 to
0.8 GB of memory. A first use with a download takes about 13 seconds on a busy laptop.

A caller that sets a deadline stops waiting at the deadline, but the load continues on its thread.
The hooks set a deadline, see [The local engine](#the-local-engine). The MCP tool `memory_recall`
sets none. Its first recall waits for the whole load, and a download makes it longer. Later calls
in the same process take a few milliseconds.

`MEMORY_LOCAL_EMBEDDER_THREADS` caps the thread pool of the model runtime. The default is 2. The
value 0 uses all cores. A query takes about 5 ms with any value. A batch of 16 passages takes about
210 ms with 2 threads and 140 ms with all cores, and the all-cores run uses about twice the CPU
time.

`MEMORY_EMBEDDING_CACHE_PATH` names one SQLite file that caches vectors of the `local` provider,
so a cached text never runs the model. An empty value leaves the cache off, because the file keeps
vectors that derive from text and the user purge does not delete them. In a batch of 8, no text
gave the bytes of the text alone (cosine 0.980 to 0.997). With the cache on, each missing text
runs alone, so a cached vector ignores the other texts, their order and the cache history. A
cache-on vector can differ from a cache-off vector, because the cache-off path embeds in batches
of 8. A miss took 1.1 to 1.4 times the time per text of a batch of 8, under a machine load of 100
to 120.

A cache error never fails an embed. The embedder logs one warning per process and runs the model.
Processes share the file only on one host. The file has no size cap and grows by about 1.6 KB per
distinct text. You can delete it at any time.

The local engine of the hooks and of `memtrunk mcp` starts no background worker. After it stores
turns, `memtrunk hook capture-turn` and the `memory_capture_turn` tool of `memtrunk mcp` enrich the
inbox, so the next recall finds them. They also enrich older turns and live sessions of the same
data directory. Each run takes at most four batches and stops between batches after 2.5 seconds.
The capture-turn hook stores the turn first and stops its enrichment five seconds later. The
recall hook stops its work three seconds after Python starts, and the consolidate hook 30.

The MCP tool runs its enrichment in the background, so most tool calls do not wait for it. A recall
call waits for it for at most two seconds.
A hook with `--url` does not enrich, because the service has its own worker.

### The enrichment tick

The worker of the service turns captured turns into memories. On each tick it selects turns that
have no memory row. It then reads the recall switches again and drops each turn of a project that is
switched off. Two settings bound its work.

| Admin key | Environment variable | Default | Effect |
|---|---|---|---|
| `memoryEnrichmentThrottleMs` | `MEMORY_ENRICHMENT_THROTTLE_MS` | Admin key 200, variable 0. The longer pause wins | The pause in milliseconds after each row that the worker embeds. The chunk backfill also pauses after each memory that it splits |
| `memoryEnrichmentRescanMinutes` | `MEMORY_ENRICHMENT_RESCAN_MINUTES` | 0, at most 1440 | The minutes between two searches of the whole capture inbox |

With a rescan time of 0, each tick searches the whole capture inbox. Some turns never become a
memory, for example short turns. A tick with nothing to do reads them again each time.

With a rescan time above 0, the worker keeps a turn id in the memory of its process. No turn up to
that id can be enriched, so the search of the backlog starts above it.

- A new turn is found at once, also an imported turn with an old date.
- The id never passes the highest turn id that the worker saw five minutes ago or earlier. A
  transaction can commit a lower id late.
- A turn that commits more than five minutes late can be below the id. It then waits for the next
  search of the whole inbox.
- The search for turns of live sessions does not use the id.
- The worker searches the whole inbox again after the rescan time, after a restart and after an
  error in the selection. An error of a query that only moves the id does not count. The worker
  then logs a warning, keeps the id and goes on.
- It also searches again after a change of `memoryMinContentChars`, of a per-project recall switch,
  of a user record that the host pushes or of the record of a `migrate-from-gateway` copy. A copy
  that fails leaves no record, so restart the service after it.
- It also searches again after a change of `memoryRetentionDays`, `memoryRetentionMode` or
  `memoryConsolidationEnabled`.
- A turn can become enrichable again because its memory row or its archive row was deleted, or
  because `retention_hold_turns` of an extension starts to cover it. The worker does not see this
  until the next search of the whole inbox. The retention of captured turns can delete the turn
  before that.

**Enrichment does not make a deleted row again.** A captured turn can outlive its memory row,
because `memoryCaptureRetentionDays` is a window of its own. So the worker skips a turn with no
memory row when the retention sweep would delete the new row again. A turn is skipped when it is
old:

- In `calendar-days` mode, it is older than `memoryRetentionDays`.
- In `active-days` mode, its user and project have at least `memoryRetentionDays` active days, and
  the turn is older than the newest `memoryRetentionDays` of them.

With consolidation on, the sweep deletes a turn only after a digest covers it. So an old turn is
skipped only when no digest reads it, or when a digest covers it. No digest reads a turn with no
session id, a turn of untrusted origin, a turn of a subagent or the text of a client program. The
worker finds such a text by the same rule as the digest. So an injected block, such as a
`<system-reminder>`, or a no-break space before the text does not hide it. A digest covers a turn
when it belongs to the same session and project and is as new as the turn. For a turn with no
project, a digest of any project of the session counts. A late turn that is older than such a digest
counts as covered, also when no digest read it.

The worker never skips an imported turn or a turn of a role other than user and assistant. It skips
no turn with a window or a mode that the sweep refuses, or after a failure to read the windows or to
build the rule. A window that reaches back before 1970, such as the default, skips no turn and runs
no statement. It keeps the active days for up to 10 minutes, and each sweep drops them. The local
engine runs no retention sweep, so it skips no turn. A longer window makes a skipped turn enrichable
again.

An extension can register a retention hold (`MemoryExtension.retention_hold`), which keeps memory
rows out of the sweep. The worker reads only turns with no memory row, so it also skips old turns
while a hold is registered. A hold can also keep a row that does not exist yet, such as each row of
one user. Such an extension must also set `retention_hold_turns`. It returns a predicate over
`MemoryCaptureTurn`, and the worker skips no turn for which the predicate is true or NULL. Only the
field of the extension whose hold applies counts. A subquery over `SessionMemory` in that predicate
needs an alias. Without it, enrichment selects no turn at all.

An extension can also register an event retention hold (`MemoryExtension.event_retention_hold`). It
is an async function that returns a predicate over `MemoryInjectionEvent`, or `None` when nothing is
held. The injection event sweep of the service asks it once per tick. It keeps each event for which
the predicate is true or NULL, with the signals and the recall query of that event. If the hold
raises an error, the sweep deletes no event and no recall query in that tick. Only the hold of the
first registered add-on that sets this field applies.

The hold never limits erasure. A principal delete or prune removes the stored recall queries and
keeps the injection events. So an add-on must not hold an event of a removed person.

The sweep deletes no event until the service has read the stored settings one time. It also deletes
no event when the stored `memoryInjectionEventRetentionDays` is not a whole number of at least 1.

### Subagent turn facts

The subagent turn-facts stage is a pilot and it is off. It mines the raw assistant text of a
finished subagent run for typed facts and procedures. It runs once for each run, right after the
worker commits the run's report row. Four admin settings control it. The service stores them in
the settings table, so they have no environment key.

| Setting | Default | Range |
|---------|---------|-------|
| `memorySubagentTurnFactsMode` | `off` | `off`, `shadow` or `on` |
| `memorySubagentTurnFactsUserIds` | `[]` | At most 100 unique user ids. An empty list means nobody |
| `memorySubagentTurnFactsSpendSharePct` | `20` | 0 to 40. This is the percent of the daily digest spend cap. 0 stops the stage |
| `memorySubagentTurnFactsOnSharePct` | `100` | 0 to 100. This is the percent of runs that write live rows in mode `on` |

A run needs the mode, a place on the user list and the enrollment consent of its project. The user
list never replaces the consent. A bad stored value reads as the default, and the settings PUT
refuses it with a 422. A user list with one invalid entry reads as empty.
The audit event of a change to the user list records the number of entries and no user id.

Mode `shadow` writes every result as hidden rows. A hidden row has `isLatest = false`, and no
recall, overview, export or count shows it. Mode `on` writes live rows for the share of runs in
`memorySubagentTurnFactsOnSharePct`, chosen by a stable hash of the report id. The other runs are
the holdout, and they write hidden rows.

Each run leaves one row in `subagent_turn_fact_run`. That row holds counts, a model name, a prompt
hash and a cost, and no text. The cost is the reservation of the run. The user purge, the session
erasure and the project delete remove hidden rows and run rows with the other rows of their owner.

The [subagent turn facts guide](https://github.com/pythonlessons/memtrunk/blob/main/docs/subagent-turn-facts.md)
explains the rollout, the cost, the roll back and the backfill.

To roll back a shadow or holdout run, purge its hidden rows. The command reads the database and
prints a plan without changing anything:

```bash
python -m memtrunk_memory subagent-turn-facts purge [--user-id U ...]
python -m memtrunk_memory subagent-turn-facts purge [--user-id U ...] --approve HASH
```

Without `--user-id`, the plan covers every user that has a hidden run. The plan lists the hidden
rows and the run rows of each user, and one `purge_hash`. It prints user ids and counts, never row
text. `--approve` applies the plan when its hash equals the hash of the live plan. Otherwise the
command exits with code 2 and changes nothing. The purge works with the mode off. It leaves every
row of a report that has an `on` run row, and every live row. It deletes the hidden rows in batches
of 500, and then the run rows. An interrupted purge finishes when you run it again. The last
output line is `purged hidden_rows=N ledger_rows=M`.
The hash covers the counts of each user, not the row ids. Set the mode to off or stop the stage
before you purge, so that no run writes rows for a planned report during the purge.

A run that was reported before the stage existed, or while the stage was off, has no run row. To
mine the turn facts of those runs, use the backfill. It spends real money on each run, so set the
daily digest spend cap first and set the mode to `shadow` or `on`. Run the dry run first, then
apply the plan:

```bash
python -m memtrunk_memory subagent-turn-facts backfill [--user-id U ...] [--max-runs N]
python -m memtrunk_memory subagent-turn-facts backfill [--user-id U ...] [--max-runs N] --approve HASH
```

The dry run is the default. It makes no model call and writes nothing. It covers the users on
`memorySubagentTurnFactsUserIds`, or the `--user-id` users that are also on that list. For each
user it prints the reports, the reports that already have a run row for the current mode, the runs
to mine, the runs it skips with the reason, and an estimate in USD. A run is skipped when it has no
project, no consent, no summarizer candidate, no remaining source turn or an untrusted source, or
when the gates or the cap are closed. The estimate is 0.0048 USD for each run until the user has 20
paid run rows. After that it is the average cost of those rows. The plan shows `basis=pilot` or
`basis=ledger` for each user. The last lines hold the totals and `backfill_hash`. The output holds user ids, report ids and counts, never row text.

`--approve` mines the planned runs one at a time when its hash equals the hash of the live plan.
Otherwise the command exits with code 2 and calls no model. `--max-runs` limits the plan, so the
estimate and the hash describe the runs that the approval mines. The command shares one rate
limiter of 5 requests a minute, and it repeats the consent check before each paid model call. It
stops a user when the fence refuses the spend, and it stops all work after 3 failed runs in a row. The
last output line is `mined=N failed=N skipped=N spent_estimate_usd=X`. A second apply mines
nothing for the runs that already have a run row. A failed run has no run row, so later dry runs
still count it as eligible. The apply counts it as skipped, because the fence reports
`already_settled`.

The apply calls the summarizer through the instance gateway. That address is `MEMORY_GATEWAY_URL`.
When you leave it unset, it is the loopback address of the memory port. Set `MEMORY_GATEWAY_URL` in
the environment of the command. The command loads the knobs once, so a knob change takes effect on
the next run of the command. Ctrl-C stops the run.

Each run sends at most 6 requests, one for each window of up to 60 turns or 100,000 characters.
One fence claim reserves the price of every request, and the run keeps at most 60 claims. The
spend share limits that claim. The run starts no new window after 240 seconds.

The stage keeps the first 65,536 characters of a turn and drops a turn with more than 50 opening
grammar tags. A window closes at 200 tags, and before a turn that would push its tags times its
characters over 20 million. At these bounds the slowest window in the timing tests blocks the
service for about 0.1 s.

The share covers only these requests. The embedder and the dedup adjudicator are outside it. A
shadow or holdout run still pays the adjudicator, because it plans the same dedup as a live run.

Injection exposure. The stage reads raw assistant text. That text can repeat text from a web page
or a tool result. In mode `on` a claim of the model becomes a live row, and a later recall can show
it as memory. That includes the procedural tier.

These limits apply to the claims:

- The mode is `off` by default.
- A run needs a place on the user list and the consent.
- Mode `shadow` writes hidden rows only.
- The holdout share writes hidden rows in mode `on`.
- A run keeps at most 60 claims.
- The secret scrub and the structural claim gate apply.

No screen for directives or injected instructions applies. Run mode `shadow` first. Read the
hidden rows before you set mode `on`.

## The local engine

The local engine is what `memtrunk hook` and `memtrunk mcp` run in their own process, with no
service. This section describes its defaults.

### The embedding provider

The local engine picks the provider in this order.

1. An explicit `MEMORY_EMBEDDING_PROVIDER` wins. A blank value counts as not set.
2. Else a set `MEMORY_EMBEDDER_URL` means `remote`.
3. Else the engine uses `local` when it can find the package `fastembed`, and `none` when it
   cannot. The engine looks for the package and does not import it.

The settings class still defaults to `remote`. The HTTP service never applies this rule. A
program that calls `local_memory()` itself, such as the benchmarks, also keeps the provider that
its settings give.

### The warm local service

`MEMORY_LOCAL_SERVICE_IDLE_MINUTES` (default `30`, a number of minutes, `0` turns the service off)
sets the idle time of the warm local service of the hook commands. The setting is **on by default**.
Only the hook commands of the local engine read it. The HTTP service and `memtrunk mcp` never start the
service, and the settings class keeps the default for every other caller.

The service is one process for each user, data directory and package version. It holds the engine,
the embedding model and the relevance gate. The hook commands reach it over a Unix socket and send the
same `tools/call` messages that the in-process path sends to `mcp_server.handle_payload`. It serves
`memory_recall`, `memory_capture_turn` and `memory_consolidate`, and the methods `service/hello`,
`service/status` and `service/shutdown`. Any other tool gets an error.

- **Start.** A `recall` or `capture-turn` hook that runs in process starts the service in the
  background. Four conditions must hold. The local provider is in use. The model is in the cache. The
  database is the SQLite file of the data directory. The value is above 0. The hook that starts the
  service keeps its own in-process path. `consolidate` never starts the service.
- **The lock is the start lock.** The starting hook takes an exclusive `flock` on
  `<data-dir>/service/v<version>.lock` without waiting, and the service inherits the lock. Of two hooks
  that start at once, one wins the lock and starts the service. The kernel frees the lock when the
  service ends in any way, so a crash leaves no stale lock. The starting hook removes a stale socket
  while it holds the lock.
- **Ready.** The service opens its socket after it loads the model and the gate. A service that
  cannot load the model leaves `v<version>.failed` and exits. No hook starts it again for 5 minutes.
- **Idle time.** A work request restarts the timer. `service/hello` and `service/status` do not.
  The service exits in four cases. The timer ends. The data directory, the socket file or the lock
  file disappears. It gets SIGTERM. It gets `service/shutdown`. It removes its socket on exit.
- **Requests.** One request on one line of JSON (at most 1 MiB) for each connection, one request at
  a time, like the stdio server. A `memory_recall` waits up to 2 seconds for the enrichment of an
  earlier capture, so a capture is found by the next recall.
- **Handshake.** Each tool call carries the protocol number, a fingerprint and the id of the data
  directory. The fingerprint is a SHA-256 of the package version, the data directory and the user id.
  It also covers the `MEMORY_*`, `MEMTRUNK_*`, `DATABASE_*`, `DB_*`, `HF_*` and `OMP_*` variables.
  It leaves out the idle time and every variable whose name holds `KEY`, `TOKEN`, `SECRET`,
  `PASSWORD` or `CREDENTIAL`. A service answers only a call with its own fingerprint, so a hook with other settings
  runs in process. The socket name holds the package version. A new package version starts its own
  service and asks the older ones for the same data directory to exit.
- **Security.** The directory has mode 0700 and the socket has mode 0600. The service checks the user
  of each connection with `SO_PEERCRED` on Linux and `LOCAL_PEERCRED` on macOS, and closes a
  connection of another user. It starts with the environment of the hook without the secret-like
  variables, so no key reaches it, and no secret is in its arguments. The log file has mode 0600 and holds
  no query text.
- **Waits.** A hook waits at most 1 second for the service. A `recall` passes the rest of its 3
  seconds to its own path through `--time-limit`. `capture-turn` and `consolidate` have no budget,
  so a hung service costs them that 1 second.
- **Known limits.** A service that gets `kill -9` right after `capture-turn` returns can lose the
  enrichment of that turn, and a recall may not find it until the next `capture-turn` call. The idle
  exit, SIGTERM and `service stop` finish the enrichment first. Two sessions with different `MEMORY_*`
  settings can replace the service for each other once every 60 seconds while both are active. A hook
  with no `--data-dir` in a project that has a `data/` directory creates `data/service/`.
- **Windows.** The service does not run on Windows. The setting has no effect there, and the
  transport for Windows is not decided yet. The CI runs on Linux.

`memtrunk status` shows the service in its own lines (`service: running` with the pid, the version, the
uptime, the idle time left and the resident memory, `service: starting`, `service: not running` or
`service: off`). `memtrunk service stop [--data-dir DIR]` asks the service to exit and waits for it.
The `memtrunk` command is a thin launcher (`memtrunk_launcher`) that imports the standard library
only. It answers a hook from the service without importing this package, and it runs the full
command line for every other call. `memtrunk-memory` and `python -m memtrunk_memory` always run the
full command line in process.

### Recall depth and cost

The recall hook runs on every user prompt. The local engine, which is what the hooks and
`memtrunk mcp` run, recalls deeper than the HTTP service. Five settings set the recall.

| Setting | Local engine default | Settings class default |
|---|---|---|
| `MEMORY_INJECTION_MAX_CHARS` | 24000 | 8000 |
| `MEMORY_MAX_PER_SESSION` | 0, which means no cap | 3 |
| `MEMORY_MCP_DEFAULT_K` | 150 | 10 |
| `MEMORY_MCP_MAX_K` | 150 | 50 |
| `MEMORY_FUSION_RRF_K` | 10 | 60 |

`MEMORY_MCP_DEFAULT_K` is the number of memories that `memory_recall` returns when a call sends no
`k`. `MEMORY_MCP_MAX_K` is the largest `k` that a call can send. The tool schema advertises it as
the `maximum` of `k`, and a call with a larger `k` fails with the error code -32602. A default `k`
above the maximum is lowered to the maximum. Both settings take a value from 1 to 200.
`MEMORY_FUSION_RRF_K` is the constant k of the reciprocal rank fusion. A smaller k gives the first
ranks of each list more weight. It takes a value from 1 to 1000. An explicit value of any of the
five settings wins over the local engine default. A blank value counts as not set. The HTTP service
keeps the settings class defaults.

A `k` above the number of rows that the recall can produce changes nothing. Without the gate, the
recall produces `MEMORY_RECALL_K` rows (default 150, upper bound 200). Each of the three searches
feeds them with at most `MEMORY_RECALL_CANDIDATES` rows (default 150, upper bound 500). So a `k`
above 150 needs `MEMORY_RECALL_K` above 150 as well, and it needs `MEMORY_RECALL_CANDIDATES` when
the searches return too few rows. With the gate on, the gate scores a pool of 150 rows. The code
fixes this size, and `MEMORY_RECALL_K` and `MEMORY_RECALL_CANDIDATES` do not change it. The
delivered rows also stop at the character budget `MEMORY_INJECTION_MAX_CHARS`. The page
[How it works](https://github.com/pythonlessons/memtrunk/blob/main/docs/how-it-works.md#how-a-recall-works) describes the steps of a recall.

`memtrunk hooks install` writes none of these values. An install that exists runs with the new
defaults on the next hook run after an upgrade. To restore the old depth, set
`MEMORY_INJECTION_MAX_CHARS=8000`, `MEMORY_MAX_PER_SESSION=3`, `MEMORY_MCP_DEFAULT_K=10` and
`MEMORY_MCP_MAX_K=50`. To restore the old fusion constant, set `MEMORY_FUSION_RRF_K=60`.

The hook adds a block to every prompt, so the budget sets the cost of each prompt. The old block
had at most about 9,440 characters, which is about 2,700 tokens. The new ceiling is 24,000
characters plus about 1,440 characters of header. That is at most about 25,440 characters, which
is about 7,270 tokens at about 3.5 characters per token. One memory can take at most a quarter of
the budget, which is 6,000 characters at 24,000. The budget is a ceiling and not a target. The
size of your blocks depends on your memories and your prompts.

`MEMORY_INJECTION_MAX_ROW_CHARS` caps the size of each captured conversation turn in the block. A
digest, a fact, a procedure or a document row is not a turn, and it keeps the quarter rule. The
default is 0, also in the local engine. The setting is opt-in. The HTTP memory service and the
proxy keep 0.

The value 0 keeps the rule above: a row ends at a quarter of the budget. A value above 0 lowers
that ceiling to the value, so more rows fit in the same budget. The setting never raises the
ceiling.

With a value above 0, the packer drops the last row when the budget leaves less than 40 characters
of room for it. A value from 0 upward is valid. A blank value counts as not set.

`MEMORY_INJECTION_ROW_EXCERPT` takes `true` or `false`. The default is `false`, also in the local
engine. When it is `true`, a turn that the per-row ceiling cuts shows the
text around the words of the query. The recall tool and the hook pass the query that the recall
used. A digest, a fact or a document row is never cut into an excerpt.

The packer builds the excerpt in four steps.

1. It takes the words of the query: runs of letters and digits, in lower case. It drops a word of
   fewer than 3 characters, a stop word and a repeat.
2. It looks for each whole word in the row, without regard to case.
3. It picks a window of the ceiling minus 6 characters. A window starts 100 characters before a
   match, and never so late that it runs past the end of the row. The best window holds the most
   different words. A tie goes to the window with the most matches, then to the window that starts
   first.
4. It shows the window between two `...` markers. A marker at the end is left out when the window
   reaches the end of the row.

The row keeps its start in four cases. The query has no word, the row has no match, the best window
holds no query word, or the best window starts at 0. The shipped `...` marker stays. A window with
no query word arises only with a ceiling under about 120 characters.

A row that the remaining budget cuts, and not the ceiling, keeps its start too. A row at or below
the ceiling never changes. The stored row and its id never change. The setting changes the
rendered block only. The length report of an excerpt row reads 0. The outcome instrument v2
measures the start of a row, so it leaves that row unscored.

`MEMORY_INJECTION_ROW_CAP_EXEMPT_ROWS` takes a whole number from 0 upward. The default is 0, also in
the local engine. The packer counts the captured turns in packing order, best
first. The first K of them use the ceiling of a quarter of the budget, as without a row cap. Every
later turn uses the lower of that ceiling and `MEMORY_INJECTION_MAX_ROW_CHARS`.

The head cut or the excerpt then applies to each turn as above. An empty row does not count, and a
digest, a fact or a document row does not count. With no row cap, the setting changes nothing. A
row cut by the remaining budget, and the stub guard, work as before.

The keep floor, the row limit, the excerpt and the exempt turns are opt-in settings. They are off
by default, also in the local engine. The gate alone decides how many rows reach the block, and a
block that holds rows below the threshold of the gate is not the behavior of the product. The local
gate keeps few rows, and a short block can lose the row that holds the answer in a chat history.
The floor adds the next rows of the recall. The row limit keeps each turn short, and the excerpt
keeps the part of a long turn that holds the words of your prompt. The four settings are one bundle
for chat-history memories. They are not tuned for coding sessions.

On LongMemEval-S with the public gate, the default settings with the score packer score 73.3 percent
with the gate on. Those runs are from before memtrunk-memory 0.28.0, which made the density packer
the default. The paired comparison of the two packers found no proven gain for the density packer.
The opt-in chat-history profile scores 82.3 percent, also in score order. The profile is a floor of 30, a row limit of
500, the excerpt on and 3 exempt turns. With the gate on, it costs about 18 percent more reader tokens for each
question. It is not the product default. The gate alone decides the default size of the context.
To turn the profile on, set `MEMORY_SELECTION_KEEP_FLOOR=30`,
`MEMORY_INJECTION_MAX_ROW_CHARS=500`, `MEMORY_INJECTION_ROW_EXCERPT=true` and
`MEMORY_INJECTION_ROW_CAP_EXEMPT_ROWS=3` in the environment of the hook command or the `memtrunk
mcp` command. The row limit works with the gate off too. The floor needs the gate on.

### Local selection

`MEMORY_LOCAL_SELECTION` takes `on` or `off`. When it is `on`, the local engine scores the recalled
rows in its own process and keeps the rows that score at or above a threshold. The scorer reads one
artifact file of numbers. It needs the package `numpy`, which the `local` extra installs.

`MEMORY_PACKER_MODE` takes `density` or `score`. The default is `density`. In `density` the gate
puts the kept rows in the order of probability per charged character, highest first. A row costs
the length of its line prefix plus its content up to the per-row ceiling. The ceiling comes from
`MEMORY_INJECTION_MAX_CHARS` and `MEMORY_INJECTION_MAX_ROW_CHARS`, because the gate cannot see the
`max_chars` of one call. Rows with the same value keep the gate order. The block lists the rows in
that order and not by time. A call with `k` keeps the first `k` rows of that order. In `score` the
kept rows stay best score first, and the block lists them by time. With the gate off, the mode has
no effect. An invalid stored value falls back to the environment value.

`MEMORY_SELECTION_KEEP_FLOOR` takes a whole number from 0 upward. The default is 0, also in the
local engine. With 0, the local gate delivers only the rows that it keeps. The floor works only when
the local gate is on. Only the public local selection reads the floor. An add-on selector that holds
the selection seat makes the floor inert. The row settings act in the block packer, for every
selection provider. With a floor of N, a gate that kept at least 1 row and
fewer than N rows gets more rows. The rows that the gate dropped fill the rest, in recall order,
best first, until the selection holds N rows. A gate that kept no row stays empty, because an empty
block is a decision of the gate. The scores, the weights and the threshold of the gate do not
change. The filled rows follow the same block rules as the kept
rows, so the character budget can still cut them. Every row that the block shows counts as read.
The field `kept` of the selection result and the count `keptCount` of a benchmark run count the
filled rows too. They count the rows that the selection delivered.

The package ships the weights file. It sits in the folder `memtrunk_memory/selection_data/` and
holds numbers only. You download nothing, and the loader makes no network call. The code accepts
only a file whose SHA-256 appears in a list inside the package. The loader checks the hash and the
size before it uses the file, and it never uses a file whose hash is not in the list.

An operator can pin another registered file. The operator puts it in the folder `selection` below
the model cache, in the file `<sha256>.json`. A file in that folder wins over the bundled file.
A new file needs a new release of the package. `memtrunk status` says if the artifact is `bundled`
or an `operator file`.

The engine picks the value in this order.

1. An explicit `MEMORY_LOCAL_SELECTION` wins. A blank value counts as not set.
2. Else selection is `on` when all four conditions hold. The local embedder is in use, which is the
   rule that decides dense recall above: the engine picks the provider `local`. The model files are
   in the model cache, so dense recall can run. The package `numpy` imports. A registered artifact
   file passes its hash and size check. If one condition fails, selection is `off`.

So a lexical-only install has selection `off`, and so has an install that did not fetch the model.
Set `MEMORY_LOCAL_SELECTION=off` to turn selection off when all four conditions hold. A hook that
drops the model for one call, because the model does not load in time, also runs that call with
selection `off`. The MCP server checks the rule when it starts. If the embedder fails later, a
recall call returns the rows of the original recall, and its `selection.reason` is `no_query_vector`.

The settings class defaults to `off`. The HTTP service never applies this rule, so its selection
stays `off` until you set `MEMORY_LOCAL_SELECTION=on`. With the value `on` and a condition that
fails, recall runs as it did before, and the recall hook prints one line that names the condition.
With the default, the hook prints nothing.

#### The selection block of `/healthz`

`GET /healthz` has a `selection` block that shows which provider holds the selection seat. The
block has the keys `source`, `mode`, `artifact` and, for some extensions, `extension`. The
`source` is `extension` when an extension provider holds the seat. Else it is `local` when
`MEMORY_LOCAL_SELECTION` is `on` and the artifact file is ready. Else it is `none`. The `mode` is
`on` or `off`. The `artifact` is `null` when no registered file is installed. Else it holds the
first 12 characters of the registered hash of the installed file and `ready`. The probe reads no
artifact bytes. It matches the file to the registry by name and size, so the hash shows which
registered file is present and is not a check of its content. A file is ready when an earlier
check stamped it and `numpy` imports. A new file shows `ready` false until the first check stamps
it. The block does not prove that the artifact loads: `source` can read `local` while recall falls
back to no selection after a failed load. The block is open like the rest of `/healthz`, and it
holds no query text, user ids, paths or keys. An extension provider can define the optional method `status()`.
The service shows at most 8 of its entries as `extension`, and only entries with a plain key and a
`bool`, `int`, `null` or short text value. The block never changes `status`.

#### MCP and hook recall

The tool `memory_recall` and the recall hook use the gate when selection is `on` and an artifact is
installed. The gate keeps each recalled memory that scores at or above its threshold. The number of
memories kept changes from one query to the next, and it can be zero. When it is zero, the result has
no items and the hook adds nothing to the prompt.

The character budget and `k` are ceilings. The kept memories go into the budget in the packer order: probability per charged character by default, best score first with `MEMORY_PACKER_MODE=score`.
A call that sends no `k` keeps every memory that fits the budget. The setting `MEMORY_MCP_DEFAULT_K`
does not apply to it. A call that sends `k` keeps at most `k` memories. The gate scores a pool of
150 rows, so a `k` above 150 changes nothing. The gate applies when the budget is 8000 characters or
more. With a lower budget the gate does not apply, and recall runs as it did before. The QA grid on the
[benchmark page](https://github.com/pythonlessons/memtrunk/blob/main/docs/benchmarks.md) measured the gate at the 8000 character budget with the session cap 3. The
local engine budget of 24000 characters is a safety ceiling and not a quality setting. On the local
engine the candidate pool of the gate also has no per-session cap, because
`MEMORY_MAX_PER_SESSION` is 0 and not 3. The grid did not measure that combination. The
[benchmark page](https://github.com/pythonlessons/memtrunk/blob/main/docs/benchmarks.md) holds QA rows at those local defaults. It also holds rows with the opt-in chat-history profile, which is not the product default. No gate-off cell has the same corpus, the same `k`
and the same defaults as one of them.

A call can send `max_chars`, a number from 200 to 8000. It lowers the budget of the returned block
and never raises it, so a caller can lower the block but the default ceiling is the setting
`MEMORY_INJECTION_MAX_CHARS`. The gate still scores at the budget of the setting. `max_chars`
applies after the gate, and it applies the same way with selection `off`, so two runs can share one
budget. When a call sends `max_chars`, `items` list only the memories that the block shows. A call
without `max_chars` does not change.

A call that sends `tiers` skips the gate, because the gate scores the pool of all tiers. That call
returns the memories that it returns with selection `off`, and `selection` has `applied` false and
`reason` `tiers`.

The result gains a field `selection` with `applied`, `pool`, `kept`, `reason`, `scoreMs` and
`packOrder`. `packOrder` is true when the gate ordered the memories by density and the block lists
them in that order. The field appears only when selection is `on` and the gate was consulted. `applied` is true when the
gate chose the memories. When the gate cannot answer, `applied` is false, `reason` names why, and
the call returns the memories that it returns with selection `off`. `reason` is `gate_empty` when the
gate kept nothing. With selection `off`, the result has no `selection` field and does not change.
The number `kept` counts the memories that the gate kept before `k` and `max_chars` apply, so
`items` can be shorter.

### Install into a coding CLI

`memtrunk hooks install --client claude-code` writes the hooks into `.claude/settings.json`. It
writes the MCP server `memtrunk` into `.mcp.json` of the project, because Claude Code reads MCP
servers from `.mcp.json`, from `~/.claude.json` and from `claude mcp add`, and never from
`settings.json`. Claude Code asks you to approve a project server at its next start. With
`--scope user` the install does not edit `~/.claude.json`. It prints the command for you, for
example `claude mcp add --scope user memtrunk -- memtrunk mcp --data-dir ~/.memtrunk`. A second
install replaces the `memtrunk` entry in place, keeps other servers, and removes the `memtrunk`
entry that an older install wrote into `settings.json`. The other clients keep their file: Cursor
`.cursor/mcp.json`, Codex CLI `.codex/config.toml` and Gemini CLI `.gemini/settings.json`. The
command also does these things.

- It writes one data directory into every command that it creates. The default is `~/.memtrunk`.
  `--data-dir` sets another one. The hook processes and the MCP process then open the same
  database file, `memtrunk.db` in that directory, whatever their working directory is.
- It fetches the model when the rule above gives `local`, and prints the first-use line. A failed
  download does not fail the install. The install prints one line that says recall is lexical until
  the model is present. `memtrunk model fetch` fetches the model later. The model cache stays in
  `~/.memtrunk/models`. It does not follow `--data-dir`.
- `--no-model-download` skips the fetch. `--dry-run` and `--print` write nothing and download
  nothing.

The install keeps every other setting and hook in the file. A second install replaces the memtrunk
commands of the first in place, so a hook never runs twice. Run the install again with the same
`--command`. An entry of another executable stays. A hook that only starts like ours, such
as `memtrunk hook recall-extra`, stays. For Codex, the install adds each entry when it is absent.
It also updates the `notify` entry and the `memtrunk` server arguments that an older memtrunk
install wrote. It keeps a `notify` or a server that you own. The install prints `wrote`, `updated`
or `unchanged` for the file, and writes nothing when the content is the same.
`hook` and `mcp` also take `--data-dir`. `--data-dir` wins over `MEMTRUNK_CONFIG_DIR`. Without
both, they use `./data` of the working directory.

Memory that older hooks wrote to `./data` stays there and is not read after a new install. The
install prints one line about this when `./data/memtrunk.db` exists in the working directory and
the chosen data directory is another one. To keep the memory, run
`hooks install --data-dir <project>/data`, or, when no `memtrunk.db` exists in `~/.memtrunk` yet,
copy `memtrunk.db` into `~/.memtrunk`. Stop every memtrunk process before you copy. When no process
runs, `memtrunk.db` is the only file of the database, and a copied `memtrunk.db` opens and recalls
in the new directory.

A running process keeps its newest writes in `memtrunk.db-wal` and `memtrunk.db-shm`, so copy
those files with it. No key file belongs to the database.

A memtrunk process that opens the database also makes the empty file `memtrunk.db.create.lock` next
to it. The file holds no data. Leave it out when you copy.

### Install in remote mode

`memtrunk hooks install --client NAME --url URL` selects remote mode. Every hook command becomes
`memtrunk hook <recall|capture-turn|consolidate> --url URL`, and the MCP entry runs
`memtrunk mcp --url URL` over stdio. The install writes no `--data-dir`. It needs no local database
and no embedding model, so it skips the model download and does not look for older data in `./data`.

- `--url` and `--data-dir` exclude each other. The command exits with status 2 when you pass both.
  `MEMTRUNK_MEMORY_URL` does not select remote mode for the install.
- The URL uses `https`. A loopback host (`localhost`, an IPv4 loopback address or `::1`) can use
  `http`. The URL holds no user name, password, query or fragment. A path prefix stays, and one
  trailing slash goes.
- The install never writes the key. `hooks install` refuses `--key`, with or without a value, and
  exits with status 2. The hooks and the MCP entry read the key from the variable
  `MEMTRUNK_MEMORY_KEY` of the agent process and send it as `Authorization: Bearer <key>`. Export
  the key in the environment where the agent starts.
- The install writes the variable name only. Codex CLI gets `env_vars = ["MEMTRUNK_MEMORY_KEY"]` in
  `[mcp_servers.memtrunk]`. Gemini CLI gets `"env": { "MEMTRUNK_MEMORY_KEY": "$MEMTRUNK_MEMORY_KEY" }`.
  Cursor gets `"env": { "MEMTRUNK_MEMORY_KEY": "${env:MEMTRUNK_MEMORY_KEY}" }`. Claude Code gets no
  variable and, we assume, passes its own environment on. We did not check that.
- A second install with the same URL changes nothing. A new URL, or a switch between local and
  remote mode, replaces only the entries that memtrunk wrote. A `memtrunk` server or a `notify`
  entry that you own stays.
- The hooks forward each call to `<URL>/mcp` as a JSON-RPC `tools/call` of `memory_recall`,
  `memory_capture_turn` or `memory_consolidate`. The recall hook prints the result as
  `hookSpecificOutput.additionalContext`. A failure is one line on stderr and exit status 0.
- `memtrunk mcp --url` does not check the local `MEMORY_*` settings.
- A hook with `--url` does nothing when a base URL variable of the agent names the same scheme, host
  and port as the URL. It prints one line on stderr and exits with status 0, so memory reaches the
  prompt from one source only. The variables are `ANTHROPIC_BASE_URL`, `ANTHROPIC_BEDROCK_BASE_URL`,
  `ANTHROPIC_BEDROCK_MANTLE_BASE_URL`, `ANTHROPIC_VERTEX_BASE_URL`, `ANTHROPIC_FOUNDRY_BASE_URL`,
  `ANTHROPIC_AWS_BASE_URL`, `ANTHROPIC_GOOGLE_CLOUD_BASE_URL`, `GOOGLE_GEMINI_BASE_URL`,
  `GOOGLE_VERTEX_BASE_URL` and `OPENAI_BASE_URL`. `hooks install --url` prints a warning when one
  of them matches. A base URL that you set only in a client config file is not visible to the hook.
  The MCP tools that the model calls stay available.

The tests of the install use a stub service. We did not run remote mode against a live client.

### Which commands download the model

Only `memtrunk hooks install`, `memtrunk model fetch` and the long-lived `memtrunk mcp` server
download the model. `hooks install --url` skips the download. A hook never downloads. When the model files are not in the cache, each hook
that can embed prints one line on stderr and runs lexical. These hooks are `recall`,
`capture-turn` and `consolidate`, with or without `--wait`. The line is:

`memtrunk hook: the embedding model is not installed, recall runs lexical. Run: memtrunk model fetch`

### A turn is always recallable

`memtrunk hook capture-turn` stores the turn first. Then it enriches the turn so that the next
prompt can recall it. The in-process model needs time to load, so each hook gives it a deadline:
four seconds for `capture-turn` and two seconds for `recall`. When the model is late or cannot
load, the hook drops it for that process and does the work with no vector.

- `capture-turn` stores the turn with no vector. Lexical recall finds the turn at once.
- `recall` waits at most two seconds for the model, and then answers from lexical search. When the
  model is not installed, it answers at once. The three second limit of its work starts after the
  imports. On a loaded laptop a whole `recall` process can still take longer than three seconds,
  see the times below.
- A later `capture-turn` hook, or the background step of `memtrunk mcp`, gives a vector to each
  turn that has none. This covers all rows of the database, also rows of another `--user-id`. It
  runs at most four batches and stops after 2.5 seconds. The step never runs on the recall pool.

A default hook prints nothing on stdout, except the recall block of `recall`. It prints nothing on
stderr when all is well.

### Local consolidation

Consolidation turns the turns of a session into a digest with its facts and decisions. The local
engine writes these digests only when you configure an LLM summarizer. Without one, the engine
keeps the raw turns, writes no digest and no extractive digest, and `memory_status` says why in
one warning. Recall of raw turns works as before.

**What leaves your machine.** The engine sends the text of the turns of each consolidated session
to the host that you named, and sends nothing else there. It writes no key to a log, to stderr, to
stdout or to an error text. To stop, unset `MEMORY_SUMMARIZER_API_KEY` in the environment of the
client. The engine then sends nothing, and the digests that it wrote stay in the database.

The embedding library ONNX Runtime has its own usage telemetry. The package sets
`ORT_DISABLE_TELEMETRY=1` before the library loads. If you set `ORT_DISABLE_TELEMETRY` to a value,
your value stays.

**Which directories get consolidation.** A gate on a path covers every project below it. So the
engine opens the gate only for a project directory, and it never opens it for the file system root,
for the home directory or for a parent of the home directory. It also refuses a directory directly
under the root (for example `/tmp`, `/srv`, `/opt`, `/usr`), the shared temporary folders
`/private/tmp`, `/var/tmp` and `/private/var/tmp`, and a mount root (`/Volumes/<name>`,
`/mnt/<name>`, `/media/<name>`). A project inside them stays allowed, for example `/tmp/x`,
`/srv/app` and `/Volumes/disk/project`. A name that is not a valid path gets no gate. The engine
compares resolved paths, so a symlink, a trailing slash, `..` and the case of a name do not change
the result. A gate on a directory covers every project below it, so start the client in the
directory of one project.

- A hook opens the gate for the `cwd` of its own event.
- `memtrunk mcp` opens the gate for its own working directory. It opens it for a project that
  an accepted `memory_capture_turn` names only when that project equals the working directory or
  lies below it.
- A `memory_recall` never opens a gate. It only asks the server to run a tick.
- A server or a client that starts in the home directory gets no consolidation. Its sessions stay
  raw, and `memtrunk status` says why in one line. Start the client in a project directory.

**The rule.** The engine counts a summarizer as configured when `MEMORY_SUMMARIZER_API_KEY` is set
in the environment of the process, and `MEMORY_SUMMARIZER_PROVIDER` is not `extractive` or `fake`.
The memory package reads no settings file. A hook runs in the environment of the client that
starts it, so export the key in the shell that starts the client. `hooks install` never writes a
key into a client file. This holds for `MEMTRUNK_MEMORY_KEY` of remote mode too. See
[Install in remote mode](#install-in-remote-mode). The engine opens the Deep gate for the user and the project of the hook
only when this rule holds, and it never overrides a project that the user turned off.

Set the variables below. Use the values of your provider.

| Protocol | Variables | The engine posts to |
| --- | --- | --- |
| `anthropic` (default) | `MEMORY_SUMMARIZER_API_KEY`, optional `MEMORY_SUMMARIZER_MODEL`, optional `MEMORY_SUMMARIZER_BASE_URL` | `{base URL}/v1/messages`, with the header `x-api-key` |
| `openai` | `MEMORY_SUMMARIZER_API_KEY`, `MEMORY_SUMMARIZER_PROTOCOL`, `MEMORY_SUMMARIZER_BASE_URL`, `MEMORY_SUMMARIZER_MODEL` | `{base URL}/chat/completions`, with the header `Authorization: Bearer` |

- With the `anthropic` protocol and no base URL, the local engine calls `https://api.anthropic.com`.
  An Anthropic key works at that host only, so the protocol names it. The HTTP service keeps its
  own default, the gateway of its instance.
- The `openai` protocol never has a default host. Set `MEMORY_SUMMARIZER_BASE_URL` to the part of
  the URL before `/chat/completions`, for example a URL that ends in `/v1`. Set
  `MEMORY_SUMMARIZER_MODEL` to a model name that this endpoint knows. The default model name is a
  Claude name, so the engine does not use it with `openai`.
- Any other value of `MEMORY_SUMMARIZER_PROTOCOL`, `openai` with no base URL, or `openai` with no
  model is a config error. A hook prints one line that names the variable and exits with status 0,
  so a hook never breaks the client. `memtrunk status` and `memtrunk mcp` print the same line and
  exit with a non-zero status.

**When a session is consolidated.** A tick takes the sessions that have been idle for
`MEMORY_CONSOLIDATION_IDLE_SEC` seconds (default 1800), and the live sessions that hold 60
unconsolidated turns. The tick does not take a live session after each reply, so a long chat costs
one summarizer call for each window and not one for each reply. A session in a project that did not
get its gate opened stays queued until a hook runs in that project. `--wait` queues the session of
the hook and consolidates it at once. A run that finds no job, no idle session and no full window
does nothing: it opens no gate and loads no model.

**Who runs it.** No daemon runs. The `consolidate` hook (Claude Code and Gemini CLI) runs the tick
inside a time limit. The background step of `memtrunk mcp` runs it too, once when the server starts
and again after each capture or recall that succeeded. It never delays a reply. The rule above
decides which gate it opens.

- Codex CLI has no `consolidate` hook, because its `notify` program only captures. Codex consolidates
  while its `memtrunk mcp` server runs. Codex starts that server, and the server runs the tick when
  it starts and after each recall or capture call that succeeded. Codex starts the server in the
  directory of the project, and that directory is the one whose sessions get digests. The sessions
  of earlier days wait until the next Codex session starts the server in the same project
  directory. A Codex session that starts in the home directory gets none.
- Work that does not fit in the limit goes back to the queue, and the next hook or the server
  continues it.
- A turn is never digested twice, because a digest and the job state are written in one
  transaction. A long session takes several runs, one digest each. A stop in the middle of a
  summarizer call can still bill that call, and the next run asks again. See
  [The digest queue](#the-digest-queue).

**The time limit.** The `consolidate` hook stops itself after 30 seconds. `--time-limit SECONDS` sets
another limit, and it bounds `--wait` too. Without `--time-limit`, `--wait` has no limit. The
install writes limits that sit above 30 seconds, so the hook ends itself first.

| Client | What `hooks install` writes | Source |
| --- | --- | --- |
| Claude Code | `"async": true` and `"timeout": 60` (seconds) on the `consolidate` hook | The hooks guide of Claude Code: a command hook runs for 10 minutes by default, and `async` runs it in the background. |
| Gemini CLI | `"timeout": 45000` (milliseconds) on the `consolidate` hook | The hooks reference of Gemini CLI: the default is 60000 ms, and every hook runs inside the agent loop. |
| Codex CLI | No `consolidate` hook. `notify` starts `capture-turn` and does not wait for it. | The `notify` program of Codex runs detached. The server `memtrunk mcp` does the consolidation. |

With `--url`, the install writes the same limits on the same hooks. The `consolidate` hook then
sends its `memory_consolidate` call to the service.

A hook needs the model for the vectors of new facts. It gives the model the same deadline as
`capture-turn`, four seconds, and runs with no vector when the model is late.

**Spend caps.** The caps of the memory package stay in force, and a local user gets their defaults.

- The environment summarizer serves a user as the fallback summarizer. It has a cap of 1 USD for
  each user and UTC day. No environment variable and no setting of the local engine raises this
  cap. Only a saved fallback row, which the admin API of the HTTP service writes, carries its own
  cap.
- When the cap is reached, the local engine writes no extractive digest. The jobs stay queued
  until the next UTC day, and `memory_status` says that consolidation is paused, gives the cap and
  gives the time of the resume. The HTTP service keeps its old rule and writes extractive digests
  past the cap for a user with no stored digest summarizer.
- A user with a stored digest summarizer, or one that the fallback summarizer serves, gets no
  extractive digest. This holds also when no stored candidate can be built. When no summarizer of
  the chain can serve, the job waits or counts a failure, and its turns stay unread for a later
  run. After repeated failures the job goes to the dead-letter queue, and it gets
  [later chances](#the-digest-queue). Two faults are exceptions
  on the HTTP service. When the chain lookup fails, an extractive digest can still serve. When
  the spend read of the fallback fails, it can serve a user with no stored digest summarizer.
- A spend read that fails keeps the job queued too. The job tries again after a short delay.
- A second cap, `dailyDigestSpendCapUsd` (default 100 USD), stops the queue for the day when the
  estimated spend of the digests reaches it. The jobs stay queued.
- A further request of a digest chunk also stays under these caps. See
  [The digest queue](#the-digest-queue).
- The engine starts at most 60 digest calls each minute and runs at most 5 jobs at a time
  (`consolidationMaxRequestsPerMinute`, `consolidationMaxConcurrency`). A retry or a split inside one
  call sends more requests.
- `consolidationLookahead` (default 1) lets the digest calls of one user overlap. The host bound
  is 1 to 8, and the engine clamps a stored value to the same range. A value above 1 stores what
  a run stores that handles the sessions of a user one after another in claim order. A value of 1
  does this only with `consolidationMaxConcurrency` set to 1. With a higher concurrency, the
  sessions of one user run at the same time and store in no fixed order. A value above 1 starts the
  calls for the next sessions while the engine stores the current one. Those early calls pass the
  same `consolidationMaxRequestsPerMinute` pacing. All of them share `lookahead` slots in one batch. A batch has at most `lookahead` early calls in flight,
  plus up to `consolidationMaxConcurrency` inline calls of the sessions that the engine stores.
  When the engine applies a session whose early call still waits for a slot, it cancels that call
  and makes the call itself.
- An early call reads the [known facts](#known-facts-in-a-prompt) of its session when it starts.
  A digest of an earlier session can correct one of them. So the engine reads them again before the
  later calls of that session, and in its store transaction. When the facts differ, it drops the
  early result and makes the call again. It does the same when one of these reads fails. A
  correction that commits after the last read changes nothing, because the sequential run reads the
  facts before its call too. When the first lookup of an early call fails or gets no query vector,
  there is no early call. The session then makes its call when the engine applies it.
- A value above 1 can cost a few more calls, because a dropped early call is paid. So the daily cap
  can stop the queue earlier. After a drop, the engine makes no second call when the memory gate is
  off, a turn is erased or the stored spend is at the cap. That stored spend leaves out what the
  batch reserved for other sessions. One log line for each batch counts the early results that the
  engine stored and dropped. The reasons are changed facts, a failed read, the consent and an
  erase. It counts only calls that were sent, and it leaves out a session that failed or stalled.
- Before each early call, the engine reads the memory gate of the user again. It starts no more
  early calls for that user when the gate is off, when the read fails, when a call fails, or when
  a session is not consolidated. An early call reads the gate of the user and of the project before
  it reads the facts, and again right before it sends. When the gate is off or the read fails, it
  does not send. A call that was not sent costs nothing, and the session waits. A request that already
  left when an admin turns memory off still completes. The call then sends no further request, as
  [Memory off during a job](#memory-off-during-a-job) says.
- The stall window and the item ceiling of a session open when the engine applies the session,
  not when its call starts. The stall floor formula is unchanged. A second call runs under the same
  window and ceiling. A ceiling that ends it counts as a failure of the session.

### `memtrunk status`

`memtrunk status [--data-dir DIR] [--json]` tells you which recall is live and why. It calls the
tool `memory_status` through the local engine and prints the fields as plain lines. `--json`
prints the whole result. The command loads no model, downloads nothing and sends no request. With
no `--data-dir` and no `MEMTRUNK_CONFIG_DIR`, it reads `~/.memtrunk`, the default directory of
`hooks install`. The first line of the output is the data directory that it read. The command never
creates a database. When the directory holds none, it prints `no database at <path>` and a line
that names `--data-dir`, and it exits with a non-zero status. It also exits with a non-zero status
when it cannot read the settings.

```text
dataDir: ~/.memtrunk
embeddingProvider: local
embeddingModel: hotchpotch/bekko-embedding-v1-a25m-quint8
denseLive: false
modelCached: false
consolidationEnabled: true
summarizerProtocol: anthropic
summarizerHost: api.anthropic.com
embeddedCount: 0
unembeddedCount: 41
rerankerProvider: none
llmEndpointConfigured: true
tiers: working 41
warning: Recall is lexical only: the embedding model is not in the cache. Run: memtrunk model fetch (downloads about 158 MB)
```

- `embeddingProvider` is the provider that the engine uses now. `embeddingModel` is its model.
- `modelCached` is `true` when every pinned model file exists. It proves nothing about their bytes.
- `denseLive` is `true` only when an embedder exists and can serve now.
  - For `local`, the files must exist, the stamp of an earlier hash check must list every pinned
    file with its pinned SHA-256, and no file may have changed since that check. A file that
    changed after the stamp gives `modelCached: true` and `denseLive: false`. A cache that was
    copied in and never checked has no stamp, so it is not live either. `memtrunk model fetch`
    checks every file, names the one that fails and writes the stamp. A first successful model
    load writes it too. The process must also not have dropped the model.
  - For `remote`, the last cached health probe must not say `unhealthy` or `disabled`. `fake` is
    always live and `none` never is.
  - A remote embedder with the provider `none` (embedder env `MEMORY_EMBEDDING_PROVIDER`) is a
    disabled embedder. Its health probe says `disabled`, not `unhealthy`, and it raises no outage
    alert. The connection test fails and says that the embedder is disabled. An embedder older than
    1.13.0 does not report this state, so it shows as `unhealthy`.
- `consolidationEnabled`, `summarizerProtocol` and `summarizerHost` tell whether the engine writes
  digests and where it sends the turns. The host is the host name only. The output never shows a
  key, a port, a path or a query. When the spend cap pauses consolidation, `consolidationEnabled`
  is `false`, `consolidationResumesAt` gives the time, and a warning names the cap.
- `embeddedCount` and `unembeddedCount` count your rows with and without a vector. The next
  capture over `memtrunk mcp`, and the next recall over it, gives a vector to the rows that lack
  one.
- `modelCached`, `dataDir` and the consolidation fields appear for the local engine only. The
  warnings about lexical recall and about a missing summarizer also appear in the local engine
  only. `memory_status` of the HTTP service adds `embeddingProvider`, `embeddingModel`,
  `embeddedCount`, `unembeddedCount`, `denseLive` and `rerankerProvider`, and its `warnings` stay
  as before.
- The plain output ends with one selection line, unless `MEMORY_LOCAL_SELECTION` is `off`. The line
  is one of these six.
  - `selection: on, artifact source: bundled`
  - `selection: on, artifact source: operator file`
  - `selection: off, the local embedding model is not in use`
  - `selection: off, the local embedding model is not installed`
  - `selection: off, numpy is not installed`
  - `selection: off, the selection artifact is not installed`

  The line is not part of `--json`. See [Local selection](#local-selection).
- The service lines come before the selection line. `--json` adds the key `localService`. See
  [The warm local service](#the-warm-local-service).

### Measured times

The numbers come from the Apple M3 Pro laptop of the developers, with 11 cores, Python 3.14 and
the wheel of this package. Other work ran on the laptop and its load average was 6 to 11, so
read the minimum of 15 runs as the best estimate of a quiet laptop. Each run is a whole process,
from `exec` to exit, with the model in the cache.

| Command | Minimum | Median | Maximum |
| --- | --- | --- | --- |
| `hook recall`, with the model | 1.37 s | 1.47 s | 7.87 s |
| `hook recall`, no model (`none`) | 0.62 s | 0.68 s | 0.78 s |
| `hook capture-turn`, with the model | 1.81 s | 2.02 s | 2.32 s |
| `hook consolidate` | 0.61 s | 0.74 s | 1.11 s |
| `memtrunk mcp`, first `memory_recall` | 0.67 s | 0.71 s | 0.86 s |
| `memtrunk mcp`, tenth `memory_recall` | 0.010 s | 0.011 s | 0.016 s |

The 7.87 s run was the first run in a new virtual environment. A second series, with an empty
model cache, had the same effect: its first run took 7.5 s and the other four took at most 1.1 s.
The first run in a new uv environment compiles the Python files, about 3.5 to 4 s more.
`memtrunk hooks install` does this compile, so install first. A check on the wheel showed that
`uv pip install` writes no compiled files, and that `memtrunk hooks install --no-model-download`
compiles the files that every hook imports, including the package, SQLAlchemy and pydantic. It does
not compile `fastembed`, so the first hook that loads the model compiles that. The check ran a
local install. We did not measure `hooks install --url`. Under a load
average of 10 or more, the median of `hook recall` rose to about 3.2 s, because the model then
misses its deadline in some runs. A hook process with the model uses up to 860 MB of memory.

With an empty model cache, a hook runs lexical. Five runs of `hook recall` took 0.72 s at the
minimum, 0.86 s at the median and 1.06 s at the maximum, without the first run. Five runs of
`hook capture-turn` took 0.75, 0.92 and 1.32 s.

A second series, with 10 runs at a load average of 5.9 to 7.9.
`hook recall` took 1.54 s at the minimum, 1.85 s at the median and 2.35 s at the maximum.
`hook capture-turn` took 1.95, 2.19 and 2.74 s. Two hooks that run at the same time use about
1.7 GiB together.

One `hook recall` with the model spends its 1.4 s like this: Python starts in 0.02 s, the imports of
this package take 0.4 s, the import of `fastembed` takes 0.18 s, the engine starts in 0.02 s, the
model loads in 0.5 s, the query embed takes 5 ms, the search takes 0.02 s, and the exit takes
0.2 s.

Runtime knobs change live through the admin settings API (`GET` and `PUT /v1/admin/settings`) and
apply without a restart.
