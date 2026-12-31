# Upgrade notes

This page lists the changes that need action when you upgrade.

## Contents

- [Memory service and database](#memory-service-and-database)
- [Local engine and hooks](#local-engine-and-hooks)
- [Benchmarks](#benchmarks)

## Memory service and database

- **Direct capture now checks the memory switch.** With auth on, handle a refusal when memory is
  off for the user. `POST /v1/ingest` and `POST /v1/admin/ingest` return status 400.
  `memory_capture_turn` returns a tool error. A Deep memory forbid alone does not block capture.
- **Live capture now checks the memory switch.** With auth on, `POST /v1/capture` and
  `capture_turns` store no turn of a user for whom memory is off. Each such turn counts as
  `rejected` in the answer. The other turns of the batch are stored. A Deep memory forbid alone
  does not block a turn, and a user with no mirror row is not off. When the service cannot read the
  switch, it stores no turn of the batch. The route then answers 503, and `capture_turns` returns
  `None`, so send the same turns again.
  - A closed row stores no new live turn of that user, in any project. This applies also to a user
    who is closed only for a project opt-out or a Deep memory forbid.
  - A restricted user that a short prune list removed by mistake loses each new live turn until the
    next push of the principal. A member of an organization that a short list removed loses them
    until the next push of the organization. The service does not keep a dropped turn.
- **A user that an older version deleted or pruned needs a repair.** The new closed row does not
  exist for such a user. See
  [Repair a user that an older version deleted or pruned](#repair-a-user-that-an-older-version-deleted-or-pruned).
- **Two mirror writes in one transaction can now raise `RuntimeError`.** This concerns code that
  imports the package and runs on PostgreSQL. The mirror writes are `upsert_principal`,
  `delete_principal`, `upsert_principal_org`, `delete_principal_org` and `prune_principals`. Each
  takes a consent lock until the transaction ends. The first write of a transaction waits for its
  lock. A later write does not wait. If another transaction holds a lock that conflicts, the call
  raises `RuntimeError` with the text `Conflicting consent change`. Roll back the whole transaction,
  then run it again. Each route of the service does one mirror write in each transaction.
- **An open org change or prune makes other consent calls wait.** On PostgreSQL,
  `upsert_principal_org`, `delete_principal_org` and `prune_principals` take one lock for all users
  until the transaction ends. Until then, each principal push, principal delete, direct capture and
  storing of a recall query waits, also for another user. Each other org change or prune waits too.
  A call of the service fails after a wait of 30 seconds. A `statement_timeout` above 30 seconds
  raises this limit, and 0 removes it. A call in your own session uses the `statement_timeout` of
  that session in the same way. So commit a transaction with such a change soon. Live capture takes
  no consent lock and does not wait.
- **A memory service token must be ASCII.** This covers `MEMORY_SERVICE_AUTH_TOKEN` and each token
  of `MEMORY_SERVICE_AUTH_TOKENS`. Before, a client that sent the Latin-1 bytes of a token that is
  not ASCII was accepted. Now such a request gets status 401, and the service logs a warning at
  start. Replace such a token with an ASCII one in the service and in each client.
  - The service also refuses a presented value that is not ASCII. This applies to a token and to an
    API key. Before, a no-break space (byte `0xA0`) or a next line byte (`0x85`) around the value
    was removed. The list parser of `MEMORY_SERVICE_AUTH_TOKENS` still trims such a character around
    a configured token, with no warning. No migration is necessary.
- **A direct remember write is refused when memory is off for the user.** Before, the service
  embedded the text and stored it. Now `memory_remember` returns a tool error. `POST /v1/ingest` and
  `POST /v1/admin/ingest` with `remember` set to `true` answer with status 400.
  `remember_durable_memory` raises `DirectIngestConsentError`. A client that writes for such a user
  must handle the refusal. With auth off, this check refuses nothing. See
  [Memory off and a direct remember write](../memory/README.md#memory-off-and-a-direct-remember-write).
- **A summarizer write that changes a URL or a provider needs the key again.** Before, a candidate
  with no `apiKey` kept its stored key, also for a new `baseUrl` or `provider`. Now the service
  answers 422 and stores nothing. Change your client so that it sends `apiKey` with such a change.
  An empty string clears the key. See
  [Summarizer chain writes](../memory/README.md#summarizer-chain-writes).
- **`POST /v1/recall` refuses a field that it does not know.** Before you update the service, check
  the fields that your own client sends. The service accepts the fields of `RecallServiceRequest`.
  A field that the old service ignored makes the new service refuse each recall of that client with
  status 422. The other routes still ignore a field that they do not know.
- **Update the service before your host sends `own_rows_only`.** A service that does not know the
  field ignores it, and can answer with rows of other members. So check that the reply holds
  `own_rows_only: true`. The same order applies to each later field, because the service now
  refuses a field that it does not know. See [Project sharing](../memory/README.md#project-sharing).
- **A deleted memory id is not used again on SQLite.** Before, SQLite could give the id of a deleted
  memory to a new row. A new file no longer does that. An existing file needs a rebuild of its
  memory table. The rebuild runs in one transaction. It keeps each row, column, index, trigger and
  search result of the table.
  - For a database of 4 MB or less, no action is necessary. The next hook or `memtrunk mcp` start
    rebuilds the table.
  - For a larger database, a start changes nothing and logs one warning. Stop the memory service and run
    `memtrunk service stop`. Copy the file. Then run
    `MEMTRUNK_CONFIG_DIR=~/.memtrunk memtrunk db upgrade`.
  - The HTTP service does not rebuild at its start. Run `memtrunk-memory db upgrade` before you
    start it.
  - `db upgrade` also converts JSON vectors, and that change is one-way. See below.
  - Keep free disk space of about three times the size of the database file. The file stays about
    twice as large until `VACUUM` runs.
  - An id that SQLite used two times before the rebuild stays as it is.

- **Project sharing is off by default.** `memoryProjectSharingEnabled` was on by default. An
  install with a stored value of this setting sees no change. To keep sharing on, a master admin
  stores it with `PUT /v1/admin/settings` and the body
  `{"updates": {"memoryProjectSharingEnabled": true}}`. Send the service token and an
  `X-Memory-Actor` header of a `master_admin`, as in the requeue call below. The stored pool rows
  stay while the setting is off. A memory that a member already received can also stay in the memory
  of that member. A saved reply can repeat it, and project sharing can pass that copy on. A leave, a
  consent change or an erase of the first owner does not remove the copy. No migration is necessary.
- **A hop needs the pool of its request.** A host that forwards the loop fields to `POST /v1/hop`, or
  that calls `run_hop`, must pass `pool_project` from the loop context. Without it, a hop shows the
  rows of the caller only. A host loses the shared rows in hops until it passes the field. Nothing
  else changes. No migration is necessary.
- **A saved hop needs the `sources` of its hop.** This concerns only a host that calls `run_hop`
  itself. On PostgreSQL, pass the `sources` object of `run_hop` to `append_hop_entry`. A hop that is
  saved without it holds no erase marks. The next request of the session then drops all its saved
  blocks and runs its own recall. No migration is necessary.
- **Project sharing needs an organization.** People without an organization no longer share project
  memory with each other. The manual join answers them with status 400, so a program that shows a
  sharing switch must show the error text or hide the switch. See
  [Project sharing](../memory/README.md#project-sharing). No migration is necessary.
- **Each delete now changes the entity graph.** A project delete now removes the relations of the
  deleted digests, as the session erase does. The retention sweep, the sync of a knowledge document
  and the purge of hidden rows follow the same rule. A kept entity takes the times of its remaining
  memories. See [The entity graph](../memory/README.md#the-entity-graph). No migration is necessary.
  - Rows that an earlier delete left stay. To count them, run `memtrunk-memory entities prune`. Add
    `--delete` to remove them. See [Remove old graph rows](../memory/README.md#remove-old-graph-rows).
- **The graph lock of PostgreSQL covers one user.** An old process and a new process use different
  lock keys, so they do not wait for each other. Stop each old process before you start the new
  version.
- **A restated fact of another session is a row of its own.** The row has the new tier `restated`.
  No migration is necessary, and rows that exist do not change. See
  [Facts and sessions](../memory/README.md#facts-and-sessions).
  - The `sourceIds` of a fact gets no source of another session from a new fold or sweep.
  - An export can hold closed rows with the tier `restated`. A program that imports an export must
    not send that tier, because the ingest API refuses it.
  - An erase of a session can make a closed row of another session the latest fact.
  - Fewer erases refuse. A fact that already has sources of two sessions still refuses.
- **A session erase keeps a graph relation that another session also states.** Before, the erase
  refused. It now takes the erased sources out of the relation, and the relation returns to the
  default weight. No migration is necessary. See
  [Facts and sessions](../memory/README.md#facts-and-sessions).
- **The digest prompts show facts of the same session only.** The settings of the known facts keep
  their names, defaults and bounds. The first digest of a session shows none. A correction across
  sessions now depends on the duplicate check. See
  [Known facts in a prompt](../memory/README.md#known-facts-in-a-prompt).
- **The memory database has nine new migrations since 0.8.0.** The new head is
  `0027_placed_project`. They add tables, indexes and columns, drop one duplicate index and
  change no stored row.
  - On PostgreSQL, the memory service does not migrate when it starts. Run
    `memtrunk-memory db upgrade` before you start the new version. The Docker Compose stack runs
    this command for you.
  - `0020_overview_count_indexes` adds four indexes for the counts of the Memory overview.
  - `0021_drop_mention_entityid_index` drops an index that a unique index already covers.
  - `c9e4a7b2d158` adds an index for the duplicate check of new facts.
  - `0022_subagent_turn_fact_run` creates the table for the runs of the subagent turn facts stage.
  - `0023_hidden_row_marker_index` adds an index for the count of hidden rows.
  - `0024_recall_total` creates the table for the recall totals.
  - `0025_facts_hnsw_index` adds a vector index for the latest semantic and procedural rows. Its
    build takes longer than a build of the other indexes. The build does not block writes.
    Raise `maintenance_work_mem` before you run the upgrade, for example to 512 MB, if the server
    has the memory. A fast build needs a value that holds the whole graph.
  - A synthetic test database with 63,000 fact rows and 2 CPUs gives an idea of the time. The index
    had 70 MB. With searches and writes going on, the build took 13 minutes with 512 MB of
    `maintenance_work_mem`, and 30 minutes with the PostgreSQL default of 64 MB. With no other work
    it took 2 minutes with 400 MB. During the build, searches took about 1.4 to 4 times as long at
    the median.
  - After `0025_facts_hnsw_index`, a new or changed fact row is also written to this second vector
    index, so such a write costs more.
  - PostgreSQL builds and drops these indexes with `CONCURRENTLY`, so writes to the tables
    continue. On a large table a build can take a long time, and it adds CPU and disk load. Only
    the vector index of `0025_facts_hnsw_index` has a measured build time.
  - A build also waits for older transactions. If a lock wait is longer than 30 seconds, the
    command fails. End the long transaction and run the command again. The new run removes the
    invalid index that a failed build left.
  - `0026_consolidation_job_revive` adds three columns to `consolidation_job`. It rewrites no table
    and builds no index. It takes an `ACCESS EXCLUSIVE` lock on `consolidation_job`. If it cannot get
    the lock in 3 seconds, the command fails and changes nothing. Run it again. The times below are
    from a busy test host with 300,000 synthetic jobs:

    | Upgrade of `consolidation_job`, 300,000 rows | Wait for the lock | Lock held |
    | --- | --- | --- |
    | No other work | 1 to 3 ms | 4 to 6 ms |
    | The claim of the old version repeats | 100 to 130 ms | 5 to 32 ms |

    The whole upgrade command took 0.6 seconds while the claim repeated.
  - `0027_placed_project` adds one nullable column to `session_memory`, `session_memory_archive` and
    `memory_capture_turn`. It rewrites no table and builds no index. It takes an
    `ACCESS EXCLUSIVE` lock on each of the three tables. If it cannot get a lock in 3 seconds, the
    command fails and changes nothing. Run it again.
  - On SQLite, these migrations do not run. The hooks, `memtrunk mcp` and `memtrunk db upgrade`
    create the two new tables and add the new columns. An existing table gets none of the new
    indexes. For the HTTP service, copy the file, run `memtrunk-memory db upgrade`, then start it.
    That command is also one-way.
- **Behind a transaction pooler such as PgBouncer, set `MEMORY_DATABASE_DIRECT_URL` before you
  upgrade.** The re-embed pass and the injection signal scan now end the transaction of their lock
  at once. Without a direct connection, the lock can stay held on a server connection of the pooler.
  The two passes can then stop until the pooler closes that connection.
- **`memtrunk db upgrade` is one-way for SQLite.** This release stores vectors as float32 bytes.
  The command converts the JSON vectors of an existing SQLite file.
  - An older version cannot read the converted file, so copy the file first.
  - Stop the memory service while the command runs. Run `memtrunk service stop` too, because the
    warm service keeps the database open.
  - The command has no `--data-dir` option. Run it as
    `MEMTRUNK_CONFIG_DIR=~/.memtrunk memtrunk db upgrade`.
  - A file that you do not convert keeps working. The scan stays as slow as before for each
    unconverted row.
- **Stop each old process before you start the new version.** Do these steps in this order.
  1. Stop the memory service, its workers and each other process that uses the database. For a
     local install, also run `memtrunk service stop`.
  2. Run the upgrade with the new version: `memtrunk-memory db upgrade`, or `memtrunk db upgrade`
     for a local install. The Docker Compose stack runs it for you.
  3. Start the new version.
  - **The new version does not work on the old schema.** On PostgreSQL, each read and write of the
    memories fails until the upgrade ran.
  - **Do not run an old and a new process together.** An old process starts and works on the new
    schema, but it ignores the stored place. Its retention sweep and its digest can then give a
    turn to the project before it.
- **The way back from `0027_placed_project`.** An old version works on the new schema, but it
  ignores each stored place. So each turn with one belongs to the project before it again, also for
  a digest. On PostgreSQL, its `db current` and `db upgrade` stop with `Can't locate revision`, as
  below. A downgrade of the database drops the column, and the stored places are lost.
- **The way back from `0026_consolidation_job_revive`.** A build whose head is
  `0025_facts_hnsw_index` works on the new schema. Its service starts, and its jobs run.
  - Its `db current` and `db upgrade` stop with
    `Can't locate revision identified by '0026_consolidation_job_revive'`. The Docker Compose stack
    runs `db upgrade` before the service, so the old stack does not start.
  - To go back to such a build, stop the new service. Then run this command with the new version,
    against the same database:

    ```bash
    python -c "from alembic import command; from memtrunk_memory.shared.platform.migrations import make_memory_alembic_config as config; command.downgrade(config(), '0025_facts_hnsw_index')"
    ```

  - The downgrade drops the three columns, so the revive counts are lost. It takes the same lock.
    With 300,000 jobs it took 0.3 seconds. The lock was held for 3 to 15 ms, also while a claim
    repeated.
  - SQLite needs no step. The old build works on a file that the new build changed.
- **Turns of a switched-off project now expire. This deletes text.** With consolidation on, a turn
  of a project with Deep memory off stayed for ever, because no digest covered it. The retention
  sweep now deletes it when it is older than `memoryRetentionDays`. This includes turns that wait
  since before the upgrade, and turns with no project that no digest can read. The default window is
  36500 days, so a default install deletes nothing. If you set a shorter window and you want to keep
  these turns, act before you start the new version. Raise `memoryRetentionDays`, or set
  `memoryRetentionAction` to `retain-inactive`, which archives each row before the delete. See [The
  digest queue](../memory/README.md#the-digest-queue).
- **Jobs that are already dead get later chances.** The worker takes at most 20 of them in each
  tick. Each one gets one attempt after each delay, at most `consolidationDeadReviveMax` times. This
  can cost model calls. The daily spend cap still holds. Set `consolidationDeadReviveMax` to 0 to
  keep them dead.
  - While two versions run, an old worker can fail a revived job. It stores no time for the next
    chance, so a new worker revives that job at once. The count of chances still holds.
- **One digest covers one project.** A session with turns of several projects now gets a digest for
  each project with Deep memory on. Turns of a switched-off project in such a session are no longer
  digested. Before, the digest of an open project could hold them. A turn with no project now goes
  with the project of the nearest earlier turn of its session. Stored digests do not change.
- **A very long session now gets several digests,** one for each run of
  `consolidationMaxChunksPerRun` chunks. Set it to 0 for no limit.
- **A failed digest now keeps its turns for a later run.** 0.8.0 marked a failed chunk's turns as
  consolidated. On the HTTP service, a user with a stored digest summarizer, or with a fallback
  below its daily cap, gets no extractive digest, unless a database read of that lookup fails.
  - By default, 5 failures in a row make a job dead, and later turns of that session wait until a
    later chance succeeds. On the HTTP
    service, list dead jobs with `GET /v1/admin/consolidation/dead-letter`. Requeue one with
    `POST /v1/admin/consolidation/{job_id}/requeue`. Send the service token and this header:
    `X-Memory-Actor: {"user_id":"op","role":"master_admin","auth_enabled":false,"can_read_all":true,"is_master_admin":true,"read_only":false,"impersonating":false}`
  - The local engine has no requeue command. Its `consolidate` hook now also picks up a job that a
    stopped process left.
- **`POST /v1/recall` excludes `attribution_session_id`, not `session_id`.** Send there the id that
  you capture with. A request with no `session_id` no longer gets its own turns back. If all matches
  are its own, it gets only those older than 30 minutes. A `<memory_search>` hop keeps the same scope.
- **The secret scrub covers more text.** New digests, facts, procedures, roll-ups, agent reports and
  graph names can show `***redacted***`. Rows that are already stored do not change. See
  [Secrets in stored memories](how-it-works.md#secrets-in-stored-memories).
- **A replayed turn with an encoded secret can be stored a second time.** A turn without a `turn_id`
  that holds a secret behind an encoded border gets a new dedup key, because the key hashes the
  scrubbed text. A replay of such a turn from before the upgrade is stored a second time.

### Repair a user that an older version deleted or pruned

An older version removed the mirror row of a deleted or pruned user. It kept the captured turns and
the stored memories. Background jobs do not treat a user with no row as off. So the new closed row
does not protect the stored data of such a user, and a job can send it to a model or an embedder.
This matters for a user who had memory off, an admin Deep memory forbid, or a project with recall
off.

The repair ends with a principal delete. A principal delete erases the project switches, the stored
recall queries and the rows of a registered erasure provider of the user. The service also drops
the saved recall blocks in its process memory that hold rows of the user. It keeps the captured
turns and the stored memories.

To find candidate users, run this query on the memory database:

```sql
SELECT "userId" FROM session_memory
UNION SELECT "userId" FROM session_memory_archive
UNION SELECT "userId" FROM memory_capture_turn
EXCEPT SELECT "userId" FROM memory_principal;
```

It lists each id that has stored rows and no mirror row. The list can also hold ids that never had
a principal. Check each id against your host before you repair it. For a live user of your host,
send the full principal and do not delete it.

1. Check that the memory service runs with `AUTH_ENABLED=true`. With auth off, a delete keeps no
   closed row, so do not use these steps.

   **Warning:** Use steps 2 and 3 only for a user that your host no longer holds. For a live user,
   step 2 replaces the switches, and step 3 then closes the user.

2. Send `PUT /v1/principals/{user_id}` with the service token. Send the full principal with the
   restriction that the user had, and set `enabled` to `false`. Memory is then off for the user
   until step 3. If you do not know the old switches, `enabled: false` alone is enough. This body has
   each required field, for a user whose old switches you do not know:

   ```json
   {
     "enabled": false,
     "approvedAt": null,
     "role": "member",
     "orgId": null,
     "memoryEnabled": true,
     "memorySelfEnabled": true,
     "memoryAdminEnabled": true,
     "sessionContentOptIn": false,
     "captureUnattributedEnabled": false,
     "agentMemoryOptInAt": null,
     "usefulnessJudgeOptInAt": null,
     "usefulnessJudgeEnabledAt": null,
     "usefulnessCrosscheckOptInAt": null,
     "usefulnessJudgeEnabled": false
   }
   ```

   The answer is `{"changed": true}`.

3. Send `DELETE /v1/principals/{user_id}`. The answer is `{"deleted": true}`.
4. Check the memory database. This query must give `memtrunk:deleted`:

   ```sql
   SELECT "role" FROM memory_principal WHERE "userId" = '<user_id>';
   ```

## Local engine and hooks

- **The data directory changed.** Hooks now write to `~/.memtrunk`. Memory that older hooks wrote
  to `./data` is not read after a new install. The install prints one line about it with two
  remedies.
  - Run `hooks install --data-dir <project>/data` to keep using that directory.
  - Or copy `memtrunk.db` into `~/.memtrunk`, when no `memtrunk.db` exists there yet.
  - Stop every memtrunk process before you copy.
  - Copy `memtrunk.db-wal` and `memtrunk.db-shm` with it.
- **The local engine picks its own embedding provider.** An explicit `MEMORY_EMBEDDING_PROVIDER`
  wins. Else a set `MEMORY_EMBEDDER_URL` means `remote`. Else the engine uses `local` when
  `fastembed` is installed, and `none` when it is not. The settings class still defaults to
  `remote`, and the HTTP service never applies this rule.
- **The hooks start a warm service.** After the first `recall` or `capture-turn` hook call, a
  background process keeps the model in memory (about 550 to 590 MB) and exits after 30 minutes
  without a hook call. Set `MEMORY_LOCAL_SERVICE_IDLE_MINUTES=0` to restore the behaviour of the
  earlier release. The `memtrunk` command is now a thin launcher that imports the full command
  line only when a call needs it. See [The warm service](how-it-works.md#the-warm-service).
- **Local consolidation is new.** With `MEMORY_SUMMARIZER_API_KEY`, the local engine writes LLM
  digests only, and only for a project directory. Without it, memory keeps raw turns and writes no digest. The full rule is in
  [memory/README.md](../memory/README.md).

## Benchmarks

- **The QA benchmark reads with reader prompt v3 by default.** This changes the benchmark only. The
  product header and every product setting stay as they were. A new `qa_bench` run reads with v3,
  so its score for the same corpus differs from an older run. Pass `--reader-prompt v2` to repeat a
  run that read with v2. A resume of an old run directory with no option stops with the option to
  pass.
- **The LoCoMo preset `d2v3` is now `d2v3-llm`.** The old name has no alias. A run with
  `--preset d2v3` fails.
  - Pass `--preset d2v3-llm` instead.
  - Use `d2v3-raw` for a run with no LLM call in the write path.
  - `benchmarks/locomo/run.sh` uses `d2v3-llm` when you pass no preset.
- **The benchmark package `benchmarks` is now `memtrunk_benchmarks`.** The wheel no longer ships a
  top-level package named `benchmarks`, and the old name has no alias.
  - Change each `python -m benchmarks.<module>` call to `python -m memtrunk_benchmarks.<module>`.
    For example, run `python -m memtrunk_benchmarks.locomo_bench`.
  - Change each `import benchmarks` in your own code to `import memtrunk_benchmarks`.
