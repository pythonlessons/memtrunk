# How it works

This page explains how the hooks, the warm service and a recall work, and what leaves your machine. It is for readers who want to know what MemTrunk runs on their machine.

## Contents

- [The hooks](#the-hooks)
- [One turn from two paths](#one-turn-from-two-paths)
- [The warm service](#the-warm-service)
- [How a recall works](#how-a-recall-works)
- [Where the data lives](#where-the-data-lives)
- [Secrets in stored memories](#secrets-in-stored-memories)
- [Check the state](#check-the-state)
- [What leaves your machine](#what-leaves-your-machine)
- [What the hooks cost](#what-the-hooks-cost)
- [The lexical fallback](#the-lexical-fallback)
- [Why no reranker](#why-no-reranker)

## The hooks

| Hook | What it does |
|------|--------------|
| `memtrunk hook capture-turn` | Stores the user and assistant turn first, with no LLM call. Then it enriches the turn so that the next prompt can recall it. |
| `memtrunk hook recall` | Reads the prompt, searches memory and prints the matches as added context for the client. |
| `memtrunk hook consolidate` | Turns the turns of a session into episodic digests, typed facts, reusable procedures and entity-graph relations. It needs an LLM summarizer that you configure. It writes digests only for a project directory. |

A hook never fails your client. A failure prints one line on stderr and the hook exits with
status 0. One case prints two lines: a summarizer call that fails in the `consolidate` hook logs the
failover and then the failed digest. The `recall` hook gives its search 3 seconds. Process start and
exit come on top, so a run can last longer. See the table below. The `consolidate` hook runs in the
background on Claude Code (`async`) and stops itself after 30 seconds.

On Gemini CLI the `consolidate` hook runs in the agent loop. It can take up to 30 seconds when a
summarizer key is set.

Claude Code and Gemini CLI consolidate through the `consolidate` hook. Codex CLI has no such hook.
Codex consolidates only while its `memtrunk mcp` server runs. It consolidates in the directory
where Codex starts that server. The server consolidates once at start and after each
`memory_recall` or `memory_capture_turn` call.

A client with no hooks gets a pull-based hint instead. The `initialize` reply of the memory server
has a short `instructions` text, and the descriptions of `memory_recall` and `memory_remember` say
when to call them. A client may ignore `instructions`, so a model can still skip the tools. See
[A connector has no hooks](integrations.md#a-connector-has-no-hooks).

A hook that runs with `--url` calls a memory service and runs no local engine. When the agent
already sends its model requests through that service, the hook does nothing. See
[One memory source for each session](integrations.md#one-memory-source-for-each-session).

### The project of a hook

The hooks fold a Claude Code worktree path (`<repository>/.claude/worktrees/<name>`) to the repository root before they send the project. This applies to every hook, in local mode and with `--url`, and to an explicit `--project` value. A path that the rule rejects, for example a temporary directory, stays as it is.

In local mode, new rows use the repository root. Rows stored earlier under a worktree path keep that key and are not rewritten. A recall from the repository root does not see those rows. The hosted gateway applies the same rule to the `project` argument of each MCP tool call, and it rejects a path that the rule refuses. A local MCP tool call that names a worktree path is not folded, so the model can name the repository root itself.

## One turn from two paths

A session can reach memory by two paths. The gateway captures a turn from the model request, and a hook captures the same turn. The two paths write different keys, so the unique key alone cannot see that both rows hold one turn.

Memory checks for a twin before it stores a turn from either path. A stored row of the other path is a twin when these facts hold:

- The user, the session id and the role are the same.
- The content is the same after memory trims it and folds every run of white space to one space.
- The timestamps are at most 120 seconds apart.

The first turn to arrive stays, and the second turn is dropped. When the hook turn arrives first, the stored row has no correlation id, so memory loses the usefulness signal of that turn. Memory counts the drop as a duplicate. It never changes or deletes a stored row. A turn without a session id never matches, and neither does a timestamp that memory cannot parse. The check reads the newest 200 rows of the role in the session, so an old replayed transcript finds no twin.

The check fails open. When it fails, memory logs a warning and stores the turn, so a missed match leaves a duplicate and never loses a turn. On PostgreSQL an advisory lock on the session makes two concurrent writers take turns.

The trade-off: when one path missed the second copy, a user who says the same sentence twice in one session within 120 seconds can lose that second copy.

## The warm service

A hook is a whole process. Each call loads the embedding model again, and this takes most of its time.
The warm service keeps the model, the relevance gate and the database engine in one background process,
so a hook call becomes a short request to that process.

**It is on by default.** The first `recall` or `capture-turn` hook call starts the service. That call
runs as before and loads the model in its own process. Every later call goes to the service and
returns in tens of milliseconds. The `consolidate` hook never starts the service. It uses the
service only when one runs.

**What it costs.**

- While it runs, the service holds about 550 to 590 MB of resident memory. Its load peak is about
  814 MB.
- It exits after 30 minutes without work. A recall, a capture or a consolidate request restarts
  the timer. A `status` call does not. After the exit, no process and no memory stay behind.
- It also exits when you delete its data directory.
- Each data directory has its own service. `hooks install` writes one data directory for all your
  projects, so one service serves them all.

**Turn it off.** Set `MEMORY_LOCAL_SERVICE_IDLE_MINUTES=0` in the environment of the hook. With the
value 0 no process starts, no file appears and a hook runs as it ran before the service existed. Any
other value is the idle time in minutes. A blank value counts as not set, so it means 30.

**When a hook uses it.** A hook uses the service only for the local engine:

- The platform is Linux or macOS. On Windows the setting has no effect and a hook always runs in
  its own process. The Windows transport is not decided yet.
- The local embedding provider is in use and the model is in the cache. Another provider never
  starts a service.
- The database is the SQLite file of the data directory. A hook with `MEMORY_DATABASE_URL` or
  `DATABASE_URL`, with `--url` or with `MEMTRUNK_MEMORY_URL` runs in its own process.
- The service runs with the same user, data directory, `--user-id`, package version and `MEMORY_*`
  settings as the hook. Any other hook runs in its own process.
  A service with other settings that is older than one minute gets a request to leave, and a new
  one takes its place. A service of an older package version also gets a request to leave.
- A `consolidate` hook with a summarizer setting (`MEMORY_SUMMARIZER_*`), `--wait` or `--time-limit`
  runs in its own process. The service never gets a variable whose name holds `KEY`, `TOKEN`,
  `SECRET`, `PASSWORD` or `CREDENTIAL`.

A hook never fails because of the service. When the service is missing, slow or in error, the hook
runs its own in-process path as before. A hook waits at most 1 second for the service. A `recall`
keeps the rest of its 3 seconds for its own path. The other hooks have no time budget, so a service
that hangs costs them that 1 second.

**Known limits.**

- A service that you stop with `kill -9` right after `capture-turn` returns can lose the enrichment
  of that turn. A recall may not find the turn until the next `capture-turn` call. Without the
  service, the hook finishes the enrichment before it exits. The idle exit, SIGTERM and
  `memtrunk service stop` finish the enrichment first.
- Two sessions with different `MEMORY_*` settings can replace the service for each other, at most
  once every 60 seconds while both are active. A call that finds a service with other settings runs
  in its own process.
- Without `--data-dir` and `MEMTRUNK_CONFIG_DIR`, the data directory is `./data`. A hook in a
  project that has a `data/` directory creates `data/service/` there. `hooks install` writes one data
  directory for all your projects, so this case does not arise with the default install.

**Where its files are.** The service keeps its files in `<data-dir>/service/`, a directory with mode
0700: a socket (mode 0600), a lock file and `service.log` (mode 0600). The names of the socket and the
lock file hold the package version. When the path of the socket would pass 100 bytes, the socket
moves to a hashed name in `/tmp/memtrunk-<uid>`. The log holds start, stop and error lines. It holds
no query text. A service accepts only connections of its own user.

**Commands.**

```bash
memtrunk status           # the service lines show: running or not, pid, uptime, idle time left, memory
memtrunk service stop     # ask the service to exit now (--data-dir selects the data directory)
```

The benchmarks and the MCP server (`memtrunk mcp`) do not use the service, and no benchmark number in this
file changes. Recall returns the same memories with or without the service.

## How a recall works

A recall turns a prompt into a block of memories for the client. It runs in seven steps.

1. **Three searches run on the prompt.** Each search returns at most `MEMORY_RECALL_CANDIDATES`
   rows. The default is 150 and the upper bound is 500.
   - The lexical search matches the words of the prompt.
   - The dense search compares the meaning of the prompt with the stored embeddings. It needs the
     embedding model. Without the model, recall skips this search.
   - The concept search starts from the first five distinct hits of the lexical and dense searches,
     lexical hits first. It finds rows that share extracted concepts with them.
2. **Reciprocal rank fusion joins the three lists into one ranking.** A row scores the sum of
   `1 / (k + rank)` over the lists that hold it. The three lists have the same weight by default.
   The constant k is the setting `MEMORY_FUSION_RRF_K`. It is 60 in the settings class, which the
   HTTP service uses, and 10 in the local engine. A smaller constant gives the first ranks of each
   list more weight.
3. **A reranker can reorder the list, but it is off by default.** See
   [Why no reranker](#why-no-reranker). `MEMORY_RERANK_TOP_N` (default 10) matters only when you set
   it above `MEMORY_RECALL_K`.
4. **A session cap applies.** The recall keeps at most `MEMORY_MAX_PER_SESSION` rows of one
   session. The value 0 means no cap.
5. **The recall keeps the first rows of the list.** This is the pool. Without the gate, the pool
   holds `MEMORY_RECALL_K` rows. The default is 150 and the upper bound is 200.
6. **The gate is optional.** When it is on, it scores each row of the pool with a file of numbers.
   It keeps the rows that score at or above a threshold. By default it orders them by probability
   per charged character (`MEMORY_PACKER_MODE=density`), and the block lists them in that order.
   `MEMORY_PACKER_MODE=score` keeps the best-score order and lists the block by time. With the
   gate on, the pool holds about 150 rows. `MEMORY_RECALL_K` and `MEMORY_RECALL_CANDIDATES` do not change that
   size. See [The relevance gate](relevance-gate.md#the-relevance-gate) and
   [Local selection](../memory/README.md#local-selection).
7. **Two ceilings cut the list.** First, `k` limits the number of rows. Then the character budget
   `MEMORY_INJECTION_MAX_CHARS` limits the size of the block that the client receives. The block
   also holds a header of about 1,440 characters. One row can use at most a quarter of the budget.
   `MEMORY_INJECTION_MAX_ROW_CHARS` can lower that share for each captured conversation turn. A
   digest, a fact or a document row keeps the quarter rule. With `MEMORY_INJECTION_ROW_EXCERPT` on,
   a turn that this ceiling cuts shows the text around the words of your prompt.
   `MEMORY_INJECTION_ROW_CAP_EXEMPT_ROWS` lets the first turns of the block keep the quarter rule.
   These three settings and `MEMORY_SELECTION_KEEP_FLOOR` are opt-in. They are off by default, also
   in the local engine, so the gate alone decides how many rows reach the block. The section
   "Recall depth and cost" in `memory/README.md` has the details and the variables that turn them
   on.

The two ceilings work like this.

- Without the gate, a call that sends no `k` uses `MEMORY_MCP_DEFAULT_K`.
- A call that sends `k` gets at most `MEMORY_MCP_MAX_K`. The tool refuses a `k` above that maximum.
  MemTrunk lowers a default `k` above the maximum to the maximum.
- With the gate on, a call that sends no `k` keeps every row that the gate kept and that fits the
  budget. A call that sends `k` keeps at most `k` of them.
- A `k` above the number of rows that the pool holds changes nothing. Without the gate, raise
  `MEMORY_RECALL_K` (up to 200) and, when the legs return too few rows, `MEMORY_RECALL_CANDIDATES`
  as well. With the gate on, the pool stays at about 150 rows, so a `k` above 150 changes nothing.
- The character budget can cut the list before `k` does.
- The MCP tool `memory_recall` takes a `max_chars` from 200 to 8000. It lowers the budget of that
  call and never raises it.

**What the hook sends.** The recall hook sends the prompt, the project and the session id. It sends
no `k` and no `max_chars`. So the settings above decide what the hook gets. On the local engine,
with the gate on, the hook gets every row that the gate kept and that fits 24,000 characters. With
the gate off, it gets about 150 rows within the same budget.

| Setting | Env var | Settings class default (HTTP service) | Local engine default |
|---------|---------|----------------------------------------|----------------------|
| `memory_recall_candidates` | `MEMORY_RECALL_CANDIDATES` | 150 | 150 |
| `memory_recall_k` | `MEMORY_RECALL_K` | 150 | 150 |
| `memory_mcp_default_k` | `MEMORY_MCP_DEFAULT_K` | 10 | 150 |
| `memory_mcp_max_k` | `MEMORY_MCP_MAX_K` | 50 | 150 |
| `memory_injection_max_chars` | `MEMORY_INJECTION_MAX_CHARS` | 8000 | 24000 |
| `memory_max_per_session` | `MEMORY_MAX_PER_SESSION` | 3 | 0, which means no cap |
| `memory_injection_max_row_chars` | `MEMORY_INJECTION_MAX_ROW_CHARS` | 0, which keeps the quarter rule | 0, opt-in |
| `memory_injection_row_excerpt` | `MEMORY_INJECTION_ROW_EXCERPT` | `false` | `false`, opt-in |
| `memory_injection_row_cap_exempt_rows` | `MEMORY_INJECTION_ROW_CAP_EXEMPT_ROWS` | 0, which exempts no turn | 0, opt-in |
| `memory_fusion_rrf_k` | `MEMORY_FUSION_RRF_K` | 60 | 10 |
| `memory_selection_keep_floor` | `MEMORY_SELECTION_KEEP_FLOOR` | 0, which adds no row | 0, opt-in, with the local gate on |
| `memory_local_selection` | `MEMORY_LOCAL_SELECTION` | `off` | `on` when the four conditions hold, else `off` |
| `memory_packer_mode` | `MEMORY_PACKER_MODE` | `density` | `density` |

The local engine is what the hooks and `memtrunk mcp` run. An explicit value of a setting wins over
the local engine default. The HTTP service keeps the settings class defaults.

### The plan of a dense search

This section applies to PostgreSQL. SQLite always compares the prompt with every row of the scope.

The vector index covers the rows of all users. PostgreSQL walks the index and then drops the rows of
other users and projects. For a small user or a narrow project, this walk can take long and can
miss near rows. So the dense search picks one of two plans.

- Before the search, a capped count estimates how many rows the scope holds. The count reads btree
  indexes and stops at the cap.
- A scope at or below the cap gets an exact scan. PostgreSQL reads the rows of the scope and sorts
  them by distance, so the result holds the true nearest rows.
- A larger scope uses the vector index. The process remembers this for five minutes and does not count
  the scope again in that time.
- If the count fails, the search uses the vector index.

The cap is the admin setting `memoryDenseExactMaxRows`, or the variable
`MEMORY_DENSE_EXACT_MAX_ROWS`. The default is 8000 and the range is 0 to 100000. With 0, no count
runs and each search uses the vector index. The count only picks the plan. Both plans keep every
filter of the search. The count skips some rows with no project, so an exact scan can read more rows
than the cap.

The same choice serves the dense search of a recall and the nearest facts of the duplicate check.
The fact search reads the latest semantic and procedural rows. Above the cap, it uses the smaller
index `ix_session_memory_facts_hnsw_half`, which holds only these rows. The chunk search does not use
the cap. The [known facts of a digest](../memory/README.md#known-facts-in-a-prompt) do not use it
either. That lookup compares each fact of one session with the query.

### Optional settings for the blocks

Nine settings change what the recall block and the live-sessions block show. Each one has an admin
key and an environment variable. A value that the admin settings hold wins over the environment. A
master admin sets an admin key with `PUT /v1/admin/settings` and a body of the form
`{"updates": {...}}`. With every default, the output of both blocks stays the same.

The recall block is the text that reaches the model. The recall hook adds it to the prompt, and the
MCP tool `memory_recall` returns it in `formatted`.

| Admin key | Environment variable | Default | Effect of a change |
|---|---|---|---|
| `memoryRecallRawTurnsEnabled` | `MEMORY_RECALL_RAW_TURNS_ENABLED` | `false` | Keeps captured turns in the block for a user with a full summarizer setup |
| `memoryRenderDirectiveRulesEnabled` | `MEMORY_RENDER_DIRECTIVE_RULES_ENABLED` | `false` | Moves typed rules to a first section and adds one sentence to the header |
| `memoryRenderCurrencyEnabled` | `MEMORY_RENDER_CURRENCY_ENABLED` | `false` | Marks the newest line of each section that has two or more rows with `(most recent)` |
| `memoryInjectionMaxRows` | `MEMORY_INJECTION_MAX_ROWS` | 0, which means no cap | Caps the rows of the block, at most 200 |

- **Raw turns.** By default, the recall route of a gateway drops captured turns for a user with a
  full summarizer setup. That setup is a stored candidate for each of the tasks digest, facts,
  adjudicator and synthesis, or a saved instance fallback that the user can use. `memory_recall` and
  the recall hook do not drop captured turns, so this setting does not change them.
- **Typed rules.** These are the rows of the types `constraint`, `convention`, `security` and
  `workflow`. The new header sentence says that recalled facts win over assumptions. The header gets
  it even when no row moves.
- **The first section.** Its label tells the model to follow its rows. An agent report never moves
  there. With project sharing on, a typed row of a teammate can move there. It then has the weight
  of a rule. Turn this setting on only when you trust each member of the pool. Recall pools
  only people of one organization.
- **The marker.** The recall sets it before the typed rules move. With both settings on, a marked
  rule keeps its marker in the first section, so that section can hold more than one.
- **The row cap.** A row that a time window or a session vote added passes and does not count. The
  cap keeps the first rows of the packer order. With the gate on and `MEMORY_PACKER_MODE=density`,
  that is the density order. With the gate off and no `max_chars`, the `items` of `memory_recall`
  can list more rows than the block shows.
- The label of the first section, the header sentence and the marker are outside the character
  budget.
- The typed-rules setting, the marker setting and the row cap do not change the lines of a
  `memory_search` hop. When the first section is the last section of a block, the added lines of a
  hop get the label of recalled conversations.

**Agent reports.** An agent report is the text that memory keeps about a finished subagent run.

| Admin key | Environment variable | Default | Effect of a change |
|---|---|---|---|
| `memoryAgentReportedRecallEnabled` | `MEMORY_AGENT_REPORTED_RECALL_ENABLED` | `false` | Lets reports of the user's own subagents take part in recall |
| `memoryAgentReportedRecallWeight` | `MEMORY_AGENT_REPORTED_RECALL_WEIGHT` | 1.0 | Multiplies the score of a report, from 0 to 1 |
| `memoryAgentReportedMinScore` | `MEMORY_AGENT_REPORTED_MIN_SCORE` | 0.0 | Keeps out a report below this relevance, from 0 to 1 |

- With the first setting on, reports take part in the recall block, in `memory_search` hops and in
  `memory_recall`. The block shows them in their own last section.
- A `memory_recall` call whose `tiers` do not name `agent_reported` returns no report. The tool does
  not offer that tier. A client that sends it anyway can get reports, under the same rules.
- A report needs the agent-memory consent of the user, and reports from before the consent start
  stay out. In local mode, with authentication off, the setting alone decides.
- Before each replay of a [saved block](../memory/README.md#saved-recall-blocks-and-erases) that
  holds a report, recall checks the consent and the setting. It does not send the block while one of
  them is off, or when the consent has a new start.
- A normal request that fails this check drops all saved blocks of its session, and the next prompt
  runs the recall again. A side request sends nothing from such blocks and changes nothing.
- The consent or the setting can go off and on again with no normal request in between. If the consent
  keeps the same start, the block is then sent again. A new recall can give the same report.
- The consent comes from the database on each request. The setting comes from a settings cache in
  each process, and that cache has no expiry time. On PostgreSQL, a memory service reloads it on a
  notice from the process that stores the setting. A process sends that notice when it is a memory
  service, or when its `MEMTRUNK_PROCESS_ROLE` is not `all`. Without a notice, as on SQLite or after
  a lost notice, a process keeps the old value until it loads its settings again, at the latest at a
  restart.
- A teammate's report never shows. The admin recall route `GET /v1/admin/recall` never returns
  reports.
- Each hop reads the setting and the consent again. A host that calls `run_hop` itself must pass
  `agent_reports` from the loop context and a `sources` object, or the hop shows no report. While
  the first setting is on, `append_hop_entry` refuses a save without `sources`.
- The relevance of a report is the sigmoid of its rerank score, else its dense score. A report with
  neither stays out, also at a minimum of 0. With the reranker off, this is true for a report that
  only the lexical or the concept search found. With no embedding model too, no report passes.
- A weight of 0 ranks a report last and does not remove it. A later limit can still cut it.
- The setting `memoryAgentReportedEnabled` is different. It controls the ingest of reports only.

**Live-sessions block.** This block lists the other active sessions of the same user. It is off by
default, and the admin key `memoryLiveSessionsEnabled` turns it on. A gateway host asks the memory
service for it. The hooks do not build it.

| Admin key | Environment variable | Default | Effect of a change |
|---|---|---|---|
| `memoryLiveSessionsSameProject` | `MEMORY_LIVE_SESSIONS_SAME_PROJECT` | `false` | Lists only activity in the project of the request |
| `memoryLiveSessionsShortPath` | `MEMORY_LIVE_SESSIONS_SHORT_PATH` | `false` | Shows only the last part of the workspace path |

- With the same-project setting on, linked path and git keys count as one project. A session
  whose workspace names a project stays out when none of those keys belongs to the request project.
  This is true also for a directory without a link.
- A session also stays out when one key of its workspace is a git key or a linked directory of
  another project.
- When another key belongs to the request project, a directory without a link is no evidence of
  another project. So an unlinked second clone with the same repository identity stays in, and its
  path and branch show.
- With the same-project setting on, a request with no project lists only activity with no project.

### Limits of the work of one recall

Six opt-in settings limit what recall can cost, for example on a small server. Each one has an
admin key and an environment variable. A value that the admin settings hold wins over the
environment. No default sets a limit, so a recall works as before until you change one.

| Admin key | Environment variable | Default | Effect of a change |
|---|---|---|---|
| `memoryRecallMaxMs` | `MEMORY_RECALL_MAX_MS` | 0, which means no limit | Stops a recall at this time in milliseconds, at most 60000 |
| `memoryRecallStopOnDisconnect` | `MEMORY_RECALL_STOP_ON_DISCONNECT` | `false` | Cancels a recall or a hop when the client closes the connection |
| `memoryRecallMaxConcurrent` | `MEMORY_RECALL_MAX_CONCURRENT` | 0, which means no limit | Lets this many recalls search at the same time in one process, at most 1000 |
| `memoryRecallMaxWaitMs` | `MEMORY_RECALL_MAX_WAIT_MS` | 0, which means no limit | Ends a recall that waited this long for a place, at most 60000 |
| `memoryLexicalMaxTerms` | `MEMORY_LEXICAL_MAX_TERMS` | 0, which means no cap | Searches for the first words of the query only, at most 200 |
| `memoryLexicalMaxRows` | `MEMORY_LEXICAL_MAX_ROWS` | 0, which means no cap | Ranks the newest matching rows only, at most 100000 |

**The maximum time.**

- It bounds the recall block, a `memory_search` hop, `memory_recall`, the admin recall and a direct
  `recall()` call of a host application.
- A shorter deadline of the caller still wins.
- A recall that reaches the limit returns nothing. The block and the hop are empty,
  `memory_recall` returns no items and the admin recall returns no rows. The request goes on.
- The reply of `POST /v1/recall` sets `shed`. The log has the warning `[memory] recall shed`, and
  the timing line has `deadline=1`.
- The stopped recall writes no injection event and no recall count.
- The limit does not end model work that already runs on a recall thread.
- It does not limit how many recalls run at the same time. On an overloaded server, all recalls can
  reach the limit, and then none returns a result. Set it above the normal time of a recall under
  load, or limit the recalls that run at the same time.

**Recalls at the same time.**

- `memoryRecallMaxConcurrent` is the number of places. A recall holds a place only while it
  searches. The other recalls wait for a place.
- The number counts for one process. Two worker processes allow twice the number.
- A saved block that is sent again needs no place.
- A free place goes to the waiting person who has the fewest running recalls. Between equal persons,
  the one who waited longest goes first. The wait of a person starts again when one of their recalls
  ends. So a long queue of one person does not hold back the others. For the admin recall, the
  person is the one who asks.
- One person can still use all places while nobody else waits. A running recall is never stopped for
  another person.
- A waiting recall holds no database connection of its own. A host application that calls `recall()`
  inside its own database session still holds that session.
- The wait counts against `memoryRecallMaxMs` and against the deadline of the caller.
- `memoryRecallMaxWaitMs` also bounds the wait. A recall that gets no place in that time ends like a
  recall that reaches the maximum time. The reply of `POST /v1/recall` sets `shed`. It writes no
  block, no injection event and no recall count. The next request searches again.
- The log then has the warning `[memory] recall shed: got no place in`, with the time in
  milliseconds. The timing line has `busy=1`, and `place_wait_ms` shows the wait.
- With no wait limit, no maximum time and no deadline, a recall waits until a place is free.
- Set both settings together. In a load test with 50 recalls at once, 2 CPUs for the database and the
  service, and a maximum time of 6 seconds, almost no recall returned a result without a limit. Two
  places and a wait of 2 seconds gave the most results. Six places gave none. So start with one place
  for each CPU, and change the number with your own load.
- A larger number of places acts at the next start or end of a recall. A smaller number stops no
  running recall. A recall that started while the limit was 0 does not count.

**Stop on disconnect.**

- It acts on `POST /v1/recall` and `POST /v1/hop` of the memory service. `POST /mcp` does not
  change, because its tools can write.
- A recall that the service cancels writes no new recalled block, no injection event and no recall
  count. The request counts with status 499.
- A subagent can copy the saved blocks of its parent before the recall runs. A cancel or the
  maximum time keeps that copy.
- When the recall is already done as the client closes, its writes stay.
- With the setting off, a recall also finishes after its client left. It stays in the saved blocks,
  and the next request of that session replays it. With the setting on, the service cancels it. So a
  client that gives up early and then retries runs the recall again.

**The lexical caps** act on PostgreSQL only.

- PostgreSQL joins the plain words of a query with AND. So a long query often matches nothing, but
  the search still reads the index entries of each word.
- `memoryLexicalMaxTerms` keeps the first distinct words that are not English stop words. A query
  with no such word goes through unchanged. Fewer plain words can only widen the match.
- With the term cap on, the words are joined with AND. Quotes, `or` and a minus sign lose their
  meaning, and the search leaves out an excluded word or phrase.
- `memoryLexicalMaxRows` ranks the matching rows that the database stored last. The filters for
  owner, project, tier, role, age and hidden rows run before the cap.
- With the row cap on, an older row that ranks higher can drop out. A cap below the number of
  results that the search asks for gives way to that number.

### Writes of the access fields

Each recall that shows memories records the access of each shown row. It adds 1 to `accessCount`
and writes `lastAccessedAt`. Decay and retention read `lastAccessedAt`. A derived memory that was
used inside `memoryDecayAccessGraceDays` (14 days by default) does not decay. The retention sweep
keeps a turn that was used inside `memoryRetentionDays`. With consolidation on, a turn expires only
after a digest covers it, or when it waits behind a closed Deep memory switch. See
[The digest queue](../memory/README.md#the-digest-queue).

The setting `memoryAccessWriteDaily` (env `MEMORY_ACCESS_WRITE_DAILY`) is `false` by default. With
`true`, a row is written at most once for each UTC day. The gain is fewer writes. The table has many
indexes, and one update of a row can write to all of them.

With the setting on:

- `accessCount` counts the days with an access, not the recalls. The archive, the export and the
  candidate features of an injection event show this number.
- `lastAccessedAt` holds the time of the write, which is the first one of the day.
- The grace cutoffs of decay and retention move back to the start of their UTC day. Each row that
  exact stamps keep also stays. A row can stay up to one day longer.
- Each process remembers the rows that have the stamp of the day. A recall that shows only such
  rows opens no database connection for the write.
- A row that another transaction holds is not waited for. The next recall that shows the row tries
  again.

The setting has no effect while `memoryAccessWeight` is above 0 or a candidate scorer is active. The
ranking then needs the exact values, so each recall writes. The `settingStatus` field of
`GET /v1/admin/settings` shows the reason.

Use the same value in each process that shares the database. A process with the setting off compares
daily stamps with the exact cutoff. A daily stamp can lag the last access by less than one day. So
decay or the sweep can treat such a row as unused up to one day too early.

The same applies after you turn the setting off, raise the access weight or start to use a candidate
scorer. The rows keep their daily stamps until a later recall shows them. The effect can last for one
grace window: `memoryRetentionDays` for the sweep, and `memoryDecayAccessGraceDays` for decay.
`accessCount` keeps the lower counts of the daily mode.

## Where the data lives

The hooks use the database `~/.memtrunk/memtrunk.db`. The model cache is `~/.memtrunk/models`.
`MEMORY_LOCAL_EMBEDDER_CACHE_DIR` moves the cache and must be an absolute path.
When an older version wrote memory to `./data`, the new install does not read it.
See [Upgrade notes](upgrading.md#upgrade-notes).

## Secrets in stored memories

The scrub covers the text that a model reply gives. Such text passes the scrub before it is
embedded, compared, shown in a prompt or stored. This applies to digests, roll-ups, facts,
decisions, procedures, agent reports, and the graph names and concepts of these rows. The text of
such a row passes it again when it goes into a prompt. Direct ingest uses the same scrub for the
text that you send. Captured turns do not pass it, and neither do the graph names and concepts that
come from them. The scrub replaces each secret with `***redacted***`.

The scrub finds these forms:

- Keys that start with a known prefix such as `sk-` or `Bearer`, and tokens of common code hosts
  and chat tools such as `ghp_` tokens. A `ghs_` token is hidden with every part behind its dots.
  A `glpat-` token takes each part that holds a digit, and another token each part of 16 characters
  or more. Such a token stops at the first part that does not count, so later long parts stay too.
  A JWT or a dotted hex key behind a token is hidden by its own rule. When one starts inside the
  token, the token takes all of it.
- JWTs, AWS access key ids, dotted hex keys, and PEM and PGP private key blocks.
- The password in a URL, also over 256 characters, `X-API-Key` values, `Authorization: Basic` values
  and token segments of a proxy URL.
- The value of a secret key name such as `PASSWORD`, `TOKEN`, `API_KEY` or `CLIENT_SECRET`, after
  `=` or `:` or in quotes.

A token or a key can stand at the start of a longer value. When a masked token or key starts the
value of a secret key name, an `X-API-Key` header or an `Authorization` header, the scrub hides the
rest of that value too, up to white space or the end of the value. For example,
`token=<token>,latency_ms=12,route=/v1/messages` becomes `token=***redacted***`.

- A quote, the next key name or a written line break or tab also ends the value. A written break
  does not end it when the text behind the break looks like a secret.
- In an unquoted value of a lower-case or mixed-case key, a bracket ends it too. An `X-API-Key`
  header is an exception.
- Punctuation at the end stays.
- The rest also stays when it holds only further `name=value` pairs, as `&page=2&limit=100`. Each
  name holds letters, `_` and `-` only, and each value is under 8 characters with no `.`.

A value looks random when it holds an upper-case letter, a lower-case letter and a digit, or a
letter, a digit and a symbol other than `_ - . / : ,`.

- After `=` or in quotes, a value of 8 or more characters that looks random is hidden.
- After `:` without quotes, a value of 8 to 15 characters is hidden when it looks random and holds
  at least 2 digits. A name such as `Base64Url` stays.
- Some longer values are hidden by other rules too.

The scrub works on patterns, so it cannot find every secret. These forms stay visible:

- A value under 8 characters, and a value of letters only.
- After `=` or in quotes, a value that does not look random. From 16 characters the longer gate of
  its key, or a run of 20 letters and digits with 4 digits, can still hide it.
- After `:` without quotes, a value of 8 to 15 characters that does not look random, has fewer than
  2 digits or is a name such as `Base64Url`.
- After `:` without quotes, a value of 16 or more characters that fails the longer gate of its key
  and is no run of 20 letters and digits with 4 digits.
- An unquoted value that a bracket cuts, such as a call, unless its first part passes the gate of
  16 characters.
- A file path: a value that starts with `~/`, `./`, `../` or a common root directory such as
  `/home/` or `/etc/`, and holds path characters only.
- A placeholder such as `$NAME`, `${NAME}`, `%NAME%` or `<name>`, when it is quoted or under 16
  characters.
- A quoted value with whitespace or a quote of its own kind, over 4096 characters, or inside quotes
  that are escaped twice. For explicit `password` assignments, the scrub also checks single or double
  quotes with a space just inside the opening quote. It checks triple quotes with or without a
  leading space. If an ordinary value passes the secret check, the scrub hides it along with any
  leading spaces. A closing quote ends the value only when the rest of the line is empty or holds
  complete fields. A wrapper quote that the line opened before the key can close among them. A URL
  with such a boundary keeps its leading spaces and hides only the URL password, even beyond 4096
  characters. If the boundaries are unclear, the mask runs to the end of the line, or of the text for
  triple quotes. A password that is written like a closed value and further fields reads as separate
  fields.
  In stored text the earlier URL rules run first, so they can also hide a port and the next fields up
  to an `@`.
- A camelCase key name (`clientSecret=...`), a key name that the list does not hold (`PWD`,
  `passphrase`), and the `:=` and `=>` separators.
- Quotes written as XML entities, as a model reply can hold them
  (`&quot;password&quot;: &quot;...&quot;`).
- A `KEY=value` that follows an AWS key id with no separator between them.
- Credentials passed as `curl -u user:pass`.
- The part of a PEM private key body beyond 4096 characters, and of a PGP block beyond 16384.
- A PGP header with no footer and no line break behind it. A block with no footer also ends at a
  double quote.
- A token behind `Bearer\u00a0`, `Bearer\x0b` or `Bearer\u0020`.
- A secret that the text states without a key name, when it has no known shape.
- Text that `,`, `;`, `&` or a backslash joins to a token or a key block with no key or header name
  before it. An example is the text behind the `;` in `Bearer <token>;more`.
- A part under 16 characters behind a dot of a token with no key or header name before it, and
  all parts behind it. A `ghs_` token takes every part, and a `glpat-` token stops at a part
  without a digit.
- Text before a token in a value, when only the token holds the digit that the value needs, as in
  `token=<letters>=<token>`.
- A URL password with a double quote behind its first 256 characters. The URL rule does not read
  such a password.
- A URL password over 256 characters that starts as a port does, with `,` or `;` behind it.
- The start of a URL password over 256 characters that holds a key name with its value.
- A JWT or a dotted hex key that is joined to a further one with no space. A part of a later one
  can stay.
- The payload and the signature of a JWT behind `Authorization: Basic`.
- The user name in a URL, when it has 128 characters at most and the password 256 at most. This
  holds also for a JWT there. A token with a known prefix is hidden.
- A quoted value with no closing quote, when a further quoted key follows with no space. The value
  of that key stays, as `<b>` in `password="<a>token="<b>"`.
- The text behind a written line break or tab in an unquoted value, when it does not look like a
  secret. A written line break is `\n` as two characters, as JSON text holds it.
- A secret behind an octal escape such as `\012`, behind a byte that is percent-encoded two times,
  or behind a terminal code that ends in another letter than `m` or `K`.

The scrub can also hide normal text:

- The value in `next_token=page2&limit=100`.
- The text that joins a masked value with no space, as `,status=accepted` in
  `token=<token>,status=accepted`.
- A file extension or a host name right behind a `ghs_` token, as `.txt`. Behind a `glpat-`
  token, one that holds a digit, as `.mp3`. Behind another token, a part of 16 characters or more.
- The text that follows a token with a key name, up to the next space or quote, as in
  `Bearer token=<value>,alice,200`.
- The text behind the header of a private key block that has no footer. For PEM this is up to 4096
  characters, and an encoded JSON text can become invalid. For PGP this is up to 16384 characters,
  and only when the header ends its line.
- In a URL with no `/` behind the host, all text from the port up to an `@`, when more than 256
  characters without a space, `/` or double quote stand between them. An example is
  `http://localhost:3000?q=...&email=a@b.example`. A list with `,` or `;` behind the port stays.

A captured turn is not a derived memory. Direct ingest scrubs the turns that you send to it. The
capture seam of a host application does not scrub a turn. It stores the text as the host passes it,
so the host must redact it. The memory row of such a turn, its embedding, its concepts and its graph names use that text.
The digest model and the agent report model also read it. The scrub does not change rows that are
already stored, so recall can still show a secret that an old row holds.

## Check the state

`memtrunk status` prints which recall is live and why. A bare `memtrunk status` reads
`~/.memtrunk`. Set `MEMTRUNK_CONFIG_DIR` or pass `--data-dir DIR` to read another directory. Add
`--json` for the whole result. The command loads no model, downloads nothing and sends no request.

With no database, it prints `no database at <path>` and a line that names `--data-dir`. Then it
exits with status 1. This sample comes from a run after one `hook capture-turn` with
`MEMORY_EMBEDDING_PROVIDER=none`. The sample shortens the path.

```text
dataDir: ~/.memtrunk
embeddingProvider: none
embeddingModel: none
denseLive: false
modelCached: false
consolidationEnabled: false
summarizerProtocol: none
summarizerHost: none
consolidationResumesAt: none
embeddedCount: 0
unembeddedCount: 1
rerankerProvider: none
llmEndpointConfigured: false
tiers: working 1
warning: Consolidation is off: no LLM summarizer is configured, so memory keeps raw turns ...
warning: Recall is lexical only: the embedding provider is none. ...
```

- `modelCached` is `true` when every model file exists. It does not check the bytes.
- `denseLive` is `true` for the in-process model only when the cache is present and verified.
  `memtrunk model fetch` checks the cache and stamps it. A cache that you copied in has no stamp.
- `denseLive` does not prove that dense recall works for a remote embedder.
- `consolidationEnabled`, `summarizerProtocol` and `summarizerHost` show if the engine writes
  digests and where it sends the turns. The host is a name only. When the spend cap pauses
  consolidation, `consolidationResumesAt` gives the time.
- `embeddedCount` and `unembeddedCount` count your rows with and without a vector.

## What leaves your machine

- The engine sends the text of your turns to a summarizer host only when `MEMORY_SUMMARIZER_API_KEY`
  is set. Unset the variable to stop it. `memtrunk status` shows the host name.
- The local engine writes digests only for a project directory. It never does so for the file
  system root, for the home directory or for a parent of the home directory. Broad directories
  such as `/tmp` or a mount root get no digests either. A rule for one directory covers every
  project below it, so start the client in the directory of one project.
- A hook uses the working directory of its own event. `memtrunk mcp` uses its own working
  directory and a captured project that lies inside it. A recall never turns digests on.
- A client that starts in the home directory gets no digests and keeps raw turns.
  `memtrunk status` says so in one line.
- By default, nothing else leaves your machine after the install. Capture, recall and search run
  in your process.
- The embedding library ONNX Runtime has its own usage telemetry. MemTrunk sets
  `ORT_DISABLE_TELEMETRY=1` before the library loads. If you set `ORT_DISABLE_TELEMETRY` to a value,
  your value stays.
- The install, `memtrunk model fetch` and the first `memtrunk mcp` recall download the model from
  huggingface.co. Set `HF_ENDPOINT` to use a mirror. Set `HF_HUB_OFFLINE=1` to stop the download.
- Set `MEMORY_SUMMARIZER_API_KEY` in the environment of your client. Then the engine sends the
  text of the turns of each consolidated session to the host that you name. It sends nothing
  else there. Only sessions of a project directory count.
- With the `anthropic` protocol and no base URL, the engine posts to `https://api.anthropic.com`.
  For an OpenAI-compatible host, set `MEMORY_SUMMARIZER_PROTOCOL=openai`,
  `MEMORY_SUMMARIZER_API_KEY`, `MEMORY_SUMMARIZER_BASE_URL` and `MEMORY_SUMMARIZER_MODEL`.
- With no key, memory keeps the raw turns and writes no digest, not even an extractive one. Recall
  of raw turns works as before.
- With a key, the local engine pauses consolidation past an estimated 1 USD of spend for each user
  and UTC day. It resumes on the next UTC day, and `memtrunk status` says so. No setting of the local
  engine raises this cap.
- `hooks install` never writes a key into a client file.
- In remote mode (`hooks install --url`), the hooks and the MCP server send your turns to the URL
  that you give. They read the key from the variable `MEMTRUNK_MEMORY_KEY` and send it as an
  `Authorization: Bearer` header. See
  [Use memory from a hosted service](integrations.md#use-memory-from-a-hosted-service).

## What the hooks cost

The numbers come from an Apple M3 Pro laptop on a shared host. Other work ran on it, with a load
average of 5.7 to 10.7. Read the minimum as the best estimate for a quiet laptop. The model was in
the cache.

Each hook run is a whole process, from start to exit. The 15 runs apply to the hook rows. The two
`memtrunk mcp` rows time one call in a live server.

| Command | Minimum | Median | Maximum |
|---------|---------|--------|---------|
| `hook recall`, with the model | 1.37 s | 1.47 s | 7.87 s |
| `hook recall`, provider `none` | 0.62 s | 0.68 s | 0.78 s |
| `hook capture-turn`, with the model | 1.81 s | 2.02 s | 2.32 s |
| `hook consolidate` | 0.61 s | 0.74 s | 1.11 s |
| `memtrunk mcp`, first `memory_recall` (loads the model) | 0.67 s | 0.71 s | 0.86 s |
| `memtrunk mcp`, tenth `memory_recall` | 0.010 s | 0.011 s | 0.016 s |

- A second series had 10 runs at a load average of 5.9 to 7.9. `hook recall` took 1.54 s at the
  minimum, 1.85 s at the median and 2.35 s at the maximum. `hook capture-turn` took 1.95, 2.19
  and 2.74 s.
- The 7.87 s run was a first run. In a new uv environment the first `memtrunk` command compiles
  the Python files that it imports. Install with `uv tool install --compile-bytecode` to move that
  cost to the install. Without it, the first hook that loads the model is slower. It took 8.25 to
  9.77 s without bytecode and 4.52 to 6.58 s with it (load average 15 to 16).
- One `hook recall` at the median spends its time like this: package imports 0.42 s, `import
  fastembed` 0.19 s, model load 0.53 s, query embedding 0.004 s, search 0.018 s and process exit
  0.19 s.
- The `hook consolidate` time is for a run with no summarizer key. With a key and no session
  due, the hook ends fast and loads no model. With a key and a session due (idle, or a full digest
  window), the hook loads the model and calls the LLM. It stops itself after 30 seconds, and a
  stop in the middle of a call can still bill that call.
- **With the warm service** (a later run of 50 hook runs for each cell on the same laptop, load average
  5.5 to 6.3, 400 stored turns). Each time is one whole process, from start to exit.

  | Command | Median | 95th percentile |
  |---------|--------|-----------------|
  | `hook recall`, service running | 61 ms | 135 ms |
  | `hook capture-turn`, service running | 34 ms | 60 ms |
  | `hook consolidate`, service running | 32 ms | 40 ms |
  | `hook recall`, first call after idle (starts the service) | 1.91 s | 2.39 s |
  | `hook capture-turn`, first call after idle (starts the service) | 2.36 s | 3.16 s |
  | `hook recall`, service off (`MEMORY_LOCAL_SERVICE_IDLE_MINUTES=0`) | 1.86 s | 2.16 s |

  The service holds 547 to 584 MB right after it loads and after 100 requests. A hook that it
  answers peaks near 18 MB. The service exited 6.4 to 6.6 s after its last request with a 6-second idle time.
- A hook that loads the model peaks near 860 MB of memory. Two hooks at the same time need about
  1.7 GiB. A hook with provider `none` peaks near 115 MB.
- The tree has no timing of the relevance gate. Its load time and its NumPy import time are not
  measured. See [The relevance gate](relevance-gate.md#the-relevance-gate).

## The lexical fallback

A hook gives the model 2 seconds (`recall`) or 4 seconds (`capture-turn`) to load. When the model is
not in the cache, the hook runs lexical search and prints one line on stderr. When the model is
late, the hook runs lexical search for that call and prints nothing. A later
`capture-turn` hook gives a vector to turns that have none, within a short time limit. So a turn is
always recallable, and dense recall returns when the model is ready.

The proof is a small test on a fresh install. `hook capture-turn` stored a turn. Then `hook recall`
got a prompt that shares no word with that turn, and it returned the turn. The same prompt with
`MEMORY_EMBEDDING_PROVIDER=none` returned nothing. Lexical recall needs no model, but it matches
words only.


## Why no reranker

A reranker re-scores the top candidates of a search with a cross-encoder. MemTrunk ships with no
reranker on the local engine, and the memory package default is `none`. Two measurements explain
why.

**The reranker costs latency.** On PostgreSQL with pgvector, `scale_bench` measured the p50 of
`memory_recall` with the reranker off and on. Each size is its own run.

| Memories | Reranker off | Reranker on | Added by the reranker |
|----------|--------------|-------------|-----------------------|
| 1,000 | 128.04 ms | 334.72 ms | 206.68 ms |
| 5,000 | 111.18 ms | 375.43 ms | 264.25 ms |
| 20,000 | 94.99 ms | 281.02 ms | 186.03 ms |

The last column is the difference of the two measured columns. The reranker in these runs is a
cross-encoder that the embedder service serves. An earlier measurement put its cost at about 606 ms
of CPU for each query. The 606 ms is CPU time and the table shows wall time.

**The reranker showed no significant gain.** In a QA evaluation that is not in this repository, the
reranker raised accuracy from 80.84% to 82.01%. That is +1.17 percentage points, with p = 0.1326.
The test did not show a significant gain. You cannot reproduce that result here. See
[Benchmarks](benchmarks.md#benchmarks).

**What is not measured yet.** The public runner `qa_bench` runs with the reranker off. A
reproducible QA comparison of reranker on against reranker off is not measured yet. All QA rows
below ran with the reranker off.
