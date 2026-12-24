# Troubleshooting

This page lists symptoms, their causes and the fix. It is for a user whose install, hook or recall does not work as expected. Run `memtrunk status` first. It prints which
recall is live and why. It loads no model, downloads nothing and sends no request. See
[Check the state](how-it-works.md#check-the-state).

## Contents

- [The command is not found](#the-command-is-not-found)
- [The status command prints "no database at"](#the-status-command-prints-no-database-at)
- [Recall matches words only](#recall-matches-words-only)
- [Memory from an older install is missing](#memory-from-an-older-install-is-missing)
- [Memory has no digests](#memory-has-no-digests)
- [Consolidation stops for the day](#consolidation-stops-for-the-day)
- [Recall adds nothing to the prompt](#recall-adds-nothing-to-the-prompt)
- [Recall is slow](#recall-is-slow)
- [Claude Code does not show the MCP server](#claude-code-does-not-show-the-mcp-server)
- [A hook prints one line on stderr](#a-hook-prints-one-line-on-stderr)
- [A hook prints "skipped" and recall adds nothing](#a-hook-prints-skipped-and-recall-adds-nothing)
- [A remote hook or MCP server finds no key](#a-remote-hook-or-mcp-server-finds-no-key)
- [A remote hook gets status 401](#a-remote-hook-gets-status-401)
- [Codex CLI keeps its own notify entry](#codex-cli-keeps-its-own-notify-entry)
- [A request to the MCP server over HTTP gets status 401](#a-request-to-the-mcp-server-over-http-gets-status-401)
- [A background process holds memory](#a-background-process-holds-memory)
- [`memtrunk db upgrade` does not find my database](#memtrunk-db-upgrade-does-not-find-my-database)
- [Nothing here helps](#nothing-here-helps)

## The command is not found

**Symptom.** `memtrunk --help` is not found.

**Cause.** `uv tool install` puts the command in the uv tool directory, and that directory is not on
your `PATH`.

**Fix.** Run `uv tool update-shell`. The install writes the command `memtrunk` into your client
files, so keep it on your `PATH`. To use another executable, pass `--command EXECUTABLE` to
`hooks install`. See [More install options](getting-started.md#more-install-options).

## The status command prints "no database at"

**Symptom.** `memtrunk status` prints `no database at <path>` and exits with status 1.

**Cause.** The client has not captured a turn yet, or the command reads another data directory than the
hooks. A bare `memtrunk status` reads `~/.memtrunk`. A remote install (`hooks install --url`) has no
local database, so `status` has nothing to show for it.

**Fix.** Work in your client until it captures a turn. When the hooks use another directory, pass
`--data-dir DIR` or set `MEMTRUNK_CONFIG_DIR`. See [Check the state](how-it-works.md#check-the-state).

## Recall matches words only

**Symptom.** Recall finds a turn only when your prompt shares a word with it. `memtrunk status`
prints `denseLive: false`. It also prints a warning that starts with `Recall is lexical only`.

**Cause.** The embedding model is not in the cache, or the embedding provider is `none`.

**Fix.** Run `memtrunk model fetch` to download the model and check the cache. `HF_HUB_OFFLINE=1`
stops every download, and `HF_ENDPOINT` points to a mirror. A cache that you copied in has no
stamp, so `denseLive` can stay `false` until `memtrunk model fetch` checks it. See [The lexical fallback](how-it-works.md#the-lexical-fallback).

## Memory from an older install is missing

**Symptom.** After a new install, recall returns nothing that older sessions stored.

**Cause.** Hooks now write to `~/.memtrunk`. Older hooks wrote to `./data`, and a new install does
not read it.

**Fix.** Run `hooks install --data-dir <project>/data` to keep using the old directory. Or copy
`memtrunk.db` into `~/.memtrunk` when no `memtrunk.db` exists there yet. Stop every memtrunk process
first, and copy `memtrunk.db-wal` and `memtrunk.db-shm` with it. See [Upgrade notes](upgrading.md).

## Memory has no digests

**Symptom.** `memtrunk status` prints `consolidationEnabled: false` and a warning that starts with
`Consolidation is off`.

**Cause.** You set no LLM summarizer. Without `MEMORY_SUMMARIZER_API_KEY`, memory keeps raw
turns and writes no digest. The local engine also writes digests only for a project directory. A
client that starts in the home directory gets no digests.

**Fix.** Set `MEMORY_SUMMARIZER_API_KEY` in the environment of your client, and start the client in
the directory of one project. Read [What leaves your machine](how-it-works.md#what-leaves-your-machine)
first, because the engine then sends the text of your turns to the summarizer host.

## Consolidation stops for the day

**Symptom.** `memtrunk status` shows a time in `consolidationResumesAt`.

**Cause.** With a summarizer key, the local engine pauses consolidation past an estimated 1 USD of
spend for each user and UTC day. No setting of the local engine raises this cap.

**Fix.** Wait for the next UTC day. Consolidation resumes then.

## Recall adds nothing to the prompt

**Symptom.** The recall hook returns no memories for a prompt.

**Cause.** The relevance gate kept no row. The count of kept rows changes from prompt to prompt and
can be zero.

**Fix.** Read the gate line of `memtrunk status`. To run recall without the gate, set
`MEMORY_LOCAL_SELECTION=off`. See [Turn the gate on or off](relevance-gate.md#turn-the-gate-on-or-off).

## Recall is slow

**Symptom.** A recall takes long, or a prompt gets no memory because its recall reached the deadline.

**Cause.** The time can go to the search, the reranker, a database connection or a busy recall thread.
It can also go to the wait for a free recall place.

**Fix.** Find the timing line of the recall in the service log. It starts with
`[memory] recall timing`. This example has invented numbers:

```text
[memory] recall timing block request_ms=184.20 scope_ms=3.10 total_ms=171.40 gather_wall_ms=96.30 lexical_ms=21.50 query_embed_ms=38.00 dense_parent_ms=44.10 dense_chunk_ms=12.70 concept_ms=8.20 fusion_ms=0.30 fetch_memories_ms=6.90 rerank_ms=52.60 reselect_embeddings_ms=0.00 finalize_ms=0.80 session_vote_ms=4.10 temporal_boost_ms=0.00 gate_score_ms=0.00 render_ms=0.00 select_ms=5.20 pool_wait_ms=2.40 executor_wait_ms=1.10 place_wait_ms=0.00 recalls=1 pool_checkouts=11 rows=8 dense_skip=0 rerank_fail=0 fail=0 deadline=0 cancel=0 busy=0
```

The word after `timing` names the entry point:

| Label | Entry point |
| --- | --- |
| `block` | The recall block of a prompt |
| `hop` | A `memory_search` hop |
| `mcp` | The tool `memory_recall` |
| `admin` | The recall of the admin API |
| `recall` | A direct call of `recall()` by a host application |

Every line has every field. A field that does not apply is 0. Times are in milliseconds.

| Fields | Meaning |
| --- | --- |
| `request_ms` | The whole request at the entry point |
| `scope_ms`, `select_ms` | Scope resolution, then selection and rendering of the block. Only `block` sets them |
| `total_ms` | The time in `recall()` |
| `gather_wall_ms` | The search, which runs its parts at the same time |
| `lexical_ms`, `query_embed_ms`, `dense_parent_ms`, `dense_chunk_ms` | The parts inside the search |
| `concept_ms` to `temporal_boost_ms` | The steps after the search |
| `gate_score_ms`, `render_ms` | The relevance gate and the rendering. Only `mcp` sets them |
| `pool_wait_ms`, `pool_checkouts` | The time to get database connections from the pool, and their number |
| `executor_wait_ms` | The time that embedding and rerank calls waited for a recall thread |
| `place_wait_ms` | The time that `recall()` waited for a place. `total_ms` does not hold it |
| `recalls`, `rows` | The number of `recall()` runs and of the rows that they returned |
| `dense_skip`, `rerank_fail` | 1 when recall ran without dense search, or without the reranker |
| `fail`, `deadline`, `cancel` | 1 when the request failed, reached its deadline or was cancelled |
| `busy` | 1 when a recall got no place within `memoryRecallMaxWaitMs` |

With two or more `recall()` runs, each stage holds their sum.

The two waits happen inside other stages, so do not add them to a sum. Parts that run at the same
time each count their own wait, so a wait can be longer than `request_ms`.

- If `pool_wait_ms` is high, raise `MEMORY_DB_POOL_SIZE` or `MEMORY_DB_MAX_OVERFLOW`. The wait
  also holds the time to connect and the check of each connection before use. A slow network can
  raise it while connections are free. SQLite reports 0 for both pool fields.
- If `executor_wait_ms` is high, raise `MEMORY_RECALL_EXECUTOR_WORKERS`.
- If `lexical_ms` is high on PostgreSQL, set `memoryLexicalMaxRows` or `memoryLexicalMaxTerms`.
- If `place_wait_ms` is high or `busy` is 1, the recalls wait for a place. Raise
  `memoryRecallMaxConcurrent` when the server has room for more searches.
- If every stage is slow while many recalls run, set `memoryRecallMaxConcurrent`.
- To bound the time of each recall, set `memoryRecallMaxMs`. To stop a recall that no client waits
  for, set `memoryRecallStopOnDisconnect`.

All six settings are off by default. See
[Limits of the work of one recall](how-it-works.md#limits-of-the-work-of-one-recall).

A request that only repeats a saved block writes no line. A request that a setting or a consent
stops writes no line either.

The service writes the line to stderr, also when `memtrunk mcp --http` starts it. The warm service
writes it to `service.log`. That log has a size limit for each process. Info lines use at most half
of it. After a few hundred recalls, the warm service writes no more timing lines until it starts
again. A hook and `memtrunk mcp` over stdio print no such line. A host application gets it on the
`memtrunk_memory` logger.

## Claude Code does not show the MCP server

**Symptom.** The server `memtrunk` is missing in Claude Code.

**Cause.** Claude Code does not read an MCP server from `.claude/settings.json`. A project install
writes the server into `.mcp.json`, and Claude Code asks you to approve it at its next start. A
`--scope user` install edits no file for the server.

**Fix.** Start Claude Code in the project and approve the server. After a `--scope user` install,
run the command that `hooks install` printed: `claude mcp add --scope user memtrunk -- memtrunk mcp --data-dir <dir>`.
See [Claude Code](integrations.md#claude-code).

## A hook prints one line on stderr

**Symptom.** A hook prints one line on stderr, and your client keeps working.

**Cause.** A hook never fails your client. A failure prints one line on stderr and the hook exits
with status 0.

**Fix.** Read the line. It names the cause, for example a missing model or a failed summarizer call.
See [The hooks](how-it-works.md#the-hooks).

## A hook prints "skipped" and recall adds nothing

**Symptom.** A hook that runs with `--url` prints one line on stderr. The line starts with
`memtrunk hook recall: skipped.` and names a variable such as `ANTHROPIC_BASE_URL`. The hook adds
no memory and stores no turn.

**Cause.** The variable names the same scheme, host and port as the `--url` of the hook. The agent
then sends its model requests through that service, and the gateway handles memory for the
session. The hook skips, so that memory reaches the prompt from one source only.

**Fix.** Choose one path. To use the hooks, remove the base URL variable from the environment of
the agent. To use the gateway, remove the memtrunk hook entries from the client file. The model can
still call the MCP tool `memory_recall`. See
[One memory source for each session](integrations.md#one-memory-source-for-each-session).

If a hook adds nothing and prints no `skipped` line, check the other setups. A base URL that you
set only in a client config file, or only in the `env` block of the Claude Code `settings.json`,
can send the model requests through the same service, and the hook cannot see it.

## A remote hook or MCP server finds no key

**Symptom.** After `hooks install --url`, a hook or the MCP server gets no memory. The install
printed `MEMTRUNK_MEMORY_KEY is not set in this shell.`

**Cause.** The hooks and the MCP entry read the key from the variable `MEMTRUNK_MEMORY_KEY` of the
agent process. The install never writes it. A variable that you export in another shell does not
reach the agent.

**Fix.** Export the key in the shell that starts the agent, then start the agent from that shell:
`export MEMTRUNK_MEMORY_KEY="<your proxy key>"`. If recall stays empty in Gemini CLI, check if
the variable reaches the hook. Gemini CLI may remove variables with `KEY` in the name from the
environment of a hook. We did not check this.

## A remote hook gets status 401

**Symptom.** A hook prints a line that holds `HTTP 401 from <URL>/mcp`. The same call from the MCP
server returns an error.

**Cause.** The service rejects the request. The key is missing, wrong or revoked, or it belongs to
another service. A request without a key gets no `Authorization` header.

**Fix.** Check that `MEMTRUNK_MEMORY_KEY` holds a valid key for the service in `--url`. Export it
in the shell that starts the agent. For a service that you run, mint a key as in
[Mint an API key and connect a client](self-hosting.md#4-mint-an-api-key-and-connect-a-client).

## Codex CLI keeps its own notify entry

**Symptom.** `hooks install --client codex` prints `codex: notify is already set; left unchanged`.

**Cause.** Your `.codex/config.toml` already sets `notify`. The install never replaces an entry that
you own.

**Fix.** Merge the capture command into your own `notify` entry by hand, or remove your entry and
run the install again. The entry that the install would write is in
[Codex CLI](integrations.md#codex-cli).

## A request to the MCP server over HTTP gets status 401

**Symptom.** `POST /mcp` returns status 401.

**Cause.** The request has no key, or the key is wrong. Each request needs the header
`Authorization: Bearer <key>`.

**Fix.** Mint a key with `keys create` and send it as a bearer token. See
[MCP over HTTP](integrations.md#mcp-over-http) and
[Mint an API key and connect a client](self-hosting.md#4-mint-an-api-key-and-connect-a-client).

## A background process holds memory

**Symptom.** A `memtrunk` process holds about 550 to 590 MB of memory.

**Cause.** This is the warm service. It keeps the embedding model in memory, and it exits after 30
minutes without a hook call.

**Fix.** Run `memtrunk service stop`. To turn the service off, set
`MEMORY_LOCAL_SERVICE_IDLE_MINUTES=0`. See [The warm service](how-it-works.md#the-warm-service).

## `memtrunk db upgrade` does not find my database

**Symptom.** `memtrunk db upgrade`, `memtrunk keys` or `memtrunk mcp` works on an empty database.

**Cause.** These commands default to `./data`. The hooks use `~/.memtrunk`.

**Fix.** Set `MEMTRUNK_CONFIG_DIR=~/.memtrunk` for `db upgrade` and `keys`, and pass
`--data-dir ~/.memtrunk` to `memtrunk mcp`. Copy the file before `db upgrade`, because the command
converts the vectors of a SQLite file one way. See [Upgrade notes](upgrading.md).

## Nothing here helps

Open an issue with the bug report form of the repository. Name your client, your install method and
the output of `memtrunk status`. Remove every secret from logs first. Report a vulnerability as
[SECURITY.md](../SECURITY.md) describes.
