# Integrations

This page shows what `memtrunk hooks install` writes for each client, how each client reaches the MCP
server and which tools the server offers. It is for a developer who connects Claude Code, Codex CLI, Gemini CLI, Cursor or another MCP client.

The install writes these entries for each client. Where the table names an MCP tool, the tool is
available, and the agent decides when to call it.

## Contents

- [What you get for each client](#what-you-get-for-each-client)
- [Claude Code](#claude-code)
- [Codex CLI](#codex-cli)
- [Gemini CLI](#gemini-cli)
- [Cursor](#cursor)
- [Remote mode for each client](#remote-mode-for-each-client)
- [Other MCP clients](#other-mcp-clients)
- [MCP over HTTP](#mcp-over-http)
- [Use memory from a hosted service](#use-memory-from-a-hosted-service)
- [The seven MCP tools](#the-seven-mcp-tools)

## What you get for each client

| Client | Recall | Capture | Consolidate | MCP server |
|--------|--------|---------|-------------|------------|
| Claude Code | `UserPromptSubmit` hook | `Stop` hook | `Stop` hook | yes, in `.mcp.json` (project) or by `claude mcp add` (user) |
| Gemini CLI | `BeforeAgent` hook | `AfterAgent` hook | `AfterAgent` hook | yes |
| Codex CLI | MCP tool `memory_recall` | `notify` runs `capture-turn` | the MCP server, while it runs | yes |
| Cursor | MCP tool `memory_recall` | MCP tool `memory_capture_turn` | MCP tool `memory_consolidate` | yes |

Every command on this page names the executable `memtrunk`. In the examples, `<data-dir>` stands for
the absolute path of the data directory. The default is `~/.memtrunk`. `hooks install --dry-run`
prints exactly what the command would write and changes no file. `hooks install` merges an existing
config file and never overwrites it.

## Claude Code

```bash
memtrunk hooks install --client claude-code
```

The command writes the hooks to `.claude/settings.json` of the project. It writes the MCP server to
`.mcp.json` of the project. With `--scope user` it writes the hooks to `~/.claude/settings.json`.

```json
{
  "hooks": {
    "UserPromptSubmit": [
      { "hooks": [{ "type": "command", "command": "memtrunk hook recall --data-dir <data-dir>" }] }
    ],
    "Stop": [
      { "hooks": [{ "type": "command", "command": "memtrunk hook capture-turn --data-dir <data-dir>" }] },
      {
        "hooks": [
          {
            "type": "command",
            "command": "memtrunk hook consolidate --data-dir <data-dir>",
            "timeout": 60,
            "async": true
          }
        ]
      }
    ]
  }
}
```

```json
{
  "mcpServers": {
    "memtrunk": { "command": "memtrunk", "args": ["mcp", "--data-dir", "<data-dir>"] }
  }
}
```

Claude Code does not read an MCP server from `.claude/settings.json`. A project install writes the
server into `.mcp.json` of the project. It prints a note that Claude Code asks you to approve the
server at its next start. A `--scope user` install edits no file for the server. It prints this
command for you to run: `claude mcp add --scope user memtrunk -- memtrunk mcp --data-dir <dir>`.

The install writes no `mcpServers` entry into `.claude/settings.json`. It removes an entry that
an older install wrote there. The recall and capture hooks of Claude Code do not depend on the MCP
server entry.

## Codex CLI

```bash
memtrunk hooks install --client codex
```

The command writes `.codex/config.toml` of the project. With `--scope user` it writes
`~/.codex/config.toml`.

```toml
notify = ["memtrunk", "hook", "capture-turn", "--data-dir", "<data-dir>"]

[mcp_servers.memtrunk]
command = "memtrunk"
args = ["mcp", "--data-dir", "<data-dir>"]
```

Codex CLI has no recall hook. The agent calls the MCP tool `memory_recall`. The `notify` entry runs
`capture-turn` after each turn. When your file already sets `notify`, the install leaves it as it is
and prints `codex: notify is already set; left unchanged` on stderr. Codex consolidates only while
its `memtrunk mcp` server runs. See [The hooks](how-it-works.md#the-hooks).

## Gemini CLI

```bash
memtrunk hooks install --client gemini
```

The command writes `.gemini/settings.json` of the project. With `--scope user` it writes
`~/.gemini/settings.json`.

```json
{
  "mcpServers": {
    "memtrunk": { "command": "memtrunk", "args": ["mcp", "--data-dir", "<data-dir>"] }
  },
  "hooks": {
    "BeforeAgent": [
      {
        "matcher": "*",
        "hooks": [
          { "type": "command", "command": "memtrunk hook recall --data-dir <data-dir>", "name": "memtrunk-recall" }
        ]
      }
    ],
    "AfterAgent": [
      {
        "matcher": "*",
        "hooks": [
          { "type": "command", "command": "memtrunk hook capture-turn --data-dir <data-dir>", "name": "memtrunk-capture-turn" }
        ]
      },
      {
        "matcher": "*",
        "hooks": [
          {
            "type": "command",
            "command": "memtrunk hook consolidate --data-dir <data-dir>",
            "name": "memtrunk-consolidate",
            "timeout": 45000
          }
        ]
      }
    ]
  }
}
```

On Gemini CLI the `consolidate` hook runs in the agent loop. See
[The hooks](how-it-works.md#the-hooks). To connect Gemini CLI to a running memory service, see
[Remote mode for each client](#remote-mode-for-each-client).

## Cursor

```bash
memtrunk hooks install --client cursor
```

The command writes `.cursor/mcp.json` of the project. With `--scope user` it writes
`~/.cursor/mcp.json`. Cursor gets the MCP server only and no hook.

```json
{
  "mcpServers": {
    "memtrunk": { "command": "memtrunk", "args": ["mcp", "--data-dir", "<data-dir>"] }
  }
}
```

## Remote mode for each client

`hooks install --client NAME --url URL` writes remote mode. Every hook command and the MCP entry
call the memory service at the URL. The files hold `--url URL` and no `--data-dir`. The install
needs no local database and no embedding model. In the examples, `https://<your-host>` stands for
the URL of your service.

The install never writes the key. The hooks and the MCP entry read the key from the variable
`MEMTRUNK_MEMORY_KEY` of the agent process. Export it in the environment where the agent starts.
The install writes the name of the variable and never its value.

| Client | What the install writes for the key |
|--------|-------------------------------------|
| Claude Code | No variable. The hooks and the server run in the environment of Claude Code. |
| Codex CLI | `env_vars = ["MEMTRUNK_MEMORY_KEY"]` in the table `[mcp_servers.memtrunk]` |
| Gemini CLI | `"env": { "MEMTRUNK_MEMORY_KEY": "$MEMTRUNK_MEMORY_KEY" }` in the MCP entry |
| Cursor | `"env": { "MEMTRUNK_MEMORY_KEY": "${env:MEMTRUNK_MEMORY_KEY}" }` in the MCP entry |

For Claude Code we assume that the hooks and the MCP server inherit the environment of the client.
We did not check this on a live client. Each hook process reads the key from its own
environment.

The hook commands and the MCP entry change in these ways. The other fields stay as the sections
above show them.

```json
{ "type": "command", "command": "memtrunk hook recall --url https://<your-host>" }
```

```json
{ "command": "memtrunk", "args": ["mcp", "--url", "https://<your-host>"] }
```

The Codex CLI files for remote mode:

```toml
notify = ["memtrunk", "hook", "capture-turn", "--url", "https://<your-host>"]

[mcp_servers.memtrunk]
command = "memtrunk"
args = ["mcp", "--url", "https://<your-host>"]
env_vars = ["MEMTRUNK_MEMORY_KEY"]
```

The Gemini CLI MCP entry for remote mode:

```json
{
  "command": "memtrunk",
  "args": ["mcp", "--url", "https://<your-host>"],
  "env": { "MEMTRUNK_MEMORY_KEY": "$MEMTRUNK_MEMORY_KEY" }
}
```

The Cursor MCP entry for remote mode:

```json
{
  "command": "memtrunk",
  "args": ["mcp", "--url", "https://<your-host>"],
  "env": { "MEMTRUNK_MEMORY_KEY": "${env:MEMTRUNK_MEMORY_KEY}" }
}
```

A `--scope user` install of Claude Code prints this command for you to run:
`claude mcp add --scope user memtrunk -- memtrunk mcp --url https://<your-host>`.

These rules hold for every client:

- A URL uses `https`. A loopback host can use `http`. The URL holds no user name, password, query or
  fragment.
- `hooks install` refuses `--key` and exits with status 2.
- `--url` and `--data-dir` exclude each other.
- A second install with the same URL changes nothing. A new URL, or a switch between local and remote
  mode, replaces only the entries that memtrunk wrote. A `memtrunk` server entry that you wrote
  stays as it is.
- Codex CLI keeps the names that you listed in `env_vars`, and a `notify` entry that you own stays.
- To return to local mode, run the install again without `--url`. The install removes the key
  variable from the Codex CLI `env_vars` list that it wrote.

The tests of the install check these files with a stub service. We did not run the steps for Codex
CLI, Gemini CLI or Cursor against a live client, so treat them as untested.

## Other MCP clients

Any MCP client that can start a stdio server can run this command:

```bash
memtrunk mcp --data-dir ~/.memtrunk
```

The command serves the seven tools over stdio. When you run `memtrunk mcp` by hand, pass
`--data-dir ~/.memtrunk`, because the default is `./data`. In stdio mode, stdout carries protocol
messages only.

## MCP over HTTP

`memtrunk mcp --http` serves the same tools over Streamable HTTP. It binds to `127.0.0.1` by default.
Pass `--host 0.0.0.0` (or set `HOST=0.0.0.0`) only when other machines must reach it. This command serves
`POST http://127.0.0.1:8084/mcp`:

```bash
memtrunk mcp --http --host 127.0.0.1 --port 8084 --data-dir ~/.memtrunk
```

Each request needs the header `Authorization: Bearer <key>`. A request without a key gets status
401. Mint a key once. The command prints the key one time.

```bash
MEMTRUNK_CONFIG_DIR=~/.memtrunk memtrunk keys create --user-id <you> --scope mcp
```

`memtrunk mcp --url URL --key KEY` forwards to a running memory service. Without `--key`, the
command reads the key from the variable `MEMTRUNK_MEMORY_KEY`. The seven tools behave the
same over both transports. The snippets for Claude Code, Cursor and Codex CLI that connect to a
running service are in
[Mint an API key and connect a client](self-hosting.md#4-mint-an-api-key-and-connect-a-client).
`hooks install --client NAME --url URL` writes the same connection into the client files. See
[Remote mode for each client](#remote-mode-for-each-client).

## Use memory from a hosted service

A hosted service serves the same seven tools at `<service URL>/mcp`. This repository ships no hosted
service. The example in this section is the hosted service of MemTrunk Proxy, a separate closed
product. Its MCP endpoint is `https://www.memtrunk.com/mcp`, and its service base is
`https://www.memtrunk.com`. For a service that you run yourself, use your own URL.

You connect by one of two routes.

| Route | How you connect | How you authenticate | Memory without a tool call |
|-------|-----------------|----------------------|----------------------------|
| Connector with OAuth | Add `https://www.memtrunk.com/mcp` as a custom connector in claude.ai or Claude Desktop | You sign in | No. The model calls the tools. |
| Key | `memtrunk mcp --url URL`, `memtrunk hook <name> --url URL` or `memtrunk hooks install --client NAME --url URL` | A proxy key in `MEMTRUNK_MEMORY_KEY`, sent as `Authorization: Bearer <key>` | Yes, with hooks, in Claude Code and Gemini CLI. Codex CLI captures only. |

The connector route needs no `memtrunk` command. Its behavior with claude.ai and Claude Desktop is
untested. We did not run it. The key route works with any client that starts a stdio server or runs
a hook. A client that sends a header can also call the endpoint with a proxy key as a Bearer token
without `memtrunk`.

```bash
export MEMTRUNK_MEMORY_KEY="<your proxy key>"
memtrunk mcp --url https://www.memtrunk.com
```

The hooks and the stdio server forward each call to `<URL>/mcp` as a JSON-RPC `tools/call`. The
recall hook calls `memory_recall` and prints the result as `hookSpecificOutput.additionalContext`,
so the prompt gets the memories. The capture hook calls `memory_capture_turn`. The consolidate hook
calls `memory_consolidate`. A hook that cannot reach the service prints one line on stderr and exits
with status 0.

### A connector has no hooks

A custom connector in claude.ai or Claude Desktop has no hooks. Memory is pull-based. The model
saves and recalls a memory only when it calls a tool. Hooks give automatic recall and capture in
Claude Code and Gemini CLI. Codex CLI gets automatic capture only, because it has no recall hook.

The standalone memory server helps a model that has no hooks. Its `initialize` reply has a short
`instructions` text. The text says to call `memory_recall` at the start of a conversation and before
an answer that may depend on earlier work or preferences. It also says to call `memory_remember`
when the user states a durable preference, decision, fact or procedure. The descriptions of those
two tools say the same. The text is the same for every user.

The MCP specification says that a client MAY use `instructions`. A client may ignore it. We did not
check which clients use it, so do not rely on it. A model can still skip both tools. Memory stays
pull-based.

### One memory source for each session

For one agent session, memory reaches the prompt from one source only. A service that offers a
gateway and an MCP endpoint can add memory by two paths, so you choose one path.

| Mode | How you set up the agent | What injects memory | What captures turns | What to remove to switch |
|------|--------------------------|---------------------|---------------------|--------------------------|
| Gateway | The agent sends its model requests through the gateway. A base URL variable names the service. | The gateway | The gateway | To use hooks, remove the base URL variable. |
| Hook | The hooks run with `--url`. The agent sends its model requests to the model provider. | The `recall` hook | The `capture-turn` hook | To use the gateway, remove the hook entries from the client file. |

The hooks enforce this rule. A hook that runs with `--url` does nothing when one of these
environment variables names the same origin as the URL. The origin is the scheme, the host and the
port. The path, the query, the fragment and the user information do not count.

- `ANTHROPIC_BASE_URL`
- `ANTHROPIC_BEDROCK_BASE_URL`
- `ANTHROPIC_BEDROCK_MANTLE_BASE_URL`
- `ANTHROPIC_VERTEX_BASE_URL`
- `ANTHROPIC_FOUNDRY_BASE_URL`
- `ANTHROPIC_AWS_BASE_URL`
- `ANTHROPIC_GOOGLE_CLOUD_BASE_URL`
- `GOOGLE_GEMINI_BASE_URL`
- `GOOGLE_VERTEX_BASE_URL`
- `OPENAI_BASE_URL`

The skipped hook reads its event, prints one line on stderr and exits with status 0. The line names
the variable and never its value.

```text
memtrunk hook recall: skipped. The agent already sends its requests through this service, so the gateway handles memory for this session. Change ANTHROPIC_BASE_URL or remove the hooks to choose one path.
```

The check also runs when the URL comes from `MEMTRUNK_MEMORY_URL`. `hooks install --url` prints a
warning when one of the variables matches. It still writes the files.

When you have both, remove the base URL variable, or remove the hooks. The hooks then work alone, or
the gateway works alone.

The hook cannot see some setups:

- A base URL that you set only in a client config file. Examples are `openai_base_url` and
  `[model_providers.<id>] base_url` in the Codex CLI config, and the settings file of Gemini CLI.
- A base URL that you set only in the `env` block of the Claude Code `settings.json`. We did not
  check if that block reaches the hook process.

In these setups, check by hand that the agent does not send its requests through the same service
as the hooks.

The MCP tool `memory_recall` that the model calls on demand is not injection. It stays allowed in
every mode.

## The seven MCP tools

| Tool | What it does |
|------|--------------|
| `memory_recall` | Query hybrid memory for relevant facts, procedures and episodic context |
| `memory_remember` | Store a durable memory, observation, fact or procedure, immediately recallable |
| `memory_capture_turn` | Capture user and assistant turns of a coding session into the session inbox |
| `memory_consolidate` | Queue a session for consolidation; `wait=true` runs one tick now |
| `memory_entities` | Browse extracted entities in the user's memory graph |
| `memory_graph` | Query the 1-hop entity and relation subgraph around a named entity |
| `memory_status` | Check memory health, project consent and scope state, and item counts |

See [How a recall works](how-it-works.md#how-a-recall-works) for what a recall returns.
