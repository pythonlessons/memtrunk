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
- [Other MCP clients](#other-mcp-clients)
- [MCP over HTTP](#mcp-over-http)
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
[The hooks](how-it-works.md#the-hooks). A snippet that connects Gemini CLI to a running HTTP
memory service is not documented yet.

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

`memtrunk mcp --url URL --key KEY` forwards to a running memory service. The seven tools behave the
same over both transports. The snippets for Claude Code, Cursor and Codex CLI that connect to a
running service are in
[Mint an API key and connect a client](self-hosting.md#4-mint-an-api-key-and-connect-a-client).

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
