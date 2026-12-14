# MemTrunk

Self-hosted long-term memory for developers who use Claude Code, Codex CLI, Gemini CLI, Cursor or any MCP client.

A coding agent forgets what it learned when a session ends. MemTrunk captures each turn, stores it
in a local SQLite file and gives the relevant memories back at the next prompt. Hooks do this
automatically on Claude Code and Gemini CLI, and an MCP (Model Context Protocol) server with seven tools serves every client.
You run it yourself, and you operate no service. The [Quickstart](#quickstart) installs it with four
commands.

[Quickstart](#quickstart) | [Docs](https://github.com/pythonlessons/memtrunk/blob/main/docs/README.md) | [Integrations](https://github.com/pythonlessons/memtrunk/blob/main/docs/integrations.md) | [Benchmarks](https://github.com/pythonlessons/memtrunk/blob/main/docs/benchmarks.md) | [Comparison](https://github.com/pythonlessons/memtrunk/blob/main/docs/comparison.md) | [Contributing](https://github.com/pythonlessons/memtrunk/blob/main/CONTRIBUTING.md)

[![CI](https://github.com/pythonlessons/memtrunk/actions/workflows/ci.yml/badge.svg)](https://github.com/pythonlessons/memtrunk/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/pythonlessons/memtrunk/blob/main/LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://github.com/pythonlessons/memtrunk/blob/main/pyproject.toml)

## Choose your path

| You want | Use | Start here |
|----------|-----|------------|
| Memory for one coding agent, with automatic capture and recall | Hooks and the MCP server on your machine | [Quickstart](#quickstart) |
| The memory tools only, in Cursor or another MCP client | `memtrunk mcp` over stdio | [Integrations](https://github.com/pythonlessons/memtrunk/blob/main/docs/integrations.md) |
| A memory service for several users or machines | The memory service and the embedder, with Docker Compose | [Run the services](https://github.com/pythonlessons/memtrunk/blob/main/docs/self-hosting.md) |
| The numbers and the commands that repeat them | The public LoCoMo and LongMemEval benchmarks | [Benchmarks](https://github.com/pythonlessons/memtrunk/blob/main/docs/benchmarks.md) |

## Quickstart

MemTrunk needs Python 3.12 or newer and [`uv`](https://docs.astral.sh/uv/). The package `memtrunk`
is on [PyPI](https://pypi.org/project/memtrunk/). Three commands give a first result.

```bash
uv tool install --compile-bytecode memtrunk
memtrunk hooks install --client claude-code --target-dir /path/to/your/project
memtrunk status
```

- Command 2 writes the recall and capture hooks and the MCP server entry. It also fetches the
  embedding model once (about 158 MB).
- In Claude Code, start the client in your project and approve the project server `memtrunk`.
- Work as usual. The next prompt recalls what earlier turns stored. Each project keeps its own memory.
- Command 3 prints which recall is live and why. Before the first captured turn, it prints
  `no database at ...` and exits with status 1.
- Capture and recall need no API key. The model download needs network access once, and it needs no
  key. Consolidation writes digests with an LLM, so it needs a summarizer that you configure, normally
  with `MEMORY_SUMMARIZER_API_KEY`. See [the FAQ](https://github.com/pythonlessons/memtrunk/blob/main/docs/faq.md#do-i-need-an-api-key).

For other clients, install options, offline use and the warm service, read
[Get started](https://github.com/pythonlessons/memtrunk/blob/main/docs/getting-started.md).

### Hosted memory

To use a memory service that you do not run on your machine, give the install a URL. This example
uses the hosted service of [MemTrunk Proxy](#memtrunk-proxy). For a service that you run yourself,
use its URL.

```bash
memtrunk hooks install --client claude-code --url https://www.memtrunk.com
export MEMTRUNK_MEMORY_KEY="<your proxy key>"
```

- Remote mode needs no local database and no embedding model. The install skips the model download.
- The install never writes the key. The hooks and the MCP entry read it from `MEMTRUNK_MEMORY_KEY`.
  Export the key in the shell that starts the agent.
- Remote mode sends your turns to the URL that you give.
- `--url` and `--data-dir` exclude each other. To return to local mode, run the install again
  without `--url`.
- Do not send the model requests of the agent through the same service as well. The hooks then skip.
  See [Use memory from a hosted service](https://github.com/pythonlessons/memtrunk/blob/main/docs/integrations.md#use-memory-from-a-hosted-service).

This repository ships no hosted service. The tests of the install use a stub service. The steps
above are not tested against the hosted service.

## How MemTrunk differs

By default, MemTrunk chooses rows with a relevance gate. It does not re-score them with a second model.

- **No reranker on the default path.** A reranker re-scores the top rows with a cross-encoder model. The default settings do not call it. In the measured PostgreSQL runs on a synthetic corpus, it added 186.03 to 264.25 ms to the p50 of a recall.
- **A relevance gate.** For each recalled row, the gate decides keep or drop. It uses a local model and one weights file. It can keep zero rows.
- **A context that does not grow with the store.** The gate drops rows below its threshold. This is a design property, not a measured result for a growing store.
- **Speed.** A `hook recall` call took a median of 61 ms with the warm service, on an Apple M3 Pro laptop with 400 stored
  turns. No measurement compares this with another tool.
- **The cost.** On a chat-history benchmark, the gate-off arm scored higher than the gate-on arm.

[How MemTrunk differs](https://github.com/pythonlessons/memtrunk/blob/main/docs/why-memtrunk.md) holds the numbers, the settings and the costs. The [comparison with other systems](https://github.com/pythonlessons/memtrunk/blob/main/docs/comparison.md) lists the scores and the features of other memory tools next to MemTrunk.

## Features

- **Dense and lexical recall.** With the model in the cache, recall finds a turn even when your
  prompt shares no word with it. The engine fuses the result lists with reciprocal rank fusion (RRF).
- **Local by default.** The data is one SQLite file in `~/.memtrunk`. Capture, recall and search
  run in your process.
- **No LLM call on capture.** An LLM summarizer that you configure writes digests, facts and
  procedures at consolidation only. Consolidation is the step that summarizes past turns.
- **A relevance gate.** The gate scores each recalled row against the prompt and keeps the rows that
  match. The count can be zero, and then the recall hook adds nothing.
- **Hooks that fail open.** A hook failure prints one line on stderr and never stops your client.
- **A warm service.** A background process keeps the model in memory, so a hook call takes tens of
  milliseconds. You can turn it off.
- **Seven MCP tools.** `memtrunk mcp` serves them over stdio or Streamable HTTP.
- **Your own service.** The memory service and the embedder run with PostgreSQL and Docker Compose.

## Integrations

| Client | Recall | Capture | MCP server |
|--------|--------|---------|------------|
| Claude Code | `UserPromptSubmit` hook | `Stop` hook | yes |
| Gemini CLI | `BeforeAgent` hook | `AfterAgent` hook | yes |
| Codex CLI | MCP tool `memory_recall` | `notify` runs `capture-turn` | yes |
| Cursor | MCP tool `memory_recall` | MCP tool `memory_capture_turn` | yes |

Replace `claude-code` in the install command with `cursor`, `codex` or `gemini`. The page
[Integrations](https://github.com/pythonlessons/memtrunk/blob/main/docs/integrations.md) shows the files that the install writes for each client, the
HTTP transport and the seven tools.

## Commands

| Command | What it does |
|---------|--------------|
| `memtrunk hooks install --client NAME [--url URL]` | Wires the hooks and the MCP server into a client. With `--url`, they call a memory service |
| `memtrunk status` | Prints which recall is live and why |
| `memtrunk mcp` | Serves the seven MCP tools over stdio, or over HTTP with `--http` |
| `memtrunk model fetch` | Downloads the embedding model into its cache and checks it |
| `memtrunk service stop` | Asks the warm service to exit |
| `memtrunk keys create` | Mints a service API key and prints it once |
| `memtrunk db upgrade` | Upgrades the database schema |

## Benchmarks

The relevance gate, called the gate below, keeps or drops each recalled row. The reader is the model
that answers each question, and the judge is the model that grades each answer.

**The result in short.** The numbers in this paragraph come from runs that packed in score order
(memtrunk-memory 0.18.0 and 0.18.1). The density packer became the default in 0.28.0. With the
gate on and the default settings, the score packer scores 73.3 percent on LongMemEval-S
(369, 365 and 365 of 500). The gate is for the memories of coding sessions. On a chat-history
benchmark it delivers few rows, about 11 for each question. The opt-in chat-history profile scores
82.3 percent with the gate on (415, 411 and 408 of 500). The profile scores 85.8 percent with the
gate off (426, 428 and 433 of 500). With the gate on, the profile costs about 18 percent more reader
tokens. It is not the product default, and it is not tuned for coding sessions. The gate alone
decides the default size of the context. The [profile
section](https://github.com/pythonlessons/memtrunk/blob/main/docs/benchmarks.md#the-chat-history-profile-opt-in) says how to turn it on.

The paired comparison of the two packers found no proven gain for the density packer. On
LongMemEval-S the majority-of-three test shows no difference at the 0.05 level (p 0.5966 in raw
mode, p 0.0708 in consolidated mode). On LoCoMo in raw mode the density packer scores significantly lower. No committed run measures the
density packer on LongMemEval-S in raw mode with the default settings. So this page has no score for
the current default on that corpus. The [packer
comparison](https://github.com/pythonlessons/memtrunk/blob/main/benchmarks/README.md#packer-comparison-across-the-corpora) has the four results.

Each LongMemEval-S number above comes from the product render of the local engine in raw mode. The
product render shows the reader the block that the product injects. Raw mode makes no write-path LLM
call. The reader and the judge are `claude-haiku-5-5`. The
[benchmark page](https://github.com/pythonlessons/memtrunk/blob/main/docs/benchmarks.md) holds every table and the commands that repeat each run. The page
[Comparison with other systems](https://github.com/pythonlessons/memtrunk/blob/main/docs/comparison.md) sets these results next to other memory systems.

## How it works

```mermaid
flowchart LR
    client["Coding agent"] --> hooks["memtrunk hook<br/>recall, capture-turn, consolidate"]
    client --> mcp["memtrunk mcp<br/>seven tools"]
    hooks --> engine["Local memory engine"]
    mcp --> engine
    engine --> model["Embedding model<br/>local ONNX"]
    engine --> db[("SQLite file<br/>~/.memtrunk/memtrunk.db")]
    mcp -.->|"--url, --key"| service["Memory service<br/>port 8084"]
    service --> embedder["Embedder service<br/>port 8082"]
    service --> pg[("PostgreSQL with pgvector")]
```

A hook runs as one short process for each event. The `recall` hook searches memory for the prompt
and prints the matches as added context. The `capture-turn` hook stores the turn. The `consolidate`
hook writes digests when you set a summarizer. The solid path is the default, and the dotted path
forwards to a memory service that you run. Read [How it works](https://github.com/pythonlessons/memtrunk/blob/main/docs/how-it-works.md) for the seven
steps of a recall.

By default, nothing leaves your machine after the install, except the one-time model download. A
summarizer host gets the text of your turns only when you set `MEMORY_SUMMARIZER_API_KEY`. See
[What leaves your machine](https://github.com/pythonlessons/memtrunk/blob/main/docs/how-it-works.md#what-leaves-your-machine).

## Status

MemTrunk is alpha software. The package `memtrunk` is on PyPI, and the public surface of the
memory package is not stable yet. Read the [FAQ](https://github.com/pythonlessons/memtrunk/blob/main/docs/faq.md#is-memtrunk-ready-for-production) for
the sources of this statement.

## Documentation

- [Get started](https://github.com/pythonlessons/memtrunk/blob/main/docs/getting-started.md): install options, first use and what the install gives you.
- [Integrations](https://github.com/pythonlessons/memtrunk/blob/main/docs/integrations.md): the files of each client, the MCP server and the seven tools.
- [How it works](https://github.com/pythonlessons/memtrunk/blob/main/docs/how-it-works.md): the hooks, the warm service, a recall, the data and the privacy facts.
- [The relevance gate](https://github.com/pythonlessons/memtrunk/blob/main/docs/relevance-gate.md): what the gate needs, how to turn it on or off and what it costs.
- [How MemTrunk differs](https://github.com/pythonlessons/memtrunk/blob/main/docs/why-memtrunk.md): no reranker on the default path, the relevance gate, the speed numbers and the costs.
- [Run the services](https://github.com/pythonlessons/memtrunk/blob/main/docs/self-hosting.md): the embedder, the memory service, API keys and Docker Compose.
- [Benchmarks](https://github.com/pythonlessons/memtrunk/blob/main/docs/benchmarks.md): the results and the commands that reproduce them.
- [Comparison with other systems](https://github.com/pythonlessons/memtrunk/blob/main/docs/comparison.md): the scores and the features of MemTrunk next to other memory systems.
- [Upgrade notes](https://github.com/pythonlessons/memtrunk/blob/main/docs/upgrading.md): the changes that need action when you upgrade.
- [FAQ](https://github.com/pythonlessons/memtrunk/blob/main/docs/faq.md) and [Troubleshooting](https://github.com/pythonlessons/memtrunk/blob/main/docs/troubleshooting.md): short answers and fixes.
- [Memory component README](https://github.com/pythonlessons/memtrunk/blob/main/memory/README.md) and [embedder README](https://github.com/pythonlessons/memtrunk/blob/main/embedder/README.md): the settings of each package.

## MemTrunk Proxy

[MemTrunk Proxy](https://www.memtrunk.com) (`memtrunk-proxy`) is the upgrade path from this
repository. It is a separate closed product. It is a model proxy and admin console that sits in the
`ANTHROPIC_BASE_URL` / `OPENAI_BASE_URL` request path of Claude Code, Codex CLI and Gemini CLI.
Nothing in this repository needs it.

## Contributing

Read [CONTRIBUTING.md](https://github.com/pythonlessons/memtrunk/blob/main/CONTRIBUTING.md) before you open a pull request. It holds the setup, the checks and the documentation rules.

## Security

Read [SECURITY.md](https://github.com/pythonlessons/memtrunk/blob/main/SECURITY.md) to report a vulnerability. The memory service and the embedder bind
the loopback address (`127.0.0.1`) by default. See [Default network
exposure](https://github.com/pythonlessons/memtrunk/blob/main/SECURITY.md#default-network-exposure). [CODE_OF_CONDUCT.md](https://github.com/pythonlessons/memtrunk/blob/main/CODE_OF_CONDUCT.md) sets the
rules for the community, and [CHANGELOG.md](https://github.com/pythonlessons/memtrunk/blob/main/CHANGELOG.md) lists the changes.

## License

Apache License 2.0. See [LICENSE](https://github.com/pythonlessons/memtrunk/blob/main/LICENSE).
