# Frequently asked questions

This page answers the questions that the other pages already answer. It is for readers who want a short answer first. Each answer names the page that holds the detail.

## Contents

- [Is MemTrunk ready for production?](#is-memtrunk-ready-for-production)
- [What data leaves my machine?](#what-data-leaves-my-machine)
- [Do I need an API key?](#do-i-need-an-api-key)
- [Does recall work without the embedding model?](#does-recall-work-without-the-embedding-model)
- [Which clients does MemTrunk support?](#which-clients-does-memtrunk-support)
- [Why does a recall sometimes add nothing?](#why-does-a-recall-sometimes-add-nothing)
- [How is MemTrunk different from other memory tools?](#how-is-memtrunk-different-from-other-memory-tools)
- [Is there a hosted version?](#is-there-a-hosted-version)
- [How much memory does MemTrunk use in the background?](#how-much-memory-does-memtrunk-use-in-the-background)
- [Where does MemTrunk store my data?](#where-does-memtrunk-store-my-data)
- [Something does not work. Where do I look?](#something-does-not-work-where-do-i-look)

## Is MemTrunk ready for production?

Not yet stated as stable. The package is in the `Development Status :: 3 - Alpha` class of
[pyproject.toml](../pyproject.toml). The memory package is pre-1.0, and its public surface,
`memtrunk_memory.api`, is not stable yet ([memory/README.md](../memory/README.md)). The package
`memtrunk` is on PyPI, and [CHANGELOG.md](../CHANGELOG.md) lists the releases. The release steps are in
[CONTRIBUTING.md](../CONTRIBUTING.md#releases).

## What data leaves my machine?

By default, nothing leaves your machine after the install. Capture, recall and search run in your
process. Three things can send data out:

- The model download from huggingface.co at install time, with `memtrunk model fetch` and at the first `memtrunk mcp` recall.
- A summarizer host, only when you set `MEMORY_SUMMARIZER_API_KEY`. Then the engine sends the text of the turns of each consolidated session to the host that you name.
- The usage telemetry of ONNX Runtime. MemTrunk sets `ORT_DISABLE_TELEMETRY=1` before the library loads.

See [What leaves your machine](how-it-works.md#what-leaves-your-machine). In remote mode
(`hooks install --url`), the hooks and the MCP server send your turns to the URL that you give.

## Do I need an API key?

Capture and recall need no key. The one-time model download needs network access and no key. Two cases need a key:

- Consolidation into digests needs the key `MEMORY_SUMMARIZER_API_KEY`. Without it, memory keeps raw turns and writes no digest. See [What leaves your machine](how-it-works.md#what-leaves-your-machine).
- A client that connects to a running HTTP service needs a service API key. The command `keys create` mints it and prints it once. See [Integrations](integrations.md#mcp-over-http).

## Does recall work without the embedding model?

Yes, but it matches words only. When the model is not in the cache, the hook runs lexical search.
A later `capture-turn` hook gives a vector to turns that have none. See
[The lexical fallback](how-it-works.md#the-lexical-fallback).

## Which clients does MemTrunk support?

Claude Code and Gemini CLI get automatic recall and capture through hooks. Codex CLI gets automatic
capture and the MCP tool `memory_recall`. Cursor gets the MCP server only. Any other MCP client can
run `memtrunk mcp` as a stdio server. See [Integrations](integrations.md).

## Why does a recall sometimes add nothing?

The relevance gate keeps a row only when its score reaches a threshold. The count of kept rows can
be zero. Then the recall hook adds nothing to the prompt. `memtrunk status` prints one line about the
gate. See [The relevance gate](relevance-gate.md).

## How is MemTrunk different from other memory tools?

MemTrunk makes no LLM call when it captures a turn, ships no reranker by default and keeps its data
in one SQLite file or in PostgreSQL. The comparison table names the sources and the date of each
number. The systems use different readers, judges and harnesses, so read the table as orders of
magnitude and not as a leaderboard. See
[Comparison with other systems](comparison.md).

## Is there a hosted version?

MemTrunk Proxy is a separate closed product at [memtrunk.com](https://www.memtrunk.com). Nothing in
this repository needs it. See [MemTrunk Proxy](../README.md#memtrunk-proxy).

This repository ships no hosted service. The hooks and the MCP server can still point at a hosted
service with `--url`, for example `memtrunk hooks install --client claude-code --url URL`. The key
comes from the variable `MEMTRUNK_MEMORY_KEY`, and the install never writes it. See
[Use memory from a hosted service](integrations.md#use-memory-from-a-hosted-service).

The Proxy is a unified model proxy and admin console for Claude Code, Codex CLI and Gemini CLI. It
adds these features to the memory in this repository:

- **A request path with no client hooks.** It sits in the `ANTHROPIC_BASE_URL` / `OPENAI_BASE_URL`
  request path of Claude Code, Codex CLI and Gemini CLI. It captures turns, runs the server-side
  `<memory_search>` evidence loop and injects `<recalled_memory>` in a way that is safe for the prompt
  cache. The context of the agent carries no memory tool definitions.
- **Provider keys and routing.** It holds the provider keys and routes requests.
- **Account pooling.** It pools accounts.
- **Usage and telemetry.** It records usage and telemetry.
- **Request logs, audit and system health.** It keeps request logs and an audit trail. It shows the
  health of the system.
- **Organization and team admin.** It manages organizations and teams in an admin console.

| | Self-hosted MCP and CLI hooks (this repository) | MemTrunk Proxy |
|--|--|--|
| How memory reaches the agent | Hooks capture and recall around each prompt on Claude Code and Gemini CLI. MCP tools serve each client. | A transparent proxy in the request path. Nothing to install in the agent. |
| Setup | `memtrunk hooks install --client ...` | Point `ANTHROPIC_BASE_URL` / `OPENAI_BASE_URL` at the proxy |
| Where it runs | Your machine or your own server | [memtrunk.com](https://www.memtrunk.com) |

## How much memory does MemTrunk use in the background?

The warm service holds about 550 to 590 MB while it runs. It exits after 30 minutes without a hook
call. Set `MEMORY_LOCAL_SERVICE_IDLE_MINUTES=0` to turn it off, or run `memtrunk service stop`. See
[The warm service](how-it-works.md#the-warm-service).

## Where does MemTrunk store my data?

The database is `~/.memtrunk/memtrunk.db`, and the model cache is `~/.memtrunk/models`. Older
versions wrote to `./data`. See [Where the data lives](how-it-works.md#where-the-data-lives) and
[Upgrade notes](upgrading.md).

## Something does not work. Where do I look?

Read [Troubleshooting](troubleshooting.md). Run `memtrunk status` first, because it prints which
recall is live and why.
