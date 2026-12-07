# Get started

This page shows how to install MemTrunk, wire it into your coding CLI and check that it works. It is for a developer who sets up MemTrunk for the first time. The
root [README](../README.md) holds the four-command quickstart.

MemTrunk needs Python 3.12 or newer and [`uv`](https://docs.astral.sh/uv/). The project has no version
on a package index yet, so you install it from a clone.

## Contents

- [Install and wire your CLI](#install-and-wire-your-cli)
- [First use](#first-use)
- [More install options](#more-install-options)
- [What you get](#what-you-get)

## Install and wire your CLI

1. Install the `memtrunk` command.

   ```bash
   git clone https://github.com/pythonlessons/memtrunk.git
   uv tool install --compile-bytecode ./memtrunk
   ```

2. Wire MemTrunk into your coding CLI. Run this command in your project directory.

   ```bash
   cd /path/to/your/project
   memtrunk hooks install --client claude-code
   ```

   The command writes the recall and capture hooks and the MCP server entry. It also fetches the
   embedding model once. See [First use](#first-use) for the size and the place.
   To run the command from another directory, pass `--target-dir /path/to/your/project`.

3. Connect the MCP server. In Claude Code, start the client and approve the project server `memtrunk`
   when it asks. The server entry is in `.mcp.json` of your project. For another client, see
   [the client table](integrations.md#what-you-get-for-each-client).

4. Work as usual. The next prompt recalls what earlier turns stored. Each project keeps its own memory.
   Recall in one project does not return turns that another project stored.

5. Check the state.

   ```bash
   memtrunk status
   ```

   The command prints which recall is live and why. Before the first captured turn, it prints
   `no database at ...` and exits with status 1.

## First use

- **Model download.** The install fetches the embedding model once from huggingface.co. The model is
  `hotchpotch/bekko-embedding-v1-a25m-quint8` (about 158 MB). A hook never downloads anything.
  `--no-model-download` skips the fetch, and `memtrunk model fetch` does it later.
- **Model place.** The model cache is `~/.memtrunk/models`. `MEMORY_LOCAL_EMBEDDER_CACHE_DIR` moves it and
  must be an absolute path.
- **Data directory.** The database is `~/.memtrunk/memtrunk.db`. Pass `--data-dir DIR` to
  `hooks install` to use another directory.
- **Offline.** Set `HF_HUB_OFFLINE=1` to stop all downloads. Without the model, recall matches words
  only. See [The lexical fallback](how-it-works.md#the-lexical-fallback). Set `HF_ENDPOINT` to use a mirror.
- **Warm service (on by default).** After the first `recall` or `capture-turn` hook call, MemTrunk
  starts a background process that keeps the embedding model in memory. Later hook calls take tens
  of milliseconds and no longer load the model. The process uses about 550 to 590 MB of memory while
  it runs. Its load peak is between 720 and 815 MB. It exits after 30 minutes without a hook call.
  Set `MEMORY_LOCAL_SERVICE_IDLE_MINUTES=0` to turn it off. `memtrunk status` shows it and
  `memtrunk service stop` ends it. See [The warm service](how-it-works.md#the-warm-service).

## More install options

- With access to the repository, this one command replaces the clone and the first install line:
  `uv tool install --compile-bytecode "git+https://github.com/pythonlessons/memtrunk.git"`.
- `--compile-bytecode` moves a one-time compile cost from your first hook to the install.
- The install writes the command `memtrunk` into your client files. Keep `memtrunk` on your `PATH`.
  `uv tool install` puts it in the uv tool directory. Run `uv tool update-shell` when
  `memtrunk --help` is not found. To use another executable, pass `--command EXECUTABLE`.
- Replace `claude-code` with `cursor`, `codex` or `gemini` for another client.
- `hooks install` writes to the current project by default. `--scope user` writes to your home
  directory. `--dry-run` prints the result and writes nothing. `hooks install` merges an existing
  config file and never overwrites it.

To wire every project at once, run `memtrunk hooks install --client claude-code --scope user`.

## What you get

- **Dense and lexical recall with no service and no reranker.** With the model in the cache, recall
  finds a stored turn even when your prompt shares no word with it. Without the model, recall
  matches words only. The engine fuses both searches with RRF in one SQLite file.
- **One data directory.** The hooks and the MCP server that `hooks install` writes open the same
  database in `~/.memtrunk`. `memtrunk status` reads `~/.memtrunk` by default too. When you run
  `memtrunk mcp` by hand, pass `--data-dir ~/.memtrunk`. When you run `memtrunk db upgrade` or
  `memtrunk keys` by hand, set `MEMTRUNK_CONFIG_DIR=~/.memtrunk`. The default of these three
  commands is `./data`.
- **An MCP server with seven tools.** `memtrunk mcp` serves them over stdio. The page
  [Integrations](integrations.md#the-seven-mcp-tools) lists the tools.
- **Four supported clients.** Claude Code and Gemini CLI get automatic recall and capture. Codex CLI
  gets automatic capture. Cursor gets the MCP server only. Any other MCP client can run
  `memtrunk mcp` as a stdio server.
- **One download.** The install fetches the embedding model once, from huggingface.co. The model is
  `hotchpotch/bekko-embedding-v1-a25m-quint8` (384 dimensions, MIT license, about 158 MB).
  `--no-model-download` skips the fetch, and `memtrunk model fetch` does it later. A hook never
  downloads anything.
- **A state check.** `memtrunk status` tells you which recall is live and why. It loads no model,
  downloads nothing and never creates a database.

The page [Integrations](integrations.md) shows the files that the install writes for each client.
The page [Run the services](self-hosting.md) shows how to run the memory service and the embedder
yourself.
