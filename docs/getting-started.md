# Get started

This page shows how to install MemTrunk, wire it into your coding CLI and check that it works. It is for a developer who sets up MemTrunk for the first time. The
root [README](../README.md) holds the three-command quickstart.

MemTrunk needs Python 3.12 or newer and [`uv`](https://docs.astral.sh/uv/). The package `memtrunk`
is on [PyPI](https://pypi.org/project/memtrunk/).

## Contents

- [Install and wire your CLI](#install-and-wire-your-cli)
- [First use](#first-use)
- [More install options](#more-install-options)
- [Hosted memory for Claude Code](#hosted-memory-for-claude-code)
- [What you get](#what-you-get)

## Install and wire your CLI

1. Install the `memtrunk` command.

   ```bash
   uv tool install --compile-bytecode memtrunk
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

- To run the code of the repository before the next release, install from GitHub:
  `uv tool install --compile-bytecode "git+https://github.com/pythonlessons/memtrunk.git"`. Or clone
  the repository and run `uv tool install --compile-bytecode ./memtrunk`.
- `--compile-bytecode` moves a one-time compile cost from your first hook to the install.
- The install writes the command `memtrunk` into your client files. Keep `memtrunk` on your `PATH`.
  `uv tool install` puts it in the uv tool directory. Run `uv tool update-shell` when
  `memtrunk --help` is not found. To use another executable, pass `--command EXECUTABLE`.
- Replace `claude-code` with `cursor`, `codex` or `gemini` for another client.
- `hooks install` writes to the current project by default. `--scope user` writes to your home
  directory. `--dry-run` prints the result and writes nothing. `hooks install` merges an existing
  config file and never overwrites it.

To wire every project at once, run `memtrunk hooks install --client claude-code --scope user`.

## Hosted memory for Claude Code

To keep memory in a service instead of a local database, install in remote mode. Pass the service
URL with `--url`. The example uses the hosted service of MemTrunk Proxy, a separate closed product.
For a service that you run yourself, use the URL of your service.

```bash
cd /path/to/your/project
memtrunk hooks install --client claude-code --url https://www.memtrunk.com
export MEMTRUNK_MEMORY_KEY="<your proxy key>"
```

The install never writes the key. The hooks and the MCP entry read it from the variable
`MEMTRUNK_MEMORY_KEY` when they run. Export the key in the shell that starts the agent. A key that
you export in another shell does not reach the agent. `hooks install` refuses `--key` and exits
with status 2.

What the install does in remote mode:

- Every hook command and the MCP entry get `--url URL`. They get no `--data-dir`.
- The install needs no local database and no embedding model. It skips the model download and
  never looks for older local data.
- A URL must use `https`. A loopback host (`localhost`, `127.0.0.1`, `::1`) can use `http`.
  The URL holds no user name, password, query or fragment.
- A second install with the same URL changes nothing. A new URL, or a switch between local and
  remote mode, replaces only the entries that memtrunk wrote.
- The environment variable `MEMTRUNK_MEMORY_URL` does not select remote mode for `hooks install`.
  Pass `--url`.

The install prints one line for each file that it writes, then these lines. The paths depend on
your project.

```text
hooks install: remote mode, service https://www.memtrunk.com
hooks install: wrote <project>/.claude/settings.json
hooks install: wrote <project>/.mcp.json
hooks install: Claude Code asks you to approve the project server memtrunk in <project>/.mcp.json at its next start
hooks install: remote mode needs no local database and no embedding model, so the model download is skipped.
hooks install: export MEMTRUNK_MEMORY_KEY in the environment where the agent starts. The hooks and the MCP entry read the key from that variable. The key is never written to a file.
hooks install: MEMTRUNK_MEMORY_KEY is not set in this shell.
```

The last line appears only when the variable is not set in the shell that runs the install. When one
of the base URL variables of the agent names the same service, the install adds a warning and still
finishes. See [One memory source for each session](integrations.md#one-memory-source-for-each-session).

To switch back to local mode, run the install again without `--url`. The install then writes
`--data-dir` into the commands, replaces the remote entries and fetches the model, unless you pass
`--no-model-download`. `--url` and
`--data-dir` exclude each other. The command stops with exit status 2 when you pass both.

Codex CLI has no recall hook. In remote mode it still captures each turn with `notify`, and the
model can call the MCP tool `memory_recall`. Codex CLI, Gemini CLI and Cursor list the key variable
by name in their MCP entry. See [Integrations](integrations.md#remote-mode-for-each-client).

The tests of the install use a stub service. We did not test the steps above against the hosted
service or against a live Claude Code client.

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
