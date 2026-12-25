# Run the services

This page shows how to run the memory service and the embedder yourself, with or without Docker Compose. It is for an operator who runs the services apart from the coding CLI.

The `memtrunk` install also gives you two services that you can run apart from your coding CLI.

| Service | Package | Command | Default port | Purpose |
|---------|---------|---------|--------------|---------|
| Memory | `memtrunk_memory` (`memory/`) | `memtrunk-memory` | `8084` | Capture inbox, enrichment, hybrid recall, injection, consolidation, a REST API under `/v1/*` and an MCP server at `POST /mcp` |
| Embedder | `embedder_service` (`embedder/`) | `memtrunk-embedder` | `8082` | ONNX embedding and reranking behind `/embed`, `/rerank` and `/healthz` |

The memory service calls the embedder over HTTP, so the embedder can run on another machine. Memory
keeps its own database and Alembic history. Both services have no TLS. Both bind to
`127.0.0.1` by default, so only the local machine reaches them. See
[Reach a service from another machine](#reach-a-service-from-another-machine) to change that.

## Contents

- [1. Start the embedder](#1-start-the-embedder)
- [2. Choose a database and migrate](#2-choose-a-database-and-migrate)
- [3. Run the memory service](#3-run-the-memory-service)
- [4. Mint an API key and connect a client](#4-mint-an-api-key-and-connect-a-client)
- [Docker Compose](#docker-compose)
- [Reach a service from another machine](#reach-a-service-from-another-machine)

## 1. Start the embedder

```bash
memtrunk-embedder
```

The command starts a server on port 8082 and downloads the ONNX embedding model on first start.
Settings are environment variables, for example `EMBEDDER_SERVICE_PORT`, `MEMORY_EMBEDDING_MODEL`,
`MEMORY_RERANKER_MODEL` and `MEMORY_EMBEDDER_AUTH_TOKEN`.
See [embedder/README.md](../embedder/README.md).
`FASTEMBED_CACHE_PATH` sets the model cache.

## 2. Choose a database and migrate

With no database variable set, the memory service uses SQLite at `./data/memtrunk.db`.
`MEMTRUNK_CONFIG_DIR` moves the directory. PostgreSQL with the `pgvector` extension is the
production choice.

```bash
export MEMORY_DATABASE_URL='postgresql+asyncpg://memtrunk:<password>@localhost:5432/memtrunk_memory'
export MEMORY_EMBEDDER_URL=http://127.0.0.1:8082
memtrunk-memory db upgrade
memtrunk-memory db current
```

Behind PgBouncer, also set `MEMORY_DATABASE_DIRECT_URL` to a direct connection. On SQLite,
`db upgrade` creates the tables. On PostgreSQL it creates the database when it is missing and runs
Alembic.

## 3. Run the memory service

```bash
memtrunk-memory
curl http://127.0.0.1:8084/healthz
```

`MEMORY_ROLE` is `api`, `worker` or `all` (the default). The server runs as one process. The file
[memory/.env.example](../memory/.env.example) lists the memory settings. The file
[.env.example](../.env.example) holds the Docker Compose keys.

On PostgreSQL an erase reaches the saved recall blocks of each process that serves the API. On
SQLite it clears them only in the process that runs it. See
[Saved recall blocks and erases](../memory/README.md#saved-recall-blocks-and-erases).

These settings have a full rule in [memory/README.md](../memory/README.md):

- `MEMORY_EMBEDDING_CACHE_PATH` is empty by default, which leaves the cache off. It names one SQLite
  file that caches vectors of the `local` provider. The file keeps vectors that derive from text.
  The user purge does not delete it. See [Configuration](../memory/README.md#configuration).
- `consolidationLookahead` is 1 by default. It lets the digest calls of one user overlap during
  consolidation. A value above 1 stores what a run stores that handles the sessions of a user one
  after another in claim order. A value of 1 does this only with `consolidationMaxConcurrency` set
  to 1. A value above 1 can cost a few more calls, because a dropped early call is paid. The host
  accepts values from 1 to 8. See
  [Local consolidation](../memory/README.md#local-consolidation).
- `consolidationMaxChunksPerRun` is 12 by default, from 0 to 100. It bounds the model calls of one
  digest run. 0 is no limit. A longer session takes several runs.
- `consolidationDeadReviveMax` is 5 by default, from 0 to 50, and 0 turns it off.
  `consolidationDeadReviveBackoffSec` is 3600 by default, from 60 to 86400. A dead job gets later
  chances with them.
- With consolidation on, `memoryRetentionDays` also expires the turns of a project with Deep memory
  off. See [The digest queue](../memory/README.md#the-digest-queue).

## 4. Mint an API key and connect a client

Each MCP client of a running service needs a per-user API key. The command prints the key once.

```bash
memtrunk-memory keys create --user-id alice --scope mcp
memtrunk-memory keys list
memtrunk-memory keys revoke <key-id>
```

`--scope ingest` also lets a key call `POST /v1/ingest`. The `/v1/*` routes and `/metrics` accept
`Authorization: Bearer <MEMORY_SERVICE_AUTH_TOKEN>`. `POST /mcp` also accepts a service API key.

Point the client at `http://127.0.0.1:8084/mcp` and send the key as a bearer token.

**Claude Code**

```bash
claude mcp add --transport http memtrunk http://127.0.0.1:8084/mcp \
  --header "Authorization: Bearer <key>"
```

**Cursor** (`~/.cursor/mcp.json`)

```json
{
  "mcpServers": {
    "memtrunk": {
      "url": "http://127.0.0.1:8084/mcp",
      "headers": { "Authorization": "Bearer <key>" }
    }
  }
}
```

**Codex CLI** (`~/.codex/config.toml`)

```toml
[mcp_servers.memtrunk]
url = "http://127.0.0.1:8084/mcp"
bearer_token_env_var = "MEMTRUNK_API_KEY"
```

Export `MEMTRUNK_API_KEY=<key>` in the shell that starts Codex. Client config formats change between
releases. If a snippet no longer matches, supply the URL, the `Authorization: Bearer <key>` header
and the Streamable HTTP transport.

To wire the hooks and the MCP server of a client to your service, use the remote install. The URL
must use `https`, except for a loopback host. Put a reverse proxy with TLS in front of a service on
another machine, as in [Reach a service from another machine](#reach-a-service-from-another-machine).

```bash
memtrunk hooks install --client claude-code --url http://127.0.0.1:8084
export MEMTRUNK_MEMORY_KEY="<key>"
```

The install never writes the key. Export it in the shell that starts the agent. See
[Remote mode for each client](integrations.md#remote-mode-for-each-client). A hosted service has the
same interface. See [Use memory from a hosted service](integrations.md#use-memory-from-a-hosted-service).

## Docker Compose

`docker-compose.yml` runs PostgreSQL with pgvector, the embedder and the memory service as one
stack. The memory container migrates its database before it starts.

```bash
cp .env.example .env         # then set POSTGRES_PASSWORD (required)
docker compose up -d --build
curl http://127.0.0.1:8084/healthz
docker compose exec memtrunk-memory python -m memtrunk_memory keys create --user-id alice --scope mcp
```

The first start downloads the embedding model into the `embedder-model-cache` volume. The embedder
downloads the reranker model only when `MEMORY_RERANKER_PROVIDER=onnx` is set.

On the first start, the embedder downloads and loads its models before it answers. The memory service
waits until the embedder is healthy. Compose allows about 10 minutes for the load. If it takes
longer, `docker compose up` fails because `memtrunk-embedder` is unhealthy. In that case:

1. Run `docker compose logs memtrunk-embedder` and look for an error.
2. If the log shows an error, correct its cause. Then run
   `docker compose up -d --force-recreate memtrunk-embedder`. If the log shows no error, do the
   checks below this list.
3. Wait until `docker compose ps` shows `memtrunk-embedder` as `healthy`.
4. Run `docker compose up -d` again.

A load that fails can leave the embedder running and unhealthy. Then `docker compose up` reports it
only after the same wait, and the log holds the error.

If the log shows no error, run `docker compose ps`. If `memtrunk-embedder` is `healthy`, do step 4.
If it is not, check for restarts and then for a download:

- Run `docker inspect --format '{{.RestartCount}}' $(docker compose ps -a -q memtrunk-embedder)`
  two times, about 10 minutes apart. If the number rises, the embedder still restarts. A lack of
  memory is one possible cause, but nobody tested it with the embedder. If Docker or the host is low
  on memory, give it more. In all cases, recreate the embedder. Skip the next two checks, because
  `docker compose exec` can fail during a restart.
- If the number does not rise, run `docker compose exec memtrunk-embedder du -sk /data/model-cache`
  two times, a few minutes apart. If the size grows, the download still runs. Wait, then do these
  checks again.
- If the size does not grow, the model can still load. Wait a few minutes and run
  `docker compose ps`. If `memtrunk-embedder` is `healthy`, do step 4. If it is not, recreate the
  embedder.

To recreate the embedder, run `docker compose up -d --force-recreate memtrunk-embedder`. This does
not delete the `embedder-model-cache` volume. Wait up to 10 minutes for `healthy`, then do step 4.
If it stays unhealthy, do these checks again. If they do not solve the problem,
[open an issue](troubleshooting.md#nothing-here-helps).

Published ports come from `MEMORY_SERVICE_PORT` (default `8084`) and `EMBEDDER_SERVICE_PORT` (default
`8082`). Set `MEMORY_SERVICE_AUTH_TOKEN` to protect `/v1/*` and `/metrics`. Set
`MEMORY_ENDPOINT_ENCRYPTION_KEY` (a Fernet key) to let users store LLM endpoint credentials.

Inside the containers both services bind to `0.0.0.0`, because `docker-compose.yml` and the images
set `HOST=0.0.0.0`. The stack publishes both ports on the host loopback address `127.0.0.1` by
default. Set `MEMTRUNK_PUBLISH_ADDRESS=0.0.0.0` in `.env` to publish the memory port on all host
interfaces. The embedder port always stays on `127.0.0.1`, because compose sets no auth token for the
embedder. The memory container reaches the embedder over the compose network.

## Reach a service from another machine

By default each service accepts connections from the local machine only. Do these steps to change that.

1. Set `HOST=0.0.0.0` for the service, or pass `--host 0.0.0.0` to `memtrunk mcp --http`. With
   Docker Compose, set `MEMTRUNK_PUBLISH_ADDRESS=0.0.0.0` instead. The variable opens the memory port
   only. The memory container reaches the embedder over the compose network, so other machines need only
   the memory port. Compose keeps the embedder port on `127.0.0.1`.
2. Protect the memory service. Set `MEMORY_SERVICE_AUTH_TOKEN` for `/v1/*` and `/metrics`. Mint an API
   key for each MCP client, as in section 4.
3. Protect an embedder that you run outside Compose. Set `MEMORY_EMBEDDER_AUTH_TOKEN` on the embedder.
   Without it the embedder accepts every request. Set the same variable on the memory service, so that
   it sends the token.
4. Put a reverse proxy with TLS in front of each service. Neither service has TLS.
