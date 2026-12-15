# Security policy

This file says how to report a vulnerability in MemTrunk and what the project covers. It is for security researchers and for people who run MemTrunk.

## Contents

- [Report a vulnerability](#report-a-vulnerability)
- [Supported versions](#supported-versions)
- [Default network exposure](#default-network-exposure)
- [Scope](#scope)
- [Secrets](#secrets)

## Report a vulnerability

Use GitHub private vulnerability reporting. Open the Security tab of this repository and select "Report a vulnerability".

Do not open a public issue or a public pull request for a vulnerability.

You can also send a vulnerability report by email to pythonlessons0@gmail.com. This address is the direct security contact. Do not put exploit details in a public place.

Include these details in your report:

- The affected component and version.
- The steps that reproduce the problem.
- The impact that you expect.

## Supported versions

Only the latest release receives security fixes. [CHANGELOG.md](CHANGELOG.md) lists the releases, and the latest one is on [PyPI](https://pypi.org/project/memtrunk/).

## Default network exposure

Both services bind to the loopback address `127.0.0.1` by default, so only the local machine reaches them. Neither service has TLS. See [Run the services](docs/self-hosting.md) for the setup.

| Component | Default bind | Default port | Where the code sets it |
|-----------|--------------|--------------|------------------------|
| Memory service (`python -m memtrunk_memory`) | `HOST`, else `127.0.0.1` | `MEMORY_SERVICE_PORT`, else `PORT`, else 8084 | `memory/memtrunk_memory/__main__.py` |
| Embedder service (`python -m embedder_service`) | `HOST`, else `127.0.0.1` | `EMBEDDER_SERVICE_PORT`, else 8082 | `embedder/embedder_service/__main__.py` and `config.py` |
| MCP server over HTTP (`memtrunk mcp --http`) | `--host`, else `HOST`, else `127.0.0.1` | `--port`, else the service port | the output of `memtrunk mcp --help` |
| MCP server over stdio (`memtrunk mcp`) | no network socket | none | not applicable |
| Hooks and MCP server in remote mode (`--url`) | no listener. They send requests to the URL that you give | the port of that URL | `memory/memtrunk_memory/hooks_cli.py` |

In remote mode, `memtrunk hook <name> --url URL` and `memtrunk mcp --url URL` send your turns and
your recall queries to `URL`. They send the key from the variable `MEMTRUNK_MEMORY_KEY` as an
`Authorization: Bearer` header. `hooks install --url` accepts `https`, or `http` for a loopback host
only. It rejects a URL with a user name, a password, a query or a fragment. `hooks install` never
writes the key into a client file and refuses `--key`. It writes the name of the variable only. Give
a URL only for a service that you trust.

The Docker images and `docker-compose.yml` set `HOST=0.0.0.0` inside the container. A loopback bind inside a
container cannot receive traffic from the compose network or from the published port.

`docker-compose.yml` publishes the memory service and the embedder on the host loopback address by default. The
mappings are `${MEMTRUNK_PUBLISH_ADDRESS:-127.0.0.1}:${MEMORY_SERVICE_PORT:-8084}:8084` and
`127.0.0.1:${EMBEDDER_SERVICE_PORT:-8082}:8082`. Set `MEMTRUNK_PUBLISH_ADDRESS=0.0.0.0` to publish the memory
service on all host interfaces. The variable does not change the embedder port. Compose sets no auth token for
the embedder, so an open embedder port would serve every request without a check. The memory container reaches the
embedder over the compose network. The `postgres` service publishes no port.

Before another machine can reach a service, set `HOST=0.0.0.0` (or pass `--host 0.0.0.0` to `memtrunk mcp --http`)
and put an auth token or a reverse proxy with TLS in front of it. See [Run the services](docs/self-hosting.md#reach-a-service-from-another-machine).

## Scope

These components are in scope:

- The memory service (`memtrunk_memory`).
- The embedder service (`embedder_service`).
- The MCP server.
- The hooks (`memtrunk hook` and `memtrunk hooks install`).

## Secrets

Secrets belong in `.env` only. `.env` is not tracked by git. Never commit a secret value, and never paste one into an issue, a pull request or a log excerpt.

If you find a secret value in this repository, report it as a vulnerability.
