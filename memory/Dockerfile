# syntax=docker/dockerfile:1
# MemTrunk memory: the standalone memory service as its own independently-built image. It serves
# the /v1 API, /mcp and /healthz, and runs the background workers (enrichment, consolidation, ...)
# per MEMORY_ROLE, against its own database. It holds no code or secrets of any other service:
# compose gives this container an explicit environment.
#
# Same supply-chain posture as the embedder image: hash-verified third-party deps from the
# lockfile, then the local package with --no-deps (everything it needs is already installed and
# verified above). pip check guards the --no-deps install against a pyproject dep added without a
# lock regen, which would otherwise ship an image that fails on import.
#
# The base image below is not pinned by digest, so its floating tag can be repointed. A release
# pins it.

FROM python:3.14-slim AS runtime
WORKDIR /app
# The lockfile is copied alone, ahead of the source. A source-only change then keeps
# the dependency layer cached.
COPY requirements.lock /app/requirements.lock
RUN pip install --no-cache-dir --require-hashes -r /app/requirements.lock
COPY . /app/
RUN pip install --no-cache-dir --no-deps -e /app \
    && pip check

# Unprivileged. The service keeps no state on disk, so there is no volume to own.
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app

ENV HOST=0.0.0.0
EXPOSE 8084

# /healthz answers 200 whenever the process is up and its database answers; "degraded" in the
# body is for dashboards, not for restarts. start-period covers the lifespan warm-up.
HEALTHCHECK --interval=10s --timeout=3s --start-period=40s --retries=5 \
    CMD ["python", "-c", "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/healthz' % (os.environ.get('MEMORY_SERVICE_PORT') or '8084'), timeout=2)"]

USER app
CMD ["python", "-m", "memtrunk_memory"]
