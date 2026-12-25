"""Memory-owned shared httpx clients.

Never construct per-call clients; call ``get_http_client()`` instead. The host closes both
clients at shutdown through ``aclose_http_clients``.

Both clients use HTTP/1.1. Do not turn on HTTP/2. After a cancelled call, httpcore keeps an HTTP/2
connection and never returns the receive window of the unread bytes. After about 16 MiB of them,
later calls on that connection get no answer body and end in a read timeout. HTTP/1.1 closes the
connection of a cancelled call.
"""

from __future__ import annotations

import httpx

from ..settings import get_memory_settings

_client: httpx.AsyncClient | None = None
_single_attempt_client: httpx.AsyncClient | None = None


def get_http_client() -> httpx.AsyncClient:
    """The shared AsyncClient, created on first call with the ``MEMORY_HTTP_*_TIMEOUT_SEC``
    timeouts of that moment (a change needs a restart)."""
    global _client
    if _client is None:
        settings = get_memory_settings()
        _client = httpx.AsyncClient(
            limits=httpx.Limits(
                max_connections=100, max_keepalive_connections=20, keepalive_expiry=5.0
            ),
            timeout=httpx.Timeout(
                connect=settings.memory_http_connect_timeout_sec,
                read=settings.memory_http_read_timeout_sec,
                write=settings.memory_http_write_timeout_sec,
                pool=10.0,
            ),
            follow_redirects=True,
        )
    return _client


def get_single_attempt_client() -> httpx.AsyncClient:
    """Shared transport for strict loopback and generation, never redirects or retries."""
    global _single_attempt_client
    if _single_attempt_client is None:
        _single_attempt_client = httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(retries=0, trust_env=False),
            follow_redirects=False,
            trust_env=False,
            timeout=httpx.Timeout(connect=10.0, read=60.0, write=30.0, pool=10.0),
        )
    return _single_attempt_client


async def aclose_http_clients() -> None:
    """Close and discard both clients. Called from the host's shutdown."""
    global _client, _single_attempt_client
    clients, _client, _single_attempt_client = (_client, _single_attempt_client), None, None
    for client in clients:
        if client is not None:
            await client.aclose()
