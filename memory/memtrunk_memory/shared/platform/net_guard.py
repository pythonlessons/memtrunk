"""Outbound baseUrl SSRF guard — scheme allowlist + private/loopback/link-local/metadata
blocking + a DNS-rebind check, for the per-user summarizer's caller-supplied base URLs."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from urllib.parse import urlparse


def _is_unsafe_address(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """True for loopback/private/link-local/reserved/unspecified/multicast ranges."""
    return (
        addr.is_loopback
        or addr.is_private
        or addr.is_link_local
        or addr.is_reserved
        or addr.is_unspecified
        or addr.is_multicast
    )


def _unsafe_host_error(host: str) -> str:
    return f"baseUrl host {host!r} is a private/loopback/link-local address and is not allowed"


async def _resolve_and_check(host: str) -> str | None:
    """DNS-rebind guard: resolve *host* and reject if ANY returned address is unsafe.

    Resolution failure or timeout fails CLOSED: an unreachable or misbehaving resolver must not
    admit a host this check could not actually validate.
    """
    try:
        infos = await asyncio.wait_for(asyncio.to_thread(socket.getaddrinfo, host, None), timeout=5)
    except OSError:
        return f"baseUrl host {host!r} could not be resolved"
    for info in infos:
        try:
            resolved = ipaddress.ip_address(info[4][0])
        except ValueError:
            continue
        if _is_unsafe_address(resolved):
            return _unsafe_host_error(host)
    return None


async def validate_base_url(url: str | None, *, auth_enabled: bool) -> str | None:
    """Return an error string if url is unsafe, None if valid (or absent).

    Rejects: non-http(s) schemes; literal "localhost"; loopback, private, link-local, reserved,
    unspecified, and multicast literal IP addresses (covers IPv4-mapped IPv6 loopback such as
    ::ffff:127.0.0.1 and 0.0.0.0). In multi-tenant mode (``auth_enabled``) a hostname is
    additionally resolved and every returned address is checked against the same ranges — this
    narrows the DNS-rebind window at validation time but cannot fully close it (a TOCTOU gap
    remains between this check and the later upstream request); callers that forward untrusted
    content re-validate at use-time as the second layer. Single-user mode skips resolution
    entirely.
    """
    if not url:
        return None
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return f"baseUrl scheme must be http or https, got: {parsed.scheme!r}"
    host = parsed.hostname
    if not host:
        return "baseUrl must contain a valid host"
    if host.lower() == "localhost":
        return _unsafe_host_error(host)
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return await _resolve_and_check(host) if auth_enabled else None
    return _unsafe_host_error(host) if _is_unsafe_address(addr) else None
