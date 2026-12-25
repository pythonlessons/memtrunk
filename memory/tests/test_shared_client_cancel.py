"""An abandoned answer must not stall a later call on the shared client.

The local server offers ``h2`` and ``http/1.1`` by ALPN, so the client chooses the protocol. It
sends the first bytes of an answer and holds the rest until the caller gave up.

Over HTTP/2, httpcore keeps the connection for later calls after a cancel. It never returns the
receive window of the bytes that nobody reads. After about 16 MiB of such bytes, no answer body can
arrive on that connection.
"""

from __future__ import annotations

import asyncio
import datetime
import ipaddress
import ssl
from collections.abc import AsyncIterator, Coroutine
from pathlib import Path
from typing import Any

import h2.config
import h2.connection
import h2.events
import httpx
import pytest
import pytest_asyncio
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from memtrunk_memory.shared.platform import http as memory_http

FIRST_PART = b"x" * 16
HELD_PART = b"x" * (4 * 1024 * 1024)
# 5 held parts are 20 MiB. The connection receive window of httpcore is 65535 + 2**24 bytes.
ABANDONED_CALLS = 5
WAIT_SEC = 20.0


def _write_certificates(folder: Path) -> tuple[Path, Path, Path]:
    """Write a test CA, a server certificate for 127.0.0.1 and its key. Return the 3 paths."""
    now, day = datetime.datetime.now(datetime.UTC), datetime.timedelta(days=1)
    ca_key, key = ec.generate_private_key(ec.SECP256R1()), ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test ca")])

    def certificate(name: x509.Name, public_key: ec.EllipticCurvePublicKey) -> Any:
        builder = x509.CertificateBuilder().subject_name(name).issuer_name(ca_name)
        builder = builder.public_key(public_key).serial_number(x509.random_serial_number())
        return builder.not_valid_before(now - day).not_valid_after(now + day)

    usage = dict.fromkeys(
        (
            "digital_signature",
            "content_commitment",
            "key_encipherment",
            "data_encipherment",
            "key_agreement",
            "crl_sign",
            "encipher_only",
            "decipher_only",
        ),
        False,
    )
    ca = (
        certificate(ca_name, ca_key.public_key())
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(x509.KeyUsage(key_cert_sign=True, **usage), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), False)
        .sign(ca_key, hashes.SHA256())
    )
    address = x509.IPAddress(ipaddress.ip_address("127.0.0.1"))
    issuer_id = x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key())
    leaf = (
        certificate(x509.Name([]), key.public_key())
        .add_extension(x509.SubjectAlternativeName([address]), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .add_extension(issuer_id, critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    ca_path, cert_path, key_path = folder / "ca.pem", folder / "server.pem", folder / "server.key"
    ca_path.write_bytes(ca.public_bytes(serialization.Encoding.PEM))
    cert_path.write_bytes(leaf.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return ca_path, cert_path, key_path


class _Server:
    """``/held`` answers in 2 parts and waits between them. Each other path answers at once.

    For each held answer, ``holds`` gets the event that releases the second part."""

    def __init__(self) -> None:
        self.holds: asyncio.Queue[asyncio.Event] = asyncio.Queue()
        self.url = ""
        self._listener: asyncio.Server | None = None
        self._connections: dict[asyncio.StreamWriter, asyncio.Task[Any]] = {}
        self._answers: set[asyncio.Task[None]] = set()

    async def start(self, context: ssl.SSLContext) -> None:
        self._listener = await asyncio.start_server(self._serve, "127.0.0.1", 0, ssl=context)
        self.url = f"https://127.0.0.1:{self._listener.sockets[0].getsockname()[1]}"

    async def stop(self) -> None:
        assert self._listener is not None
        self._listener.close()
        for task in self._answers:
            task.cancel()
        for writer in self._connections:
            writer.transport.abort()
        await asyncio.gather(*self._answers, *self._connections.values(), return_exceptions=True)
        await self._listener.wait_closed()

    def _answer(self, answer: Coroutine[Any, Any, None]) -> None:
        self._answers.add(asyncio.create_task(answer))

    async def _hold(self) -> None:
        release = asyncio.Event()
        self.holds.put_nowait(release)
        await release.wait()

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        self._connections[writer] = task
        protocol = writer.get_extra_info("ssl_object").selected_alpn_protocol()
        serve = self._serve_h2 if protocol == "h2" else self._serve_h1
        try:
            await serve(reader, writer)
        except (ConnectionError, ssl.SSLError, asyncio.IncompleteReadError):
            pass  # The client closed the connection.

    async def _serve_h1(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        while True:
            head = await reader.readuntil(b"\r\n\r\n")
            self._answer(self._answer_h1(writer, held=head.split(b" ", 2)[1] == b"/held"))

    async def _answer_h1(self, writer: asyncio.StreamWriter, *, held: bool) -> None:
        first, rest = (FIRST_PART, HELD_PART) if held else (b"ok", b"")
        length = len(first) + len(rest)
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n%s" % (length, first))
        if held:
            await self._hold()
            if not writer.is_closing():
                writer.write(rest)

    async def _serve_h2(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        conn = h2.connection.H2Connection(h2.config.H2Configuration(client_side=False))
        conn.initiate_connection()
        writer.write(conn.data_to_send())
        window_opened = asyncio.Event()
        while data := await reader.read(65536):
            for event in conn.receive_data(data):
                if isinstance(event, h2.events.RequestReceived):
                    held = dict(event.headers or [])[b":path"] == b"/held"
                    answer = self._answer_h2(conn, writer, window_opened, event.stream_id, held)
                    self._answer(answer)
                elif isinstance(event, h2.events.WindowUpdated | h2.events.RemoteSettingsChanged):
                    window_opened.set()
            writer.write(conn.data_to_send())

    async def _answer_h2(
        self,
        conn: h2.connection.H2Connection,
        writer: asyncio.StreamWriter,
        window_opened: asyncio.Event,
        stream_id: int,
        held: bool,
    ) -> None:
        async def send(part: bytes) -> None:
            view = memoryview(part)
            while view:
                window = conn.local_flow_control_window(stream_id)
                if not (size := min(window, conn.max_outbound_frame_size, len(view))):
                    window_opened.clear()
                    await window_opened.wait()
                    continue
                conn.send_data(stream_id, view[:size])
                writer.write(conn.data_to_send())
                view = view[size:]

        conn.send_headers(stream_id, [(":status", "200")])
        writer.write(conn.data_to_send())
        await send(FIRST_PART if held else b"ok")
        if held:
            await self._hold()
            await send(HELD_PART)
        conn.end_stream(stream_id)
        writer.write(conn.data_to_send())


@pytest_asyncio.fixture
async def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_Server]:
    """A local TLS server that the shared clients trust and reach without a proxy."""
    ca_path, cert_path, key_path = _write_certificates(tmp_path)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    monkeypatch.setenv("SSL_CERT_FILE", str(ca_path))
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert_path, key_path)
    context.set_alpn_protocols(["h2", "http/1.1"])
    running = _Server()
    await running.start(context)
    yield running
    await memory_http.aclose_http_clients()
    await running.stop()


async def _cancel_the_task(client: httpx.AsyncClient, url: str) -> None:
    """Cancel the calling task after the first bytes of the body arrived."""
    arrived = asyncio.Event()

    async def read() -> None:
        async with client.stream("GET", url) as response:
            async for _chunk in response.aiter_raw():
                arrived.set()

    task = asyncio.create_task(read())
    await asyncio.wait_for(arrived.wait(), WAIT_SEC)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def _let_the_read_time_out(client: httpx.AsyncClient, url: str) -> None:
    with pytest.raises(httpx.ReadTimeout):
        await client.get(url, timeout=httpx.Timeout(WAIT_SEC, read=0.5))


async def test_the_server_gives_http2_to_a_client_that_asks_for_it(server: _Server) -> None:
    async with httpx.AsyncClient(http2=True) as client:
        response = await client.get(f"{server.url}/ok", timeout=WAIT_SEC)

    assert (response.http_version, response.text) == ("HTTP/2", "ok")


@pytest.mark.parametrize("give_up", [_cancel_the_task, _let_the_read_time_out])
async def test_a_later_call_works_after_abandoned_answers(server: _Server, give_up: Any) -> None:
    client = memory_http.get_http_client()
    for _ in range(ABANDONED_CALLS):
        await give_up(client, f"{server.url}/held")
        (await asyncio.wait_for(server.holds.get(), WAIT_SEC)).set()

    response = await client.get(f"{server.url}/ok", timeout=httpx.Timeout(WAIT_SEC, read=5.0))

    assert (response.http_version, response.text) == ("HTTP/1.1", "ok")
