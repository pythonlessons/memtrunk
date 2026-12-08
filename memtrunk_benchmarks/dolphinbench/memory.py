"""Memory layer of the DolphinBench runner: a synchronous facade over MemTrunk memory.

Each persona owns one throwaway SQLite store. Every operation goes through the public MCP tools
over the in-process transport, in the shape of the installed hooks: ``UserPromptSubmit`` recalls
with ``memory_recall``, and ``Stop`` captures the turn with ``memory_capture_turn`` and queues the
session with ``memory_consolidate``. ``freeze`` stores the finished store as one read-only file.
``frozen_view`` opens a private copy of that file for one test, with writes blocked in the
transport, and proves on exit that the frozen file did not change.

The module reads no configuration. The caller sets ``MEMORY_EMBEDDING_PROVIDER``,
``MEMORY_EMBEDDER_URL`` and the other ``MEMORY_*`` variables before the first call. The module sets
the three database variables of the open store and puts them back in ``close``.

Memory keeps one engine and one settings cache for the whole process, so the facade opens one
store at a time on one event loop that lives until ``close``. A switch between stores disposes the
engine and builds a new one. The facade is not thread-safe, and a caller inside a running event
loop cannot use it.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import re
import shutil
import sqlite3
import stat
import sys
import tempfile
from collections.abc import Awaitable, Callable, Coroutine, Iterator, Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, TypeVar

from memtrunk_memory.hooks_cli import (
    Transport,
    drain_local_enrichment,
    forget_summarizer_settings,
    local_memory,
    local_transport,
    unenriched_turns,
    use_local_engine_recall_defaults,
)

from memtrunk_benchmarks import _common

T = TypeVar("T")

PROJECT: Final = "/benchmarks/dolphinbench"
VIEW_TOOLS: Final = ("memory_recall", "memory_entities", "memory_graph")

_ENVIRONMENT_KEYS: Final = (
    "MEMTRUNK_CONFIG_DIR",
    "MEMORY_DATABASE_URL",
    "MEMORY_DATABASE_DIRECT_URL",
)
# _common.isolated_environment fixes this file name, so a store path and a view copy must use it.
_DATABASE_NAME: Final = "benchmark.db"
_PERSONA: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_MAX_TURN_BYTES: Final = 60_000
_INVALID_REQUEST: Final = -32600

_engine_owner: MemoryHarness | None = None


class MemoryHarnessError(Exception):
    """The memory layer cannot do what the caller asked. The message is safe to print."""


class MemoryToolError(MemoryHarnessError):
    """A public memory tool refused a call or failed."""


class FrozenMemoryMissing(MemoryHarnessError):
    """The frozen file of a persona does not exist."""


class FrozenMemoryChanged(MemoryHarnessError):
    """The frozen file of a persona differs from the file that ``freeze`` stored."""


@dataclass(frozen=True, slots=True)
class RecallResult:
    formatted: str
    items: tuple[dict[str, Any], ...]


def read_only_transport(send: Transport) -> Transport:
    """Wrap *send* so that only the tools of ``VIEW_TOOLS`` run and ``tools/list`` shows only them.

    A refused call gets a normal tool result with ``isError`` set, the shape that the memory tools
    use for a refusal, so the model can read why. The refused call never reaches *send*.
    """

    def refusal(payload: Mapping[str, Any], name: object) -> tuple[int, Any]:
        if "id" not in payload:
            return 202, None
        text = f"Tool {name!r} is not available: memory is frozen and read-only during a test."
        result = {"content": [{"type": "text", "text": text}], "isError": True}
        return 200, {"jsonrpc": "2.0", "id": payload["id"], "result": result}

    async def guarded(payload: Any) -> tuple[int, Any]:
        if isinstance(payload, list):
            error = {
                "code": _INVALID_REQUEST,
                "message": "Batch requests are not available",
            }
            return 200, {"jsonrpc": "2.0", "id": None, "error": error}
        if isinstance(payload, dict) and payload.get("method") == "tools/call":
            params = payload.get("params")
            name = params.get("name") if isinstance(params, dict) else None
            if name not in VIEW_TOOLS:
                return refusal(payload, name)
        status, reply = await send(payload)
        if (
            isinstance(payload, dict)
            and payload.get("method") == "tools/list"
            and isinstance(reply, dict)
            and isinstance(result := reply.get("result"), dict)
        ):
            tools = [tool for tool in result.get("tools", []) if tool["name"] in VIEW_TOOLS]
            reply = reply | {"result": result | {"tools": tools}}
        return status, reply

    return guarded


def _fingerprint(path: Path) -> tuple[int, str]:
    with path.open("rb") as handle:
        return path.stat().st_size, hashlib.file_digest(handle, "sha256").hexdigest()


def _integrity(path: Path) -> str:
    """The result of ``PRAGMA integrity_check``, read without a lock and without a side file."""
    uri = f"{path.resolve().as_uri()}?mode=ro&immutable=1"
    try:
        with contextlib.closing(sqlite3.connect(uri, uri=True)) as database:
            return database.execute("PRAGMA integrity_check").fetchone()[0]
    except sqlite3.DatabaseError as exc:
        return f"{type(exc).__name__}: {exc}"


def _bounded(text: str) -> str:
    return text.strip().encode()[:_MAX_TURN_BYTES].decode(errors="ignore")


def _result_text(result: Mapping[str, Any]) -> str:
    return "\n".join(part["text"] for part in result["content"] if part["type"] == "text")


async def _tool(client: _common.McpClient, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """The result of one call. A failed call or a refusal raises ``MemoryToolError``."""
    try:
        result = await client.tool(name, arguments)
    except RuntimeError as exc:
        raise MemoryToolError(str(exc)) from exc
    if result["isError"]:
        raise MemoryToolError(f"{name} refused: {_result_text(result)}")
    return result


async def _recall(client: _common.McpClient, query: str, session_id: str | None) -> RecallResult:
    arguments = {"query": query, "project": PROJECT} | (
        {"session_id": session_id} if session_id else {}
    )
    found = (await _tool(client, "memory_recall", arguments))["structuredContent"]
    return RecallResult(found["formatted"], tuple(found["items"]))


class FrozenView:
    """Read-only memory of one persona for one test, on a private copy of the frozen file."""

    def __init__(
        self,
        harness: MemoryHarness,
        path: Path,
        client: _common.McpClient,
        tool_specs: list[dict[str, Any]],
    ) -> None:
        self._harness = harness
        self._client = client
        self.path = path
        self.tool_specs = tool_specs

    def recall_block(self, query: str, session_id: str | None = None) -> str:
        """The block that the ``UserPromptSubmit`` hook adds to a prompt, or an empty string."""
        return self._harness._run(_recall(self._client, query, session_id)).formatted

    def call(self, name: str, arguments: Mapping[str, Any]) -> str:
        """The text of one tool call for the model. A refusal or a failure reads as ``Error: ...``."""
        return self._harness._run(self._call(name, dict(arguments)))

    async def _call(self, name: str, arguments: dict[str, Any]) -> str:
        scoped = {"project": PROJECT} | arguments
        try:
            result = await self._client.tool(name, scoped)
        except RuntimeError as exc:
            return f"Error: {exc}"
        text = _result_text(result)
        return f"Error: {text}" if result["isError"] else text


class MemoryHarness:
    """One store per persona under *root*, and the frozen copies beside them.

    The layout is ``stores/<persona>/benchmark.db`` for the live stores and ``frozen/<persona>.db``
    for the frozen files. A persona name is also the user id inside its store.
    """

    def __init__(self, root: Path) -> None:
        self._root = root
        self._runner: asyncio.Runner | None = None
        self._open: tuple[Path, AbstractAsyncContextManager[None]] | None = None
        self._environment: dict[str, str | None] | None = None
        self._view_open = False

    def recall(self, persona: str, query: str, session_id: str) -> RecallResult:
        """What the ``UserPromptSubmit`` hook recalls for *query* in a live session."""
        return self._run(
            self._with_store(persona, lambda client: _recall(client, query, session_id))
        )

    def capture_turn(
        self,
        persona: str,
        session_id: str,
        turn_id: str,
        user_text: str,
        assistant_text: str,
        *,
        ts: str | None = None,
        enrich: bool = True,
    ) -> dict[str, Any]:
        """What the ``Stop`` hook captures for one exchange, and the summary of the tool.

        The turn ids are ``<turn_id>:u`` and ``<turn_id>:a``, so a retry with the same *turn_id*
        adds no row. With *enrich* the call then enriches the captured turns, as the hook does.
        """
        turns = [
            {"role": role, "content": _bounded(text), "turn_id": f"{turn_id}:{mark}"}
            | ({"ts": ts} if ts else {})
            for role, mark, text in (
                ("user", "u", user_text),
                ("assistant", "a", assistant_text),
            )
            if text.strip()
        ]
        arguments = {"session_id": session_id, "project": PROJECT, "turns": turns}

        async def capture(client: _common.McpClient) -> dict[str, Any]:
            result = await _tool(client, "memory_capture_turn", arguments)
            if enrich:
                await drain_local_enrichment()
            return result["structuredContent"]

        return self._run(self._with_store(persona, capture))

    def queue_consolidation(self, persona: str, session_id: str) -> None:
        """What the asynchronous ``Stop`` hook sends: queue the session and do not wait."""
        arguments = {"session_id": session_id, "project": PROJECT, "wait": False}
        self._run(
            self._with_store(persona, lambda client: _tool(client, "memory_consolidate", arguments))
        )

    def remember(
        self, persona: str, session_id: str, content: str, *, kind: str = "episodic"
    ) -> None:
        arguments = {
            "content": content,
            "project": PROJECT,
            "kind": kind,
            "session_id": session_id,
        }
        self._run(
            self._with_store(persona, lambda client: _tool(client, "memory_remember", arguments))
        )

    def freeze(self, persona: str) -> dict[str, Any]:
        """Enrich every captured turn, store the finished memory as one read-only file, describe it."""
        return self._run(self._freeze(persona))

    def verify(self, persona: str, checkpoint: Mapping[str, Any]) -> None:
        """Check that the frozen file is the file of *checkpoint*, byte for byte and intact."""
        frozen = self._frozen_file(persona)
        if not frozen.is_file():
            raise FrozenMemoryMissing(f"{persona}: the frozen file {frozen} does not exist")
        if checkpoint["persona"] != persona:
            raise FrozenMemoryChanged(
                f"the checkpoint is for {checkpoint['persona']}, not {persona}"
            )
        size, digest = _fingerprint(frozen)
        if (size, digest) != (checkpoint["bytes"], checkpoint["sha256"]):
            raise FrozenMemoryChanged(
                f"{persona}: the frozen file has {size} bytes and sha256 {digest}, and the "
                f"checkpoint has {checkpoint['bytes']} bytes and sha256 {checkpoint['sha256']}"
            )
        if (found := _integrity(frozen)) != "ok":
            raise FrozenMemoryChanged(f"{persona}: the frozen file fails integrity_check: {found}")

    @contextlib.contextmanager
    def frozen_view(self, persona: str) -> Iterator[FrozenView]:
        """Open a private copy of the frozen file for one test, with every write blocked.

        On exit the engine is disposed, the copy is deleted and the frozen file is hashed again,
        also when the body raised. ``FrozenMemoryChanged`` reports a difference and, when the body
        raised, carries that error as its cause.

        The view does not compare the file with a checkpoint. The caller runs ``verify`` first.
        A recall writes telemetry rows into the private copy (``memory_recall_stat``,
        ``memory_injection_event`` and index pages). The copy is deleted on exit, so the rows
        never reach the frozen file.
        """
        frozen = self._frozen_file(persona)
        if not frozen.is_file():
            raise FrozenMemoryMissing(f"{persona}: the frozen file {frozen} does not exist")
        before = _fingerprint(frozen)
        with tempfile.TemporaryDirectory(prefix="dolphinbench-view-") as directory:
            copy = Path(directory) / _DATABASE_NAME
            shutil.copyfile(frozen, copy)
            self._view_open = True
            try:
                yield self._run(self._open_view(persona, copy))
            finally:
                self._view_open = False
                self._run(self._close_store())
                if _fingerprint(frozen) != before:
                    raise FrozenMemoryChanged(
                        f"{persona}: the frozen file changed during a test view"
                    ) from sys.exception()

    def close(self) -> None:
        """Close the open store, restore the database variables and stop the event loop."""
        if self._runner is None:
            return
        global _engine_owner
        try:
            self._run(self._close_store())
        finally:
            self._runner.close()
            self._runner = None
            if _engine_owner is self:
                _engine_owner = None
            if (saved := self._environment) is not None:
                self._environment = None
                for key, value in saved.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
                forget_summarizer_settings()

    def _run(self, coroutine: Coroutine[Any, Any, T]) -> T:
        if self._runner is None:
            self._runner = asyncio.Runner()
        return self._runner.run(coroutine)

    def _store_file(self, persona: str) -> Path:
        return self._root / "stores" / self._checked(persona) / _DATABASE_NAME

    def _frozen_file(self, persona: str) -> Path:
        return self._root / "frozen" / f"{self._checked(persona)}.db"

    @staticmethod
    def _checked(persona: str) -> str:
        if not _PERSONA.fullmatch(persona):
            raise MemoryHarnessError(f"{persona!r} is not a valid persona name")
        return persona

    async def _open_database(self, database: Path) -> None:
        """Make *database* the store of the process, and nothing else."""
        global _engine_owner
        if _engine_owner not in (None, self):
            raise MemoryHarnessError("another MemoryHarness owns the memory engine")
        if self._open is not None and self._open[0] == database:
            return
        await self._close_store()
        if self._environment is None:
            self._environment = {key: os.environ.get(key) for key in _ENVIRONMENT_KEYS}
        database.parent.mkdir(parents=True, exist_ok=True)
        _common.isolated_environment(database.parent, offline=False)
        forget_summarizer_settings()
        use_local_engine_recall_defaults()
        context = local_memory()
        await context.__aenter__()
        self._open = (database, context)
        _engine_owner = self

    async def _close_store(self) -> None:
        if self._open is not None:
            _, context = self._open
            self._open = None
            await context.__aexit__(None, None, None)

    async def _with_store(
        self, persona: str, work: Callable[[_common.McpClient], Awaitable[T]]
    ) -> T:
        if self._view_open:
            raise MemoryHarnessError("a frozen view is open, and it owns the memory engine")
        await self._open_database(self._store_file(persona))
        return await work(_common.McpClient(local_transport(persona)))

    async def _open_view(self, persona: str, copy: Path) -> FrozenView:
        await self._open_database(copy)
        send = read_only_transport(local_transport(persona))
        _, listed = await send({"jsonrpc": "2.0", "id": 0, "method": "tools/list"})
        return FrozenView(self, copy, _common.McpClient(send), listed["result"]["tools"])

    async def _freeze(self, persona: str) -> dict[str, Any]:
        store = self._store_file(persona)
        if self._view_open:
            raise MemoryHarnessError("a frozen view is open, and it owns the memory engine")
        await self._open_database(store)
        await drain_local_enrichment()
        if left := await unenriched_turns(persona):
            raise MemoryHarnessError(f"{persona}: {left} captured turns are still not enriched")
        send = local_transport(persona)
        status = (await _tool(_common.McpClient(send), "memory_status", {"project": PROJECT}))[
            "structuredContent"
        ]
        _, initialized = await send(
            {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}}
        )
        await self._close_store()
        with contextlib.closing(sqlite3.connect(store)) as database:
            database.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            captured = database.execute("SELECT count(*) FROM memory_capture_turn").fetchone()[0]
        frozen = self._frozen_file(persona)
        frozen.parent.mkdir(parents=True, exist_ok=True)
        staged = frozen.with_suffix(".staged")
        staged.unlink(missing_ok=True)
        shutil.copyfile(store, staged)
        staged.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        staged.replace(frozen)
        size, digest = _fingerprint(frozen)
        return {
            "persona": persona,
            "file": f"frozen/{frozen.name}",
            "sha256": digest,
            "bytes": size,
            "memtrunk_memory_version": initialized["result"]["serverInfo"]["version"],
            "embedding_provider": status["embeddingProvider"],
            "embedding_model": status["embeddingModel"],
            "reranker_provider": status["rerankerProvider"],
            "tier_counts": status["tierCounts"],
            "graph_counts": status["graphCounts"],
            "embedded": status["embeddedCount"],
            "unembedded": status["unembeddedCount"],
            "captured_turns": captured,
        }
