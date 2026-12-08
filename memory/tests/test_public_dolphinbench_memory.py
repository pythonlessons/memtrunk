"""The memory layer of the DolphinBench runner: persona stores, freeze, verify and the frozen view.

Every test runs offline on throwaway SQLite files with lexical recall only. ``memtrunk_benchmarks``
lives beside ``memory/`` in the repository root, so a ``memory/`` lifted out on its own skips this
file.
"""

from __future__ import annotations

import ast
import contextlib
import json
import os
import shutil
import sqlite3
import stat
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.settings_support import reset_settings_caches

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks.dolphinbench import memory as dolphin_memory  # noqa: E402
from memtrunk_benchmarks.dolphinbench.memory import (  # noqa: E402
    FrozenMemoryChanged,
    FrozenMemoryMissing,
    MemoryHarness,
    MemoryHarnessError,
    read_only_transport,
)

HIKING = (
    "I booked a hiking trip through the Alps for June",
    "That sounds like a lovely hiking trip",
)
PARROT = ("My parrot Rio learned a new whistle", "Rio is a clever parrot")
WRITES = {
    "memory_remember": {"content": "a new memory"},
    "memory_capture_turn": {"session_id": "s", "turns": [{"role": "user", "content": "a turn"}]},
    "memory_consolidate": {"session_id": "s"},
}


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[MemoryHarness]:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    reset_settings_caches()
    memory = MemoryHarness(tmp_path / "run")
    yield memory
    memory.close()


def count(database: Path, table: str) -> int:
    with contextlib.closing(sqlite3.connect(database)) as connection:
        return connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def ingest(harness: MemoryHarness, persona: str, exchange: tuple[str, str], turns: int = 3) -> None:
    for i in range(turns):
        harness.capture_turn(persona, "history-1", f"m{i}", f"{exchange[0]} ({i})", exchange[1])


@pytest.fixture
def frozen(harness: MemoryHarness) -> dict[str, Any]:
    ingest(harness, "alice", HIKING)
    return harness.freeze("alice")


def test_recall_after_freeze_finds_a_turn_captured_before_it(
    harness: MemoryHarness, frozen: dict[str, Any]
) -> None:
    with harness.frozen_view("alice") as view:
        block = view.recall_block("hiking trip Alps")
    assert "Alps" in block


def test_live_recall_finds_a_captured_turn_from_another_session(harness: MemoryHarness) -> None:
    ingest(harness, "alice", HIKING)
    result = harness.recall("alice", "hiking trip Alps", "history-2")
    assert any("Alps" in item["content"] for item in result.items)
    assert "Alps" in result.formatted


def test_remember_stores_a_memory_that_recall_finds(harness: MemoryHarness) -> None:
    harness.remember("alice", "history-1", "The cabin key hangs behind the kitchen door")
    result = harness.recall("alice", "cabin key kitchen door", "history-2")
    assert any("cabin key" in item["content"] for item in result.items)


def test_queue_consolidation_queues_the_session_without_waiting(harness: MemoryHarness) -> None:
    ingest(harness, "alice", HIKING)
    harness.queue_consolidation("alice", "history-1")
    store = harness._store_file("alice")
    assert count(store, "consolidation_job") == 1


def test_a_repeated_capture_with_the_same_turn_id_adds_no_row(harness: MemoryHarness) -> None:
    first = harness.capture_turn("alice", "history-1", "m0", *HIKING)
    store = harness._store_file("alice")
    before = count(store, "memory_capture_turn"), count(store, "session_memory")
    again = harness.capture_turn("alice", "history-1", "m0", *HIKING)
    assert (first["captured"], again["captured"], again["duplicates"]) == (2, 0, 2)
    assert (count(store, "memory_capture_turn"), count(store, "session_memory")) == before


def test_capture_skips_an_empty_side_of_the_exchange(harness: MemoryHarness) -> None:
    summary = harness.capture_turn("alice", "history-1", "m0", HIKING[0], "  ")
    assert summary["captured"] == 1


def test_two_personas_in_one_process_keep_separate_data(harness: MemoryHarness) -> None:
    ingest(harness, "alice", HIKING)
    ingest(harness, "bob", PARROT)
    ingest(harness, "alice", HIKING, turns=1)
    alice = harness.recall("alice", "hiking trip Alps", "later")
    bob = harness.recall("bob", "hiking trip Alps", "later")
    parrot = harness.recall("bob", "parrot Rio whistle", "later")
    assert alice.items
    assert not bob.items
    assert parrot.items
    assert harness._store_file("alice") != harness._store_file("bob")
    assert count(harness._store_file("alice"), "memory_capture_turn") == 6
    assert count(harness._store_file("bob"), "memory_capture_turn") == 6


def test_freeze_stores_one_read_only_file_and_describes_it(
    harness: MemoryHarness, frozen: dict[str, Any]
) -> None:
    path = harness._frozen_file("alice")
    store = harness._store_file("alice")
    assert json.loads(json.dumps(frozen)) == frozen
    assert frozen["persona"] == "alice"
    assert frozen["file"] == "frozen/alice.db"
    assert frozen["bytes"] == path.stat().st_size
    assert len(frozen["sha256"]) == 64
    assert frozen["captured_turns"] == 6
    assert frozen["tier_counts"] == {"working": 6}
    assert frozen["embedding_provider"] == "none"
    assert frozen["reranker_provider"] == "none"
    assert frozen["memtrunk_memory_version"]
    assert stat.S_IMODE(path.stat().st_mode) == 0o444
    assert not Path(f"{store}-wal").exists() or Path(f"{store}-wal").stat().st_size == 0
    assert not path.with_suffix(".staged").exists()


def test_freeze_again_replaces_the_read_only_file(harness: MemoryHarness) -> None:
    ingest(harness, "alice", HIKING, turns=1)
    first = harness.freeze("alice")
    harness.capture_turn("alice", "history-1", "p0", *PARROT)
    second = harness.freeze("alice")
    assert second["sha256"] != first["sha256"]
    assert second["captured_turns"] == 4
    harness.verify("alice", second)


def test_freeze_drains_the_enrichment_that_capture_left_pending(harness: MemoryHarness) -> None:
    harness.capture_turn("alice", "history-1", "m0", *HIKING, enrich=False)
    checkpoint = harness.freeze("alice")
    assert checkpoint["tier_counts"] == {"working": 2}


def test_verify_accepts_the_stored_file(harness: MemoryHarness, frozen: dict[str, Any]) -> None:
    harness.verify("alice", frozen)


def test_verify_raises_when_one_byte_of_the_file_changes(
    harness: MemoryHarness, frozen: dict[str, Any], tmp_path: Path
) -> None:
    tampered = MemoryHarness(tmp_path / "tampered")
    target = tampered._frozen_file("alice")
    target.parent.mkdir(parents=True)
    shutil.copyfile(harness._frozen_file("alice"), target)
    data = bytearray(target.read_bytes())
    data[-1] ^= 0xFF
    target.write_bytes(bytes(data))
    with pytest.raises(FrozenMemoryChanged, match="sha256"):
        tampered.verify("alice", frozen)


def test_verify_raises_when_the_file_has_another_size(
    harness: MemoryHarness, frozen: dict[str, Any], tmp_path: Path
) -> None:
    other = MemoryHarness(tmp_path / "other")
    target = other._frozen_file("alice")
    target.parent.mkdir(parents=True)
    shutil.copyfile(harness._frozen_file("alice"), target)
    with target.open("ab") as handle:
        handle.write(b"\0")
    with pytest.raises(FrozenMemoryChanged, match="bytes"):
        other.verify("alice", frozen)


def test_verify_raises_when_the_file_is_missing(
    harness: MemoryHarness, frozen: dict[str, Any]
) -> None:
    with pytest.raises(FrozenMemoryMissing):
        harness.verify("bob", frozen | {"persona": "bob"})


def test_verify_raises_for_the_checkpoint_of_another_persona(
    harness: MemoryHarness, frozen: dict[str, Any]
) -> None:
    ingest(harness, "bob", PARROT)
    harness.freeze("bob")
    with pytest.raises(FrozenMemoryChanged, match="not bob"):
        harness.verify("bob", frozen)


def test_verify_reports_a_file_that_fails_the_integrity_check(
    harness: MemoryHarness, frozen: dict[str, Any], tmp_path: Path
) -> None:
    damaged = MemoryHarness(tmp_path / "damaged")
    target = damaged._frozen_file("alice")
    target.parent.mkdir(parents=True)
    shutil.copyfile(harness._frozen_file("alice"), target)
    data = bytearray(target.read_bytes())
    data[:16] = b"not a database!!"
    target.write_bytes(bytes(data))
    size, digest = dolphin_memory._fingerprint(target)
    with pytest.raises(FrozenMemoryChanged, match="integrity_check"):
        damaged.verify("alice", frozen | {"bytes": size, "sha256": digest})


@pytest.mark.parametrize("name", sorted(WRITES))
def test_a_write_tool_call_in_the_view_returns_an_error_and_changes_no_row(
    harness: MemoryHarness, frozen: dict[str, Any], name: str
) -> None:
    with harness.frozen_view("alice") as view:
        tables = ("session_memory", "memory_capture_turn", "consolidation_job")
        before = [count(view.path, table) for table in tables]
        reply = view.call(name, WRITES[name])
        assert reply.startswith("Error: ")
        assert "read-only" in reply
        assert [count(view.path, table) for table in tables] == before


@pytest.mark.parametrize("name", ["memory_status", "memory_delete", "", "MEMORY_RECALL"])
def test_a_tool_outside_the_allow_list_is_rejected(
    harness: MemoryHarness, frozen: dict[str, Any], name: str
) -> None:
    with harness.frozen_view("alice") as view:
        assert view.call(name, {}).startswith("Error: ")


def test_the_view_lists_only_the_read_tools_with_their_schemas(
    harness: MemoryHarness, frozen: dict[str, Any]
) -> None:
    with harness.frozen_view("alice") as view:
        specs = view.tool_specs
    assert [spec["name"] for spec in specs] == ["memory_recall", "memory_entities", "memory_graph"]
    assert all(spec["inputSchema"]["type"] == "object" and spec["description"] for spec in specs)
    assert specs[0]["inputSchema"]["required"] == ["query"]


def test_the_view_calls_the_read_tools(harness: MemoryHarness, frozen: dict[str, Any]) -> None:
    with harness.frozen_view("alice") as view:
        recalled = view.call("memory_recall", {"query": "hiking trip Alps"})
        entities = view.call("memory_entities", {})
        graph = view.call("memory_graph", {"entity": "Alps"})
        invalid = view.call("memory_recall", {})
    assert "Alps" in recalled
    assert "Alps" in entities
    assert graph
    assert invalid.startswith("Error: ")


def test_the_sha256_of_the_frozen_file_is_the_same_after_a_recall_heavy_view(
    harness: MemoryHarness, frozen: dict[str, Any]
) -> None:
    with harness.frozen_view("alice") as view:
        for i in range(25):
            view.recall_block(f"hiking trip Alps {i}", session_id=f"test-{i}")
            view.call("memory_recall", {"query": "Alps"})
    harness.verify("alice", frozen)
    assert stat.S_IMODE(harness._frozen_file("alice").stat().st_mode) == 0o444


def test_each_view_starts_from_a_fresh_copy_and_deletes_it(
    harness: MemoryHarness, frozen: dict[str, Any]
) -> None:
    paths = []
    for _ in range(2):
        with harness.frozen_view("alice") as view:
            assert dolphin_memory._fingerprint(view.path)[1] == frozen["sha256"]
            view.recall_block("hiking trip Alps")
            paths.append(view.path)
    assert paths[0] != paths[1]
    assert not any(path.exists() for path in paths)


def test_a_change_to_the_frozen_file_during_a_view_raises(
    harness: MemoryHarness, frozen: dict[str, Any]
) -> None:
    target = harness._frozen_file("alice")
    with pytest.raises(FrozenMemoryChanged, match="changed during a test view"):
        with harness.frozen_view("alice"):
            target.chmod(0o644)
            with target.open("ab") as handle:
                handle.write(b"\0")


def test_a_body_that_raises_while_the_frozen_file_changes_reports_both_errors(
    harness: MemoryHarness, frozen: dict[str, Any]
) -> None:
    target = harness._frozen_file("alice")
    with pytest.raises(FrozenMemoryChanged) as raised:
        with harness.frozen_view("alice"):
            target.chmod(0o644)
            with target.open("ab") as handle:
                handle.write(b"\0")
            raise ValueError("the test body failed")
    assert isinstance(raised.value.__cause__, ValueError)
    assert not harness._view_open


def test_a_body_that_raises_alone_keeps_its_own_error(
    harness: MemoryHarness, frozen: dict[str, Any]
) -> None:
    with pytest.raises(ValueError, match="the test body failed"):
        with harness.frozen_view("alice"):
            raise ValueError("the test body failed")
    harness.verify("alice", frozen)


def test_a_view_of_an_unfrozen_persona_raises(harness: MemoryHarness) -> None:
    with pytest.raises(FrozenMemoryMissing), harness.frozen_view("alice"):
        pass


def test_a_live_store_cannot_be_used_while_a_view_is_open(
    harness: MemoryHarness, frozen: dict[str, Any]
) -> None:
    with harness.frozen_view("alice"):
        with pytest.raises(MemoryHarnessError, match="frozen view is open"):
            harness.recall("alice", "hiking", "s")
        with pytest.raises(MemoryHarnessError, match="frozen view is open"):
            harness.freeze("alice")
    assert harness.recall("alice", "hiking trip Alps", "later").items


def test_a_store_works_again_after_a_view_closes(
    harness: MemoryHarness, frozen: dict[str, Any]
) -> None:
    with harness.frozen_view("alice"):
        pass
    harness.capture_turn("alice", "history-9", "m9", *PARROT)
    assert harness.recall("alice", "parrot Rio whistle", "later").items


@pytest.mark.parametrize("persona", ["", "../escape", "a/b", ".hidden", "a b"])
def test_a_persona_name_cannot_leave_the_run_directory(
    harness: MemoryHarness, persona: str
) -> None:
    with pytest.raises(MemoryHarnessError, match="not a valid persona"):
        harness.capture_turn(persona, "s", "t", "text", "text")


def test_close_restores_the_database_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.delenv("MEMORY_DATABASE_URL", raising=False)
    before = {key: os.environ.get(key) for key in dolphin_memory._ENVIRONMENT_KEYS}
    memory = MemoryHarness(tmp_path / "run")
    ingest(memory, "alice", HIKING, turns=1)
    assert os.environ["MEMORY_DATABASE_URL"].endswith("stores/alice/benchmark.db")
    memory.close()
    memory.close()
    assert {key: os.environ.get(key) for key in dolphin_memory._ENVIRONMENT_KEYS} == before


def test_a_second_harness_cannot_use_the_engine_while_the_first_owns_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    monkeypatch.delenv("MEMORY_DATABASE_URL", raising=False)
    before = {key: os.environ.get(key) for key in dolphin_memory._ENVIRONMENT_KEYS}
    first = MemoryHarness(tmp_path / "first")
    second = MemoryHarness(tmp_path / "second")
    try:
        ingest(first, "alice", HIKING, turns=1)
        owned = os.environ["MEMORY_DATABASE_URL"]
        with pytest.raises(
            MemoryHarnessError, match="another MemoryHarness owns the memory engine"
        ):
            ingest(second, "bob", PARROT, turns=1)
        assert os.environ["MEMORY_DATABASE_URL"] == owned
        assert not (tmp_path / "second" / "stores").exists()
        assert count(first._store_file("alice"), "memory_capture_turn") == 2
        first.close()
        ingest(second, "bob", PARROT, turns=1)
        assert count(second._store_file("bob"), "memory_capture_turn") == 2
        assert count(first._store_file("alice"), "memory_capture_turn") == 2
    finally:
        first.close()
        second.close()
    assert {key: os.environ.get(key) for key in dolphin_memory._ENVIRONMENT_KEYS} == before
    assert dolphin_memory._engine_owner is None


class CountingTransport:
    def __init__(self) -> None:
        self.payloads: list[Any] = []

    async def __call__(self, payload: Any) -> tuple[int, Any]:
        self.payloads.append(payload)
        listed = [{"name": name} for name in ("memory_recall", "memory_remember", "memory_graph")]
        return 200, {"jsonrpc": "2.0", "id": 7, "result": {"tools": listed}}


def call_message(name: Any, rpc_id: Any = 7) -> dict[str, Any]:
    message = {"jsonrpc": "2.0", "method": "tools/call", "params": {"name": name, "arguments": {}}}
    return message if rpc_id is None else message | {"id": rpc_id}


@pytest.mark.parametrize(
    "name",
    ["memory_remember", "memory_capture_turn", "memory_consolidate", "memory_status", None, 5],
)
async def test_the_guard_refuses_a_call_before_it_reaches_the_transport(name: Any) -> None:
    inner = CountingTransport()
    status, reply = await read_only_transport(inner)(call_message(name))
    assert (status, reply["id"], reply["result"]["isError"]) == (200, 7, True)
    assert inner.payloads == []


async def test_the_guard_answers_a_refused_notification_with_nothing() -> None:
    inner = CountingTransport()
    assert await read_only_transport(inner)(call_message("memory_remember", None)) == (202, None)
    assert inner.payloads == []


async def test_the_guard_refuses_a_call_with_malformed_params() -> None:
    inner = CountingTransport()
    message = call_message("memory_recall") | {"params": "memory_recall"}
    _, reply = await read_only_transport(inner)(message)
    assert reply["result"]["isError"] is True
    assert inner.payloads == []


async def test_the_guard_refuses_a_batch_that_hides_a_write() -> None:
    inner = CountingTransport()
    _, reply = await read_only_transport(inner)([call_message("memory_remember")])
    assert reply["error"]["code"] == -32600
    assert inner.payloads == []


async def test_the_guard_forwards_an_allowed_call_and_filters_the_tool_list() -> None:
    inner = CountingTransport()
    guarded = read_only_transport(inner)
    await guarded(call_message("memory_recall"))
    _, listed = await guarded({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert len(inner.payloads) == 2
    assert [tool["name"] for tool in listed["result"]["tools"]] == ["memory_recall", "memory_graph"]


def test_the_memory_module_imports_only_the_allowed_packages() -> None:
    source = Path(dolphin_memory.__file__).read_text()
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            module = "memtrunk_benchmarks" if node.level else str(node.module)
            names = [f"{module}.{alias.name}" for alias in node.names]
            imported |= set(names) if module == "memtrunk_memory" else {module}
    allowed = {"memtrunk_benchmarks", "memtrunk_memory.hooks_cli"}
    stray = {
        name for name in imported if name.split(".")[0] not in sys.stdlib_module_names
    } - allowed
    assert not stray
    assert "memtrunk_memory.hooks_cli" in imported
    assert "import_module" not in source
