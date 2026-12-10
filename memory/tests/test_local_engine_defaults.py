"""The defaults of the local engine: the provider rule, the model deadline and the healing step.

The local engine is what ``memtrunk hook`` and ``memtrunk mcp`` run in process. These tests drive
the real hook entry points against a new SQLite file. The model is a double, so nothing downloads.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import sqlite3
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

import pytest

from memtrunk_memory import __main__ as cli
from memtrunk_memory import hooks_cli
from memtrunk_memory.clients import embedder_client
from memtrunk_memory.clients.local_embedder import LOCAL_MODEL_NAME, LocalEmbedderUnavailable
from memtrunk_memory.shared._recall_executor import recall_threads_still_running
from memtrunk_memory.shared.settings import MemorySettings
from tests.local_engine_support import StubLocalModel, fastembed_installed, use_stub_model
from tests.settings_support import reset_settings_caches

PROJECT = "/work/zorblax"
EXCHANGE = {
    "session_id": "s1",
    "cwd": PROJECT,
    "hook_event_name": "Stop",
    "prompt": "How do I tune the zorblaxian flumph allocator for the quuxfrobnicator?",
    "last_assistant_message": "Set the zorblaxian flumph arena to 48 megabytes for it.",
}
SAME_WORDS = {
    "session_id": "s2",
    "cwd": PROJECT,
    "hook_event_name": "UserPromptSubmit",
    "prompt": "what did we decide about the zorblaxian flumph allocator?",
}
OTHER_WORDS = SAME_WORDS | {"prompt": "what capacity applies here?"}
_ENV_NAMES = (
    "MEMORY_EMBEDDING_PROVIDER",
    "MEMORY_EMBEDDER_URL",
    "MEMORY_DATABASE_DIRECT_URL",
    "MEMORY_SUMMARIZER_API_KEY",
    "MEMORY_SUMMARIZER_PROVIDER",
    "MEMTRUNK_MEMORY_URL",
    "MEMTRUNK_MEMORY_KEY",
    "MEMTRUNK_USER_ID",
)


@pytest.fixture
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A new SQLite file with no provider or URL set, the way a user's shell has it."""
    file = tmp_path / "memory.db"
    monkeypatch.setenv("MEMORY_DATABASE_URL", f"sqlite+aiosqlite:///{file}")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    reset_settings_caches()
    return file


def _hook(monkeypatch: pytest.MonkeyPatch, name: str, event: dict[str, Any]) -> int:
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(event)))
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["hook", name])
    return int(exit_info.value.code or 0)


def _rows(database: Path, sql: str) -> list[tuple[Any, ...]]:
    with sqlite3.connect(database) as connection:
        return connection.execute(sql).fetchall()


def _vectors(database: Path) -> list[tuple[str | None, int]]:
    return _rows(
        database, "SELECT embeddingModel, embedding IS NOT NULL FROM session_memory ORDER BY id"
    )


def _settings(monkeypatch: pytest.MonkeyPatch, **env: str) -> MemorySettings:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return MemorySettings()


@pytest.mark.parametrize(
    ("env", "fastembed", "expected"),
    [
        ({"MEMORY_EMBEDDING_PROVIDER": "none"}, True, "none"),
        ({"MEMORY_EMBEDDING_PROVIDER": "remote"}, True, "remote"),
        ({"MEMORY_EMBEDDING_PROVIDER": "fake", "MEMORY_EMBEDDER_URL": "http://e"}, True, "fake"),
        ({"MEMORY_EMBEDDING_PROVIDER": "local"}, False, "local"),
        ({"MEMORY_EMBEDDER_URL": "http://embedder.test"}, True, "remote"),
        ({}, True, "local"),
        ({}, False, "none"),
        ({"MEMORY_EMBEDDING_PROVIDER": ""}, True, "local"),
        ({"MEMORY_EMBEDDER_URL": ""}, True, "local"),
    ],
    ids=[
        "explicit none wins",
        "explicit remote wins",
        "explicit fake beats the url",
        "explicit local is kept without fastembed",
        "url means remote",
        "neither with fastembed means local",
        "neither without fastembed means none",
        "a blank provider is not set",
        "a blank url is not set",
    ],
)
def test_the_local_engine_provider_rule(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], fastembed: bool, expected: str
) -> None:
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    fastembed_installed(monkeypatch, fastembed)
    assert hooks_cli.local_engine_provider(_settings(monkeypatch, **env)) == expected


async def test_a_service_still_resolves_remote_with_default_settings(
    make_service, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    fastembed_installed(monkeypatch, True)
    await make_service()
    assert embedder_client.effective_embedder_provider() == "remote"
    assert embedder_client.get_embedder() is None


def test_a_default_hook_embeds_what_it_captures_and_recalls_it_by_meaning(
    database: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fastembed_installed(monkeypatch, True)
    use_stub_model(monkeypatch, StubLocalModel())

    assert _hook(monkeypatch, "capture-turn", EXCHANGE) == 0
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")
    assert _vectors(database) == [(LOCAL_MODEL_NAME, 1), (LOCAL_MODEL_NAME, 1)]

    for event in (OTHER_WORDS, SAME_WORDS):
        embedder_client.reset_models_for_testing()
        assert _hook(monkeypatch, "recall", event) == 0
        captured = capsys.readouterr()
        assert captured.err == ""
        assert "48 megabytes" in json.loads(captured.out)["additionalContext"]


def test_a_hook_without_fastembed_stays_lexical_and_says_nothing(
    database: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fastembed_installed(monkeypatch, False)
    assert _hook(monkeypatch, "capture-turn", EXCHANGE) == 0
    assert _vectors(database) == [(None, 0), (None, 0)]
    assert _hook(monkeypatch, "recall", SAME_WORDS) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "48 megabytes" in json.loads(captured.out)["additionalContext"]


def _run_in_process(monkeypatch: pytest.MonkeyPatch, name: str, event: dict[str, Any]) -> None:
    """Run a hook without ``run_hook``, whose exit would end the test process while a model double
    still holds a pool thread."""
    args = cli._parser().parse_args(["hook", name])
    asyncio.run(hooks_cli._run_hook_within_budget(args, event))


def _release(gate: threading.Event) -> None:
    gate.set()
    assert not recall_threads_still_running(30)


def test_a_turn_is_stored_and_found_by_words_while_the_model_is_not_ready(
    database: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gate = threading.Event()
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "local")
    reset_settings_caches()
    use_stub_model(monkeypatch, StubLocalModel(gate))
    for deadline in ("_RECALL_MODEL_SEC", "_CAPTURE_MODEL_SEC"):
        monkeypatch.setattr(hooks_cli, deadline, 0.05, raising=False)
    monkeypatch.setattr(hooks_cli, "_RECALL_BUDGET_SEC", 5.0)
    try:
        _run_in_process(monkeypatch, "capture-turn", EXCHANGE)
        assert _vectors(database) == [(None, 0), (None, 0)]
        capsys.readouterr()

        embedder_client.reset_models_for_testing()
        _run_in_process(monkeypatch, "recall", SAME_WORDS)
        captured = capsys.readouterr()
        assert "time limit" not in captured.err
        assert "48 megabytes" in json.loads(captured.out)["additionalContext"]
    finally:
        _release(gate)


def test_a_model_that_cannot_load_leaves_lexical_recall_and_no_failure_line_per_call(
    database: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class Broken(StubLocalModel):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise LocalEmbedderUnavailable("model load failed earlier")

    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "local")
    reset_settings_caches()
    use_stub_model(monkeypatch, Broken())
    assert _hook(monkeypatch, "capture-turn", EXCHANGE) == 0
    assert _vectors(database) == [(None, 0), (None, 0)]
    embedder_client.reset_models_for_testing()
    assert _hook(monkeypatch, "recall", SAME_WORDS) == 0
    assert not [
        r for r in caplog.records if "failed" in r.getMessage() or "skipped" in r.getMessage()
    ]


def test_a_later_hook_gives_the_stored_turns_their_vector(
    database: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = threading.Event()
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "local")
    reset_settings_caches()
    use_stub_model(monkeypatch, StubLocalModel(gate))
    for deadline in ("_RECALL_MODEL_SEC", "_CAPTURE_MODEL_SEC"):
        monkeypatch.setattr(hooks_cli, deadline, 0.05, raising=False)
    try:
        _run_in_process(monkeypatch, "capture-turn", EXCHANGE)
    finally:
        _release(gate)
    assert _vectors(database) == [(None, 0), (None, 0)]

    embedder_client.reset_models_for_testing()
    use_stub_model(monkeypatch, StubLocalModel())
    monkeypatch.setattr(hooks_cli, "_CAPTURE_MODEL_SEC", 30.0, raising=False)
    assert _hook(monkeypatch, "capture-turn", EXCHANGE | {"session_id": "s3"}) == 0
    assert _vectors(database) == [(LOCAL_MODEL_NAME, 1)] * 4


def test_the_healing_step_stops_at_the_batch_cap(
    database: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_ENRICHMENT_BATCH_SIZE", "1")
    reset_settings_caches()
    fastembed_installed(monkeypatch, False)
    assert _hook(monkeypatch, "capture-turn", EXCHANGE) == 0
    assert _vectors(database) == [(None, 0), (None, 0)]

    fastembed_installed(monkeypatch, True)
    use_stub_model(monkeypatch, StubLocalModel())
    reset_settings_caches()
    embedder_client.reset_models_for_testing()
    monkeypatch.setattr(hooks_cli, "_CAPTURE_ENRICH_MAX_BATCHES", 1)
    assert _hook(monkeypatch, "capture-turn", EXCHANGE | {"session_id": "s3"}) == 0
    assert _vectors(database) == [(None, 0), (LOCAL_MODEL_NAME, 1), (LOCAL_MODEL_NAME, 1)]


def _subprocess_env(database: Path, **extra: str) -> dict[str, str]:
    return (
        os.environ
        | {
            "PYTHONPATH": os.pathsep.join(sys.path),
            "MEMORY_DATABASE_URL": f"sqlite+aiosqlite:///{database}",
        }
        | extra
    )


HANGING_MODEL = """
import pathlib
import sys
import threading

from memtrunk_memory.clients import embedder_client
from memtrunk_memory.clients.local_embedder import LocalEmbedder


class Hang(LocalEmbedder):
    cached = True

    def warm(self):
        threading.Event().wait()

    def embed_documents(self, texts):
        threading.Event().wait()


embedder_client.build_local_embedder = lambda *_a, **_k: Hang(pathlib.Path("/unused"))
from memtrunk_memory.__main__ import main

main(sys.argv[1:])
"""


def _run_process(
    env: dict[str, str], argv: list[str], event: dict[str, Any], tmp_path: Path
) -> tuple[int, str, str]:
    """Run a command that reads *event* from a file. The child has no stdin pipe, so
    ``communicate()`` has no closed pipe to flush on any Python version."""
    event_file = tmp_path / f"event-{uuid.uuid4().hex}.json"
    event_file.write_text(json.dumps(event))
    with event_file.open() as stdin:
        process = subprocess.Popen(
            argv, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, text=True
        )
        out, err = process.communicate(timeout=120)
    return process.returncode, out, err


def test_a_hook_whose_model_never_loads_still_recalls_by_words_and_ends(
    database: Path, tmp_path: Path
) -> None:
    env = _subprocess_env(database, MEMORY_RERANKER_PROVIDER="none")
    base = [sys.executable, "-m", "memtrunk_memory", "hook"]
    assert (
        _run_process(
            env | {"MEMORY_EMBEDDING_PROVIDER": "none"}, [*base, "capture-turn"], EXCHANGE, tmp_path
        )[0]
        == 0
    )
    launcher = tmp_path / "hanging_model.py"
    launcher.write_text(HANGING_MODEL)
    code, out, err = _run_process(
        env | {"MEMORY_EMBEDDING_PROVIDER": "local"},
        [sys.executable, str(launcher), "hook", "recall"],
        SAME_WORDS,
        tmp_path,
    )
    assert code == 0, err
    assert "48 megabytes" in json.loads(out)["additionalContext"]
    assert err == ""
