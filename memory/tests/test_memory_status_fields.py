"""``memory_status`` and ``memtrunk status`` tell the user which recall is live and why."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import text

from memtrunk_memory import hooks_cli
from memtrunk_memory.clients import embedder_client, embedder_router, local_embedder
from memtrunk_memory.clients.embedder_client import reset_model_singletons
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.local_engine_support import fastembed_installed
from tests.test_hook_never_downloads import LAUNCHER, _pin_files
from tests.test_local_consolidation import KEY, PROJECT, USER, _store, _tool

OTHER = "someone-else"


def _verified_cache(cache_dir: Path) -> None:
    """Pinned files and the stamp that an earlier check wrote for them."""
    _pin_files(cache_dir)
    snapshot = local_embedder._snapshot_dir(cache_dir)
    stamp = {}
    for rel, pin in local_embedder.LOCAL_MODEL_FILES.items():
        info = (snapshot / rel).stat()
        stamp[rel] = [pin["sha256"], info.st_size, info.st_mtime_ns, info.st_ino]
    (cache_dir / local_embedder._STAMP_NAME).write_text(json.dumps(stamp))


@pytest.fixture(autouse=True)
def provider_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in [n for n in os.environ if n.startswith(("MEMORY_SUMMARIZER", "MEMORY_EMBEDD"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", str(tmp_path / "models"))


@contextlib.asynccontextmanager
async def _engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str
) -> AsyncIterator[None]:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", provider)
    async with _store(tmp_path / "data" / "memtrunk.db", monkeypatch):
        reset_model_singletons()
        try:
            yield
        finally:
            reset_model_singletons()


async def _status() -> dict[str, Any]:
    result = await _tool(USER, "memory_status", {"project": PROJECT})
    return result["structuredContent"]


def _lexical_only(status: dict[str, Any]) -> list[str]:
    return [line for line in status["warnings"] if line.startswith("Recall is lexical only")]


async def test_provider_none_is_not_dense_and_warns_that_recall_is_lexical_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _engine(tmp_path, monkeypatch, "none"):
        status = await _status()
    assert (status["embeddingProvider"], status["embeddingModel"]) == ("none", None)
    assert status["denseLive"] is False
    assert status["rerankerProvider"] == "none"
    assert len(_lexical_only(status)) == 1
    assert "the embedding provider is none" in _lexical_only(status)[0]


async def test_provider_fake_is_dense(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async with _engine(tmp_path, monkeypatch, "fake"):
        status = await _status()
    assert status["embeddingProvider"] == "fake"
    assert status["embeddingModel"]
    assert status["denseLive"] is True
    assert _lexical_only(status) == []


async def test_provider_local_with_an_empty_cache_is_not_dense_and_names_the_fix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fastembed_installed(monkeypatch, True)
    async with _engine(tmp_path, monkeypatch, "local"):
        status = await _status()
    assert status["embeddingProvider"] == "local"
    assert (status["denseLive"], status["modelCached"]) == (False, False)
    assert status["dataDir"] == str(tmp_path / "data")
    [line] = _lexical_only(status)
    assert "memtrunk model fetch" in line and "158 MB" in line
    assert not (tmp_path / "models").exists()


async def test_provider_local_with_a_cached_model_is_dense(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fastembed_installed(monkeypatch, True)
    _verified_cache(tmp_path / "models")
    async with _engine(tmp_path, monkeypatch, "local"):
        status = await _status()
    assert status["embeddingProvider"] == "local"
    assert status["embeddingModel"] == local_embedder.LOCAL_MODEL_NAME
    assert (status["denseLive"], status["modelCached"]) == (True, True)
    assert _lexical_only(status) == []


@pytest.mark.parametrize("damage", ["no stamp", "file changed after the stamp"])
async def test_a_cache_that_is_not_verified_is_cached_but_not_dense(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    fastembed_installed(monkeypatch, True)
    cache = tmp_path / "models"
    _verified_cache(cache)
    if damage == "no stamp":
        (cache / local_embedder._STAMP_NAME).unlink()
    else:
        (local_embedder._snapshot_dir(cache) / "tokenizer.json").write_bytes(b"changed bytes")
    async with _engine(tmp_path, monkeypatch, "local"):
        status = await _status()
    assert (status["modelCached"], status["denseLive"]) == (True, False)
    [line] = _lexical_only(status)
    assert "not verified" in line and "memtrunk model fetch" in line


async def test_a_cached_model_without_fastembed_is_not_dense(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fastembed_installed(monkeypatch, False)
    _verified_cache(tmp_path / "models")
    async with _engine(tmp_path, monkeypatch, "local"):
        status = await _status()
    assert (status["denseLive"], status["modelCached"]) == (False, True)
    assert "memtrunk-memory[local]" in _lexical_only(status)[0]


async def test_a_dropped_model_is_not_dense(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fastembed_installed(monkeypatch, True)
    _verified_cache(tmp_path / "models")
    async with _engine(tmp_path, monkeypatch, "local"):
        embedder_client.drop_embedder()
        assert (await _status())["denseLive"] is False


@pytest.mark.parametrize(("health", "live"), [("unhealthy", False), ("ok", True), (None, True)])
async def test_a_remote_embedder_is_live_unless_its_cached_probe_says_unhealthy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, health: str | None, live: bool
) -> None:
    url = "http://127.0.0.1:9"
    monkeypatch.setenv("MEMORY_EMBEDDER_URL", url)
    async with _engine(tmp_path, monkeypatch, "remote"):
        monkeypatch.setattr(embedder_router, "_health_cache", {url: health} if health else {})
        monkeypatch.setattr(embedder_router, "_health_cache_at", time.monotonic())
        status = await _status()
    assert status["denseLive"] is live
    assert bool(_lexical_only(status)) is not live


async def test_the_counts_follow_the_rows_of_the_caller_with_and_without_a_vector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    turns = [
        {"role": "user", "content": "The orchard behind the barn holds two beehives."},
        {"role": "assistant", "content": "Two beehives need a summer inspection every week."},
    ]
    async with _engine(tmp_path, monkeypatch, "fake"):
        for user in (USER, OTHER):
            await _tool(
                user,
                "memory_capture_turn",
                {"session_id": "s1", "project": PROJECT, "turns": turns},
            )
        await hooks_cli.drain_local_enrichment()
        before = await _status()
        async with get_memory_sessionmaker()() as session, session.begin():
            await session.execute(
                text(
                    "UPDATE session_memory SET embedding = NULL WHERE id = "
                    '(SELECT min(id) FROM session_memory WHERE "userId" = :user)'
                ),
                {"user": USER},
            )
            await session.execute(
                text('UPDATE session_memory SET embedding = NULL WHERE "userId" = :user'),
                {"user": OTHER},
            )
            mine, theirs = [
                (
                    await session.execute(
                        text('SELECT count(*) FROM session_memory WHERE "userId" = :user'),
                        {"user": user},
                    )
                ).scalar_one()
                for user in (USER, OTHER)
            ]
        after = await _status()
    assert before["embeddedCount"] == mine > 1 and before["unembeddedCount"] == 0
    assert theirs == mine
    assert (after["embeddedCount"], after["unembeddedCount"]) == (mine - 1, 1)


def _status_command(
    tmp_path: Path,
    *argv: str,
    launcher: Path | None = None,
    data_dir: str | None = "fresh",
    cwd: Path | None = None,
    **env: str,
) -> subprocess.CompletedProcess[str]:
    clean = {
        k: v for k, v in os.environ.items() if not k.startswith(("MEMORY_", "MEMTRUNK_", "HF_"))
    }
    clean |= {
        "PYTHONPATH": os.pathsep.join(sys.path),
        "HOME": str(tmp_path / "home"),
        "MEMORY_EMBEDDING_PROVIDER": "none",
        "MEMORY_RERANKER_PROVIDER": "none",
    } | env
    command = (
        [sys.executable, str(launcher)] if launcher else [sys.executable, "-m", "memtrunk_memory"]
    )
    where = ["--data-dir", str(tmp_path / data_dir)] if data_dir else []
    return subprocess.run(
        [*command, "status", *where, *argv],
        cwd=cwd,
        capture_output=True,
        text=True,
        env=clean,
        timeout=120,
    )


def _make_database(tmp_path: Path, data_dir: str = "fresh") -> None:
    """Open the local engine once, as a hook does, so that the data directory holds a database."""
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("MEMORY_", "MEMTRUNK_"))}
    clean |= {
        "PYTHONPATH": os.pathsep.join(sys.path),
        "HOME": str(tmp_path / "home"),
        "MEMORY_EMBEDDING_PROVIDER": "none",
        "MEMORY_RERANKER_PROVIDER": "none",
    }
    done = subprocess.run(
        [sys.executable, "-m", "memtrunk_memory", "hook", "consolidate"]
        + ["--data-dir", str(tmp_path / data_dir)],
        input='{"session_id": "s", "cwd": "/w"}',
        capture_output=True,
        text=True,
        env=clean,
        timeout=120,
    )
    assert done.returncode == 0 and (tmp_path / data_dir / "memtrunk.db").is_file(), done.stderr


@pytest.fixture
def database(tmp_path: Path) -> None:
    _make_database(tmp_path)


def test_a_bare_status_reads_the_default_directory_of_the_install_and_no_other(
    tmp_path: Path,
) -> None:
    _make_database(tmp_path, "home/.memtrunk")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    done = _status_command(tmp_path, data_dir=None, cwd=elsewhere)
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[0] == f"dataDir: {tmp_path / 'home' / '.memtrunk'}"
    assert list(elsewhere.iterdir()) == []


def test_status_with_no_database_says_so_creates_nothing_and_exits_non_zero(
    tmp_path: Path,
) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    for data_dir in (None, "named"):
        done = _status_command(tmp_path, data_dir=data_dir, cwd=elsewhere)
        assert done.returncode != 0 and done.stdout == ""
        first, second = done.stderr.splitlines()
        assert first.startswith("memtrunk status: no database at ")
        assert first.endswith("memtrunk.db") and "--data-dir" in second
    assert not (tmp_path / "home").exists() and not (tmp_path / "named").exists()
    assert list(elsewhere.iterdir()) == []


def test_status_reads_memtrunk_config_dir_before_the_default(tmp_path: Path) -> None:
    _make_database(tmp_path, "configured")
    done = _status_command(
        tmp_path, data_dir=None, MEMTRUNK_CONFIG_DIR=str(tmp_path / "configured")
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[0] == f"dataDir: {tmp_path / 'configured'}"
    assert not (tmp_path / "home").exists()


def test_the_status_command_prints_plain_lines_in_a_fresh_directory(
    tmp_path: Path, database: None
) -> None:
    done = _status_command(tmp_path)
    assert done.returncode == 0 and done.stderr == "", done.stderr
    lines = done.stdout.splitlines()
    assert "denseLive: false" in lines
    assert f"dataDir: {tmp_path / 'fresh'}" in lines
    assert "embeddingProvider: none" in lines
    assert sum(line.startswith("warning: ") for line in lines) == 2


def test_the_status_command_prints_json(tmp_path: Path, database: None) -> None:
    done = _status_command(tmp_path, "--json")
    assert done.returncode == 0, done.stderr
    status = json.loads(done.stdout)
    assert status["denseLive"] is False and status["embeddingProvider"] == "none"


def test_the_status_command_shows_a_configured_summarizer_without_the_key(
    tmp_path: Path, database: None
) -> None:
    done = _status_command(tmp_path, MEMORY_SUMMARIZER_API_KEY=KEY)
    assert done.returncode == 0, done.stderr
    assert "llmEndpointConfigured: true" in done.stdout.splitlines()
    assert not any(
        line.startswith("warning: Consolidation is off") for line in done.stdout.splitlines()
    )
    assert KEY not in done.stdout + done.stderr


def test_the_status_command_shows_the_protocol_and_the_host_only(
    tmp_path: Path, database: None
) -> None:
    off = _status_command(tmp_path).stdout.splitlines()
    assert "consolidationEnabled: false" in off and "summarizerHost: none" in off
    url = "https://name:secret-part@example.com:8443/v1/path?token=query-part"
    done = _status_command(
        tmp_path,
        MEMORY_SUMMARIZER_API_KEY=KEY,
        MEMORY_SUMMARIZER_PROTOCOL="openai",
        MEMORY_SUMMARIZER_MODEL="some-model",
        MEMORY_SUMMARIZER_BASE_URL=url,
    )
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    assert "consolidationEnabled: true" in lines
    assert "summarizerProtocol: openai" in lines
    assert "summarizerHost: example.com" in lines
    for secret in (KEY, "secret-part", "query-part", "/v1/path", "8443", "name:"):
        assert secret not in done.stdout + done.stderr
    default = _status_command(tmp_path, MEMORY_SUMMARIZER_API_KEY=KEY).stdout.splitlines()
    assert "summarizerHost: api.anthropic.com" in default


def test_status_says_why_consolidation_is_off_in_the_home_directory(
    tmp_path: Path, database: None
) -> None:
    project = tmp_path / "home" / "proj"
    project.mkdir(parents=True)
    for cwd, off in ((tmp_path / "home", True), (project, False)):
        done = _status_command(tmp_path, cwd=cwd, MEMORY_SUMMARIZER_API_KEY=KEY)
        assert done.returncode == 0, done.stderr
        lines = done.stdout.splitlines()
        reasons = [line for line in lines if line.startswith("warning: Consolidation is off in")]
        assert (len(reasons) == 1) is off
        assert (f"consolidationEnabled: {str(not off).lower()}") in lines
        if off:
            assert "below the home directory" in reasons[0] and str(cwd) not in reasons[0]


@pytest.mark.parametrize(
    ("env", "named"),
    [
        ({"MEMORY_SUMMARIZER_PROTOCOL": "gopher"}, "'anthropic' or 'openai'"),
        ({"MEMORY_SUMMARIZER_PROTOCOL": "openai"}, "MEMORY_SUMMARIZER_BASE_URL"),
        (
            {"MEMORY_SUMMARIZER_PROTOCOL": "openai", "MEMORY_SUMMARIZER_BASE_URL": "http://h/v1"},
            "MEMORY_SUMMARIZER_MODEL",
        ),
    ],
    ids=["unknown protocol", "openai without a base URL", "openai without a model"],
)
def test_the_status_command_exits_non_zero_on_a_config_error(
    tmp_path: Path, env: dict[str, str], named: str
) -> None:
    done = _status_command(tmp_path, MEMORY_SUMMARIZER_API_KEY=KEY, **env)
    assert done.returncode != 0
    assert done.stdout == ""
    [line] = done.stderr.splitlines()
    assert line.startswith("memtrunk status: invalid settings:") and named in line
    assert KEY not in done.stderr


def test_the_status_command_creates_no_model_cache_and_downloads_nothing(
    tmp_path: Path, database: None
) -> None:
    calls = tmp_path / "download-calls.txt"
    launcher = tmp_path / "launcher.py"
    launcher.write_text(LAUNCHER)
    done = _status_command(
        tmp_path,
        launcher=launcher,
        MEMORY_EMBEDDING_PROVIDER="local",
        MEMORY_LOCAL_EMBEDDER_CACHE_DIR=str(tmp_path / "empty-cache"),
        DOWNLOAD_CALLS=str(calls),
    )
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    assert "denseLive: false" in lines and "modelCached: false" in lines
    assert any("memtrunk model fetch" in line for line in lines)
    assert not calls.exists()
    assert not (tmp_path / "empty-cache").exists()
    assert done.stderr == ""


def test_the_status_command_does_not_leave_the_degraded_summarizer_warning_on_stderr(
    tmp_path: Path, database: None
) -> None:
    assert "degraded" not in _status_command(tmp_path).stderr
