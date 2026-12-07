"""The environment summarizer speaks the Anthropic or the OpenAI-compatible protocol, and the local
engine never sends a key to a host that the user did not name."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import ValidationError

from memtrunk_memory import hooks_cli
from memtrunk_memory.ingestion import summarizer
from memtrunk_memory.ingestion.summarizer import ApiSummarizer
from memtrunk_memory.shared.settings import MemorySettings, get_memory_settings
from tests.settings_support import reset_settings_caches
from tests.summarizer_stub import ANTHROPIC_PATH, OPENAI_PATH, summarizer_stub

KEY = "fake-summarizer-credential-0001"
TURNS = [
    {"role": "user", "content": "I adopted a dog called Biscuit last weekend."},
    {"role": "assistant", "content": "Congratulations on the new dog Biscuit."},
]


@pytest.fixture(autouse=True)
def clean_summarizer_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in [n for n in os.environ if n.startswith("MEMORY_SUMMARIZER")]:
        monkeypatch.delenv(name)
    reset_settings_caches()
    summarizer.reset_summarizer_for_testing()
    yield
    reset_settings_caches()
    summarizer.reset_summarizer_for_testing()


def test_the_protocol_defaults_to_anthropic_and_an_empty_value_means_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert MemorySettings().memory_summarizer_protocol == "anthropic"
    monkeypatch.setenv("MEMORY_SUMMARIZER_PROTOCOL", "")
    assert MemorySettings().memory_summarizer_protocol == "anthropic"


def test_an_unknown_protocol_is_a_config_error_that_lists_the_allowed_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_SUMMARIZER_PROTOCOL", "gopher")
    with pytest.raises(ValidationError) as caught:
        MemorySettings()
    message = str(caught.value)
    assert "memory_summarizer_protocol" in message
    assert "'anthropic' or 'openai'" in message


def test_the_openai_protocol_needs_a_base_url_and_names_the_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_SUMMARIZER_PROTOCOL", "openai")
    with pytest.raises(ValidationError, match="MEMORY_SUMMARIZER_BASE_URL must be set"):
        MemorySettings()
    monkeypatch.setenv("MEMORY_SUMMARIZER_BASE_URL", "   ")
    with pytest.raises(ValidationError, match="MEMORY_SUMMARIZER_BASE_URL must be set"):
        MemorySettings()
    monkeypatch.setenv("MEMORY_SUMMARIZER_BASE_URL", "http://127.0.0.1:9/v1")
    with pytest.raises(ValidationError, match="MEMORY_SUMMARIZER_MODEL must be set"):
        MemorySettings()
    monkeypatch.setenv("MEMORY_SUMMARIZER_MODEL", "  ")
    with pytest.raises(ValidationError, match="MEMORY_SUMMARIZER_MODEL must be set"):
        MemorySettings()
    monkeypatch.setenv("MEMORY_SUMMARIZER_MODEL", "some-model")
    assert MemorySettings().memory_summarizer_protocol == "openai"


def test_the_anthropic_protocol_keeps_its_default_model() -> None:
    assert MemorySettings().memory_summarizer_model == "claude-haiku-4-5"


def test_the_key_is_not_in_the_repr_of_the_settings_or_in_a_traceback_with_locals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import traceback

    monkeypatch.setenv("MEMORY_SUMMARIZER_API_KEY", KEY)
    settings = MemorySettings()
    assert settings.memory_summarizer_api_key == KEY
    assert KEY not in repr(settings) and KEY not in str(settings)
    try:
        raise RuntimeError("boom")
    except RuntimeError as exc:
        shown = "".join(
            traceback.TracebackException.from_exception(exc, capture_locals=True).format()
        )
    assert "settings" in shown and KEY not in shown


@pytest.mark.parametrize(
    ("protocol", "path", "credential"),
    [("anthropic", ANTHROPIC_PATH, KEY), ("openai", OPENAI_PATH, f"Bearer {KEY}")],
)
async def test_the_summarizer_posts_in_the_configured_protocol(
    monkeypatch: pytest.MonkeyPatch, protocol: str, path: str, credential: str
) -> None:
    with summarizer_stub() as (url, calls):
        monkeypatch.setenv("MEMORY_SUMMARIZER_API_KEY", KEY)
        monkeypatch.setenv("MEMORY_SUMMARIZER_BASE_URL", url)
        monkeypatch.setenv("MEMORY_SUMMARIZER_PROTOCOL", protocol)
        monkeypatch.setenv("MEMORY_SUMMARIZER_MODEL", "some-model")
        reset_settings_caches()
        configured = summarizer.get_summarizer()
        assert isinstance(configured, ApiSummarizer)
        digest = await configured.digest_session(TURNS)
    assert calls.paths == [path]
    assert calls.credentials == [credential]
    assert digest["title"] == "Biscuit the dog"
    assert [fact["text"] for fact in digest["facts"]] == ["The user has a dog called Biscuit."]


def test_the_local_engine_defaults_an_anthropic_key_to_the_anthropic_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_SUMMARIZER_API_KEY", KEY)
    assert get_memory_settings().memory_summarizer_base_url == ""
    hooks_cli._use_local_engine_summarizer()
    assert get_memory_settings().memory_summarizer_base_url == "https://api.anthropic.com"


def test_the_local_engine_keeps_a_host_that_the_user_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_SUMMARIZER_API_KEY", KEY)
    monkeypatch.setenv("MEMORY_SUMMARIZER_BASE_URL", "http://127.0.0.1:9")
    hooks_cli._use_local_engine_summarizer()
    assert get_memory_settings().memory_summarizer_base_url == "http://127.0.0.1:9"


def _hook(tmp_path: Path, **env: str) -> subprocess.CompletedProcess[str]:
    event = tmp_path / "event.json"
    event.write_text('{"session_id": "s1", "cwd": "/work/protocol"}')
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("MEMORY_", "MEMTRUNK_"))}
    clean |= {
        "PYTHONPATH": os.pathsep.join(sys.path),
        "HOME": str(tmp_path / "home"),
        "MEMORY_EMBEDDING_PROVIDER": "none",
        "MEMORY_RERANKER_PROVIDER": "none",
        "MEMORY_SUMMARIZER_API_KEY": KEY,
    } | env
    command = [sys.executable, "-m", "memtrunk_memory", "hook", "consolidate"]
    with event.open() as stdin:
        return subprocess.run(
            [*command, "--data-dir", str(tmp_path / "data")],
            stdin=stdin,
            capture_output=True,
            text=True,
            env=clean,
            timeout=120,
        )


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
def test_a_hook_with_a_bad_protocol_prints_one_config_line_and_exits_zero(
    tmp_path: Path, env: dict[str, str], named: str
) -> None:
    done = _hook(tmp_path, **env)
    assert done.returncode == 0
    lines = done.stderr.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("memtrunk hook consolidate: invalid settings:")
    assert named in lines[0]
    assert KEY not in done.stdout + done.stderr


@pytest.mark.parametrize("extra", [[], ["--http"]], ids=["stdio", "http"])
def test_mcp_with_a_bad_config_prints_one_line_and_exits_non_zero(
    tmp_path: Path, extra: list[str]
) -> None:
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("MEMORY_", "MEMTRUNK_"))}
    clean |= {
        "PYTHONPATH": os.pathsep.join(sys.path),
        "HOME": str(tmp_path / "home"),
        "MEMORY_SUMMARIZER_API_KEY": KEY,
        "MEMORY_SUMMARIZER_PROTOCOL": "gopher",
    }
    done = subprocess.run(
        [sys.executable, "-m", "memtrunk_memory", "mcp", *extra, "--data-dir", str(tmp_path / "d")],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=clean,
        timeout=120,
    )
    assert done.returncode != 0 and done.stdout == ""
    [line] = done.stderr.splitlines()
    assert line.startswith("memtrunk mcp: invalid settings:") and "'anthropic' or 'openai'" in line
    assert "Traceback" not in done.stderr and KEY not in done.stderr
    assert not (tmp_path / "d").exists()


def test_the_http_mcp_server_serves_no_memory_without_a_key() -> None:
    from fastapi.testclient import TestClient

    from memtrunk_memory.app import create_app

    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    client = TestClient(create_app())
    assert client.post("/mcp", json=call).status_code == 401
    assert (
        client.post("/mcp", json=call, headers={"Authorization": "Bearer none"}).status_code == 401
    )
