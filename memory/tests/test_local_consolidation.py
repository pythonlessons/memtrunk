"""The local consolidation helpers of ``hooks_cli``: the two stored gates, the read-only views and
the drift guard on the extractive digest marker. Every test opens its own throwaway SQLite store."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shlex
import subprocess
import sys
from argparse import Namespace
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select, text

from memtrunk_memory import api, hooks_cli
from memtrunk_memory.ingestion import adjudicator, consolidation, summarizer
from memtrunk_memory.repositories import digest_spend, fallback_summarizer
from memtrunk_memory.shared import gateway_policy, knob_store
from memtrunk_memory.shared.knob_defaults import MEMORY_KNOB_DEFAULTS
from memtrunk_memory.shared.models import MemoryPrincipalProject, SessionMemory
from memtrunk_memory.shared.platform.engine import (
    get_memory_sessionmaker,
    reset_memory_engine_for_testing,
)
from memtrunk_memory.shared.settings import get_memory_settings
from memtrunk_memory.ingestion.llm_endpoint_status import (
    LOCAL_NO_SUMMARIZER_WARNING,
    NO_ENDPOINT_WARNING,
)
from memtrunk_memory.ingestion.summarizer_resolution import resolve_summarizer_for_user
from tests.settings_support import reset_settings_caches
from tests.summarizer_stub import ANTHROPIC_PATH, OPENAI_PATH, summarizer_stub

PROJECT = "/work/consolidation"
USER = hooks_cli.DEFAULT_USER
KEY = "fake-summarizer-credential-0001"


def _reset() -> None:
    reset_settings_caches()
    knob_store.reset_for_testing()
    gateway_policy.reset_for_testing()
    summarizer.reset_summarizer_for_testing()
    reset_memory_engine_for_testing()


@pytest.fixture
def store_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in [n for n in os.environ if n.startswith("MEMORY_SUMMARIZER")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_SUMMARIZER_PROVIDER", "fake")
    yield


@contextlib.asynccontextmanager
async def _store(path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None]:
    url = f"sqlite+aiosqlite:///{path}"
    monkeypatch.setenv("MEMTRUNK_CONFIG_DIR", str(path.parent))
    monkeypatch.setenv("MEMORY_DATABASE_URL", url)
    monkeypatch.setenv("MEMORY_DATABASE_DIRECT_URL", url)
    _reset()
    async with hooks_cli.local_memory():
        yield


async def _tool(user: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    _, reply = await hooks_cli.local_transport(user)(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
    )
    assert "result" in reply, reply
    return reply["result"]


async def _session(user: str, session_id: str = "s1") -> dict[str, Any]:
    await _tool(
        user,
        "memory_capture_turn",
        {
            "session_id": session_id,
            "project": PROJECT,
            "turns": [
                {
                    "role": "user",
                    "content": "I adopted a dog called Biscuit last weekend.",
                    "turn_id": "a",
                },
                {
                    "role": "assistant",
                    "content": "Congratulations on the new dog Biscuit.",
                    "turn_id": "b",
                },
            ],
        },
    )
    done = await _tool(
        user, "memory_consolidate", {"session_id": session_id, "project": PROJECT, "wait": True}
    )
    return done["structuredContent"]


async def _gates(user: str) -> tuple[bool, bool]:
    enabled = consolidation.memory_consolidation_enabled()
    deep = await consolidation.deep_memory_enabled_for(get_memory_sessionmaker(), user, PROJECT, {})
    return enabled, deep


async def test_the_helper_opens_the_deep_memory_gate_in_the_open_store_and_in_no_other(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _store(tmp_path / "a.db", monkeypatch):
        assert await _gates("u1") == (True, False)
        await hooks_cli.enable_local_deep_memory("u1", PROJECT)
        assert await _gates("u1") == (True, True)
        assert (await _gates("u2"))[1] is False
        assert (
            await consolidation.deep_memory_enabled_for(
                get_memory_sessionmaker(), "u1", "/another/project", {}
            )
            is False
        )
    async with _store(tmp_path / "b.db", monkeypatch):
        assert await _gates("u1") == (True, False)
        assert knob_store.knob_snapshot()["memoryConsolidationEnabled"] is True
    assert MEMORY_KNOB_DEFAULTS["memoryConsolidationEnabled"] is True


async def test_the_helper_is_idempotent_and_overrides_an_explicit_deep_off(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _store(tmp_path / "a.db", monkeypatch):
        async with get_memory_sessionmaker()() as session, session.begin():
            session.add(
                MemoryPrincipalProject(userId="u1", project=PROJECT, deepMemoryDisabled=True)
            )
        assert (await _gates("u1"))[1] is False
        await hooks_cli.enable_local_deep_memory("u1", PROJECT)
        await hooks_cli.enable_local_deep_memory("u1", PROJECT)
        assert await _gates("u1") == (True, True)


async def test_the_helper_leaves_the_consolidation_switch_alone(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _store(tmp_path / "a.db", monkeypatch):
        await api.set_memory_settings({"memoryConsolidationEnabled": False})
        await hooks_cli.enable_local_deep_memory("u1", PROJECT)
        assert await _gates("u1") == (False, True)
        assert (await _session("u1"))["consolidatedSessions"] == 0


async def test_the_helper_refuses_a_database_that_is_not_sqlite(
    store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Engine:
        class dialect:  # noqa: N801
            name = "postgresql"

    monkeypatch.setattr(hooks_cli, "get_memory_engine", lambda: Engine)
    with pytest.raises(ValueError, match="local SQLite store only"):
        await hooks_cli.enable_local_deep_memory("u1", PROJECT)


async def test_the_settings_helper_writes_in_the_open_store_and_in_no_other(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _store(tmp_path / "a.db", monkeypatch):
        await hooks_cli.set_local_memory_settings({"consolidationLookahead": 3})
        assert knob_store.knob_snapshot()["consolidationLookahead"] == 3
    async with _store(tmp_path / "b.db", monkeypatch):
        assert knob_store.knob_snapshot()["consolidationLookahead"] == 1


async def test_the_settings_helper_refuses_a_database_that_is_not_sqlite(
    store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Engine:
        class dialect:  # noqa: N801
            name = "postgresql"

    monkeypatch.setattr(hooks_cli, "get_memory_engine", lambda: Engine)
    with pytest.raises(ValueError, match="local SQLite store only"):
        await hooks_cli.set_local_memory_settings({"consolidationLookahead": 3})


async def test_a_project_row_for_deep_memory_leaves_recall_and_project_state_unchanged(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _store(tmp_path / "a.db", monkeypatch):
        for text in ("Biscuit is a golden retriever puppy.", "The trip to Banff was long."):
            await _tool(
                "u1", "memory_remember", {"content": text, "project": PROJECT, "kind": "episodic"}
            )
        arguments = {"query": "Biscuit puppy", "project": PROJECT, "k": 10}
        before = await _tool("u1", "memory_recall", arguments)
        status_before = (await _tool("u1", "memory_status", {"project": PROJECT}))[
            "structuredContent"
        ]
        await hooks_cli.enable_local_deep_memory("u1", PROJECT)
        after = await _tool("u1", "memory_recall", arguments)
        status_after = (await _tool("u1", "memory_status", {"project": PROJECT}))[
            "structuredContent"
        ]
    assert before["structuredContent"]["items"] == after["structuredContent"]["items"]
    keys = (
        "memoryEffectivelyActive",
        "projectInjectEnabled",
        "projectCaptureEnabled",
        "tierCounts",
    )
    assert {k: status_before[k] for k in keys} == {k: status_after[k] for k in keys}


async def test_consolidation_needs_the_deep_memory_row_and_then_writes_a_digest(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _store(tmp_path / "a.db", monkeypatch):
        assert consolidation.memory_consolidation_enabled() is True
        assert (await _session("u1", "no-row"))["consolidatedSessions"] == 0
        assert (await hooks_cli.consolidation_digests("u1"))["rows"] == 0
    async with _store(tmp_path / "b.db", monkeypatch):
        await hooks_cli.enable_local_deep_memory("u1", PROJECT)
        assert (await _session("u1", "both"))["consolidatedSessions"] == 1
        assert await hooks_cli.consolidation_digests("u1") == {
            "rows": 1,
            "sessions": 1,
            "extractive": 0,
        }
        assert await hooks_cli.consolidation_digests("u2") == {
            "rows": 0,
            "sessions": 0,
            "extractive": 0,
        }


async def test_the_extractive_fallback_is_told_apart_from_another_summarizer(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_SUMMARIZER_PROVIDER", "extractive")
    async with _store(tmp_path / "a.db", monkeypatch):
        await hooks_cli.enable_local_deep_memory("u1", PROJECT)
        assert (await _session("u1"))["consolidatedSessions"] == 1
        assert await hooks_cli.consolidation_digests("u1") == {
            "rows": 1,
            "sessions": 1,
            "extractive": 1,
        }
        status = (await _tool("u1", "memory_status", {"project": PROJECT}))["structuredContent"]
        assert status["llmEndpointConfigured"] is False


async def test_the_extractive_marker_matches_what_the_real_summarizer_writes() -> None:
    turns = [
        {
            "ts": "2023-05-08T13:56:00+00:00",
            "content": "I adopted a dog called Biscuit. It is nice.",
        },
        {"ts": "2023-05-08T13:57:00+00:00", "content": "Congratulations on the new dog Biscuit."},
    ]
    digest = await summarizer.ExtractiveSummarizer().digest_session(turns)
    assert hooks_cli._EXTRACTIVE_DIGEST.match(digest["summary"])
    fake = await summarizer.FakeSummarizer().digest_session(turns)
    assert not hooks_cli._EXTRACTIVE_DIGEST.match(f"{fake['title']}: {fake['summary']}")


async def test_the_switches_equal_the_effective_values_a_fresh_store_uses(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def effective() -> dict[str, Any]:
        return {
            "memorySynthesisEnabled": consolidation.synthesis_enabled(),
            "memoryDigestPitfallEnabled": summarizer.effective_digest_pitfall_enabled(),
            "memoryDedupAdjudicatorEnabled": adjudicator.adjudicator_enabled(),
            "memoryDedupAdjudicatorConfidenceBar": adjudicator.effective_adjudicator_confidence_bar(),
            "memoryDedupCandidateFloor": adjudicator.effective_dedup_candidate_floor(),
            "memoryKnownFactsEnabled": consolidation.known_facts_enabled(),
            "memoryKnownFactsK": consolidation.effective_known_facts_k(),
            "memoryKnownFactsMaxChars": summarizer.effective_known_facts_max_chars(),
            "memoryFactQualityGateEnabled": consolidation.fact_quality_gate_enabled(),
            "digestChunkChars": summarizer.effective_digest_chunk_chars(),
            "memoryConsolidationWindowChars": consolidation.effective_consolidation_window_chars(),
        }

    async with _store(tmp_path / "a.db", monkeypatch):
        assert hooks_cli.consolidation_switches() == await effective()
        assert set(hooks_cli.consolidation_switches()) == set(hooks_cli._CONSOLIDATION_SWITCHES)
    for name, value in (
        ("MEMORY_SYNTHESIS_ENABLED", "false"),
        ("MEMORY_DIGEST_PITFALL_ENABLED", "false"),
        ("MEMORY_DEDUP_ADJUDICATOR_ENABLED", "false"),
        ("MEMORY_KNOWN_FACTS_K", "3"),
        ("MEMORY_DIGEST_CHUNK_CHARS", "50000"),
        ("MEMORY_CONSOLIDATION_WINDOW_CHARS", "900000"),
    ):
        monkeypatch.setenv(name, value)
    async with _store(tmp_path / "b.db", monkeypatch):
        changed = hooks_cli.consolidation_switches()
        assert changed == await effective()
        assert changed["memorySynthesisEnabled"] is False and changed["memoryKnownFactsK"] == 3
        assert changed["digestChunkChars"] == 65_536
        assert changed["memoryConsolidationWindowChars"] == 500_000


def test_reading_the_switches_leaves_the_cached_settings_alone(
    store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    reset_settings_caches()
    hooks_cli.consolidation_switches()
    assert get_memory_settings.cache_info().currsize == 0


async def _turns_of_the_digest(session_id: str) -> str:
    async with get_memory_sessionmaker()() as session:
        rows = await session.scalars(
            select(SessionMemory.content).where(
                SessionMemory.role == "summary", SessionMemory.sessionId == session_id
            )
        )
        return " ".join(rows)


async def _capture_five(user: str, session_id: str) -> None:
    await _tool(
        user,
        "memory_capture_turn",
        {
            "session_id": session_id,
            "project": PROJECT,
            "turns": [
                {
                    "role": "user",
                    "content": f"Turn number {n} about the dog Biscuit.",
                    "turn_id": f"t{n}",
                }
                for n in range(5)
            ],
        },
    )


async def test_consolidate_wait_enriches_the_whole_session(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_ENRICHMENT_BATCH_SIZE", "2")
    async with _store(tmp_path / "a.db", monkeypatch):
        await hooks_cli.enable_local_deep_memory("u1", PROJECT)
        await _capture_five("u1", "s1")
        assert await hooks_cli.unenriched_turns("u1") == 5
        await _tool(
            "u1", "memory_consolidate", {"session_id": "s1", "project": PROJECT, "wait": True}
        )
        assert await hooks_cli.unenriched_turns("u1") == 0
        assert "(5 turns)" in await _turns_of_the_digest("s1")


async def test_draining_the_enrichment_enriches_every_waiting_turn(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_ENRICHMENT_BATCH_SIZE", "2")
    async with _store(tmp_path / "a.db", monkeypatch):
        await _capture_five("u1", "s1")
        assert await hooks_cli.drain_local_enrichment() == 5
        assert await hooks_cli.drain_local_enrichment() == 0
        assert await hooks_cli.unenriched_turns("u1") == 0


async def test_a_digest_maps_to_its_own_session_and_to_the_sessions_of_its_sources(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _store(tmp_path / "a.db", monkeypatch):
        await hooks_cli.enable_local_deep_memory("u1", PROJECT)
        await _session("u1", "s-one")
        await _session("u1", "s-two")
        coverage = await hooks_cli.digest_sessions("u1")
        assert sorted(coverage.values()) == [("s-one",), ("s-two",)]
        assert await hooks_cli.digest_sessions("u2") == {}
        async with get_memory_sessionmaker()() as session:
            rows = (
                await session.scalars(
                    select(SessionMemory).where(
                        SessionMemory.userId == "u1", SessionMemory.role == "summary"
                    )
                )
            ).all()
            by_session = {row.sessionId: row for row in rows}
            other_turn = await session.scalar(
                select(SessionMemory.id).where(
                    SessionMemory.userId == "u1",
                    SessionMemory.sessionId == "s-two",
                    SessionMemory.role != "summary",
                )
            )
            by_session["s-one"].sourceIds = [*(by_session["s-one"].sourceIds or []), other_turn]
            await session.commit()
        merged = await hooks_cli.digest_sessions("u1")
        assert merged[by_session["s-one"].id] == ("s-one", "s-two")
        assert merged[by_session["s-two"].id] == ("s-two",)


@pytest.mark.parametrize("model", ["claude-haiku-4-5", "claude-haiku-5-5"])
def test_the_case_spend_estimate_matches_the_estimates_of_the_package(
    store_env: None, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    monkeypatch.setenv("MEMORY_SUMMARIZER_MODEL", model)
    reset_settings_caches()
    chars = [20_000, 4_000]
    digests = [
        consolidation._estimate_digest_cost_usd([{"content": "x" * c}], chunks=1) for c in chars
    ]
    one_call = adjudicator._estimate_cost_usd("p" * 12_000)
    low, high = hooks_cli.estimated_case_spend(
        model, [(c, 1) for c in chars], adjudicator_prompt_chars=12_000
    )
    assert low == pytest.approx(sum(digests))
    assert high == pytest.approx(low + 2 * one_call)
    assert hooks_cli.estimated_case_spend(model, [], adjudicator_prompt_chars=1) == (0.0, 0.0)
    if model == "claude-haiku-5-5":
        assert low == pytest.approx(0.01) and high == pytest.approx(0.02)
    else:
        assert one_call > 0.02


async def test_the_drain_refuses_a_database_that_is_not_sqlite(
    store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Engine:
        class dialect:  # noqa: N801
            name = "postgresql"

    monkeypatch.setattr(hooks_cli, "get_memory_engine", lambda: Engine)
    with pytest.raises(ValueError, match="local SQLite store only"):
        await hooks_cli.drain_local_enrichment()


async def test_turns_that_a_failed_write_leaves_in_the_inbox_are_counted(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from memtrunk_memory.repositories import session_memory

    async with _store(tmp_path / "a.db", monkeypatch):
        await _capture_five("u1", "s1")
        await _capture_five("u2", "s1")
        assert await hooks_cli.unenriched_turns("u1") == 5
        assert await hooks_cli.unenriched_turns("nobody") == 0

        async def broken(*args: Any, **kwargs: Any) -> list[int]:
            raise OSError("disk full")

        with monkeypatch.context() as failing:
            failing.setattr(session_memory, "insert_memories", broken)
            assert await hooks_cli.drain_local_enrichment() == 0
            assert await hooks_cli.unenriched_turns("u1") == 5
        assert await hooks_cli.drain_local_enrichment() == 10
        assert await hooks_cli.unenriched_turns("u1") == 0


def test_forgetting_the_summarizer_settings_drops_the_cached_key(
    store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_SUMMARIZER_PROVIDER", "api")
    monkeypatch.setenv("MEMORY_SUMMARIZER_API_KEY", "key-in-the-cache")
    _reset()
    assert get_memory_settings().memory_summarizer_api_key == "key-in-the-cache"
    assert isinstance(summarizer.get_summarizer(), summarizer.ApiSummarizer)
    monkeypatch.delenv("MEMORY_SUMMARIZER_API_KEY")
    hooks_cli.forget_summarizer_settings()
    assert get_memory_settings().memory_summarizer_api_key == ""
    assert not isinstance(summarizer.get_summarizer(), summarizer.ApiSummarizer)


def test_the_fallback_cap_is_the_one_that_the_package_applies() -> None:
    from memtrunk_memory.repositories import fallback_summarizer

    assert hooks_cli.fallback_daily_cap_usd() == fallback_summarizer.DEFAULT_DAILY_CAP_USD == 1.0


def _subprocess_env(tmp_path: Path, **env: str) -> dict[str, str]:
    clean = {
        k: v for k, v in os.environ.items() if not k.startswith(("MEMORY_", "MEMTRUNK_", "HF_"))
    }
    return (
        clean
        | {
            "PYTHONPATH": os.pathsep.join(sys.path),
            "HOME": str(tmp_path / "home"),
            "MEMORY_EMBEDDING_PROVIDER": "none",
            "MEMORY_RERANKER_PROVIDER": "none",
        }
        | env
    )


def _memtrunk_executable(tmp_path: Path) -> str:
    """A one-file executable that runs this checkout, for ``--command``, which names one path."""
    path = tmp_path / "bin" / "memtrunk"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -m memtrunk_memory "$@"\n')
    path.chmod(0o755)
    return str(path)


def _install_hooks(tmp_path: Path, client: str = "claude-code") -> dict[str, Any]:
    """Run ``hooks install`` and return the settings file that it wrote."""
    command = _memtrunk_executable(tmp_path)
    done = subprocess.run(
        [
            command,
            "hooks",
            "install",
            "--client",
            client,
            "--target-dir",
            str(tmp_path / "client"),
            "--data-dir",
            str(tmp_path / "data"),
            "--command",
            command,
            "--no-model-download",
        ],
        capture_output=True,
        text=True,
        env=_subprocess_env(tmp_path),
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    config = {"claude-code": ".claude/settings.json", "gemini": ".gemini/settings.json"}[client]
    return json.loads((tmp_path / "client" / config).read_text())


def _installed_command(settings: dict[str, Any], name: str) -> list[str]:
    hook = next(
        hook
        for groups in settings["hooks"].values()
        for group in groups
        for hook in group["hooks"]
        if f" hook {name} " in hook["command"]
    )
    return shlex.split(hook["command"])


def _run_installed(
    tmp_path: Path, command: list[str], event: dict[str, Any], *extra: str, **env: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [*command, *extra],
        input=json.dumps(event),
        capture_output=True,
        text=True,
        env=_subprocess_env(tmp_path, **env),
        timeout=120,
    )


def _old_exchange(tmp_path: Path, name: str, user: str, assistant: str) -> Path:
    """A transcript of one exchange from long ago, so its session counts as idle."""
    path = tmp_path / f"{name}.jsonl"
    entries = [
        {"type": "user", "message": {"content": user}, "uuid": f"{name}-u", "timestamp": WHEN},
        {
            "type": "assistant",
            "message": {"content": assistant},
            "uuid": f"{name}-a",
            "timestamp": WHEN,
        },
    ]
    path.write_text("\n".join(json.dumps(entry) for entry in entries))
    return path


WHEN = "2020-01-01T00:00:00+00:00"
EXCHANGES = {
    "walks": (
        "I adopted a dog called Biscuit last weekend.",
        "Congratulations on the new dog Biscuit. Long walks suit a young dog.",
    ),
    "garden": (
        "I planted three apple trees behind the cottage this spring.",
        "Apple trees need pruning in the winter months.",
    ),
}


def _capture_old_sessions(tmp_path: Path, settings: dict[str, Any], **env: str) -> list[str]:
    outputs = []
    for name, (user, assistant) in EXCHANGES.items():
        done = _run_installed(
            tmp_path,
            _installed_command(settings, "capture-turn"),
            {"session_id": f"s-{name}", "cwd": PROJECT},
            "--transcript-path",
            str(_old_exchange(tmp_path, name, user, assistant)),
            **env,
        )
        assert done.returncode == 0, done.stderr
        outputs += [done.stdout, done.stderr]
    return outputs


@pytest.mark.parametrize(
    ("protocol", "path", "credential"),
    [("anthropic", ANTHROPIC_PATH, KEY), ("openai", OPENAI_PATH, f"Bearer {KEY}")],
)
async def test_the_installed_hooks_write_llm_digests_that_recall_returns(
    tmp_path: Path,
    store_env: None,
    monkeypatch: pytest.MonkeyPatch,
    protocol: str,
    path: str,
    credential: str,
) -> None:
    settings = _install_hooks(tmp_path)
    with summarizer_stub() as (url, calls):
        env = {
            "MEMORY_SUMMARIZER_API_KEY": KEY,
            "MEMORY_SUMMARIZER_BASE_URL": url,
            "MEMORY_SUMMARIZER_PROTOCOL": protocol,
            "MEMORY_SUMMARIZER_MODEL": "some-model",
        }
        outputs = _capture_old_sessions(tmp_path, settings, **env)
        done = _run_installed(
            tmp_path,
            _installed_command(settings, "consolidate"),
            {"session_id": "s-now", "cwd": PROJECT},
            **env,
        )
        assert done.returncode == 0 and done.stderr == "", done.stderr
        recalled = _run_installed(
            tmp_path,
            _installed_command(settings, "recall"),
            {"session_id": "s-now", "cwd": PROJECT, "prompt": "Which walks does Biscuit get?"},
            **env,
        )
    assert recalled.returncode == 0 and recalled.stderr == "", recalled.stderr
    assert set(calls.paths) == {path}
    assert len(calls.paths) >= len(EXCHANGES)
    assert set(calls.credentials) == {credential}
    assert "Walk Biscuit before breakfast" in recalled.stdout
    async with _store(tmp_path / "data" / "memtrunk.db", monkeypatch):
        assert await hooks_cli.consolidation_digests(USER) == {
            "rows": len(EXCHANGES),
            "sessions": len(EXCHANGES),
            "extractive": 0,
        }
    assert KEY not in "".join(
        [*outputs, done.stdout, done.stderr, recalled.stdout, recalled.stderr]
    )


async def test_without_a_summarizer_key_the_gate_stays_closed_and_raw_turns_still_recall(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _install_hooks(tmp_path)
    with summarizer_stub() as (url, calls):
        env = {"MEMORY_SUMMARIZER_BASE_URL": url}
        _capture_old_sessions(tmp_path, settings, **env)
        done = _run_installed(
            tmp_path,
            _installed_command(settings, "consolidate"),
            {"session_id": "s-now", "cwd": PROJECT},
            **env,
        )
        recalled = _run_installed(
            tmp_path,
            _installed_command(settings, "recall"),
            {
                "session_id": "s-now",
                "cwd": PROJECT,
                "prompt": "When should the apple trees be pruned?",
            },
            **env,
        )
    assert done.returncode == 0 and done.stderr == "", done.stderr
    assert recalled.returncode == 0 and recalled.stderr == "", recalled.stderr
    assert calls.paths == []
    assert "Apple trees need pruning in the winter months." in recalled.stdout
    async with _store(tmp_path / "data" / "memtrunk.db", monkeypatch):
        assert await hooks_cli.consolidation_digests(USER) == {
            "rows": 0,
            "sessions": 0,
            "extractive": 0,
        }
        assert await _gates(USER) == (True, False)
        async with get_memory_sessionmaker()() as session:
            assert (await session.scalars(select(MemoryPrincipalProject))).all() == []
        status = (await _tool(USER, "memory_status", {"project": PROJECT}))["structuredContent"]
        assert status["llmEndpointConfigured"] is False
        assert LOCAL_NO_SUMMARIZER_WARNING in status["warnings"]


async def _job_texts(user: str) -> list[str]:
    """Every column of every consolidation job, as text, for a search for a secret."""
    async with get_memory_sessionmaker()() as session:
        rows = (await session.execute(text("SELECT * FROM consolidation_job"))).all()
    return [str(value) for row in rows for value in row]


@pytest.mark.parametrize("status", [401, 500])
async def test_a_failing_endpoint_leaves_the_sessions_queued_and_leaks_no_key(
    tmp_path: Path,
    store_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    status: int,
) -> None:
    settings = _install_hooks(tmp_path)
    with summarizer_stub(status=status) as (url, calls):
        env = {"MEMORY_SUMMARIZER_API_KEY": KEY, "MEMORY_SUMMARIZER_BASE_URL": url}
        outputs = _capture_old_sessions(tmp_path, settings, **env)
        done = _run_installed(
            tmp_path,
            _installed_command(settings, "consolidate"),
            {"session_id": "s-now", "cwd": PROJECT},
            **env,
        )
        assert done.returncode == 0, done.stderr
        assert calls.paths
        monkeypatch.delenv("MEMORY_SUMMARIZER_PROVIDER")
        monkeypatch.setenv("MEMORY_SUMMARIZER_API_KEY", KEY)
        monkeypatch.setenv("MEMORY_SUMMARIZER_BASE_URL", url)
        async with _store(tmp_path / "data" / "memtrunk.db", monkeypatch):
            assert (await hooks_cli.consolidation_digests(USER))["rows"] == 0
            async with get_memory_sessionmaker()() as session, session.begin():
                await session.execute(
                    text(
                        "UPDATE consolidation_job SET \"nextAttemptAt\" = '2000-01-01T00:00:00.000Z'"
                    )
                )
            with caplog.at_level("DEBUG", logger="memtrunk_memory"):
                await hooks_cli._consolidate_with(USER, [PROJECT], _tick)
            jobs = await _job_texts(USER)
    assert any("s-garden" in value for value in jobs)
    assert "session digest failed" in caplog.text
    assert "session digest failed" in done.stderr
    assert KEY not in "".join([*outputs, done.stdout, done.stderr, caplog.text, *jobs])
    assert KEY not in "".join(capsys.readouterr())


async def _tick() -> None:
    await consolidation.run_memory_consolidation_tick(get_memory_sessionmaker())


def test_install_gives_the_consolidate_hook_the_limits_of_each_client(tmp_path: Path) -> None:
    claude = _install_hooks(tmp_path / "a", "claude-code")
    gemini = _install_hooks(tmp_path / "b", "gemini")
    claude_hooks = {
        h["command"].split()[-3]: h for g in claude["hooks"]["Stop"] for h in g["hooks"]
    }
    gemini_hooks = {h["name"]: h for g in gemini["hooks"]["AfterAgent"] for h in g["hooks"]}
    assert claude_hooks["consolidate"]["async"] is True
    assert claude_hooks["consolidate"]["timeout"] > hooks_cli._CONSOLIDATE_BUDGET_SEC
    assert (
        "timeout" not in claude_hooks["capture-turn"]
        and "async" not in claude_hooks["capture-turn"]
    )
    assert (
        gemini_hooks["memtrunk-consolidate"]["timeout"] > hooks_cli._CONSOLIDATE_BUDGET_SEC * 1000
    )
    assert gemini_hooks["memtrunk-consolidate"]["timeout"] < 60_000
    assert "timeout" not in gemini_hooks["memtrunk-capture-turn"]


def test_a_second_install_adds_the_limits_to_a_consolidate_hook_of_an_older_install(
    tmp_path: Path,
) -> None:
    settings = _install_hooks(tmp_path)
    path = tmp_path / "client" / ".claude" / "settings.json"
    for group in settings["hooks"]["Stop"]:
        for hook in group["hooks"]:
            hook.pop("timeout", None)
            hook.pop("async", None)
    path.write_text(json.dumps(settings))
    again = _install_hooks(tmp_path)
    stop = [h for g in again["hooks"]["Stop"] for h in g["hooks"]]
    assert len(stop) == 2
    assert [h["async"] for h in stop if " hook consolidate " in h["command"]] == [True]


@pytest.mark.parametrize("text", ["0", "-1", "soon"])
def test_the_time_limit_must_be_a_positive_number_of_seconds(text: str) -> None:
    import argparse

    with pytest.raises(argparse.ArgumentTypeError, match="positive number of seconds"):
        hooks_cli._seconds(text)
    assert hooks_cli._seconds("0.5") == 0.5


def _hook_args(data_dir: Path, *argv: str) -> Namespace:
    from memtrunk_memory.__main__ import _parser

    return _parser().parse_args(["hook", "consolidate", "--data-dir", str(data_dir), *argv])


async def _old_capture(user: str, session_id: str, text: str, project: str = PROJECT) -> None:
    await _tool(
        user,
        "memory_capture_turn",
        {
            "session_id": session_id,
            "project": project,
            "turns": [
                {"role": "user", "content": text, "turn_id": f"{session_id}-u", "ts": WHEN},
                {
                    "role": "assistant",
                    "content": f"Noted: {text}",
                    "turn_id": f"{session_id}-a",
                    "ts": WHEN,
                },
            ],
        },
    )
    await hooks_cli.drain_local_enrichment()


@pytest.mark.parametrize("sessions", [1, 3], ids=["one session", "three sessions, one at a time"])
async def test_a_consolidation_that_misses_its_budget_stays_queued_and_a_second_run_finishes_it(
    tmp_path: Path,
    store_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    sessions: int,
) -> None:
    release = asyncio.Event()
    started = asyncio.Event()
    digested: list[int] = []

    async def digest(self: summarizer.ApiSummarizer, turns: list[dict[str, Any]], **_: Any) -> Any:
        started.set()
        await release.wait()
        digested.append(len(turns))
        return await summarizer.FakeSummarizer().digest_session(turns)

    db = tmp_path / "data" / "memtrunk.db"
    db.parent.mkdir()
    monkeypatch.setattr(summarizer.ApiSummarizer, "digest_session", digest)
    async with _store(db, monkeypatch):
        await api.set_memory_settings({"consolidationMaxConcurrency": 1})
        for n in range(sessions):
            await _old_capture(USER, f"s-slow-{n}", f"I keep {n + 2} bees in the orchard.")
    monkeypatch.delenv("MEMORY_SUMMARIZER_PROVIDER")
    monkeypatch.setenv("MEMORY_SUMMARIZER_API_KEY", KEY)
    monkeypatch.setenv("MEMORY_SUMMARIZER_BASE_URL", "http://127.0.0.1:9")
    event = {"session_id": "s-live", "cwd": PROJECT}
    monkeypatch.setattr(hooks_cli, "run_memory_migrations_upgrade_head", lambda: None)

    async def counts() -> tuple[dict[str, int], list[str]]:
        async with _store(db, monkeypatch):
            return await hooks_cli.consolidation_digests(USER), await _job_states()

    limit = 0.5
    while not started.is_set():
        _reset()
        args = _hook_args(db.parent, "--time-limit", str(limit))
        await hooks_cli._run_hook_within_budget(args, event)
        assert "memtrunk hook consolidate: time limit reached" in capsys.readouterr().err
        limit *= 2
    assert await counts() == (
        {"rows": 0, "sessions": 0, "extractive": 0},
        ["pending"] * sessions,
    )

    release.set()
    _reset()
    await hooks_cli._run_hook_within_budget(_hook_args(db.parent, "--time-limit", "30"), event)
    done = ({"rows": sessions, "sessions": sessions, "extractive": 0}, ["done"] * sessions)
    assert await counts() == done

    _reset()
    await hooks_cli._run_hook_within_budget(_hook_args(db.parent, "--time-limit", "30"), event)
    assert await counts() == done
    assert digested == [2] * sessions


async def _job_states() -> list[str]:
    async with get_memory_sessionmaker()() as session:
        rows = await session.execute(text("SELECT status FROM consolidation_job ORDER BY id"))
        return [status for (status,) in rows.all()]


async def _service_status() -> dict[str, Any]:
    from memtrunk_memory import mcp_server

    actor = mcp_server.mcp_actor(USER, request_path="/mcp")
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "memory_status", "arguments": {"project": PROJECT}},
    }
    _, reply = await mcp_server.handle_payload(actor, "/mcp", payload)
    return reply["result"]["structuredContent"]


async def test_service_gate_is_unchanged(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A summarizer key alone never opens the gate, and the service has no code that opens it."""
    from memtrunk_memory.shared.settings import MemorySettings

    monkeypatch.delenv("MEMORY_SUMMARIZER_PROVIDER")
    monkeypatch.setenv("MEMORY_SUMMARIZER_API_KEY", KEY)
    with monkeypatch.context() as unset:
        unset.delenv("MEMORY_EMBEDDING_PROVIDER")
        service = MemorySettings()
    reset_settings_caches()
    assert service.memory_embedding_provider == "remote"
    assert (service.memory_summarizer_protocol, service.memory_summarizer_base_url) == (
        "anthropic",
        "",
    )
    assert summarizer.ApiSummarizer()._resolved_base() == summarizer.instance_gateway_url()

    db = tmp_path / "data" / "memtrunk.db"
    db.parent.mkdir()
    async with _store(db, monkeypatch):
        await _old_capture(USER, "s-old", "I keep two bees in the orchard behind the barn.")
        assert await consolidation.run_memory_consolidation_tick(get_memory_sessionmaker()) == 0
        assert await _gates(USER) == (True, False)
        assert (await hooks_cli.consolidation_digests(USER))["rows"] == 0
        async with get_memory_sessionmaker()() as session:
            assert (await session.scalars(select(MemoryPrincipalProject))).all() == []
        status = await _service_status()
        assert status["warnings"] == []
        monkeypatch.setattr(fallback_summarizer, "DEFAULT_DAILY_CAP_USD", 0.0)
        over_cap = await resolve_summarizer_for_user(get_memory_sessionmaker(), USER, "digest")
        assert [type(c) for c in over_cap] == [summarizer.ExtractiveSummarizer]
        monkeypatch.delenv("MEMORY_SUMMARIZER_API_KEY")
        reset_settings_caches()
        summarizer.reset_summarizer_for_testing()
        assert (await _service_status())["warnings"] == [NO_ENDPOINT_WARNING]

    probe = "import sys, memtrunk_memory.app; print('memtrunk_memory.hooks_cli' in sys.modules)"
    done = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=_subprocess_env(tmp_path),
        timeout=120,
    )
    assert done.stdout.strip() == "False", done.stderr


async def test_the_hook_leaves_a_project_that_the_user_turned_off_closed(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _store(tmp_path / "a.db", monkeypatch):
        async with get_memory_sessionmaker()() as session, session.begin():
            session.add(
                MemoryPrincipalProject(userId=USER, project=PROJECT, deepMemoryDisabled=True)
            )
        await hooks_cli._open_deep_gate(USER, PROJECT)
        assert (await _gates(USER))[1] is False
        await hooks_cli._open_deep_gate(USER, "/work/another")
        assert await consolidation.deep_memory_enabled_for(
            get_memory_sessionmaker(), USER, "/work/another", {}
        )


CAPTURE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/call",
    "params": {"name": "memory_capture_turn", "arguments": {"project": PROJECT, "turns": []}},
}
RECALL = {**CAPTURE, "id": 2, "params": {"name": "memory_recall", "arguments": {"query": "bees"}}}


async def test_the_mcp_server_consolidates_in_its_own_drain_and_no_recall_waits_for_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io

    monkeypatch.setattr(hooks_cli, "_HOOK_BUDGET_SEC", 0.05)
    blocked, seen = asyncio.Event(), []

    async def send(payload: Any) -> tuple[int, Any]:
        return 200, {"jsonrpc": "2.0", "id": payload["id"], "result": {"isError": False}}

    async def consolidate(projects: set[str]) -> None:
        seen.append(set(projects))
        await blocked.wait()

    stdin = io.StringIO(json.dumps(CAPTURE) + "\n" + json.dumps(RECALL) + "\n")
    stdout = io.StringIO()
    await hooks_cli.run_mcp_stdio(send, stdin, stdout, None, consolidate)
    assert len(seen) == 1 and seen[0] <= {PROJECT}
    assert [json.loads(line)["id"] for line in stdout.getvalue().splitlines()] == [1, 2]


async def test_the_mcp_server_starts_consolidation_once_and_after_each_good_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io

    seen: list[set[str]] = []

    async def send(payload: Any) -> tuple[int, Any]:
        failed = payload["id"] == 3
        return 200, {"jsonrpc": "2.0", "id": payload["id"], "result": {"isError": failed}}

    async def consolidate(projects: set[str]) -> None:
        seen.append(set(projects))
        await asyncio.sleep(0)

    recall = {**RECALL, "params": {"name": "memory_recall", "arguments": {"project": "/p/a"}}}
    failed = {**recall, "id": 3}
    stdin = io.StringIO("".join(json.dumps(m) + "\n" for m in (RECALL, recall, failed, CAPTURE)))
    await hooks_cli.run_mcp_stdio(send, stdin, io.StringIO(), None, consolidate)
    assert seen[-1] == {PROJECT}
    assert 3 <= len(seen) <= 4


async def test_the_mcp_consolidation_drain_runs_only_with_a_summarizer_and_opens_the_captured_project(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    ticks: list[int] = []

    async def tick(sm: Any) -> int:
        ticks.append(1)
        return 0

    async def due(sm: Any) -> bool:
        return True

    monkeypatch.setattr(hooks_cli, "run_memory_consolidation_tick", tick)
    monkeypatch.setattr(hooks_cli, "consolidation_work_due", due)
    project = _home(tmp_path, monkeypatch) / "pa"
    monkeypatch.chdir(project)
    async with _store(tmp_path / "a.db", monkeypatch):
        drain = hooks_cli._consolidate_for_mcp(USER)
        await drain({str(project)})
        assert ticks == [] and await _gate_rows() == []

    monkeypatch.delenv("MEMORY_SUMMARIZER_PROVIDER")
    monkeypatch.setenv("MEMORY_SUMMARIZER_API_KEY", KEY)
    async with _store(tmp_path / "b.db", monkeypatch):
        await hooks_cli._consolidate_for_mcp(USER)({str(project)})
        assert ticks == [1] and await _gate_rows() == [str(project)]


async def test_a_failing_mcp_consolidation_never_ends_the_server_and_names_no_key(
    tmp_path: Path,
    store_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError(f"cannot reach the endpoint with {KEY}")

    monkeypatch.setattr(hooks_cli, "_consolidate_with", broken)
    monkeypatch.delenv("MEMORY_SUMMARIZER_PROVIDER")
    monkeypatch.setenv("MEMORY_SUMMARIZER_API_KEY", KEY)
    async with _store(tmp_path / "a.db", monkeypatch):
        await hooks_cli._consolidate_for_mcp(USER)({PROJECT})
    assert capsys.readouterr().err == "memtrunk mcp: consolidation failed: RuntimeError\n"


async def test_wait_has_a_hard_upper_bound_that_the_caller_sets(
    tmp_path: Path,
    store_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    release, started = asyncio.Event(), asyncio.Event()

    async def digest(self: summarizer.ApiSummarizer, turns: list[dict[str, Any]], **_: Any) -> Any:
        started.set()
        await release.wait()
        return await summarizer.FakeSummarizer().digest_session(turns)

    db = tmp_path / "data" / "memtrunk.db"
    db.parent.mkdir()
    monkeypatch.setattr(summarizer.ApiSummarizer, "digest_session", digest)
    async with _store(db, monkeypatch):
        await _old_capture(USER, "s-wait", "I keep two bees in the orchard behind the barn.")
    monkeypatch.delenv("MEMORY_SUMMARIZER_PROVIDER")
    monkeypatch.setenv("MEMORY_SUMMARIZER_API_KEY", KEY)
    monkeypatch.setenv("MEMORY_SUMMARIZER_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(hooks_cli, "run_memory_migrations_upgrade_head", lambda: None)
    event = {"session_id": "s-wait", "cwd": PROJECT}

    limit = 0.5
    while not started.is_set():
        _reset()
        args = _hook_args(db.parent, "--wait", "--time-limit", str(limit))
        await hooks_cli._run_hook_within_budget(args, event)
        assert "memtrunk hook consolidate: time limit reached" in capsys.readouterr().err
        limit *= 2
    async with _store(db, monkeypatch):
        assert (await hooks_cli.consolidation_digests(USER))["rows"] == 0
        assert "claimed" not in await _job_states()

    release.set()
    _reset()
    await hooks_cli._run_hook_within_budget(_hook_args(db.parent, "--wait"), event)
    async with _store(db, monkeypatch):
        assert (await hooks_cli.consolidation_digests(USER))["rows"] == 1


async def test_a_recall_over_mcp_asks_the_drain_to_give_vectors_to_rows_without_one() -> None:
    import io

    runs: list[str] = []

    async def send(payload: Any) -> tuple[int, Any]:
        return 200, {"jsonrpc": "2.0", "id": payload["id"], "result": {"isError": False}}

    async def after_capture() -> None:
        runs.append("drain")

    stdin = io.StringIO(json.dumps(RECALL) + "\n")
    await hooks_cli.run_mcp_stdio(send, stdin, io.StringIO(), after_capture)
    assert runs == ["drain"]


def _use_llm(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    monkeypatch.delenv("MEMORY_SUMMARIZER_PROVIDER", raising=False)
    monkeypatch.setenv("MEMORY_SUMMARIZER_API_KEY", KEY)
    monkeypatch.setenv("MEMORY_SUMMARIZER_BASE_URL", url)
    monkeypatch.setattr(hooks_cli, "run_memory_migrations_upgrade_head", lambda: None)


async def _consolidate_hook(db: Path, monkeypatch: pytest.MonkeyPatch, cwd: str = PROJECT) -> None:
    _reset()
    args = _hook_args(db.parent, "--time-limit", "60")
    await hooks_cli._run_hook_within_budget(args, {"session_id": "s-live", "cwd": cwd})


async def _outcome(db: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, int], list[str]]:
    async with _store(db, monkeypatch):
        return await hooks_cli.consolidation_digests(USER), sorted(await _job_states())


async def test_the_spend_cap_leaves_the_next_session_queued_and_writes_no_extractive_digest(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "data" / "memtrunk.db"
    db.parent.mkdir()
    async with _store(db, monkeypatch):
        await api.set_memory_settings({"dailyDigestSpendCapUsd": 0.001})
        for n in range(2):
            await _old_capture(USER, f"s-cap-{n}", f"I keep {n + 2} bees in the orchard.")
    with summarizer_stub() as (url, calls):
        _use_llm(monkeypatch, url)
        await _consolidate_hook(db, monkeypatch)
    assert set(calls.paths) == {ANTHROPIC_PATH}
    digests, states = await _outcome(db, monkeypatch)
    assert digests == {"rows": 1, "sessions": 1, "extractive": 0}
    assert states == ["done", "pending"]


async def test_past_the_fallback_cap_the_job_waits_for_the_next_day_and_status_says_so(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fallback_summarizer, "DEFAULT_DAILY_CAP_USD", 0.004)
    db = tmp_path / "data" / "memtrunk.db"
    db.parent.mkdir()
    async with _store(db, monkeypatch):
        await _old_capture(USER, "s-first", "I keep two bees in the orchard.")
    with summarizer_stub() as (url, calls):
        _use_llm(monkeypatch, url)
        await _consolidate_hook(db, monkeypatch)
        async with _store(db, monkeypatch):
            await _old_capture(USER, "s-second", "I planted three apple trees this spring.")
        calls_before = len(calls.paths)
        await _consolidate_hook(db, monkeypatch)
        assert len(calls.paths) == calls_before
        digests, states = await _outcome(db, monkeypatch)
        assert digests == {"rows": 1, "sessions": 1, "extractive": 0}
        assert states == ["done", "pending"]
        async with _store(db, monkeypatch):
            status = (await _tool(USER, "memory_status", {"project": PROJECT}))["structuredContent"]
            queued = await _tool(
                USER, "memory_consolidate", {"session_id": "s-x", "project": PROJECT}
            )
            assert queued["structuredContent"]["consolidationEnabled"] is False
            async with get_memory_sessionmaker()() as session:
                waits = (
                    (
                        await session.execute(
                            text(
                                "SELECT \"nextAttemptAt\" FROM consolidation_job WHERE status = 'pending' AND \"sessionId\" = 's-second'"
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
    [line] = [w for w in status["warnings"] if w.startswith("Consolidation is paused")]
    assert "daily cap of 0.00 USD" in line and "resumes at" in line
    assert status["consolidationEnabled"] is False
    assert status["consolidationResumesAt"] in line
    assert waits and all(w >= status["consolidationResumesAt"][:10] for w in waits)


async def test_a_failed_spend_read_leaves_the_job_queued_and_writes_no_extractive_digest(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = digest_spend.get_daily_cost

    async def get_daily_cost(sm: Any, **kwargs: Any) -> float:
        if kwargs.get("session") is not None:
            raise RuntimeError("the spend table is locked")
        return await real(sm, **kwargs)

    monkeypatch.setattr(digest_spend, "get_daily_cost", get_daily_cost)
    db = tmp_path / "data" / "memtrunk.db"
    db.parent.mkdir()
    async with _store(db, monkeypatch):
        await _old_capture(USER, "s-read", "I keep two bees in the orchard.")
    with summarizer_stub() as (url, calls):
        _use_llm(monkeypatch, url)
        await _consolidate_hook(db, monkeypatch)
    assert calls.paths == []
    assert await _outcome(db, monkeypatch) == (
        {"rows": 0, "sessions": 0, "extractive": 0},
        ["pending"],
    )


async def test_codex_consolidates_through_memtrunk_mcp_after_a_recall_only(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3
    import tomllib

    project = tmp_path / "project"
    project.mkdir()
    command = _memtrunk_executable(tmp_path)
    data = tmp_path / "data"
    done = subprocess.run(
        [command, "hooks", "install", "--client", "codex", "--no-model-download"]
        + ["--target-dir", str(tmp_path / "client"), "--data-dir", str(data)]
        + ["--command", command],
        capture_output=True,
        text=True,
        env=_subprocess_env(tmp_path),
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    config = tomllib.loads((tmp_path / "client" / ".codex" / "config.toml").read_text())
    event = {
        "type": "agent-turn-complete",
        "thread-id": "codex-1",
        "cwd": str(project),
        "input-messages": ["I keep two bees in the orchard behind the barn."],
        "last-assistant-message": "Two beehives need a summer inspection every week.",
    }
    notified = subprocess.run(
        [*shlex.split(config["notify"][0]), *config["notify"][1:], json.dumps(event)],
        capture_output=True,
        text=True,
        env=_subprocess_env(tmp_path),
        timeout=120,
    )
    assert notified.returncode == 0, notified.stderr
    with sqlite3.connect(data / "memtrunk.db") as db:
        db.execute("UPDATE session_memory SET ts = '2020-01-01T00:00:00.000Z'")

    server = config["mcp_servers"]["memtrunk"]
    recall = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "memory_recall", "arguments": {"query": "bees"}},
    }
    with summarizer_stub() as (url, calls):
        env = _subprocess_env(
            tmp_path, MEMORY_SUMMARIZER_API_KEY=KEY, MEMORY_SUMMARIZER_BASE_URL=url
        )
        proc = subprocess.Popen(
            [*shlex.split(server["command"]), *server["args"]],
            cwd=project,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        assert proc.stdin and proc.stdout
        proc.stdin.write(json.dumps(recall) + "\n")
        proc.stdin.flush()
        assert json.loads(proc.stdout.readline())["id"] == 1
        while not calls.paths and proc.poll() is None:
            await asyncio.sleep(0.05)
        _, err = proc.communicate(timeout=60)
    assert proc.returncode == 0, err
    assert set(calls.paths) == {ANTHROPIC_PATH}
    assert KEY not in err
    async with _store(data / "memtrunk.db", monkeypatch):
        assert (await hooks_cli.consolidation_digests(USER))["rows"] == 1


async def test_a_hook_with_a_key_and_nothing_to_do_loads_no_model_and_runs_no_tick(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    loads: list[float] = []
    ticks: list[int] = []

    async def warm_up(seconds: float) -> None:
        loads.append(seconds)

    async def tick(sm: Any) -> int:
        ticks.append(1)
        return 0

    monkeypatch.setattr(hooks_cli, "_lexical_unless_ready", warm_up)
    monkeypatch.setattr(hooks_cli, "run_memory_consolidation_tick", tick)
    db = tmp_path / "data" / "memtrunk.db"
    db.parent.mkdir()
    async with _store(db, monkeypatch):
        await _tool(USER, "memory_status", {"project": PROJECT})
    _use_llm(monkeypatch, "http://127.0.0.1:9")
    await _consolidate_hook(db, monkeypatch)
    assert (loads, ticks) == ([], [])
    assert await _gates_in(db, monkeypatch) == (True, False)

    async with _store(db, monkeypatch):
        await _old_capture(USER, "s-idle", "I keep two bees in the orchard.")
    await _consolidate_hook(db, monkeypatch)
    assert (loads, ticks) == ([hooks_cli._CONSOLIDATE_MODEL_SEC], [1])


async def _gates_in(db: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[bool, bool]:
    async with _store(db, monkeypatch):
        return await _gates(USER)


async def test_two_first_hooks_at_once_open_the_gate_without_an_integrity_error(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _store(tmp_path / "a.db", monkeypatch):
        await asyncio.gather(*(hooks_cli.enable_local_deep_memory(USER, PROJECT) for _ in range(8)))
        assert await _gates(USER) == (True, True)
        async with get_memory_sessionmaker()() as session:
            rows = (await session.scalars(select(MemoryPrincipalProject))).all()
        assert [(r.userId, r.project, r.deepMemoryEnabled) for r in rows] == [(USER, PROJECT, True)]


def _home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A home directory with two projects below it, as the home directory of this test."""
    home = (tmp_path / "home").resolve()
    for name in ("pa", "pb"):
        (home / name).mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    return home


async def _gate_rows() -> list[str]:
    async with get_memory_sessionmaker()() as session:
        rows = (await session.scalars(select(MemoryPrincipalProject))).all()
    return sorted(row.project for row in rows if row.deepMemoryEnabled)


def _rpc(name: str, arguments: dict[str, Any], id: int = 1) -> str:
    call = {"name": name, "arguments": arguments}
    return json.dumps({"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": call}) + "\n"


class _Server:
    """Two sessions from long ago in two projects, then ``memtrunk mcp`` in a working directory."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.db = tmp_path / "data" / "memtrunk.db"
        self.monkeypatch = monkeypatch
        self.home = _home(tmp_path, monkeypatch)
        self.db.parent.mkdir()

    async def capture_old_sessions(self) -> None:
        async with _store(self.db, self.monkeypatch):
            for name in ("pa", "pb"):
                project = str(self.home / name)
                await _old_capture(USER, f"s-{name}", f"I keep two bees at {name}.", project)

    async def serve(self, cwd: Path, *messages: str) -> tuple[Any, list[str], int]:
        """Run the server in *cwd* over *messages*. Returns the stub calls, the gate rows and the
        number of drain runs."""
        import io

        runs: list[int] = []
        self.monkeypatch.setattr(hooks_cli, "_HOOK_BUDGET_SEC", 60.0)
        with summarizer_stub() as (url, calls):
            _use_llm(self.monkeypatch, url)
            self.monkeypatch.chdir(cwd)
            async with _store(self.db, self.monkeypatch):
                real = hooks_cli._consolidate_for_mcp(USER)

                async def counted(projects: set[str]) -> None:
                    runs.append(1)
                    await real(projects)

                stdin = io.StringIO("".join(messages))
                await hooks_cli.run_mcp_stdio(
                    hooks_cli.local_transport(USER), stdin, io.StringIO(), None, counted
                )
                return calls, await _gate_rows(), len(runs)

    async def digested(self) -> dict[str, int]:
        async with _store(self.db, self.monkeypatch):
            return await hooks_cli.consolidation_digests(USER)


async def test_a_recall_that_names_the_root_opens_no_gate_and_digests_nothing(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _Server(tmp_path, monkeypatch)
    await server.capture_old_sessions()
    calls, gates, _ = await server.serve(
        server.home, _rpc("memory_recall", {"query": "bees", "project": "/"})
    )
    assert gates == [] and calls.paths == []
    assert (await server.digested())["rows"] == 0


async def test_a_recall_that_names_a_real_project_opens_no_gate(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _Server(tmp_path, monkeypatch)
    await server.capture_old_sessions()
    named = str(server.home / "pa")
    calls, gates, _ = await server.serve(
        server.home, _rpc("memory_recall", {"query": "bees", "project": named})
    )
    assert gates == [] and calls.paths == []
    assert (await server.digested())["rows"] == 0


async def test_a_server_started_in_the_home_directory_opens_no_gate_and_digests_nothing(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _Server(tmp_path, monkeypatch)
    await server.capture_old_sessions()
    for cwd in (server.home, server.home.parent, Path(server.home.anchor)):
        calls, gates, runs = await server.serve(cwd)
        assert (gates, calls.paths, runs) == ([], [], 1)
    assert (await server.digested())["rows"] == 0


async def test_a_server_started_in_a_project_digests_that_project_and_not_a_sibling(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _Server(tmp_path, monkeypatch)
    await server.capture_old_sessions()
    calls, gates, runs = await server.serve(server.home / "pa")
    assert runs == 1
    assert gates == [str(server.home / "pa")]
    assert len(calls.paths) >= 1
    assert (await server.digested()) == {"rows": 1, "sessions": 1, "extractive": 0}
    async with _store(server.db, monkeypatch):
        async with get_memory_sessionmaker()() as session:
            digest_project = (
                (
                    await session.execute(
                        text("SELECT DISTINCT project FROM session_memory WHERE tier = 'episodic'")
                    )
                )
                .scalars()
                .all()
            )
    assert digest_project == [str(server.home / "pa")]


async def test_a_capture_that_names_a_path_outside_the_working_directory_opens_no_gate(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _Server(tmp_path, monkeypatch)
    await server.capture_old_sessions()
    turns = [{"role": "user", "content": "I keep two bees.", "turn_id": "t-1", "ts": WHEN}]
    names = {
        "outside": str(server.home / "pb"),
        "root": "/",
        "home": str(server.home),
        "below": str(server.home / "pa" / "sub"),
        "slash and dots": f"{server.home}/pa/../pb/",
    }
    messages = [
        _rpc("memory_capture_turn", {"session_id": f"c-{n}", "project": project, "turns": turns}, n)
        for n, project in enumerate(names.values(), 1)
    ]
    _, gates, _ = await server.serve(server.home / "pa", *messages)
    assert gates == sorted([str(server.home / "pa"), str(server.home / "pa" / "sub")])


@pytest.mark.parametrize(("where", "gates", "sessions"), [("", [], 0), ("pa", ["pa"], 1)])
async def test_a_hook_opens_no_gate_in_the_home_directory_and_one_below_it_does(
    tmp_path: Path,
    store_env: None,
    monkeypatch: pytest.MonkeyPatch,
    where: str,
    gates: list[str],
    sessions: int,
) -> None:
    server = _Server(tmp_path, monkeypatch)
    await server.capture_old_sessions()
    cwd = server.home / where if where else server.home
    with summarizer_stub() as (url, calls):
        _use_llm(monkeypatch, url)
        await _consolidate_hook(server.db, monkeypatch, str(cwd))
    async with _store(server.db, monkeypatch):
        assert await _gate_rows() == [str(server.home / name) for name in gates]
    assert (await server.digested())["sessions"] == sessions
    assert bool(calls.paths) is bool(sessions)


async def test_a_cancel_during_the_engine_close_still_closes_the_engine(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    closing, closed = asyncio.Event(), []
    real = hooks_cli.dispose_memory_engine

    async def slow_dispose() -> None:
        closing.set()
        await asyncio.sleep(0.2)
        await real()
        closed.append(1)

    monkeypatch.setattr(hooks_cli, "dispose_memory_engine", slow_dispose)
    monkeypatch.setenv("MEMORY_DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'a.db'}")
    monkeypatch.setenv("MEMORY_DATABASE_DIRECT_URL", f"sqlite+aiosqlite:///{tmp_path / 'a.db'}")
    _reset()

    started = asyncio.Event()

    async def run() -> None:
        async with hooks_cli.local_memory(wait_for_threads=False):
            started.set()
            await asyncio.sleep(30)

    task = asyncio.ensure_future(run())
    await started.wait()
    task.cancel()
    await closing.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed == [1]


def test_a_hook_that_is_cancelled_prints_one_line_and_exits_zero(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def cancelled(args: Namespace, data: dict[str, Any]) -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr(hooks_cli, "_run_hook_within_budget", cancelled)
    monkeypatch.setattr(hooks_cli, "_hook_input", lambda args: {})
    monkeypatch.setattr(hooks_cli, "_leave", lambda code: code)
    args = Namespace(hook_command="recall", url=None)
    assert hooks_cli.run_hook(args) == 0
    assert capsys.readouterr().err == "memtrunk hook recall: CancelledError\n"


async def test_a_failed_first_migration_of_a_new_store_is_tried_again(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlalchemy.exc import OperationalError

    real = hooks_cli.run_memory_migrations_upgrade_head
    runs: list[int] = []

    def flaky() -> None:
        runs.append(1)
        if len(runs) == 1:
            raise OperationalError("CREATE TABLE x", {}, Exception("table x already exists"))
        real()

    monkeypatch.setattr(hooks_cli, "run_memory_migrations_upgrade_head", flaky)
    async with _store(tmp_path / "a.db", monkeypatch):
        assert await _gates(USER) == (True, False)
    assert len(runs) == 2


def test_ten_hooks_at_once_on_a_store_with_no_file_print_nothing(tmp_path: Path) -> None:
    command = [sys.executable, "-m", "memtrunk_memory", "hook", "consolidate"]
    command += ["--data-dir", str(tmp_path / "fresh")]
    event = json.dumps({"session_id": "s", "cwd": "/w"})
    env = _subprocess_env(tmp_path)
    procs = [
        subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        for _ in range(10)
    ]
    results = [proc.communicate(event, timeout=180) + (proc.returncode,) for proc in procs]
    assert [code for _, _, code in results] == [0] * 10
    assert [err for _, err, _ in results if err] == []


async def test_a_nul_in_a_captured_project_does_not_stop_the_mcp_drain(
    tmp_path: Path,
    store_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server = _Server(tmp_path, monkeypatch)
    await server.capture_old_sessions()
    capsys.readouterr()
    with summarizer_stub() as (url, calls):
        _use_llm(monkeypatch, url)
        monkeypatch.chdir(server.home / "pa")
        async with _store(server.db, monkeypatch):
            await hooks_cli._consolidate_for_mcp(USER)({"bad\x00nul"})
            assert await _gate_rows() == [str(server.home / "pa")]
    assert "consolidation failed" not in capsys.readouterr().err
    assert (await server.digested())["sessions"] == 1
    assert len(calls.paths) >= 1


async def test_an_mcp_server_that_gets_a_capture_with_a_nul_project_still_digests_its_project(
    tmp_path: Path, store_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _Server(tmp_path, monkeypatch)
    await server.capture_old_sessions()
    turn = {"role": "user", "content": "I keep two bees.", "turn_id": "t-nul", "ts": WHEN}
    message = _rpc(
        "memory_capture_turn", {"session_id": "c-nul", "project": "bad\x00nul", "turns": [turn]}
    )
    _, gates, _ = await server.serve(server.home / "pa", message)
    assert gates == [str(server.home / "pa")]
    assert (await server.digested())["sessions"] == 1


@pytest.mark.parametrize("cwd", ["bad\x00nul", "/tmp", "/srv"])
async def test_a_hook_with_a_bad_or_broad_cwd_opens_no_gate_and_prints_nothing(
    tmp_path: Path,
    store_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    cwd: str,
) -> None:
    server = _Server(tmp_path, monkeypatch)
    await server.capture_old_sessions()
    capsys.readouterr()
    with summarizer_stub() as (url, calls):
        _use_llm(monkeypatch, url)
        await _consolidate_hook(server.db, monkeypatch, cwd)
    assert capsys.readouterr().err == ""
    async with _store(server.db, monkeypatch):
        assert await _gate_rows() == []
    assert calls.paths == []
