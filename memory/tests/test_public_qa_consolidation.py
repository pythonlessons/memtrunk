"""The consolidated arm of the public QA runner, over a local stub of the Anthropic messages route.

The stub (``tests/qa_stub.py``) answers the reader, the judge and the memory summarizer on a port
above 18500 of 127.0.0.1, and it counts each call by kind. No test reaches a real endpoint.
"""

from __future__ import annotations

import copy
import json
import os
import socket
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from memtrunk_memory.hooks_cli import use_local_engine_recall_defaults
from memtrunk_memory.ingestion import consolidation, enrichment, summarizer, summarizer_resolution
from memtrunk_memory.repositories import fallback_summarizer
from memtrunk_memory.ingestion.consolidation_throttle import RateLimiter
from memtrunk_memory.shared import gateway_policy, knob_store
from memtrunk_memory.shared.knob_defaults import MEMORY_KNOB_DEFAULTS
from memtrunk_memory.shared.platform.engine import reset_memory_engine_for_testing
from memtrunk_memory.shared.settings import get_memory_settings
from tests.settings_support import reset_settings_caches

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import (  # noqa: E402
    _qa_consolidate,
    _qa_cost,
    _qa_llm,
    _qa_store,
    locomo_bench,
    qa_bench,
)
from tests.qa_stub import MIN_PORT, AnthropicStub, reset_process_state  # noqa: E402

KEY = "sk-test-FAKE-0123456789abcdef"
READER, JUDGE = "stub-reader", "stub-judge"


@pytest.fixture
def qa_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    saved = dict(os.environ)
    for name in [n for n in os.environ if n.startswith(("MEMTRUNK_QA_", "MEMORY_"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    monkeypatch.setattr(consolidation, "limiter_for", lambda rpm: RateLimiter())
    yield
    os.environ.clear()
    os.environ.update(saved)
    reset_process_state()


@pytest.fixture
def stub() -> Iterator[AnthropicStub]:
    with AnthropicStub(known_key=KEY) as running:
        assert int(running.url.split(":")[2].split("/")[0]) >= MIN_PORT
        yield running


@pytest.fixture
def endpoint(qa_env: None, stub: AnthropicStub, monkeypatch: pytest.MonkeyPatch) -> AnthropicStub:
    for name, value in {
        "MEMTRUNK_QA_BASE_URL": stub.url,
        "MEMTRUNK_QA_API_KEY": KEY,
        "MEMTRUNK_QA_READER_MODEL": READER,
        "MEMTRUNK_QA_JUDGE_MODEL": JUDGE,
        "MEMTRUNK_QA_PROTOCOL": "anthropic",
    }.items():
        monkeypatch.setenv(name, value)
    return stub


def _fresh() -> None:
    reset_settings_caches()
    knob_store.reset_for_testing()
    gateway_policy.reset_for_testing()
    summarizer.reset_summarizer_for_testing()
    reset_memory_engine_for_testing()


async def _qa(*argv: str, **options: Any) -> int:
    _fresh()
    return await qa_bench.amain(list(argv), **options)


def _dataset(tmp_path: Path) -> Path:
    path = tmp_path / "locomo.json"
    path.write_text(json.dumps(locomo_bench._SMOKE_SAMPLES), encoding="utf-8")
    return path


def _args(out: Path, dataset: Path, *extra: str) -> list[str]:
    return [
        "--benchmark",
        "locomo",
        "--dataset",
        str(dataset),
        "--out",
        str(out),
        "--yes",
        "--rpm",
        "100000",
        *extra,
    ]


def _files_with(root: Path, needle: bytes) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file() and needle in p.read_bytes()]


async def test_a_consolidated_run_digests_every_session_and_records_the_state(
    tmp_path: Path, endpoint: AnthropicStub, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_args(out, _dataset(tmp_path), "--consolidate")) == 0
    captured = capsys.readouterr()
    assert endpoint.counts["digest"] == 4 and endpoint.counts["reader"] == 8
    assert endpoint.counts["judge"] == 8 and endpoint.counts["other"] == 0
    assert endpoint.auth["digest"] == {"x-api-key": 4}
    assert endpoint.auth["reader"] == {"bearer": 8}
    assert set(endpoint.models["digest"]) == {READER}

    ingest = _qa_store.load_rows(out / "ingest.jsonl")
    assert len(ingest) == 2
    for row in ingest.values():
        state = row["corpus"]
        assert state["llm_summarizer_configured"] is True
        assert state["consolidated_sessions"] == row["sessions"] == 2
        assert state["tier_counts"]["episodic"] >= 1 and state["tier_counts"]["semantic"] >= 1
        assert state["graph_counts"]["entities"] >= 1
    recall = _qa_store.load_rows(out / "recall.jsonl")
    assert len(recall) == 8
    assert all(
        sum(r["recalled"]["by_tier"].values()) == len(r["memories"]) for r in recall.values()
    )
    assert any(r["recalled"]["by_role"].get("summary") for r in recall.values())

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    memory = manifest["memory"]
    assert memory["consolidation"] == "on"
    assert memory["summarizer"] == {
        "provider": "api",
        "model": READER,
        "protocol": "anthropic",
        "key_header": "x-api-key",
        "extra_headers_sent": False,
    }
    assert set(memory["consolidation_switches"]) >= {
        "memorySynthesisEnabled",
        "memoryDigestPitfallEnabled",
        "memoryDedupAdjudicatorEnabled",
        "memoryKnownFactsEnabled",
        "digestChunkChars",
    }
    assert KEY not in captured.out + captured.err
    assert _files_with(out, KEY.encode()) == []
    for name in (
        "MEMORY_SUMMARIZER_API_KEY",
        "MEMORY_SUMMARIZER_BASE_URL",
        "MEMORY_SUMMARIZER_MODEL",
    ):
        assert name not in os.environ


async def test_each_digest_covers_the_whole_session_even_when_the_enrichment_batch_shrank(
    tmp_path: Path, endpoint: AnthropicStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(enrichment, "_batch_size", 1)
    assert await _qa(*_args(tmp_path / "run", _dataset(tmp_path), "--consolidate")) == 0
    wanted = sorted(
        len(session.turns) for case in locomo_bench.BENCHMARK.smoke() for session in case.sessions
    )
    covered = sorted(prompt.count("\n[") for prompt in endpoint.prompts["digest"])
    assert covered == wanted


async def test_the_summarizer_reaches_the_memory_package_through_the_environment_only(
    tmp_path: Path, endpoint: AnthropicStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, str]] = []
    original = _qa_consolidate.summarizer_environment

    def spy(setup: _qa_consolidate.Setup) -> Any:
        manager = original(setup)

        class Wrapped:
            def __enter__(self) -> None:
                manager.__enter__()
                seen.append({n: v for n, v in os.environ.items() if n.startswith("MEMORY_SUMM")})

            def __exit__(self, *exc: object) -> Any:
                return manager.__exit__(*exc)

        return Wrapped()

    monkeypatch.setattr(_qa_consolidate, "summarizer_environment", spy)
    assert await _qa(*_args(tmp_path / "run", _dataset(tmp_path), "--consolidate")) == 0
    (inside,) = seen
    assert (
        inside["MEMORY_SUMMARIZER_API_KEY"] == KEY and inside["MEMORY_SUMMARIZER_PROVIDER"] == "api"
    )
    assert inside["MEMORY_SUMMARIZER_MODEL"] == READER
    assert inside["MEMORY_SUMMARIZER_BASE_URL"] == endpoint.url.removesuffix("/v1")
    assert not any(name.startswith("MEMORY_SUMMARIZER") for name in os.environ)


async def test_the_report_stage_of_a_real_run_prints_the_summary_and_writes_done(
    tmp_path: Path, endpoint: AnthropicStub, capsys: pytest.CaptureFixture[str]
) -> None:
    out, data = tmp_path / "run", _dataset(tmp_path)
    assert await _qa(*_args(out, data, "--stages", "ingest,recall,read,judge")) == 0
    assert not (out / "summary.json").exists() and not (out / "DONE").exists()
    capsys.readouterr()
    assert await _qa(*_args(out, data, "--stages", "report", "--resume")) == 0
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err and "estimate" not in captured.err
    assert "llm_judge_accuracy" in captured.out
    assert (out / "summary.json").exists() and (out / "DONE").exists()


@pytest.mark.parametrize("arm", [[], ["--consolidate"]], ids=["raw", "consolidated"])
def test_the_whole_run_qa_chain_reaches_done_with_a_real_python(
    tmp_path: Path, endpoint: AnthropicStub, arm: list[str]
) -> None:
    out, dataset = tmp_path / "run", _dataset(tmp_path)
    env = {**os.environ, "MEMTRUNK_QA_PYTHON": sys.executable, "MEMTRUNK_QA_DETACHED": "1"}
    script = Path(_qa_consolidate.__file__).parent / "run_qa.sh"
    result = subprocess.run(
        [
            "bash",
            str(script),
            str(out),
            "--benchmark",
            "locomo",
            "--dataset",
            str(dataset),
            "--yes",
            "--rpm",
            "100000",
            *arm,
        ],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=110,
    )
    log = (out / "run_qa.log").read_text(encoding="utf-8") if (out / "run_qa.log").exists() else ""
    assert result.returncode == 0, result.stdout + result.stderr + log
    assert (out / "DONE").exists() and (out / "summary.json").exists()
    assert "Traceback" not in result.stderr + result.stdout
    assert endpoint.counts["reader"] == 8 and endpoint.counts["judge"] == 8
    assert endpoint.counts["digest"] == (4 if arm else 0)


async def test_a_gateway_url_equal_to_the_summarizer_url_adds_no_accounting_header(
    tmp_path: Path, endpoint: AnthropicStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway = endpoint.url.removesuffix("/v1")
    monkeypatch.setenv("MEMORY_GATEWAY_URL", gateway)
    assert await _qa(*_args(tmp_path / "run", _dataset(tmp_path), "--consolidate")) == 0
    assert endpoint.counts["digest"] > 0
    assert "x-memtrunk-usage-accounting" not in endpoint.header_names
    assert os.environ["MEMORY_GATEWAY_URL"] == gateway


async def test_the_loopback_url_of_the_instance_adds_no_accounting_header_either(
    tmp_path: Path, endpoint: AnthropicStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PORT", endpoint.url.split(":")[2].split("/")[0])
    assert await _qa(*_args(tmp_path / "run", _dataset(tmp_path), "--consolidate")) == 0
    assert endpoint.counts["digest"] > 0
    assert "x-memtrunk-usage-accounting" not in endpoint.header_names


async def test_the_environment_comes_back_when_the_run_fails(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    refuse_digests = lambda kind, number: 400 if kind == "digest" else None  # noqa: E731
    with AnthropicStub(known_key=KEY, fail=refuse_digests) as stub:
        for name, value in {
            "MEMTRUNK_QA_BASE_URL": stub.url,
            "MEMTRUNK_QA_API_KEY": KEY,
            "MEMTRUNK_QA_READER_MODEL": READER,
            "MEMTRUNK_QA_JUDGE_MODEL": JUDGE,
            "MEMTRUNK_QA_PROTOCOL": "anthropic",
            "MEMORY_SUMMARIZER_API_KEY": "preset-key",
            "MEMORY_SUMMARIZER_MODEL": "preset-model",
            "MEMORY_GATEWAY_URL": "http://preset.test",
        }.items():
            monkeypatch.setenv(name, value)
        names = ("MEMORY_SUMMARIZER_API_KEY", "MEMORY_SUMMARIZER_MODEL", "MEMORY_GATEWAY_URL")
        names += ("MEMORY_SUMMARIZER_PROVIDER", "MEMORY_SUMMARIZER_BASE_URL")
        before = {name: os.environ.get(name) for name in names}
        assert await _qa(*_args(tmp_path / "run", _dataset(tmp_path), "--consolidate")) == 1
    assert "error:" in capsys.readouterr().err
    assert stub.counts["digest"] > 0
    assert {name: os.environ.get(name) for name in names} == before


def test_the_key_leaves_the_settings_cache_and_the_summarizer_with_the_environment(
    qa_env: None,
) -> None:
    setup = _qa_consolidate.Setup(False, "m", "http://127.0.0.1:1", "secret-key-value")
    with _qa_consolidate.summarizer_environment(setup):
        assert get_memory_settings().memory_summarizer_api_key == "secret-key-value"
        assert isinstance(summarizer.get_summarizer(), summarizer.ApiSummarizer)
    assert get_memory_settings().memory_summarizer_api_key == ""
    assert not isinstance(summarizer.get_summarizer(), summarizer.ApiSummarizer)


def test_a_cache_built_before_the_context_does_not_hide_the_key(qa_env: None) -> None:
    get_memory_settings()
    assert not isinstance(summarizer.get_summarizer(), summarizer.ApiSummarizer)
    setup = _qa_consolidate.Setup(False, "m", "http://127.0.0.1:1", "secret-key-value")
    with _qa_consolidate.summarizer_environment(setup):
        assert get_memory_settings().memory_summarizer_api_key == "secret-key-value"
        assert isinstance(summarizer.get_summarizer(), summarizer.ApiSummarizer)
        assert summarizer.llm_endpoint_configured()
    assert get_memory_settings().memory_summarizer_api_key == ""


def test_the_local_defaults_rule_builds_no_summarizer(qa_env: None) -> None:
    summarizer.reset_summarizer_for_testing()
    use_local_engine_recall_defaults()
    assert not summarizer._summarizer_loaded


class _FakeClient:
    def __init__(self, tiers: dict[str, int]) -> None:
        self._status = {
            "llmEndpointConfigured": True,
            "tierCounts": tiers,
            "graphCounts": {},
        }

    async def tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return {"structuredContent": self._status}


def _patch_store(
    monkeypatch: pytest.MonkeyPatch,
    *,
    digests: dict[str, int],
    waiting: int = 0,
    digested: frozenset[str] = frozenset(),
) -> None:
    async def read_digests(user: str) -> dict[str, int]:
        return digests

    async def read_waiting(user: str) -> int:
        return waiting

    async def read_digested(user: str) -> frozenset[str]:
        return digested

    monkeypatch.setattr(_qa_consolidate, "consolidation_digests", read_digests)
    monkeypatch.setattr(_qa_consolidate, "unenriched_turns", read_waiting)
    monkeypatch.setattr(_qa_consolidate, "digested_session_ids", read_digested)


_SETUP = _qa_consolidate.Setup(False, "m", "http://127.0.0.1:1", "k")
_LONG = "I walked the dog in the park today."
_REASON = "no turn at or above the memory floor of 20 characters"


def _session(name: str, *texts: str) -> Any:
    from memtrunk_benchmarks import _common

    turns = tuple(_common.Turn(f"{name}:{n}", "user", "Maya", text) for n, text in enumerate(texts))
    return _common.Session(name, "8 May, 2023", None, turns)


def _three_sessions() -> list[Any]:
    return [_session(name, _LONG, _LONG) for name in ("s1", "s2", "s3")]


def _diagnosed_case() -> list[Any]:
    """The shape of the LongMemEval case that stopped the pilot: one session of two short turns."""
    return [_session("s1", _LONG), _session("short", "a" * 7, "b" * 9), _session("s3", _LONG)]


async def test_a_session_with_a_qualifying_turn_and_no_digest_stops_the_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_store(
        monkeypatch,
        digests={"rows": 2, "sessions": 2, "extractive": 0},
        digested=frozenset({"s1", "s2"}),
    )
    client = _FakeClient({"episodic": 9, "semantic": 2})
    with pytest.raises(
        _qa_consolidate.ConsolidationError,
        match=r"1 of 3 sessions have no digest and hold a turn of at least 20 characters.*\(s3\)",
    ):
        await _qa_consolidate.check_case(
            client, "u", case="c1", sessions=_three_sessions(), setup=_SETUP
        )
    _patch_store(
        monkeypatch,
        digests={"rows": 3, "sessions": 3, "extractive": 0},
        digested=frozenset({"s1", "s2", "s3"}),
    )
    state = await _qa_consolidate.check_case(
        client, "u", case="c1", sessions=_three_sessions(), setup=_SETUP
    )
    assert state["consolidated_sessions"] == 3
    assert state["undigested_sessions"] == {"count": 0, "session_ids": [], "reason": _REASON}


async def test_the_sessions_without_a_qualifying_turn_may_lack_a_digest_and_the_row_names_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_store(
        monkeypatch,
        digests={"rows": 2, "sessions": 2, "extractive": 0},
        digested=frozenset({"s1", "s3"}),
    )
    state = await _qa_consolidate.check_case(
        _FakeClient({"episodic": 9}), "u", case="c1", sessions=_diagnosed_case(), setup=_SETUP
    )
    assert state["measured"] == "consolidated" and state["consolidated_sessions"] == 2
    assert state["undigested_sessions"] == {"count": 1, "session_ids": ["short"], "reason": _REASON}


async def test_another_session_that_lacks_a_digest_still_stops_a_case_with_a_short_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_store(
        monkeypatch,
        digests={"rows": 1, "sessions": 1, "extractive": 0},
        digested=frozenset({"s1"}),
    )
    with pytest.raises(_qa_consolidate.ConsolidationError, match=r"1 of 3 sessions.*\(s3\)"):
        await _qa_consolidate.check_case(
            _FakeClient({"episodic": 9}), "u", case="c1", sessions=_diagnosed_case(), setup=_SETUP
        )


async def test_a_session_with_no_qualifying_turn_that_holds_a_digest_stops_the_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_store(
        monkeypatch,
        digests={"rows": 3, "sessions": 3, "extractive": 0},
        digested=frozenset({"s1", "short", "s3"}),
    )
    with pytest.raises(
        _qa_consolidate.ConsolidationError,
        match=r"1 sessions have a digest and hold no turn of at least 20 characters.*\(short\)",
    ):
        await _qa_consolidate.check_case(
            _FakeClient({"episodic": 9}), "u", case="c1", sessions=_diagnosed_case(), setup=_SETUP
        )


async def test_the_sets_are_compared_and_not_the_counts_of_the_sessions_without_a_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_store(
        monkeypatch,
        digests={"rows": 2, "sessions": 2, "extractive": 0},
        digested=frozenset({"s1", "short"}),
    )
    with pytest.raises(_qa_consolidate.ConsolidationError, match=r"1 of 3 sessions.*\(s3\)"):
        await _qa_consolidate.check_case(
            _FakeClient({"episodic": 9}), "u", case="c1", sessions=_diagnosed_case(), setup=_SETUP
        )


async def test_the_error_names_session_ids_and_counts_and_never_a_turn_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_store(monkeypatch, digests={"rows": 0, "sessions": 0, "extractive": 0})
    with pytest.raises(_qa_consolidate.ConsolidationError) as stopped:
        await _qa_consolidate.check_case(
            _FakeClient({"episodic": 9}), "u", case="c1", sessions=_diagnosed_case(), setup=_SETUP
        )
    assert "2 of 3 sessions" in str(stopped.value)
    assert "walked the dog" not in str(stopped.value) and "aaaaaaa" not in str(stopped.value)


@pytest.mark.parametrize(
    ("floor", "digested", "undigested"),
    [
        ("0", {"s1", "short", "s3"}, []),
        ("20", {"s1", "s3"}, ["short"]),
        ("40", set(), ["s1", "short", "s3"]),
    ],
)
async def test_the_floor_is_the_memory_setting_and_not_a_number_of_the_runner(
    monkeypatch: pytest.MonkeyPatch,
    qa_env: None,
    floor: str,
    digested: set[str],
    undigested: list[str],
) -> None:
    monkeypatch.setenv("MEMORY_MIN_CONTENT_CHARS", floor)
    _fresh()
    _patch_store(
        monkeypatch,
        digests={"rows": len(digested), "sessions": len(digested), "extractive": 0},
        digested=frozenset(digested),
    )
    state = await _qa_consolidate.check_case(
        _FakeClient({"episodic": 9}), "u", case="c1", sessions=_diagnosed_case(), setup=_SETUP
    )
    assert state["undigested_sessions"]["session_ids"] == undigested
    assert state["undigested_sessions"]["reason"].endswith(f"of {floor} characters")


def test_the_captured_text_decides_the_floor_not_the_text_of_the_dataset() -> None:
    sessions = [_session("s1", "x" * 14), _session("s2", "   " + "x" * 14 + "   ")]
    assert _qa_consolidate.sessions_without_qualifying_turn(sessions, "role", 20) == ("s1", "s2")
    assert _qa_consolidate.sessions_without_qualifying_turn(sessions, "name", 20) == ()
    assert _qa_consolidate.sessions_without_qualifying_turn(sessions, "role", 14) == ()
    empty = [_session("empty")]
    assert _qa_consolidate.sessions_without_qualifying_turn(empty, "role", 0) == ("empty",)


async def test_turns_that_wait_in_the_capture_inbox_stop_the_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_store(monkeypatch, digests={"rows": 3, "sessions": 3, "extractive": 0}, waiting=2)
    client = _FakeClient({"episodic": 9, "semantic": 2})
    with pytest.raises(_qa_consolidate.ConsolidationError, match="2 captured turns wait"):
        await _qa_consolidate.check_case(
            client, "u", case="c1", sessions=_three_sessions(), setup=_SETUP
        )


@pytest.mark.parametrize("tier", ["semantic", "procedural"])
async def test_a_raw_store_with_a_derived_row_stops_the_case(
    monkeypatch: pytest.MonkeyPatch, tier: str
) -> None:
    _patch_store(monkeypatch, digests={"rows": 0, "sessions": 0, "extractive": 0})
    with pytest.raises(_qa_consolidate.ConsolidationError, match="1 semantic or procedural"):
        await _qa_consolidate.check_raw(_FakeClient({"episodic": 9, tier: 1}), "u", case="c1")
    state = await _qa_consolidate.check_raw(_FakeClient({"episodic": 9}), "u", case="c1")
    assert state["measured"] == "raw"


async def test_a_silent_extractive_fallback_stops_the_run_before_any_score(
    tmp_path: Path,
    endpoint: AnthropicStub,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(summarizer_resolution, "get_summarizer", summarizer.ExtractiveSummarizer)
    out = tmp_path / "run"
    assert await _qa(*_args(out, _dataset(tmp_path), "--consolidate")) == 1
    error = capsys.readouterr().err
    assert "extractive fallback" in error and "would not be a consolidated score" in error
    assert endpoint.counts["digest"] == 0
    assert not (out / "ingest.jsonl").exists() and not (out / "read.jsonl").exists()
    assert not (out / "DONE").exists()


async def test_a_spend_cap_that_switches_later_digests_to_the_extractive_summarizer_stops_the_run(
    tmp_path: Path,
    endpoint: AnthropicStub,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(fallback_summarizer, "DEFAULT_DAILY_CAP_USD", 0.001)
    out = tmp_path / "run"
    assert await _qa(*_args(out, _dataset(tmp_path), "--consolidate")) == 1
    error = capsys.readouterr().err
    assert "1 of 2 digests came from the extractive fallback, not from the LLM" in error
    assert endpoint.counts["digest"] == 1
    assert not (out / "ingest.jsonl").exists() and not (out / "read.jsonl").exists()


async def test_a_summarizer_that_fails_leaves_sessions_without_a_digest_and_stops_the_run(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with AnthropicStub(
        known_key=KEY, fail=lambda kind, n: 500 if kind == "digest" else None
    ) as stub:
        for name, value in {
            "MEMTRUNK_QA_BASE_URL": stub.url,
            "MEMTRUNK_QA_API_KEY": KEY,
            "MEMTRUNK_QA_READER_MODEL": READER,
            "MEMTRUNK_QA_JUDGE_MODEL": JUDGE,
            "MEMTRUNK_QA_PROTOCOL": "anthropic",
        }.items():
            monkeypatch.setenv(name, value)
        out = tmp_path / "run"
        assert await _qa(*_args(out, _dataset(tmp_path), "--consolidate")) == 1
    error = capsys.readouterr().err
    assert "still in the working tier" in error and "not be a consolidated score" in error
    assert not (out / "ingest.jsonl").exists()


async def test_resume_refuses_a_mix_of_a_raw_and_a_consolidated_run(
    tmp_path: Path, endpoint: AnthropicStub, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = _dataset(tmp_path)
    raw, consolidated = tmp_path / "raw", tmp_path / "consolidated"
    assert await _qa(*_args(raw, dataset, "--stages", "ingest")) == 0
    capsys.readouterr()
    assert await _qa(*_args(raw, dataset, "--resume", "--consolidate")) == 1
    assert "'memory.consolidation' differs" in capsys.readouterr().err
    assert await _qa(*_args(consolidated, dataset, "--consolidate", "--stages", "ingest")) == 0
    assert await _qa(*_args(consolidated, dataset, "--resume")) == 1
    assert "'memory.consolidation' differs" in capsys.readouterr().err


async def test_consolidation_needs_the_messages_protocol_and_a_v1_base_url(
    tmp_path: Path,
    endpoint: AnthropicStub,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset = _dataset(tmp_path)
    monkeypatch.setenv("MEMTRUNK_QA_PROTOCOL", "openai")
    assert await _qa(*_args(tmp_path / "a", dataset, "--consolidate")) == 1
    assert "MEMTRUNK_QA_PROTOCOL=anthropic" in capsys.readouterr().err
    monkeypatch.setenv("MEMTRUNK_QA_PROTOCOL", "anthropic")
    monkeypatch.setenv("MEMTRUNK_QA_BASE_URL", endpoint.url.removesuffix("/v1"))
    assert await _qa(*_args(tmp_path / "b", dataset, "--consolidate")) == 1
    assert "end with /v1" in capsys.readouterr().err
    assert not (tmp_path / "a" / "ingest.jsonl").exists()


async def test_the_extra_headers_are_not_sent_on_consolidation_and_the_run_says_so(
    tmp_path: Path,
    endpoint: AnthropicStub,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MEMTRUNK_QA_EXTRA_HEADERS", json.dumps({"x-trace": "trace-value-1234"}))
    assert await _qa(*_args(tmp_path / "run", _dataset(tmp_path), "--consolidate")) == 0
    assert "not sent on the consolidation calls" in capsys.readouterr().err
    assert endpoint.counts["digest"] == 4 and "x-trace" in endpoint.header_names


async def test_the_adjudicator_runs_through_the_same_key_when_a_fake_embedder_finds_candidates(
    tmp_path: Path, endpoint: AnthropicStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    assert await _qa(*_args(tmp_path / "run", _dataset(tmp_path), "--consolidate")) == 0
    assert endpoint.counts["digest"] == 4
    if endpoint.counts["adjudicator"]:
        assert endpoint.auth["adjudicator"] == {"x-api-key": endpoint.counts["adjudicator"]}


async def test_the_smoke_consolidated_arm_is_offline_and_deterministic(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the smoke consolidated arm reached for the network")

    async def refuse_async(*args: Any, **kwargs: Any) -> Any:
        refuse()

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", refuse_async)
    outs = [tmp_path / "one", tmp_path / "two"]
    for out in outs:
        argv = ["--benchmark", "locomo", "--smoke", "--consolidate", "--out", str(out)]
        assert await _qa(*argv) == 0
    assert (outs[0] / "summary.json").read_bytes() == (outs[1] / "summary.json").read_bytes()
    manifest = json.loads((outs[0] / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["memory"]["consolidation"] == "on"
    assert manifest["memory"]["summarizer"]["provider"] == "fake"
    rows = _qa_store.load_rows(outs[0] / "ingest.jsonl")
    assert all(not r["corpus"]["llm_summarizer_configured"] for r in rows.values())
    assert all(r["corpus"]["consolidated_sessions"] == 2 for r in rows.values())
    raw = tmp_path / "raw"
    assert await _qa("--benchmark", "locomo", "--smoke", "--out", str(raw)) == 0
    assert (raw / "summary.json").read_bytes() != (outs[0] / "summary.json").read_bytes()


# ─── the estimate ───────────────────────────────────────────────────────────


def test_the_consolidation_estimate_counts_chunks_and_later_sessions() -> None:
    sessions = [_qa_cost.SessionSize(4_000, 10)] * 3 + [_qa_cost.SessionSize(500_000, 300)]
    digest, adjudicator = _qa_cost.consolidation(sessions, cases=2)
    assert digest.llm_calls == 3 + 3 and digest.calls_low == digest.llm_calls
    assert digest.role == adjudicator.role == "summarizer"
    fixed = 840
    assert digest.input.low == 3 * (fixed + 1_000) + (3 * fixed + 125_000)
    assert digest.input.high - digest.input.low == 6 * 1_000
    assert digest.output == _qa_cost.Range(400 * 6, 4_096 * 6)
    assert (adjudicator.calls_low, adjudicator.llm_calls) == (0, 4)
    assert adjudicator.input == _qa_cost.Range(0, 4 * 3_530)
    assert _qa_cost.consolidation([], cases=0)[0].llm_calls == 0


async def test_the_estimate_gains_the_consolidation_stages_and_names_its_assumptions(
    qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["--benchmark", "locomo", "--smoke", "--estimate"]
    assert await qa_bench.amain(argv) == 0
    plain = capsys.readouterr().out
    assert "ingest:digest" not in plain and "consolidation sizes are assumptions" not in plain
    assert "assumptions:" in plain and "the table counts each call once" in plain
    assert await qa_bench.amain([*argv, "--consolidate"]) == 0
    text = capsys.readouterr().out
    assert "ingest:digest" in text and "ingest:adjudicator" in text
    assert "consolidation sizes are assumptions" in text and "0 to 2 calls" in text
    assert "summarizer cost: no price" in text and "ingest:digest" in text
    priced = ["--price-in", "1", "--price-out", "2", "--json"]
    assert await qa_bench.amain([*argv, "--consolidate", *priced]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["stages"]["ingest:digest"]["llm_calls"] == 4
    assert report["stages"]["ingest:adjudicator"]["llm_calls_low"] == 0
    assert report["stages"]["ingest:digest"]["cost"][0] > 0 and report["cost"][0] > 0
    assert report["stages"]["ingest:digest"]["role"] == "summarizer"
    assert report["stages"]["ingest"]["role"] is None
    by_role = report["cost_by_role"]
    assert list(by_role) == ["reader", "judge", "summarizer"] and by_role["summarizer"][0] > 0
    assert by_role["summarizer"][1] >= by_role["summarizer"][0]
    assert (
        await qa_bench.amain(
            [
                *argv,
                "--consolidate",
                "--price-in",
                "reader=1",
                "--price-out",
                "reader=1",
                "--price-in",
                "judge=1",
                "--price-out",
                "judge=1",
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["cost"] is None
    assert await qa_bench.amain([*argv, "--consolidate", "--stages", "read", "--json"]) == 0
    assert "ingest:digest" not in json.loads(capsys.readouterr().out)["stages"]


def test_the_estimate_constants_follow_the_memory_package() -> None:
    assert _qa_cost.DIGEST_OUTPUT[1] == consolidation._DIGEST_OUTPUT_TOKENS_ESTIMATE
    assert _qa_cost.DIGEST_MAX_TOKENS == summarizer._DIGEST_MIN_MAX_TOKENS
    assert _qa_cost.DIGEST_RETRY_MAX_TOKENS == 2 * summarizer._DIGEST_MIN_MAX_TOKENS
    assert _qa_cost.DIGEST_RETRY_MAX_TOKENS <= summarizer._TRUNCATION_RETRY_MAX_TOKENS
    assert _qa_cost.ENRICHMENT_BATCH == get_memory_settings().memory_enrichment_batch_size
    pace = MEMORY_KNOB_DEFAULTS["consolidationMaxRequestsPerMinute"]
    assert _qa_cost.DIGEST_CALLS_PER_MINUTE == pace


def test_the_ingest_load_counts_the_embed_calls_and_the_lower_bound_of_the_pace() -> None:
    raw = _qa_cost.ingest_load(246_750, 0, consolidate=False)
    assert raw == {"embed_calls": 246_750}
    full = _qa_cost.ingest_load(246_750, 23_869, consolidate=True)
    assert full["embed_calls"] == 246_750 and full["enrichment_embed_calls"] == 15_422
    assert full["digest_calls"] == 23_869 and full["digest_hours_at_least"] == 6.63
    text = "\n".join(_qa_cost.format_ingest_load(full))
    assert "246,750 in sequence" in text and "at least 6.63 hours" in text
    assert "lower bounds" in text and "from that ceiling alone" in text


async def test_the_estimate_prints_and_reports_the_ingest_load_for_the_ingest_stage_only(
    qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["--benchmark", "locomo", "--smoke", "--estimate", "--json"]
    assert await qa_bench.amain([*argv, "--consolidate"]) == 0
    load = json.loads(capsys.readouterr().out)["ingest_load"]
    assert load["embed_calls"] == 17 and load["digest_calls"] == 4
    assert await qa_bench.amain(argv[:-1]) == 0
    assert "ingest load, lower bounds" in capsys.readouterr().out
    assert await qa_bench.amain([*argv, "--stages", "read"]) == 0
    assert "ingest_load" not in json.loads(capsys.readouterr().out)


def test_a_consolidated_read_estimate_allows_a_recalled_digest_in_its_upper_bound() -> None:
    spec = qa_bench.SPECS["locomo"]
    plan = qa_bench.load_plan(
        spec,
        smoke=True,
        dataset=None,
        include_adversarial=False,
        limit=None,
        seed=0,
        sample_per_type=None,
    )
    kwargs = {"k": 10, "reader_max_tokens": 256}
    read = {
        flag: next(
            e
            for e in qa_bench.build_estimate(plan, spec, consolidate=flag, **kwargs)
            if e.stage == "read"
        )
        for flag in (False, True)
    }
    assert read[True].input.low == read[False].input.low
    assert read[True].input.high > read[False].input.high


# ─── the corpus and the dates of the rows ───────────────────────────────────


def _when_of_the_smoke_sessions() -> dict[str, str]:
    return {
        session.id: session.when
        for case in locomo_bench.BENCHMARK.smoke()
        for session in case.sessions
    }


async def test_a_digest_gets_the_date_of_its_session_and_a_fact_gets_none(
    tmp_path: Path, endpoint: AnthropicStub
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_args(out, _dataset(tmp_path), "--consolidate")) == 0
    when = _when_of_the_smoke_sessions()
    memories = [
        memory
        for row in _qa_store.load_rows(out / "recall.jsonl").values()
        for memory in row["memories"]
    ]
    digests = [m for m in memories if m["content"].startswith("Stub digest")]
    facts = [m for m in memories if m["content"].startswith("Stub fact")]
    assert digests and facts
    assert all(m["dates"] == [when[m["session"]]] for m in digests)
    assert all(m["session"] is None and m["dates"] == [] for m in facts)
    lines = [line for p in endpoint.prompts["reader"] for line in p.splitlines()]
    assert any(line.startswith("[") and "] Stub digest: Stub summary" in line for line in lines)
    assert not [line for line in lines if "Stub fact from" in line and line.startswith("[")]
    reads = _qa_store.load_rows(out / "read.jsonl").values()
    assert sum(row["dated_from_mapping"] for row in reads) >= len(digests) // 2 > 0


async def test_the_raw_arm_reader_prompt_keeps_every_raw_turn_as_it_is(
    tmp_path: Path, endpoint: AnthropicStub
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_args(out, _dataset(tmp_path))) == 0
    reads = _qa_store.load_rows(out / "read.jsonl").values()
    assert {row["dated_from_mapping"] for row in reads} == {0}
    recalled = _qa_store.load_rows(out / "recall.jsonl")
    for item_id, row in recalled.items():
        lines, dated = qa_bench.render_memories(row["memories"])
        assert dated == 0 and lines == [m["content"] for m in row["memories"]]
    assert all(m["content"].startswith("[") for r in recalled.values() for m in r["memories"])


def test_the_dates_of_a_row_show_the_first_and_the_last_session_and_a_fact_none() -> None:
    memories = [
        {"content": "digest text", "dates": ["May 2023"]},
        {"content": "wide digest", "dates": ["May 2023", "July 2023"]},
        {"content": "[May 2023] Maya: a raw turn", "dates": ["May 2023"]},
        {"content": "a general fact", "dates": []},
        {"content": "no key at all"},
    ]
    lines, dated = qa_bench.render_memories(memories)
    assert lines == [
        "[May 2023] digest text",
        "[May 2023 to July 2023] wide digest",
        "[May 2023] Maya: a raw turn",
        "a general fact",
        "no key at all",
    ]
    assert dated == 2


def test_the_prompt_sentence_is_true_for_a_digest_and_for_a_general_fact() -> None:
    prompt = _qa_llm.READER_PROMPT
    assert "A memory from one conversation starts with the date of that conversation" in prompt
    assert "A memory with no date is a general fact." in prompt
    assert "then the speaker" not in prompt and _qa_llm.READER_PROMPT_VERSION == 2


async def test_resume_refuses_a_run_directory_of_the_old_prompt(
    tmp_path: Path, endpoint: AnthropicStub, capsys: pytest.CaptureFixture[str]
) -> None:
    out, dataset = tmp_path / "run", _dataset(tmp_path)
    assert await _qa(*_args(out, dataset, "--stages", "ingest")) == 0
    path = out / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["reader"]["prompt_version"] = 1
    manifest["reader"]["prompt_sha256"] = (
        "ddcf08b1995404fe754eae0628187f4fa672c9543ac64b112dfc4ef30e569b28"
    )
    path.write_text(json.dumps(manifest), encoding="utf-8")
    capsys.readouterr()
    assert await _qa(*_args(out, dataset, "--resume")) == 1
    assert "'reader.prompt_" in capsys.readouterr().err


async def test_each_arm_records_the_corpus_that_it_measured_and_proves_it(
    tmp_path: Path, endpoint: AnthropicStub
) -> None:
    dataset, raw, consolidated = _dataset(tmp_path), tmp_path / "raw", tmp_path / "consolidated"
    assert await _qa(*_args(raw, dataset)) == 0
    assert await _qa(*_args(consolidated, dataset, "--consolidate")) == 0
    first = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    second = json.loads((consolidated / "manifest.json").read_text(encoding="utf-8"))
    assert (
        first["memory"]["corpus"] == "raw turns only" and first["memory"]["consolidation"] == "off"
    )
    assert first["corpus_result"] == {"measured": ["raw"], "cases": 2, "digest_rows": 0}
    assert second["memory"]["corpus"] == "raw turns, digests, facts and procedures"
    assert second["corpus_result"]["measured"] == ["consolidated"]
    assert second["corpus_result"]["digest_rows"] >= 4
    assert all(
        r["corpus"]["digest_rows"] == 0 for r in _qa_store.load_rows(raw / "ingest.jsonl").values()
    )
    assert endpoint.counts["digest"] == 4


async def test_a_consolidated_run_accepts_a_session_with_no_turn_at_the_memory_floor(
    tmp_path: Path, endpoint: AnthropicStub
) -> None:
    samples = copy.deepcopy(locomo_bench._SMOKE_SAMPLES)
    conversation = samples[0]["conversation"]
    conversation["session_3_date_time"] = "11:00 am on 1 July, 2023"
    conversation["session_3"] = [
        {"speaker": "Maya", "dia_id": "D3:1", "text": "Hello!"},
        {"speaker": "Theo", "dia_id": "D3:2", "text": "Hi Maya."},
    ]
    dataset, out = tmp_path / "short.json", tmp_path / "run"
    dataset.write_text(json.dumps(samples), encoding="utf-8")
    assert await _qa(*_args(out, dataset, "--consolidate")) == 0
    assert endpoint.counts["digest"] == 4
    rows = _qa_store.load_rows(out / "ingest.jsonl")
    reason = "no turn at or above the memory floor of 20 characters"
    assert rows["locomo-smoke-1"]["corpus"]["undigested_sessions"] == {
        "count": 1,
        "session_ids": ["smoke-1-session_3"],
        "reason": reason,
    }
    assert rows["locomo-smoke-2"]["corpus"]["undigested_sessions"]["count"] == 0
    assert rows["locomo-smoke-1"]["sessions"] == 3
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["corpus_result"]["measured"] == ["consolidated"]
    assert manifest["corpus_result"]["undigested_sessions"] == {
        "count": 1,
        "reason": reason,
        "cases": {"locomo-smoke-1": ["smoke-1-session_3"]},
    }


async def test_a_consolidated_run_without_a_short_session_records_a_count_of_zero(
    tmp_path: Path, endpoint: AnthropicStub
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_args(out, _dataset(tmp_path), "--consolidate")) == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["corpus_result"]["undigested_sessions"]["count"] == 0
    assert manifest["corpus_result"]["undigested_sessions"]["cases"] == {}


def _oversized_dataset(tmp_path: Path) -> Path:
    """A LongMemEval-shaped file with one user turn of about 70,000 bytes, which is above the memory cap."""
    big = "The walk went on. " * 3_888
    assert 65_536 < len(big.encode()) <= 70_000
    entry = {
        "question_id": "synthetic-1",
        "question_type": "single-session-user",
        "question": "Where did the walk go?",
        "answer": "on",
        "question_date": "2023/05/30 (Tue) 09:00",
        "haystack_session_ids": ["long", "plain"],
        "haystack_dates": ["2023/05/20 (Sat) 02:21", "2023/05/21 (Sun) 10:00"],
        "haystack_sessions": [
            [
                {"role": "user", "content": big, "has_answer": True},
                {"role": "assistant", "content": "That was a long walk, and I am glad. " * 8},
            ],
            [
                {"role": "user", "content": "I cooked a pot of soup for the whole family."},
                {"role": "assistant", "content": "That sounds like a warm and kind meal."},
            ],
        ],
        "answer_session_ids": ["long"],
    }
    path = tmp_path / "longmemeval.json"
    path.write_text(json.dumps([entry]), encoding="utf-8")
    return path


def _lme_args(out: Path, dataset: Path, *extra: str) -> list[str]:
    args = _args(out, dataset, *extra)
    args[args.index("locomo")] = "longmemeval"
    return args


async def test_a_consolidated_run_cuts_a_turn_above_the_memory_cap_and_labels_it(
    tmp_path: Path, endpoint: AnthropicStub
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_lme_args(out, _oversized_dataset(tmp_path), "--consolidate")) == 0
    assert endpoint.counts["digest"] == 2
    (row,) = _qa_store.load_rows(out / "ingest.jsonl").values()
    assert row["corpus"]["undigested_sessions"]["count"] == 0
    assert row["corpus"]["truncated_turns"] == {
        "count": 1,
        "refs": ["long:0"],
        "reason": "turn above the 60,000-byte bound of the capture hook, cut to the bound",
    }
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["corpus_result"]["truncated_turns"] == {
        "count": 1,
        "reason": row["corpus"]["truncated_turns"]["reason"],
        "cases": {"longmemeval-synthetic-1": ["long:0"]},
    }
    assert "The walk went on" not in (out / "ingest.jsonl").read_text(encoding="utf-8")
    assert "The walk went on" not in (out / "manifest.json").read_text(encoding="utf-8")


async def test_a_raw_run_cuts_a_turn_above_the_memory_cap_and_labels_it(
    tmp_path: Path, endpoint: AnthropicStub
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_lme_args(out, _oversized_dataset(tmp_path))) == 0
    (row,) = _qa_store.load_rows(out / "ingest.jsonl").values()
    assert row["corpus"]["measured"] == "raw"
    assert row["corpus"]["truncated_turns"]["refs"] == ["long:0"]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["corpus_result"]["truncated_turns"]["count"] == 1
    assert manifest["corpus_result"]["truncated_turns"]["cases"] == {
        "longmemeval-synthetic-1": ["long:0"]
    }


async def test_a_run_without_an_oversized_turn_records_no_truncated_turns(
    tmp_path: Path, endpoint: AnthropicStub
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_args(out, _dataset(tmp_path), "--consolidate")) == 0
    assert all(
        "truncated_turns" not in r["corpus"]
        for r in _qa_store.load_rows(out / "ingest.jsonl").values()
    )
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert "truncated_turns" not in manifest["corpus_result"]


async def test_a_raw_run_stops_when_its_store_holds_a_digest(
    tmp_path: Path,
    endpoint: AnthropicStub,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def digests(user_id: str) -> dict[str, int]:
        return {"rows": 2, "sessions": 2, "extractive": 0}

    monkeypatch.setattr(_qa_consolidate, "consolidation_digests", digests)
    out = tmp_path / "run"
    assert await _qa(*_args(out, _dataset(tmp_path))) == 1
    assert "would not be a raw-turn score" in capsys.readouterr().err
    assert not (out / "ingest.jsonl").exists()


def _big_case(sessions: int) -> Any:
    from memtrunk_benchmarks import _common

    turns = tuple(
        _common.Turn(f"r{n}", "user", "Maya", "I walked the dog today. " * 40) for n in range(10)
    )
    return _common.Case(
        "big",
        tuple(_common.Session(f"s{n}", "8 May, 2023", None, turns) for n in range(sessions)),
        (),
    )


@pytest.mark.parametrize(
    ("model", "sessions", "kind"),
    [
        ("claude-haiku-5-5", 20, "note"),
        ("claude-haiku-5-5", 120, "warning"),
        ("claude-haiku-4-5", 60, "warning"),
        ("", 20, "note"),
    ],
)
def test_the_spend_note_warns_when_a_case_can_pass_the_daily_cap(
    model: str, sessions: int, kind: str
) -> None:
    note = _qa_consolidate.spend_note([_big_case(2), _big_case(sessions)], model)
    assert note.startswith(f"{kind}: the largest case has {sessions} sessions")
    assert ("extractive fallback" in note) is (kind == "warning")
    assert "1.00 USD" in note


async def test_the_estimate_prints_the_spend_note_and_the_json_holds_it(
    qa_env: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MEMTRUNK_QA_READER_MODEL", "claude-haiku-4-5")
    argv = ["--benchmark", "locomo", "--smoke", "--estimate", "--consolidate"]
    assert await qa_bench.amain(argv) == 0
    assert "note: the largest case has 2 sessions" in capsys.readouterr().out
    assert await qa_bench.amain([*argv, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["warnings"][0].startswith("note: ")
    assert await qa_bench.amain(["--benchmark", "locomo", "--smoke", "--estimate"]) == 0
    assert "the largest case" not in capsys.readouterr().out


async def test_a_real_consolidated_run_prints_the_spend_note_before_it_starts(
    tmp_path: Path, endpoint: AnthropicStub, capsys: pytest.CaptureFixture[str]
) -> None:
    assert await _qa(*_args(tmp_path / "run", _dataset(tmp_path), "--consolidate")) == 0
    assert "note: the largest case has 2 sessions" in capsys.readouterr().err


async def test_the_consolidated_arm_logs_each_summarizer_call_as_numbers_only(
    tmp_path: Path, endpoint: AnthropicStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    out = tmp_path / "run"
    assert await _qa(*_args(out, _dataset(tmp_path), "--consolidate")) == 0
    log = out / "summarizer_calls.jsonl"
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == endpoint.counts["digest"] + endpoint.counts["adjudicator"]
    assert {row["role"] for row in rows} <= {"consolidation", "adjudicator", "synthesis"}
    assert sum(row["role"] == "adjudicator" for row in rows) == endpoint.counts["adjudicator"]
    assert all(
        set(row)
        == {
            "id",
            "case",
            "role",
            "ms",
            "prompt_tokens",
            "completion_tokens",
            "attempts",
            "truncated",
            "ok",
        }
        for row in rows
    )
    assert all(row["ok"] and row["prompt_tokens"] > 0 and row["ms"] >= 0 for row in rows)
    assert len({row["id"] for row in rows}) == len(rows)
    ingest = _qa_store.load_rows(out / "ingest.jsonl")
    assert sum(r["summarizer_calls"] for r in ingest.values()) == len(rows)
    sample = locomo_bench._SMOKE_SAMPLES[0]["conversation"]
    words = {t["text"] for key, value in sample.items() if isinstance(value, list) for t in value}
    assert words and not any(w.encode() in log.read_bytes() for w in words)


async def test_a_raw_run_makes_no_summarizer_call_and_the_call_log_says_so(
    tmp_path: Path, endpoint: AnthropicStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    out = tmp_path / "run"
    assert await _qa(*_args(out, _dataset(tmp_path))) == 0
    assert endpoint.counts["digest"] == 0 and endpoint.counts["adjudicator"] == 0
    assert endpoint.counts["reader"] > 0 and endpoint.counts["judge"] > 0
    assert not (out / "summarizer_calls.jsonl").exists()
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["write_path"]["mode"] == "raw"
    assert manifest["write_path"]["summarizerCalls"] == 0
    ingest = _qa_store.load_rows(out / "ingest.jsonl")
    assert all(r["corpus"]["llm_summarizer_configured"] is False for r in ingest.values())


async def test_a_consolidated_run_counts_in_its_manifest_the_calls_that_the_stub_saw(
    tmp_path: Path, endpoint: AnthropicStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    out = tmp_path / "run"
    assert await _qa(*_args(out, _dataset(tmp_path), "--consolidate")) == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    seen = endpoint.counts["digest"] + endpoint.counts["adjudicator"]
    assert manifest["write_path"]["mode"] == "llm"
    assert manifest["write_path"]["summarizerCalls"] == seen > 0
