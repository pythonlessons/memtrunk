"""The measurement keys of the public QA runner: timings, call records, the stages file and the
write-path checks.

Nothing here changes a result. The chat endpoint runs over ``httpx.MockTransport`` and no test
sleeps or reaches the network.
"""

from __future__ import annotations

import json
import os
import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import (  # noqa: E402
    _common,
    _qa_consolidate,
    _qa_llm,
    locomo_bench,
)
from tests.qa_stub import reset_process_state  # noqa: E402
from tests.test_public_qa_runner import (  # noqa: E402
    FakeTime,
    _client,
    _qa,
    _scripted,
    _smoke_args,
)


@pytest.fixture(autouse=True)
def _clean_process() -> Iterator[None]:
    reset_process_state()
    yield
    reset_process_state()


@pytest.fixture
def qa_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    saved = dict(os.environ)
    for name in [n for n in os.environ if n.startswith(("MEMTRUNK_QA_", "MEMORY_"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    yield
    os.environ.clear()
    os.environ.update(saved)


def rows_of(run: Path, stage: str) -> list[dict[str, Any]]:
    path = run / f"{stage}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


async def test_a_reply_after_retries_carries_the_attempts_and_the_wait() -> None:
    clock = FakeTime()
    handler, seen = _scripted(
        (429, {"Retry-After": "7"}), (503, {"retry-after": "11.5"}), (200, {})
    )
    async with _client(handler, clock) as client:
        reply = await client.complete("p", max_tokens=1)
    assert seen == [429, 503, 200]
    assert (reply.attempts, reply.wait_ms, reply.ms) == (3, 18500.0, 0.0)


async def test_a_first_try_reply_has_one_attempt_and_no_wait() -> None:
    handler, _ = _scripted((200, {}))
    async with _client(handler, FakeTime()) as client:
        reply = await client.complete("p", max_tokens=1)
    assert (reply.attempts, reply.wait_ms) == (1, 0.0)


async def test_the_rate_limit_wait_counts_as_wait_and_not_as_call_time() -> None:
    clock = FakeTime()
    handler, _ = _scripted((200, {}))
    async with _client(handler, clock, rpm=1) as client:
        await client.complete("p", max_tokens=1)
        reply = await client.complete("p", max_tokens=1)
    assert reply.wait_ms > 0.0 and reply.ms == 0.0


def test_a_reply_built_without_the_measures_reads_as_zero_wait_and_one_attempt() -> None:
    reply = _qa_llm.Reply("text")
    assert (reply.ms, reply.attempts, reply.wait_ms) == (0.0, 1, 0.0)


STAGE_NAMES = {
    "total",
    "gather_wall",
    "lexical",
    "query_embed",
    "dense_parent",
    "dense_chunk",
    "concept",
    "fusion",
    "fetch_memories",
    "rerank",
    "reselect_embeddings",
    "finalize",
    "session_vote",
    "temporal_boost",
    "gate_score",
    "render",
}


async def test_a_smoke_recall_row_carries_the_stage_timings(tmp_path: Path, qa_env: None) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo")) == 0
    rows = rows_of(out, "recall")
    assert rows
    for row in rows:
        assert set(row["timings"]) == STAGE_NAMES
        assert all(isinstance(v, float) for v in row["timings"].values())
        assert row["timings"]["total"] > 0.0 and row["timings"]["render"] > 0.0
        assert row["timings"]["gate_score"] == 0.0
        assert row["recallMs"] >= row["timings"]["total"]
        assert (row["denseSkipped"], row["rerankFailed"]) == (True, False)
    assert "timings" not in json.loads((out / "manifest.json").read_text())["settings"]


async def test_no_timings_leaves_the_recall_row_as_it_was(tmp_path: Path, qa_env: None) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo", "--no-timings")) == 0
    for row in rows_of(out, "recall"):
        assert not {"timings", "recallMs", "denseSkipped", "rerankFailed"} & set(row)
    assert json.loads((out / "manifest.json").read_text())["settings"]["timings"] is False


def test_stat_reads_the_quantiles_by_nearest_rank_and_rounds_to_a_microsecond() -> None:
    values = [float(n) for n in range(1, 101)]
    assert _common.stat(values) == {
        "count": 100,
        "mean": 50.5,
        "p50": 50.0,
        "p90": 90.0,
        "p95": 95.0,
        "p99": 99.0,
        "max": 100.0,
    }
    assert _common.stat([0.12345678])["p50"] == 0.123
    assert _common.stat([]) == {k: None for k in ("mean", "p50", "p90", "p95", "p99", "max")} | {
        "count": 0
    }


INGEST_TIMER_KEYS = {
    "timings",
    "timingHistograms",
    "embedRowsPerSec",
    "ingestWallS",
    "consolidateWallS",
}
STORE_KEYS = {
    "summarizer_calls",
    "rowsByTier",
    "rowsByRole",
    "digestRows",
    "factRows",
    "procedureRows",
    "dbBytes",
    "embedding",
}


async def test_a_smoke_ingest_row_carries_the_timers_and_the_store_facts(
    tmp_path: Path, qa_env: None
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo")) == 0
    for row in rows_of(out, "ingest"):
        assert (INGEST_TIMER_KEYS | STORE_KEYS) <= set(row)
        timings = row["timings"]
        assert set(timings) == {"capture", "remember", "consolidate"}
        assert timings["capture"]["count"] == timings["remember"]["count"] == row["turns"]
        assert not any("samplesMs" in block for block in timings.values())
        assert timings["consolidate"]["count"] == row["sessions"]
        assert timings["remember"]["p50"] >= 0.0 and timings["remember"]["max"] > 0.0
        assert row["ingestWallS"] >= row["consolidateWallS"] >= 0.0
        assert row["embedRowsPerSec"] is None
        assert row["embedding"]["provider"] == "none" and row["embedding"]["dim"] is None
        assert row["embedding"]["nullReason"]
        assert row["dbBytes"] > 0 and row["summarizer_calls"] == 0
        assert sum(row["rowsByTier"].values()) == sum(row["rowsByRole"].values()) > 0
        assert (row["digestRows"], row["factRows"], row["procedureRows"]) == (0, 0, 0)


async def test_no_timings_drops_the_timers_and_keeps_the_store_facts(
    tmp_path: Path, qa_env: None
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo", "--no-timings")) == 0
    for row in rows_of(out, "ingest"):
        assert not INGEST_TIMER_KEYS & set(row)
        assert STORE_KEYS <= set(row)


async def test_the_ingest_helper_without_a_timer_returns_what_it_always_did() -> None:
    calls: list[str] = []

    async def send(request: Any) -> tuple[int, Any]:
        calls.append(request["params"]["name"])
        return 200, {"result": {"isError": False, "structuredContent": {"remembered_ids": [1]}}}

    case = locomo_bench.smoke_cases()[0]
    ref_by_id = await _common.ingest(_common.McpClient(send), case)
    assert ref_by_id and "memory_capture_turn" in calls


SWITCHES = {
    "memorySynthesisEnabled": "MEMORY_SYNTHESIS_ENABLED",
    "memoryDigestPitfallEnabled": "MEMORY_DIGEST_PITFALL_ENABLED",
    "memoryDedupAdjudicatorEnabled": "MEMORY_DEDUP_ADJUDICATOR_ENABLED",
    "memoryKnownFactsEnabled": "MEMORY_KNOWN_FACTS_ENABLED",
    "memoryFactQualityGateEnabled": "MEMORY_FACT_QUALITY_GATE_ENABLED",
}
SUMMARIZER_KEY = "sk-test-FAKE-summarizer-0123456789"


@pytest.fixture
def deny_network(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    attempts: list[str] = []

    def refuse(*args: Any, **kwargs: Any) -> Any:
        attempts.append("network")
        raise AssertionError("the raw run reached for the network")

    async def refuse_async(*args: Any, **kwargs: Any) -> Any:
        refuse()

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", refuse_async)
    return attempts


def test_check_switches_returns_the_five_values_when_all_are_on() -> None:
    assert _qa_consolidate.check_switches() == dict.fromkeys(SWITCHES, True)


@pytest.mark.parametrize(("name", "variable"), SWITCHES.items())
def test_check_switches_names_each_switch_that_is_off(
    name: str, variable: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(variable, "false")
    with pytest.raises(_qa_consolidate.ConsolidationError) as raised:
        _qa_consolidate.check_switches()
    assert name in str(raised.value) and variable in str(raised.value)
    assert "--consolidate" in str(raised.value)


@pytest.mark.parametrize("variable", SWITCHES.values())
async def test_a_consolidated_run_with_a_write_path_switch_off_stops_before_any_work(
    variable: str,
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(variable, "false")
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo", "--consolidate")) == 1
    assert variable in capsys.readouterr().err
    assert not (out / "ingest.jsonl").exists() and not (out / "manifest.json").exists()


async def test_a_consolidated_run_records_the_switches_and_the_calls(
    tmp_path: Path, qa_env: None
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo", "--consolidate")) == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["write_path"] == {
        "mode": "llm",
        "switches": dict.fromkeys(SWITCHES, True),
        "summarizerEnv": None,
        "consolidationLookahead": 1,
        "summarizerCalls": 0,
    }
    assert manifest["memory"]["consolidation_switches"]["memorySynthesisEnabled"] is True


@pytest.mark.parametrize(
    "variable",
    [
        "MEMORY_SUMMARIZER_API_KEY",
        "MEMORY_SUMMARIZER_PROVIDER",
        "MEMORY_SUMMARIZER_BASE_URL",
        "MEMORY_SUMMARIZER_MODEL",
    ],
)
async def test_a_raw_run_refuses_a_summarizer_variable_and_never_prints_its_value(
    variable: str,
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(variable, SUMMARIZER_KEY)
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo")) == 1
    seen = capsys.readouterr()
    assert variable in seen.err and "--allow-summarizer-env" in seen.err
    assert SUMMARIZER_KEY not in seen.out + seen.err
    assert not (out / "ingest.jsonl").exists()


async def test_the_allow_option_lets_a_raw_run_start_and_the_manifest_says_so(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_SUMMARIZER_API_KEY", SUMMARIZER_KEY)
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo", "--allow-summarizer-env")) == 0
    write_path = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["write_path"]
    assert write_path["summarizerEnv"] == "allowed" and write_path["summarizerCalls"] == 0
    assert SUMMARIZER_KEY not in (out / "manifest.json").read_text(encoding="utf-8")


async def test_a_consolidated_run_does_not_need_the_allow_option(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_SUMMARIZER_API_KEY", SUMMARIZER_KEY)
    assert await _qa(*_smoke_args(tmp_path / "run", "locomo", "--consolidate")) == 0


async def test_a_raw_smoke_run_makes_no_network_call_and_records_no_llm_write_path(
    tmp_path: Path, qa_env: None, deny_network: list[str]
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo")) == 0
    assert deny_network == []
    write_path = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["write_path"]
    assert write_path == {
        "mode": "raw",
        "switches": None,
        "summarizerEnv": "absent",
        "summarizerCalls": 0,
    }
    for row in rows_of(out, "ingest"):
        assert row["corpus"]["llm_summarizer_configured"] is False
        assert row["summarizer_calls"] == 0
    assert not (out / "summarizer_calls.jsonl").exists()


NEW_KEYS = {
    "recall": {"timings", "recallMs", "denseSkipped", "rerankFailed"},
    "read": {"ms", "attempts", "wait_ms"},
    "judge": {"ms", "attempts", "wait_ms"},
}


@pytest.mark.parametrize("benchmark", ["locomo", "longmemeval"])
@pytest.mark.parametrize("extra", [(), ("--max-chars", "8000")])
async def test_the_timings_change_no_verdict_no_delivered_id_and_no_summary_byte(
    benchmark: str, extra: tuple[str, ...], tmp_path: Path, qa_env: None
) -> None:
    timed, plain = tmp_path / "timed", tmp_path / "plain"
    assert await _qa(*_smoke_args(timed, benchmark, "--yes", *extra)) == 0
    assert await _qa(*_smoke_args(plain, benchmark, "--yes", "--no-timings", *extra)) == 0
    assert (timed / "summary.json").read_bytes() == (plain / "summary.json").read_bytes()
    for stage, new in NEW_KEYS.items():
        with_timings = [r for r in rows_of(timed, stage)]
        assert all(new <= set(r) for r in with_timings)
        kept = [{k: v for k, v in r.items() if k not in new | {"scorerMs"}} for r in with_timings]
        assert kept == [
            {k: v for k, v in r.items() if k != "scorerMs"} for r in rows_of(plain, stage)
        ]
    delivered = [r.get("deliveredIds") for r in rows_of(timed, "recall")]
    assert delivered == [r.get("deliveredIds") for r in rows_of(plain, "recall")]
    assert [r["correct"] for r in rows_of(timed, "judge")] == [
        r["correct"] for r in rows_of(plain, "judge")
    ]


async def test_a_resume_reads_rows_that_lack_the_new_keys(tmp_path: Path, qa_env: None) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo")) == 0
    before = (out / "summary.json").read_bytes()
    for stage, new in NEW_KEYS.items():
        old = [{k: v for k, v in row.items() if k not in new} for row in rows_of(out, stage)]
        (out / f"{stage}.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in old),
            encoding="utf-8",
        )
    (out / "stages.json").unlink()
    (out / "summary.json").unlink()
    assert await _qa(*_smoke_args(out, "locomo", "--resume", "--stages", "report")) == 0
    assert (out / "summary.json").read_bytes() == before
