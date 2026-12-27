"""``--consolidation-lookahead``: the QA ingest queues every session, and the tick overlaps the digests.

Every test runs offline. The engine tests drive ``_common.ingest`` against a throwaway SQLite
store with a stub summarizer. The runner tests use the smoke runs of ``qa_bench`` with its fake
summarizer. No test reads a clock: the assertions compare logs, rows and manifests.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory import hooks_cli
from memtrunk_memory.api import set_memory_settings
from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.shared.models import (
    MemoryEntity,
    MemoryEntityMention,
    MemoryRelation,
    SessionMemory,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests import locomo_benchmark_support as support
from tests.test_consolidation_lookahead import Stub, Trace, _install, _store
from tests.test_public_qa_consolidation import _qa, qa_env

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import (  # noqa: E402
    _common,
    _qa_arms,
    _qa_consolidate,
    _qa_store,
    merge_shards,
    qa_bench,
)

# The module is not in BENCHMARK_SUBPROCESS_MODULES. The wait in ``hold`` needs this limit.
pytestmark = pytest.mark.timeout(300)
support.require_folder()
bench_run = support.load_script("bench_run")

__all__ = ["qa_env"]
SESSIONS = 6
WALL_CLOCK = {"consolidatedAt", "enrichedAt", "lastReinforcedAt", "updatedAt"}
SEEN = {"firstSeenTs", "lastSeenTs"}
FACTS_OFF = {"MEMORY_KNOWN_FACTS_ENABLED": "false"}
KEY = _qa_consolidate.LOOKAHEAD_KEY
MAX_CHARS = ("--max-chars", "8000")
STAGES = "recall,read,judge,report"


def _case() -> _common.Case:
    def session(n: int) -> _common.Session:
        said = f"I keep {n + 2} bees in the orchard behind the barn."
        return _common.Session(
            id=f"s{n}",
            when=f"2020-01-0{n + 1}",
            ts=f"2020-01-01T00:{n:02d}:00+00:00",
            turns=(
                _common.Turn(f"s{n}:0", "user", "Ann", said),
                _common.Turn(f"s{n}:1", "assistant", "Bot", f"Noted: {said}"),
            ),
        )

    return _common.Case("lookahead-user", tuple(map(session, range(SESSIONS))), ())


class Recorder:
    """A transport wrapper that lists each ``memory_consolidate`` call: session, wait, result."""

    def __init__(self, send: Any) -> None:
        self._send = send
        self.calls: list[tuple[str, bool, int]] = []

    async def __call__(self, payload: Any) -> tuple[int, Any]:
        status, reply = await self._send(payload)
        params = payload.get("params", {}) if isinstance(payload, dict) else {}
        if params.get("name") == "memory_consolidate":
            done = reply["result"]["structuredContent"]["consolidatedSessions"]
            self.calls.append(
                (params["arguments"]["session_id"], params["arguments"]["wait"], done)
            )
        return status, reply


def _remembered(row: dict[str, Any]) -> bool:
    """A turn that ``memory_remember`` stored: it starts with the date and the speaker name."""
    return row["role"] == "user" and row["content"].startswith("[")


async def _table(model: Any) -> list[dict[str, Any]]:
    async with get_memory_sessionmaker()() as session:
        found = (await session.execute(select(model).order_by(model.id))).scalars()
        return [{c.name: getattr(row, c.name) for c in model.__table__.columns} for row in found]


async def _state() -> dict[str, list[dict[str, Any]]]:
    """The memory tables that consolidation writes, in id order, without the clock columns.

    An entity keeps the first and last ``ts`` of its mentions, so a mention of a remembered turn
    gives it the clock of the ingest. Only a remembered turn may carry the clock of the ingest, so only its ``ts`` is masked. The
    ``ts`` of every other row, digest and fact rows included, must come from the dataset."""
    rows = []
    for row in await _table(SessionMemory):
        row = {k: v for k, v in row.items() if k not in WALL_CLOCK}
        if _remembered(row):
            row["ts"] = "ingest clock"
        else:
            assert str(row["ts"]).startswith("2020"), f"row {row['id']} has the ingest clock: {row}"
        rows.append(row)
    return {
        "rows": rows,
        "entities": [
            {
                k: v if k not in SEEN or str(v).startswith("2020") else "ingest clock"
                for k, v in entity.items()
            }
            for entity in await _table(MemoryEntity)
        ],
        "mentions": await _table(MemoryEntityMention),
        "relations": await _table(MemoryRelation),
    }


def _by_stable_key(state: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Replace each row id by (session, tier, role, content), so two arms compare without ids.

    An entity id becomes its normalised name, and a mention names its row by the same key."""
    rows = state["rows"]
    key = {r["id"]: (r["sessionId"], r["tier"], r["role"], r["content"]) for r in rows}
    assert len(set(key.values())) == len(rows)
    name = {e["id"]: e["normalizedName"] for e in state["entities"]}
    assert len(set(name.values())) == len(name)
    return {
        "rows": sorted(
            (
                {k: v for k, v in r.items() if k not in {"id", "sourceIds", "supersededBy"}}
                | {"key": key[r["id"]]}
                | {"sourceKeys": sorted(key[i] for i in r["sourceIds"] or [])}
                | {"supersededByKey": key.get(r["supersededBy"])}
                for r in rows
            ),
            key=lambda r: repr(r["key"]),
        ),
        "entities": sorted(
            ({k: v for k, v in e.items() if k != "id"} for e in state["entities"]),
            key=lambda e: e["normalizedName"],
        ),
        "mentions": sorted(
            (name[m["entityId"]], key[m["memoryId"]], m["userId"]) for m in state["mentions"]
        ),
        "relations": state["relations"],
    }


async def _arm(
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    driver: int,
    knob: int,
    overlap: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], Recorder, Trace]:
    """Ingest the case with a driver width and a stored knob. *overlap* holds each digest call
    until a second call was in flight one time. A passing run never reaches the limit of that
    wait. One expired wait releases the later calls, so a run with no overlap fails on its
    assert and not on the limit of the test."""
    trace, case, second = Trace(), _case(), asyncio.Event()
    for name, value in (
        ("MEMORY_EMBEDDING_PROVIDER", "none"),
        ("MEMORY_RERANKER_PROVIDER", "none"),
        ("MEMORY_SUMMARIZER_PROVIDER", "fake"),
    ):
        monkeypatch.setenv(name, value)

    async def hold(n: int) -> None:
        if trace.in_flight >= 2:
            second.set()
        try:
            await asyncio.wait_for(second.wait(), 120)
        except TimeoutError:
            second.set()

    async with _store(path, monkeypatch):
        await set_memory_settings(
            {
                "consolidationMaxRequestsPerMinute": 0.0,
                "consolidationMaxConcurrency": 1 if knob == 1 else 5,
                "memoryKnownFactsEnabled": False,
                "consolidationLookahead": knob,
            }
        )
        await hooks_cli.enable_local_deep_memory(case.user_id, _common.PROJECT)
        _install(monkeypatch, Stub(trace, hold=hold if overlap else None), trace)
        recorder = Recorder(hooks_cli.local_transport(case.user_id))
        client = _common.McpClient(_qa_consolidate.draining(recorder))
        await _common.ingest(client, case, consolidate=True, lookahead=driver)
        return await _state(), recorder, trace


async def test_the_queue_all_driver_stores_the_rows_of_the_per_session_driver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sequential, p_calls, _ = await _arm(tmp_path / "p.db", monkeypatch, driver=1, knob=1)
    queued_1, b1_calls, _ = await _arm(tmp_path / "b1.db", monkeypatch, driver=4, knob=1)
    queued_4, b4_calls, _ = await _arm(tmp_path / "b4.db", monkeypatch, driver=4, knob=4)

    assert queued_4 == queued_1
    assert _by_stable_key(queued_1) == _by_stable_key(sequential)
    assert [r["role"] for r in queued_4["rows"]].count("summary") == SESSIONS
    stable = _by_stable_key(queued_1)
    assert stable["entities"] and stable["mentions"]
    assert stable["relations"] == [], "the stub digest writes a relation now: compare its rows"
    assert p_calls.calls == [(f"s{n}", True, 1) for n in range(SESSIONS)]
    last = f"s{SESSIONS - 1}"
    for calls in (b1_calls.calls, b4_calls.calls):
        assert calls[:SESSIONS] == [(f"s{n}", False, 0) for n in range(SESSIONS)]
        assert calls[SESSIONS:] == [(last, True, SESSIONS), (last, True, 0)]


async def test_one_tick_of_the_queue_all_driver_overlaps_the_digest_calls_when_the_knob_is_four(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    widths: list[int] = []
    real = consolidation._process_user_group

    async def spy(sm: Any, group: list[Any], **kwargs: Any) -> Any:
        widths.append(len(group))
        return await real(sm, group, **kwargs)

    monkeypatch.setattr(consolidation, "_process_user_group", spy)
    rows, _, trace = await _arm(tmp_path / "b4.db", monkeypatch, driver=4, knob=4, overlap=True)
    assert widths == [SESSIONS] and trace.max_in_flight >= 2
    sequential, _, quiet = await _arm(tmp_path / "p.db", monkeypatch, driver=1, knob=1)
    assert quiet.max_in_flight == 1
    assert _by_stable_key(rows) == _by_stable_key(sequential)


async def test_the_per_session_driver_never_holds_two_jobs_in_a_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sizes: list[int] = []
    real = consolidation._user_groups

    def spy(runnable: list[Any]) -> list[list[Any]]:
        sizes.append(len(runnable))
        return real(runnable)

    monkeypatch.setattr(consolidation, "_user_groups", spy)
    await _arm(tmp_path / "p.db", monkeypatch, driver=1, knob=4)
    assert set(sizes) <= {1}


def _env(monkeypatch: pytest.MonkeyPatch, **values: str) -> None:
    for name, value in values.items():
        monkeypatch.setenv(name, value)


def _smoke(out: Path, *extra: str) -> list[str]:
    return ["--benchmark", "locomo", "--smoke", "--consolidate", "--out", str(out), *extra]


def _written(out: Path) -> dict[str, Any]:
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))


async def test_the_option_sets_the_knob_in_each_case_store_and_the_default_writes_nothing(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    written: list[dict[str, Any]] = []
    real = hooks_cli.set_local_memory_settings

    async def spy(values: dict[str, Any]) -> Any:
        written.append(dict(values))
        return await real(values)

    monkeypatch.setattr(qa_bench, "set_local_memory_settings", spy)
    assert await _qa(*_smoke(tmp_path / "one")) == 0
    assert written == []
    _env(monkeypatch, **FACTS_OFF)
    assert await _qa(*_smoke(tmp_path / "four", "--consolidation-lookahead", "4")) == 0
    assert written == [{KEY: 4}, {KEY: 4}]
    for out in ("one", "four"):
        rows = _qa_store.load_rows(tmp_path / out / "ingest.jsonl")
        assert all(r["corpus"]["consolidated_sessions"] == 2 for r in rows.values())


async def test_a_smoke_lookahead_run_counts_the_same_corpus_as_the_default_run(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert await _qa(*_smoke(tmp_path / "one")) == 0
    _env(monkeypatch, **FACTS_OFF)
    assert await _qa(*_smoke(tmp_path / "four", "--consolidation-lookahead", "4")) == 0
    stable = ("tier_counts", "graph_counts", "consolidated_sessions")
    one, four = (_qa_store.load_rows(tmp_path / n / "ingest.jsonl") for n in ("one", "four"))
    assert {k: {s: r["corpus"][s] for s in stable} for k, r in one.items()} == {
        k: {s: r["corpus"][s] for s in stable} for k, r in four.items()
    }
    assert (tmp_path / "one" / "summary.json").read_bytes() == (
        tmp_path / "four" / "summary.json"
    ).read_bytes()


async def test_a_lookahead_with_known_facts_on_stops_before_any_ingest(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke(out, "--consolidation-lookahead", "4")) == 1
    err = capsys.readouterr().err
    assert "needs known facts off" in err
    assert "MEMORY_KNOWN_FACTS_ENABLED=false" in err and "MEMORY_KNOWN_FACTS_K=0" in err
    assert not (out / "ingest.jsonl").exists() and not (out / "manifest.json").exists()


@pytest.mark.parametrize(
    "values",
    [FACTS_OFF, {"MEMORY_KNOWN_FACTS_K": "0"}],
    ids=["enabled-off", "k-zero"],
)
async def test_a_lookahead_with_known_facts_off_runs_and_records_the_value(
    values: dict[str, str], tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _env(monkeypatch, **values)
    out = tmp_path / "run"
    assert await _qa(*_smoke(out, "--consolidation-lookahead", "4")) == 0
    assert _written(out)["write_path"][KEY] == 4


def test_the_other_write_path_switches_must_stay_on_with_a_lookahead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _env(monkeypatch, **FACTS_OFF, MEMORY_SYNTHESIS_ENABLED="false")
    with pytest.raises(_qa_consolidate.ConsolidationError, match="memorySynthesisEnabled"):
        _qa_consolidate.check_switches(lookahead=4)
    _env(monkeypatch, MEMORY_SYNTHESIS_ENABLED="true")
    assert _qa_consolidate.check_switches(lookahead=4)["memoryKnownFactsEnabled"] is False


def test_the_default_still_needs_known_facts_on(monkeypatch: pytest.MonkeyPatch) -> None:
    _env(monkeypatch, **FACTS_OFF)
    with pytest.raises(_qa_consolidate.ConsolidationError, match="memoryKnownFactsEnabled"):
        _qa_consolidate.check_switches()


def test_the_option_needs_consolidation_and_a_value_from_one_to_eight(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for argv, message in (
        (["--benchmark", "locomo", "--smoke", "--consolidation-lookahead", "4"], "--consolidate"),
        (_smoke(tmp_path / "r", "--consolidation-lookahead", "9"), "from 1 to 8"),
        (_smoke(tmp_path / "r", "--consolidation-lookahead", "0"), "from 1 to 8"),
    ):
        with pytest.raises(SystemExit):
            qa_bench.main(argv)
        assert message in capsys.readouterr().err


async def test_a_run_writes_the_lookahead_into_write_path_and_never_into_the_settings(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _env(monkeypatch, **FACTS_OFF)
    out = tmp_path / "four"
    assert await _qa(*_smoke(out, "--consolidation-lookahead", "4")) == 0
    manifest = _written(out)
    assert manifest["write_path"][KEY] == 4
    assert KEY not in json.dumps(manifest["settings"]) and KEY not in _qa_arms.ALLOWED_SETTINGS


async def test_a_default_consolidated_run_records_a_lookahead_of_one(
    tmp_path: Path, qa_env: None
) -> None:
    out = tmp_path / "one"
    assert await _qa(*_smoke(out)) == 0
    assert _written(out)["write_path"][KEY] == 1


async def test_a_raw_run_records_no_lookahead(tmp_path: Path, qa_env: None) -> None:
    out = tmp_path / "raw"
    assert await _qa("--benchmark", "locomo", "--smoke", "--out", str(out)) == 0
    assert KEY not in _written(out)["write_path"]


async def test_a_copy_of_a_lookahead_run_is_accepted_and_keeps_the_value_of_its_source(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _env(monkeypatch, **FACTS_OFF)
    source, target = tmp_path / "source", tmp_path / "target"
    assert await _qa(*_smoke(source, "--consolidation-lookahead", "4", *MAX_CHARS)) == 0
    assert await _qa(*_smoke(target, "--from-run", str(source), "--k", "3", *MAX_CHARS)) == 0
    assert _written(target)["from_run"]["runId"] == "source"
    assert _written(target)["write_path"] == {KEY: 4}
    resume = _smoke(target, "--k", "3", *MAX_CHARS, "--resume", "--stages", STAGES)
    assert await _qa(*resume, "--consolidation-lookahead", "2") == 0
    assert _written(target)["write_path"][KEY] == 4


async def test_resume_accepts_another_lookahead_and_records_the_value_of_the_launch_that_finishes(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _env(monkeypatch, **FACTS_OFF)
    out = tmp_path / "run"
    assert await _qa(*_smoke(out, "--consolidation-lookahead", "4", "--stages", "ingest")) == 0
    assert KEY not in _written(out).get("write_path", {})
    rest = _smoke(
        out, "--consolidation-lookahead", "2", "--resume", "--stages", "recall,read,judge,report"
    )
    assert await _qa(*rest) == 0
    assert _written(out)["write_path"][KEY] == 2


def _shard_manifest(lookahead: int | None, *, calls: int = 3) -> dict[str, Any]:
    write_path: dict[str, Any] = {"mode": "llm", "switches": {}, "summarizerCalls": calls}
    if lookahead is not None:
        write_path[KEY] = lookahead
    return {
        "write_path": write_path,
        "memory": {"consolidation": "on"},
        "dataset": {"name": "smoke"},
        "selection": {},
    }


def test_shards_that_differ_in_the_lookahead_compare_equal_and_merge_one_record() -> None:
    comparable = merge_shards._comparable
    assert comparable(_shard_manifest(1)) == comparable(_shard_manifest(4))
    assert comparable(_shard_manifest(1)) == comparable(_shard_manifest(None))

    class Shard:
        def __init__(self, lookahead: int | None) -> None:
            self.manifest = _shard_manifest(lookahead)

    record = merge_shards._lookahead_record
    assert record([Shard(4), Shard(4)]) == {KEY: 4}
    assert record([Shard(4), Shard(1)]) == {KEY: [1, 4]}
    assert record([Shard(None), Shard(2)]) == {KEY: 2}
    assert record([Shard(None)]) == {}


async def test_real_shards_built_with_other_lookaheads_merge_into_one_run(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _env(monkeypatch, **FACTS_OFF)
    shards = [tmp_path / "shard1", tmp_path / "shard2"]
    for index, (out, width) in enumerate(zip(shards, ("2", "4"), strict=True), 1):
        argv = _smoke(out, "--shard", f"{index}/2", "--consolidation-lookahead", width, *MAX_CHARS)
        argv[1] = "longmemeval"
        assert await _qa(*argv) == 0
    merged = merge_shards.merge(shards, tmp_path / "merged", dataset=None, smoke=True)
    assert merged["write_path"][KEY] == [2, 4]


def test_a_preset_carries_the_option_and_the_launcher_forwards_it_to_every_stage(
    tmp_path: Path,
) -> None:
    (tmp_path / "wide-llm.toml").write_text(
        'name = "wide-llm"\nrunner = "run_qa"\n'
        'args = ["--consolidate", "--consolidation-lookahead", "4"]\n'
        '[env]\nMEMORY_KNOWN_FACTS_ENABLED = "false"\n',
        encoding="utf-8",
    )
    preset = bench_run.load_preset("wide-llm", tmp_path)
    assert preset.consolidates and preset.env == FACTS_OFF
    arguments = bench_run.runner_arguments(preset, None, Path("data.json"), smoke=False)
    assert arguments[arguments.index("--consolidation-lookahead") + 1] == "4"
    assert "--consolidation-lookahead" not in bench_run.OWNED_OPTIONS


def test_the_twin_check_ignores_the_lookahead_of_a_source_that_made_no_summarizer_call() -> None:
    stored = {"write_path": {"mode": "llm", "summarizerCalls": 0, KEY: 4}}
    assert _qa_arms.twin_write_path_problem(stored, "llm") is None
