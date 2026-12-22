"""The hook-shaped ingest of the public QA runner: ``--ingest hook``.

The option builds the corpus of a hook-only install. The tests run offline over the smoke dataset
or over a dataset file with a short turn. No test makes a network call.
"""

from __future__ import annotations

import copy
import json
import os
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import update

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_memory import hooks_cli  # noqa: E402
from memtrunk_memory.injection.injection import build_recalled_memory_block_with_ids  # noqa: E402
from memtrunk_memory.shared.models import SessionMemory  # noqa: E402
from memtrunk_benchmarks import (  # noqa: E402
    _common,
    _qa_cost,
    _qa_hook,
    _qa_selection,
    locomo_bench,
    qa_bench,
)
from tests.qa_stub import reset_process_state  # noqa: E402
from tests.test_public_qa_runner import _qa, _smoke_args  # noqa: E402

SHORT_TEXT = "Ok, thanks."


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
    reset_process_state()


def rows_of(run: Path, stage: str) -> list[dict[str, Any]]:
    path = run / f"{stage}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def manifest_of(run: Path) -> dict[str, Any]:
    return json.loads((run / "manifest.json").read_text(encoding="utf-8"))


def _short_turn_dataset(tmp_path: Path) -> Path:
    """The LoCoMo smoke dataset with one turn under the 20 characters that enrichment needs."""
    samples = copy.deepcopy(locomo_bench._SMOKE_SAMPLES)
    samples[0]["conversation"]["session_1"][1]["text"] = SHORT_TEXT
    path = tmp_path / "short.json"
    path.write_text(json.dumps(samples), encoding="utf-8")
    return path


def _query(run: Path, sql: str) -> list[tuple[Any, ...]]:
    with sqlite3.connect(run / "store" / "benchmark.db") as db:
        return db.execute(sql).fetchall()


async def _ingest_hook(run: Path, dataset: Path | None = None, *extra: str) -> int:
    where = ["--dataset", str(dataset)] if dataset else ["--smoke"]
    return await _qa(
        "--benchmark", "locomo", *where, "--out", str(run), "--stages", "ingest", *extra,
        "--ingest", "hook", "--yes",
    )  # fmt: skip


@pytest.fixture
def endpoint_env(qa_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMTRUNK_QA_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("MEMTRUNK_QA_API_KEY", "sk-test-FAKE-0123456789abcdef")
    monkeypatch.setenv("MEMTRUNK_QA_READER_MODEL", "stub-reader")
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MODEL", "stub-judge")


# --- the corpus and the gold map --------------------------------------------------------------


async def test_the_hook_ingest_stores_one_row_per_long_turn_and_maps_each_to_its_turn(
    tmp_path: Path, endpoint_env: None
) -> None:
    run, dataset = tmp_path / "run", _short_turn_dataset(tmp_path)
    assert await _ingest_hook(run, dataset) == 0
    cases = locomo_bench.load_cases(dataset)
    ingest, gold = rows_of(run, "ingest"), {r["id"]: r for r in rows_of(run, "gold")}
    assert [r["id"] for r in ingest] == [c.user_id for c in cases]
    for case, row in zip(cases, ingest, strict=True):
        turns = [t for s in case.sessions for t in s.turns]
        short = [t.ref for t in turns if len(t.text.strip()) < 20]
        stored = _query(
            run,
            "select id, role, content, tier, sessionId from session_memory"
            f" where userId = '{row['store_user']}' order by id",
        )
        refs = gold[row["store_user"]]["refs"]
        assert sorted(int(i) for i in refs) == [r[0] for r in stored]
        assert sorted(refs.values()) == sorted(t.ref for t in turns if t.ref not in short)
        assert {r[3] for r in stored} == {"working"}
        by_ref = {t.ref: (s, t) for s in case.sessions for t in s.turns}
        for memory_id, role, content, _tier, session_id in stored:
            session, turn = by_ref[refs[str(memory_id)]]
            assert (role, content, session_id) == (turn.role, turn.text.strip(), session.id)
        assert row["ingest"] == "hook" and row["captured"] == len(turns)
        assert row["enriched"] == len(stored) == len(turns) - len(short)
        assert row["unstored"] == short
    assert any(row["unstored"] for row in ingest)
    assert _query(run, "select count(*) from session_memory where tier = 'episodic'") == [(0,)]


async def test_a_hook_run_keeps_the_gold_map_without_max_chars(
    tmp_path: Path, qa_env: None
) -> None:
    run = tmp_path / "run"
    assert await _ingest_hook(run) == 0
    assert rows_of(run, "gold") and manifest_of(run)["settings"]["ingest"] == "hook"
    assert "maxChars" not in manifest_of(run)["settings"]


async def test_a_bench_run_writes_the_rows_and_manifest_that_it_wrote_before(
    tmp_path: Path, qa_env: None
) -> None:
    run = tmp_path / "run"
    assert await _qa(*_smoke_args(run, "locomo", "--stages", "ingest")) == 0
    assert "ingest" not in manifest_of(run)["settings"]
    measures = {
        "timings",
        "timingHistograms",
        "embedRowsPerSec",
        "embeddingCache",
        "ingestWallS",
        "consolidateWallS",
        "summarizer_calls",
        "rowsByTier",
        "rowsByRole",
        "digestRows",
        "factRows",
        "procedureRows",
        "dbBytes",
        "embedding",
    }
    for row in rows_of(run, "ingest"):
        assert set(row) - measures == {"id", "store_user", "sessions", "turns", "corpus"}
    assert not (run / "gold.jsonl").exists()
    assert _query(run, "select count(*) from session_memory where tier = 'episodic'")[0][0] > 0


async def test_the_hook_ingest_makes_no_memory_remember_call(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    names: list[str] = []
    real = _common.McpClient.tool

    async def spy(self: Any, name: str, arguments: dict[str, Any]) -> Any:
        names.append(name)
        return await real(self, name, arguments)

    monkeypatch.setattr(_common.McpClient, "tool", spy)
    assert await _ingest_hook(tmp_path / "hook") == 0
    assert "memory_capture_turn" in names and "memory_remember" not in names
    names.clear()
    assert await _qa(*_smoke_args(tmp_path / "bench", "locomo", "--stages", "ingest")) == 0
    assert "memory_remember" in names


# --- the content check ------------------------------------------------------------------------


async def test_an_edited_row_makes_the_content_check_raise(tmp_path: Path, qa_env: None) -> None:
    case = locomo_bench.smoke_cases()[0]
    run = tmp_path / "store"
    run.mkdir()
    _common.isolated_environment(run, offline=True)
    async with hooks_cli.local_memory():
        user = f"{case.user_id}~control"
        client = _common.McpClient(hooks_cli.local_transport(user))
        stored = await _common.ingest(client, case, remember=False)
        assert stored == {}
        await hooks_cli.drain_local_enrichment()
        corpus = await _qa_hook.stored_corpus(user, case)
        assert corpus.captured == corpus.enriched == len(corpus.ref_by_id) == 9
        async with hooks_cli.get_memory_sessionmaker()() as db, db.begin():
            await db.execute(
                update(SessionMemory)
                .where(SessionMemory.userId == user)
                .where(SessionMemory.id == next(iter(corpus.ref_by_id)))
                .values(content="an edited row")
            )
        with pytest.raises(_qa_hook.HookIngestError, match="does not hold the text"):
            await _qa_hook.stored_corpus(user, case)


async def test_a_turn_that_stays_in_the_inbox_stops_the_ingest(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def nothing() -> int:
        return 0

    monkeypatch.setattr(_qa_hook, "drain_local_enrichment", nothing)
    run = tmp_path / "run"
    assert await _ingest_hook(run) == 1
    assert not (run / "ingest.jsonl").exists() or not rows_of(run, "ingest")


# --- the manifest, resume and --from-run ------------------------------------------------------


async def test_resume_refuses_a_run_made_with_the_other_ingest(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    bench, hook = tmp_path / "bench", tmp_path / "hook"
    assert await _qa(*_smoke_args(bench, "locomo", "--stages", "ingest")) == 0
    assert await _ingest_hook(hook) == 0
    capsys.readouterr()
    assert await _qa(*_smoke_args(bench, "locomo", "--resume", "--ingest", "hook")) == 1
    error = capsys.readouterr().err
    assert "--resume" in error and "--ingest bench" in error and "ingest the dataset again" in error
    assert await _qa(*_smoke_args(hook, "locomo", "--resume")) == 1
    assert "--ingest hook" in capsys.readouterr().err
    assert await _qa(*_smoke_args(hook, "locomo", "--resume", "--ingest", "hook")) == 0


async def test_from_run_refuses_a_corpus_made_with_the_other_ingest(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    bench, hook = tmp_path / "bench", tmp_path / "hook"
    assert await _qa(*_smoke_args(bench, "locomo", "--max-chars", "8000")) == 0
    assert await _qa(*_smoke_args(hook, "locomo", "--max-chars", "8000", "--ingest", "hook")) == 0
    capsys.readouterr()
    argv = ["--from-run", str(bench), "--max-chars", "8000", "--ingest", "hook"]
    assert await _qa(*_smoke_args(tmp_path / "one", "locomo", *argv)) == 1
    error = capsys.readouterr().err
    assert "--from-run" in error and "--ingest bench" in error
    argv = ["--from-run", str(hook), "--max-chars", "8000"]
    assert await _qa(*_smoke_args(tmp_path / "two", "locomo", *argv)) == 1
    assert "--ingest hook" in capsys.readouterr().err
    assert not (tmp_path / "one").exists() and not (tmp_path / "two").exists()
    argv = ["--from-run", str(hook), "--max-chars", "8000", "--ingest", "hook", "--k", "5"]
    assert await _qa(*_smoke_args(tmp_path / "three", "locomo", *argv)) == 0


def test_the_consolidated_hook_arm_is_refused(
    qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        qa_bench.main(["--benchmark", "locomo", "--smoke", "--ingest", "hook", "--consolidate"])
    assert "--ingest hook" in capsys.readouterr().err


# --- the recall rows and the reader line ------------------------------------------------------


async def test_a_hook_run_recalls_dated_role_rows_and_a_bench_run_does_not(
    tmp_path: Path, qa_env: None
) -> None:
    hook, bench = tmp_path / "hook", tmp_path / "bench"
    assert await _qa(*_smoke_args(hook, "locomo", "--ingest", "hook")) == 0
    assert await _qa(*_smoke_args(bench, "locomo")) == 0
    for row in rows_of(hook, "recall"):
        for memory in row["memories"]:
            assert set(memory) == {"session", "content", "dates", "ts", "role"}
            assert (
                memory["dates"] == [] and memory["ts"] and memory["role"] in ("user", "assistant")
            )
    for row in rows_of(bench, "recall"):
        assert all(set(memory) == {"session", "content", "dates"} for memory in row["memories"])
    assert {r["dated_from_mapping"] for r in rows_of(hook, "read")} == {0}
    assert manifest_of(hook)["settings"]["ingest"] == "hook"


def test_a_hook_memory_renders_as_the_product_renders_it() -> None:
    memory = {
        "session": "s",
        "content": "  Biscuit\n graduated   today ",
        "dates": [],
        "ts": "2023-05-08T13:56:00Z",
        "role": "user",
    }
    lines, dated = qa_bench.render_memories([memory])
    assert dated == 0
    assert lines == ["[2023-05-08T13:56:00Z] user: Biscuit graduated today"]
    row = {
        "id": 1,
        "tier": "working",
        "ts": memory["ts"],
        "role": "user",
        "content": memory["content"],
    }
    block = build_recalled_memory_block_with_ids([row]).text
    assert block is not None and lines[0] in block.splitlines()


def test_hook_lines_are_sorted_by_timestamp_and_keep_the_recall_order_on_a_tie() -> None:
    def memory(ts: str, text: str) -> dict[str, Any]:
        return {"session": "s", "content": text, "dates": [], "ts": ts, "role": "assistant"}

    recalled = [
        memory("2023-06-20T10:15:00Z", "later"),
        memory("2023-05-08T13:56:00Z", "first a"),
        memory("2023-05-08T13:56:00Z", "first b"),
    ]
    lines, _ = qa_bench.render_memories(recalled)
    assert [line.rsplit(": ", 1)[1] for line in lines] == ["first a", "first b", "later"]
    rows = [{"id": i, "tier": "working", **{k: m[k] for k in ("ts", "role", "content")}}
            for i, m in enumerate(recalled)]  # fmt: skip
    block = build_recalled_memory_block_with_ids(rows).text
    assert block is not None
    assert [line for line in block.splitlines() if line in lines] == lines


def test_a_bench_memory_renders_as_it_did_before() -> None:
    memory = {"session": "s", "content": "[8 May] Maya: hi", "dates": ["8 May"]}
    assert qa_bench.render_memories([memory]) == (["[8 May] Maya: hi"], 0)
    other = {"session": "s", "content": "a digest", "dates": ["8 May"]}
    assert qa_bench.render_memories([other]) == (["[8 May] a digest"], 1)


def test_the_capture_key_follows_the_product() -> None:
    assert _qa_hook.capture_key("s-1", 3) == "imp:ingest:s-1:s-1:3"
    long = _qa_hook.capture_key("s" * 80, 3)
    assert long.startswith("imp:") and len(long) < 128


# --- the estimate -----------------------------------------------------------------------------


async def test_the_hook_estimate_has_no_per_turn_ingest_call(
    qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    base = ["--benchmark", "locomo", "--smoke", "--estimate", "--json"]
    assert await qa_bench.amain(base) == 0
    bench = json.loads(capsys.readouterr().out)
    assert await qa_bench.amain([*base, "--ingest", "hook"]) == 0
    hook = json.loads(capsys.readouterr().out)
    cases = locomo_bench.smoke_cases()
    sessions = [s for c in cases for s in c.sessions]
    turns = sum(len(s.turns) for s in sessions)
    batches = sum(-(-len(s.turns) // _common._CAPTURE_BATCH) for s in sessions)
    assert bench["stages"]["ingest"]["memory_calls"] == batches + turns + len(sessions)
    assert hook["stages"]["ingest"]["memory_calls"] == batches + len(sessions)
    assert bench["ingest_load"]["embed_calls"] == turns
    assert "embed_calls" not in hook["ingest_load"]
    assert hook["ingest_load"]["enrichment_embed_calls"] == -(-turns // _qa_cost.ENRICHMENT_BATCH)
    text = "\n".join(_qa_cost.format_ingest_load(hook["ingest_load"]))
    assert "enrichment embed calls" in text and "from memory_remember" not in text


def test_the_gold_row_of_a_hook_corpus_is_the_row_that_the_selector_arm_reads() -> None:
    row = _qa_selection.gold_row("user", {7: "D1:1"})
    assert row == {"id": "user", "refs": {"7": "D1:1"}}
