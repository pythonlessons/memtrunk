"""The QA runner loads finished cases from the stores directory: ``--reuse`` and ``--stores-dir``.

Every run here is an offline smoke run, except the runs that test the refusal of ``--reuse auto``.
A smoke run names its dataset by the hash of its question list, so a source and a request match
only when they ask the same questions. A test makes a source with a full run and cuts its ingest
rows to the cases that the source "holds". The refusal tests start from a dataset file and a stub
endpoint, because a smoke run never refuses. No test reaches an endpoint or the network.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import json
import os
import shutil
import sqlite3
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

import memtrunk_memory
from memtrunk_memory.shared import gateway_policy, knob_store
from memtrunk_memory.shared.platform.engine import reset_memory_engine_for_testing
from memtrunk_memory.ingestion import summarizer
from tests.qa_stub import reset_process_state
from tests.settings_support import reset_settings_caches

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import (  # noqa: E402
    _common,
    _qa_catalog,
    _qa_reuse,
    _qa_reuse_run,
    longmemeval_bench,
    merge_shards,
    qa_bench,
)

pytestmark = pytest.mark.timeout(300)

QUESTIONS = 7
GOLD = ("--max-chars", "8000")
ENCODER = {"name": "test-encoder", "onnx_sha256": "ab" * 32}


@pytest.fixture(autouse=True)
def qa_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    saved = dict(os.environ)
    for name in [n for n in os.environ if n.startswith(("MEMTRUNK_QA_", "MEMORY_"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    monkeypatch.setattr(_common, "pinned_encoder", lambda provider: dict(ENCODER))
    yield
    os.environ.clear()
    os.environ.update(saved)
    reset_process_state()


@pytest.fixture
def builds(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The case ids that the ingest stage builds. A loaded case never appears here."""
    seen: list[str] = []
    real = _common.ingest

    async def spy(client: Any, case: Any, **options: Any) -> Any:
        seen.append(case.user_id.split("~")[0])
        return await real(client, case, **options)

    monkeypatch.setattr(_common, "ingest", spy)
    return seen


async def qa(*argv: str) -> int:
    reset_settings_caches()
    knob_store.reset_for_testing()
    gateway_policy.reset_for_testing()
    summarizer.reset_summarizer_for_testing()
    reset_memory_engine_for_testing()
    return await qa_bench.amain(["--benchmark", "longmemeval", "--smoke", *argv])


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def rewrite(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")


def edit_manifest(run: Path, change: Any) -> None:
    manifest = read(run / "manifest.json")
    change(manifest)
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


async def finished(path: Path, *extra: str) -> Path:
    """A finished smoke run. Its own run reads no stores."""
    assert await qa("--out", str(path), "--stores-dir", str(path.parent / "void"), *extra) == 0
    assert (path / "DONE").is_file()
    return path


def hold(source: Path, count: int) -> list[str]:
    """Cut the ingest rows of a source to its first *count* cases. Return those case ids."""
    rows = lines(source / "ingest.jsonl")
    rewrite(source / "ingest.jsonl", rows[:count])
    return [row["id"] for row in rows[:count]]


async def request(out: Path, stores: Path, *extra: str) -> int:
    return await qa("--stages", "ingest", "--out", str(out), "--stores-dir", str(stores), *extra)


def block_of(out: Path) -> dict[str, Any]:
    return read(out / "manifest.json")[_qa_reuse_run.KEY]


def loaded(out: Path) -> dict[str, dict[str, Any]]:
    if not (path := out / "ingest.jsonl").is_file():
        return {}
    return {row["id"]: row for row in lines(path) if "reusedFrom" in row}


@pytest.fixture
async def source(tmp_path: Path) -> Path:
    """A finished raw run in a stores directory."""
    return await finished(tmp_path / "stores" / "full")


async def test_auto_loads_the_finished_cases_and_builds_only_the_others(
    source: Path, tmp_path: Path, builds: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    all_cases = [row["id"] for row in lines(source / "ingest.jsonl")]
    held = hold(source, 3)
    builds.clear()
    capsys.readouterr()
    out = tmp_path / "out"

    assert await request(out, source.parent) == 0

    assert sorted(builds) == sorted(set(all_cases) - set(held))
    assert sorted(loaded(out)) == sorted(held)
    block = block_of(out)
    assert block["mode"] == "auto"
    assert block["requested"] == QUESTIONS
    assert [item["case"] for item in block["reused"]] == sorted(held)
    assert block["built"] == sorted(set(all_cases) - set(held))
    assert block["rejected"] == []
    assert block["storesDir"] == "stores"
    assert {item["source"] for item in block["reused"]} == {"full"}
    assert block["summarizerCallsCarried"] == 0
    assert str(tmp_path) not in json.dumps(block)
    entries = {e.case_id: e for e in _qa_catalog.scan(source.parent).entries}
    for item in block["reused"]:
        entry = entries[item["case"]]
        assert item["storeUser"] == entry.store_user
        assert item["sourceManifestSha256"] == entry.manifest_sha256
        assert item["sourceMemoryVersion"] == entry.memory_version
        assert item["digest"] == _qa_reuse.case_digest(entry.db_path, entry.store_user).sha256
        assert loaded(out)[item["case"]]["corpusSha256"] == item["digest"]
    err = capsys.readouterr().err
    assert f"Reuse: 3 of {QUESTIONS} cases load from finished stores (directory `stores`)." in err
    assert "  full: 3 cases" in err
    assert "Reuse is the default. Pass --reuse never to build these cases again." in err
    assert "Build: 4 cases remain to build." in err
    assert "Saving: about 0 summarizer calls, USD 0.00," in err
    assert "FRESH BUILD" not in err


async def test_never_builds_every_case_and_says_what_it_repays(
    source: Path, tmp_path: Path, builds: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    held = hold(source, 3)
    builds.clear()
    capsys.readouterr()
    out = tmp_path / "out"

    assert await request(out, source.parent, "--reuse", "never") == 0

    assert len(builds) == QUESTIONS
    assert loaded(out) == {}
    block = block_of(out)
    assert block["mode"] == "never"
    assert block["reused"] == []
    assert block["built"] == sorted(builds)
    assert block["available"]["summarizerCalls"] == 0
    assert held and block["saving"]["summarizerCalls"] == 0
    err = capsys.readouterr().err.splitlines()
    assert err[0] == err[5] == _qa_reuse_run.BANNER
    assert set(err[0]) == {"!"}
    assert err[1] == f"FRESH BUILD REQUESTED: --reuse never builds all {QUESTIONS} cases again."
    assert err[2] == f"Finished stores already hold {len(held)} of these cases."
    assert err[3].startswith("This build pays for them a second time: 0 summarizer calls")
    assert err[4] == "Remove --reuse never to load them instead."


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda m: m["memory"].update(consolidation="on"), "mode differs: request 'raw', source"),
        (
            lambda m: m["memory"]["embedding_model"].update(onnx_sha256="cd" * 32),
            "embedder.onnx_sha256 differs",
        ),
        (
            lambda m: m["settings"].update(captions=True),
            "settings.captions differs: request False, source True",
        ),
        (
            lambda m: m["versions"].update({"memtrunk-memory": "9.9.9"}),
            "memtrunk-memory 9.9.9 in the source manifest has no write-path epoch",
        ),
    ],
    ids=["mode", "embedder", "switch", "version"],
)
async def test_an_incompatible_source_is_named_and_the_run_builds_fresh(
    source: Path,
    tmp_path: Path,
    builds: list[str],
    capsys: pytest.CaptureFixture[str],
    change: Any,
    reason: str,
) -> None:
    edit_manifest(source, change)
    builds.clear()
    capsys.readouterr()
    out = tmp_path / "out"

    assert await request(out, source.parent) == 0

    assert len(builds) == QUESTIONS
    assert loaded(out) == {}
    block = block_of(out)
    assert block["mode"] == "auto"
    assert block["reused"] == []
    [rejected] = block["rejected"]
    assert rejected["source"] == "full"
    assert rejected["cases"] == QUESTIONS
    assert any(reason in text for text in rejected["reasons"])
    err = capsys.readouterr().err
    assert f"Found store full: {QUESTIONS} cases requested, not reused: " in err
    assert reason in err
    assert "Reuse:" not in err


def record_digests(source: Path) -> None:
    """Record the digest of each case in the ingest rows, as a store that was loaded has it."""
    entries = {e.case_id: e for e in _qa_catalog.scan(source.parent).entries}
    rows = lines(source / "ingest.jsonl")
    for row in rows:
        entry = entries[row["id"]]
        row["corpusSha256"] = _qa_reuse.case_digest(entry.db_path, entry.store_user).sha256
    rewrite(source / "ingest.jsonl", rows)


def tamper(source: Path) -> None:
    with contextlib.closing(sqlite3.connect(source / "store" / "benchmark.db")) as conn:
        conn.execute("UPDATE session_memory SET content = content || '!'")
        conn.commit()


async def test_a_tampered_source_with_no_other_source_stops_the_run_before_any_build(
    source: Path, tmp_path: Path, builds: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    record_digests(source)
    tamper(source)
    first = sorted(row["id"] for row in lines(source / "ingest.jsonl"))[0]
    builds.clear()
    capsys.readouterr()
    out = tmp_path / "out"

    assert await request(out, source.parent) == 1

    err = capsys.readouterr().err
    assert f"error: case {first} cannot load from any finished store:" in err
    assert "  full: " in err
    assert "do not match the digest" in err
    assert "Run again with --reuse never to build this case fresh, which costs money" in err
    assert builds == []
    assert loaded(out) == {}


async def test_a_tampered_source_falls_through_to_the_next_compatible_source(
    source: Path, tmp_path: Path, builds: list[str]
) -> None:
    stores = source.parent
    spare = Path(shutil.copytree(source, stores / "spare"))
    record_digests(source)
    record_digests(spare)
    tamper(source)
    builds.clear()
    out = tmp_path / "out"

    assert await request(out, stores) == 0

    assert builds == []
    assert len(loaded(out)) == QUESTIONS
    block = block_of(out)
    assert {item["source"] for item in block["reused"]} == {"spare"}
    assert block["built"] == []
    [rejected] = block["rejected"]
    assert rejected["source"] == "full"
    assert rejected["cases"] == QUESTIONS
    assert any("do not match the digest" in reason for reason in rejected["reasons"])


async def test_from_run_skips_reuse(source: Path, tmp_path: Path, builds: list[str]) -> None:
    builds.clear()
    out = tmp_path / "arm"

    assert (
        await qa("--from-run", str(source), "--out", str(out), "--stores-dir", str(source.parent))
        == 0
    )

    assert builds == []
    block = block_of(out)
    assert block["mode"] == "skipped"
    assert block["reason"] == "--from-run copies a finished run"
    assert block["reused"] == [] and block["built"] == []


async def test_a_resume_keeps_the_first_decision_and_finishes_the_load(
    source: Path, tmp_path: Path, builds: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    held = hold(source, 3)
    builds.clear()
    out = tmp_path / "out"
    real = _qa_reuse.import_case
    done: list[str] = []

    def crash(entry: _qa_catalog.Entry, dest: Path, **options: Any) -> Any:
        if len(done) == 2:
            raise RuntimeError("the machine stopped")
        done.append(entry.case_id)
        return real(entry, dest, **options)

    monkeypatch.setattr(_qa_reuse, "import_case", crash)
    with pytest.raises(RuntimeError, match="the machine stopped"):
        await request(out, source.parent)
    monkeypatch.setattr(_qa_reuse, "import_case", real)
    assert sorted(loaded(out)) == sorted(done)
    assert [item["case"] for item in block_of(out)["reused"]] == sorted(held)
    assert builds == []

    assert await request(out, source.parent, "--resume", "--reuse", "never") == 0

    assert sorted(loaded(out)) == sorted(held)
    assert sorted(builds) == sorted(
        row["id"] for row in lines(out / "ingest.jsonl") if "reusedFrom" not in row
    )
    block = block_of(out)
    assert block["mode"] == "auto"
    assert [item["case"] for item in block["reused"]] == sorted(held)
    assert len(block["built"]) == QUESTIONS - 3
    assert len({row["id"] for row in lines(out / "ingest.jsonl")}) == QUESTIONS


async def test_a_resume_stops_when_the_store_of_a_chosen_case_is_gone(
    source: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    hold(source, 3)
    out = tmp_path / "out"
    real = _qa_reuse.import_case

    def crash(entry: _qa_catalog.Entry, dest: Path, **options: Any) -> Any:
        raise RuntimeError("the machine stopped")

    monkeypatch.setattr(_qa_reuse, "import_case", crash)
    with pytest.raises(RuntimeError):
        await request(out, source.parent)
    monkeypatch.setattr(_qa_reuse, "import_case", real)
    capsys.readouterr()

    assert await request(out, tmp_path / "elsewhere", "--resume") == 1

    err = capsys.readouterr().err
    assert "no finished store holds a usable copy of it now" in err
    assert "--reuse never, which costs money" in err


async def test_estimate_reports_the_coverage_and_loads_nothing(
    source: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hold(source, 3)
    before = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    capsys.readouterr()

    assert await qa("--estimate", "--stores-dir", str(source.parent)) == 0

    out = capsys.readouterr().out
    assert f"Reuse: 3 of {QUESTIONS} cases load from finished stores (directory `stores`)." in out
    assert "Build: 4 cases remain to build." in out
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == before

    assert await qa("--estimate", "--json", "--stores-dir", str(source.parent)) == 0
    reuse = json.loads(capsys.readouterr().out)[_qa_reuse_run.KEY]
    assert reuse["mode"] == "auto" and len(reuse["reused"]) == 3 and reuse["built"] == []


async def test_the_estimate_counts_the_ingest_of_the_remaining_cases_only(
    source: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hold(source, 3)
    capsys.readouterr()

    assert await qa("--estimate", "--json", "--stores-dir", str(source.parent)) == 0
    with_reuse = json.loads(capsys.readouterr().out)
    assert (
        await qa("--estimate", "--json", "--reuse", "never", "--stores-dir", str(source.parent))
        == 0
    )
    without = json.loads(capsys.readouterr().out)

    assert (
        with_reuse["stages"]["ingest"]["memory_calls"] < without["stages"]["ingest"]["memory_calls"]
    )
    assert with_reuse["stages"]["read"] == without["stages"]["read"]


async def test_an_absent_stores_directory_is_silent(
    tmp_path: Path, builds: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"

    assert await request(out, tmp_path / "missing") == 0

    err = capsys.readouterr().err
    assert "Reuse" not in err and "Found store" not in err and "FRESH" not in err
    assert _qa_reuse_run.KEY not in read(out / "manifest.json")
    assert len(builds) == QUESTIONS


async def test_two_shards_load_from_two_sources_and_the_merge_joins_the_blocks(
    tmp_path: Path, builds: list[str]
) -> None:
    stores = tmp_path / "stores" / "set"
    for index in (1, 2):
        source = await finished(stores / f"s{index}", "--shard", f"{index}/2")
        assert source.is_dir()
    builds.clear()
    shards = []
    for index in (1, 2):
        out = tmp_path / "runs" / f"shard{index}"
        assert (
            await qa("--shard", f"{index}/2", "--out", str(out), "--stores-dir", str(stores.parent))
            == 0
        )
        shards.append(out)
    assert builds == []
    first, second = (block_of(shard) for shard in shards)
    assert {item["source"] for item in first["reused"]} == {"set/s1"}
    assert {item["source"] for item in second["reused"]} == {"set/s2"}

    joined = tmp_path / "joined"
    merge_shards.merge(shards, joined, dataset=None, smoke=True)

    block = block_of(joined)
    assert block["mode"] == "auto"
    assert block["shards"] == 2
    assert block["requested"] == QUESTIONS == first["requested"] + second["requested"]
    assert block["reused"] == sorted(first["reused"] + second["reused"], key=lambda r: r["case"])
    assert block["built"] == [] and block["rejected"] == []
    assert block["summarizerCallsCarried"] == 0
    assert read(joined / "manifest.json")["write_path"]["summarizerCallsCarried"] == 0
    assert sorted(row["id"] for row in lines(joined / "ingest.jsonl")) == sorted(
        item["case"] for item in block["reused"]
    )
    assert len(lines(joined / "judge.jsonl")) == QUESTIONS

    never = tmp_path / "runs" / "shard2-never"
    assert (
        await qa(
            "--shard",
            "2/2",
            "--reuse",
            "never",
            "--out",
            str(never),
            "--stores-dir",
            str(stores.parent),
        )
        == 0
    )
    mixed = tmp_path / "mixed"
    merge_shards.merge([shards[0], never], mixed, dataset=None, smoke=True)
    assert block_of(mixed)["mode"] == "mixed"
    assert len(block_of(mixed)["built"]) == len(second["reused"])

    for shard in shards:
        edit_manifest(
            shard,
            lambda m: (m.pop(_qa_reuse_run.KEY), m["write_path"].pop("summarizerCallsCarried")),
        )
    bare = tmp_path / "bare"
    merge_shards.merge(shards, bare, dataset=None, smoke=True)
    assert _qa_reuse_run.KEY not in read(bare / "manifest.json")
    assert "summarizerCallsCarried" not in read(bare / "manifest.json")["write_path"]


async def test_a_consolidated_run_carries_the_summarizer_rows_and_reports_them_apart(
    tmp_path: Path, builds: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    source = await finished(tmp_path / "stores" / "llm", "--consolidate")
    everyone = {row["id"] for row in lines(source / "ingest.jsonl")}
    held = hold(source, 3)
    rows = lines(source / "ingest.jsonl")
    calls = [
        {"id": f"{row['store_user']}:{n}", "case": row["id"], "model": "stub"}
        for row in rows
        for n in range(2)
    ]
    for row in rows:
        row["summarizer_calls"] = 2
        row["ingestWallS"] = 3600.0
    rewrite(source / "ingest.jsonl", rows)
    rewrite(source / "summarizer_calls.jsonl", calls)
    builds.clear()
    capsys.readouterr()
    out = tmp_path / "out"

    assert (
        await request(out, source.parent, "--consolidate", "--price-in", "1", "--price-out", "5")
        == 0
    )

    assert sorted(loaded(out)) == sorted(held)
    carried = [c for c in lines(out / "summarizer_calls.jsonl") if c["case"] in held]
    assert len(carried) == 6 == block_of(out)["summarizerCallsCarried"]
    block = block_of(out)
    assert block["saving"]["summarizerCalls"] == 6
    assert block["saving"]["ingestSeconds"] == 3 * 3600.0
    assert block["saving"]["usd"] is not None
    assert [item["summarizerCalls"] for item in block["reused"]] == [2, 2, 2]
    err = capsys.readouterr().err
    assert "Saving: about 6 summarizer calls, USD " in err
    assert "3.0 ingest hours." in err
    assert sorted(builds) == sorted(everyone - set(held))


def block(**changes: Any) -> dict[str, Any]:
    return {
        "mode": "auto",
        "reason": None,
        "storesDir": "stores",
        "requested": 4,
        "reused": [{"case": "b"}, {"case": "d"}],
        "built": ["a", "c"],
        "rejected": [{"source": "old", "reasons": ["mode differs"], "cases": 2}],
        "summarizerCallsCarried": 5,
        "saving": {"summarizerCalls": 5, "usd": [1.0, 2.0], "ingestSeconds": 10.5},
    } | changes


def test_merged_blocks_join_the_lists_and_add_up_the_counts() -> None:
    other = block(
        requested=2,
        reused=[{"case": "e"}, {"case": "a"}],
        built=[],
        rejected=[{"source": "old", "reasons": ["mode differs", "x"], "cases": 1}],
        summarizerCallsCarried=3,
        saving={"summarizerCalls": 3, "usd": None, "ingestSeconds": 1.5},
    )
    joined = _qa_reuse_run.merged([block(), other])
    assert joined["mode"] == "auto"
    assert joined["requested"] == 6
    assert [r["case"] for r in joined["reused"]] == ["a", "b", "d", "e"]
    assert joined["built"] == ["a", "c"]
    assert joined["rejected"] == [{"source": "old", "reasons": ["mode differs", "x"], "cases": 3}]
    assert joined["summarizerCallsCarried"] == 8
    assert joined["saving"] == {"summarizerCalls": 8, "usd": None, "ingestSeconds": 12.0}
    assert joined["shards"] == 2 and joined["storesDir"] == "stores"
    assert "available" not in joined


def test_merged_blocks_of_two_modes_are_mixed_and_keep_what_never_could_have_saved() -> None:
    saved = {"summarizerCalls": 4, "usd": [1.0, 1.5], "ingestSeconds": 2.0}
    never = block(
        mode="never",
        reused=[],
        available=saved,
        saving={"summarizerCalls": 0, "usd": [0.0, 0.0], "ingestSeconds": 0.0},
    )
    joined = _qa_reuse_run.merged([block(), never])
    assert joined["mode"] == "mixed"
    assert joined["available"] == saved


async def test_the_paid_confirmation_counts_the_ingest_of_the_cases_to_build_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    builds: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    for name, value in {
        "MEMTRUNK_QA_BASE_URL": "http://127.0.0.1:9/v1",
        "MEMTRUNK_QA_API_KEY": "sk-test-FAKE-0123456789abcdef",
        "MEMTRUNK_QA_READER_MODEL": "reader",
        "MEMTRUNK_QA_JUDGE_MODEL": "judge",
    }.items():
        monkeypatch.setenv(name, value)
    data = tmp_path / "longmemeval.json"
    data.write_text(json.dumps(longmemeval_bench.smoke_entries()), encoding="utf-8")

    async def real(out: Path, stores: Path, *extra: str) -> int:
        reset_settings_caches()
        reset_memory_engine_for_testing()
        argv = ["--benchmark", "longmemeval", "--dataset", str(data), "--stages", "ingest"]
        return await qa_bench.amain([*argv, "--out", str(out), "--stores-dir", str(stores), *extra])

    source = tmp_path / "stores" / "full"
    assert await real(source, tmp_path / "void", "--yes") == 0
    (source / "DONE").write_text("done\n", encoding="utf-8")
    hold(source, 3)
    builds.clear()
    capsys.readouterr()

    assert await real(tmp_path / "out", source.parent) == 1

    err = capsys.readouterr().err
    assert f"Reuse: 3 of {QUESTIONS} cases load from finished stores (directory `stores`)." in err
    assert await real(tmp_path / "out", source.parent, "--reuse", "never") == 1
    never = capsys.readouterr().err

    def memory_calls(text: str) -> int:
        row = next(line for line in text.splitlines() if line.startswith("ingest  "))
        return int(row.split()[3].replace(",", ""))

    assert 0 < memory_calls(err) < memory_calls(never)
    assert builds == [] and not (tmp_path / "out").exists()


async def test_a_run_that_records_gold_maps_loads_them_and_refuses_a_source_without_one(
    tmp_path: Path, builds: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    plain = await finished(tmp_path / "plain" / "full")
    recorded = await finished(tmp_path / "recorded" / "full", "--max-chars", "8000")
    assert not (plain / "gold.jsonl").exists() and (recorded / "gold.jsonl").is_file()
    builds.clear()
    capsys.readouterr()

    assert await request(tmp_path / "refused", plain.parent, "--max-chars", "8000") == 1

    err = capsys.readouterr().err
    assert "the source holds no gold map, and this run records one" in err
    assert "Run again with --reuse never to build this case fresh, which costs money" in err
    assert builds == []

    out = tmp_path / "out"
    assert await request(out, recorded.parent, "--max-chars", "8000") == 0

    assert builds == []
    new, old = lines(out / "gold.jsonl"), lines(recorded / "gold.jsonl")
    users = {row["id"]: row["store_user"] for row in lines(out / "ingest.jsonl")}
    assert sorted(row["id"] for row in new) == sorted(users.values())
    assert sorted(len(row["refs"]) for row in new) == sorted(len(row["refs"]) for row in old)


async def finish(twin: Path, *extra: str) -> int:
    """Run the stages after the ingest on a twin that --from-run made."""
    argv = ("--out", str(twin), *extra, "--resume", "--stages", "recall,read,judge,report")
    return await qa(*argv)


def twin_problems(record: Any, twin: Path) -> tuple[list[str], dict[str, Any]]:
    """What the verifier says about a twin run directory, and the metrics that it would read."""
    manifest = read(twin / "manifest.json")
    metrics = record.metrics_of(manifest)
    problems: list[str] = []
    record.verify.check_reuse(twin, metrics, problems)
    record.verify.check_twin(twin, metrics, problems)
    return problems, metrics


async def test_a_twin_of_a_reusing_build_is_not_refused_for_the_rows_it_copied(
    tmp_path: Path,
) -> None:
    record = pytest.importorskip("tests.test_benchmark_reuse_record")
    stores = tmp_path / "stores"
    await finished(stores / "full", *GOLD)
    build = tmp_path / "build"
    assert await qa("--out", str(build), "--stores-dir", str(stores), *GOLD) == 0
    assert len(loaded(build)) == QUESTIONS

    twin = tmp_path / "twin"
    assert (
        await qa("--from-run", str(build), "--out", str(twin), "--stores-dir", str(stores), *GOLD)
        == 0
    )
    assert await finish(twin, "--stores-dir", str(stores), *GOLD) == 0

    assert len(loaded(twin)) == QUESTIONS
    assert block_of(twin)["mode"] == "skipped" and block_of(twin)["reused"] == []
    problems, metrics = twin_problems(record, twin)
    assert problems == []
    origin = metrics["reproducibility"]["sourceRunId"]
    assert origin["value"] == "build"
    assert record.history.corpus_label(origin) == "`build`"
    assert "reuse" not in (origin["nullReason"] or "")
    assert not (twin / "summarizer_calls.jsonl").exists()
    assert record.build.split_carried([], read(twin / "manifest.json")) == ([], 0)
    assert "carriedSummarizerCalls" not in record.build.cost_section(
        {}, [], {}, write_path_problem=None
    )


async def test_joined_twins_of_reusing_shards_keep_the_twin_text_and_pass_the_checks(
    tmp_path: Path,
) -> None:
    record = pytest.importorskip("tests.test_benchmark_reuse_record")
    stores = tmp_path / "stores" / "set"
    for index in (1, 2):
        await finished(stores / f"s{index}", "--shard", f"{index}/2", *GOLD)
    builds_, twins = [], []
    for index in (1, 2):
        build = tmp_path / "builds" / f"shard{index}"
        args = ["--shard", f"{index}/2", "--stores-dir", str(stores.parent), *GOLD]
        assert await qa("--out", str(build), *args) == 0
        twin = tmp_path / "twins" / f"twin{index}"
        assert await qa("--from-run", str(build), "--out", str(twin), *args) == 0
        assert await finish(twin, *args) == 0
        builds_.append(build)
        twins.append(twin)
    joined = tmp_path / "joined"
    merge_shards.merge(twins, joined, dataset=None, smoke=True)

    assert len(loaded(joined)) == QUESTIONS
    block = block_of(joined)
    assert block["mode"] == "skipped" and block["reused"] == []
    problems, metrics = twin_problems(record, joined)
    assert problems == []
    origin = metrics["reproducibility"]["sourceRunId"]
    assert origin["value"] is None and "from_run_shards" in origin["nullReason"]
    assert record.history.corpus_label(origin) == "source shards"
    assert "reuse" not in origin["nullReason"]
    assert [problems_of(record, twin) for twin in twins] == [[], []]
    assert builds_


def problems_of(record: Any, twin: Path) -> list[str]:
    return twin_problems(record, twin)[0]


async def launcher(out: Path, stores: Path, stage: str, *extra: str) -> int:
    """The call shape of run_qa.sh: one stage for each call, and --resume on every call."""
    return await qa(
        "--stages", stage, "--out", str(out), "--stores-dir", str(stores), "--resume", *extra
    )


async def test_a_launcher_run_prints_the_guard_once_at_the_stage_that_decides(
    source: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    held = hold(source, 3)
    capsys.readouterr()
    out = tmp_path / "out"

    assert await launcher(out, source.parent, "ingest") == 0
    first = capsys.readouterr().err

    assert f"Reuse: 3 of {QUESTIONS} cases load from finished stores (directory `stores`)." in first
    assert "Build: 4 cases remain to build." in first
    assert "FRESH BUILD" not in first and "first decision" not in first
    assert sorted(loaded(out)) == sorted(held)

    assert await launcher(out, source.parent, "recall") == 0
    assert "Reuse" not in capsys.readouterr().err

    assert await launcher(out, source.parent, "ingest") == 0
    again = capsys.readouterr().err
    assert (
        "Reuse: the first decision of this run directory stays: "
        "3 cases loaded from finished stores, 4 built."
    ) in again
    assert "Reuse is the default" not in again and "Build:" not in again


async def test_a_launcher_run_with_reuse_never_prints_the_loud_banner_at_the_first_stage(
    source: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hold(source, 3)
    capsys.readouterr()
    out = tmp_path / "out"

    assert await launcher(out, source.parent, "ingest", "--reuse", "never") == 0
    first = capsys.readouterr().err

    assert _qa_reuse_run.BANNER in first
    assert f"FRESH BUILD REQUESTED: --reuse never builds all {QUESTIONS} cases again." in first
    assert "Finished stores already hold 3 of these cases." in first
    assert loaded(out) == {}

    assert await launcher(out, source.parent, "recall", "--reuse", "never") == 0
    assert "FRESH BUILD" not in capsys.readouterr().err
    assert block_of(out)["mode"] == "never"


def hide_memory_distribution(monkeypatch: pytest.MonkeyPatch) -> None:
    """Act as a root-only install: the code of memtrunk_memory runs, its distribution is absent."""
    real = importlib.metadata.version

    def version(name: str) -> str:
        if name == "memtrunk-memory":
            raise importlib.metadata.PackageNotFoundError(name)
        return real(name)

    monkeypatch.setattr(importlib.metadata, "version", version)


async def test_a_root_only_install_reads_the_memory_version_from_the_code_and_reuses(
    source: Path, tmp_path: Path, builds: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    edit_manifest(
        source, lambda m: m["versions"].update({"memtrunk-memory": memtrunk_memory.__version__})
    )
    held = hold(source, 3)
    hide_memory_distribution(monkeypatch)
    builds.clear()
    out = tmp_path / "out"

    assert await request(out, source.parent) == 0

    manifest = read(out / "manifest.json")
    assert manifest["versions"]["memtrunk-memory"] == memtrunk_memory.__version__
    facts = _qa_catalog.facts_of(manifest)
    assert facts.memory_version == memtrunk_memory.__version__
    assert facts.epoch is not None
    assert sorted(loaded(out)) == sorted(held)
    assert block_of(out)["rejected"] == []
    assert len(builds) == QUESTIONS - len(held)


def test_the_installed_distribution_version_comes_first(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "1.2.3")

    assert _common.distribution_version("memtrunk-memory") == "1.2.3"


def test_only_the_memory_distribution_has_a_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def absent(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", absent)

    assert _common.distribution_version("memtrunk-memory") == memtrunk_memory.__version__
    assert _common.distribution_version("memtrunk-embedder") is None


Real = Callable[..., Awaitable[int]]
REFUSED_EXIT = _qa_reuse_run.REFUSED_EXIT


@pytest.fixture
def real(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Real:
    """Start the runner on a dataset file with a stub endpoint: a run that is not a smoke run."""
    for name, value in {
        "MEMTRUNK_QA_BASE_URL": "http://127.0.0.1:9/v1",
        "MEMTRUNK_QA_API_KEY": "sk-test-FAKE-0123456789abcdef",
        "MEMTRUNK_QA_READER_MODEL": "reader",
        "MEMTRUNK_QA_JUDGE_MODEL": "judge",
    }.items():
        monkeypatch.setenv(name, value)
    data = tmp_path / "longmemeval.json"
    data.write_text(json.dumps(longmemeval_bench.smoke_entries()), encoding="utf-8")

    async def run(out: Path, stores: Path, *extra: str) -> int:
        reset_settings_caches()
        reset_memory_engine_for_testing()
        argv = ["--benchmark", "longmemeval", "--dataset", str(data), "--stages", "ingest"]
        return await qa_bench.amain([*argv, "--out", str(out), "--stores-dir", str(stores), *extra])

    return run


def set_times(source: Path, seconds: float | None) -> None:
    """Record the ingest time and the summarizer calls in each row. None removes the time."""
    rows = []
    for row in lines(source / "ingest.jsonl"):
        row = {**row, "summarizer_calls": 12}
        if seconds is None:
            row.pop("ingestWallS", None)
        else:
            row["ingestWallS"] = seconds
        rows.append(row)
    rewrite(source / "ingest.jsonl", rows)


def tree(root: Path) -> dict[str, tuple[int, int]]:
    return {
        p.relative_to(root).as_posix(): (p.stat().st_mtime_ns, p.stat().st_size)
        for p in sorted(root.rglob("*"))
    }


@pytest.fixture
async def real_source(real: Real, tmp_path: Path) -> Path:
    """A finished raw store of the dataset file. Each row records 1200 seconds and 12 calls."""
    source = tmp_path / "stores" / "full"
    assert await real(source, tmp_path / "void", "--yes") == 0
    (source / "DONE").write_text("done\n", encoding="utf-8")
    set_times(source, 1200.0)
    return source


@pytest.fixture
def near_store(real_source: Path) -> Path:
    """The same store, changed so that it cannot supply a raw request: it says consolidated."""
    edit_manifest(real_source, lambda m: m["memory"].update(consolidation="on"))
    return real_source


@pytest.fixture
def mixed(near_store: Path) -> list[str]:
    """A second store of the dataset that matches a raw request and holds three cases."""
    twin = near_store.parent / "twin"
    shutil.copytree(near_store, twin)
    edit_manifest(twin, lambda m: m["memory"].update(consolidation="off"))
    return hold(twin, 3)


async def test_a_near_match_refuses_before_any_build_and_writes_nothing(
    real: Real,
    near_store: Path,
    tmp_path: Path,
    builds: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "out"
    before = tree(tmp_path)
    builds.clear()
    capsys.readouterr()

    assert await real(out, near_store.parent, "--yes") == REFUSED_EXIT == 20

    err = capsys.readouterr().err
    assert err.splitlines()[0] == err.splitlines()[-1] == _qa_reuse_run.BANNER
    assert "Store full holds 7 cases of these. Write mode: consolidated in the store" in err
    assert ", raw in the request." in err
    assert "A fresh build would repeat 7 cases that these stores already hold: " in err
    assert "The stores would repay about 84 summarizer calls, USD 0.00, 2.3 ingest hours." in err
    assert (
        "  --reuse never: build every case fresh on purpose. This pays for these cases again."
        in err
    )
    assert "--reuse partial" not in err and "error:" not in err
    assert builds == [] and not out.exists() and tree(tmp_path) == before

    assert await real(out, near_store.parent) == REFUSED_EXIT
    assert not out.exists()


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (
            lambda m: m["memory"].update(consolidation="on"),
            "Write mode: consolidated in the store, raw in the request.",
        ),
        (
            lambda m: m["memory"]["embedding_model"].update(onnx_sha256="cd" * 32),
            "Embedder model file: cdcdcdcdcdcd... in the store, abababababab... in the request.",
        ),
        (
            lambda m: m["settings"].update(captions=True),
            "Image captions: on in the store, off in the request.",
        ),
        (
            lambda m: m["versions"].update({"memtrunk-memory": "9.9.9"}),
            "memtrunk-memory 9.9.9 in the source manifest has no write-path epoch.",
        ),
    ],
    ids=["mode", "embedder", "switch", "version"],
)
async def test_a_non_smoke_twin_of_an_incompatible_source_refuses_and_names_the_reason(
    real: Real,
    real_source: Path,
    tmp_path: Path,
    builds: list[str],
    capsys: pytest.CaptureFixture[str],
    change: Any,
    reason: str,
) -> None:
    edit_manifest(real_source, change)
    builds.clear()
    capsys.readouterr()
    out = tmp_path / "out"

    assert await real(out, real_source.parent, "--yes") == REFUSED_EXIT

    assert reason in capsys.readouterr().err
    assert builds == [] and not out.exists()


async def test_no_finished_store_of_the_dataset_builds_with_one_extra_line(
    real: Real,
    tmp_path: Path,
    builds: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "out"
    capsys.readouterr()

    assert await real(out, tmp_path / "missing", "--yes") == 0

    err = capsys.readouterr().err
    assert err.count(_qa_reuse_run.FRESH_NOTE) == 1
    assert _qa_reuse_run.FRESH_NOTE == (
        "No finished store of this dataset exists: building every case fresh."
    )
    assert len(builds) == QUESTIONS
    assert _qa_reuse_run.KEY not in read(out / "manifest.json")


async def test_a_store_of_another_dataset_is_named_and_the_run_builds_with_the_extra_line(
    real: Real,
    source: Path,
    tmp_path: Path,
    builds: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    builds.clear()
    capsys.readouterr()

    assert await real(tmp_path / "out", source.parent, "--yes") == 0

    err = capsys.readouterr().err
    assert f"Found store full: {QUESTIONS} cases requested, not reused: " in err
    assert err.count(_qa_reuse_run.FRESH_NOTE) == 1
    assert len(builds) == QUESTIONS


async def test_the_extra_line_is_for_auto_and_a_store_of_the_dataset_removes_it(
    real: Real,
    real_source: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    capsys.readouterr()

    assert await real(tmp_path / "auto", real_source.parent, "--yes") == 0
    auto = capsys.readouterr().err
    assert f"Reuse: {QUESTIONS} of {QUESTIONS} cases load from finished stores" in auto
    assert _qa_reuse_run.FRESH_NOTE not in auto

    for index, mode in enumerate(("never", "partial")):
        out = tmp_path / mode
        assert await real(out, tmp_path / "missing", "--yes", "--reuse", mode) == 0
        assert _qa_reuse_run.FRESH_NOTE not in capsys.readouterr().err, index


async def test_never_builds_every_case_although_a_near_store_exists(
    real: Real,
    near_store: Path,
    tmp_path: Path,
    builds: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    builds.clear()
    capsys.readouterr()
    out = tmp_path / "out"

    assert await real(out, near_store.parent, "--yes", "--reuse", "never") == 0

    assert len(builds) == QUESTIONS and loaded(out) == {}
    err = capsys.readouterr().err
    assert "REFUSED" not in err
    assert err.splitlines().count(_qa_reuse_run.BANNER) == 2
    assert f"FRESH BUILD REQUESTED: --reuse never builds all {QUESTIONS} cases again." in err
    assert (
        f"Finished stores of this dataset hold {QUESTIONS} cases of these that they cannot supply."
        in err
    )
    assert (
        "This build pays for them a second time: 84 summarizer calls, USD 0.00, 2.3 ingest hours."
        in err
    )
    assert "Change the request to match a store to load them instead." in err
    assert "Finished stores already hold" not in err
    block = block_of(out)
    assert block["mode"] == "never" and [r["source"] for r in block["rejected"]] == ["full"]
    assert block["available"]["summarizerCalls"] == 0 and block["saving"]["summarizerCalls"] == 0


async def test_a_partial_match_refuses_and_names_the_cases_that_would_be_built(
    real: Real,
    near_store: Path,
    mixed: list[str],
    tmp_path: Path,
    builds: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    rest = {row["id"] for row in lines(near_store / "ingest.jsonl")} - set(mixed)
    builds.clear()
    capsys.readouterr()
    out = tmp_path / "out"

    assert await real(out, near_store.parent, "--yes") == REFUSED_EXIT

    err = capsys.readouterr().err
    assert f"3 of {QUESTIONS} cases load from finished stores." in err
    [line] = [text for text in err.splitlines() if text.startswith("4 cases would be built: ")]
    assert set(line.removeprefix("4 cases would be built: ").rstrip(".").split(", ")) == rest
    assert "  --reuse partial: load the 3 cases that match and build the other 4." in err
    assert builds == [] and loaded(out) == {} and not out.exists()


async def test_partial_loads_the_matching_cases_and_builds_the_rest(
    real: Real,
    near_store: Path,
    mixed: list[str],
    tmp_path: Path,
    builds: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    everything = {row["id"] for row in lines(near_store / "ingest.jsonl")}
    builds.clear()
    capsys.readouterr()
    out = tmp_path / "out"

    assert await real(out, near_store.parent, "--yes", "--reuse", "partial") == 0

    assert sorted(loaded(out)) == sorted(mixed)
    assert sorted(builds) == sorted(everything - set(mixed))
    block = block_of(out)
    assert block["mode"] == "partial"
    assert len(block["reused"]) == 3 and len(block["built"]) == 4
    err = capsys.readouterr().err
    assert f"Reuse: 3 of {QUESTIONS} cases load from finished stores" in err
    assert "Pass --reuse never to build these cases again." in err
    assert "Reuse is the default" not in err and "REFUSED" not in err


async def test_never_names_the_stores_that_a_partial_match_would_have_loaded(
    real: Real,
    near_store: Path,
    mixed: list[str],
    tmp_path: Path,
    builds: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    builds.clear()
    capsys.readouterr()

    assert await real(tmp_path / "out", near_store.parent, "--yes", "--reuse", "never") == 0

    err = capsys.readouterr().err
    assert f"FRESH BUILD REQUESTED: --reuse never builds all {QUESTIONS} cases again." in err
    assert "Finished stores already hold 3 of these cases." in err
    assert "Finished stores of this dataset hold 4 cases of these that they cannot supply." in err
    assert "This build pays for them a second time: 36 summarizer calls, USD 0.00, 1.0" in err
    assert "This build pays for them a second time: 48 summarizer calls, USD 0.00, 1.3" in err
    assert len(builds) == QUESTIONS
    assert block_of(tmp_path / "out")["available"]["summarizerCalls"] == 36


async def test_estimate_prints_the_refusal_as_a_notice_and_exits_zero(
    real: Real, near_store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    before = tree(tmp_path)
    capsys.readouterr()
    assert await real(out, near_store.parent) == REFUSED_EXIT
    refused = capsys.readouterr().err.splitlines()

    assert await real(out, near_store.parent, "--estimate") == 0
    printed = capsys.readouterr().out.splitlines()
    assert all(line in printed for line in refused)

    assert await real(out, near_store.parent, "--estimate", "--json") == 0
    reuse = json.loads(capsys.readouterr().out)[_qa_reuse_run.KEY]
    assert reuse["refusal"] == refused
    assert {"mode", "requested", "reused", "built", "rejected", "saving"} <= set(reuse)
    assert reuse["mode"] == "auto"
    assert tree(tmp_path) == before


async def test_estimate_of_a_run_that_does_not_refuse_has_no_refusal_key(
    real: Real, near_store: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()

    assert (
        await real(
            near_store.parent / "x", near_store.parent, "--estimate", "--json", "--reuse", "partial"
        )
        == 0
    )

    assert "refusal" not in json.loads(capsys.readouterr().out)[_qa_reuse_run.KEY]


async def test_a_run_that_decided_already_resumes_without_a_refusal(
    real: Real,
    near_store: Path,
    mixed: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "out"
    assert await real(out, near_store.parent, "--yes", "--reuse", "partial") == 0
    capsys.readouterr()

    assert await real(out, near_store.parent, "--yes", "--resume") == 0

    err = capsys.readouterr().err
    assert "REFUSED" not in err
    assert "Reuse: the first decision of this run directory stays" in err


async def test_a_run_with_ingest_rows_and_no_block_resumes_without_a_refusal(
    real: Real, near_store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    assert await real(out, tmp_path / "missing", "--yes") == 0
    assert _qa_reuse_run.KEY not in read(out / "manifest.json")
    capsys.readouterr()

    assert await real(out, near_store.parent, "--yes", "--resume") == 0

    assert "REFUSED" not in capsys.readouterr().err


@pytest.mark.parametrize(
    ("seconds", "limit", "code"),
    [
        (1.0, None, 0),
        (1.0, ("TINY_CASES", 7), REFUSED_EXIT),
        (1.0, ("TINY_USD", 0.0), REFUSED_EXIT),
        (1.0, ("TINY_HOURS", 0.0), REFUSED_EXIT),
        (None, None, REFUSED_EXIT),
    ],
    ids=["tiny", "cases-limit", "usd-limit", "hours-limit", "unknown-time"],
)
async def test_a_tiny_build_does_not_refuse_and_each_limit_makes_it_refuse(
    real: Real,
    near_store: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    builds: list[str],
    seconds: float | None,
    limit: tuple[str, float] | None,
    code: int,
) -> None:
    set_times(near_store, seconds)
    if limit:
        monkeypatch.setattr(_qa_reuse_run, *limit)
    builds.clear()
    out = tmp_path / "out"

    assert await real(out, near_store.parent, "--yes") == code

    assert (len(builds) == QUESTIONS) is (code == 0)
    assert out.exists() is (code == 0)


async def test_from_run_is_not_refused_for_a_near_store(
    real: Real, near_store: Path, tmp_path: Path, builds: list[str]
) -> None:
    arm = tmp_path / "arm"
    assert await real(arm, tmp_path / "void", "--yes") == 0
    (arm / "DONE").write_text("done\n", encoding="utf-8")
    builds.clear()
    out = tmp_path / "out"

    assert await real(out, near_store.parent, "--from-run", str(arm)) == 0

    assert builds == [] and block_of(out)["mode"] == "skipped"


async def test_a_run_without_an_ingest_stage_is_not_refused(
    real: Real, near_store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    assert await real(tmp_path / "out", near_store.parent, "--reuse-preflight") == REFUSED_EXIT
    capsys.readouterr()

    for stages in ("recall", "report"):
        out = tmp_path / stages
        assert await real(out, near_store.parent, "--stages", stages, "--reuse-preflight") == 0
        captured = capsys.readouterr()
        assert (captured.out, captured.err) == ("", "")
        assert not out.exists()


async def refused_cases(
    real: Real, near_store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], *extra: str
) -> list[str]:
    """The cases that a refusal lists as repeated. The run starts with the options in *extra*."""
    capsys.readouterr()
    assert await real(tmp_path / "out", near_store.parent, "--yes", *extra) == REFUSED_EXIT
    [line] = [
        text
        for text in capsys.readouterr().err.splitlines()
        if text.startswith("A fresh build would repeat ")
    ]
    return line.split(": ", 1)[1].rstrip(".").split(", ")


@pytest.mark.parametrize("option", [("--shard", "1/2"), ("--limit", "3")], ids=["shard", "limit"])
async def test_a_request_for_some_cases_refuses_only_on_those_cases(
    real: Real,
    near_store: Path,
    tmp_path: Path,
    builds: list[str],
    capsys: pytest.CaptureFixture[str],
    option: tuple[str, str],
) -> None:
    builds.clear()
    assert (
        await real(tmp_path / "never", near_store.parent, "--yes", "--reuse", "never", *option) == 0
    )
    asked = sorted(builds)
    assert 0 < len(asked) < QUESTIONS
    builds.clear()

    listed = await refused_cases(real, near_store, tmp_path, capsys, *option)

    assert sorted(listed) == asked
    assert builds == [] and not (tmp_path / "out").exists()


async def test_unreadable_stores_alone_are_named_in_the_fresh_note(
    real: Real,
    real_source: Path,
    tmp_path: Path,
    builds: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    (real_source / "ingest.jsonl").unlink()
    builds.clear()
    capsys.readouterr()

    assert await real(tmp_path / "out", real_source.parent, "--yes") == 0

    err = capsys.readouterr().err
    assert err.count(_qa_reuse_run.UNREADABLE_FRESH_NOTE) == 1
    assert _qa_reuse_run.FRESH_NOTE not in err
    assert err.count("Unreadable store full: ingest.jsonl is missing.") == 1
    assert len(builds) == QUESTIONS


async def test_reuse_preflight_refuses_like_a_start_and_writes_nothing(
    real: Real,
    near_store: Path,
    tmp_path: Path,
    builds: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "out"
    before = tree(tmp_path)
    builds.clear()
    capsys.readouterr()
    assert await real(out, near_store.parent) == REFUSED_EXIT
    started = capsys.readouterr()

    assert await real(out, near_store.parent, "--reuse-preflight") == REFUSED_EXIT

    checked = capsys.readouterr()
    assert checked.err == started.err != "" and checked.out == ""
    assert builds == [] and tree(tmp_path) == before


async def test_reuse_preflight_prints_nothing_and_exits_zero_when_the_run_may_build(
    real: Real,
    near_store: Path,
    tmp_path: Path,
    builds: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "out"
    before = tree(tmp_path)
    capsys.readouterr()

    for stores, extra in (
        (near_store.parent, ("--reuse", "never")),
        (near_store.parent, ("--reuse", "partial")),
        (tmp_path / "missing", ()),
    ):
        assert await real(out, stores, "--reuse-preflight", *extra) == 0
        captured = capsys.readouterr()
        assert (captured.out, captured.err) == ("", "")

    assert builds == [] and tree(tmp_path) == before


async def test_reuse_preflight_of_a_run_that_decided_passes(
    real: Real, near_store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    assert await real(out, near_store.parent, "--yes", "--reuse", "never") == 0
    capsys.readouterr()

    assert await real(out, near_store.parent, "--reuse-preflight") == 0

    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")


async def test_reuse_preflight_does_not_refuse_a_smoke_run(
    source: Path, tmp_path: Path, builds: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    edit_manifest(source, lambda m: m["memory"].update(consolidation="on"))
    out = tmp_path / "out"
    builds.clear()
    capsys.readouterr()

    assert await request(out, source.parent, "--reuse-preflight") == 0

    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")
    assert builds == [] and not out.exists()


@pytest.mark.parametrize("flag", ["--estimate", "--grid", "--preflight"])
async def test_reuse_preflight_does_not_combine_with_a_flag_that_stops_earlier(flag: str) -> None:
    with pytest.raises(SystemExit) as raised:
        await qa("--reuse-preflight", flag)

    assert raised.value.code == 2


def test_the_help_documents_partial_the_refusal_and_the_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COLUMNS", "10000")
    text = " ".join(qa_bench._parser().format_help().split())

    assert "partial: load the cases that match and build the rest, with no refusal" in text
    assert f"exit code {REFUSED_EXIT}" in text
    assert "--reuse-preflight" in text and "writes nothing and calls no model" in text
    assert "partial" in _qa_reuse_run.MODES


def test_merged_blocks_of_the_partial_mode_stay_partial() -> None:
    joined = _qa_reuse_run.merged([block(mode="partial"), block(mode="partial")])

    assert joined["mode"] == "partial"
    assert _qa_reuse_run.merged([block(mode="partial"), block()])["mode"] == "mixed"
