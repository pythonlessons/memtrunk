"""The QA runner loads finished cases from the stores directory: ``--reuse`` and ``--stores-dir``.

Every run here is an offline smoke run. A smoke run names its dataset by the hash of its question
list, so a source and a request match only when they ask the same questions. A test makes a source
with a full run and cuts its ingest rows to the cases that the source "holds". No test reaches an
endpoint or the network.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import json
import os
import shutil
import sqlite3
from collections.abc import Iterator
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
