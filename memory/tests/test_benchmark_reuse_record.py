"""How the benchmark scripts record and check a joined twin and the cases a run loaded.

A joined twin lists its source shards in ``from_run_shards``. A run that loaded cases from finished
stores holds the block ``reuse`` in its manifest. The metrics bundle names the field in its reason
text, and the verifier ties the block to the ingest rows and to that text. The tests build small
run folders by hand and use the committed LongMemEval metrics as input.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from tests import locomo_benchmark_support as support

support.require_folder()
build = support.load_script("metrics_build")
verify = support.load_script("verify_results")
history = support.load_script("history_tables")

COMMITTED = support.REPOSITORY / "benchmarks" / "longmemeval" / "results"
BASE = "20261125-49e7431-raw-product-gate-on"
STRONGER = "raw-product-gate-on-stronger"
FIELD = "reuse"
SHARDS = "from_run_shards"
CASES = ("longmemeval-0a1b2c3d", "longmemeval-e47becba")
BUILT = "longmemeval-9f8e7d6c"
SOURCE = "longmemeval-llm428-memory-0.28.0-f27d66f/s1"


def committed_metrics() -> dict[str, Any]:
    return json.loads((COMMITTED / BASE / "metrics.json").read_text(encoding="utf-8"))


def metrics_of(manifest: dict[str, Any], preset: str | None = None) -> dict[str, Any]:
    """The committed metrics with the source reason that the bundle builds for *manifest*."""
    metrics = committed_metrics()
    section = build.reproducibility_section("run", "p", manifest, {}, (), {})
    metrics["reproducibility"]["sourceRunId"] = section["sourceRunId"]
    metrics["reproducibility"]["sourceManifestSha256"] = section["sourceManifestSha256"]
    metrics["reproducibility"].pop("modelDifference", None)
    if preset:
        metrics["run"]["preset"] = preset
    return metrics


def folder(
    root: Path, manifest: dict[str, Any], ingest: list[dict[str, Any]] | None = None
) -> Path:
    directory = root / "run"
    directory.mkdir(exist_ok=True)
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    if ingest is not None:
        text = "".join(json.dumps(row) + "\n" for row in ingest)
        (directory / "ingest.jsonl").write_text(text, encoding="utf-8")
    return directory


def digest(case: str) -> str:
    return hashlib.sha256(case.encode()).hexdigest()


def reused_entry(case: str) -> dict[str, Any]:
    return {
        "case": case,
        "storeUser": f"{case}~ba5fdedb",
        "source": SOURCE,
        "sourceManifestSha256": "a" * 64,
        "digest": digest(case),
        "lookahead": 1,
        "summarizerCalls": 54,
        "sourceMemoryVersion": "0.28.0",
    }


def reuse_block(**changes: Any) -> dict[str, Any]:
    block = {
        "mode": "auto",
        "reason": None,
        "requested": 3,
        "reused": [reused_entry(case) for case in CASES],
        "built": [BUILT],
        "rejected": [],
        "summarizerCallsCarried": 108,
        "saving": {"summarizerCalls": 108, "usd": None, "ingestSeconds": 40.0},
    }
    return {**block, **changes}


def ingest_rows() -> list[dict[str, Any]]:
    loaded = [
        {
            "id": case,
            "reusedFrom": {"runDir": SOURCE, "manifestSha256": "a" * 64, "storeUser": case},
            "corpusSha256": digest(case),
        }
        for case in CASES
    ]
    return [*loaded, {"id": BUILT, "corpusSha256": digest(BUILT)}]


def reuse_problems(
    root: Path,
    block: dict[str, Any] | None,
    ingest: list[dict[str, Any]] | None = None,
    *,
    text_of: dict[str, Any] | None = None,
) -> list[str]:
    """The problems of check_reuse. The reason text comes from *text_of*, else from the block."""
    manifest = {} if block is None else {FIELD: block}
    directory = folder(root, manifest, ingest)
    problems: list[str] = []
    verify.check_reuse(
        directory,
        metrics_of({FIELD: block if text_of is None else text_of} if block else {}),
        problems,
    )
    return problems


def test_a_good_block_with_its_ingest_rows_is_accepted(tmp_path: Path) -> None:
    assert reuse_problems(tmp_path, reuse_block(), ingest_rows()) == []


def test_a_committed_folder_without_ingest_rows_is_checked_by_the_counts(tmp_path: Path) -> None:
    assert reuse_problems(tmp_path, reuse_block()) == []
    found = reuse_problems(tmp_path, reuse_block(requested=4))
    assert found == ["run: manifest.json reuse accounts for 3 cases, it requested 4"]


def test_a_run_without_the_block_is_unaffected(tmp_path: Path) -> None:
    assert reuse_problems(tmp_path, None) == []
    assert reuse_problems(tmp_path, None, [{"id": BUILT, "corpusSha256": "x"}]) == []


def test_a_run_that_loaded_nothing_is_accepted_in_every_mode(tmp_path: Path) -> None:
    for mode, built, requested in (("never", [BUILT], 1), ("skipped", [], 3), ("auto", [BUILT], 1)):
        block = reuse_block(mode=mode, reused=[], built=built, requested=requested)
        assert reuse_problems(tmp_path, block | {"summarizerCallsCarried": 0}) == [], mode


def test_a_partial_block_is_accepted_and_accounted_like_an_auto_block(tmp_path: Path) -> None:
    block = reuse_block(mode="partial")
    assert reuse_problems(tmp_path, block, ingest_rows()) == []
    assert reuse_problems(tmp_path, reuse_block(mode="partial", requested=4)) == [
        "run: manifest.json reuse accounts for 3 cases, it requested 4"
    ]
    extra = [*ingest_rows(), {"id": "longmemeval-5555aaaa"}]
    found = reuse_problems(tmp_path, block, extra)
    assert any("the cases of reuse differ from the cases of ingest.jsonl" in p for p in found)


def test_a_joined_block_of_mixed_modes_is_accepted(tmp_path: Path) -> None:
    block = reuse_block(mode="mixed", requested=10, shards=2)
    assert reuse_problems(tmp_path, block, ingest_rows()) == []


def mutate_ingest(change: Any) -> list[dict[str, Any]]:
    rows = copy.deepcopy(ingest_rows())
    change(rows)
    return rows


REFUSED = [
    pytest.param(
        reuse_block(),
        mutate_ingest(lambda rows: rows[0].update(corpusSha256="f" * 64)),
        "the digest of the reused case longmemeval-0a1b2c3d differs from the corpusSha256",
        id="digest differs from the ingest row",
    ),
    pytest.param(
        reuse_block(),
        mutate_ingest(lambda rows: rows[1].pop("reusedFrom")),
        "the ingest row of the reused case longmemeval-e47becba has no reusedFrom",
        id="ingest row has no reusedFrom",
    ),
    pytest.param(
        reuse_block(),
        mutate_ingest(lambda rows: rows.pop(1)),
        "the ingest row of the reused case longmemeval-e47becba has no reusedFrom",
        id="ingest row is missing",
    ),
    pytest.param(
        reuse_block(built=[BUILT, CASES[0]], requested=4),
        None,
        "lists reused cases as built: ['longmemeval-0a1b2c3d']",
        id="a case is reused and built",
    ),
    pytest.param(
        reuse_block(reused=[reused_entry(CASES[0])] * 2, summarizerCallsCarried=108),
        None,
        "manifest.json reuse names a case twice",
        id="a case is reused twice",
    ),
    pytest.param(
        reuse_block(built=[BUILT, BUILT], requested=4),
        None,
        "manifest.json reuse names a case twice",
        id="a case is built twice",
    ),
    pytest.param(
        reuse_block(summarizerCallsCarried=109),
        None,
        "summarizerCallsCarried differs from the sum of the summarizerCalls of the reused cases (108)",
        id="carried count differs from the entries",
    ),
    pytest.param(
        reuse_block(mode="sometimes"),
        None,
        "reuse.mode 'sometimes' is not one of",
        id="the mode is unknown",
    ),
    pytest.param(
        reuse_block(mode="never", requested=3),
        None,
        "has reused cases in the mode never",
        id="the mode never holds reused cases",
    ),
    pytest.param(
        reuse_block(),
        [*ingest_rows(), {"id": "longmemeval-5555aaaa"}],
        "the cases of reuse differ from the cases of ingest.jsonl",
        id="the run has a case that the block does not name",
    ),
    pytest.param(
        reuse_block(
            reused=[reused_entry(CASES[0])], built=[BUILT, CASES[1]], summarizerCallsCarried=54
        ),
        ingest_rows(),
        "ingest.jsonl has reusedFrom rows that reuse does not list: ['longmemeval-e47becba']",
        id="an ingest row says reused that the block does not list",
    ),
    pytest.param(
        {"mode": "auto", "reused": "x", "built": []},
        None,
        "manifest.json reuse must hold the lists reused and built",
        id="the lists are malformed",
    ),
]


@pytest.mark.parametrize(("block", "ingest", "expected"), REFUSED)
def test_a_block_that_breaks_a_rule_is_refused(
    tmp_path: Path, block: dict[str, Any], ingest: list[dict[str, Any]] | None, expected: str
) -> None:
    found = reuse_problems(tmp_path, block, ingest, text_of=reuse_block())
    assert any(expected in problem for problem in found), found


def test_a_run_with_loaded_cases_needs_the_field_in_its_reason_text(tmp_path: Path) -> None:
    found = reuse_problems(tmp_path, reuse_block(), ingest_rows(), text_of={})
    assert found == [
        "run: manifest.json lists reused cases, but metrics.json reproducibility.sourceRunId "
        "does not name the field reuse"
    ]


def test_an_ingest_file_that_is_not_rows_is_one_problem(tmp_path: Path) -> None:
    directory = folder(tmp_path, {FIELD: reuse_block()})
    (directory / "ingest.jsonl").write_text("not json\n", encoding="utf-8")
    problems: list[str] = []
    verify.check_reuse(directory, metrics_of({FIELD: reuse_block()}), problems)
    assert problems == ["run: ingest.jsonl cannot be read as rows with an id"]


def test_the_metrics_say_how_many_cases_were_loaded_and_name_the_field() -> None:
    section = build.reproducibility_section("run", "p", {FIELD: reuse_block()}, {}, (), {})
    expected = "this run loads 2 of 3 cases from finished stores: manifest.json lists them in reuse"
    for key in ("sourceRunId", "sourceManifestSha256"):
        assert section[key] == {"value": None, "nullReason": expected}
    assert build.reuse_counts(expected) == (2, 3)


def test_a_block_that_loaded_nothing_keeps_the_default_reason() -> None:
    for block in (reuse_block(mode="never", reused=[], built=[BUILT]), None):
        manifest = {} if block is None else {FIELD: block}
        section = build.reproducibility_section("run", "p", manifest, {}, (), {})
        reason = section["sourceRunId"]["nullReason"]
        assert reason == "this run does not copy the corpus of another run"
        assert build.reuse_counts(reason) is None


def test_the_corpus_cell_of_a_run_with_loaded_cases_shows_the_counts() -> None:
    reason = build.reproducibility_section("run", "p", {FIELD: reuse_block()}, {}, (), {})
    cell = history.corpus_label(reason["sourceRunId"])
    assert cell == "reused cases (2 of 3)"


def shard_records(count: int, root: Path | None = None) -> list[dict[str, Any]]:
    """Source records for *count* shards. With *root*, each source manifest is written there."""
    records = []
    for index in range(1, count + 1):
        run_id = f"20261102-abc1234-llm-shard{index}of{count}"
        text = json.dumps({"shard": index})
        if root is not None:
            (root / run_id).mkdir(parents=True)
            (root / run_id / "manifest.json").write_text(text, encoding="utf-8")
        records.append(
            {
                "files": {},
                "runId": run_id,
                "manifestSha256": hashlib.sha256(text.encode()).hexdigest(),
            }
        )
    return records


def twin_problems(
    tmp_path: Path, manifest: dict[str, Any], preset: str | None = None, **metrics_change: Any
) -> list[str]:
    results = tmp_path / "results"
    results.mkdir(exist_ok=True)
    directory = results / "twin"
    directory.mkdir(exist_ok=True)
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    metrics = metrics_of(manifest, preset)
    metrics["reproducibility"].update(metrics_change)
    (directory / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    problems: list[str] = []
    verify.check_twin(directory, metrics, problems)
    return problems


def test_the_metrics_of_a_joined_twin_hold_no_source_run_and_name_the_field() -> None:
    manifest = {SHARDS: shard_records(3)}
    section = build.reproducibility_section("run", "p", manifest, {}, (), {})
    assert section["sourceRunId"]["value"] is None
    assert "3 source shards" in section["sourceRunId"]["nullReason"]
    assert SHARDS in section["sourceManifestSha256"]["nullReason"]


def test_a_joined_twin_whose_sources_sit_beside_it_and_match_is_accepted(tmp_path: Path) -> None:
    records = shard_records(3, tmp_path / "results")
    assert twin_problems(tmp_path, {SHARDS: records}) == []


def test_a_joined_twin_whose_source_does_not_match_its_record_is_refused(tmp_path: Path) -> None:
    records = shard_records(3, tmp_path / "results")
    records[1]["manifestSha256"] = "0" * 64
    found = twin_problems(tmp_path, {SHARDS: records})
    assert len(found) == 1
    assert (
        "20261102-abc1234-llm-shard2of3 does not match from_run_shards[2].manifestSha256"
        in (found[0])
    )


def test_a_joined_twin_whose_sources_are_not_present_is_accepted(tmp_path: Path) -> None:
    assert twin_problems(tmp_path, {SHARDS: shard_records(10)}) == []


def test_a_joined_twin_with_an_incomplete_record_is_refused(tmp_path: Path) -> None:
    records = shard_records(3)
    del records[2]["manifestSha256"]
    found = twin_problems(tmp_path, {SHARDS: records})
    assert found == [
        "twin: manifest.json from_run_shards must list records with runId and manifestSha256"
    ]


@pytest.mark.parametrize("shards", [[], "x", [1, 2], [{"runId": "a"}]])
def test_a_joined_twin_with_a_malformed_list_is_refused(tmp_path: Path, shards: Any) -> None:
    found = twin_problems(tmp_path, {SHARDS: shards})
    assert any("must list records with runId and manifestSha256" in p for p in found), found


def test_a_joined_twin_that_names_a_source_twice_is_refused(tmp_path: Path) -> None:
    records = shard_records(3)
    records[2] = dict(records[0])
    found = twin_problems(tmp_path, {SHARDS: records})
    assert found == ["twin: manifest.json from_run_shards names a source run twice"]


def test_a_manifest_with_a_source_run_and_source_shards_is_refused(tmp_path: Path) -> None:
    copy_of = {"runId": "source", "manifestSha256": "a" * 64}
    manifest = {"from_run": copy_of, SHARDS: shard_records(2)}
    found = twin_problems(tmp_path, manifest, sourceRunId={"value": "source", "nullReason": None})
    assert any("holds both from_run and from_run_shards" in problem for problem in found), found


def test_a_joined_twin_may_carry_the_model_difference(tmp_path: Path) -> None:
    manifest = {SHARDS: shard_records(2), "modelDifference": True}
    assert twin_problems(tmp_path, manifest, STRONGER, modelDifference=True) == []
