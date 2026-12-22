"""The catalog of finished benchmark stores: the scan, the compatibility check and the match.

No test here opens a database or reaches the network. The fabricated run directories hold an empty
``benchmark.db``, because the catalog only checks that the file exists.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import memtrunk_memory

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import _qa_catalog, _qa_consolidate, catalog  # noqa: E402

DATASET = "d" * 64
ONNX = "0048" + "a" * 60
SWITCHES = {
    "memorySynthesisEnabled": True,
    "memoryDigestPitfallEnabled": True,
    "memoryDedupAdjudicatorEnabled": True,
    "memoryDedupAdjudicatorConfidenceBar": 0.9,
    "memoryDedupCandidateFloor": 0.78,
    "memoryKnownFactsEnabled": True,
    "memoryKnownFactsK": 20,
    "memoryKnownFactsMaxChars": 4000,
    "memoryFactQualityGateEnabled": True,
    "digestChunkChars": 240000,
    "memoryConsolidationWindowChars": 100000,
}


def manifest(*, raw: bool = False, **versions: str) -> dict[str, Any]:
    memory: dict[str, Any] = {
        "embedding_provider": "local",
        "reranker_provider": "none",
        "consolidation": "off" if raw else "on",
        "corpus": "raw turns only" if raw else "raw turns, digests, facts and procedures",
        "embedding_model": {"name": "bekko", "onnx_sha256": ONNX},
    }
    if not raw:
        memory["summarizer"] = {"provider": "api", "model": "haiku", "protocol": "anthropic"}
        memory["consolidation_switches"] = dict(SWITCHES)
    return {
        "schema": 5,
        "benchmark": "longmemeval",
        "dataset": {"name": "data.json", "sha256": DATASET},
        "reader": {"model": "reader-a"},
        "judge": {"model": "judge-a"},
        "settings": {"k": 150, "render": "product", "packerMode": "score"},
        "memory": memory,
        "versions": {
            "python": "3.14.3",
            "memtrunk": "0.8.0",
            "memtrunk-memory": "0.28.0",
            "httpx": "0.28.1",
        }
        | versions,
        **({} if raw else {"write_path": {"mode": "llm"}}),
    }


def make_run(
    path: Path, cases: list[str], *, done: bool = True, shard: int | None = None, **kwargs: Any
) -> Path:
    path.mkdir(parents=True)
    body = manifest(**kwargs)
    if shard:
        body["shard"] = {"index": shard, "count": 2}
    (path / "manifest.json").write_text(json.dumps(body), encoding="utf-8")
    rows = [{"id": case, "store_user": f"{case}~aa"} for case in cases]
    (path / "ingest.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    (path / "store").mkdir()
    (path / "store" / "benchmark.db").write_bytes(b"")
    if done:
        (path / "DONE").write_text("done\n", encoding="utf-8")
    return path


def snapshot(root: Path) -> dict[str, tuple[int, int]]:
    return {
        str(path.relative_to(root)): (path.stat().st_mtime_ns, path.stat().st_size)
        for path in sorted(root.rglob("*"))
    }


@pytest.fixture
def stores(tmp_path: Path) -> Path:
    root = tmp_path / "stores"
    make_run(root / "parent" / "s1", ["c1", "c2"], shard=1)
    make_run(root / "parent" / "s2", ["c3"], shard=2)
    (root / "parent" / "merged-manifest.json").write_text(json.dumps(manifest()), encoding="utf-8")
    make_run(root / "single", ["c1", "c4", "c5"])
    return root


def test_scan_finds_a_single_run_and_the_shards_of_a_parent(stores: Path) -> None:
    found = _qa_catalog.scan(stores)
    assert {(s.run_dir.relative_to(stores).as_posix(), s.kind, s.cases) for s in found.sources} == {
        ("parent/s1", "shard", 2),
        ("parent/s2", "shard", 1),
        ("single", "single", 3),
    }
    assert sorted(e.case_id for e in found.entries) == ["c1", "c1", "c2", "c3", "c4", "c5"]
    assert found.unreadable == ()
    entry = next(e for e in found.entries if e.case_id == "c4")
    assert (entry.store_user, entry.benchmark, entry.dataset_sha256) == (
        "c4~aa",
        "longmemeval",
        DATASET,
    )
    assert (entry.memory_version, entry.epoch, entry.kind) == ("0.28.0", 1, "single")
    assert entry.db_path == stores / "single" / "store" / "benchmark.db"
    assert entry.embedder == {"provider": "local", "name": "bekko", "onnx_sha256": ONNX}
    assert entry.digest is None
    assert len(entry.manifest_sha256) == 64


def test_scan_of_a_missing_directory_is_empty(tmp_path: Path) -> None:
    found = _qa_catalog.scan(tmp_path / "absent")
    assert (found.sources, found.entries, found.unreadable) == ((), (), ())


def test_scan_ignores_a_run_without_done_and_a_hidden_directory(stores: Path) -> None:
    make_run(stores / "unfinished", ["c9"], done=False)
    make_run(stores / ".hidden", ["c8"])
    make_run(stores / "parent" / ".hidden-shard", ["c7"])
    found = _qa_catalog.scan(stores)
    assert "c9" not in {e.case_id for e in found.entries}
    assert {"c8", "c7"}.isdisjoint(e.case_id for e in found.entries)
    assert found.unreadable == ()


def test_scan_reports_an_unreadable_source_and_keeps_the_others(stores: Path) -> None:
    (stores / "parent" / "s1" / "ingest.jsonl").write_text("{broken\n", encoding="utf-8")
    (stores / "parent" / "s2" / "ingest.jsonl").unlink()
    make_run(stores / "nomanifest", ["c6"])
    (stores / "nomanifest" / "manifest.json").write_text("[1]", encoding="utf-8")
    make_run(stores / "nodb", ["c6"])
    (stores / "nodb" / "store" / "benchmark.db").unlink()
    found = _qa_catalog.scan(stores)
    reasons = {path.name: reason for path, reason in found.unreadable}
    assert set(reasons) == {"s1", "s2", "nomanifest", "nodb"}
    assert "ingest.jsonl cannot be read" in reasons["s1"]
    assert reasons["s2"] == "ingest.jsonl is missing"
    assert reasons["nomanifest"] == "manifest.json is not an object"
    assert reasons["nodb"] == "store/benchmark.db is missing"
    assert [s.run_dir.name for s in found.sources] == ["single"]


def test_scan_writes_nothing_under_the_stores_directory(stores: Path) -> None:
    before = snapshot(stores)
    found = _qa_catalog.scan(stores)
    found.match(manifest(), ["c1", "c2", "c3"])
    assert catalog.main(["list", "--stores-dir", str(stores)]) == 0
    assert snapshot(stores) == before


def test_lookahead_key_is_the_key_of_the_runner() -> None:
    assert _qa_catalog._LOOKAHEAD == _qa_consolidate.LOOKAHEAD_KEY


def test_resolve_stores_dir_prefers_the_argument_then_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(_qa_catalog.STORES_ENV, str(tmp_path / "env"))
    assert _qa_catalog.resolve_stores_dir(str(tmp_path / "arg")) == tmp_path / "arg"
    assert _qa_catalog.resolve_stores_dir(None) == tmp_path / "env"
    monkeypatch.delenv(_qa_catalog.STORES_ENV)
    assert _qa_catalog.resolve_stores_dir(None) == Path("~/memtrunk-bench/stores").expanduser()


def test_the_profile_of_a_raw_build_has_no_summarizer_and_no_switches() -> None:
    raw = _qa_catalog.profile(manifest(raw=True))
    assert raw["mode"] == "raw"
    assert raw["summarizer.model"] is None
    assert not [key for key in raw if key.startswith("switches.")]
    assert "lookahead" not in raw
    assert _qa_catalog.profile(manifest(raw=True)) == raw


def test_two_raw_builds_are_compatible_whatever_the_reader_says() -> None:
    other = manifest(raw=True)
    other["reader"]["model"] = "reader-b"
    other["settings"]["k"] = 10
    assert _qa_catalog.compatible(manifest(raw=True), other) == []


def test_identical_manifests_are_compatible() -> None:
    assert _qa_catalog.compatible(manifest(), manifest()) == []


def change(path: str, value: Any) -> dict[str, Any]:
    body = manifest()
    node = body
    *parents, leaf = path.split(".")
    for part in parents:
        node = node[part]
    node[leaf] = value
    return body


@pytest.mark.parametrize(
    ("request_manifest", "expected"),
    [
        (change("dataset.sha256", "e" * 64), "dataset sha256 differs"),
        (change("benchmark", "locomo"), "benchmark differs"),
        (change("memory.embedding_model.onnx_sha256", "f" * 64), "embedder.onnx_sha256 differs"),
        (change("memory.consolidation", "off"), "mode differs: request 'raw', source 'llm'"),
        (
            change("memory.consolidation_switches.memoryKnownFactsEnabled", False),
            "switches.memoryKnownFactsEnabled differs",
        ),
        (change("memory.consolidation_switches.digestChunkChars", 1), "switches.digestChunkChars"),
        (change("memory.summarizer.model", "other"), "summarizer.model differs"),
        (change("memory.summarizer.protocol", "openai"), "summarizer.protocol differs"),
        (change("memory.embedding_provider", "remote"), "embedder.provider differs"),
        (change("settings.speakers", "name"), "settings.speakers differs"),
        (change("settings.ingest", "hook"), "settings.ingest differs"),
        (change("settings.captions", True), "settings.captions differs"),
        (change("memory.corpus", "other"), "memory.corpus differs"),
        (change("versions.memtrunk-memory", "9.9.9"), "memtrunk-memory 9.9.9 in the request"),
    ],
)
def test_each_difference_of_the_write_path_names_its_reason(
    request_manifest: dict[str, Any], expected: str
) -> None:
    reasons = _qa_catalog.compatible(request_manifest, manifest())
    assert any(expected in reason for reason in reasons), reasons


def test_the_reranker_does_not_decide_reuse() -> None:
    """A reranker acts at recall only, so a store built with another one still supplies cases."""
    assert _qa_catalog.compatible(change("memory.reranker_provider", "local"), manifest()) == []


def test_a_raw_request_against_a_consolidated_source_gives_one_reason() -> None:
    assert _qa_catalog.compatible(manifest(raw=True), manifest()) == [
        "mode differs: request 'raw', source 'llm'"
    ]


def test_an_unknown_version_on_the_source_side_is_a_reason() -> None:
    reasons = _qa_catalog.compatible(manifest(), manifest(**{"memtrunk-memory": "0.1.0"}))
    assert any("0.1.0 in the source manifest has no write-path epoch" in r for r in reasons)


def test_versions_with_the_same_epoch_are_compatible() -> None:
    assert _qa_catalog.WRITE_PATH_EPOCHS["0.28.0"] == _qa_catalog.WRITE_PATH_EPOCHS["0.29.0"]
    assert _qa_catalog.compatible(manifest(**{"memtrunk-memory": "0.29.0"}), manifest()) == []


def test_a_new_epoch_is_a_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(_qa_catalog.WRITE_PATH_EPOCHS, "0.29.0", 2)
    reasons = _qa_catalog.compatible(manifest(**{"memtrunk-memory": "0.29.0"}), manifest())
    assert reasons == ["write-path epoch differs: request 2, source 1"]


def test_the_steps_after_ingest_and_the_launcher_do_not_matter() -> None:
    other = manifest(memtrunk="9.9.9", python="3.99", httpx="9.9")
    other["reader"]["model"] = "reader-z"
    other["judge"]["model"] = "judge-z"
    other["settings"] |= {"k": 5, "render": "plain", "packerMode": "density"}
    other["shard"] = {"index": 3, "count": 9}
    assert _qa_catalog.compatible(other, manifest()) == []


def test_the_lookahead_does_not_decide_reuse_and_the_source_exposes_it(stores: Path) -> None:
    assert _qa_catalog.compatible(change("write_path.consolidationLookahead", 4), manifest()) == []
    assert "lookahead" not in _qa_catalog.profile(manifest())
    assert {e.lookahead for e in _qa_catalog.scan(stores).entries} == {1}
    run = stores / "four"
    make_run(run, ["c1"])
    body = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    body["write_path"]["consolidationLookahead"] = 4
    (run / "manifest.json").write_text(json.dumps(body), encoding="utf-8")
    found = _qa_catalog.scan(stores)
    assert {s.run_dir.name: s.lookahead for s in found.sources}["four"] == 4
    assert next(e for e in found.entries if e.run_dir == run).lookahead == 4


def test_a_missing_embedder_hash_or_mode_is_a_reason() -> None:
    body = manifest()
    del body["memory"]["embedding_model"]
    del body["memory"]["consolidation"]
    reasons = _qa_catalog.compatible(body, body)
    assert "write mode is not recorded in the request manifest" in reasons
    assert "embedder onnx sha256 is not recorded in the source manifest" in reasons


def test_match_counts_reusable_missing_and_rejected(stores: Path) -> None:
    make_run(stores / "other-dataset", ["c2", "c9"])
    other = json.loads((stores / "other-dataset" / "manifest.json").read_text(encoding="utf-8"))
    other["dataset"]["sha256"] = "e" * 64
    (stores / "other-dataset" / "manifest.json").write_text(json.dumps(other), encoding="utf-8")
    found = _qa_catalog.scan(stores)
    match = found.match(manifest(), ["c1", "c2", "c3", "c9", "c10"])
    assert sorted(match.reusable) == ["c1", "c2", "c3"]
    assert match.missing == ["c9", "c10"]
    assert [(r.source_dir.name, r.cases) for r in match.rejected] == [("other-dataset", 2)]
    assert "dataset sha256 differs" in match.rejected[0].reasons[0]
    uses = {use.run_dir.name: (use.cases, use.reused) for use in match.sources}
    assert uses == {"s1": (2, 2), "s2": (1, 1), "single": (3, 0), "other-dataset": (2, 0)}
    assert sum(reused for _, reused in uses.values()) == len(match.reusable)
    assert match.requested == 5


def test_match_chooses_the_same_source_on_every_run(stores: Path) -> None:
    first = _qa_catalog.scan(stores).match(manifest(), ["c1"])
    second = _qa_catalog.scan(stores).match(manifest(), ["c1"])
    assert first.reusable["c1"].run_dir == second.reusable["c1"].run_dir == stores / "parent" / "s1"


def test_match_prefers_a_source_with_a_recorded_digest(stores: Path) -> None:
    ingest = stores / "single" / "ingest.jsonl"
    rows = [json.loads(line) for line in ingest.read_text(encoding="utf-8").splitlines()]
    rows[0]["corpusSha256"] = "a" * 64
    ingest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    chosen = _qa_catalog.scan(stores).match(manifest(), ["c1"]).reusable["c1"]
    assert chosen.run_dir == stores / "single"
    assert chosen.digest == "a" * 64


def test_the_current_memory_version_has_a_write_path_epoch() -> None:
    assert memtrunk_memory.__version__ in _qa_catalog.WRITE_PATH_EPOCHS, (
        f"memtrunk-memory {memtrunk_memory.__version__} has no entry in WRITE_PATH_EPOCHS of "
        "memtrunk_benchmarks/_qa_catalog.py. Decide the epoch of this version. Give it the epoch of "
        "the last version when the write path stores the same rows, else a new epoch. Until then "
        "no store of this version can be reused"
    )


def test_match_lists_every_compatible_source_of_a_case_in_the_order_of_the_choice(
    stores: Path,
) -> None:
    make_run(stores / "other-dataset", ["c1"])
    other = json.loads((stores / "other-dataset" / "manifest.json").read_text(encoding="utf-8"))
    other["dataset"]["sha256"] = "e" * 64
    (stores / "other-dataset" / "manifest.json").write_text(json.dumps(other), encoding="utf-8")
    match = _qa_catalog.scan(stores).match(manifest(), ["c1", "c3", "c9"])
    assert [e.run_dir for e in match.candidates["c1"]] == [
        stores / "parent" / "s1",
        stores / "single",
    ]
    assert match.candidates["c1"][0] is match.reusable["c1"]
    assert [e.run_dir for e in match.candidates["c3"]] == [stores / "parent" / "s2"]
    assert "c9" not in match.candidates


def edit_source(run: Path, mutate: Any) -> None:
    body = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    mutate(body)
    (run / "manifest.json").write_text(json.dumps(body), encoding="utf-8")


def held_by(tmp_path: Path, request_manifest: dict[str, Any], *cases: str) -> _qa_catalog.Match:
    """Match a request against one finished source that holds c1 and c2."""
    root = tmp_path / "stores"
    make_run(root / "held", ["c1", "c2"])
    return _qa_catalog.scan(root).match(request_manifest, list(cases) or ["c1", "c2", "c3"])


def flipped(value: Any) -> Any:
    return not value if isinstance(value, bool) else value + 1


MISMATCHES = [
    pytest.param(change("memory.consolidation", "off"), ["mode"], id="mode"),
    *(
        pytest.param(
            change(f"memory.consolidation_switches.{name}", flipped(value)),
            [f"switches.{name}"],
            id=name,
        )
        for name, value in SWITCHES.items()
    ),
    pytest.param(
        change("memory.summarizer.model", "other"), ["summarizer.model"], id="summarizer-model"
    ),
    pytest.param(
        change("memory.summarizer.protocol", "openai"),
        ["summarizer.protocol"],
        id="summarizer-protocol",
    ),
    pytest.param(
        change("memory.summarizer.provider", "other"),
        ["summarizer.provider"],
        id="summarizer-provider",
    ),
    pytest.param(
        change("memory.embedding_model.onnx_sha256", "f" * 64),
        ["embedder.onnx_sha256"],
        id="embedder-hash",
    ),
    pytest.param(
        change("memory.embedding_model.name", "other"), ["embedder.name"], id="embedder-name"
    ),
    pytest.param(
        change("memory.embedding_provider", "remote"), ["embedder.provider"], id="embedder-provider"
    ),
    pytest.param(change("settings.speakers", "name"), ["settings.speakers"], id="speakers"),
    pytest.param(change("settings.ingest", "hook"), ["settings.ingest"], id="ingest"),
    pytest.param(change("settings.captions", True), ["settings.captions"], id="captions"),
    pytest.param(change("memory.corpus", "other"), ["memory.corpus"], id="corpus"),
]


@pytest.mark.parametrize(("request_manifest", "keys"), MISMATCHES)
def test_a_source_of_the_same_dataset_that_differs_in_the_profile_is_a_near_match(
    tmp_path: Path, request_manifest: dict[str, Any], keys: list[str]
) -> None:
    match = held_by(tmp_path, request_manifest)

    assert match.reusable == {} and match.missing == ["c1", "c2", "c3"]
    assert list(match.near) == ["c1", "c2"]
    for holders in match.near.values():
        [near] = holders
        assert near.entry.run_dir.name == "held"
        assert [difference.key for difference in near.differences] == keys
        assert near.reasons == _qa_catalog.compatible(request_manifest, near.entry)
        assert near.others == []


def test_a_new_write_path_epoch_is_a_near_match_with_no_profile_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(_qa_catalog.WRITE_PATH_EPOCHS, "0.29.0", 2)

    match = held_by(tmp_path, manifest(**{"memtrunk-memory": "0.29.0"}))

    [near] = match.near["c1"]
    assert near.differences == []
    assert near.others == near.reasons == ["write-path epoch differs: request 2, source 1"]


def test_a_version_without_an_epoch_is_a_near_match_with_no_profile_key(tmp_path: Path) -> None:
    match = held_by(tmp_path, manifest(**{"memtrunk-memory": "9.9.9"}))

    [near] = match.near["c2"]
    assert near.differences == []
    assert [r for r in near.others if "9.9.9 in the request manifest" in r]


def test_a_near_match_keeps_the_profile_differences_and_the_other_reasons_apart(
    tmp_path: Path,
) -> None:
    request_manifest = manifest(**{"memtrunk-memory": "9.9.9"})
    request_manifest["settings"]["captions"] = True

    [near] = held_by(tmp_path, request_manifest).near["c1"]

    assert [difference.key for difference in near.differences] == ["settings.captions"]
    assert len(near.others) == 1 and "9.9.9" in near.others[0]
    assert near.reasons == [near.differences[0].text(), *near.others]


def test_a_different_dataset_is_not_a_near_match(tmp_path: Path) -> None:
    match = held_by(tmp_path, change("dataset.sha256", "e" * 64))

    assert match.near == {} and match.reusable == {}
    assert [r.cases for r in match.rejected] == [2]


def test_a_different_benchmark_is_not_a_near_match(tmp_path: Path) -> None:
    match = held_by(tmp_path, change("benchmark", "locomo"))

    assert match.near == {} and match.reusable == {}


def test_a_source_that_holds_no_requested_case_is_not_a_near_match(tmp_path: Path) -> None:
    match = held_by(tmp_path, change("memory.consolidation", "off"), "c8", "c9")

    assert match.near == {} and match.sources == []


def test_a_compatible_source_that_holds_the_case_removes_it_from_the_near_matches(
    tmp_path: Path,
) -> None:
    root = tmp_path / "stores"
    make_run(root / "twin", ["c1"])
    make_run(root / "other", ["c1", "c2"])
    edit_source(root / "other", lambda body: body["settings"].update(captions=True))

    match = _qa_catalog.scan(root).match(manifest(), ["c1", "c2"])

    assert list(match.reusable) == ["c1"] and match.missing == ["c2"]
    assert list(match.near) == ["c2"]
    assert [n.entry.run_dir.name for n in match.near["c2"]] == ["other"]


def test_a_case_held_by_two_near_sources_lists_both_in_the_order_of_the_scan(
    tmp_path: Path,
) -> None:
    root = tmp_path / "stores"
    make_run(root / "b", ["c1"])
    make_run(root / "a", ["c1"])

    match = _qa_catalog.scan(root).match(change("memory.consolidation", "off"), ["c1"])

    assert sorted(n.entry.run_dir.name for n in match.near["c1"]) == ["a", "b"]


def test_a_near_match_does_not_change_the_rejected_list(tmp_path: Path) -> None:
    match = held_by(tmp_path, change("memory.consolidation", "off"))

    [rejected] = match.rejected
    assert rejected.reasons == ["mode differs: request 'raw', source 'llm'"]
    assert rejected.cases == 2


def test_the_catalog_knows_whether_a_source_has_the_dataset_of_the_request(
    tmp_path: Path,
) -> None:
    root = tmp_path / "stores"
    make_run(root / "held", ["c1"])
    found = _qa_catalog.scan(root)

    assert found.holds_dataset(manifest())
    assert found.holds_dataset(change("memory.consolidation", "off"))
    assert not found.holds_dataset(change("dataset.sha256", "e" * 64))
    assert not found.holds_dataset(change("benchmark", "locomo"))
    assert not _qa_catalog.scan(tmp_path / "absent").holds_dataset(manifest())


def test_a_source_of_the_dataset_counts_when_it_holds_none_of_the_requested_cases(
    tmp_path: Path,
) -> None:
    root = tmp_path / "stores"
    make_run(root / "held", ["c1"])

    found = _qa_catalog.scan(root)

    assert found.match(manifest(), ["c9"]).sources == []
    assert found.holds_dataset(manifest())


def test_a_source_label_is_the_name_and_for_a_shard_the_parent_and_the_name(stores: Path) -> None:
    found = {
        e.run_dir: _qa_catalog.label(e.run_dir, e.kind) for e in _qa_catalog.scan(stores).entries
    }
    assert found[stores / "parent" / "s1"] == "parent/s1"
    assert found[stores / "single"] == "single"


def test_the_summary_says_what_was_found(stores: Path) -> None:
    body = manifest()
    body["dataset"]["sha256"] = "e" * 64
    match = _qa_catalog.scan(stores).match(body, ["c1", "c3"])
    reason = f"dataset sha256 differs: request {'e' * 64}, source {DATASET}"
    assert match.summary_lines() == [
        "Finished stores hold 0 of 2 requested cases.",
        "2 cases need a new build.",
        f"Source {stores / 'parent' / 's1'}: shard, 2 cases, 0 reused.",
        f"Source {stores / 'parent' / 's2'}: shard, 1 cases, 0 reused.",
        f"Source {stores / 'single'}: single, 3 cases, 0 reused.",
        f"Rejected {stores / 'parent' / 's1'}: it holds 1 of the requested cases. {reason}.",
        f"Rejected {stores / 'parent' / 's2'}: it holds 1 of the requested cases. {reason}.",
        f"Rejected {stores / 'single'}: it holds 1 of the requested cases. {reason}.",
    ]


def test_the_command_lists_text_and_json(stores: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (stores / "parent" / "s2" / "ingest.jsonl").unlink()
    assert catalog.main(["list", "--stores-dir", str(stores)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].endswith(
        "s1: shard, longmemeval, dataset dddddddddddd, mode llm, memtrunk-memory 0.28.0 (epoch 1), 2 cases"
    )
    assert lines[1].endswith("s2: unreadable. ingest.jsonl is missing.")
    assert lines[2].endswith(
        "single: single, longmemeval, dataset dddddddddddd, mode llm, memtrunk-memory 0.28.0 (epoch 1), 3 cases"
    )
    assert lines[3] == "Total: 2 sources, 5 cases, 1 unreadable."
    assert catalog.main(["list", "--stores-dir", str(stores), "--json"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["totals"] == {"sources": 2, "cases": 5, "unreadable": 1}
    records = printed["sources"]
    assert [(r["path"].rsplit("/", 1)[1], r["unreadable"]) for r in records] == [
        ("s1", None),
        ("s2", "ingest.jsonl is missing"),
        ("single", None),
    ]
    assert records[0]["cases"] == 2
    assert records[0]["datasetSha256"] == DATASET


def test_the_command_says_so_when_it_finds_no_store(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert catalog.main(["list", "--stores-dir", str(tmp_path / "none")]) == 0
    assert capsys.readouterr().out == f"No finished store found in {tmp_path / 'none'}.\n"


REAL = Path("~/memtrunk-bench/stores").expanduser()


needs_real_stores = pytest.mark.skipif(
    not REAL.is_dir(), reason="the finished benchmark stores are not on this machine"
)


@needs_real_stores
def test_no_real_store_is_unreadable() -> None:
    assert _qa_catalog.scan(REAL).unreadable == ()


@needs_real_stores
@pytest.mark.parametrize(
    ("prefix", "manifest_name", "kind", "sources", "cases", "mode"),
    [
        ("longmemeval-llm500-", "merged-manifest.json", "shard", 10, 500, "llm"),
        ("longmemeval-raw-", "manifest.json", "single", 1, 500, "raw"),
        ("locomo-llm-", "manifest.json", "single", 1, 10, "llm"),
        ("locomo-raw-", "manifest.json", "single", 1, 10, "raw"),
    ],
)
def test_a_real_store_scans_and_supplies_all_its_cases(
    prefix: str, manifest_name: str, kind: str, sources: int, cases: int, mode: str
) -> None:
    if (own := next(iter(sorted(REAL.glob(f"{prefix}*"))), None)) is None:
        pytest.skip(f"no store named {prefix}* on this machine")
    found = _qa_catalog.scan(REAL)
    mine = [s for s in found.sources if s.run_dir.is_relative_to(own)]
    assert (len(mine), sum(s.cases for s in mine)) == (sources, cases)
    assert {s.kind for s in mine} == {kind}
    request = json.loads((own / manifest_name).read_text("utf-8"))
    case_ids = [e.case_id for e in found.entries if e.run_dir.is_relative_to(own)]
    match = found.match(request, case_ids)
    assert (len(match.reusable), match.missing) == (cases, [])
    assert {e.run_dir for e in match.reusable.values()} == {s.run_dir for s in mine}
    other = "raw" if mode == "llm" else "llm"
    assert {tuple(r.reasons) for r in match.rejected} <= {
        (f"mode differs: request '{mode}', source '{other}'",)
    }
