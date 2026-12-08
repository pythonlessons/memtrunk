"""Arms that share one corpus: ``--from-run`` and ``--grid`` of the public QA runner.

The chat endpoint runs over ``httpx.MockTransport``. The gate is the stand-in artifact of
``tests/selection_stub.py``. No test sleeps and no test makes a network call.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import _qa_arms, _qa_selection, _qa_store, qa_bench  # noqa: E402

from memtrunk_memory.injection import local_selection as ls  # noqa: E402
from memtrunk_memory.shared import extensions  # noqa: E402
from tests.qa_stub import reset_process_state  # noqa: E402
from tests.selection_stub import needs_numpy  # noqa: E402
from tests.settings_support import reset_settings_caches  # noqa: E402
from tests.test_public_qa_runner import (  # noqa: E402
    BASE_URL,
    JUDGE,
    KEY,
    READER,
    FakeTime,
    Stub,
    _locomo_file,
    _qa,
    _real_args,
    _smoke_args,
    _summary,
)
from tests.test_public_qa_selection import (  # noqa: E402
    install_gate,
    manifest_of,
    recall_rows,
    rows_of,
)

CORPUS_FILES = {"gold.jsonl", "ingest.jsonl", "manifest.json", "store/benchmark.db"}
WITH_EXTRAS = CORPUS_FILES | {"resume.key", "preflight.json", "store/benchmark.db-wal"}
WITH_EXTRAS |= {"store/benchmark.db-shm"}
OPTIONS = ("--max-chars", "8000")


@pytest.fixture
def qa_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    saved = dict(os.environ)
    for name in [n for n in os.environ if n.startswith(("MEMTRUNK_QA_", "MEMORY_"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    monkeypatch.setenv(extensions.ENV_VAR, "off")
    yield
    os.environ.clear()
    os.environ.update(saved)
    reset_process_state()


@pytest.fixture
def endpoint_env(qa_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMTRUNK_QA_BASE_URL", BASE_URL)
    monkeypatch.setenv("MEMTRUNK_QA_API_KEY", KEY)
    monkeypatch.setenv("MEMTRUNK_QA_READER_MODEL", READER)
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MODEL", JUDGE)


@pytest.fixture
def gate(tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch) -> Path:
    return install_gate(tmp_path / "cache", monkeypatch)


class CountingStub(Stub):
    def __init__(self) -> None:
        super().__init__()
        self.requests = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        return super().__call__(request)


def files_of(root: Path) -> set[str]:
    return {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}


def fingerprint(root: Path) -> dict[str, tuple[str, int]]:
    """The content hash and the modification time of every file below *root*."""
    return {
        path.relative_to(root).as_posix(): (
            hashlib.sha256(path.read_bytes()).hexdigest(),
            path.stat().st_mtime_ns,
        )
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


async def finished(tmp_path: Path, name: str = "source", *extra: str) -> Path:
    out = tmp_path / name
    assert await _qa(*_smoke_args(out, "locomo", *OPTIONS, *extra)) == 0
    return out


async def copy(source: Path, target: Path, *extra: str, bench: str = "locomo") -> int:
    return await _qa(*_smoke_args(target, bench, "--from-run", str(source), *OPTIONS, *extra))


async def finish_copy(target: Path, *extra: str) -> int:
    argv = _smoke_args(target, "locomo", *OPTIONS, *extra, "--resume", "--stages")
    return await _qa(*argv, _qa_arms.CELL_STAGES)


# --- --from-run ------------------------------------------------------------------------------


async def test_an_arm_of_a_run_made_with_the_old_recall_depth_is_accepted(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_INJECTION_MAX_CHARS", "8000")
    monkeypatch.setenv("MEMORY_MAX_PER_SESSION", "3")
    monkeypatch.setenv("MEMORY_FUSION_RRF_K", "60")
    source = await finished(tmp_path, "source", "--k", "10")
    recall_keys = {"injectionMaxChars", "maxPerSession", "fusionRrfK"}
    assert not recall_keys & manifest_of(source)["settings"].keys()
    monkeypatch.delenv("MEMORY_INJECTION_MAX_CHARS")
    monkeypatch.delenv("MEMORY_MAX_PER_SESSION")
    monkeypatch.delenv("MEMORY_FUSION_RRF_K")
    assert await copy(source, tmp_path / "copy") == 0
    settings = manifest_of(tmp_path / "copy")["settings"]
    assert (
        settings["k"],
        settings["injectionMaxChars"],
        settings["maxPerSession"],
        settings["fusionRrfK"],
    ) == (150, 24000, 0, 10)


async def test_an_arm_with_a_k_above_the_tool_maximum_is_refused_before_it_copies(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    source = await finished(tmp_path)
    capsys.readouterr()
    assert await copy(source, tmp_path / "copy", "--k", "200") == 1
    assert "MEMORY_MCP_MAX_K" in capsys.readouterr().err
    assert not (tmp_path / "copy").exists()


async def test_the_copy_holds_the_corpus_files_and_no_result_file(
    tmp_path: Path, qa_env: None
) -> None:
    source = await finished(tmp_path)
    assert await copy(source, tmp_path / "copy", "--k", "5") == 0
    assert files_of(tmp_path / "copy") == CORPUS_FILES
    manifest = manifest_of(tmp_path / "copy")
    assert manifest["settings"]["k"] == 5 and manifest["settings"]["maxChars"] == 8000
    assert set(manifest["from_run"]["files"]) == {
        "store/benchmark.db",
        "ingest.jsonl",
        "gold.jsonl",
    }
    hashes = manifest["from_run"]["files"]
    store = (source / "store" / "benchmark.db").read_bytes()
    assert hashes["store/benchmark.db"] == hashlib.sha256(store).hexdigest()


async def test_the_copy_takes_the_log_and_index_files_and_the_private_files_but_no_other(
    tmp_path: Path, qa_env: None
) -> None:
    source = await finished(tmp_path)
    for name in ("store/benchmark.db-wal", "store/benchmark.db-shm", "resume.key"):
        (source / name).write_bytes(name.encode())
    (source / "preflight.json").write_text("{}", encoding="utf-8")
    (source / "errors.jsonl").write_text("", encoding="utf-8")
    (source / "store" / "notes.txt").write_text("not a store file", encoding="utf-8")
    assert await copy(source, tmp_path / "copy") == 0
    assert files_of(tmp_path / "copy") == WITH_EXTRAS
    assert (
        tmp_path / "copy" / "store" / "benchmark.db-wal"
    ).read_bytes() == b"store/benchmark.db-wal"
    assert "resume.key" not in manifest_of(tmp_path / "copy")["from_run"]["files"]


async def test_the_source_stays_as_it_was(tmp_path: Path, qa_env: None) -> None:
    source = await finished(tmp_path)
    before = fingerprint(source)
    assert await copy(source, tmp_path / "copy", "--k", "5") == 0
    assert fingerprint(source) == before


async def test_a_second_arm_of_the_copy_answers_the_same_questions_from_its_own_store(
    tmp_path: Path, qa_env: None
) -> None:
    source = await finished(tmp_path)
    before = fingerprint(source)
    target = tmp_path / "copy"
    assert await copy(source, target, "--k", "2") == 0
    assert await finish_copy(target, "--k", "2") == 0
    assert recall_rows(target).keys() == recall_rows(source).keys()
    delivered = sum(r["deliveredCount"] for r in recall_rows(target).values())
    assert delivered < sum(r["deliveredCount"] for r in recall_rows(source).values())
    assert (target / "DONE").exists() and _summary(target)["delivery"]["arm"]["k"] == 2
    assert fingerprint(source) == before
    assert manifest_of(target)["from_run"]["files"]["ingest.jsonl"] == (
        hashlib.sha256((source / "ingest.jsonl").read_bytes()).hexdigest()
    )


@needs_numpy
async def test_a_copy_can_run_the_on_arm_over_the_corpus_of_an_off_arm(
    gate: Path, tmp_path: Path
) -> None:
    source = await finished(tmp_path)
    target = tmp_path / "on"
    assert await copy(source, target, "--selection", "on", "--packer-mode", "density") == 0
    assert manifest_of(target)["settings"]["selection"] == {
        "mode": "on",
        "artifactSha256": gate.stem,
    }
    assert await finish_copy(target, "--selection", "on", "--packer-mode", "density") == 0
    assert recall_rows(target).keys() == recall_rows(source).keys()
    assert all(r["selectionApplied"] for r in recall_rows(target).values())
    assert all(r["selectionApplied"] is None for r in recall_rows(source).values())
    assert rows_of(source, "ingest") == rows_of(target, "ingest")


async def test_the_copy_may_differ_only_in_the_allowed_settings(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    source = await finished(tmp_path)
    capsys.readouterr()
    assert await copy(source, tmp_path / "seed", "--seed", "7") == 1
    assert "the setting 'settings.seed' differs from the source run" in capsys.readouterr().err
    assert await copy(source, tmp_path / "bench", bench="longmemeval") == 1
    assert "differs from the source run" in capsys.readouterr().err
    assert not (tmp_path / "seed").exists() and not (tmp_path / "bench").exists()


async def test_a_source_run_made_before_image_captions_is_refused(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    source = await finished(tmp_path)
    path = source / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    del manifest["settings"]["captions"]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    capsys.readouterr()
    assert await copy(source, tmp_path / "old") == 1
    error = capsys.readouterr().err
    assert "has no image captions" in error and "ingest the dataset again" in error
    assert not (tmp_path / "old").exists()
    manifest["settings"]["captions"] = True
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert await copy(source, tmp_path / "new") == 0


async def test_a_run_without_a_done_file_is_refused(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "partial"
    assert await _qa(*_smoke_args(source, "locomo", *OPTIONS, "--stages", "ingest")) == 0
    assert await copy(source, tmp_path / "copy") == 1
    assert "the run has no DONE file" in capsys.readouterr().err
    assert not (tmp_path / "copy").exists()


async def test_a_run_with_an_incomplete_ingest_is_refused(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    source = await finished(tmp_path)
    first = (source / "ingest.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)[0]
    (source / "ingest.jsonl").write_text(first, encoding="utf-8")
    assert await copy(source, tmp_path / "copy") == 1
    assert "the ingest holds 1 cases and the plan holds 2" in capsys.readouterr().err
    assert not (tmp_path / "copy").exists()


async def test_a_directory_that_is_not_a_run_is_refused(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "plain").mkdir()
    assert await copy(tmp_path / "plain", tmp_path / "copy") == 1
    assert "this is not a run directory" in capsys.readouterr().err
    assert await copy(tmp_path / "absent", tmp_path / "copy") == 1
    assert not (tmp_path / "copy").exists() and not (tmp_path / "absent").exists()


async def test_a_run_with_no_store_is_refused(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    source = await finished(tmp_path)
    bare = tmp_path / "bare"
    shutil.copytree(source, bare, ignore=shutil.ignore_patterns("store"))
    assert await copy(bare, tmp_path / "copy") == 1
    assert "the source run has no store/benchmark.db" in capsys.readouterr().err


async def test_a_run_that_another_runner_holds_is_refused(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    source = await finished(tmp_path)
    with _qa_store.RunDir(source):
        assert await copy(source, tmp_path / "copy") == 1
    assert "another run holds this run directory" in capsys.readouterr().err
    assert not (tmp_path / "copy").exists()


@pytest.mark.parametrize("kind", ["file", "directory with a file"])
async def test_a_target_that_is_not_new_and_empty_is_refused_before_any_copy(
    tmp_path: Path,
    qa_env: None,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    source = await finished(tmp_path)
    target = tmp_path / "taken"
    monkeypatch.setattr(_qa_arms, "_copy", lambda *_: pytest.fail("a file was copied"))
    if kind == "file":
        target.write_text("x", encoding="utf-8")
    else:
        target.mkdir()
        (target / "other.txt").write_text("x", encoding="utf-8")
    before = fingerprint(tmp_path) if target.is_dir() else None
    assert await copy(source, target) == 1
    assert "must be new and empty" in capsys.readouterr().err
    assert before is None or fingerprint(tmp_path) == before


async def test_an_empty_target_directory_is_accepted(tmp_path: Path, qa_env: None) -> None:
    source = await finished(tmp_path)
    (tmp_path / "ready").mkdir()
    assert await copy(source, tmp_path / "ready") == 0
    assert files_of(tmp_path / "ready") == CORPUS_FILES


async def test_the_copy_is_built_aside_and_appears_in_one_step(
    tmp_path: Path, qa_env: None
) -> None:
    source = await finished(tmp_path)
    target, seen = tmp_path / "copy", {}

    def manifest_for(run: _qa_store.RunDir, stored: Any) -> dict[str, Any]:
        seen["target_exists"] = target.exists()
        seen["aside"] = sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".copy"))
        seen["files"] = files_of(run.root)
        return dict(stored)

    _qa_arms.derive(
        source,
        target,
        case_ids=list(_qa_store.load_rows(source / "ingest.jsonl")),
        manifest_for=manifest_for,
    )
    assert seen["target_exists"] is False and len(seen["aside"]) == 1
    assert seen["files"] == set()
    assert files_of(target) == CORPUS_FILES
    assert target.is_dir() and not [p for p in tmp_path.iterdir() if p.name.startswith(".copy")]


async def test_a_failed_copy_leaves_neither_the_target_nor_the_work_directory(
    tmp_path: Path, qa_env: None
) -> None:
    source = await finished(tmp_path)
    before = fingerprint(source)

    def manifest_for(run: _qa_store.RunDir, stored: Any) -> dict[str, Any]:
        raise qa_bench.RunRefused("stop")

    ids = list(_qa_store.load_rows(source / "ingest.jsonl"))
    with pytest.raises(qa_bench.RunRefused):
        _qa_arms.derive(source, tmp_path / "copy", case_ids=ids, manifest_for=manifest_for)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["source"]
    assert fingerprint(source) == before


async def test_a_target_filled_during_the_copy_is_refused_and_not_overwritten(
    tmp_path: Path, qa_env: None
) -> None:
    source = await finished(tmp_path)
    target = tmp_path / "copy"

    def manifest_for(run: _qa_store.RunDir, stored: Any) -> dict[str, Any]:
        target.mkdir()
        (target / "mine.txt").write_text("keep", encoding="utf-8")
        return dict(stored)

    ids = list(_qa_store.load_rows(source / "ingest.jsonl"))
    with pytest.raises(_qa_store.StoreError, match="must be new and empty"):
        _qa_arms.derive(source, target, case_ids=ids, manifest_for=manifest_for)
    assert files_of(target) == {"mine.txt"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["copy", "source"]


async def test_from_run_needs_out(tmp_path: Path, qa_env: None) -> None:
    with pytest.raises(SystemExit):
        await _qa("--benchmark", "locomo", "--smoke", "--from-run", str(tmp_path))


# --- --grid ----------------------------------------------------------------------------------


def test_the_cells_run_each_count_with_each_selector_and_the_open_cell_last() -> None:
    names = [c.name for c in _qa_arms.cells(("off", "on"), (10, 25, 50, None))]
    assert names == ["off-k10", "on-k10", "off-k25", "on-k25", "off-k50", "on-k50", "on-knone"]
    assert [c.name for c in _qa_arms.cells(("on", "off"), (25, 10))] == [
        "on-k25",
        "off-k25",
        "on-k10",
        "off-k10",
    ]
    assert _qa_arms.cells(("off",), (None,)) == []


def test_the_grid_options_are_checked() -> None:
    parser = qa_bench._parser()
    args = parser.parse_args(["--grid", "--grid-selector", "on,off", "--grid-k", "5,none"])
    assert args.grid_selector == ("on", "off") and args.grid_k == (5, None)
    defaults = parser.parse_args([])
    assert defaults.grid_selector is None and defaults.grid_k is None
    for option, value in [
        ("--grid-selector", "off,off"),
        ("--grid-selector", "maybe"),
        ("--grid-k", "10,10"),
        ("--grid-k", "0"),
    ]:
        with pytest.raises(SystemExit):
            parser.parse_args([option, value])


def test_the_command_of_a_cell_leaves_out_the_grid_options_and_the_directory() -> None:
    argv = [
        "--grid",
        "--out",
        "d",
        "--grid-k=10,25",
        "--max-chars",
        "8000",
        "--grid-selector",
        "on",
    ]
    assert _qa_arms.base_argv([*argv, "--yes"]) == ["--max-chars", "8000", "--yes"]
    assert _qa_arms.given(["--k=3", "--yes"], "--k", "--selection") == ["--k"]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (("--k", "5"), "--grid sets --k"),
        (("--selection", "on"), "--grid sets --selection"),
        (("--stages", "ingest"), "--grid sets --stages"),
        (("--resume",), "leave out --from-run and --resume"),
        (("--grid-selector", "off", "--grid-k", "none"), "--grid-k none needs the on selector"),
    ],
)
def test_a_grid_refuses_what_a_cell_sets_for_itself(
    tmp_path: Path,
    qa_env: None,
    capsys: pytest.CaptureFixture[str],
    extra: tuple[str, ...],
    message: str,
) -> None:
    argv = _smoke_args(
        tmp_path / "grid", "locomo", "--grid", "--packer-mode", "density", *OPTIONS, *extra
    )
    with pytest.raises(SystemExit):
        qa_bench.main(argv)
    assert message in capsys.readouterr().err
    assert not (tmp_path / "grid").exists()


def test_a_grid_needs_one_character_budget(tmp_path: Path, qa_env: None) -> None:
    with pytest.raises(SystemExit):
        qa_bench.main(_smoke_args(tmp_path / "grid", "locomo", "--grid"))


async def test_the_estimate_of_a_grid_makes_no_model_call(
    tmp_path: Path, endpoint_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    stub, out = CountingStub(), tmp_path / "grid"
    argv = _real_args(
        out, _locomo_file(tmp_path), "--grid", "--packer-mode", "density", *OPTIONS, "--estimate"
    )
    options = {"transport": httpx.MockTransport(stub), "sleep": FakeTime().sleep}
    assert await _qa(*argv, "--grid-k", "10,25,50,none", client_options=options) == 0
    printed = capsys.readouterr().out
    lines = [line.split()[0] for line in printed.splitlines() if line.startswith(("master", "o"))]
    assert lines == [
        "master",
        "off-k10",
        "on-k10",
        "off-k25",
        "on-k25",
        "off-k50",
        "on-k50",
        "on-knone",
    ]
    assert "upper bound for the on cells and may undercount the off cells" in printed
    assert "150 when k is none" in printed
    assert stub.requests == 0 and not out.exists()


async def test_a_grid_without_a_token_ceiling_is_refused_after_the_table(
    tmp_path: Path, endpoint_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    stub, out = CountingStub(), tmp_path / "grid"
    argv = _real_args(out, _locomo_file(tmp_path), "--grid", *OPTIONS, "--grid-selector", "off")
    options = {"transport": httpx.MockTransport(stub), "sleep": FakeTime().sleep}
    assert await _qa(*argv, client_options=options) == 1
    error = capsys.readouterr().err
    assert "grid estimate" in error and error.index("grid estimate") < error.index("error:")
    assert "--grid needs --max-total-tokens" in error
    assert stub.requests == 0 and not out.exists()


def in_process(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, Any] | None = None
) -> list[list[str]]:
    """Run each step of a grid in this process. ``_qa`` resets the process state before each one."""
    steps: list[list[str]] = []

    async def step(argv: Any) -> int:
        steps.append(list(argv))
        return await _qa(*argv, client_options=options or {})

    monkeypatch.setattr(qa_bench, "_run_step", step)
    return steps


def target_of(step: list[str]) -> str:
    return Path(step[step.index("--out") + 1]).name


async def test_a_grid_with_a_ceiling_names_the_worst_case_and_runs_the_cells(
    tmp_path: Path,
    endpoint_env: None,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub, out = CountingStub(), tmp_path / "grid"
    in_process(monkeypatch, {"transport": httpx.MockTransport(stub), "sleep": FakeTime().sleep})
    argv = _real_args(out, _locomo_file(tmp_path), "--grid", *OPTIONS)
    argv += ["--grid-selector", "off", "--grid-k", "3,6", "--rpm", "100000"]
    assert await _qa(*argv, "--max-total-tokens", "100000") == 0
    assert "worst case for the cells: 2 x 100,000 = 200,000 tokens" in capsys.readouterr().err
    assert stub.requests == 2 * 2 * 8
    for name in ("off-k3", "off-k6"):
        manifest = manifest_of(out / name)
        assert manifest["throughput"]["max_total_tokens"] == 100000


async def test_each_step_of_a_grid_runs_in_a_process_of_its_own(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "grid"
    argv = _smoke_args(out, "locomo", "--grid", *OPTIONS, "--grid-selector", "off", "--grid-k", "2")
    assert await _qa(*argv) == 0
    assert (out / "off-k2" / "DONE").exists() and (out / "master" / "DONE").exists()
    stores = {out / name / "store" / "benchmark.db" for name in ("master", "off-k2")}
    assert all(path.is_file() for path in stores)
    master_before = hashlib.sha256((out / "master/store/benchmark.db").read_bytes()).hexdigest()
    assert manifest_of(out / "off-k2")["from_run"]["files"]["store/benchmark.db"] == master_before


@needs_numpy
async def test_a_grid_runs_the_cells_in_order_over_one_corpus(
    gate: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    steps = in_process(monkeypatch)
    out = tmp_path / "grid"
    assert (
        await _qa(
            *_smoke_args(
                out,
                "locomo",
                "--grid",
                "--packer-mode",
                "density",
                *OPTIONS,
                "--grid-k",
                "2,4,none",
            )
        )
        == 0
    )
    cells = ["off-k2", "on-k2", "off-k4", "on-k4", "on-knone"]
    assert [target_of(s) for s in steps if "--from-run" in s] == cells
    assert [target_of(s) for s in steps] == ["master", *(c for c in cells for _ in (0, 1))]
    assert steps[0][steps[0].index("--stages") + 1] == "ingest"
    assert all(s[s.index("--stages") + 1] == _qa_arms.CELL_STAGES for s in steps[2::2])
    report = json.loads((out / "grid.json").read_text())
    assert [(c["cell"], c["state"]) for c in report["cells"]] == [(c, "done") for c in cells]
    assert all(Path(c["path"]) == out / c["cell"] for c in report["cells"])
    printed = capsys.readouterr().out
    assert all(c in printed for c in cells)
    assert len({frozenset(recall_rows(out / name)) for name in cells}) == 1
    hashes = {manifest_of(out / c)["from_run"]["files"]["store/benchmark.db"] for c in cells}
    master = hashlib.sha256((out / "master/store/benchmark.db").read_bytes()).hexdigest()
    assert hashes == {master}
    for name in cells:
        arm = _summary(out / name)["delivery"]["arm"]
        assert arm["selection"] == name.split("-")[0] and arm["maxChars"] == 8000
        assert arm["k"] == (None if name.endswith("none") else int(name.split("k")[-1]))
        assert (out / name / "DONE").exists()
    assert (out / "master" / "DONE").exists() and not (out / "master" / "recall.jsonl").exists()


@needs_numpy
async def test_a_cell_that_fails_does_not_stop_the_others(
    gate: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "grid"

    async def step(argv: Any) -> int:
        if target_of(list(argv)) == "off-k4" and "--from-run" in argv:
            raise RuntimeError("the copy failed")
        return await _qa(*argv)

    monkeypatch.setattr(qa_bench, "_run_step", step)
    assert (
        await _qa(
            *_smoke_args(
                out, "locomo", "--grid", "--packer-mode", "density", *OPTIONS, "--grid-k", "2,4"
            )
        )
        == 1
    )
    report = {c["cell"]: c["state"] for c in json.loads((out / "grid.json").read_text())["cells"]}
    assert report == {
        "off-k2": "done",
        "on-k2": "done",
        "off-k4": "failed: RuntimeError",
        "on-k4": "done",
    }
    assert "stopped with an unexpected error" in capsys.readouterr().err
    assert not (out / "off-k4").exists() and (out / "on-k4" / "DONE").exists()


@needs_numpy
async def test_a_cell_that_does_not_apply_the_gate_fails_and_the_off_cells_finish(
    gate: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def no_probe(*, smoke: bool) -> None:
        return None

    in_process(monkeypatch)
    monkeypatch.setattr(_qa_selection, "probe", no_probe)
    monkeypatch.setattr(ls, "current_embedder_model", lambda: "another-model")
    out = tmp_path / "grid"
    assert (
        await _qa(
            *_smoke_args(
                out, "locomo", "--grid", "--packer-mode", "density", *OPTIONS, "--grid-k", "2,4"
            )
        )
        == 1
    )
    report = {c["cell"]: c["state"] for c in json.loads((out / "grid.json").read_text())["cells"]}
    assert report == {
        "off-k2": "done",
        "on-k2": "failed: see the messages above",
        "off-k4": "done",
        "on-k4": "failed: see the messages above",
    }
    assert "the gate did not apply" in capsys.readouterr().err
    assert (out / "off-k4" / "DONE").exists() and not (out / "on-k4" / "DONE").exists()


async def test_a_corpus_that_does_not_finish_stops_the_cells_and_names_each_state(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def step(argv: Any) -> int:
        return 1

    monkeypatch.setattr(qa_bench, "_run_step", step)
    out = tmp_path / "grid"
    argv = _smoke_args(out, "locomo", "--grid", *OPTIONS, "--grid-selector", "off", "--grid-k", "2")
    assert await _qa(*argv) == 1
    cells = json.loads((out / "grid.json").read_text())["cells"]
    assert [(c["cell"], c["state"]) for c in cells] == [("off-k2", "not started")]


async def test_the_same_grid_command_resumes_and_skips_the_finished_cells(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = in_process(monkeypatch)
    out = tmp_path / "grid"
    argv = _smoke_args(
        out, "locomo", "--grid", *OPTIONS, "--grid-selector", "off", "--grid-k", "2,4"
    )
    assert await _qa(*argv) == 0
    done = fingerprint(out / "off-k2")
    steps.clear()
    assert await _qa(*argv) == 0
    assert [target_of(s) for s in steps] == ["master"]
    assert fingerprint(out / "off-k2") == done


@pytest.mark.parametrize("option", ["--grid-k", "--grid-selector"])
def test_the_grid_options_are_refused_without_grid(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str], option: str
) -> None:
    value = "10" if option == "--grid-k" else "off"
    with pytest.raises(SystemExit):
        qa_bench.main(_smoke_args(tmp_path / "run", "locomo", option, value))
    assert "--grid-selector and --grid-k need --grid" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize(
    "option", [["--grid"], ["--from-run", "somewhere"], ["--from", "somewhere"]]
)
def test_the_runner_refuses_grid_and_from_run_when_the_shell_script_started_it(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    option: list[str],
) -> None:
    monkeypatch.setenv("MEMTRUNK_QA_VIA_SHELL", "1")
    with pytest.raises(SystemExit):
        qa_bench.main(_smoke_args(tmp_path / "run", "locomo", *OPTIONS, *option))
    assert "run them directly (MEMTRUNK_QA_VIA_SHELL is set)" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


async def test_a_finished_cell_keeps_its_state_when_the_corpus_step_of_a_rerun_fails(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "grid"
    argv = _smoke_args(
        out, "locomo", "--grid", *OPTIONS, "--grid-selector", "off", "--grid-k", "2,4"
    )
    in_process(monkeypatch)
    assert await _qa(*argv) == 0

    async def failing(_argv: Any) -> int:
        return 1

    monkeypatch.setattr(qa_bench, "_run_step", failing)
    assert await _qa(*argv) == 0
    cells = {c["cell"]: c for c in json.loads((out / "grid.json").read_text())["cells"]}
    assert cells["off-k2"]["state"] == "done" and cells["off-k2"]["path"] == str(out / "off-k2")
    assert cells["off-k4"]["state"] == "done"


# --- the files that the copy makes ------------------------------------------------------------


def modes_of(root: Path) -> dict[str, int]:
    return {
        name: path.stat().st_mode & 0o777
        for name in CORPUS_FILES | {"resume.key", "preflight.json"}
        if name != "manifest.json" and (path := root / name).is_file()
    }


@pytest.mark.parametrize("umask", [0o000, 0o077])
async def test_a_copied_file_never_has_a_wider_mode_than_its_source(
    tmp_path: Path, qa_env: None, umask: int
) -> None:
    source = await finished(tmp_path)
    (source / "resume.key").write_bytes(b"key")
    (source / "preflight.json").write_text("{}", encoding="utf-8")
    wanted = {"resume.key": 0o600, "store/benchmark.db": 0o600, "ingest.jsonl": 0o644}
    wanted |= {"gold.jsonl": 0o640, "preflight.json": 0o600}
    for name, mode in wanted.items():
        (source / name).chmod(mode)
    previous = os.umask(umask)
    try:
        assert await copy(source, tmp_path / "copy") == 0
    finally:
        os.umask(previous)
    copied = modes_of(tmp_path / "copy")
    assert copied.keys() == wanted.keys()
    for name, mode in wanted.items():
        assert copied[name] == mode & ~umask


# --- paths that contain each other ------------------------------------------------------------


async def test_a_target_inside_the_source_is_refused_before_any_write(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    source = await finished(tmp_path)
    before = fingerprint(source)
    assert await copy(source, source / "inner") == 1
    assert "must not contain each other" in capsys.readouterr().err
    assert fingerprint(source) == before and not (source / "inner").exists()
    assert sorted(p.name for p in source.iterdir() if p.name.startswith(".")) == [".lock"]


async def test_a_source_inside_the_target_is_refused_before_any_write(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    source = await finished(tmp_path, "nest/source")
    before = fingerprint(tmp_path)
    assert await copy(source, tmp_path / "nest") == 1
    assert "must not contain each other" in capsys.readouterr().err
    assert fingerprint(tmp_path) == before


async def test_a_link_or_a_dotdot_path_cannot_hide_the_overlap(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    source = await finished(tmp_path)
    link = tmp_path / "link"
    link.symlink_to(source, target_is_directory=True)
    before = fingerprint(source)
    assert await copy(link, source / "inner") == 1
    assert await copy(source, link / "inner") == 1
    assert (
        await copy(source, Path(os.path.join(tmp_path, "other", os.pardir, "source", "inner"))) == 1
    )
    assert capsys.readouterr().err.count("must not contain each other") == 3
    assert fingerprint(source) == before


# --- a store with a write-ahead log -----------------------------------------------------------


def _rows(path: Path) -> tuple[list[tuple[int, str]], str]:
    with sqlite3.connect(path) as connection:
        rows = connection.execute("SELECT id, body FROM t ORDER BY id").fetchall()
        check = connection.execute("PRAGMA integrity_check").fetchone()[0]
    connection.close()
    return rows, check


@pytest.mark.parametrize("unfinished", [False, True])
def test_a_copy_of_a_store_with_a_log_file_opens_with_the_committed_rows(
    tmp_path: Path, unfinished: bool
) -> None:
    source = tmp_path / "source"
    (source / "store").mkdir(parents=True)
    (source / "ingest.jsonl").write_text("", encoding="utf-8")
    database = source / "store" / "benchmark.db"
    writer = sqlite3.connect(database, isolation_level=None)
    other = sqlite3.connect(database, isolation_level=None)
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, body TEXT)")
        writer.execute("BEGIN")
        writer.executemany("INSERT INTO t VALUES (?, ?)", [(i, "x" * 400) for i in range(300)])
        writer.execute("COMMIT")
        committed = (source / "store" / "benchmark.db-wal").stat().st_size
        assert committed > 0
        if unfinished:
            other.execute("PRAGMA cache_size=5")
            other.execute("BEGIN")
            other.executemany(
                "INSERT INTO t VALUES (?, ?)", [(1000 + i, "y" * 900) for i in range(3000)]
            )
            assert (source / "store" / "benchmark.db-wal").stat().st_size > committed
        reference = writer.execute("SELECT id, body FROM t ORDER BY id").fetchall()
        before = fingerprint(source)

        copy_root = tmp_path / "copy"
        copy_root.mkdir()
        _qa_arms._copy_corpus(source, copy_root)
        without_log = tmp_path / "without"
        (without_log / "store").mkdir(parents=True)
        _qa_arms._copy(database, without_log / "store" / "benchmark.db")
        assert fingerprint(source) == before
    finally:
        other.close()
        writer.close()
    assert {"store/benchmark.db-wal", "store/benchmark.db-shm"} <= files_of(copy_root)
    rows, check = _rows(copy_root / "store" / "benchmark.db")
    assert rows == reference and len(rows) == 300 and check == "ok"
    assert _count(without_log / "store" / "benchmark.db") < 300


def _count(path: Path) -> int:
    with sqlite3.connect(path) as connection:
        try:
            return int(connection.execute("SELECT count(*) FROM t").fetchone()[0])
        except sqlite3.OperationalError:
            return 0
    connection.close()


# --- --only-gate-differs --------------------------------------------------------------------


def test_a_twin_may_differ_in_the_gate_and_in_the_identity_of_the_run_only() -> None:
    stored = {
        "questions": 7,
        "settings": {"k": 150, "selection": {"mode": "on", "artifactSha256": "a"}},
        "timing": {"started_at": "x"},
        "write_path": {"mode": "raw", "summarizerCalls": 0},
        "corpus_result": {"cases": 7},
        "reader": {"prompt_version": 3, "effort": None},
    }
    twin = {
        "questions": 7,
        "settings": {"k": 150},
        "timing": {"started_at": "y"},
        "from_run": {"runId": "source"},
        "reader": {"prompt_version": 3, "effort": None},
    }
    assert _qa_arms.twin_differences(stored, twin) == []


def test_a_twin_names_every_setting_that_differs() -> None:
    stored = {"settings": {"k": 5, "maxChars": 8000}, "reader": {"prompt_version": 2}}
    twin = {
        "settings": {"k": 150, "maxChars": 8000, "injectionMaxChars": 24000},
        "reader": {"prompt_version": 3, "effort": "low"},
    }
    assert _qa_arms.twin_differences(stored, twin) == [
        "reader.effort",
        "reader.prompt_version",
        "settings.injectionMaxChars",
        "settings.k",
    ]


async def test_a_twin_of_a_source_with_the_same_settings_names_its_source(
    tmp_path: Path, qa_env: None
) -> None:
    source = await finished(tmp_path)
    assert await copy(source, tmp_path / "twin", "--only-gate-differs", "--selection", "off") == 0
    origin = manifest_of(tmp_path / "twin")["from_run"]
    assert origin["runId"] == "source"
    digest = hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest()
    assert origin["manifestSha256"] == digest
    assert set(origin["files"]) >= {"store/benchmark.db", "ingest.jsonl"}


async def test_a_twin_is_refused_when_the_source_used_other_settings(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    source = await finished(tmp_path, "source", "--k", "5", "--reader-prompt", "v2")
    capsys.readouterr()
    assert await copy(source, tmp_path / "twin", "--only-gate-differs") == 1
    error = capsys.readouterr().err
    assert "differs from the source run in" in error
    assert "reader.prompt_version" in error and "settings.k" in error
    assert not (tmp_path / "twin").exists()
    assert await copy(source, tmp_path / "plain") == 0


async def test_the_twin_option_needs_a_source_run(tmp_path: Path, qa_env: None) -> None:
    with pytest.raises(SystemExit):
        await _qa(*_smoke_args(tmp_path / "run", "locomo", "--only-gate-differs"))


# --- the write path of a twin source --------------------------------------------------------


def test_the_write_path_of_a_twin_source_must_be_raw_and_without_calls() -> None:
    clean = {"mode": "raw", "summarizerCalls": 0}
    assert _qa_arms.twin_write_path_problem({"write_path": clean}, "raw") is None
    assert "summarizerCalls is 2" in str(
        _qa_arms.twin_write_path_problem({"write_path": clean | {"summarizerCalls": 2}}, "raw")
    )
    assert "summarizerCalls is None" in str(_qa_arms.twin_write_path_problem({}, "raw"))
    for not_a_count in (False, 0.0, "0"):
        assert _qa_arms.twin_write_path_problem(
            {"write_path": clean | {"summarizerCalls": not_a_count}}, "raw"
        ), not_a_count
    assert "summarizerCalls is None" in str(
        _qa_arms.twin_write_path_problem({"write_path": {"mode": "raw"}}, "raw")
    )
    assert "'llm', the mode of the new run is 'raw'" in str(
        _qa_arms.twin_write_path_problem({"write_path": clean | {"mode": "llm"}}, "raw")
    )


async def test_a_twin_is_refused_when_its_source_made_summarizer_calls(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    source = await finished(tmp_path)
    stored = manifest_of(source)
    assert stored["write_path"]["summarizerCalls"] == 0
    for change, wording in (
        ({"summarizerCalls": 3}, "summarizerCalls is 3"),
        ({"mode": "llm"}, "the write path mode of the source run is 'llm'"),
    ):
        edited = tmp_path / f"source-{wording[-4:]}"
        shutil.copytree(source, edited)
        (edited / "manifest.json").write_text(
            json.dumps(stored | {"write_path": stored["write_path"] | change}), encoding="utf-8"
        )
        capsys.readouterr()
        assert await copy(edited, tmp_path / f"twin-{edited.name}", "--only-gate-differs") == 1
        assert wording in capsys.readouterr().err
        assert not (tmp_path / f"twin-{edited.name}").exists()
    assert await copy(source, tmp_path / "plain-twin", "--only-gate-differs") == 0


# --- the recall deadline of a twin ------------------------------------------------------------


def test_a_twin_has_the_deadline_of_its_source_when_the_source_recorded_one() -> None:
    old = {"settings": {"k": 5}, "recall_deadline": {"effective_ms": 60000, "shipped_ms": 6000}}
    same = {"settings": {"k": 5}, "recall_deadline": {"effective_ms": 60000, "shipped_ms": 6000}}
    assert _qa_arms.twin_differences(old, same) == []
    shorter = {"settings": {"k": 5}, "recall_deadline": {"effective_ms": 6000, "shipped_ms": 6000}}
    assert _qa_arms.twin_differences(old, shorter) == ["recall_deadline.effective_ms"]


def test_a_source_that_did_not_record_the_deadline_does_not_block_a_twin() -> None:
    source = {"settings": {"k": 5}}
    twin = {"settings": {"k": 5}, "recall_deadline": {"effective_ms": 6000, "shipped_ms": 6000}}
    assert _qa_arms.twin_differences(source, twin) == []
    assert _qa_arms.twin_differences(source, twin | {"settings": {"k": 9}}) == ["settings.k"]


# --- a source from before the recall deadline field ------------------------------------------


def without_deadline(source: Path) -> Path:
    """A finished run as an older runner wrote it: a manifest without ``recall_deadline``."""
    path = source / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest.pop("recall_deadline") == {"effective_ms": 6000, "shipped_ms": 6000}
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return source


async def test_a_twin_of_a_source_without_the_deadline_field_is_accepted(
    tmp_path: Path, qa_env: None
) -> None:
    source = without_deadline(await finished(tmp_path))
    assert await copy(source, tmp_path / "twin", "--only-gate-differs", "--selection", "off") == 0
    assert "recall_deadline" in manifest_of(tmp_path / "twin")


async def test_an_arm_of_a_source_without_the_deadline_field_is_accepted(
    tmp_path: Path, qa_env: None
) -> None:
    source = without_deadline(await finished(tmp_path))
    assert await copy(source, tmp_path / "arm", "--k", "8") == 0


async def test_a_source_with_another_deadline_is_refused_for_a_twin_and_for_an_arm(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MEMORY_RECALL_DEADLINE_MS", "60000")
    reset_settings_caches()
    source = await finished(tmp_path)
    assert manifest_of(source)["recall_deadline"] == {"effective_ms": 60000, "shipped_ms": 6000}
    monkeypatch.delenv("MEMORY_RECALL_DEADLINE_MS")
    reset_settings_caches()
    capsys.readouterr()
    for name, extra in (("twin", ("--only-gate-differs",)), ("arm", ("--k", "8"))):
        assert await copy(source, tmp_path / name, *extra) == 1
        assert "recall_deadline.effective_ms" in capsys.readouterr().err
        assert not (tmp_path / name).exists()
    monkeypatch.setenv("MEMORY_RECALL_DEADLINE_MS", "60000")
    reset_settings_caches()
    assert await copy(source, tmp_path / "same", "--only-gate-differs") == 0
