"""The selection arm of the public QA runner: the options, the preflight, the records and the guard.

The gate is the stand-in artifact of ``tests/selection_stub.py``. The recall function is wrapped so
that it fills the query vector that a real embedder would give, and the stored vectors come from a
seeded function. The chat endpoint runs over ``httpx.MockTransport``, and no test sleeps.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_memory import hooks_cli  # noqa: E402
from memtrunk_memory.injection import local_selection as ls  # noqa: E402
from memtrunk_memory.injection import recall_injection as ri  # noqa: E402
from memtrunk_memory.shared import extensions  # noqa: E402
from memtrunk_memory.shared import selection_artifact as art  # noqa: E402
from memtrunk_benchmarks import _common, _qa_selection, qa_bench  # noqa: E402
from tests.qa_stub import reset_process_state  # noqa: E402
from tests.selection_stub import needs_numpy  # noqa: E402
from tests.settings_support import reset_settings_caches  # noqa: E402
from tests.test_local_selection import _install, _vector  # noqa: E402
from tests.test_public_qa_runner import (  # noqa: E402
    BASE_URL,
    JUDGE,
    KEY,
    READER,
    FakeTime,
    Stub,
    _client_options,
    _locomo_file,
    _qa,
    _real_args,
    _smoke_args,
    _summary,
)

GOLDEN = Path(__file__).parent / "fixtures" / "qa_base_run_smoke.json"
OLD_SETTINGS = {"smoke", "k", "seed", "limit", "include_adversarial", "model_mismatch"}
DELIVERY_FIELDS = {
    "poolSize",
    "keptCount",
    "deliveredCount",
    "scorerMs",
    "selectionReason",
    "selectionApplied",
    "formattedChars",
    "readerChars",
    "deliveredIds",
    "goldTotal",
    "goldKept",
    "deliveredNotGold",
    "deliveredUnmapped",
}


@pytest.fixture
def qa_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(art, "bundled_directory", lambda: tmp_path / "no-package-data")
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


def query_vector(text: str) -> list[float]:
    return _vector(sum(map(ord, text)) % 11)


def install_gate(cache: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An installed and registered artifact, a recall that fills the query vector, seeded vectors."""
    cache.mkdir()
    artifact = _install(cache, monkeypatch)
    real_recall = ri.recall

    async def recall(*args: Any, **kwargs: Any) -> Any:
        rows = await real_recall(*args, **kwargs)
        if "query_vector_out" in kwargs:
            kwargs["query_vector_out"][:] = query_vector(kwargs.get("query") or args[1])
        return rows

    async def fetch(_sessionmaker: Any, *, user_id: str, ids: list[int]) -> dict[int, list[float]]:
        return {row_id: _vector(100 + row_id) for row_id in ids}

    monkeypatch.setattr(ri, "recall", recall)
    monkeypatch.setattr(ls, "current_embedder_model", lambda: art.ENCODER_NAME)
    monkeypatch.setattr(ls, "fetch_owner_vectors", fetch)
    monkeypatch.setattr(ls, "get_memory_sessionmaker", lambda: None)
    return artifact


@pytest.fixture
def gate(tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch) -> Path:
    return install_gate(tmp_path / "cache", monkeypatch)


def rows_of(run: Path, stage: str) -> list[dict[str, Any]]:
    path = run / f"{stage}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def recall_rows(run: Path) -> dict[str, dict[str, Any]]:
    return {row["id"]: row for row in rows_of(run, "recall")}


def without(mapping: dict[str, Any], *names: str) -> dict[str, Any]:
    return {key: value for key, value in mapping.items() if key not in names}


def manifest_of(run: Path) -> dict[str, Any]:
    return json.loads((run / "manifest.json").read_text(encoding="utf-8"))


def keep_the_old_recall_depth(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Name the old budget, the old per-session cap and the old fusion constant, and return the
    option for the old k."""
    monkeypatch.setenv("MEMORY_INJECTION_MAX_CHARS", "8000")
    monkeypatch.setenv("MEMORY_MAX_PER_SESSION", "3")
    monkeypatch.setenv("MEMORY_FUSION_RRF_K", "60")
    return ["--k", "10"]


# --- a run that uses none of the new options stays as it was ----------------------------------


async def test_a_run_with_the_old_recall_depth_writes_the_rows_and_manifest_of_the_base_commit(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    out = tmp_path / "run"
    old_k = keep_the_old_recall_depth(monkeypatch)
    assert await _qa(*_smoke_args(out, "locomo", "--yes", *old_k, "--reader-prompt", "v2")) == 0
    measures = {
        "recall": ("timings", "recallMs", "denseSkipped", "rerankFailed"),
        "read": ("ms", "attempts", "wait_ms"),
        "judge": ("verdict", "ms", "attempts", "wait_ms"),
    }
    for stage in ("recall", "read"):
        assert [without(row, *measures[stage]) for row in rows_of(out, stage)] == golden[stage]
    assert [without(row, *measures["judge"]) for row in rows_of(out, "judge")] == golden["judge"]
    manifest = manifest_of(out)
    manifest["judge"] = {
        k: v for k, v in manifest["judge"].items() if k in golden["manifest"]["judge"]
    }
    assert manifest["settings"].pop("captions") is True
    assert manifest.pop("write_path")["mode"] == "raw"
    assert manifest.pop("embedding_cache")["mode"] == "single-text"
    assert manifest.pop("recall_deadline") == {"effective_ms": 6000, "shipped_ms": 6000}
    assert without(manifest, "versions", "timing") == golden["manifest"]
    assert set(manifest["settings"]) == OLD_SETTINGS
    assert not (out / "gold.jsonl").exists()
    assert "delivery" not in _summary(out)


async def test_a_manifest_of_the_base_commit_with_the_caption_setting_is_accepted_on_resume(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    first = tmp_path / "first"
    old_k = keep_the_old_recall_depth(monkeypatch)
    assert await _qa(*_smoke_args(first, "locomo", "--yes", *old_k, "--reader-prompt", "v2")) == 0
    current = manifest_of(first)
    base = {**golden["manifest"], "versions": current["versions"], "timing": current["timing"]}
    base["judge"] = current["judge"]
    base["settings"] = {**base["settings"], "captions": True}
    resumed = tmp_path / "resumed"
    resumed.mkdir()
    (resumed / "manifest.json").write_text(json.dumps(base), encoding="utf-8")
    argv = _smoke_args(resumed, "locomo", "--yes", *old_k, "--reader-prompt", "v2")
    argv += ["--resume", "--stages", "ingest"]
    assert await _qa(*argv) == 0
    assert set(manifest_of(resumed)["settings"]) == OLD_SETTINGS | {"captions"}


async def test_a_run_with_no_option_records_the_recall_depth_of_the_local_engine(
    tmp_path: Path, qa_env: None
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo", "--yes")) == 0
    settings = manifest_of(out)["settings"]
    assert (
        settings["k"],
        settings["injectionMaxChars"],
        settings["maxPerSession"],
        settings["fusionRrfK"],
    ) == (150, 24000, 0, 10)
    assert set(settings) == OLD_SETTINGS | {
        "captions",
        "injectionMaxChars",
        "maxPerSession",
        "fusionRrfK",
    }


async def test_the_fusion_constant_is_in_the_manifest_only_when_it_differs_from_the_class(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_INJECTION_MAX_CHARS", "8000")
    monkeypatch.setenv("MEMORY_MAX_PER_SESSION", "3")
    explicit_sixty, rule, explicit_ten = (tmp_path / name for name in ("sixty", "rule", "ten"))
    monkeypatch.setenv("MEMORY_FUSION_RRF_K", "60")
    assert await _qa(*_smoke_args(explicit_sixty, "locomo", "--k", "10")) == 0
    monkeypatch.delenv("MEMORY_FUSION_RRF_K")
    assert await _qa(*_smoke_args(rule, "locomo", "--k", "10")) == 0
    monkeypatch.setenv("MEMORY_FUSION_RRF_K", "25")
    assert await _qa(*_smoke_args(explicit_ten, "locomo", "--k", "10")) == 0
    assert set(manifest_of(explicit_sixty)["settings"]) == OLD_SETTINGS | {"captions"}
    assert manifest_of(rule)["settings"]["fusionRrfK"] == 10
    assert manifest_of(explicit_ten)["settings"]["fusionRrfK"] == 25
    assert (
        without(manifest_of(rule)["settings"], "fusionRrfK")
        == manifest_of(explicit_sixty)["settings"]
    )


async def test_an_explicit_character_budget_run_writes_the_settings_that_it_wrote_before(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    old_k = keep_the_old_recall_depth(monkeypatch)
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo", "--max-chars", "8000", *old_k)) == 0
    settings = manifest_of(out)["settings"]
    assert set(settings) == OLD_SETTINGS | {"captions", "maxChars"}
    assert (settings["k"], settings["maxChars"]) == (10, 8000)


async def test_a_resume_names_the_recall_default_that_differs_from_the_stored_run(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    old_k = keep_the_old_recall_depth(monkeypatch)
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo", *old_k)) == 0
    monkeypatch.delenv("MEMORY_INJECTION_MAX_CHARS")
    capsys.readouterr()
    assert await _qa(*_smoke_args(out, "locomo", *old_k, "--resume")) == 1
    assert (
        "--resume: the setting 'settings.injectionMaxChars' differs from the stored run: "
        "set MEMORY_INJECTION_MAX_CHARS to the value of the stored run"
    ) in capsys.readouterr().err
    monkeypatch.setenv("MEMORY_INJECTION_MAX_CHARS", "8000")
    monkeypatch.delenv("MEMORY_FUSION_RRF_K")
    assert await _qa(*_smoke_args(out, "locomo", *old_k, "--resume")) == 1
    assert (
        "--resume: the setting 'settings.fusionRrfK' differs from the stored run: "
        "set MEMORY_FUSION_RRF_K to the value of the stored run"
    ) in capsys.readouterr().err


# --- the options -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("option", "value"),
    [("--max-chars", "199"), ("--max-chars", "8001"), ("--max-chars", "x"), ("--k", "0")]
    + [("--k", "-3"), ("--k", "all"), ("--selection", "maybe")],
)
def test_a_bad_option_value_is_refused(option: str, value: str) -> None:
    with pytest.raises(SystemExit):
        qa_bench._parser().parse_args(["--smoke", option, value])


@pytest.mark.parametrize("value", ["200", "8000"])
def test_the_ends_of_the_character_range_are_accepted(value: str) -> None:
    assert qa_bench._parser().parse_args(["--max-chars", value]).max_chars == int(value)


def _nothing_ran(out: Path) -> bool:
    return not out.exists() or not any(out.glob("*.jsonl"))


@pytest.mark.parametrize("value", ["151", "200"])
async def test_a_k_above_the_tool_maximum_is_refused_before_any_stage(
    value: str, tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo", "--yes", "--k", value)) == 1
    error = capsys.readouterr().err
    assert "MEMORY_MCP_MAX_K" in error and "150" in error and f"--k {value}" in error
    assert _nothing_ran(out)


async def test_a_grid_k_above_the_tool_maximum_is_refused_before_any_stage(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "grid"
    argv = _smoke_args(
        out,
        "locomo",
        "--grid",
        "--packer-mode",
        "density",
        "--max-chars",
        "8000",
        "--grid-k",
        "10,200",
    )
    assert await _qa(*argv) == 1
    error = capsys.readouterr().err
    assert "MEMORY_MCP_MAX_K" in error and "--grid-k 200" in error and "150" in error
    assert _nothing_ran(out)


async def test_a_raised_tool_maximum_lets_a_larger_k_run(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_MCP_MAX_K", "200")
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo", "--yes", "--k", "200")) == 0
    assert manifest_of(out)["settings"]["k"] == 200


async def test_a_lowered_tool_maximum_refuses_the_default_k(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MEMORY_MCP_MAX_K", "20")
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo", "--yes")) == 1
    error = capsys.readouterr().err
    assert "MEMORY_MCP_MAX_K" in error and "--k 150" in error and "20" in error
    assert _nothing_ran(out)


def test_the_estimate_assumes_the_runner_k_when_no_ceiling_is_set() -> None:
    assert _qa_selection.estimate_k(None) == _qa_selection.QA_RECALL_K == 150
    assert _qa_selection.estimate_k(7) == 7


def test_k_defaults_to_the_local_engine_k_and_none_removes_the_ceiling() -> None:
    parser = qa_bench._parser()
    assert parser.parse_args([]).k == 150 and parser.parse_args(["--k", "none"]).k is None
    assert parser.parse_args(["--k", "25"]).k == 25


def test_the_default_of_the_runner_does_not_change_the_recall_depth_of_the_other_benchmarks() -> (
    None
):
    assert _common.RECALL_K == 10


async def test_k_none_is_refused_with_selection_off(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        await _qa(*_smoke_args(tmp_path / "run", "locomo", "--k", "none"))
    assert "--k none needs --selection on" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_the_recall_arguments_leave_out_what_is_not_set() -> None:
    plain = _qa_selection.recall_arguments("q", k=10, max_chars=None)
    assert plain == {"query": "q", "project": plain["project"], "k": 10}
    assert _qa_selection.recall_arguments("q", k=None, max_chars=None).keys() == {
        "query",
        "project",
    }
    assert _qa_selection.recall_arguments("q", k=5, max_chars=900)["max_chars"] == 900


# --- the delivery fields on an arm that has no gate -------------------------------------------


async def test_the_gold_fields_of_a_locomo_run_follow_the_evidence_turns(
    tmp_path: Path, qa_env: None
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo", "--max-chars", "8000")) == 0
    rows = recall_rows(out)
    row = rows["locomo-smoke-1#2"]
    assert DELIVERY_FIELDS <= row.keys()
    assert row["deliveredIds"] == [4, 8, 5, 6, 7, 9] and row["deliveredCount"] == 6
    assert (row["goldTotal"], row["goldKept"]) == (2, 2)
    assert (row["deliveredNotGold"], row["deliveredUnmapped"]) == (4, 0)
    other = rows["locomo-smoke-2#1"]
    assert (other["deliveredCount"], other["goldTotal"], other["goldKept"]) == (4, 1, 1)
    assert other["deliveredNotGold"] == 3
    for gate_field in ("poolSize", "keptCount", "scorerMs", "selectionReason", "selectionApplied"):
        assert all(r[gate_field] is None for r in rows.values())
    gold = {r["id"].split("~")[0]: r["refs"] for r in rows_of(out, "gold")}
    assert gold["locomo-smoke-1"]["6"] == "D2:2" and gold["locomo-smoke-2"]["16"] == "D2:3"
    assert {gold["locomo-smoke-2"][str(i)] for i in rows["locomo-smoke-2#2"]["deliveredIds"]} >= {
        "D1:3",
        "D2:2",
    }


async def test_the_gold_fields_of_a_longmemeval_run_follow_the_answer_sessions(
    tmp_path: Path, qa_env: None
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "longmemeval", "--max-chars", "8000")) == 0
    rows = recall_rows(out)
    update = rows["longmemeval-smoke-ku#0"]
    assert update["deliveredIds"] == [51, 53]
    assert (update["goldTotal"], update["goldKept"], update["deliveredNotGold"]) == (1, 1, 1)
    sessions = rows["longmemeval-smoke-ms#0"]
    assert (sessions["goldTotal"], sessions["goldKept"], sessions["deliveredNotGold"]) == (2, 2, 0)
    abstain = rows["longmemeval-smoke-unanswerable_abs#0"]
    assert (abstain["goldTotal"], abstain["goldKept"], abstain["deliveredCount"]) == (0, 0, 0)


def test_an_item_with_no_mapping_counts_as_unmapped_and_not_as_gold() -> None:
    items = [{"id": 1}, {"id": 2}, {"id": 99}]
    fields = _qa_selection.delivery_fields(
        items,
        None,
        gold=frozenset({"D1:1", "D1:9"}),
        refs={"1": "D1:1", "2": "D1:2"},
        formatted_chars=10,
        reader_chars=7,
    )
    assert fields["deliveredIds"] == [1, 2, 99] and fields["deliveredCount"] == 3
    assert (fields["goldTotal"], fields["goldKept"]) == (2, 1)
    assert (fields["deliveredNotGold"], fields["deliveredUnmapped"]) == (1, 1)


async def test_a_character_budget_shortens_what_the_reader_sees(
    tmp_path: Path, qa_env: None
) -> None:
    wide, narrow = tmp_path / "wide", tmp_path / "narrow"
    assert await _qa(*_smoke_args(wide, "locomo", "--max-chars", "8000")) == 0
    assert await _qa(*_smoke_args(narrow, "locomo", "--max-chars", "200")) == 0
    before, after = recall_rows(wide), recall_rows(narrow)
    assert all(after[i]["readerChars"] <= before[i]["readerChars"] for i in before)
    assert any(after[i]["deliveredCount"] < before[i]["deliveredCount"] for i in before)
    assert manifest_of(narrow)["settings"]["maxChars"] == 200


# --- the on arm ------------------------------------------------------------------------------


@needs_numpy
async def test_the_on_arm_records_what_the_gate_kept_and_what_was_delivered(
    gate: Path, tmp_path: Path
) -> None:
    out = tmp_path / "on"
    assert (
        await _qa(
            *_smoke_args(
                out,
                "locomo",
                "--selection",
                "on",
                "--packer-mode",
                "density",
                "--max-chars",
                "8000",
            )
        )
        == 0
    )
    rows = list(recall_rows(out).values())
    assert all(DELIVERY_FIELDS <= row.keys() for row in rows)
    assert len({row["keptCount"] for row in rows}) >= 3
    assert all(row["selectionApplied"] is True and row["poolSize"] >= 1 for row in rows)
    for row in rows:
        assert row["deliveredCount"] == len(row["deliveredIds"]) == len(row["memories"])
        assert row["deliveredCount"] <= row["keptCount"]
        lines, _ = qa_bench.render_memories(row["memories"])
        assert row["readerChars"] == len("\n".join(lines))
        assert (row["keptCount"] == 0) == (row["selectionReason"] == "gate_empty")
    assert {row["selectionReason"] for row in rows} == {None, "gate_empty"}
    settings = manifest_of(out)["settings"]
    assert settings["selection"] == {"mode": "on", "artifactSha256": gate.stem}
    assert settings["maxChars"] == 8000 and settings["k"] == 150


@needs_numpy
async def test_the_summary_of_an_on_arm_adds_the_delivery_numbers_and_keeps_the_old_keys(
    gate: Path, tmp_path: Path
) -> None:
    out, base = tmp_path / "on", tmp_path / "base"
    assert (
        await _qa(
            *_smoke_args(
                out,
                "locomo",
                "--selection",
                "on",
                "--packer-mode",
                "density",
                "--max-chars",
                "8000",
            )
        )
        == 0
    )
    assert await _qa(*_smoke_args(base, "locomo")) == 0
    summary = _summary(out)
    delivery = summary.pop("delivery")
    assert summary.keys() == _summary(base).keys()
    assert summary["overall"].keys() == _summary(base)["overall"].keys()
    assert delivery["arm"] == {
        "selection": "on",
        "artifactSha256": gate.stem,
        "k": 150,
        "maxChars": 8000,
    }
    overall = delivery["overall"]
    assert overall["questions"] == 8 and overall["reasons"] == {"applied": 4, "gate_empty": 4}
    assert overall["gate_kept_nothing_share"] == 0.5
    for name in ("keptCount", "deliveredCount", "readerChars"):
        assert overall[name].keys() == {"mean", "median", "p10", "p90"}
    assert overall["scorer_ms"].keys() == {"p50", "p95"}
    assert set(delivery["by_category"]) == set(summary["by_category"])


@needs_numpy
async def test_k_none_lets_the_gate_and_the_budget_decide(gate: Path, tmp_path: Path) -> None:
    capped, open_ended = tmp_path / "capped", tmp_path / "open"
    assert (
        await _qa(
            *_smoke_args(
                capped, "locomo", "--selection", "on", "--packer-mode", "density", "--k", "1"
            )
        )
        == 0
    )
    argv = _smoke_args(
        open_ended, "locomo", "--selection", "on", "--packer-mode", "density", "--k", "none"
    )
    assert await _qa(*argv) == 0
    assert max(r["deliveredCount"] for r in recall_rows(capped).values()) == 1
    assert max(r["deliveredCount"] for r in recall_rows(open_ended).values()) > 1
    assert manifest_of(open_ended)["settings"]["k"] is None
    assert _summary(open_ended)["delivery"]["arm"]["k"] is None


@needs_numpy
async def test_the_off_arm_stays_off_when_the_environment_turns_the_gate_on(
    gate: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_LOCAL_SELECTION", "on")
    out = tmp_path / "off"
    assert await _qa(*_smoke_args(out, "locomo", "--max-chars", "8000")) == 0
    assert all(row["selectionApplied"] is None for row in recall_rows(out).values())
    assert "selection" not in manifest_of(out)["settings"]


# --- the preflight ---------------------------------------------------------------------------


async def _refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], *extra: str
) -> tuple[str, Stub, Path]:
    stub, out = Stub(), tmp_path / "run"
    argv = _real_args(
        out, _locomo_file(tmp_path), "--selection", "on", "--packer-mode", "density", *extra
    )
    assert await _qa(*argv, client_options=_client_options(stub, FakeTime())) == 1
    return capsys.readouterr().err, stub, out


def _no_call(stub: Stub, out: Path) -> bool:
    return not any(stub.prompts.values()) and not (out / "recall.jsonl").exists()


async def test_selection_on_is_refused_when_no_artifact_is_installed(
    tmp_path: Path, endpoint_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    error, stub, out = await _refused(tmp_path, capsys)
    assert "needs the selection artifact" in error and "Install the package again" in error
    assert "not decided yet" not in error
    assert "http" not in error and _no_call(stub, out)


@needs_numpy
async def test_selection_on_is_refused_when_the_hash_is_not_registered(
    gate: Path,
    tmp_path: Path,
    endpoint_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(art, "SELECTION_ARTIFACTS", {"0" * 64: 1})
    error, stub, out = await _refused(tmp_path, capsys)
    assert "needs the selection artifact" in error and "Install the package again" in error
    assert _no_call(stub, out)


@needs_numpy
async def test_selection_on_is_refused_when_numpy_is_missing(
    gate: Path,
    tmp_path: Path,
    endpoint_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setitem(sys.modules, "numpy", None)
    error, stub, out = await _refused(tmp_path, capsys)
    assert "needs numpy" in error and "memtrunk-memory[local]" in error
    assert _no_call(stub, out)


@needs_numpy
async def test_selection_on_is_refused_when_the_probe_recall_does_not_use_the_gate(
    gate: Path,
    tmp_path: Path,
    endpoint_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(ls, "current_embedder_model", lambda: "another-model")
    error, stub, out = await _refused(tmp_path, capsys)
    assert "a probe recall did not use the gate (reason: no_plan)" in error
    assert "needs the local embedder" in error and "memtrunk-memory[local]" in error
    assert _no_call(stub, out)


@needs_numpy
async def test_a_stage_without_recall_checks_the_artifact_but_makes_no_probe(
    gate: Path, tmp_path: Path, endpoint_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ls, "current_embedder_model", lambda: "another-model")
    argv = _real_args(
        tmp_path / "run", _locomo_file(tmp_path), "--selection", "on", "--packer-mode", "density"
    )
    assert await _qa(*argv, "--stages", "ingest", client_options={}) == 0


def test_the_installed_artifact_is_named_by_its_hash(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert hooks_cli.installed_selection_artifact() is None
    path = _install(tmp_path, monkeypatch)
    assert hooks_cli.installed_selection_artifact() == path.stem
    monkeypatch.setattr(art, "SELECTION_ARTIFACTS", {})
    assert hooks_cli.installed_selection_artifact() is None


# --- the stage record guard ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "selection", "refused"),
    [
        ("off", None, False),
        ("off", {"applied": True, "pool": 3, "kept": 1, "reason": None}, True),
        ("on", None, True),
        ("on", {"applied": True, "pool": 3, "kept": 0, "reason": "gate_empty"}, False),
        ("on", {"applied": True, "pool": 3, "kept": 2, "reason": None}, False),
        ("on", {"applied": False, "pool": 0, "kept": 0, "reason": "refused"}, False),
        ("on", {"applied": False, "pool": 4, "kept": 0, "reason": "refused"}, True),
        ("on", {"applied": False, "pool": 4, "kept": 0, "reason": "error"}, True),
        ("on", {"applied": False, "pool": 4, "kept": 0, "reason": "deadline"}, True),
        ("on", {"applied": False, "pool": 0, "kept": 0, "reason": "no_plan"}, True),
    ],
)
def test_the_guard_accepts_only_rows_of_the_path_that_the_arm_names(
    mode: str, selection: dict[str, Any] | None, refused: bool
) -> None:
    if not refused:
        _qa_selection.check_selection("q#1", selection, mode)
        return
    with pytest.raises(_qa_selection.SelectionRefused, match="q#1"):
        _qa_selection.check_selection("q#1", selection, mode)


@needs_numpy
async def test_a_recall_that_falls_back_to_the_control_rows_stops_the_run(
    gate: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def no_probe(*, smoke: bool) -> None:
        return None

    monkeypatch.setattr(_qa_selection, "probe", no_probe)
    monkeypatch.setattr(ls, "current_embedder_model", lambda: "another-model")
    out = tmp_path / "run"
    assert (
        await _qa(*_smoke_args(out, "locomo", "--selection", "on", "--packer-mode", "density")) == 1
    )
    assert "the gate did not apply (reason 'no_plan')" in capsys.readouterr().err
    assert not (out / "recall.jsonl").exists() or not rows_of(out, "recall")


# --- resume ----------------------------------------------------------------------------------


@needs_numpy
@pytest.mark.parametrize(
    ("first", "second", "name"),
    [
        ((), ("--max-chars", "4000"), "settings.maxChars"),
        (("--max-chars", "8000"), (), "settings.maxChars"),
        (("--max-chars", "8000"), ("--max-chars", "4000"), "settings.maxChars"),
        ((), ("--k", "5"), "settings.k"),
        ((), ("--selection", "on", "--packer-mode", "density"), "settings.packerMode"),
        (("--selection", "on", "--packer-mode", "density"), (), "settings.packerMode"),
        (
            ("--selection", "on", "--packer-mode", "score"),
            ("--selection", "on", "--packer-mode", "density"),
            "settings.packerMode",
        ),
        (
            ("--selection", "on", "--packer-mode", "density"),
            ("--selection", "on", "--packer-mode", "density", "--k", "none"),
            "settings.k",
        ),
    ],
)
async def test_a_changed_selection_setting_is_refused_on_resume(
    gate: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    first: tuple[str, ...],
    second: tuple[str, ...],
    name: str,
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo", *first, "--stages", "ingest")) == 0
    capsys.readouterr()
    assert await _qa(*_smoke_args(out, "locomo", *second, "--resume")) == 1
    assert f"the setting {name!r} differs from the stored run" in capsys.readouterr().err


@needs_numpy
async def test_a_resume_with_the_same_selection_settings_finishes_the_run(
    gate: Path, tmp_path: Path
) -> None:
    out = tmp_path / "run"
    options = (
        "--selection",
        "on",
        "--packer-mode",
        "density",
        "--max-chars",
        "8000",
        "--k",
        "none",
    )
    assert await _qa(*_smoke_args(out, "locomo", *options, "--stages", "ingest,recall")) == 0
    assert await _qa(*_smoke_args(out, "locomo", *options, "--resume")) == 0
    assert (out / "DONE").exists()


async def test_a_stored_run_that_lacks_the_recall_deadline_resumes_and_stays_unrecorded(
    tmp_path: Path, qa_env: None
) -> None:
    first = tmp_path / "first"
    assert await _qa(*_smoke_args(first, "locomo", "--yes")) == 0
    stored = manifest_of(first)
    assert stored["recall_deadline"] == {"effective_ms": 6000, "shipped_ms": 6000}
    old = {k: v for k, v in stored.items() if k != "recall_deadline"}
    resumed = tmp_path / "resumed"
    resumed.mkdir()
    (resumed / "manifest.json").write_text(json.dumps(old), encoding="utf-8")
    argv = _smoke_args(resumed, "locomo", "--yes", "--resume", "--stages", "ingest")
    assert await _qa(*argv) == 0
    assert "recall_deadline" not in manifest_of(resumed)


async def test_a_resume_with_another_recall_deadline_is_refused(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first = tmp_path / "first"
    assert await _qa(*_smoke_args(first, "locomo", "--yes", "--stages", "ingest")) == 0
    monkeypatch.setenv("MEMORY_RECALL_DEADLINE_MS", "60000")
    reset_settings_caches()
    capsys.readouterr()
    argv = _smoke_args(first, "locomo", "--yes", "--resume", "--stages", "ingest")
    assert await _qa(*argv) == 1
    assert "the setting 'recall_deadline.effective_ms' differs" in capsys.readouterr().err
