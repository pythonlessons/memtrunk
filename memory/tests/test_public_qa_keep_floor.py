"""The keep floor of the public QA runner: ``--keep-floor`` and the manifest key.

The chat endpoint runs over ``httpx.MockTransport``. No test sleeps and no test makes a network
call.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import _qa_arms, _qa_selection, qa_bench  # noqa: E402
from memtrunk_memory.injection import injection  # noqa: E402

from tests.selection_stub import needs_numpy  # noqa: E402
from tests.settings_support import reset_settings_caches  # noqa: E402
from tests.test_public_qa_arms import copy, finish_copy, finished  # noqa: E402
from tests.test_public_qa_reader_prompt import qa_env  # noqa: E402
from tests.test_public_qa_runner import _qa, _smoke_args  # noqa: E402
from tests.test_public_qa_selection import gate, manifest_of, recall_rows  # noqa: E402

__all__ = ["gate", "qa_env"]
KEY = "selectionKeepFloor"
ENV = "MEMORY_SELECTION_KEEP_FLOOR"
FLAG = "--keep-floor"
ON = ("--selection", "on", "--packer-mode", "density", "--max-chars", "8000")


@pytest.fixture(autouse=True)
def fresh_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The flag sets a value on the cached settings, so no test may leave that cache behind."""
    monkeypatch.delenv(ENV, raising=False)
    reset_settings_caches()
    yield
    reset_settings_caches()


@needs_numpy
async def test_an_arm_copy_with_the_flag_records_the_floor_and_the_source_does_not(
    gate: Path, tmp_path: Path
) -> None:
    source = await finished(tmp_path)
    assert KEY not in manifest_of(source)["settings"]
    assert await copy(source, tmp_path / "copy", *ON, FLAG, "30") == 0
    assert manifest_of(tmp_path / "copy")["settings"][KEY] == 30
    assert KEY not in manifest_of(source)["settings"]


@needs_numpy
async def test_a_run_with_the_gate_names_no_floor_unless_the_floor_is_set_above_zero(
    gate: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = await finished(tmp_path)
    assert await copy(source, tmp_path / "default", *ON) == 0
    assert KEY not in manifest_of(tmp_path / "default")["settings"]
    monkeypatch.setenv(ENV, "0")
    reset_settings_caches()
    assert await copy(source, tmp_path / "zero", *ON) == 0
    assert KEY not in manifest_of(tmp_path / "zero")["settings"]
    monkeypatch.setenv(ENV, "30")
    reset_settings_caches()
    assert await copy(source, tmp_path / "thirty", *ON) == 0
    assert manifest_of(tmp_path / "thirty")["settings"][KEY] == 30


@needs_numpy
async def test_the_environment_variable_is_recorded_like_the_flag(
    gate: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = await finished(tmp_path)
    monkeypatch.setenv(ENV, "25")
    reset_settings_caches()
    assert await copy(source, tmp_path / "env", *ON) == 0
    assert manifest_of(tmp_path / "env")["settings"][KEY] == 25


@needs_numpy
async def test_a_resume_with_another_value_is_refused_and_with_the_same_one_goes_on(
    gate: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = await finished(tmp_path)
    target = tmp_path / "copy"
    assert await copy(source, target, *ON, FLAG, "30") == 0
    capsys.readouterr()
    assert await finish_copy(target, *ON, FLAG, "40") == 1
    assert (
        f"the setting 'settings.{KEY}' differs from the stored run: set {ENV} to the value of "
        "the stored run"
    ) in capsys.readouterr().err
    assert await finish_copy(target, *ON, FLAG, "30") == 0


@needs_numpy
async def test_the_floor_delivers_more_rows_than_the_gate_alone_and_never_fills_an_empty_gate(
    gate: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV, "0")
    reset_settings_caches()
    plain, floored = tmp_path / "plain", tmp_path / "floored"
    assert await _qa(*_smoke_args(plain, "locomo", *ON)) == 0
    assert await _qa(*_smoke_args(floored, "locomo", *ON, FLAG, "3")) == 0
    before, after = recall_rows(plain), recall_rows(floored)
    assert before.keys() == after.keys()
    for question, row in after.items():
        kept = before[question]["keptCount"]
        assert row["keptCount"] == (0 if kept == 0 else max(kept, min(3, row["poolSize"])))
    assert any(after[q]["keptCount"] > before[q]["keptCount"] for q in after)
    assert any(before[q]["keptCount"] == 0 for q in before)
    assert all(
        after[q]["selectionReason"] == "gate_empty" for q in after if before[q]["keptCount"] == 0
    )


def test_the_flag_takes_a_whole_number_of_at_least_one() -> None:
    parser = qa_bench._parser()
    assert parser.parse_args([FLAG, "30"]).keep_floor == 30
    assert parser.parse_args([]).keep_floor is None
    with pytest.raises(SystemExit):
        parser.parse_args([FLAG, "0"])


def test_an_arm_copy_may_differ_in_the_floor_and_a_twin_may_not() -> None:
    assert KEY in _qa_arms.ALLOWED_SETTINGS
    assert _qa_selection.RECALL_SETTING_KEYS["memory_selection_keep_floor"] == KEY
    stored = {"settings": {"k": 5}}
    twin = {"settings": {"k": 5, KEY: 30}}
    assert _qa_arms.twin_differences(stored, twin) == [f"settings.{KEY}"]


def test_the_help_text_names_the_flag_and_the_setting() -> None:
    text = " ".join(qa_bench._parser().format_help().split())
    assert FLAG in text and ENV in text and KEY in text


def test_the_apply_step_sets_the_floor_and_none_leaves_the_environment_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _qa_selection.apply_keep_floor(None)
    assert injection.effective_selection_keep_floor() == 0
    _qa_selection.apply_keep_floor(40)
    assert injection.effective_selection_keep_floor() == 40
    reset_settings_caches()
    monkeypatch.setenv(ENV, "25")
    _qa_selection.apply_keep_floor(None)
    assert injection.effective_selection_keep_floor() == 25


async def _smoke(tmp_path: Path, *extra: str) -> int:
    return await _qa(*_smoke_args(tmp_path / "run", "locomo", *extra))


async def test_the_runner_refuses_the_flag_without_the_gate(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        await _smoke(tmp_path, FLAG, "30")
    assert "the keep floor needs --selection on" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


async def test_the_runner_refuses_the_environment_variable_without_the_gate(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(ENV, "30")
    with pytest.raises(SystemExit):
        await _smoke(tmp_path)
    assert "the keep floor needs --selection on" in capsys.readouterr().err


@pytest.mark.parametrize("value", [None, "0", ""])
async def test_the_runner_runs_without_the_gate_when_no_floor_is_set(
    value: str | None, tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    if value is not None:
        monkeypatch.setenv(ENV, value)
    assert await _smoke(tmp_path) == 0
