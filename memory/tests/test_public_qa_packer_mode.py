"""The packer mode of the public QA runner: ``--packer-mode``, the manifest key and the render.

The chat endpoint runs over ``httpx.MockTransport``. No test sleeps and no test makes a network
call.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import _qa_arms, _qa_render, _qa_selection, qa_bench  # noqa: E402
from memtrunk_memory.injection import pack_density  # noqa: E402

from tests.selection_stub import needs_numpy  # noqa: E402
from tests.settings_support import reset_settings_caches  # noqa: E402
from tests.test_public_qa_arms import copy, finished, in_process  # noqa: E402
from tests.test_public_qa_reader_prompt import qa_env  # noqa: E402
from tests.test_public_qa_runner import _qa, _smoke_args  # noqa: E402
from tests.test_public_qa_selection import gate, manifest_of  # noqa: E402

__all__ = ["gate", "qa_env"]
KEY = "packerMode"
FLAG = "--packer-mode"
ON = ("--selection", "on", "--max-chars", "8000")


@pytest.fixture(autouse=True)
def fresh_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The flag sets a value on the cached settings, so no test may leave that cache behind."""
    monkeypatch.delenv("MEMORY_PACKER_MODE", raising=False)
    reset_settings_caches()
    yield
    reset_settings_caches()


async def _smoke(tmp_path: Path, *extra: str) -> int:
    return await _qa(*_smoke_args(tmp_path / "run", "locomo", *extra))


async def test_a_run_with_the_gate_on_needs_the_packer_mode(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        await _smoke(tmp_path, *ON)
    assert "--selection on needs --packer-mode score or density" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


async def test_the_environment_variable_does_not_replace_the_flag(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MEMORY_PACKER_MODE", "score")
    reset_settings_caches()
    with pytest.raises(SystemExit):
        await _smoke(tmp_path, *ON)
    assert "--selection on needs --packer-mode" in capsys.readouterr().err


@pytest.mark.parametrize("selection", [(), ("--selection", "off")])
async def test_the_flag_is_refused_without_the_gate(
    selection: tuple[str, ...],
    tmp_path: Path,
    qa_env: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        await _smoke(tmp_path, *selection, FLAG, "density")
    assert "--packer-mode needs --selection on" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


async def test_the_preflight_also_needs_the_packer_mode(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["--benchmark", "locomo", "--dataset", "x.json", "--out", str(tmp_path / "run")]
    with pytest.raises(SystemExit):
        await _qa(*argv, "--preflight", "--selection", "on")
    assert "--selection on needs --packer-mode" in capsys.readouterr().err


def test_the_flag_takes_one_of_the_two_modes() -> None:
    parser = qa_bench._parser()
    assert parser.parse_args([FLAG, "score"]).packer_mode == "score"
    assert parser.parse_args([FLAG, "density"]).packer_mode == "density"
    assert parser.parse_args([]).packer_mode is None
    with pytest.raises(SystemExit):
        parser.parse_args([FLAG, "random"])


def test_the_choices_are_the_modes_of_the_packer() -> None:
    assert set(_qa_selection.PACKER_MODES) == set(pack_density.PACKER_MODES)


@needs_numpy
@pytest.mark.parametrize("mode", ["score", "density"])
async def test_the_manifest_records_the_packer_mode_of_a_run_with_the_gate(
    mode: str, gate: Path, tmp_path: Path
) -> None:
    assert await _smoke(tmp_path, *ON, FLAG, mode) == 0
    assert manifest_of(tmp_path / "run")["settings"][KEY] == mode


@needs_numpy
async def test_the_manifest_of_a_run_without_the_gate_has_no_packer_mode(
    gate: Path, tmp_path: Path
) -> None:
    assert await _smoke(tmp_path) == 0
    assert KEY not in manifest_of(tmp_path / "run")["settings"]


@needs_numpy
async def test_the_flag_beats_the_environment_variable(
    gate: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_PACKER_MODE", "density")
    reset_settings_caches()
    assert await _smoke(tmp_path, *ON, FLAG, "score") == 0
    assert manifest_of(tmp_path / "run")["settings"][KEY] == "score"


@needs_numpy
async def test_an_arm_copy_may_differ_from_its_source_in_the_packer_mode(
    gate: Path, tmp_path: Path
) -> None:
    source = await finished(tmp_path)
    assert KEY not in manifest_of(source)["settings"]
    assert await copy(source, tmp_path / "score", *ON, FLAG, "score") == 0
    assert await copy(source, tmp_path / "density", *ON, FLAG, "density") == 0
    assert manifest_of(tmp_path / "score")["settings"][KEY] == "score"
    assert manifest_of(tmp_path / "density")["settings"][KEY] == "density"
    assert KEY not in manifest_of(source)["settings"]


@needs_numpy
async def test_a_copy_of_a_run_with_the_gate_may_change_the_packer_mode_under_only_gate_differs(
    gate: Path, tmp_path: Path
) -> None:
    source = tmp_path / "source"
    assert await _smoke(tmp_path, *ON, FLAG, "score") == 0
    (tmp_path / "run").rename(source)
    twin = ("--only-gate-differs", *ON, FLAG, "density")
    assert await copy(source, tmp_path / "twin", *twin) == 0
    assert manifest_of(tmp_path / "twin")["settings"][KEY] == "density"


def test_a_twin_may_differ_in_the_packer_mode_because_it_is_a_gate_setting() -> None:
    assert KEY in _qa_arms.ALLOWED_SETTINGS
    assert _qa_selection.RECALL_SETTING_KEYS["memory_packer_mode"] == KEY
    stored = {"settings": {"k": 5, KEY: "score", "selection": {"mode": "on"}}}
    twin = {"settings": {"k": 5, KEY: "density", "selection": {"mode": "on"}}}
    off = {"settings": {"k": 5}}
    assert _qa_arms.twin_differences(stored, twin) == []
    assert _qa_arms.twin_differences(stored, off) == []
    assert _qa_arms.twin_differences(stored, {"settings": {"k": 6, KEY: "density"}}) == [
        "settings.k"
    ]


async def test_a_resume_with_another_packer_mode_is_refused(
    gate: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo", *ON, FLAG, "score", "--stages", "ingest")) == 0
    capsys.readouterr()
    argv = _smoke_args(out, "locomo", *ON, FLAG, "density", "--resume")
    assert await _qa(*argv) == 1
    assert (
        f"the setting 'settings.{KEY}' differs from the stored run: set {FLAG} to the value of "
        "the stored run"
    ) in capsys.readouterr().err


def test_the_apply_step_sets_the_packer_mode_and_none_leaves_the_environment_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _qa_selection.apply_packer_mode("score")
    assert pack_density.effective_packer_mode() == "score"
    _qa_selection.apply_packer_mode("density")
    assert pack_density.effective_packer_mode() == "density"
    reset_settings_caches()
    monkeypatch.setenv("MEMORY_PACKER_MODE", "score")
    _qa_selection.apply_packer_mode(None)
    assert pack_density.effective_packer_mode() == "score"


@needs_numpy
@pytest.mark.parametrize("mode", ["score", "density"])
async def test_the_product_render_gets_the_pack_order_of_the_recall_result(
    mode: str, gate: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[bool] = []
    real = _qa_render.product_block

    def spy(*args: Any, **kwargs: Any) -> str:
        seen.append(kwargs["pack_order"])
        return real(*args, **kwargs)

    monkeypatch.setattr(_qa_render, "product_block", spy)
    assert await _smoke(tmp_path, *ON, FLAG, mode, "--render", "product") == 0
    assert seen
    assert set(seen) == ({True} if mode == "density" else {False})


async def test_a_run_without_the_gate_renders_in_the_order_of_the_rows(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[bool] = []
    real = _qa_render.product_block

    def spy(*args: Any, **kwargs: Any) -> str:
        seen.append(kwargs["pack_order"])
        return real(*args, **kwargs)

    monkeypatch.setattr(_qa_render, "product_block", spy)
    assert await _smoke(tmp_path, "--render", "product") == 0
    assert seen == [False] * len(seen) and seen


async def test_a_grid_passes_the_packer_mode_to_the_cells_with_the_gate_only(
    gate: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = in_process(monkeypatch)
    out = tmp_path / "grid"
    argv = _smoke_args(out, "locomo", "--grid", FLAG, "score", "--max-chars", "8000")
    assert await _qa(*argv, "--grid-k", "2") == 0
    assert manifest_of(out / "on-k2")["settings"][KEY] == "score"
    assert KEY not in manifest_of(out / "off-k2")["settings"]
    carrying = [step[step.index("--out") + 1].rsplit("/", 1)[-1] for step in steps if FLAG in step]
    assert carrying and set(carrying) == {"on-k2"}


async def test_a_grid_with_a_cell_that_has_the_gate_needs_the_packer_mode(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = _smoke_args(tmp_path / "grid", "locomo", "--grid", "--max-chars", "8000")
    with pytest.raises(SystemExit):
        await _qa(*argv)
    assert "--selection on needs --packer-mode" in capsys.readouterr().err


async def test_a_grid_with_the_gate_off_refuses_the_packer_mode(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = _smoke_args(
        tmp_path / "grid",
        "locomo",
        "--grid",
        FLAG,
        "score",
        "--max-chars",
        "8000",
        "--grid-selector",
        "off",
    )
    with pytest.raises(SystemExit):
        await _qa(*argv)
    assert "--packer-mode needs --selection on" in capsys.readouterr().err


def test_the_problem_of_a_packer_mode_names_the_run_that_breaks_the_rule() -> None:
    assert _qa_selection.packer_mode_problem("on", "score") is None
    assert _qa_selection.packer_mode_problem("off", None) is None
    assert _qa_selection.packer_mode_problem(None, None) is None
    assert "needs --packer-mode" in (_qa_selection.packer_mode_problem("on", None) or "")
    assert "needs --selection on" in (_qa_selection.packer_mode_problem("off", "score") or "")
    assert "needs --selection on" in (_qa_selection.packer_mode_problem(None, "density") or "")
