"""The exempt rows of the public QA runner: ``--row-exempt-rows`` and the manifest key.

The chat endpoint runs over ``httpx.MockTransport``. No test sleeps and no test makes a network
call.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import _qa_arms, _qa_selection, qa_bench  # noqa: E402
from memtrunk_memory.injection import injection  # noqa: E402

from tests.settings_support import reset_settings_caches  # noqa: E402
from tests.test_public_qa_arms import copy, finish_copy, finished  # noqa: E402
from tests.test_public_qa_reader_prompt import endpoint_env, qa_env  # noqa: E402
from tests.test_public_qa_render import PRODUCT  # noqa: E402
from tests.test_public_qa_row_excerpt import _prompts  # noqa: E402
from tests.test_public_qa_runner import _qa, _smoke_args  # noqa: E402
from tests.test_public_qa_selection import manifest_of  # noqa: E402

__all__ = ["endpoint_env", "qa_env"]
KEY = "injectionRowCapExemptRows"
ENV = "MEMORY_INJECTION_ROW_CAP_EXEMPT_ROWS"
CAP_ENV = "MEMORY_INJECTION_MAX_ROW_CHARS"
FLAG = "--row-exempt-rows"
CAP = ("--max-row-chars", "200")


@pytest.fixture(autouse=True)
def fresh_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The flag sets a value on the cached settings, so no test may leave that cache behind."""
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv(CAP_ENV, raising=False)
    reset_settings_caches()
    yield
    reset_settings_caches()


async def test_an_arm_copy_with_the_flag_records_the_count_and_the_source_does_not(
    tmp_path: Path, qa_env: None
) -> None:
    source = await finished(tmp_path)
    assert KEY not in manifest_of(source)["settings"]
    assert await copy(source, tmp_path / "copy", *PRODUCT, *CAP, FLAG, "3") == 0
    assert manifest_of(tmp_path / "copy")["settings"][KEY] == 3
    assert KEY not in manifest_of(source)["settings"]


async def test_a_run_without_the_flag_keeps_its_manifest_free_of_the_count(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = await finished(tmp_path)
    assert await copy(source, tmp_path / "plain", *PRODUCT, *CAP) == 0
    assert KEY not in manifest_of(tmp_path / "plain")["settings"]
    monkeypatch.setenv(ENV, "0")
    reset_settings_caches()
    assert await copy(source, tmp_path / "zero", *PRODUCT, *CAP) == 0
    assert manifest_of(tmp_path / "zero")["settings"] == manifest_of(tmp_path / "plain")["settings"]


async def test_the_environment_variable_is_recorded_like_the_flag(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = await finished(tmp_path)
    monkeypatch.setenv(ENV, "2")
    monkeypatch.setenv(CAP_ENV, "200")
    reset_settings_caches()
    assert await copy(source, tmp_path / "env", *PRODUCT) == 0
    assert manifest_of(tmp_path / "env")["settings"][KEY] == 2


async def test_a_resume_with_another_value_is_refused_and_with_the_same_one_goes_on(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    source = await finished(tmp_path)
    target = tmp_path / "copy"
    assert await copy(source, target, *PRODUCT, *CAP, FLAG, "3") == 0
    capsys.readouterr()
    assert await finish_copy(target, *PRODUCT, *CAP, FLAG, "2") == 1
    assert (
        f"the setting 'settings.{KEY}' differs from the stored run: set {ENV} to the value of "
        "the stored run"
    ) in capsys.readouterr().err
    assert await finish_copy(target, *PRODUCT, *CAP, FLAG, "3") == 0


def test_the_flag_takes_a_whole_number_of_at_least_one() -> None:
    parser = qa_bench._parser()
    assert parser.parse_args([FLAG, "3"]).row_exempt_rows == 3
    assert parser.parse_args([]).row_exempt_rows is None
    with pytest.raises(SystemExit):
        parser.parse_args([FLAG, "0"])


def test_an_arm_copy_may_differ_in_the_count_and_a_twin_may_not() -> None:
    assert KEY in _qa_arms.ALLOWED_SETTINGS
    assert _qa_selection.RECALL_SETTING_KEYS["memory_injection_row_cap_exempt_rows"] == KEY
    stored = {"settings": {"k": 5}}
    twin = {"settings": {"k": 5, KEY: 3}}
    assert _qa_arms.twin_differences(stored, twin) == [f"settings.{KEY}"]


def test_the_help_text_names_the_flag_and_the_setting() -> None:
    text = " ".join(qa_bench._parser().format_help().split())
    assert FLAG in text and ENV in text and KEY in text


def test_the_apply_step_sets_the_count_and_none_leaves_the_environment_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _qa_selection.apply_row_exempt_rows(None)
    assert injection.effective_injection_row_cap_exempt_rows() == 0
    _qa_selection.apply_row_exempt_rows(4)
    assert injection.effective_injection_row_cap_exempt_rows() == 4
    reset_settings_caches()
    monkeypatch.setenv(ENV, "2")
    _qa_selection.apply_row_exempt_rows(None)
    assert injection.effective_injection_row_cap_exempt_rows() == 2


def _long_lines(prompt: str) -> int:
    block = prompt.split("\n\nQuestion: ")[0]
    rows = re.findall(r"^\[[^\]]*\] \w+: (.*)$", block, flags=re.MULTILINE)
    return sum(len(row) > 200 for row in rows)


async def test_the_product_render_keeps_the_first_rows_whole_and_caps_the_others(
    tmp_path: Path, endpoint_env: None
) -> None:
    capped = await _prompts(tmp_path, "capped", *PRODUCT, *CAP)
    exempt = await _prompts(tmp_path, "exempt", *PRODUCT, *CAP, FLAG, "2")
    assert len(capped) == len(exempt) > 0
    assert sum(map(_long_lines, capped)) == 0
    assert all(_long_lines(prompt) <= 2 for prompt in exempt)
    assert any(_long_lines(prompt) == 2 for prompt in exempt)


async def test_the_product_render_stays_unchanged_with_a_zero_count(
    tmp_path: Path, endpoint_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    capped = await _prompts(tmp_path, "capped", *PRODUCT, *CAP)
    monkeypatch.setenv(ENV, "0")
    reset_settings_caches()
    assert await _prompts(tmp_path, "zero", *PRODUCT, *CAP) == capped


async def _smoke(tmp_path: Path, *extra: str) -> int:
    return await _qa(*_smoke_args(tmp_path / "run", "locomo", *extra))


@pytest.mark.parametrize(
    "extra", [(), ("--max-chars", "200"), ("--selection", "on", "--packer-mode", "density")]
)
async def test_the_reader_render_refuses_the_flag(
    extra: tuple[str, ...], tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        await _smoke(tmp_path, *extra, FLAG, "3")
    assert "the exempt rows need --render product" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


async def test_the_reader_render_refuses_the_environment_variable(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(ENV, "3")
    with pytest.raises(SystemExit):
        await _smoke(tmp_path, "--max-chars", "200")
    assert "the exempt rows need --render product" in capsys.readouterr().err


async def test_the_product_render_refuses_the_flag_without_a_row_cap(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        await _smoke(tmp_path, *PRODUCT, FLAG, "3")
    assert "the exempt rows need a row cap" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


async def test_the_product_render_refuses_the_environment_variable_without_a_row_cap(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(ENV, "3")
    with pytest.raises(SystemExit):
        await _smoke(tmp_path, *PRODUCT)
    assert "the exempt rows need a row cap" in capsys.readouterr().err


async def test_a_row_cap_from_the_environment_lets_the_flag_pass(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(CAP_ENV, "200")
    reset_settings_caches()
    assert await _smoke(tmp_path, *PRODUCT, FLAG, "3") == 0


@pytest.mark.parametrize("value", [None, "0", ""])
async def test_the_reader_render_runs_with_no_exempt_rows(
    value: str | None, tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    if value is not None:
        monkeypatch.setenv(ENV, value)
    assert await _smoke(tmp_path, "--max-chars", "200") == 0
