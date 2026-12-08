"""The per-row cap of the public QA runner: ``--max-row-chars`` and the manifest key.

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

from tests.settings_support import reset_settings_caches  # noqa: E402
from tests.test_public_qa_arms import copy, finish_copy, finished  # noqa: E402
from tests.test_public_qa_reader_prompt import endpoint_env, qa_env, real_run  # noqa: E402
from tests.test_public_qa_render import PRODUCT, ReplyStub  # noqa: E402
from tests.test_public_qa_runner import READER, _qa, _smoke_args  # noqa: E402
from tests.test_public_qa_selection import manifest_of  # noqa: E402

__all__ = ["endpoint_env", "qa_env"]
KEY = "injectionMaxRowChars"
ENV = "MEMORY_INJECTION_MAX_ROW_CHARS"
FLAG = "--max-row-chars"


@pytest.fixture(autouse=True)
def fresh_settings() -> Iterator[None]:
    """The flag sets a value on the cached settings, so no test may leave that cache behind."""
    reset_settings_caches()
    yield
    reset_settings_caches()


async def test_an_arm_copy_with_the_flag_records_the_cap_and_the_source_does_not(
    tmp_path: Path, qa_env: None
) -> None:
    source = await finished(tmp_path)
    assert KEY not in manifest_of(source)["settings"]
    assert await copy(source, tmp_path / "copy", *PRODUCT, FLAG, "1000") == 0
    assert manifest_of(tmp_path / "copy")["settings"][KEY] == 1000
    assert KEY not in manifest_of(source)["settings"]


async def test_a_run_without_the_flag_keeps_its_manifest_free_of_the_cap(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = await finished(tmp_path)
    assert await copy(source, tmp_path / "plain") == 0
    assert KEY not in manifest_of(tmp_path / "plain")["settings"]
    monkeypatch.setenv(ENV, "0")
    reset_settings_caches()
    assert await copy(source, tmp_path / "zero") == 0
    assert manifest_of(tmp_path / "zero")["settings"] == manifest_of(tmp_path / "plain")["settings"]


async def test_the_environment_variable_is_recorded_and_the_flag_wins_over_it(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = await finished(tmp_path)
    monkeypatch.setenv(ENV, "1500")
    reset_settings_caches()
    assert await copy(source, tmp_path / "env", *PRODUCT) == 0
    assert manifest_of(tmp_path / "env")["settings"][KEY] == 1500
    assert await copy(source, tmp_path / "flag", *PRODUCT, FLAG, "1000") == 0
    assert manifest_of(tmp_path / "flag")["settings"][KEY] == 1000


async def test_a_resume_with_another_row_cap_is_refused_and_with_the_same_one_goes_on(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    source = await finished(tmp_path)
    target = tmp_path / "copy"
    assert await copy(source, target, *PRODUCT, FLAG, "1000") == 0
    capsys.readouterr()
    assert await finish_copy(target, *PRODUCT) == 1
    assert (
        f"the setting 'settings.{KEY}' differs from the stored run: set {ENV} to the value of "
        "the stored run"
    ) in capsys.readouterr().err
    assert await finish_copy(target, *PRODUCT, FLAG, "800") == 1
    assert await finish_copy(target, *PRODUCT, FLAG, "1000") == 0


@pytest.mark.parametrize("value", ["0", "-5", "many"])
def test_the_flag_takes_a_positive_whole_number_only(value: str) -> None:
    with pytest.raises(SystemExit):
        qa_bench._parser().parse_args([FLAG, value])
    assert qa_bench._parser().parse_args([FLAG, "1"]).max_row_chars == 1
    assert qa_bench._parser().parse_args([]).max_row_chars is None


def test_an_arm_copy_may_differ_in_the_cap_and_a_twin_may_not() -> None:
    assert KEY in _qa_arms.ALLOWED_SETTINGS
    assert _qa_selection.RECALL_SETTING_KEYS["memory_injection_max_row_chars"] == KEY
    stored = {"settings": {"k": 5}}
    twin = {"settings": {"k": 5, KEY: 1000}}
    assert _qa_arms.twin_differences(stored, twin) == [f"settings.{KEY}"]


def test_the_help_text_names_the_flag_and_the_setting() -> None:
    text = qa_bench._parser().format_help()
    assert FLAG in text and ENV in text and KEY in text


async def _prompts(tmp_path: Path, name: str, *extra: str) -> list[str]:
    stub = ReplyStub()
    assert await real_run(tmp_path, tmp_path / name, stub, *extra) == 0
    return stub.prompts[READER]


async def test_the_product_render_applies_the_cap(tmp_path: Path, endpoint_env: None) -> None:
    plain = await _prompts(tmp_path, "plain", *PRODUCT)
    capped = await _prompts(tmp_path, "capped", *PRODUCT, FLAG, "5")
    assert len(plain) == len(capped) > 0 and capped != plain
    assert all("..." in prompt.split("\n\nQuestion: ")[0] for prompt in capped)
    assert not any("..." in prompt.split("\n\nQuestion: ")[0] for prompt in plain)


async def _smoke(tmp_path: Path, *extra: str) -> int:
    return await _qa(*_smoke_args(tmp_path / "run", "locomo", *extra))


@pytest.mark.parametrize(
    "extra", [(), ("--max-chars", "200"), ("--selection", "on", "--packer-mode", "density")]
)
async def test_the_reader_render_refuses_the_flag(
    extra: tuple[str, ...], tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        await _smoke(tmp_path, *extra, FLAG, "5")
    assert "a row cap needs --render product" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


async def test_the_reader_render_refuses_the_environment_variable(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(ENV, "5")
    with pytest.raises(SystemExit):
        await _smoke(tmp_path, "--max-chars", "200")
    assert "a row cap needs --render product" in capsys.readouterr().err


@pytest.mark.parametrize("value", [None, "0"])
async def test_the_reader_render_runs_with_no_cap(
    value: str | None, tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    if value is not None:
        monkeypatch.setenv(ENV, value)
    assert await _smoke(tmp_path, "--max-chars", "200") == 0
