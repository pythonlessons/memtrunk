"""The row excerpt of the public QA runner: ``--row-excerpt`` and the manifest key.

The chat endpoint runs over ``httpx.MockTransport``. No test sleeps and no test makes a network
call.
"""

from __future__ import annotations

import copy as _copy
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import _qa_arms, _qa_render, _qa_selection, locomo_bench, qa_bench  # noqa: E402
from memtrunk_memory.injection import injection, recall_injection, row_excerpt  # noqa: E402

from tests.settings_support import reset_settings_caches  # noqa: E402
from tests.test_public_qa_arms import copy, finish_copy, finished  # noqa: E402
from tests.test_public_qa_reader_prompt import OPTIONS, endpoint_env, qa_env  # noqa: E402
from tests.test_public_qa_render import PRODUCT, ReplyStub  # noqa: E402
from tests.test_public_qa_runner import (  # noqa: E402
    READER,
    FakeTime,
    _client_options,
    _qa,
    _real_args,
    _smoke_args,
)
from tests.test_public_qa_selection import manifest_of  # noqa: E402

__all__ = ["endpoint_env", "qa_env"]
KEY = "injectionRowExcerpt"
ENV = "MEMORY_INJECTION_ROW_EXCERPT"
CAP_ENV = "MEMORY_INJECTION_MAX_ROW_CHARS"
FLAG = "--row-excerpt"
QUESTIONS = [
    qa["question"] for sample in locomo_bench._SMOKE_SAMPLES for qa in sample.get("qa", [])
]


@pytest.fixture(autouse=True)
def fresh_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The flag sets a value on the cached settings, so no test may leave that cache behind."""
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv(CAP_ENV, raising=False)
    reset_settings_caches()
    yield
    reset_settings_caches()


async def test_an_arm_copy_with_the_flag_records_the_excerpt_and_the_source_does_not(
    tmp_path: Path, qa_env: None
) -> None:
    source = await finished(tmp_path)
    assert KEY not in manifest_of(source)["settings"]
    assert await copy(source, tmp_path / "copy", *PRODUCT, FLAG) == 0
    assert manifest_of(tmp_path / "copy")["settings"][KEY] is True
    assert KEY not in manifest_of(source)["settings"]


async def test_a_run_without_the_flag_keeps_its_manifest_free_of_the_excerpt(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = await finished(tmp_path)
    assert await copy(source, tmp_path / "plain") == 0
    assert KEY not in manifest_of(tmp_path / "plain")["settings"]
    monkeypatch.setenv(ENV, "false")
    reset_settings_caches()
    assert await copy(source, tmp_path / "off") == 0
    assert manifest_of(tmp_path / "off")["settings"] == manifest_of(tmp_path / "plain")["settings"]


async def test_the_environment_variable_is_recorded_like_the_flag(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = await finished(tmp_path)
    monkeypatch.setenv(ENV, "true")
    reset_settings_caches()
    assert await copy(source, tmp_path / "env", *PRODUCT) == 0
    assert manifest_of(tmp_path / "env")["settings"][KEY] is True


async def test_a_resume_with_another_value_is_refused_and_with_the_same_one_goes_on(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    source = await finished(tmp_path)
    target = tmp_path / "copy"
    assert await copy(source, target, *PRODUCT, FLAG) == 0
    capsys.readouterr()
    assert await finish_copy(target, *PRODUCT) == 1
    assert (
        f"the setting 'settings.{KEY}' differs from the stored run: set {ENV} to the value of "
        "the stored run"
    ) in capsys.readouterr().err
    assert await finish_copy(target, *PRODUCT, FLAG) == 0


def test_the_flag_is_off_unless_it_is_given() -> None:
    assert qa_bench._parser().parse_args([FLAG]).row_excerpt is True
    assert qa_bench._parser().parse_args([]).row_excerpt is False


def test_an_arm_copy_may_differ_in_the_excerpt_and_a_twin_may_not() -> None:
    assert KEY in _qa_arms.ALLOWED_SETTINGS
    assert _qa_selection.RECALL_SETTING_KEYS["memory_injection_row_excerpt"] == KEY
    stored = {"settings": {"k": 5}}
    twin = {"settings": {"k": 5, KEY: True}}
    assert _qa_arms.twin_differences(stored, twin) == [f"settings.{KEY}"]


def test_the_help_text_names_the_flag_and_the_setting() -> None:
    text = " ".join(qa_bench._parser().format_help().split())
    assert FLAG in text and ENV in text and KEY in text


def test_the_apply_step_switches_the_setting_on_and_off_leaves_the_environment_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _qa_selection.apply_row_excerpt(False)
    assert injection.effective_injection_row_excerpt() is False
    _qa_selection.apply_row_excerpt(True)
    assert injection.effective_injection_row_excerpt() is True
    reset_settings_caches()
    monkeypatch.setenv(ENV, "true")
    _qa_selection.apply_row_excerpt(False)
    assert injection.effective_injection_row_excerpt() is True


FILLER = "calm clouds drift over quiet hills while distant bells ring softly " * 4


def _long_dataset(tmp_path: Path) -> Path:
    """The smoke dataset with 260 characters of filler before every turn, so the words of a
    question lie past the first 100 characters of its row."""
    samples = _copy.deepcopy(locomo_bench._SMOKE_SAMPLES)
    for sample in samples:
        for key, turns in sample["conversation"].items():
            if isinstance(turns, list):
                for turn in turns:
                    turn["text"] = FILLER + turn["text"]
    path = tmp_path / "long-locomo.json"
    path.write_text(json.dumps(samples), encoding="utf-8")
    return path


async def _prompts(tmp_path: Path, name: str, *extra: str) -> list[str]:
    stub = ReplyStub()
    argv = _real_args(tmp_path / name, _long_dataset(tmp_path), *OPTIONS, *extra)
    assert await _qa(*argv, client_options=_client_options(stub, FakeTime())) == 0
    return stub.prompts[READER]


def _hits(prompt: str) -> int:
    """The number of block lines that hold a whole word of the question of the prompt."""
    block, question = prompt.split("\n\nQuestion: ", 1)
    terms = row_excerpt.query_terms(question.splitlines()[0])
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, terms)) + r")\b", re.IGNORECASE)
    return sum(bool(pattern.search(line)) for line in block.splitlines()[3:])


async def test_the_product_render_gets_an_excerpt_around_the_words_of_the_question(
    tmp_path: Path, endpoint_env: None
) -> None:
    capped = await _prompts(tmp_path, "capped", *PRODUCT, "--max-row-chars", "200")
    excerpted = await _prompts(tmp_path, "excerpt", *PRODUCT, "--max-row-chars", "200", FLAG)
    assert len(capped) == len(excerpted) > 0
    assert sum(map(_hits, excerpted)) > sum(map(_hits, capped))
    for with_cap, with_excerpt in zip(capped, excerpted, strict=True):
        assert with_excerpt.split("\n\nQuestion: ", 1)[1] == with_cap.split("\n\nQuestion: ", 1)[1]
        assert with_excerpt.count("\n") == with_cap.count("\n")
    assert any("user: ..." in prompt for prompt in excerpted)
    assert not any("user: ..." in prompt for prompt in capped)


async def test_the_product_render_stays_unchanged_with_the_flag_off(
    tmp_path: Path, endpoint_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    capped = await _prompts(tmp_path, "capped", *PRODUCT, "--max-row-chars", "200")
    monkeypatch.setenv(ENV, "false")
    reset_settings_caches()
    assert await _prompts(tmp_path, "off", *PRODUCT, "--max-row-chars", "200") == capped
    monkeypatch.delenv(ENV)
    reset_settings_caches()
    assert await _prompts(tmp_path, "plain", *PRODUCT) != capped


async def test_the_product_render_passes_the_question_as_the_query_and_the_recall_passes_it_too(
    tmp_path: Path, endpoint_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    rendered: list[Any] = []
    recalled: list[Any] = []
    product, recall = (
        _qa_render.product_block,
        recall_injection.build_recalled_memory_block_with_ids,
    )

    def spy_product(*args: Any, **kwargs: Any) -> str:
        rendered.append(kwargs.get("query"))
        return product(*args, **kwargs)

    def spy_recall(*args: Any, **kwargs: Any) -> Any:
        recalled.append(kwargs.get("query"))
        return recall(*args, **kwargs)

    monkeypatch.setattr(_qa_render, "product_block", spy_product)
    monkeypatch.setattr(recall_injection, "build_recalled_memory_block_with_ids", spy_recall)
    await _prompts(tmp_path, "run", *PRODUCT, "--max-row-chars", "200", FLAG)
    assert rendered and set(rendered) <= set(QUESTIONS)
    assert recalled and set(recalled) <= set(QUESTIONS)


def test_the_block_helper_gives_the_excerpt_with_a_query_and_the_head_cut_without(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    words = [f"w{n % 9}abc" for n in range(300)]
    words[200] = "zebra"
    rows = [{"id": 1, "role": "user", "content": " ".join(words), "ts": "2026-11-24T18:55:01Z"}]
    monkeypatch.setenv(CAP_ENV, "400")
    monkeypatch.setenv(ENV, "true")
    reset_settings_caches()
    with_query = _qa_render.product_block(
        rows, now=None, max_chars=None, query="Where is the zebra?"
    )
    without = _qa_render.product_block(rows, now=None, max_chars=None)
    assert "zebra" in with_query and "zebra" not in without
    monkeypatch.setenv(ENV, "false")
    reset_settings_caches()
    assert (
        _qa_render.product_block(rows, now=None, max_chars=None, query="Where is the zebra?")
        == without
    )


async def _smoke(tmp_path: Path, *extra: str) -> int:
    return await _qa(*_smoke_args(tmp_path / "run", "locomo", *extra))


@pytest.mark.parametrize(
    "extra", [(), ("--max-chars", "200"), ("--selection", "on", "--packer-mode", "density")]
)
async def test_the_reader_render_refuses_the_flag(
    extra: tuple[str, ...], tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        await _smoke(tmp_path, *extra, FLAG)
    assert "the row excerpt needs --render product" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


async def test_the_reader_render_refuses_the_environment_variable(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(ENV, "true")
    with pytest.raises(SystemExit):
        await _smoke(tmp_path, "--max-chars", "200")
    assert "the row excerpt needs --render product" in capsys.readouterr().err


@pytest.mark.parametrize("value", [None, "false", ""])
async def test_the_reader_render_runs_with_no_excerpt(
    value: str | None, tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    if value is not None:
        monkeypatch.setenv(ENV, value)
    assert await _smoke(tmp_path, "--max-chars", "200") == 0
