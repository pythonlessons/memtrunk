"""The model difference of a corpus copy: ``qa_bench --from-run DIR --allow-model-difference``.

Without the option, a copy refuses any other reader or judge model than the one of its source run.
With the option, the model name and the output limit of the reader and the judge may differ, and the
manifest says so. The tests run offline: a dataset file with a chat endpoint over
``httpx.MockTransport``. No test makes a network call.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import _qa_arms, qa_bench  # noqa: E402
from tests.test_public_qa_arms import CORPUS_FILES, files_of, fingerprint  # noqa: E402
from tests.test_public_qa_controls import Chat, _lme_args, _lme_file, _options  # noqa: E402
from tests.test_public_qa_hook import manifest_of  # noqa: E402
from tests.test_public_qa_reader_prompt import (  # noqa: E402
    OPTIONS,
    endpoint_env,
    qa_env,
    real_run,
)
from tests.test_public_qa_runner import (  # noqa: E402
    JUDGE,
    READER,
    FakeTime,
    Stub,
    _client_options,
    _locomo_file,
    _qa,
    _real_args,
)

__all__ = ["endpoint_env", "qa_env"]

STRONG_READER, STRONG_JUDGE = "stronger-reader", "stronger-judge"
FLAG = "--allow-model-difference"
ALLOWED = (
    "fusionRrfK, injectionMaxChars, injectionMaxRowChars, injectionRowCapExemptRows, "
    "injectionRowExcerpt, k, maxChars, maxPerSession, packerMode, render, selection, "
    "selectionKeepFloor, timings"
)


class StrongStub(Stub):
    """A chat endpoint for the stronger models. It answers as the plain stub does, by role."""

    ALIAS = {STRONG_READER: READER, STRONG_JUDGE: JUDGE}

    def __init__(self) -> None:
        super().__init__()
        self.served = {READER: STRONG_READER, JUDGE: STRONG_JUDGE}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        body["model"] = self.ALIAS[body["model"]]
        headers = {
            k: v for k, v in request.headers.items() if k not in {"content-length", "content-type"}
        }
        return super().__call__(
            httpx.Request(request.method, request.url, headers=headers, json=body)
        )


def use_stronger_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMTRUNK_QA_READER_MODEL", STRONG_READER)
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MODEL", STRONG_JUDGE)


async def locomo_copy(tmp_path: Path, source: Path, name: str, *extra: str) -> int:
    argv = _real_args(tmp_path / name, _locomo_file(tmp_path), *OPTIONS, "--from-run", str(source))
    return await _qa(*argv, *extra, client_options=_client_options(Stub(), FakeTime()))


async def locomo_source(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    assert await real_run(tmp_path, source, Stub()) == 0
    return source


# --- the unit pieces --------------------------------------------------------------------------


def test_the_option_frees_the_model_name_and_the_output_limit_and_nothing_else() -> None:
    assert _qa_arms.MODEL_FIELDS == {"model", "max_tokens"}
    assert _qa_arms.ALLOWED_FIELDS_WITH_MODELS["settings"] == _qa_arms.ALLOWED_SETTINGS
    for role in ("reader", "judge"):
        plain = _qa_arms.ALLOWED_FIELDS[role]
        assert not _qa_arms.MODEL_FIELDS & plain
        assert _qa_arms.ALLOWED_FIELDS_WITH_MODELS[role] == plain | _qa_arms.MODEL_FIELDS
    assert _qa_arms.MODEL_DIFFERENCE_KEY == "modelDifference"


def test_the_allowed_settings_that_the_refusal_names_are_pinned() -> None:
    assert ", ".join(sorted(_qa_arms.ALLOWED_SETTINGS)) == ALLOWED


def stored_and_new() -> tuple[dict[str, Any], dict[str, Any]]:
    stored: dict[str, Any] = {
        "settings": {"k": 150, "seed": 0},
        "reader": {"model": "a", "max_tokens": 512, "protocol": "openai", "temperature": 0},
        "judge": {"model": "b", "max_tokens": 64, "protocol": "openai"},
    }
    return stored, {
        "settings": {"k": 150, "seed": 0},
        "reader": {"model": "c", "max_tokens": 1024, "protocol": "openai", "temperature": 0},
        "judge": {"model": "d", "max_tokens": 128, "protocol": "openai"},
    }


def test_a_model_difference_is_refused_without_the_option_and_accepted_with_it() -> None:
    stored, new = stored_and_new()
    assert qa_bench._arm_differences(stored, new) == "judge.max_tokens"
    assert qa_bench._arm_differences(stored, new, model_difference=True) is None
    assert qa_bench._arm_differences(new, stored, model_difference=True) is None


@pytest.mark.parametrize(
    ("block", "key", "value"),
    [("reader", "model", "x"), ("judge", "model", "x"), ("reader", "max_tokens", 7)],
)
def test_each_model_field_alone_is_a_difference_without_the_option(
    block: str, key: str, value: Any
) -> None:
    stored, _ = stored_and_new()
    changed = {**stored, block: {**stored[block], key: value}}
    assert qa_bench._arm_differences(stored, changed) == f"{block}.{key}"
    assert qa_bench._arm_differences(stored, changed, model_difference=True) is None


@pytest.mark.parametrize(
    ("block", "key", "value"),
    [
        ("settings", "seed", 7),
        ("reader", "protocol", "anthropic"),
        ("reader", "temperature", 1),
        ("judge", "protocol", "anthropic"),
    ],
)
def test_the_option_does_not_free_any_other_setting(block: str, key: str, value: Any) -> None:
    stored, new = stored_and_new()
    new[block] = {**new[block], key: value}
    assert qa_bench._arm_differences(stored, new, model_difference=True) == f"{block}.{key}"


# --- a LoCoMo copy ----------------------------------------------------------------------------


async def test_a_copy_with_other_models_is_refused_without_the_option_with_the_same_text(
    tmp_path: Path,
    endpoint_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = await locomo_source(tmp_path)
    capsys.readouterr()
    use_stronger_models(monkeypatch)
    assert await locomo_copy(tmp_path, source, "copy") == 1
    assert capsys.readouterr().err.strip() == (
        f"error: --from-run: the setting 'judge.model' differs from the source run: only {ALLOWED} "
        "and the reader prompt and the effort options may differ"
    )
    assert not (tmp_path / "copy").exists()


async def test_a_copy_with_other_models_is_accepted_with_the_option_and_records_it(
    tmp_path: Path, endpoint_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = await locomo_source(tmp_path)
    before = fingerprint(source)
    use_stronger_models(monkeypatch)
    assert await locomo_copy(tmp_path, source, "copy", FLAG) == 0
    copy = tmp_path / "copy"
    assert files_of(copy) == CORPUS_FILES
    old, new = manifest_of(source), manifest_of(copy)
    assert (new["reader"]["model"], new["judge"]["model"]) == (STRONG_READER, STRONG_JUDGE)
    assert new["modelDifference"] is True and "modelDifference" not in old
    assert new["from_run"]["runId"] == "source"
    assert old["settings"] == new["settings"]
    assert {k: v for k, v in old["reader"].items() if k != "model"} == {
        k: v for k, v in new["reader"].items() if k != "model"
    }
    assert fingerprint(source) == before


async def test_a_copy_without_other_models_does_not_record_a_difference(
    tmp_path: Path, endpoint_env: None
) -> None:
    source = await locomo_source(tmp_path)
    assert await locomo_copy(tmp_path, source, "copy") == 0
    assert "modelDifference" not in manifest_of(tmp_path / "copy")


async def test_the_option_with_the_models_of_the_source_is_refused(
    tmp_path: Path, endpoint_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    source = await locomo_source(tmp_path)
    capsys.readouterr()
    assert await locomo_copy(tmp_path, source, "copy", FLAG) == 1
    assert "the reader model and the judge model equal those of the source run" in (
        capsys.readouterr().err
    )
    assert not (tmp_path / "copy").exists()


async def test_one_other_model_is_enough_for_the_option(
    tmp_path: Path, endpoint_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = await locomo_source(tmp_path)
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MODEL", STRONG_JUDGE)
    assert await locomo_copy(tmp_path, source, "copy", FLAG) == 0
    new = manifest_of(tmp_path / "copy")
    assert (new["reader"]["model"], new["judge"]["model"]) == (READER, STRONG_JUDGE)


async def test_the_option_still_refuses_another_setting_and_names_the_models_in_the_text(
    tmp_path: Path,
    endpoint_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = await locomo_source(tmp_path)
    capsys.readouterr()
    use_stronger_models(monkeypatch)
    assert await locomo_copy(tmp_path, source, "copy", FLAG, "--seed", "7") == 1
    err = capsys.readouterr().err
    assert "the setting 'settings.seed' differs" in err
    assert f"only {ALLOWED} and the reader prompt, the effort options, the models and their" in err
    assert not (tmp_path / "copy").exists()


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ((FLAG,), "--allow-model-difference needs --from-run"),
        (
            (FLAG, "--from-run", "x", "--only-gate-differs"),
            "--allow-model-difference does not combine with --only-gate-differs",
        ),
    ],
)
async def test_the_option_needs_a_copy_and_is_no_twin(
    tmp_path: Path,
    endpoint_env: None,
    capsys: pytest.CaptureFixture[str],
    extra: tuple[str, ...],
    message: str,
) -> None:
    argv = _real_args(tmp_path / "out", _locomo_file(tmp_path), *extra)
    with pytest.raises(SystemExit) as stop:
        await _qa(*argv, client_options=_client_options(Stub(), FakeTime()))
    assert stop.value.code == 2
    assert message in capsys.readouterr().err


async def test_the_copy_runs_on_and_a_resume_with_another_model_is_refused(
    tmp_path: Path,
    endpoint_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = await locomo_source(tmp_path)
    use_stronger_models(monkeypatch)
    assert await locomo_copy(tmp_path, source, "copy", FLAG) == 0
    copy = tmp_path / "copy"
    options = _client_options(StrongStub(), FakeTime())
    argv = _real_args(copy, _locomo_file(tmp_path), *OPTIONS, "--resume")
    assert await _qa(*argv, client_options=options) == 0
    manifest = manifest_of(copy)
    assert manifest["modelDifference"] is True
    assert (manifest["reader"]["model"], manifest["judge"]["model"]) == (
        STRONG_READER,
        STRONG_JUDGE,
    )
    capsys.readouterr()
    monkeypatch.setenv("MEMTRUNK_QA_READER_MODEL", READER)
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MODEL", JUDGE)
    assert await _qa(*argv, client_options=_client_options(Stub(), FakeTime())) == 1
    assert "'judge.model' differs" in capsys.readouterr().err
    assert manifest_of(copy)["judge"]["model"] == STRONG_JUDGE


async def test_the_option_does_not_pass_on_to_a_resume(
    tmp_path: Path, endpoint_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = await locomo_source(tmp_path)
    use_stronger_models(monkeypatch)
    assert await locomo_copy(tmp_path, source, "copy", FLAG) == 0
    argv = _real_args(tmp_path / "copy", _locomo_file(tmp_path), *OPTIONS, "--resume", FLAG)
    with pytest.raises(SystemExit):
        await _qa(*argv, client_options=_client_options(StrongStub(), FakeTime()))


async def test_a_copy_of_a_copy_with_other_models_keeps_the_difference(
    tmp_path: Path,
    endpoint_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = await locomo_source(tmp_path)
    use_stronger_models(monkeypatch)
    assert await locomo_copy(tmp_path, source, "first", FLAG) == 0
    first = tmp_path / "first"
    argv = _real_args(first, _locomo_file(tmp_path), *OPTIONS, "--resume")
    assert await _qa(*argv, client_options=_client_options(StrongStub(), FakeTime())) == 0
    assert await locomo_copy(tmp_path, first, "second") == 0
    second = manifest_of(tmp_path / "second")
    assert second["modelDifference"] is True and second["from_run"]["runId"] == "first"
    assert (second["reader"]["model"], second["judge"]["model"]) == (STRONG_READER, STRONG_JUDGE)
    monkeypatch.setenv("MEMTRUNK_QA_READER_MODEL", READER)
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MODEL", JUDGE)
    capsys.readouterr()
    assert await locomo_copy(tmp_path, first, "back") == 1
    assert "differs from the source run" in capsys.readouterr().err
    assert not (tmp_path / "back").exists()


def test_a_twin_of_a_run_with_the_difference_does_not_count_the_key_as_a_difference() -> None:
    stored = {"modelDifference": True, "reader": {"model": "a"}}
    assert _qa_arms.twin_differences(stored, {"reader": {"model": "a"}}) == []
    assert _qa_arms.twin_differences(stored, {"reader": {"model": "b"}}) == ["reader.model"]


# --- a LongMemEval copy -----------------------------------------------------------------------


async def test_a_longmemeval_copy_takes_the_option_the_same_way(
    tmp_path: Path,
    endpoint_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset = _lme_file(tmp_path, 1)
    source = tmp_path / "source"
    assert await _qa(*_lme_args(source, dataset, *OPTIONS), client_options=_options(Chat())) == 0

    async def copy(name: str, *extra: str) -> int:
        argv = _lme_args(tmp_path / name, dataset, *OPTIONS, "--from-run", str(source), *extra)
        return await _qa(*argv, client_options=_options(Chat()))

    use_stronger_models(monkeypatch)
    capsys.readouterr()
    assert await copy("refused") == 1
    assert "the setting 'judge.model' differs from the source run" in capsys.readouterr().err
    assert not (tmp_path / "refused").exists()
    assert await copy("accepted", FLAG) == 0
    new = manifest_of(tmp_path / "accepted")
    assert (new["reader"]["model"], new["judge"]["model"]) == (STRONG_READER, STRONG_JUDGE)
    assert new["modelDifference"] is True and new["from_run"]["runId"] == "source"
    assert manifest_of(source)["reader"]["model"] == READER
    monkeypatch.setenv("MEMTRUNK_QA_READER_MODEL", READER)
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MODEL", JUDGE)
    capsys.readouterr()
    assert await copy("same", FLAG) == 1
    assert "equal those of the source run" in capsys.readouterr().err
