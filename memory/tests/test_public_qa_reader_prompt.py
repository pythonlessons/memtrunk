"""The reader prompt option of the public QA runner: ``--reader-prompt {v2,v3}``, default ``v3``.

The option changes the reader instruction only. The tests run offline: the smoke dataset, or a
dataset file with a chat endpoint over ``httpx.MockTransport`` that records each prompt. No test
makes a network call.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import _qa_arms, _qa_judge, _qa_llm, qa_bench  # noqa: E402
from tests.qa_stub import reset_process_state  # noqa: E402
from tests.test_public_qa_arms import CORPUS_FILES, files_of, fingerprint  # noqa: E402
from tests.test_public_qa_hook import manifest_of, rows_of  # noqa: E402
from tests.test_public_qa_runner import (  # noqa: E402
    BASE_URL,
    JUDGE,
    KEY,
    READER,
    READER_PIN,
    FakeTime,
    Stub,
    _client_options,
    _locomo_file,
    _qa,
    _real_args,
    _smoke_args,
    _summary,
)

V3_PIN = "045beace194f2c2646717e27f2f04b35a526659241b4d503c4298b1261c11c79"
V2_PREFIX = "bfa67e118369a505"
V2_REQUESTS = {
    "dated": "98839e290ff45456",
    "undated": "73a217d0f49f8835",
    "no memory": "efcf6b732fc0b19d",
    "run": "e4640142297d333f",
}
V3_TEXT = """\
You answer a question about the earlier conversations of a person. Use only the recalled memories below.
A memory from one conversation starts with the date of that conversation in square brackets. The date is the day the speaker wrote the words. A memory with no date is a general fact. A memory can run over several lines.
Follow these rules:
1. Answer from the memories. Keep the answer short and specific.
2. A time word such as "yesterday", "last week", "last Friday" or "two years ago" counts from the date in the square brackets of that memory. Write the date that you work out.
3. Work out durations from the dates in the memories. Use the question date when the prompt gives one.
4. When two memories give different values for the same fact, trust the later memory only if it says that the value changed. Otherwise report both values.
5. A line with a speaker name before the colon is what that person said. Trust it, even when a summary says that the claim was not recorded.
6. Use a memory that matches the question in meaning, even when the words differ. When stated facts lead to an answer, give that answer and name the facts. This is not a guess.
7. Say that you do not have enough information only when no memory supports an answer. Do not invent a fact that no memory states.

{date_line}Question: {question}

Recalled memories:
{memories}

Answer:"""
OPTIONS = ("--max-chars", "8000")
V3 = ("--reader-prompt", "v3")
V2 = ("--reader-prompt", "v2")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prefix(text: str) -> str:
    return sha256(text)[:16]


def head(version: str) -> str:
    return _qa_llm.READER_PROMPTS[version].text.split("{date_line}")[0]


@pytest.fixture
def qa_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    saved = dict(os.environ)
    for name in [n for n in os.environ if n.startswith(("MEMTRUNK_QA_", "MEMORY_"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    # The three row settings are off by default. A run test pins them off, so that a value in the
    # caller's environment cannot change the run and the option under test is the only change.
    monkeypatch.setenv("MEMORY_INJECTION_MAX_ROW_CHARS", "0")
    monkeypatch.setenv("MEMORY_INJECTION_ROW_EXCERPT", "false")
    monkeypatch.setenv("MEMORY_INJECTION_ROW_CAP_EXEMPT_ROWS", "0")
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


async def real_run(tmp_path: Path, out: Path, stub: Stub, *extra: str) -> int:
    argv = _real_args(out, _locomo_file(tmp_path), *OPTIONS, *extra)
    return await _qa(*argv, client_options=_client_options(stub, FakeTime()))


async def derive(
    tmp_path: Path, source: Path, name: str, stub: Stub | None = None, *extra: str
) -> int:
    argv = _real_args(tmp_path / name, _locomo_file(tmp_path), *OPTIONS, "--from-run", str(source))
    return await _qa(*argv, *extra, client_options=_client_options(stub or Stub(), FakeTime()))


def edit_manifest(run: Path, change: Any) -> None:
    path = run / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    change(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")


# --- the two texts ----------------------------------------------------------------------------


def test_the_v2_text_and_its_hash_are_the_ones_of_the_base() -> None:
    assert sha256(_qa_llm.READER_PROMPT) == READER_PIN
    assert _qa_llm.READER_PROMPT_VERSION == 2
    assert _qa_llm.READER_PROMPTS["v2"] == _qa_llm.ReaderPrompt(2, _qa_llm.READER_PROMPT)


def test_the_v2_text_keeps_the_hash_prefix_of_the_run_that_made_the_published_rows() -> None:
    assert prefix(_qa_llm.READER_PROMPTS["v2"].text) == V2_PREFIX


def test_the_v3_text_and_its_hash_are_pinned() -> None:
    assert _qa_llm.READER_PROMPT_V3 == V3_TEXT
    assert sha256(_qa_llm.READER_PROMPT_V3) == V3_PIN
    assert _qa_llm.READER_PROMPTS["v3"] == _qa_llm.ReaderPrompt(3, V3_TEXT)
    assert set(_qa_llm.READER_PROMPTS) == {"v2", "v3"}


def test_both_texts_keep_the_three_placeholders_and_the_closing_line() -> None:
    for prompt in _qa_llm.READER_PROMPTS.values():
        assert [
            prompt.text.count(f"{{{name}}}") for name in ("date_line", "question", "memories")
        ] == [1, 1, 1]
        assert prompt.text.endswith("\n\nAnswer:")
        assert "Question: q" in prompt.text.format(date_line="", question="q", memories="m")


def test_the_reader_prompt_renders_the_chosen_template() -> None:
    item = qa_bench.Item("id#0", "case", "bucket", "What is it?", "gold", "2023/05/30 (Tue)")
    memories = [{"session": "s1", "content": "[when] user: first"}]
    default = qa_bench.reader_prompt(item, memories)
    assert default == qa_bench.reader_prompt(item, memories, "v3")
    assert default.startswith(head("v3")) and not default.startswith(head("v2"))
    v2 = qa_bench.reader_prompt(item, memories, "v2")
    assert v2.startswith(head("v2"))
    assert v2.endswith(
        "Question date: 2023/05/30 (Tue)\nQuestion: What is it?\n\nRecalled memories:\n"
        "[when] user: first\n\nAnswer:"
    )
    assert default.split("Question date:")[1] == v2.split("Question date:")[1]


def test_the_v2_request_text_is_byte_for_byte_the_text_of_the_base() -> None:
    dated = qa_bench.Item("id#0", "case", "bucket", "What is it?", "gold", "2023/05/30 (Tue)")
    undated = qa_bench.Item("id#1", "case", "bucket", "Who left?", "gold", None)
    memories = [
        {"session": "s1", "content": "[when] user: first"},
        {"session": "s2", "content": "a general fact"},
    ]
    assert prefix(qa_bench.reader_prompt(dated, memories, "v2")) == V2_REQUESTS["dated"]
    assert prefix(qa_bench.reader_prompt(undated, memories, "v2")) == V2_REQUESTS["undated"]
    assert prefix(qa_bench.reader_prompt(undated, [], "v2")) == V2_REQUESTS["no memory"]


# --- the option -------------------------------------------------------------------------------


def test_the_option_is_unset_in_the_parser_and_accepts_v2_and_v3_only(
    qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    parse = qa_bench._parser().parse_args
    base = ["--benchmark", "locomo", "--smoke"]
    assert [parse([*base, *extra]).reader_prompt for extra in ([], [*V3], [*V2])] == [
        None,
        "v3",
        "v2",
    ]
    assert _qa_llm.DEFAULT_READER_PROMPT == "v3"
    with pytest.raises(SystemExit):
        parse([*base, "--reader-prompt", "v4"])
    assert "invalid choice" in capsys.readouterr().err


def test_the_help_names_the_default_and_what_v2_is(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        qa_bench._parser().parse_args(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert (
        "v3 (default)" in text and "v2: the reader instruction of the first published rows" in text
    )
    assert "Pass v2 to repeat a run made before v3 became the default" in text


@pytest.mark.parametrize(
    ("version", "flags"),
    [("v3", []), ("v2", [*V2]), ("v3", [*V3])],
    ids=["default", "v2", "v3"],
)
async def test_the_reader_endpoint_receives_the_text_of_the_chosen_prompt(
    tmp_path: Path, endpoint_env: None, version: str, flags: list[str]
) -> None:
    stub = Stub()
    assert await real_run(tmp_path, tmp_path / "run", stub, *flags) == 0
    questions = len(rows_of(tmp_path / "run", "read"))
    assert questions > 0 and len(stub.prompts[READER]) == questions
    assert all(prompt.startswith(head(version)) for prompt in stub.prompts[READER])
    other = head("v3" if version == "v2" else "v2")
    assert not any(prompt.startswith(other) for prompt in stub.prompts[READER])


async def test_a_v2_run_sends_the_requests_of_the_base(tmp_path: Path, endpoint_env: None) -> None:
    stub = Stub()
    assert await real_run(tmp_path, tmp_path / "run", stub, *V2) == 0
    assert len(stub.prompts[READER]) == 8
    assert prefix("\n<<>>\n".join(stub.prompts[READER])) == V2_REQUESTS["run"]


async def test_the_judge_prompt_is_the_same_template_in_v3(
    tmp_path: Path, endpoint_env: None
) -> None:
    stub = Stub()
    assert await real_run(tmp_path, tmp_path / "run", stub, *V3) == 0
    judge_head = _qa_judge.MEM0_ACCURACY_PROMPT.split("{question}")[0]
    assert stub.prompts[JUDGE] and all(p.startswith(judge_head) for p in stub.prompts[JUDGE])
    manifest = manifest_of(tmp_path / "run")
    assert manifest["judge"]["template_sha256"] == _qa_judge.text_sha256(
        _qa_judge.MEM0_ACCURACY_PROMPT
    )
    assert manifest["judge"]["model"] == JUDGE


async def test_a_v3_smoke_run_finishes_offline_for_both_benchmarks(
    tmp_path: Path, qa_env: None
) -> None:
    for benchmark in ("locomo", "longmemeval"):
        out = tmp_path / benchmark
        assert await _qa(*_smoke_args(out, benchmark, *V3)) == 0
        assert (out / "DONE").exists() and _summary(out)["complete"]


# --- the manifest -----------------------------------------------------------------------------


def _without_timing(manifest: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in manifest.items() if key != "timing"}


async def test_the_default_manifest_is_the_v3_manifest(tmp_path: Path, qa_env: None) -> None:
    default, explicit = tmp_path / "default", tmp_path / "explicit"
    assert await _qa(*_smoke_args(default, "locomo")) == 0
    assert await _qa(*_smoke_args(explicit, "locomo", *V3)) == 0
    manifest = manifest_of(default)
    assert _without_timing(manifest) == _without_timing(manifest_of(explicit))
    assert (manifest["reader"]["prompt_version"], manifest["reader"]["prompt_sha256"]) == (
        3,
        V3_PIN,
    )
    assert not any("prompt" in name for name in manifest["settings"])


async def test_the_v2_manifest_records_the_prompt_of_the_base_and_nothing_else_changes(
    tmp_path: Path, qa_env: None
) -> None:
    v2, v3 = tmp_path / "v2", tmp_path / "v3"
    assert await _qa(*_smoke_args(v2, "locomo", *V2)) == 0
    assert await _qa(*_smoke_args(v3, "locomo")) == 0
    reader = manifest_of(v2)["reader"]
    assert (reader["prompt_version"], reader["prompt_sha256"]) == (2, READER_PIN)
    old, new = _without_timing(manifest_of(v2)), _without_timing(manifest_of(v3))
    for manifest in (old, new):
        manifest["reader"] = {
            k: v for k, v in manifest["reader"].items() if not k.startswith("prompt_")
        }
    assert old == new


# --- resume -----------------------------------------------------------------------------------


async def test_resume_refuses_a_v2_directory_with_no_option_and_names_the_option_to_pass(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    v2 = tmp_path / "v2"
    assert await _qa(*_smoke_args(v2, "locomo", *V2)) == 0
    capsys.readouterr()
    assert await _qa(*_smoke_args(v2, "locomo", "--resume")) == 1
    err = capsys.readouterr().err
    assert "--resume: the setting 'reader.prompt_sha256' differs" in err
    assert (
        "it read with --reader-prompt v2 and this run asks for --reader-prompt v3 (the default)."
        in err
    )
    assert "Pass --reader-prompt v2 to continue this run, or start a new --out" in err
    assert (v2 / "DONE").exists()


async def test_resume_of_a_v2_directory_works_when_the_option_names_v2(
    tmp_path: Path, qa_env: None
) -> None:
    v2 = tmp_path / "v2"
    assert await _qa(*_smoke_args(v2, "locomo", *V2)) == 0
    assert await _qa(*_smoke_args(v2, "locomo", "--resume", *V2)) == 0
    assert manifest_of(v2)["reader"]["prompt_sha256"] == READER_PIN


async def test_resume_refuses_a_v3_directory_with_the_option_v2_and_accepts_the_default(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    v3 = tmp_path / "v3"
    assert await _qa(*_smoke_args(v3, "locomo")) == 0
    capsys.readouterr()
    assert await _qa(*_smoke_args(v3, "locomo", "--resume", *V2)) == 1
    err = capsys.readouterr().err
    assert "it read with --reader-prompt v3 and this run asks for --reader-prompt v2." in err
    assert "Pass --reader-prompt v3 to continue this run, or start a new --out" in err
    assert await _qa(*_smoke_args(v3, "locomo", "--resume")) == 0
    assert await _qa(*_smoke_args(v3, "locomo", "--resume", *V3)) == 0


# --- the estimate -----------------------------------------------------------------------------


async def test_the_default_estimate_equals_the_v3_estimate_and_v2_moves_only_the_reader_input(
    qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    reports = []
    for extra in ([], [*V3], [*V2]):
        assert await _qa("--benchmark", "locomo", "--smoke", "--estimate", "--json", *extra) == 0
        reports.append(json.loads(capsys.readouterr().out))
    default, explicit, v2 = reports
    assert default == explicit
    read_v3, read_v2 = (r["stages"]["read"]["input_tokens"] for r in (default, v2))
    assert read_v3 != read_v2
    for report in (default, v2):
        report["stages"]["read"].pop("input_tokens")
        report.pop("totals", None)
    assert default["stages"] == v2["stages"]


async def test_the_grid_estimate_uses_the_chosen_prompt(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = []
    for extra in ([], [*V2]):
        argv = ["--benchmark", "locomo", "--smoke", "--grid", "--packer-mode", "density"]
        argv += ["--estimate", "--json"]
        assert await _qa(*argv, "--out", str(tmp_path / "grid"), *OPTIONS, *extra) == 0
        rows.append(json.loads(capsys.readouterr().out))
    default, v2 = rows
    assert [r["cell"] for r in default] == [r["cell"] for r in v2]
    assert default != v2 and default[0] == v2[0]


# --- --from-run -------------------------------------------------------------------------------


async def finished_source(tmp_path: Path, endpoint_stub: Stub | None = None) -> Path:
    source = tmp_path / "source"
    assert await real_run(tmp_path, source, endpoint_stub or Stub(), *V2) == 0
    return source


async def test_from_run_of_a_v2_corpus_takes_a_copy_of_the_default_prompt_v3(
    tmp_path: Path, endpoint_env: None
) -> None:
    source = await finished_source(tmp_path)
    assert manifest_of(source)["reader"]["prompt_sha256"] == READER_PIN
    before = fingerprint(source)
    assert await derive(tmp_path, source, "copy") == 0
    copy = tmp_path / "copy"
    assert files_of(copy) == CORPUS_FILES
    reader = manifest_of(copy)["reader"]
    assert (reader["prompt_version"], reader["prompt_sha256"]) == (3, V3_PIN)
    assert await derive(tmp_path, source, "again", None, *V3) == 0
    assert manifest_of(tmp_path / "again")["reader"] == reader
    old, new = manifest_of(source), manifest_of(copy)
    assert old["settings"] == new["settings"] and old["judge"] == new["judge"]
    assert {k: v for k, v in old["reader"].items() if not k.startswith("prompt_")} == {
        k: v for k, v in new["reader"].items() if not k.startswith("prompt_")
    }
    assert fingerprint(source) == before


async def test_from_run_with_the_option_v2_keeps_the_prompt_of_a_v2_corpus(
    tmp_path: Path, endpoint_env: None
) -> None:
    source = await finished_source(tmp_path)
    assert await derive(tmp_path, source, "copy", None, *V2) == 0
    assert manifest_of(tmp_path / "copy")["reader"] == manifest_of(source)["reader"]


async def test_from_run_refuses_every_other_difference_even_beside_a_prompt_difference(
    tmp_path: Path,
    endpoint_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = await finished_source(tmp_path)
    capsys.readouterr()

    async def refused(name: str, *extra: str) -> str:
        assert await derive(tmp_path, source, name, None, *V3, *extra) == 1
        assert not (tmp_path / name).exists()
        return capsys.readouterr().err

    assert "'reader.max_tokens' differs" in await refused("tokens", "--reader-max-tokens", "512")
    assert "'settings.seed' differs" in await refused("seed", "--seed", "7")
    monkeypatch.setenv("MEMTRUNK_QA_READER_MODEL", "other-reader")
    assert "'reader.model' differs" in await refused("reader")
    monkeypatch.setenv("MEMTRUNK_QA_READER_MODEL", READER)
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MODEL", "other-judge")
    assert "'judge.model' differs" in await refused("judge")
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MODEL", JUDGE)
    edit_manifest(source, lambda m: m["judge"].update(template_sha256="0" * 64))
    assert "'judge.template_sha256' differs" in await refused("template")
    assert "differs from the source run: only" in await refused("template-again")


async def test_the_derived_run_reads_and_judges_again_with_the_new_prompt(
    tmp_path: Path, endpoint_env: None
) -> None:
    first = Stub()
    source = await finished_source(tmp_path, first)
    questions = len(rows_of(source, "read"))
    assert all(p.startswith(head("v2")) for p in first.prompts[READER])
    before = fingerprint(source)
    assert await derive(tmp_path, source, "copy") == 0
    copy = tmp_path / "copy"
    assert files_of(copy) == CORPUS_FILES
    second = Stub()
    argv = _real_args(copy, _locomo_file(tmp_path), *OPTIONS, "--resume")
    argv += ["--stages", _qa_arms.CELL_STAGES]
    assert await _qa(*argv, client_options=_client_options(second, FakeTime())) == 0
    assert len(second.prompts[READER]) == len(second.prompts[JUDGE]) == questions
    assert all(p.startswith(head("v3")) for p in second.prompts[READER])
    assert (copy / "DONE").exists() and _summary(copy)["complete"]
    assert manifest_of(copy)["reader"]["prompt_sha256"] == V3_PIN
    assert {r["id"]: r["memories"] for r in rows_of(copy, "recall")} == {
        r["id"]: r["memories"] for r in rows_of(source, "recall")
    }
    assert fingerprint(source) == before
    assert manifest_of(source)["reader"]["prompt_sha256"] == READER_PIN


async def test_a_derived_v3_run_does_not_resume_with_v2(
    tmp_path: Path, endpoint_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    source = await finished_source(tmp_path)
    assert await derive(tmp_path, source, "copy") == 0
    capsys.readouterr()
    argv = _real_args(tmp_path / "copy", _locomo_file(tmp_path), *OPTIONS, *V2, "--resume")
    assert await _qa(*argv, client_options=_client_options(Stub(), FakeTime())) == 1
    err = capsys.readouterr().err
    assert "it read with --reader-prompt v3 and this run asks for --reader-prompt v2." in err


async def test_resume_names_a_stored_prompt_that_the_runner_does_not_know(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo")) == 0
    edit_manifest(out, lambda m: m["reader"].update(prompt_sha256="ab" * 32))
    capsys.readouterr()
    assert await _qa(*_smoke_args(out, "locomo", "--resume")) == 1
    err = capsys.readouterr().err
    assert f"it read with a prompt with sha256 {'ab' * 32} and this run asks for" in err
    assert "--reader-prompt v3 (the default)." in err
    assert "Pass --reader-prompt" not in err and "start a new --out" in err


def test_the_from_run_help_names_the_reader_prompt(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        qa_bench._parser().parse_args(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "Only --k, --selection, --max-chars, --reader-prompt, --reader-effort" in text
    assert "and so may --render" in text
    assert "The copy reads with the prompt that this command names (v3 by default)" in text


def test_the_allowed_reader_fields_are_the_prompt_fields_and_the_effort() -> None:
    expected = frozenset({"prompt_version", "prompt_sha256", "effort"})
    assert _qa_arms.ALLOWED_READER_FIELDS == expected
