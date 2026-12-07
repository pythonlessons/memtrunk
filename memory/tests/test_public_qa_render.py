"""The render option of the public QA runner: ``--render {reader,product}``.

``reader`` is the benchmark reader prompt and stays the default. ``product`` sends the block that the
product injects, then the question and one wrapper sentence. The tests run offline: the smoke
dataset, or a dataset file with a chat endpoint over ``httpx.MockTransport`` that records each
request. No test makes a network call.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import (  # noqa: E402
    _common,
    _qa_arms,
    _qa_judge,
    _qa_render,
    longmemeval_bench,
    qa_bench,
)
from memtrunk_memory.injection import injection  # noqa: E402
from memtrunk_memory.shared.settings import get_memory_settings  # noqa: E402
from tests.test_public_qa_arms import CORPUS_FILES, files_of, fingerprint  # noqa: E402
from tests.test_public_qa_hook import manifest_of, rows_of  # noqa: E402
from tests.test_public_qa_reader_prompt import (  # noqa: E402
    OPTIONS,
    V3_PIN,
    derive,
    endpoint_env,
    head,
    qa_env,
    real_run,
)
from tests.test_public_qa_runner import (  # noqa: E402
    BASE_URL,
    JUDGE,
    KEY,
    READER,
    FakeTime,
    Stub,
    _chat_reply,
    _client_options,
    _locomo_file,
    _qa,
    _real_args,
    _smoke_args,
    _summary,
)

PRODUCT = ("--render", "product")
WRAPPER = (
    'Think as the block says. Put the final answer on the last line, starting with "Answer:". '
    "Keep the final answer short."
)
NOTES_REPLY = "Notes: the relevant line is the first one.\nAnswer:  forty two  "
__all__ = ["endpoint_env", "qa_env"]


class ReplyStub(Stub):
    """A chat endpoint that keeps each request body and gives the reader a chosen reply text."""

    def __init__(self, reader_text: str | None = None, **options: Any) -> None:
        super().__init__(**options)
        self.reader_text = reader_text
        self.bodies: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        response = super().__call__(request)
        body = json.loads(request.content)
        self.bodies.append(body)
        if body["model"] != READER or self.reader_text is None:
            return response
        prompt = body["messages"][0]["content"]
        return httpx.Response(
            200, json=_chat_reply(self.protocol, self.reader_text, len(prompt.split()), 3, READER)
        )


async def product_run(tmp_path: Path, out: Path, stub: Stub, *extra: str) -> int:
    return await real_run(tmp_path, out, stub, *PRODUCT, *extra)


# --- the unit pieces --------------------------------------------------------------------------


def test_the_wrapper_sentence_is_the_frozen_text() -> None:
    assert _qa_render.PRODUCT_WRAPPER == WRAPPER
    assert _qa_render.PRODUCT_TEMPLATE == "{block}\n\nQuestion: {question}\n" + WRAPPER
    assert _qa_render.RENDER_CHOICES == ("reader", "product")
    assert _qa_render.DEFAULT_RENDER == "reader"


def test_the_product_message_is_the_block_a_blank_line_the_question_and_the_wrapper() -> None:
    assert _qa_render.product_prompt("BLOCK", "Why?") == f"BLOCK\n\nQuestion: Why?\n{WRAPPER}"


def test_a_question_with_braces_stays_as_written() -> None:
    assert f"Question: {{a}} {{0}}\n{WRAPPER}" in _qa_render.product_prompt("B", "{a} {0}")


def test_a_recall_without_rows_sends_the_question_alone() -> None:
    assert _qa_render.product_prompt("", "Why?") == f"Question: Why?\n{WRAPPER}"


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("notes\nAnswer: 17 June  ", ("17 June", True)),
        ("Answer: a\nmore notes\nAnswer:   b\n", ("b", True)),
        ("  no marker, just text  \n", ("no marker, just text", False)),
        ("cut in the notes. Answer:", ("cut in the notes. Answer:", False)),
        ("**Answer:** 42", ("42", True)),
        ("notes\n**Answer**: 42", ("42", True)),
        ("notes\n  _Answer:_ forty", ("forty", True)),
        ("> Answer: 7", ("7", True)),
        ("Answer: **42**", ("**42**", True)),
        ("The label Answer: is cited here.\nAnswer: 5", ("5", True)),
        ("Answer: the sign says Answer: stop", ("the sign says Answer: stop", True)),
        ("", ("", False)),
        ("Answer: first line\nsecond line", ("first line\nsecond line", True)),
    ],
)
def test_final_answer_takes_the_text_after_the_last_marker(
    reply: str, expected: tuple[str, bool]
) -> None:
    assert _qa_render.final_answer(reply) == expected


FIXTURE_ROWS = [
    {
        "id": n,
        "tier": "episodic",
        "role": role,
        "ts": f"2024-01-0{n}T10:00:00Z",
        "content": f"line {n} " + "c" * 30,
    }
    for n, role in ((3, "assistant"), (1, "user"), (2, "user"))
]


@pytest.mark.parametrize(
    ("now", "max_chars"), [(None, None), ("8 May 2023", None), ("8 May 2023", 300), (None, 120)]
)
def test_the_product_block_equals_what_the_injection_function_produces(
    now: str | None, max_chars: int | None
) -> None:
    block = _qa_render.product_block(FIXTURE_ROWS, now=now, max_chars=max_chars)
    produced = injection.build_recalled_memory_block_with_ids(
        [dict(row) for row in FIXTURE_ROWS], now=now, max_chars=max_chars
    ).text
    assert block == produced
    assert block.startswith(f"<recalled_memory>\n{injection._HEADER}")
    assert ("\nThe current date is 8 May 2023.\n\n" in block) is (now is not None)
    assert injection._HEADER in block and "line 1" in block.split("line 2")[0]


def test_the_product_block_is_empty_with_no_rows() -> None:
    assert _qa_render.product_block([], now="8 May 2023", max_chars=None) == ""


def test_the_estimate_frame_is_the_block_without_its_rows_plus_the_wrapper() -> None:
    frame = _qa_render.template_chars()
    assert frame > len(injection._HEADER) + len(WRAPPER)
    assert _qa_render.date_chars("8 May 2023") == len("\nThe current date is 8 May 2023.")
    assert _qa_render.date_chars(None) == 0


# --- the default is unchanged -----------------------------------------------------------------


def _without_timing(manifest: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in manifest.items() if key != "timing"}


_VOLATILE_ROW_KEYS = frozenset({"recallMs", "timings", "latencyMs", "latency_ms", "elapsedMs"})


def _stable(row: dict[str, Any]) -> dict[str, Any]:
    """A row without the keys that measure time: two runs never repeat them."""
    return {key: value for key, value in row.items() if key not in _VOLATILE_ROW_KEYS}


async def test_the_reader_render_is_the_default_and_writes_the_same_manifest_and_rows(
    tmp_path: Path, qa_env: None
) -> None:
    default, explicit = tmp_path / "default", tmp_path / "explicit"
    assert await _qa(*_smoke_args(default, "locomo")) == 0
    assert await _qa(*_smoke_args(explicit, "locomo", "--render", "reader")) == 0
    manifest = manifest_of(default)
    assert _without_timing(manifest) == _without_timing(manifest_of(explicit))
    assert manifest["reader"]["prompt_sha256"] == V3_PIN
    assert "render" not in manifest["settings"]
    for stage in ("recall", "read"):
        assert [_stable(row) for row in rows_of(default, stage)] == [
            _stable(row) for row in rows_of(explicit, stage)
        ]
    assert all("block" not in row for row in rows_of(default, "recall"))
    assert all({"reply", "marked"}.isdisjoint(row) for row in rows_of(default, "read"))
    assert "unmarked_replies" not in _summary(default)


async def test_the_reader_endpoint_gets_the_reader_prompt_by_default(
    tmp_path: Path, endpoint_env: None
) -> None:
    stub = ReplyStub()
    assert await real_run(tmp_path, tmp_path / "run", stub) == 0
    assert stub.prompts[READER]
    assert all(prompt.startswith(head("v3")) for prompt in stub.prompts[READER])


def test_the_parser_defaults_to_the_reader_render_and_accepts_two_values_only(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parse = qa_bench._parser().parse_args
    base = ["--benchmark", "locomo", "--smoke"]
    assert parse(base).render == "reader"
    assert parse([*base, *PRODUCT]).render == "product"
    with pytest.raises(SystemExit):
        parse([*base, "--render", "agent"])
    assert "invalid choice" in capsys.readouterr().err


def test_the_help_text_says_what_the_option_measures_and_what_it_does_not() -> None:
    action = next(a for a in qa_bench._parser()._actions if a.dest == "render")
    text = " ".join((action.help or "").split())
    assert "the block that the product injects" in text
    assert "no reader prompt and no system prompt" in text
    assert "not a coding agent" in text


# --- what the reader gets ---------------------------------------------------------------------


async def test_the_product_reader_gets_the_block_the_question_and_the_wrapper_only(
    tmp_path: Path, endpoint_env: None
) -> None:
    stub = ReplyStub()
    assert await product_run(tmp_path, tmp_path / "run", stub) == 0
    prompts = stub.prompts[READER]
    assert len(prompts) == len(rows_of(tmp_path / "run", "read")) > 0
    for prompt in prompts:
        assert prompt.startswith(f"<recalled_memory>\n{injection._HEADER}\n\n")
        assert re.search(r"\n\nQuestion: [^\n]+\n" + re.escape(WRAPPER) + r"$", prompt)
        assert prompt.count("\n\nQuestion: ") == 1
        assert "Recalled memories:" not in prompt and "You answer a question" not in prompt
    recalled = {row["id"]: row["block"] for row in rows_of(tmp_path / "run", "recall")}
    assert sorted(p.split("\n\nQuestion: ")[0] for p in prompts) == sorted(recalled.values())


async def test_the_product_reader_gets_no_system_prompt(tmp_path: Path, endpoint_env: None) -> None:
    stub = ReplyStub()
    assert await product_run(tmp_path, tmp_path / "run", stub) == 0
    reader_bodies = [body for body in stub.bodies if body["model"] == READER]
    assert reader_bodies
    for body in reader_bodies:
        assert "system" not in body
        assert [message["role"] for message in body["messages"]] == ["user"]


async def test_the_product_reader_sends_the_same_request_fields_as_the_reader_render(
    tmp_path: Path, endpoint_env: None
) -> None:
    reader_stub, product_stub = ReplyStub(), ReplyStub()
    assert await real_run(tmp_path, tmp_path / "reader", reader_stub) == 0
    assert await product_run(tmp_path, tmp_path / "product", product_stub) == 0
    first = next(b for b in reader_stub.bodies if b["model"] == READER)
    second = next(b for b in product_stub.bodies if b["model"] == READER)
    assert first.keys() == second.keys()
    assert {k: v for k, v in first.items() if k != "messages"} == {
        k: v for k, v in second.items() if k != "messages"
    }


async def test_the_block_of_a_dated_question_ends_its_header_with_the_question_date(
    tmp_path: Path, endpoint_env: None
) -> None:
    date = "2023/05/30 (Tue) 23:40"
    questions = [{**entry, "question_date": date} for entry in longmemeval_bench._SMOKE_QUESTIONS]
    dataset = tmp_path / "lme.json"
    dataset.write_text(json.dumps(questions), encoding="utf-8")
    stub, out = ReplyStub(), tmp_path / "run"
    argv = ["--benchmark", "longmemeval", "--dataset", str(dataset), "--out", str(out), "--yes"]
    assert await _qa(*argv, *PRODUCT, client_options=_client_options(stub, FakeTime())) == 0
    blocks = [row["block"] for row in rows_of(out, "recall") if row["block"]]
    assert blocks
    for block in blocks:
        assert block.startswith(
            f"<recalled_memory>\n{injection._HEADER}\nThe current date is {date}.\n\n"
        )
    sent = [p for p in stub.prompts[READER] if p.startswith("<recalled_memory>")]
    assert sent and all(f"\nThe current date is {date}.\n\n" in p for p in sent)


async def test_a_question_with_no_date_gets_the_header_with_no_date_line(
    tmp_path: Path, qa_env: None
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo", *PRODUCT)) == 0
    blocks = [row["block"] for row in rows_of(out, "recall") if row["block"]]
    assert blocks and all("The current date is" not in block for block in blocks)


# --- what the judge gets ----------------------------------------------------------------------


async def test_the_judge_reads_the_text_after_the_last_answer_marker(
    tmp_path: Path, endpoint_env: None
) -> None:
    stub = ReplyStub(NOTES_REPLY)
    assert await product_run(tmp_path, tmp_path / "run", stub) == 0
    assert stub.prompts[JUDGE]
    for prompt in stub.prompts[JUDGE]:
        assert "forty two" in prompt and "the relevant line is the first one" not in prompt
    for row in rows_of(tmp_path / "run", "read"):
        assert row["answer"] == "forty two"
        assert row["reply"] == NOTES_REPLY.strip() and row["marked"] is True
        assert row["dated_from_mapping"] == 0
    assert _summary(tmp_path / "run")["unmarked_replies"] == 0


async def test_the_judge_reads_the_whole_reply_when_it_has_no_answer_marker(
    tmp_path: Path, endpoint_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    stub = ReplyStub("  only notes, no answer line  ")
    assert await product_run(tmp_path, tmp_path / "run", stub) == 0
    assert all("only notes, no answer line" in prompt for prompt in stub.prompts[JUDGE])
    rows = rows_of(tmp_path / "run", "read")
    assert all(r["answer"] == r["reply"] == "only notes, no answer line" for r in rows)
    assert all(r["marked"] is False for r in rows)
    summary = _summary(tmp_path / "run")
    assert summary["unmarked_replies"] == len(rows)
    assert f"reader replies with no 'Answer:' line (the whole reply was judged): {len(rows)}" in (
        capsys.readouterr().out
    )


async def test_a_product_smoke_run_finishes_offline_for_both_benchmarks(
    tmp_path: Path, qa_env: None
) -> None:
    for benchmark in ("locomo", "longmemeval"):
        out = tmp_path / benchmark
        assert await _qa(*_smoke_args(out, benchmark, *PRODUCT)) == 0
        assert (out / "DONE").exists() and _summary(out)["complete"]
        assert _summary(out)["unmarked_replies"] == 0
        assert all(row["marked"] for row in rows_of(out, "read"))
        assert not any(row["answer"].startswith("Notes:") for row in rows_of(out, "read"))


# --- the manifest -----------------------------------------------------------------------------


async def test_the_product_manifest_records_the_render_and_its_own_prompt_hash(
    tmp_path: Path, qa_env: None
) -> None:
    default, product = tmp_path / "default", tmp_path / "product"
    assert await _qa(*_smoke_args(default, "locomo")) == 0
    assert await _qa(*_smoke_args(product, "locomo", *PRODUCT)) == 0
    manifest = manifest_of(product)
    assert manifest["settings"]["render"] == "product"
    reader = manifest["reader"]
    assert reader["prompt_version"] == "product"
    assert reader["prompt_sha256"] == _qa_judge.text_sha256(_qa_render.PRODUCT_TEMPLATE)
    old, new = _without_timing(manifest_of(default)), _without_timing(manifest)
    for item in (old, new):
        item["reader"] = {k: v for k, v in item["reader"].items() if not k.startswith("prompt_")}
        item["settings"] = {k: v for k, v in item["settings"].items() if k != "render"}
    assert old == new


# --- the two options together -----------------------------------------------------------------


@pytest.mark.parametrize("version", ["v2", "v3"])
async def test_the_reader_prompt_option_is_refused_with_the_product_render(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str], version: str
) -> None:
    out = tmp_path / "run"
    with pytest.raises(SystemExit) as stop:
        await _qa(*_smoke_args(out, "locomo", *PRODUCT, "--reader-prompt", version))
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert "--reader-prompt does not apply with --render product" in err
    assert "sends no reader prompt" in err
    assert not out.exists()


# --- resume -----------------------------------------------------------------------------------


async def test_resume_refuses_a_mix_of_the_renders_and_accepts_the_same_one(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    reader, product = tmp_path / "reader", tmp_path / "product"
    assert await _qa(*_smoke_args(reader, "locomo")) == 0
    assert await _qa(*_smoke_args(product, "locomo", *PRODUCT)) == 0
    capsys.readouterr()
    assert await _qa(*_smoke_args(reader, "locomo", "--resume", *PRODUCT)) == 1
    err = capsys.readouterr().err
    assert "it read with --reader-prompt v3 and this run asks for --render product." in err
    assert await _qa(*_smoke_args(product, "locomo", "--resume")) == 1
    err = capsys.readouterr().err
    assert (
        "it read with --render product and this run asks for --reader-prompt v3 (the default)."
        in err
    )
    assert await _qa(*_smoke_args(reader, "locomo", "--resume")) == 0
    assert await _qa(*_smoke_args(product, "locomo", "--resume", *PRODUCT)) == 0


# --- the estimate -----------------------------------------------------------------------------


async def test_the_product_estimate_moves_only_the_reader_input(
    qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    reports = []
    for extra in ([], ["--render", "reader"], [*PRODUCT]):
        assert await _qa("--benchmark", "locomo", "--smoke", "--estimate", "--json", *extra) == 0
        reports.append(json.loads(capsys.readouterr().out))
    default, explicit, product = reports
    assert default == explicit
    assert product["stages"]["read"]["input_tokens"] != default["stages"]["read"]["input_tokens"]
    for report in (default, product):
        report["stages"]["read"].pop("input_tokens")
        report.pop("totals", None)
    assert default["stages"] == product["stages"]


async def test_the_product_estimate_leaves_the_settings_unformed_for_the_store_path(
    qa_env: None,
) -> None:
    assert await _qa("--benchmark", "locomo", "--smoke", "--estimate", *PRODUCT) == 0
    assert get_memory_settings.cache_info().currsize == 0


async def test_a_product_run_keeps_its_store_inside_the_run_directory(
    tmp_path: Path, qa_env: None
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo", *PRODUCT)) == 0
    assert (out / "store" / "benchmark.db").is_file()


# --- --from-run -------------------------------------------------------------------------------


@pytest.mark.parametrize("direction", ["to-product", "from-product"])
async def test_from_run_takes_a_copy_that_differs_in_the_render(
    tmp_path: Path, endpoint_env: None, direction: str
) -> None:
    source_flags, copy_flags = ([], [*PRODUCT]) if direction == "to-product" else ([*PRODUCT], [])
    source = tmp_path / "source"
    assert await real_run(tmp_path, source, Stub(), *source_flags) == 0
    before = fingerprint(source)
    assert await derive(tmp_path, source, "copy", None, *copy_flags) == 0
    copy = tmp_path / "copy"
    assert files_of(copy) == CORPUS_FILES
    old, new = manifest_of(source)["settings"], manifest_of(copy)["settings"]
    assert (old.get("render"), new.get("render")) == (
        (None, "product") if direction == "to-product" else ("product", None)
    )
    assert fingerprint(source) == before


async def test_a_cell_of_a_product_copy_reads_with_the_product_render(
    tmp_path: Path, endpoint_env: None
) -> None:
    source = tmp_path / "source"
    assert await real_run(tmp_path, source, Stub()) == 0
    assert await derive(tmp_path, source, "copy", None, *PRODUCT) == 0
    stub = ReplyStub()
    argv = _real_args(tmp_path / "copy", _locomo_file(tmp_path), *OPTIONS, "--resume", *PRODUCT)
    stages = ("--stages", "recall,read,judge,report")
    assert await _qa(*argv, *stages, client_options=_client_options(stub, FakeTime())) == 0
    assert stub.prompts[READER] and all(
        p.startswith(f"<recalled_memory>\n{injection._HEADER}\n\n") for p in stub.prompts[READER]
    )


async def test_a_smoke_copy_of_a_default_render_run_reads_with_the_product_render(
    tmp_path: Path, qa_env: None
) -> None:
    source, copy = tmp_path / "source", tmp_path / "copy"
    ceiling = ("--max-chars", "8000")
    assert await _qa(*_smoke_args(source, "locomo", *ceiling)) == 0
    arm = [*_smoke_args(copy, "locomo", *ceiling), "--from-run", str(source), *PRODUCT]
    assert await _qa(*arm) == 0
    assert {"ingest.jsonl", "store/benchmark.db"} <= files_of(copy) <= CORPUS_FILES
    assert manifest_of(copy)["settings"]["render"] == "product"
    assert manifest_of(copy)["from_run"]["runId"] == "source"
    stages = ("--stages", "recall,read,judge,report")
    assert await _qa(*_smoke_args(copy, "locomo", *ceiling, "--resume", *PRODUCT, *stages)) == 0
    assert _summary(copy)["complete"] and _summary(copy)["unmarked_replies"] == 0
    assert all(row["block"] for row in rows_of(copy, "recall") if row["memories"])


async def test_a_twin_copy_refuses_a_difference_in_the_render(
    tmp_path: Path, endpoint_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "source"
    assert await real_run(tmp_path, source, Stub()) == 0
    capsys.readouterr()
    assert await derive(tmp_path, source, "twin", None, "--only-gate-differs", *PRODUCT) == 1
    assert "settings.render" in capsys.readouterr().err


def test_the_arm_check_lets_the_render_differ_and_the_reader_template_hash_follow() -> None:
    stored: dict[str, Any] = {
        "settings": {"k": 150},
        "reader": {"prompt_version": "v3", "prompt_sha256": V3_PIN, "model": "m"},
    }
    arm: dict[str, Any] = {
        "settings": {"k": 150, "render": "product"},
        "reader": {
            "prompt_version": "product",
            "prompt_sha256": _qa_judge.text_sha256(_qa_render.PRODUCT_TEMPLATE),
            "model": "m",
        },
    }
    assert qa_bench._arm_differences(stored, arm) is None
    assert qa_bench._arm_differences(arm, stored) is None
    assert (
        qa_bench._arm_differences(stored, {**arm, "reader": {**arm["reader"], "model": "n"}})
        == "reader.model"
    )


def test_the_allowed_settings_name_the_render() -> None:
    assert "render" in _qa_arms.ALLOWED_SETTINGS
    assert BASE_URL and KEY


# --- the ceiling in the estimate ---------------------------------------------------------------


def _long_corpus_plan() -> tuple[qa_bench.Plan, qa_bench.Spec]:
    spec = qa_bench.SPECS["locomo"]
    plan = qa_bench.load_plan(
        spec,
        smoke=True,
        dataset=None,
        include_adversarial=False,
        limit=None,
        seed=0,
        sample_per_type=None,
    )
    turns = tuple(
        _common.Turn(f"t{n}", "user", "user", f"turn {n} " + "w" * 290) for n in range(400)
    )
    case = _common.Case(
        plan.cases[0].user_id, (_common.Session("s1", "1 May 2023", None, turns),), ()
    )
    item = dataclasses.replace(plan.items[0], case=case.user_id)
    return dataclasses.replace(plan, cases=(case,), items=(item,)), spec


def _read_input(plan: qa_bench.Plan, spec: qa_bench.Spec, **options: Any) -> tuple[int, int]:
    estimate = qa_bench.build_estimate(plan, spec, k=150, reader_max_tokens=256, **options)
    read = next(e for e in estimate if e.stage == "read")
    return read.input.low, read.input.high


def test_the_product_estimate_caps_the_recalled_characters_at_the_injection_ceiling() -> None:
    plan, spec = _long_corpus_plan()
    reader = _read_input(plan, spec)
    product = _read_input(plan, spec, render="product")
    ceiling = qa_bench._qa_cost.Basis().reader.tokens(24000)
    assert reader[1] > ceiling + ceiling // 2
    assert ceiling <= product[0] <= product[1] < ceiling + ceiling // 4
    assert _read_input(plan, spec, render="product", max_chars=24000) == product


def test_the_estimate_follows_max_chars_down_but_never_above_the_ceiling() -> None:
    plan, spec = _long_corpus_plan()
    sizes = {
        limit: _read_input(plan, spec, render="product", max_chars=limit)[1]
        for limit in (200, 2000, 8000, 24000, None)
    }
    assert sizes[200] < sizes[2000] < sizes[8000] < sizes[24000] == sizes[None]
    assert _qa_render.ceiling_chars(None) == 24000
    assert _qa_render.ceiling_chars(8000) == 8000


def test_the_reader_render_estimate_is_unchanged_by_max_chars() -> None:
    plan, spec = _long_corpus_plan()
    assert _read_input(plan, spec, max_chars=200) == _read_input(plan, spec)


# --- the session dates of the rows -------------------------------------------------------------


def _session(number: int, when: str, ts: str | None) -> _common.Session:
    return _common.Session(f"s{number}", when, ts, ())


def _row(row_id: int, session: str | None, ts: str = "2026-11-24T18:55:01Z") -> dict[str, Any]:
    return {
        "id": row_id,
        "tier": "episodic",
        "role": "user",
        "sessionId": session,
        "ts": ts,
        "content": f"line {row_id}",
    }


SESSIONS = (
    _session(1, "2023/09/10", "2023-09-10T08:00:00+00:00"),
    _session(2, "2023/01/05", "2023-01-05T21:30:00+00:00"),
    _session(3, "2023/05/20", "2023-05-20T02:21:00+00:00"),
)


def test_rows_with_ingest_times_render_in_the_order_of_their_session_dates() -> None:
    rows = [_row(5, "s3"), _row(1, "s1"), _row(3, "s2"), _row(2, "s1"), _row(4, "s2")]
    dated = _qa_render.session_dated(rows, SESSIONS, {})
    assert [row["id"] for row in dated] == [5, 1, 3, 2, 4]
    assert {row["id"]: row["ts"] for row in dated} == {
        3: "2023-01-05T21:30:00Z",
        4: "2023-01-05T21:30:01Z",
        5: "2023-05-20T02:21:00Z",
        1: "2023-09-10T08:00:00Z",
        2: "2023-09-10T08:00:01Z",
    }
    block = _qa_render.product_block(dated, now=None, max_chars=None)
    lines = [line for line in block.splitlines() if line.startswith("[2023-")]
    assert [line.split("]")[0] for line in lines] == [
        "[2023-01-05T21:30:00Z",
        "[2023-01-05T21:30:01Z",
        "[2023-05-20T02:21:00Z",
        "[2023-09-10T08:00:00Z",
        "[2023-09-10T08:00:01Z",
    ]
    assert [line.split(": ")[1] for line in lines] == [
        "line 3",
        "line 4",
        "line 5",
        "line 1",
        "line 2",
    ]


def test_the_block_equals_the_product_renderer_called_on_the_dated_rows() -> None:
    rows = [_row(5, "s3"), _row(1, "s1"), _row(3, "s2")]
    dated = _qa_render.session_dated(rows, SESSIONS, {})
    block = _qa_render.product_block(dated, now="8 May 2023", max_chars=None)
    produced = injection.build_recalled_memory_block_with_ids(
        [dict(row) for row in dated], now="8 May 2023", max_chars=None
    ).text
    assert block == produced
    assert [row["ts"] for row in dated] != [row["ts"] for row in rows]
    assert all(row["content"] == old["content"] for row, old in zip(dated, rows, strict=True))


def test_a_haystack_that_does_not_ascend_still_renders_oldest_first() -> None:
    assert [s.ts for s in SESSIONS] != sorted(s.ts for s in SESSIONS if s.ts)
    rows = [_row(n, f"s{n}") for n in (1, 2, 3)]
    stamps = [row["ts"] for row in _qa_render.session_dated(rows, SESSIONS, {})]
    assert stamps == ["2023-09-10T08:00:00Z", "2023-01-05T21:30:00Z", "2023-05-20T02:21:00Z"]
    block = _qa_render.product_block(
        _qa_render.session_dated(rows, SESSIONS, {}), now=None, max_chars=None
    )
    assert block.index("line 2") < block.index("line 3") < block.index("line 1")


def test_a_long_session_does_not_pass_the_session_after_it() -> None:
    sessions = (
        _session(1, "a", "2023-01-01T10:00:00+00:00"),
        _session(2, "b", "2023-01-01T10:00:30+00:00"),
    )
    rows = [_row(n, "s1") for n in range(1, 91)] + [_row(100, "s2")]
    dated = _qa_render.session_dated(rows, sessions, {})
    stamps = [row["ts"] for row in dated]
    assert stamps == sorted(stamps) and len(set(stamps)) == len(stamps)
    assert dated[-1]["ts"] > dated[-2]["ts"]


def test_a_row_that_covers_several_sessions_takes_the_latest_one() -> None:
    row = _row(7, None)
    dated = _qa_render.session_dated([row], SESSIONS, {7: ("s2", "s3")})
    assert dated[0]["ts"] == "2023-05-20T02:21:00Z"


def test_a_row_without_a_dated_session_keeps_its_own_time() -> None:
    sessions = (*SESSIONS, _session(4, "session 4", None))
    rows = [
        _row(1, "s4", "2026-01-01T00:00:00Z"),
        _row(2, None, "2026-01-02T00:00:00Z"),
        _row(3, "s9"),
    ]
    assert _qa_render.session_dated(rows, sessions, {}) == rows
    assert _qa_render.session_dated([], sessions, {}) == []


def test_session_dated_does_not_change_its_input() -> None:
    rows = [_row(1, "s1")]
    before = copy.deepcopy(rows)
    _qa_render.session_dated(rows, SESSIONS, {})
    assert rows == before


# --- the whole path on a store that the runner wrote ---------------------------------------------


async def test_a_product_run_renders_the_session_dates_in_order_for_a_haystack_that_does_not_ascend(
    tmp_path: Path, endpoint_env: None
) -> None:
    entry = copy.deepcopy(
        next(e for e in longmemeval_bench._SMOKE_QUESTIONS if e["question_id"] == "smoke-ms")
    )
    entry["haystack_dates"] = [
        "2023/04/20 (Thu) 20:45",
        "2023/02/02 (Thu) 18:00",
        "2023/03/15 (Wed) 07:30",
    ]
    entry["question"] = "cats kettle vinegar kitten window sunny descale adopted settling rinse"
    dataset = tmp_path / "lme.json"
    dataset.write_text(json.dumps([entry]), encoding="utf-8")
    out, stub = tmp_path / "run", ReplyStub()
    argv = [
        "--benchmark", "longmemeval", "--dataset", str(dataset), "--out", str(out), "--yes",
        "--k", "10", "--selection", "off", *OPTIONS, *PRODUCT,
    ]  # fmt: skip
    assert await _qa(*argv, client_options=_client_options(stub, FakeTime())) == 0
    (row,) = rows_of(out, "recall")
    lines = [line for line in row["block"].splitlines() if line.startswith("[2023-")]
    assert len(lines) == 6
    stamps = [line[1 : line.index("]")] for line in lines]
    assert stamps == sorted(stamps) and len(set(stamps)) == 6
    wanted = {"2023/02/02": "2023-02-02", "2023/03/15": "2023-03-15", "2023/04/20": "2023-04-20"}
    for line in lines:
        written = re.search(r"\[(\d{4}/\d\d/\d\d) ", line)
        assert written and line.startswith(f"[{wanted[written.group(1)]}T")
    assert [line.split("]")[0][1:11] for line in lines] == (
        ["2023-02-02"] * 2 + ["2023-03-15"] * 2 + ["2023-04-20"] * 2
    )
    assert row["block"].startswith(f"<recalled_memory>\n{injection._HEADER}\n")
    assert stub.prompts[READER][0].startswith(row["block"])
