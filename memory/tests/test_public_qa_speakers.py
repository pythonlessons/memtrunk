"""The named-speakers ingest of the public QA runner: ``--speakers name``.

LoCoMo has two human speakers, and the loader gives the second one the role ``assistant``. The
option captures both as ``user`` rows that start with the speaker name. The tests run offline over
the smoke dataset or over a recording client. No test makes a network call.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import _common, locomo_bench, qa_bench  # noqa: E402
from tests.qa_stub import reset_process_state  # noqa: E402
from tests.test_public_benchmarks import _captioned_case  # noqa: E402
from tests.test_public_qa_hook import _query, manifest_of, rows_of  # noqa: E402
from tests.test_public_qa_runner import _qa, _smoke_args  # noqa: E402


@pytest.fixture
def qa_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    saved = dict(os.environ)
    for name in [n for n in os.environ if n.startswith(("MEMTRUNK_QA_", "MEMORY_"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    yield
    os.environ.clear()
    os.environ.update(saved)
    reset_process_state()


class Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, arguments))
        return {"isError": False, "structuredContent": {"remembered_ids": [len(self.calls)]}}

    def captured(self) -> list[dict[str, Any]]:
        (turns,) = (a["turns"] for n, a in self.calls if n == "memory_capture_turn")
        return turns

    def remembered(self) -> list[str]:
        return [a["content"] for n, a in self.calls if n == "memory_remember"]


async def _record(case: _common.Case, **options: Any) -> tuple[Recorder, dict[int, str]]:
    recorder = Recorder()
    return recorder, await _common.ingest(recorder, case, **options)  # type: ignore[arg-type]


# --- the capture payload ----------------------------------------------------------------------


async def test_the_named_mode_captures_both_speakers_as_user_with_the_name_in_the_text(
    tmp_path: Path,
) -> None:
    case = _captioned_case(tmp_path)
    recorder, _ = await _record(case, speakers="name")
    captured = recorder.captured()
    assert {turn["role"] for turn in captured} == {"user"}
    assert [turn["content"] for turn in captured] == [
        "Ana: Look at my dog. [image: a brown dog]",
        "Ben: He is cute.",
        "Ana: Thanks.",
        "Ben: See this.",
        "Ana: A sunset. [image: a red sky]",
    ]


async def test_the_named_mode_keeps_the_ids_the_timestamp_and_the_count_of_the_capture(
    tmp_path: Path,
) -> None:
    case = _captioned_case(tmp_path)
    plain, named = [(await _record(case, speakers=mode))[0].captured() for mode in ("role", "name")]
    assert len(named) == len(plain) == len(case.sessions[0].turns)
    for old, new in zip(plain, named, strict=True):
        assert {k: v for k, v in new.items() if k not in ("role", "content")} == {
            k: v for k, v in old.items() if k not in ("role", "content")
        }
        assert old["turn_id"].startswith(case.sessions[0].id)


async def test_the_default_capture_keeps_the_role_and_the_bare_text(tmp_path: Path) -> None:
    case = _captioned_case(tmp_path)
    recorder, _ = await _record(case)
    assert [(t["role"], t["content"]) for t in recorder.captured()] == [
        ("user", "Look at my dog. [image: a brown dog]"),
        ("assistant", "He is cute."),
        ("user", "Thanks."),
        ("assistant", "See this."),
        ("user", "A sunset. [image: a red sky]"),
    ]
    assert recorder.captured() == (await _record(case, speakers="role"))[0].captured()


async def test_the_named_mode_leaves_the_remembered_copy_and_the_gold_map_as_they_are(
    tmp_path: Path,
) -> None:
    case = _captioned_case(tmp_path)
    (plain, plain_refs), (named, named_refs) = [
        await _record(case, speakers=mode) for mode in ("role", "name")
    ]
    session, turns = case.sessions[0], case.sessions[0].turns
    assert named.remembered() == plain.remembered()
    assert named.remembered() == [_common._memory_text(session, t) for t in turns]
    assert named.remembered()[0] == (f"[{session.when}] Ana: Look at my dog. [image: a brown dog]")
    assert named_refs == plain_refs
    assert sorted(named_refs.values()) == sorted(t.ref for t in turns)


# --- a whole smoke run ------------------------------------------------------------------------


def _captured_rows(run: Path) -> list[tuple[Any, ...]]:
    return _query(run, "select role, content, sessionId, ts from memory_capture_turn order by id")


async def test_a_named_run_stores_user_rows_that_start_with_the_speaker(
    tmp_path: Path, qa_env: None
) -> None:
    named, plain = tmp_path / "named", tmp_path / "plain"
    assert await _qa(*_smoke_args(named, "locomo", "--stages", "ingest", "--speakers", "name")) == 0
    assert await _qa(*_smoke_args(plain, "locomo", "--stages", "ingest")) == 0
    turns = [t for case in locomo_bench.smoke_cases() for s in case.sessions for t in s.turns]
    assert len(turns) > 0
    rows = _captured_rows(named)
    assert {r[0] for r in rows} == {"user"}
    assert sorted(r[1] for r in rows) == sorted(f"{t.speaker}: {t.text}" for t in turns)
    base = _captured_rows(plain)
    assert {r[0] for r in base} == {"user", "assistant"}
    assert [r[2:] for r in rows] == [r[2:] for r in base]
    episodic = "select content, sessionId, role from session_memory where tier = 'episodic'"
    assert _query(named, episodic + " order by id") == _query(plain, episodic + " order by id")


async def test_the_gold_map_of_a_named_run_equals_the_map_of_a_default_run(
    tmp_path: Path, qa_env: None
) -> None:
    named, plain = tmp_path / "named", tmp_path / "plain"
    common = ("--stages", "ingest", "--max-chars", "8000")
    assert await _qa(*_smoke_args(named, "locomo", *common, "--speakers", "name")) == 0
    assert await _qa(*_smoke_args(plain, "locomo", *common)) == 0
    named_gold, plain_gold = (
        {r["id"].split("~")[0]: r["refs"] for r in rows_of(run, "gold")} for run in (named, plain)
    )
    assert named_gold == plain_gold
    smoke_refs = {t.ref for c in locomo_bench.smoke_cases() for s in c.sessions for t in s.turns}
    assert {ref for refs in named_gold.values() for ref in refs.values()} == smoke_refs


# --- the manifest -----------------------------------------------------------------------------


async def test_only_a_named_run_records_the_speakers_setting(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_INJECTION_MAX_CHARS", "8000")
    monkeypatch.setenv("MEMORY_MAX_PER_SESSION", "3")
    monkeypatch.setenv("MEMORY_FUSION_RRF_K", "60")
    named, plain, explicit = tmp_path / "named", tmp_path / "plain", tmp_path / "explicit"
    assert await _qa(*_smoke_args(named, "locomo", "--stages", "ingest", "--speakers", "name")) == 0
    assert await _qa(*_smoke_args(plain, "locomo", "--stages", "ingest")) == 0
    assert (
        await _qa(*_smoke_args(explicit, "locomo", "--stages", "ingest", "--speakers", "role")) == 0
    )
    assert manifest_of(named)["settings"]["speakers"] == "name"
    assert "speakers" not in manifest_of(plain)["settings"]
    assert manifest_of(explicit)["settings"] == manifest_of(plain)["settings"]
    assert set(manifest_of(plain)["settings"]) == {
        "smoke",
        "k",
        "seed",
        "limit",
        "include_adversarial",
        "model_mismatch",
        "captions",
    }


async def test_resume_refuses_a_run_made_with_the_other_speakers_mode(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    named, plain = tmp_path / "named", tmp_path / "plain"
    assert await _qa(*_smoke_args(named, "locomo", "--stages", "ingest", "--speakers", "name")) == 0
    assert await _qa(*_smoke_args(plain, "locomo", "--stages", "ingest")) == 0
    capsys.readouterr()
    assert await _qa(*_smoke_args(plain, "locomo", "--resume", "--speakers", "name")) == 1
    error = capsys.readouterr().err
    assert "--resume" in error and "--speakers role" in error and "--speakers name" in error
    assert "ingest the dataset again" in error
    assert await _qa(*_smoke_args(named, "locomo", "--resume")) == 1
    error = capsys.readouterr().err
    assert "--speakers name" in error and "--speakers role" in error
    assert await _qa(*_smoke_args(named, "locomo", "--resume", "--speakers", "name")) == 0
    assert await _qa(*_smoke_args(plain, "locomo", "--resume")) == 0


async def test_from_run_refuses_a_corpus_made_with_the_other_speakers_mode(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    named, plain = tmp_path / "named", tmp_path / "plain"
    assert (
        await _qa(*_smoke_args(named, "locomo", "--max-chars", "8000", "--speakers", "name")) == 0
    )
    assert await _qa(*_smoke_args(plain, "locomo", "--max-chars", "8000")) == 0
    capsys.readouterr()
    argv = ["--from-run", str(plain), "--max-chars", "8000", "--speakers", "name"]
    assert await _qa(*_smoke_args(tmp_path / "one", "locomo", *argv)) == 1
    error = capsys.readouterr().err
    assert "--from-run" in error and "--speakers role" in error and "--speakers name" in error
    argv = ["--from-run", str(named), "--max-chars", "8000"]
    assert await _qa(*_smoke_args(tmp_path / "two", "locomo", *argv)) == 1
    assert "--speakers name" in capsys.readouterr().err
    assert not (tmp_path / "one").exists() and not (tmp_path / "two").exists()
    argv = ["--from-run", str(named), "--max-chars", "8000", "--speakers", "name", "--k", "5"]
    assert await _qa(*_smoke_args(tmp_path / "three", "locomo", *argv)) == 0
    assert manifest_of(tmp_path / "three")["settings"]["speakers"] == "name"


# --- the refusals and the estimate ------------------------------------------------------------


def test_the_named_mode_is_refused_for_longmemeval(
    qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        qa_bench.main(["--benchmark", "longmemeval", "--smoke", "--speakers", "name"])
    error = capsys.readouterr().err
    assert "--speakers name" in error and "LoCoMo only" in error and "real assistant" in error


def test_the_named_mode_is_refused_with_the_hook_ingest(
    qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        qa_bench.main(
            ["--benchmark", "locomo", "--smoke", "--speakers", "name", "--ingest", "hook"]
        )
    error = capsys.readouterr().err
    assert "--speakers name" in error and "--ingest hook" in error and "real role" in error


def test_the_option_accepts_only_role_and_name(
    qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        qa_bench.main(["--benchmark", "locomo", "--smoke", "--speakers", "both"])
    assert "invalid choice" in capsys.readouterr().err


async def test_the_estimate_of_a_named_run_equals_the_default_estimate(
    qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    reports = []
    for extra in ([], ["--speakers", "name"]):
        assert await _qa("--benchmark", "locomo", "--smoke", "--estimate", "--json", *extra) == 0
        reports.append(json.loads(capsys.readouterr().out))
    assert reports[0] == reports[1]
    assert reports[0]["stages"]["ingest"]["memory_calls"] > 0
