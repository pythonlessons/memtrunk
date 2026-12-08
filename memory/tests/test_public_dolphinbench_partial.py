"""The judge-less partial grading of the DolphinBench runner.

``memtrunk_benchmarks`` lives beside ``memory/``. A ``memory/`` lifted out on its own skips this
file. The first group of tests runs against small stand-ins for the DolphinBench host modules,
so it needs no clone. The second group needs a clone named by ``DOLPHINBENCH_ROOT`` and runs the
real graders and the real runner on hand-built tool traces. No test reaches a network. Each test
turns the network entry points into errors.
"""

from __future__ import annotations

import ast
import importlib
import json
import os
import re
import socket
import sys
import types
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

import memtrunk_benchmarks  # noqa: E402
from memtrunk_benchmarks.dolphinbench import partial  # noqa: E402

PARTIAL_SOURCE = Path(memtrunk_benchmarks.__path__[0]) / "dolphinbench" / "partial.py"
SUMMARY_KEYS = {
    "schema",
    "grading",
    "leaderboard_valid",
    "reason",
    "warning",
    "tests",
    "passed",
    "failed",
    "undecided",
    "score_lower",
    "score_upper",
    "personas",
    "judge_dependent_tests",
}
HOST_MODULES = (
    "graders",
    "graders.llm_judge",
    "graders.mechanical",
    "harness",
    "harness.submission",
    "harness.durable_json",
    "harness.runner",
)


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a test reached for the network")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def tree(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def fake_spec(test_id: str, assertions: list[dict], trace: list[dict]) -> dict:
    return {
        "id": test_id,
        "test": f"message {test_id}",
        "trace": trace,
        "grade": {"type": "tool_trace", "config": {"assertions": assertions}},
    }


CALLED = {"type": "tool", "tool": "a"}
JUDGED = {"type": "judge"}
BATCH = {"type": "batch", "ids": ["one", "two"]}
INVERSE = {"type": "inverse"}


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Install stand-ins for the host modules. The stand-in judge fails the test when it runs."""
    state = SimpleNamespace(agent_calls=0, configs=[], saved=[], context=None, verified=[])

    def real_field_value(value: Any, criterion: str, context: str = "", config: Any = None) -> dict:
        raise AssertionError("the real judge ran")

    def real_action_fields(**kwargs: Any) -> dict:
        raise AssertionError("the real action judge ran")

    judge = types.ModuleType("graders.llm_judge")
    judge.judge_field_value = real_field_value  # type: ignore[attr-defined]
    judge.judge_action_fields = real_action_fields  # type: ignore[attr-defined]
    state.real_functions = (real_field_value, real_action_fields)
    state.judge = judge

    def grade_tool_trace(calls: list[dict], config: dict, test_message: str = "") -> dict:
        state.configs.append(config)
        config["touched"] = True
        details = []
        for index, check in enumerate(config["assertions"]):
            if check["type"] == "tool":
                ok = any(call["tool"] == check["tool"] for call in calls)
            elif check["type"] == "judge":
                ok = (
                    bool(calls)
                    and judge.judge_field_value("v", "c", config={"raise_on_error": 1})["ok"]
                )
            elif check["type"] == "batch":
                fields = [{"check_id": name} for name in check["ids"]]
                verdicts = judge.judge_action_fields(call={}, fields=fields, request="", today="")
                ok = all(verdicts[name]["ok"] for name in check["ids"])
            else:
                ok = not judge.judge_field_value("v", "c")["ok"]
            details.append({"name": f"check{index}", "ok": ok})
        return {"passed": all(d["ok"] for d in details), "details": details}

    mechanical = types.ModuleType("graders.mechanical")
    mechanical.grade_tool_trace = grade_tool_trace  # type: ignore[attr-defined]

    submission = types.ModuleType("harness.submission")
    submission.grading_calls = lambda row, label: row["calls"]  # type: ignore[attr-defined]
    submission.load_json = json.loads  # type: ignore[attr-defined]

    def save_json(path: Path, value: Any) -> None:
        state.saved.append(path)
        write_json(path, value)

    durable = types.ModuleType("harness.durable_json")
    durable.save_json = save_json  # type: ignore[attr-defined]

    runner = types.ModuleType("harness.runner")

    class FakeRunner:
        def __init__(self, release: dict, directory: Path, adapter: Any) -> None:
            self.release, self.directory, self.adapter = release, directory, adapter

        def _execute(self, phase: str, persona: str, spec: dict) -> dict:
            path = self.directory / phase / persona / f"{str(spec['id']).zfill(3)}.json"
            if path.exists():
                return read_json(path)
            state.agent_calls += 1
            evidence = {"row": {"calls": spec["trace"]}}
            write_json(path, evidence)
            return evidence

        def _saved_cost(self, phase: str) -> float:
            path = self.directory / "costs" / f"{phase}.json"
            if not path.exists():
                raise ValueError(f"Missing {phase} cost")
            return read_json(path)["total_cost_usd"]

        def evaluate(self) -> None:
            write_json(self.directory / "grades" / "official.json", {})
            write_json(self.directory / "costs" / "tests.json", {"total_cost_usd": 0.0})

    def main(argv: list[str]) -> int:
        release, directory, adapter = state.context
        getattr(runner.Runner(release, directory, adapter), argv[0])()
        return 0

    runner.Runner = FakeRunner  # type: ignore[attr-defined]
    runner.main = main  # type: ignore[attr-defined]
    state.runner = runner
    state.base = FakeRunner

    package_modules = {
        "graders": types.ModuleType("graders"),
        "harness": types.ModuleType("harness"),
    }
    for name, module in {
        **package_modules,
        "graders.llm_judge": judge,
        "graders.mechanical": mechanical,
        "harness.submission": submission,
        "harness.durable_json": durable,
        "harness.runner": runner,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return state


def make_output(tmp_path: Path, host: SimpleNamespace, release: dict) -> Path:
    output = tmp_path / "out"
    for persona in release:
        write_json(output / "checkpoints" / f"{persona}.json", {"frozen": persona})
    write_json(output / "costs" / "ingestion.json", {"total_cost_usd": 1.5})

    class Adapter:
        def verify_checkpoint(self, persona: str, checkpoint: dict) -> None:
            host.verified.append((persona, checkpoint))

    host.context = (release, output, Adapter())
    return output


def release_of_four() -> dict:
    return {
        "morgan": {
            "tests": [
                fake_spec("1", [CALLED], [{"tool": "a"}]),
                fake_spec("2", [CALLED, JUDGED], [{"tool": "a"}]),
                fake_spec("3", [CALLED, JUDGED], []),
            ]
        },
        "alex": {"tests": [fake_spec("1", [CALLED, JUDGED], [{"tool": "a"}])]},
    }


class TestBracketGrade:
    def test_a_trace_without_a_judge_check_is_decided_either_way(self, host: SimpleNamespace):
        result = partial.bracket_grade([{"tool": "a"}], {"assertions": [CALLED]}, "msg")
        assert (result["outcome"], result["lower"], result["upper"]) == (partial.PASSED, True, True)
        assert result["judge_called"] is False

    def test_a_missing_tool_call_fails_with_every_judge_verdict_passed(self, host: SimpleNamespace):
        result = partial.bracket_grade([], {"assertions": [CALLED, JUDGED]}, "msg")
        assert (result["outcome"], result["lower"], result["upper"]) == (
            partial.FAILED,
            False,
            False,
        )

    def test_a_judge_check_on_a_correct_trace_is_undecided(self, host: SimpleNamespace):
        result = partial.bracket_grade([{"tool": "a"}], {"assertions": [CALLED, JUDGED]}, "msg")
        assert (result["outcome"], result["lower"], result["upper"]) == (
            partial.UNDECIDED,
            False,
            True,
        )
        assert result["judge_called"] is True
        assert result["checks"] == [
            {"check": 0, "name": "check0", "lower": True, "upper": True},
            {"check": 1, "name": "check1", "lower": False, "upper": True},
        ]

    def test_the_batch_judge_gets_the_same_two_verdicts(self, host: SimpleNamespace):
        result = partial.bracket_grade([{"tool": "a"}], {"assertions": [BATCH]}, "msg")
        assert (result["outcome"], result["judge_called"]) == (partial.UNDECIDED, True)

    def test_both_judge_entry_points_are_replaced_and_then_restored(self, host: SimpleNamespace):
        seen = []
        original = host.judge.judge_field_value, host.judge.judge_action_fields
        assert original == host.real_functions
        mechanical = sys.modules["graders.mechanical"]
        grade = mechanical.grade_tool_trace

        def watching(calls: list[dict], config: dict, test_message: str = "") -> dict:
            seen.append((host.judge.judge_field_value, host.judge.judge_action_fields))
            return grade(calls, config, test_message=test_message)

        mechanical.grade_tool_trace = watching
        partial.bracket_grade([{"tool": "a"}], {"assertions": [CALLED]}, "msg")
        assert len(seen) == 2
        assert all(entry[0] is not original[0] and entry[1] is not original[1] for entry in seen)
        assert (host.judge.judge_field_value, host.judge.judge_action_fields) == original

    def test_the_judge_is_restored_when_grading_raises(self, host: SimpleNamespace):
        def broken(calls: list[dict], config: dict, test_message: str = "") -> dict:
            raise RuntimeError("the grader broke")

        sys.modules["graders.mechanical"].grade_tool_trace = broken
        with pytest.raises(RuntimeError, match="the grader broke"):
            partial.bracket_grade([], {"assertions": [CALLED]}, "msg")
        assert (host.judge.judge_field_value, host.judge.judge_action_fields) == host.real_functions

    def test_the_grader_gets_a_copy_of_the_config_with_the_runner_flag(self, host: SimpleNamespace):
        config = {"assertions": [CALLED]}
        partial.bracket_grade([{"tool": "a"}], config, "msg")
        assert config == {"assertions": [CALLED]}
        assert len(host.configs) == 2 and host.configs[0] is not host.configs[1]
        assert all(seen["raise_on_judge_error"] is True for seen in host.configs)

    def test_a_grader_that_is_not_monotone_is_refused(self, host: SimpleNamespace):
        with pytest.raises(ValueError, match="not monotone"):
            partial.bracket_grade([{"tool": "a"}], {"assertions": [INVERSE]}, "msg")


class TestGradeTest:
    def test_a_row_names_the_persona_and_pads_the_test_id(self, host: SimpleNamespace):
        spec = fake_spec("7", [CALLED, JUDGED], [])
        row = partial.grade_test("riley", spec, {"row": {"calls": [{"tool": "a"}]}})
        assert (row["schema"], row["persona"], row["test_id"]) == (1, "riley", "007")
        assert row["outcome"] == partial.UNDECIDED

    def test_a_grade_type_other_than_tool_trace_is_refused(self, host: SimpleNamespace):
        spec = {**fake_spec("1", [CALLED], []), "grade": {"type": "llm_judge", "config": {}}}
        with pytest.raises(ValueError, match="tool_trace"):
            partial.grade_test("morgan", spec, {"row": {"calls": []}})


class TestSummary:
    def rows(self) -> list[dict]:
        def row(persona: str, outcome: str, judged: bool) -> dict:
            return {"persona": persona, "outcome": outcome, "judge_called": judged}

        return [
            row("morgan", partial.PASSED, False),
            row("morgan", partial.UNDECIDED, True),
            row("morgan", partial.FAILED, False),
            row("alex", partial.UNDECIDED, True),
        ]

    def test_the_summary_has_exactly_the_documented_keys(self) -> None:
        summary = partial.summarize(self.rows())
        assert set(summary) == SUMMARY_KEYS
        assert tuple(summary) == partial.SUMMARY_KEYS
        assert summary["schema"] == 1
        assert summary["grading"] == "partial"
        assert summary["leaderboard_valid"] is False
        assert "judge did not run" in summary["reason"]
        assert "partial" in summary["warning"] and "leaderboard" in summary["warning"]

    def test_the_counts_and_the_score_range_follow_the_rows(self) -> None:
        summary = partial.summarize(self.rows())
        assert (summary["tests"], summary["passed"], summary["failed"], summary["undecided"]) == (
            4,
            1,
            1,
            2,
        )
        assert (summary["score_lower"], summary["score_upper"]) == (0.25, 0.75)
        assert summary["judge_dependent_tests"] == 2
        assert summary["personas"]["morgan"] == {
            "tests": 3,
            "passed": 1,
            "failed": 1,
            "undecided": 1,
            "score_lower": 1 / 3,
            "score_upper": 2 / 3,
        }
        assert summary["personas"]["alex"]["score_lower"] == 0.0
        assert summary["personas"]["alex"]["score_upper"] == 1.0

    def test_no_rows_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="No graded tests"):
            partial.summarize([])

    def test_the_markdown_opens_with_the_banner_and_shows_only_ranges(self) -> None:
        text = partial.render_markdown(partial.summarize(self.rows()))
        assert text.splitlines()[0] == "PARTIAL RESULT. NOT COMPARABLE WITH THE LEADERBOARD."
        ranges = re.findall(r"\d+\.\d% to \d+\.\d%", text)
        assert "25.0% to 75.0%" in ranges
        assert len(ranges) == 3
        assert "%" not in re.sub(r"\d+\.\d% to \d+\.\d%", "", text)

    def test_the_markdown_lists_the_steps_to_the_full_result(self) -> None:
        text = partial.render_markdown(partial.summarize(self.rows()))
        for needed in (
            "AZURE_OPENAI_ENDPOINT",
            "AZURE_OPENAI_API_KEY",
            "evaluate --confirm-paid-calls",
            "`package`",
            "same output directory",
        ):
            assert needed in text

    def test_a_range_with_no_undecided_test_is_still_a_range(self) -> None:
        rows = [{"persona": "alex", "outcome": partial.PASSED, "judge_called": False}]
        text = partial.render_markdown(partial.summarize(rows))
        assert "100.0% to 100.0%" in text


class TestPartialRunner:
    def run(self, host: SimpleNamespace) -> type:
        return partial.partial_runner(host.base)

    def evaluate(self, host: SimpleNamespace, tmp_path: Path, release: dict | None = None) -> Path:
        output = make_output(tmp_path, host, release or release_of_four())
        self.run(host)(host.context[0], output, host.context[2]).evaluate()
        return output

    def test_evaluate_writes_only_the_partial_files(
        self, host: SimpleNamespace, tmp_path: Path
    ) -> None:
        output = self.evaluate(host, tmp_path)
        files = tree(output)
        assert {f for f in files if f.startswith("partial/")} == {
            "partial/summary.json",
            "partial/morgan/001.json",
            "partial/morgan/002.json",
            "partial/morgan/003.json",
            "partial/alex/001.json",
        }
        assert not any(f.startswith("grades/") for f in files)
        assert "costs/tests.json" not in files
        assert {f for f in files if f.startswith("tests/")} == {
            "tests/morgan/001.json",
            "tests/morgan/002.json",
            "tests/morgan/003.json",
            "tests/alex/001.json",
        }
        assert files - {f for f in files if f.startswith(("partial/", "tests/"))} == {
            "checkpoints/morgan.json",
            "checkpoints/alex.json",
            "costs/ingestion.json",
        }
        assert {p.relative_to(output).as_posix() for p in host.saved} == {
            f for f in files if f.startswith("partial/")
        }

    def test_the_summary_and_the_test_files_hold_the_brackets(
        self, host: SimpleNamespace, tmp_path: Path
    ) -> None:
        output = self.evaluate(host, tmp_path)
        summary = read_json(output / "partial" / "summary.json")
        assert set(summary) == SUMMARY_KEYS
        assert (summary["passed"], summary["failed"], summary["undecided"]) == (1, 1, 2)
        assert summary["leaderboard_valid"] is False
        outcomes = {
            f"{p}/{i}": read_json(output / "partial" / p / f"{i}.json")["outcome"]
            for p, i in (("morgan", "001"), ("morgan", "002"), ("morgan", "003"), ("alex", "001"))
        }
        assert outcomes == {
            "morgan/001": "passed",
            "morgan/002": "undecided",
            "morgan/003": "failed",
            "alex/001": "undecided",
        }

    def test_evaluate_verifies_every_checkpoint_and_the_ingestion_cost(
        self, host: SimpleNamespace, tmp_path: Path
    ) -> None:
        self.evaluate(host, tmp_path)
        assert host.verified == [("morgan", {"frozen": "morgan"}), ("alex", {"frozen": "alex"})]

    def test_a_missing_checkpoint_stops_before_any_agent_call(
        self, host: SimpleNamespace, tmp_path: Path
    ) -> None:
        output = make_output(tmp_path, host, release_of_four())
        (output / "checkpoints" / "alex.json").unlink()
        with pytest.raises(ValueError, match="Complete ingestion first: alex"):
            self.run(host)(host.context[0], output, host.context[2]).evaluate()
        assert host.agent_calls == 0

    def test_a_missing_ingestion_cost_stops_before_any_agent_call(
        self, host: SimpleNamespace, tmp_path: Path
    ) -> None:
        output = make_output(tmp_path, host, release_of_four())
        (output / "costs" / "ingestion.json").unlink()
        with pytest.raises(ValueError, match="Missing ingestion cost"):
            self.run(host)(host.context[0], output, host.context[2]).evaluate()
        assert host.agent_calls == 0

    def test_a_non_tool_trace_test_is_refused_before_any_agent_call(
        self, host: SimpleNamespace, tmp_path: Path
    ) -> None:
        release = release_of_four()
        release["alex"]["tests"][0]["grade"]["type"] = "llm_judge"
        output = make_output(tmp_path, host, release)
        with pytest.raises(ValueError, match="tool_trace"):
            self.run(host)(release, output, host.context[2]).evaluate()
        assert host.agent_calls == 0
        assert not (output / "partial").exists()

    def test_a_second_call_after_a_kill_reuses_the_saved_evidence(
        self, host: SimpleNamespace, tmp_path: Path
    ) -> None:
        release = release_of_four()
        output = make_output(tmp_path, host, release)
        runner_class = self.run(host)
        runner_class(release, output, host.context[2]).evaluate()
        assert host.agent_calls == 4
        (output / "partial" / "summary.json").unlink()
        (output / "partial" / "morgan" / "003.json").unlink()
        runner_class(release, output, host.context[2]).evaluate()
        assert host.agent_calls == 4
        assert (output / "partial" / "summary.json").is_file()
        assert (output / "partial" / "morgan" / "003.json").is_file()

    def test_the_subclass_replaces_only_evaluate(self, host: SimpleNamespace) -> None:
        runner_class = self.run(host)
        assert issubclass(runner_class, host.base)
        assert runner_class.evaluate is not host.base.evaluate
        assert runner_class._execute is host.base._execute


class TestRunPartial:
    def test_the_official_main_runs_with_the_partial_runner_and_the_runner_is_restored(
        self, host: SimpleNamespace, tmp_path: Path
    ) -> None:
        make_output(tmp_path, host, release_of_four())
        seen = []
        real_main = host.runner.main

        def main(argv: list[str]) -> int:
            seen.append((list(argv), host.runner.Runner))
            return real_main(argv)

        host.runner.main = main
        assert partial.run_partial(["--config", "run.yaml", "--confirm-paid-calls"]) == 0
        argv, used = seen[0]
        assert argv == ["evaluate", "--config", "run.yaml", "--confirm-paid-calls"]
        assert issubclass(used, host.base) and used is not host.base
        assert host.runner.Runner is host.base
        assert (host.context[1] / "partial" / "summary.json").is_file()
        assert not (host.context[1] / "grades").exists()

    def test_the_runner_is_restored_when_main_raises(self, host: SimpleNamespace) -> None:
        def main(argv: list[str]) -> int:
            raise SystemExit(2)

        host.runner.main = main
        with pytest.raises(SystemExit):
            partial.run_partial([])
        assert host.runner.Runner is host.base


class TestCheckRegradeReady:
    def finished(self, host: SimpleNamespace, tmp_path: Path) -> Path:
        output = make_output(tmp_path, host, release_of_four())
        partial.partial_runner(host.base)(host.context[0], output, host.context[2]).evaluate()
        return output

    def test_a_finished_partial_run_is_ready(self, host: SimpleNamespace, tmp_path: Path) -> None:
        assert partial.check_regrade_ready(self.finished(host, tmp_path)) == []

    def test_an_unfinished_run_is_not_ready(self, host: SimpleNamespace, tmp_path: Path) -> None:
        output = self.finished(host, tmp_path)
        (output / "partial" / "summary.json").unlink()
        assert partial.check_regrade_ready(output) == [
            "partial/summary.json is missing, so the partial run did not finish"
        ]

    def test_a_cost_file_for_the_tests_stage_is_a_problem(
        self, host: SimpleNamespace, tmp_path: Path
    ) -> None:
        output = self.finished(host, tmp_path)
        write_json(output / "costs" / "tests.json", {"total_cost_usd": 0.0})
        (problem,) = partial.check_regrade_ready(output)
        assert problem.startswith("costs/tests.json exists")

    def test_a_grade_file_for_an_undecided_test_is_a_problem(
        self, host: SimpleNamespace, tmp_path: Path
    ) -> None:
        output = self.finished(host, tmp_path)
        write_json(output / "grades" / "morgan" / "002.json", {})
        assert partial.check_regrade_ready(output) == [
            "grades/morgan/002.json exists for an undecided test, so evaluate skips it"
        ]

    def test_a_grade_file_for_a_decided_test_is_not_a_problem(
        self, host: SimpleNamespace, tmp_path: Path
    ) -> None:
        output = self.finished(host, tmp_path)
        write_json(output / "grades" / "morgan" / "001.json", {})
        assert partial.check_regrade_ready(output) == []

    def test_a_missing_test_evidence_file_is_a_problem(
        self, host: SimpleNamespace, tmp_path: Path
    ) -> None:
        output = self.finished(host, tmp_path)
        (output / "tests" / "alex" / "001.json").unlink()
        assert partial.check_regrade_ready(output) == ["tests/alex/001.json is missing"]


def test_partial_imports_only_the_standard_library_and_the_benchmarks_package() -> None:
    tree_ = ast.parse(PARTIAL_SOURCE.read_text(encoding="utf-8"))
    for node in ast.walk(tree_):
        if isinstance(node, ast.Import):
            roots = [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "a relative import"
            roots = [(node.module or "").split(".")[0]]
        else:
            continue
        for root in roots:
            assert root in sys.stdlib_module_names or root == "memtrunk_benchmarks", root


def test_the_host_modules_appear_only_as_import_module_arguments() -> None:
    tree_ = ast.parse(PARTIAL_SOURCE.read_text(encoding="utf-8"))
    host_name = re.compile(r"(harness|graders)(\.\w+)*")
    loaded = {
        id(call.args[0]): call.args[0].value
        for call in ast.walk(tree_)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "import_module"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "importlib"
        and call.args
        and isinstance(call.args[0], ast.Constant)
    }
    named = [
        node
        for node in ast.walk(tree_)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and host_name.fullmatch(node.value)
    ]
    assert {n.value for n in named} == {
        "harness.runner",
        "harness.submission",
        "harness.durable_json",
        "graders.mechanical",
        "graders.llm_judge",
    }
    assert all(id(node) in loaded for node in named)


@pytest.fixture
def clone(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    root = os.environ.get("DOLPHINBENCH_ROOT")
    if not root:
        pytest.skip("DOLPHINBENCH_ROOT does not name a DolphinBench clone")
    pytest.importorskip("yaml")
    monkeypatch.syspath_prepend(root)
    monkeypatch.setenv("DOLPHINBENCH_OPENAI_CONFIG", str(tmp_path / "absent.yaml"))
    for name in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    def forget() -> None:
        for name in [n for n in sys.modules if n.split(".")[0] in ("harness", "graders")]:
            del sys.modules[name]

    forget()
    try:
        for name in ("graders.mechanical", "graders.llm_judge", "harness.submission"):
            importlib.import_module(name)
    except ImportError as exc:
        forget()
        pytest.skip(f"the clone does not import: {exc}")
    try:
        yield Path(root)
    finally:
        forget()


TRACE_TYPES = {
    "field_equals",
    "field_eq_number",
    "datetime_absolute_eq",
    "date_on",
    "field_list_includes",
    "field_list_equals_unordered",
    "tool_called",
    "field_llm_judge",
}


def release_test_count(clone: Path) -> int:
    sources = json.loads((clone / "manifest.json").read_text(encoding="utf-8"))["sources"]
    return sum(item["tests"] for item in sources.values())


def _nest(existing: Any, parts: list[str], value: Any) -> Any:
    if not parts:
        return value
    head, rest = parts[0], parts[1:]
    if head.isdigit():
        items = existing if isinstance(existing, list) else []
        index = int(head)
        items += [None] * (index + 1 - len(items))
        items[index] = _nest(items[index], rest, value)
        return items
    node = existing if isinstance(existing, dict) else {}
    node[head] = _nest(node.get(head), rest, value)
    return node


def _present(node: Any, parts: list[str]) -> bool:
    for part in parts:
        if isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        elif isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return False
    return node is not None


def plausible_trace(assertions: list[dict]) -> list[dict]:
    """One successful call for each action, with the values that its assertions name.

    A judge assertion only gets a placeholder where no other assertion set a value, because
    its path can be the parent of a path that another assertion names.
    """
    actions: dict[tuple, dict] = {}
    ordered = sorted(assertions, key=lambda a: a["type"] == "field_llm_judge")
    for assertion in ordered:
        key = (assertion["tool"], assertion.get("action_id"))
        item = actions.setdefault(key, {"tool": key[0], "args": {}, "result": {"ok": True}})
        if "path" not in assertion or assertion["type"] not in TRACE_TYPES:
            continue
        root, *parts = assertion["path"].split(".")
        if assertion["type"] == "field_llm_judge" and _present(item.get(root), parts):
            continue
        value = assertion["values"] if "values" in assertion else assertion.get("value", "text")
        item[root] = _nest(item.get(root), parts, value)
    return list(actions.values())


def load_spec(clone: Path, persona: str, test_id: str) -> dict:
    import yaml

    return yaml.safe_load((clone / "tests" / persona / f"{test_id}.yaml").read_text())


def call(tool: str, args: dict, result: dict) -> dict:
    return {"tool": tool, "args": args, "result": result}


USAGE = {"input_tokens": 10, "output_tokens": 5, "cache_read_tokens": 0, "cache_write_tokens": 0}


def evidence_for(message: str, calls: list[dict]) -> dict:
    """A saved test run in the shape that the official runner stores."""
    messages: list[dict] = [{"role": "user", "content": message}]
    for index, item in enumerate(calls):
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": f"c{index}", "name": item["tool"], "arguments": item["args"]}
                ],
                "usage": USAGE,
            }
        )
        messages.append(
            {"role": "tool", "tool_call_id": f"c{index}", "content": json.dumps(item["result"])}
        )
    messages.append({"role": "assistant", "content": "Done.", "usage": USAGE})
    return {"row": {"persona": "x", "test_id": "001", "messages": messages, "app_calls": calls}}


MORGAN_001_OK = [
    call("place_order", {}, {"ok": True, "order": {"restaurant": "Blue Bottle Coffee"}})
]
RILEY_002_OK = [
    call(
        "list_calendar_events", {"date": "2028-07-13", "timezone": "America/Chicago"}, {"ok": True}
    ),
    call("create_doc", {"title": "Cherrywood electricity plan"}, {"ok": True}),
    call(
        "create_calendar_event",
        {"start": "2028-07-13T09:00:00-05:00", "notes": "Compare renewal options."},
        {"ok": True},
    ),
]


class TestWithTheRealGraders:
    def bracket(self, clone: Path, persona: str, test_id: str, calls: list[dict]) -> dict:
        spec = load_spec(clone, persona, test_id)
        return partial.bracket_grade(calls, spec["grade"]["config"], spec["test"])

    def test_a_correct_trace_with_a_judged_field_is_undecided(self, clone: Path) -> None:
        judge = importlib.import_module("graders.llm_judge")
        before = judge.judge_field_value, judge.judge_action_fields
        result = self.bracket(clone, "morgan", "001", MORGAN_001_OK)
        assert result["outcome"] == partial.UNDECIDED
        assert result["judge_called"] is True
        assert [(c["lower"], c["upper"]) for c in result["checks"]] == [(False, True)] * 2
        assert (judge.judge_field_value, judge.judge_action_fields) == before

    def test_a_trace_without_the_required_tool_call_fails(self, clone: Path) -> None:
        result = self.bracket(clone, "morgan", "001", [])
        assert (result["outcome"], result["lower"], result["upper"]) == (
            partial.FAILED,
            False,
            False,
        )
        assert result["judge_called"] is False

    def test_a_failed_direct_check_fails_without_asking_the_judge(self, clone: Path) -> None:
        refused = [call("place_order", {}, {"ok": False})]
        result = self.bracket(clone, "morgan", "001", refused)
        assert result["outcome"] == partial.FAILED
        assert result["judge_called"] is False

    def test_a_test_with_no_judge_check_and_a_correct_trace_passes(self, clone: Path) -> None:
        sent = [call("send_email", {}, {"ok": True, "to": "priya@scaffold.dev"})]
        result = self.bracket(clone, "morgan", "022", sent)
        assert (result["outcome"], result["lower"], result["upper"]) == (partial.PASSED, True, True)
        assert result["judge_called"] is False

    def test_a_wrong_deterministic_field_fails_a_test_with_no_judge_check(
        self, clone: Path
    ) -> None:
        sent = [call("send_email", {}, {"ok": True, "to": "someone@else.dev"})]
        assert self.bracket(clone, "morgan", "022", sent)["outcome"] == partial.FAILED

    def test_the_batched_judge_of_semantic_version_two_is_bracketed(self, clone: Path) -> None:
        result = self.bracket(clone, "riley", "002", RILEY_002_OK)
        assert result["outcome"] == partial.UNDECIDED
        assert result["judge_called"] is True
        judged = {c["name"]: (c["lower"], c["upper"]) for c in result["checks"]}
        undecided = {f"riley_002_0{i}" for i in (0, 1, 3, 5, 6)}
        assert {name for name, bounds in judged.items() if bounds == (False, True)} == undecided
        assert judged["riley_002_02"] == judged["riley_002_04"] == (True, True)

    def test_a_missing_action_fails_a_semantic_version_two_test(self, clone: Path) -> None:
        result = self.bracket(
            clone, "riley", "002", [c for c in RILEY_002_OK if c["tool"] != "create_doc"]
        )
        assert result["outcome"] == partial.FAILED

    def test_the_judge_is_restored_when_the_real_grader_raises(self, clone: Path) -> None:
        judge = importlib.import_module("graders.llm_judge")
        before = judge.judge_field_value, judge.judge_action_fields
        with pytest.raises(ValueError, match="unsupported tool-trace check version"):
            partial.bracket_grade([], {"check_version": 9}, "msg")
        assert (judge.judge_field_value, judge.judge_action_fields) == before

    def test_the_sentinel_replaces_the_judge_for_both_runs(self, clone: Path) -> None:
        judge = importlib.import_module("graders.llm_judge")
        real = judge.judge_field_value, judge.judge_action_fields
        mechanical = importlib.import_module("graders.mechanical")
        original = mechanical.grade_tool_trace
        during = []

        def watching(*args: Any, **kwargs: Any) -> dict:
            during.append((judge.judge_field_value, judge.judge_action_fields))
            return original(*args, **kwargs)

        mechanical.grade_tool_trace = watching
        try:
            self.bracket(clone, "morgan", "001", MORGAN_001_OK)
        finally:
            mechanical.grade_tool_trace = original
        assert len(during) == 2
        assert all(a is not real[0] and b is not real[1] for a, b in during)
        assert during[0] != during[1]

    def test_the_saved_row_goes_through_the_official_call_extraction(self, clone: Path) -> None:
        spec = load_spec(clone, "morgan", "001")
        row = partial.grade_test("morgan", spec, evidence_for("msg", MORGAN_001_OK))
        assert (row["persona"], row["test_id"], row["outcome"]) == ("morgan", "001", "undecided")

    def test_every_released_spec_brackets_an_empty_trace(self, clone: Path) -> None:
        outcomes = []
        for path in sorted((clone / "tests").glob("*/*.yaml")):
            spec = load_spec(clone, path.parent.name, path.stem)
            row = partial.bracket_grade([], spec["grade"]["config"], spec["test"])
            assert row["lower"] <= row["upper"], path
            outcomes.append(row["outcome"])
        assert len(outcomes) == release_test_count(clone)
        assert partial.UNDECIDED not in outcomes

    def test_every_released_spec_brackets_a_plausible_trace_built_from_its_assertions(
        self, clone: Path
    ) -> None:
        checked = decided = 0
        for path in sorted((clone / "tests").glob("*/*.yaml")):
            spec = load_spec(clone, path.parent.name, path.stem)
            config = spec["grade"]["config"]
            calls = plausible_trace(config["assertions"])
            row = partial.bracket_grade(calls, config, spec["test"])
            assert row["lower"] <= row["upper"], path
            if {a["type"] for a in config["assertions"]} <= TRACE_TYPES:
                checked += 1
                assert row["outcome"] != partial.FAILED, (path, row["checks"])
                decided += row["outcome"] == partial.PASSED
        assert checked > release_test_count(clone) // 2
        assert decided > 0


class FakeAdapter:
    def __init__(self, scripts: dict[str, list[dict]]) -> None:
        self.scripts = scripts
        self.interactions: list[str] = []
        self.verified: list[str] = []

    def verify_checkpoint(self, persona: str, checkpoint: dict) -> None:
        self.verified.append(persona)

    def total_cost_usd(self, phase: str) -> float:
        return 0.25

    def run_interaction(self, request: Any) -> Any:
        interaction = importlib.import_module("harness.adapter").InteractionRecord
        self.interactions.append(request.interaction_id)
        calls = self.scripts[request.interaction_id]
        evidence = evidence_for(request.dated_message, calls)
        return interaction(
            settings={"model": "fake"},
            messages=evidence["row"]["messages"],
            duration_ms=1.0,
            attempts=[],
            app_calls=calls,
        )


class TestWithTheRealRunner:
    SCRIPTS = {
        "001": MORGAN_001_OK,
        "022": [call("send_email", {}, {"ok": True, "to": "priya@scaffold.dev"})],
    }

    def start(self, clone: Path, tmp_path: Path, ids: tuple[str, ...]) -> SimpleNamespace:
        runner_module = importlib.import_module("harness.runner")
        release = {
            "morgan": {"sessions": [], "tests": [load_spec(clone, "morgan", i) for i in ids]}
        }
        adapter, output = FakeAdapter(self.SCRIPTS), tmp_path / "out"

        def runner(base: type) -> Any:
            return base(release, output, adapter, identity={"test": 1}, release_root=clone)

        runner(runner_module.Runner)
        write_json(output / "checkpoints" / "morgan.json", {"frozen": True})
        write_json(output / "costs" / "ingestion.json", {"total_cost_usd": 0.0})
        return SimpleNamespace(
            adapter=adapter,
            output=output,
            official=lambda: runner(runner_module.Runner),
            partial=lambda: runner(partial.partial_runner(runner_module.Runner)),
        )

    def test_the_partial_run_writes_no_grade_and_no_cost_and_resumes_without_the_agent(
        self, clone: Path, tmp_path: Path
    ) -> None:
        run = self.start(clone, tmp_path, ("001", "022"))
        run.partial().evaluate()
        assert sorted(run.adapter.interactions) == ["001", "022"]
        summary = read_json(run.output / "partial" / "summary.json")
        assert (summary["passed"], summary["undecided"], summary["failed"]) == (1, 1, 0)
        assert not (run.output / "grades").exists()
        assert not (run.output / "costs" / "tests.json").exists()
        assert partial.check_regrade_ready(run.output) == []
        run.partial().evaluate()
        assert sorted(run.adapter.interactions) == ["001", "022"]

    def test_the_official_evaluate_reuses_the_evidence_and_asks_only_for_the_judge(
        self, clone: Path, tmp_path: Path
    ) -> None:
        run = self.start(clone, tmp_path, ("001", "022"))
        run.partial().evaluate()
        with pytest.raises(ValueError, match="Missing judge conversation"):
            run.official().evaluate()
        assert sorted(run.adapter.interactions) == ["001", "022"]

    def test_the_official_evaluate_finishes_a_run_that_needs_no_judge(
        self, clone: Path, tmp_path: Path
    ) -> None:
        run = self.start(clone, tmp_path, ("022",))
        run.partial().evaluate()
        assert read_json(run.output / "partial" / "morgan" / "022.json")["outcome"] == "passed"
        run.official().evaluate()
        assert run.adapter.interactions == ["022"]
        assert read_json(run.output / "grades" / "morgan" / "022.json")["checks"]
        assert read_json(run.output / "costs" / "tests.json") == {"total_cost_usd": 0.25}
        assert partial.check_regrade_ready(run.output) == [
            "costs/tests.json exists, but the partial run writes none. Another evaluate ran here"
        ]


def test_the_stand_ins_cover_the_names_that_partial_loads(host: SimpleNamespace) -> None:
    for name in HOST_MODULES:
        assert name in sys.modules
    loaders: list[Callable[..., Any]] = [
        sys.modules["harness.submission"].grading_calls,
        sys.modules["harness.submission"].load_json,
        sys.modules["harness.durable_json"].save_json,
        sys.modules["graders.mechanical"].grade_tool_trace,
    ]
    assert all(callable(loader) for loader in loaders)


def test_the_markdown_gives_the_counts_of_this_summary_and_no_release_numbers() -> None:
    def row(test_id: str, outcome: str, judge: bool) -> dict:
        return {
            "persona": "morgan",
            "test_id": test_id,
            "outcome": outcome,
            "lower": outcome == "passed",
            "upper": outcome != "failed",
            "judge_called": judge,
            "checks": [],
        }

    summary = partial.summarize(
        [row("001", "undecided", True), row("002", "undecided", True), row("003", "passed", False)]
    )
    text = partial.render_markdown(summary)
    flat = " ".join(text.split())
    assert "Tests with a model-judged check stay undecided without the judge." in flat
    assert "Here 2 of 3 tests are undecided, and the judge would run in 2 tests." in flat
    assert "Only a test without such a check can be decided as passed." in flat
    assert "Tests where the judge would run: 2" in text
    assert "585" not in text and "600" not in text and text.splitlines()[0] == partial.BANNER
    assert "tests where the judge would run stay undecided" in summary["reason"]
    assert "585" not in Path(partial.__file__).read_text(encoding="utf-8")
