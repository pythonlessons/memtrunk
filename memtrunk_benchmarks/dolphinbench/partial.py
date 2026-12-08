"""Judge-less partial grading for the DolphinBench runner.

A run can finish its tests stage with no model judge. Each test gets a bracket instead of a
verdict. The grader runs twice on the saved tool trace. In the first run every judge verdict
fails, which gives a lower bound. In the second run every judge verdict passes, which gives an
upper bound. All checks are required and a judge verdict only helps, so both bounds are exact.

- PASSED means the test passes even when every judge verdict fails.
- FAILED means the test fails even when every judge verdict passes.
- UNDECIDED means the judge verdict decides the test.

No model is called. The judge entry points of the grader module are replaced for the length of
one grading run and restored afterwards.

The partial run writes only under ``<output>/partial``. It writes no file under ``grades/`` and no
``costs/tests.json``. The saved test evidence stays complete. A later official ``evaluate`` on the
same output directory reuses that evidence, calls the judge for the tests that need it and makes
no new agent call. The official runner, its configuration, its run lock and its paid-call
confirmation stay in force, because ``run_partial`` calls the official ``main``.

The DolphinBench host modules (``harness`` and ``graders``) load at run time with
``importlib.import_module``. This package never imports them statically.
"""

from __future__ import annotations

import copy
import importlib
import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

SCHEMA: Final = 1
PASSED: Final = "passed"
FAILED: Final = "failed"
UNDECIDED: Final = "undecided"
BANNER: Final = "PARTIAL RESULT. NOT COMPARABLE WITH THE LEADERBOARD."
REASON: Final = (
    "The model judge did not run, so tests where the judge would run stay undecided."
)
WARNING: Final = "This result is partial. It is not comparable with the leaderboard."
SENTINEL_REASON: Final = "partial grading: no model call"
SUMMARY_KEYS: Final = (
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
)


@dataclass
class _JudgeCalls:
    count: int = 0


@contextmanager
def _judge_replaced(verdict: bool) -> Iterator[_JudgeCalls]:
    """Replace both judge entry points of the grader with a fixed verdict, then restore them."""
    judge = importlib.import_module("graders.llm_judge")
    calls = _JudgeCalls()

    def field_value(
        value: Any, criterion: str, context: str = "", config: Any = None
    ) -> dict:
        calls.count += 1
        return {"ok": verdict, "reason": SENTINEL_REASON}

    def action_fields(
        *, call: Any, fields: Sequence[Mapping[str, Any]], request: str, today: str
    ):
        calls.count += 1
        return {
            row["check_id"]: {"ok": verdict, "reason": SENTINEL_REASON}
            for row in fields
        }

    replacements = {
        "judge_field_value": field_value,
        "judge_action_fields": action_fields,
    }
    originals = {name: getattr(judge, name) for name in replacements}
    try:
        for name, function in replacements.items():
            setattr(judge, name, function)
        yield calls
    finally:
        for name, function in originals.items():
            setattr(judge, name, function)


def _outcome(lower: bool, upper: bool) -> str:
    if lower and not upper:
        raise ValueError(
            "Grading is not monotone in the judge verdicts, so the bracket is invalid"
        )
    if lower:
        return PASSED
    return UNDECIDED if upper else FAILED


def bracket_grade(
    calls: list[dict], config: Mapping[str, Any], test_message: str
) -> dict:
    """Grade one tool trace twice, with every judge verdict failed and then passed."""
    grade_tool_trace = importlib.import_module("graders.mechanical").grade_tool_trace
    results, judge_calls = [], 0
    for verdict in (False, True):
        # The official runner sets this flag, so the grader takes the same path here.
        run_config = {**copy.deepcopy(dict(config)), "raise_on_judge_error": True}
        with _judge_replaced(verdict) as sentinel:
            results.append(
                grade_tool_trace(calls, run_config, test_message=test_message)
            )
        judge_calls = max(judge_calls, sentinel.count)
    lower, upper = results
    return {
        "outcome": _outcome(lower["passed"], upper["passed"]),
        "lower": lower["passed"],
        "upper": upper["passed"],
        "judge_called": judge_calls > 0,
        "checks": [
            {
                "check": index,
                "name": low["name"],
                "lower": low["ok"],
                "upper": high["ok"],
            }
            for index, (low, high) in enumerate(
                zip(lower["details"], upper["details"], strict=True)
            )
        ],
    }


def grade_test(
    persona: str, spec: Mapping[str, Any], evidence: Mapping[str, Any]
) -> dict:
    """Bracket-grade one saved test run. The row is the content of ``partial/<persona>/<id>.json``."""
    if spec["grade"]["type"] != "tool_trace":
        raise ValueError("Partial grading supports tool_trace grading only")
    grading_calls = importlib.import_module("harness.submission").grading_calls
    calls = grading_calls(evidence["row"], "saved execution")
    bracket = bracket_grade(calls, spec["grade"]["config"], spec["test"])
    return {
        "schema": SCHEMA,
        "persona": persona,
        "test_id": str(spec["id"]).zfill(3),
        **bracket,
    }


def _counts(rows: Sequence[Mapping[str, Any]]) -> dict:
    tests = len(rows)
    passed = sum(row["outcome"] == PASSED for row in rows)
    failed = sum(row["outcome"] == FAILED for row in rows)
    undecided = tests - passed - failed
    return {
        "tests": tests,
        "passed": passed,
        "failed": failed,
        "undecided": undecided,
        "score_lower": passed / tests,
        "score_upper": (passed + undecided) / tests,
    }


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict:
    """Count the outcomes of the graded tests and report the score as a range.

    ``judge_dependent_tests`` counts the tests where the judge would run. A test whose direct
    comparison fails never reaches the judge, so it does not count.
    """
    if not rows:
        raise ValueError("No graded tests to summarize")
    personas: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        personas.setdefault(row["persona"], []).append(row)
    return {
        "schema": SCHEMA,
        "grading": "partial",
        "leaderboard_valid": False,
        "reason": REASON,
        "warning": WARNING,
        **_counts(rows),
        "personas": {name: _counts(items) for name, items in personas.items()},
        "judge_dependent_tests": sum(bool(row["judge_called"]) for row in rows),
    }


def _range(counts: Mapping[str, Any]) -> str:
    return f"{counts['score_lower']:.1%} to {counts['score_upper']:.1%}"


def render_markdown(summary: Mapping[str, Any]) -> str:
    """Return the text of ``RESULTS.md`` for a partial run. The score is always a range."""
    rows = "\n".join(
        f"| {name} | {c['tests']} | {c['passed']} | {c['failed']} | {c['undecided']} | {_range(c)} |"
        for name, c in summary["personas"].items()
    )
    return f"""{BANNER}

{summary["warning"]} {summary["reason"]}

## Result

- Tests: {summary["tests"]}
- Passed: {summary["passed"]}. These pass even when every judge verdict fails.
- Failed: {summary["failed"]}. These fail even when every judge verdict passes.
- Undecided: {summary["undecided"]}. The judge verdict decides these.
- Score range: {_range(summary)}. The judged score will fall inside this range.
- Tests where the judge would run: {summary["judge_dependent_tests"]}

Tests with a model-judged check stay undecided without the judge. Here
{summary["undecided"]} of {summary["tests"]} tests are undecided, and the judge would run in
{summary["judge_dependent_tests"]} tests. Only a test without such a check can be decided as
passed.

| Persona | Tests | Passed | Failed | Undecided | Score range |
|---|---|---|---|---|---|
{rows}

## Get the full judged result

Follow these steps on the same output directory. The judge calls cost money.

1. Set `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY` in the environment.
2. Run the official `evaluate --confirm-paid-calls`. It reuses the saved agent runs and makes no
   new agent call.
3. Run the official `package`.
"""


def check_regrade_ready(output_dir: Path) -> list[str]:
    """Return the problems that stop a later official ``evaluate`` from judging this run."""
    output_dir = Path(output_dir)
    problems = []
    if not (output_dir / "partial" / "summary.json").is_file():
        problems.append(
            "partial/summary.json is missing, so the partial run did not finish"
        )
    elif (output_dir / "costs" / "tests.json").exists():
        problems.append(
            "costs/tests.json exists, but the partial run writes none. Another evaluate ran here"
        )
    for path in sorted(output_dir.glob("partial/*/*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        persona, test_id = row["persona"], row["test_id"]
        if not (output_dir / "tests" / persona / f"{test_id}.json").is_file():
            problems.append(f"tests/{persona}/{test_id}.json is missing")
        if (
            row["outcome"] == UNDECIDED
            and (output_dir / "grades" / persona / f"{test_id}.json").exists()
        ):
            problems.append(
                f"grades/{persona}/{test_id}.json exists for an undecided test, so evaluate skips it"
            )
    return problems


def partial_runner(runner_class: type) -> type:
    """Return a subclass of the official ``Runner`` whose ``evaluate`` grades without a judge."""

    class PartialRunner(runner_class):
        def evaluate(self) -> None:
            load_json = importlib.import_module("harness.submission").load_json
            save_json = importlib.import_module("harness.durable_json").save_json
            for persona in self.release:
                path = self.directory / "checkpoints" / f"{persona}.json"
                if not path.exists():
                    raise ValueError(f"Complete ingestion first: {persona}")
                self.adapter.verify_checkpoint(persona, load_json(path.read_bytes()))
            self._saved_cost("ingestion")
            tests = [
                (p, spec)
                for p, release in self.release.items()
                for spec in release["tests"]
            ]
            if any(spec["grade"]["type"] != "tool_trace" for _, spec in tests):
                raise ValueError("Partial grading supports tool_trace grading only")
            rows = []
            for persona, spec in tests:
                row = grade_test(persona, spec, self._execute("tests", persona, spec))
                save_json(
                    self.directory / "partial" / persona / f"{row['test_id']}.json", row
                )
                rows.append(row)
            save_json(self.directory / "partial" / "summary.json", summarize(rows))

    return PartialRunner


def run_partial(argv: Sequence[str]) -> Any:
    """Run the official ``evaluate`` stage with the partial runner. *argv* excludes the stage."""
    module = importlib.import_module("harness.runner")
    official = module.Runner
    module.Runner = partial_runner(official)
    try:
        return module.main(["evaluate", *argv])
    finally:
        module.Runner = official
