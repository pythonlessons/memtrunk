"""The two committed retrieval runs of LongMemEval and the tables that the README shows for them.

The tests recompute the headline numbers from ``questions.jsonl`` with the standard library, so
a table cell and a number in a test come from different code.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from tests import locomo_benchmark_support as support

support.require_folder()
history = support.load_script("history_tables")
render = support.load_script("render_results")
verify = support.load_script("verify_results")
profiles = support.load_script("bench_profile")

LME = profiles.LONGMEMEVAL
FOLDER = LME.folder
RESULTS = FOLDER / "results"
ON = "20261124-a986e17-retrieval-gate-on"
OFF = "20261124-a986e17-retrieval-gate-off"
README = (FOLDER / "README.md").read_text(encoding="utf-8")


def rows_of(run: str) -> dict[str, dict[str, Any]]:
    path = RESULTS / run / "questions.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    return {row["id"]: row for row in map(json.loads, lines)}


def metrics_of(run: str) -> dict[str, Any]:
    return json.loads((RESULTS / run / "metrics.json").read_text(encoding="utf-8"))


def block(table: str) -> list[list[str]]:
    """The cells of one generated table of the README, without its header."""
    pattern = rf"<!-- results:begin history benchmark=longmemeval table={table} -->\n(.*?)\n<!-- results:end -->"
    found = re.search(pattern, README, re.DOTALL)
    assert found, table
    lines = [line for line in found.group(1).splitlines() if line.startswith("|")][2:]
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]


def test_the_two_retrieval_runs_are_committed_with_their_evidence_files() -> None:
    for run in (ON, OFF):
        names = {path.name for path in (RESULTS / run).iterdir()}
        assert {
            "SHA256SUMS", "abstention.jsonl", "manifest.json", "metrics.json",
            "questions.jsonl", "run.json", "summary.json", "RESULTS.md",
        } <= names, run  # fmt: skip
        record = json.loads((RESULTS / run / "run.json").read_text(encoding="utf-8"))
        assert record["kind"] == "retrieval" and record["smoke"] is False
    assert metrics_of(ON)["run"]["preset"] == "retrieval-gate-on"
    assert metrics_of(OFF)["run"]["preset"] == "retrieval-gate-off"


def test_the_committed_files_verify_and_the_tables_are_current() -> None:
    assert verify.main(["--benchmark", "longmemeval"]) == 0
    assert render.refresh(RESULTS, FOLDER / "README.md", check=True, profile=LME) == []


def test_a_folder_with_tables_and_no_historical_run_has_no_history_page() -> None:
    assert not history.has_history_runs(RESULTS)
    assert not (RESULTS / "HISTORY.md").exists()
    assert history.has_history_runs(support.LOCOMO / "results")


def test_the_hit_counts_in_the_tables_match_the_rows() -> None:
    for run, column in ((ON, 2), (OFF, 3)):
        rows = rows_of(run)
        by_type: dict[str, list[bool]] = {}
        for row in rows.values():
            by_type.setdefault(row["category"], []).append(bool(row["correct"]))
        shown = {line[0]: line[column] for line in block("retrieval-types")}
        assert len(rows) == 470
        assert shown["All questions"].startswith(f"{sum(map(sum, by_type.values())) / 4.70:.2f}%")
        for name, flags in by_type.items():
            assert shown[name].startswith(f"{sum(flags) / len(flags) * 100:.2f}% ({sum(flags)})")


def test_the_paired_table_matches_a_count_from_the_rows() -> None:
    on, off = rows_of(ON), rows_of(OFF)
    assert on.keys() == off.keys()
    shown = {line[0]: line for line in block("retrieval-paired")}
    scopes = {"All questions": None, **{c: c for c in LME.categories[:6]}}
    for label, category in scopes.items():
        ids = [q for q in on if category is None or on[q]["category"] == category]
        gained = sum(1 for q in ids if off[q]["correct"] and not on[q]["correct"])
        lost = sum(1 for q in ids if on[q]["correct"] and not off[q]["correct"])
        line = next(v for k, v in shown.items() if k.startswith(label))
        assert line[4] == f"{gained} / {lost}", label
        ties = gained + lost
        tail = sum(math.comb(ties, i) for i in range(min(gained, lost) + 1)) / 2**ties
        expected = min(1.0, 2 * tail) if ties else 1.0
        cell = line[5]
        assert (cell == "< 0.0001" and expected < 0.0001) or (
            abs(float(cell) - expected) <= 0.0005 + 0.05 * expected
        ), (label, cell, expected)


def test_the_metric_table_matches_metrics_json() -> None:
    cells = {line[0].split("`")[1]: line for line in block("retrieval-metrics")}
    for run, preset in ((ON, "retrieval-gate-on"), (OFF, "retrieval-gate-off")):
        retrieval = metrics_of(run)["retrieval"]
        line = cells[preset]
        any5, all5 = retrieval["recallAny5"]["value"], retrieval["recallAll5"]["value"]
        assert line[1].startswith(f"{any5['accuracy'] * 100:.2f}% ({any5['correct']} of 470)")
        assert line[2].startswith(f"{all5['accuracy'] * 100:.2f}% ({all5['correct']} of 470)")
        assert line[3] == f"{retrieval['ndcg10']['value'] * 100:.2f}"
        assert line[4] == f"{retrieval['mrr']['value'] * 100:.2f}"
        proxy = retrieval["abstentionProxy"]["value"]
        assert f"({proxy['correct']} of 30)" in line[5]


def test_the_latency_and_host_tables_match_metrics_json() -> None:
    latency = {line[0].split("`")[1]: line for line in block("retrieval-latency")}
    host = {line[0].split("`")[1]: line for line in block("retrieval-host")}
    for run, preset in ((ON, "retrieval-gate-on"), (OFF, "retrieval-gate-off")):
        metrics = metrics_of(run)
        recall = metrics["latencyMs"]["recallEndToEnd"]
        assert latency[preset][1:4] == [f"{recall[k]:,.1f}" for k in ("p50", "p95", "p99")]
        remember = metrics["latencyMs"]["ingestPerTurn"]["remember"]
        assert latency[preset][4:7] == [f"{remember[k]:,.1f}" for k in ("p50", "p95", "p99")]
        resources = metrics["resources"]
        assert host[preset][1] == str(resources["quietHost"]["value"])
        assert host[preset][2] == str(resources["concurrentJobs"]["value"])


def test_the_readme_says_that_the_latency_is_indicative_because_the_host_was_not_quiet() -> None:
    for run in (ON, OFF):
        assert metrics_of(run)["resources"]["quietHost"]["value"] is False
    assert "Neither run had a quiet host" in README
    assert "indicative only" in README
    assert "Their resolution is 5 percent" in README
    assert metrics_of(ON)["latencyMs"]["ingestPerTurn"]["remember"]["approximate"] is True


def test_the_readme_keeps_the_gate_off_run_a_diagnostic_and_claims_no_cause() -> None:
    section = README[README.index("### Retrieval results") : README.index("### Diagnostic arms")]
    assert "The gate-off run is a diagnostic. It makes no claim about the default" in section
    assert "They do not show why the runs differ." in section
    assert not [w for w in ("better", "worse", "should adopt", "improves", "hurts") if w in section]
    assert "tree `a986e17`" in section
    assert "Nine runs are in the mode `llm`" in " ".join(README.split())
    assert "No committed run of the question answering" not in README


def test_the_closed_harness_record_stays_apart_and_is_not_compared() -> None:
    record = README[README.index("### The earlier closed-harness record") :]
    record = record[: record.index("### An earlier run")]
    for needed in ("97.87", "93.08", "95.02", "89.36", "cannot be reproduced here"):
        assert needed in record
    assert "The two sets are different measurements." in record
    retrieval = README[README.index("### Retrieval results") : README.index("### The earlier")]
    assert "97.87" not in retrieval and "89.36" not in retrieval


def test_a_changed_readme_cell_is_found(tmp_path: Path) -> None:
    page = tmp_path / "README.md"
    page.write_text(
        README.replace("94.04% (442 of 470)", "95.04% (442 of 470)", 1), encoding="utf-8"
    )
    problems: list[str] = []
    verify.check_markdown([page], RESULTS, problems)
    assert any("retrieval-metrics" in p and "does not match" in p for p in problems), problems


def test_the_benchmark_page_blocks_of_another_benchmark_still_resolve() -> None:
    assert profiles.BENCHMARK_DOCUMENT == profiles.REPOSITORY / "docs" / "benchmarks.md"
    problems: list[str] = []
    assert verify.check_markdown([profiles.BENCHMARK_DOCUMENT], RESULTS, problems) > 0
    assert problems == []


@pytest.mark.parametrize(
    ("kind", "node", "text"),
    [
        ("mpct", 0.883165, "88.32"),
        ("mint", 2024463368, "2,024,463,368"),
        ("mms", 1053.818, "1,053.8"),
        ("metric", 1.5, "1.50"),
        ("metric", True, "True"),
        ("mpct", None, "n/a"),
        (
            "mshare",
            {
                "accuracy": 0.9404,
                "correct": 442,
                "questions": 470,
                "ci95": {"low": 0.915, "high": 0.958},
            },
            "94.04% (442 of 470) [91.5, 95.8]",
        ),
    ],
)
def test_the_metric_column_kinds(kind: str, node: Any, text: str) -> None:
    assert history.format_metric(kind, node) == text


def test_a_result_with_a_null_metric_prints_n_a(tmp_path: Path) -> None:
    results = tmp_path / "results"
    shutil.copytree(RESULTS, results)
    path = results / ON / "metrics.json"
    metrics = json.loads(path.read_text(encoding="utf-8"))
    metrics["retrieval"]["mrr"] = {"value": None, "nullReason": "x"}
    path.write_text(json.dumps(metrics), encoding="utf-8")
    table = history.history_table("longmemeval", "retrieval-metrics", results)
    assert "| n/a |" in table


def fallback_rows(run: str) -> list[dict[str, Any]]:
    """Scored questions that the gate kept no row for, while the recall still delivered rows."""
    return [
        r for r in rows_of(run).values() if r.get("kept") == 0 and (r.get("delivered") or 0) > 0
    ]


def fallback_lines(run: str) -> int:
    path = RESULTS / run / "logs" / "run_qa.log.gz"
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return sum("mcp selection failed; falling back to control" in line for line in handle)


def test_the_gate_on_run_is_not_a_pure_gate_run_and_the_readme_says_so_with_the_counts() -> None:
    odd = fallback_rows(ON)
    assert len(odd) == 5 and all(row["correct"] for row in odd)
    assert fallback_lines(ON) == 6
    assert fallback_rows(OFF) == [] and fallback_lines(OFF) == 0
    rows = rows_of(ON)
    hits = sum(bool(r["correct"]) for r in rows.values())
    without = (hits - len(odd), len(rows) - len(odd))
    assert without == (437, 465)
    section = " ".join(
        README[README.index("### Retrieval results") : README.index("### Diagnostic arms")].split()
    )
    assert "The gate-on run is not a pure gate run." in section
    assert "holds 6 lines" in section and "5 scored questions" in section
    assert f"{without[0]} of {without[1]} ({without[0] / without[1] * 100:.2f} percent)" in section
    assert f"{hits} of {len(rows)} ({hits / len(rows) * 100:.2f} percent)" in section
    assert "`metrics.json` does not record the number of fallbacks" in section
    assert "deadline" in section


def test_the_log_of_the_gate_on_run_names_the_cause_as_a_deadline() -> None:
    path = RESULTS / ON / "logs" / "run_qa.log.gz"
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        lines = {line.strip() for line in handle if "falling back to control" in line}
    assert lines == {"[memory] mcp selection failed; falling back to control: deadline"}


def test_one_offered_turn_is_not_stored_and_the_readme_explains_it() -> None:
    for run in (ON, OFF):
        store = metrics_of(run)["store"]
        offered = store["turnsIngested"]["value"]
        assert offered - sum(store["rowsByTier"]["value"].values()) == 1
        assert set(store["rowsByRole"]["value"]) == {"user"}
    section = README[README.index("### Retrieval results") : README.index("### Diagnostic arms")]
    for needed in (
        "Turns offered",
        "246,737 rows",
        "76,719 bytes",
        "65,536 bytes",
        "the role user",
    ):
        assert needed in section, needed
    assert "Turns offered" in history_toml() and "Turns ingested" not in history_toml()


def history_toml() -> str:
    return (RESULTS / "history.toml").read_text(encoding="utf-8")


def test_the_readmes_do_not_claim_that_every_cell_is_recomputed() -> None:
    results_readme = (RESULTS / "README.md").read_text(encoding="utf-8")
    assert "recomputes every cell" not in README and "recomputes every cell" not in results_readme
    assert "cannot recompute those cells" in README.replace("\n", " ")
    assert "not tamper-evident" in README


def test_the_readme_changes_no_ingest_claim_and_gives_no_cause_for_the_slow_step() -> None:
    section = README[README.index("### Retrieval results") : README.index("### Diagnostic arms")]
    assert "no recall, write or scoring code" in section
    assert "effect of such slow steps" not in section
    assert "the gate-off run began with a high load" in section.replace("\n", " ")


RAW = "20261124-a986e17-raw"
TWIN = "20261125-a986e17-raw-gate-off"
NEW = "20261125-8b11a44-raw"
QA_SECTION = README[
    README.index("### Diagnostic arms") : README.index("### The earlier closed-harness")
]
FLAT = " ".join(QA_SECTION.split())


def correct_by_type(run: str) -> dict[str, list[bool]]:
    by_type: dict[str, list[bool]] = {}
    for row in rows_of(run).values():
        by_type.setdefault(row["category"], []).append(bool(row["correct"]))
    return by_type


def test_the_two_qa_runs_are_committed_with_their_evidence_files_and_addenda() -> None:
    for run, preset in ((RAW, "raw"), (TWIN, "raw-gate-off")):
        names = {path.name for path in (RESULTS / run).iterdir()}
        assert {"SHA256SUMS", "addendum.json", "manifest.json", "metrics.json"} <= names, run
        record = json.loads((RESULTS / run / "run.json").read_text(encoding="utf-8"))
        assert record["kind"] == "qa" and record["smoke"] is False and record["preset"] == preset
        addendum = json.loads((RESULTS / run / "addendum.json").read_text(encoding="utf-8"))
        assert addendum == {
            "reason": "A longer deadline for a loaded host.",
            "recallDeadlineDefaultMs": 6000,
            "recallDeadlineMs": 60000,
        }
        manifest = json.loads((RESULTS / run / "manifest.json").read_text(encoding="utf-8"))
        assert "recall_deadline" not in manifest, run
        assert metrics_of(run)["reproducibility"]["recallDeadlineSource"] == "addendum"
    assert metrics_of(TWIN)["reproducibility"]["sourceRunId"]["value"] == RAW
    assert 'The reason in `addendum.json` is "A longer deadline for a loaded host."' in FLAT
    assert "neither manifest holds the block `recall_deadline`" in FLAT


def test_the_qa_scores_match_a_count_from_the_rows() -> None:
    expected = {RAW: (360, 334), TWIN: (433, 407), NEW: (357, 330)}
    metrics_rows = block("qa-metrics")
    types = {line[0]: line for line in block("qa-types")}
    assert len(metrics_rows) == 3
    for index, run in enumerate((RAW, TWIN, NEW)):
        by_type = correct_by_type(run)
        assert sum(map(len, by_type.values())) == 500 and len(by_type["abstention"]) == 30
        overall = sum(map(sum, by_type.values()))
        answerable = overall - sum(by_type["abstention"])
        assert (overall, answerable) == expected[run]
        assert metrics_rows[index][1].startswith(f"{overall / 5:.2f}% ({overall} of 500)")
        assert metrics_rows[index][2].startswith(f"{answerable / 4.7:.2f}% ({answerable} of 470)")
        for name, flags in by_type.items():
            cell = types[name][2 + index]
            assert cell.startswith(f"{sum(flags) / len(flags) * 100:.2f}% ({sum(flags)})"), name
    assert "72.00" in metrics_rows[0][1] and "86.60" in metrics_rows[1][1]
    assert "71.40" in metrics_rows[2][1] and "71.06" in metrics_rows[0][2]


def sign_test(gained: int, lost: int) -> float:
    ties = gained + lost
    tail = sum(math.comb(ties, i) for i in range(min(gained, lost) + 1)) / 2**ties
    return min(1.0, 2 * tail) if ties else 1.0


def test_the_qa_paired_table_matches_a_count_from_the_rows() -> None:
    raw, twin = rows_of(RAW), rows_of(TWIN)
    assert raw.keys() == twin.keys() and len(raw) == 500
    shown = {line[0]: line for line in block("qa-paired")}
    scopes = {"All questions": None, **{c: c for c in LME.categories}}
    for label, category in scopes.items():
        ids = [q for q in raw if category is None or raw[q]["category"] == category]
        gained = sum(1 for q in ids if twin[q]["correct"] and not raw[q]["correct"])
        lost = sum(1 for q in ids if raw[q]["correct"] and not twin[q]["correct"])
        line = next(v for k, v in shown.items() if k.startswith(label))
        assert line[4] == f"{gained} / {lost}", label
        expected = sign_test(gained, lost)
        assert (line[5] == "< 0.0001" and expected < 0.0001) or (
            abs(float(line[5]) - expected) <= 0.0005 + 0.05 * expected
        ), (label, line[5], expected)
    assert shown["All questions (500)"][4] == "87 / 14"
    assert "+14.60 [+10.80, +18.40]" in shown["All questions (500)"][3]


def test_the_qa_readme_reads_the_twin_as_a_diagnostic_and_claims_no_cause() -> None:
    assert "The twin has this pre-registered reading. It is a diagnostic of the gate" in FLAT
    assert "The table makes no claim about why the runs differ." in FLAT
    assert "It makes no claim to adopt a gate setting, and it changes no default." in FLAT
    assert not [w for w in ("better", "worse", "should adopt", "improves", "hurts") if w in FLAT]


def test_the_qa_cost_table_matches_metrics_json() -> None:
    rows = block("qa-cost")
    for index, run in enumerate((RAW, TWIN, NEW)):
        metrics = metrics_of(run)
        assert metrics["calls"]["writePathLlmCalls"]["value"] == 0
        assert rows[index][-1] == "0"
        assert rows[index][-2] == f"{metrics['cost']['totalUsd']['value']:.2f}"
        summary = json.loads((RESULTS / run / "summary.json").read_text(encoding="utf-8"))
        assert (summary["overall"]["truncated_answers"], summary["overall"]["refused_answers"]) == (
            0,
            0,
        )
        assert summary["judge_unparsed"] == 0
    assert [row[-2] for row in rows] == ["0.36", "2.66", "0.36"]
    assert "All three runs\nmade 0 LLM calls in the write path." in QA_SECTION
    assert "about 11 times longer" in FLAT


def test_the_qa_latency_is_indicative_because_the_host_was_not_quiet() -> None:
    host = block("qa-host")
    assert len(host) == 3
    for index, (run, source) in enumerate(
        ((RAW, "addendum"), (TWIN, "addendum"), (NEW, "manifest"))
    ):
        metrics = metrics_of(run)
        assert metrics["resources"]["quietHost"]["value"] is False
        assert host[index][1] == "False"
        assert host[index][7:] == ["60,000", source]
    assert "The field `quietHost` is false in all three files." in FLAT
    assert "So the latency numbers are indicative only." in FLAT


def test_the_output_limits_come_from_the_manifests_and_no_old_claim_stays() -> None:
    for run in (RAW, TWIN):
        manifest = json.loads((RESULTS / run / "manifest.json").read_text(encoding="utf-8"))
        assert (manifest["reader"]["max_tokens"], manifest["judge"]["max_tokens"]) == (4096, 1024)
    text = " ".join(README.split())
    assert (
        "| Reader output limit | 4,096 tokens, from `max_tokens` in the config, as in the LoCoMo runs |"
        in text
    )
    assert "| Judge output limit | 1,024 tokens, from `max_tokens` in the config |" in text
    assert "The runner uses 1,024 tokens only when the config has no `max_tokens`." in text
    assert "about 0.8 percent" not in text and "1,024 tokens, the runner default" not in text
    assert "A first attempt of the `raw` run used a reader output limit of 1,024 tokens" in FLAT
    for needed in (
        "`gpt4_7abb270c`",
        "in 6 attempts",
        "9 answers were cut",
        "348 of 499 (69.74 percent)",
    ):
        assert needed in FLAT, needed
    assert "is not part of the results and is in no table" in FLAT.replace("This attempt ", "")
    assert not re.search(
        r"(?<![\d.,])348(?![\d.,])",
        " ".join(ln for ln in README.splitlines() if ln.startswith("|")),
    )


def test_the_recall_deadline_robustness_fact_is_stated_with_its_numbers() -> None:
    for needed in (
        "in 485 of 500 questions",
        "4 of the first 343",
        "11 of the last 157",
        "the loaded run kept one row fewer",
        "a set comparison of `recall.jsonl`",
        "The first attempt used the same corpus and is not part of the results.",
        "can differ by a few rows for each question",
    ):
        assert needed in FLAT, needed
    assert 4 + 11 == 15 and 343 + 157 == 500 and 485 + 15 == 500


def test_each_qa_store_holds_one_row_less_than_the_turns_offered() -> None:
    for run in (RAW, TWIN, NEW):
        store = metrics_of(run)["store"]
        assert store["turnsIngested"]["value"] == 246738
        assert store["rowsByTier"]["value"] == {"episodic": 246737}
    cells = block("qa-store")
    assert [line[1:3] for line in cells] == [["246,738", "246,737"]] * 3
    assert "holds 246,737 of the 246,738 turns that the run offered" in FLAT
    assert "76,719 bytes" in FLAT and "65,536 bytes" in FLAT


def test_the_closed_harness_figure_is_in_no_table_and_the_new_runs_are_named_apart() -> None:
    repeats = r"<!-- results:begin history benchmark=longmemeval table=repeats-gate-off(?:-chat)? -->.*?<!-- results:end -->"
    without = re.sub(repeats, "", README, flags=re.DOTALL)
    tables = [line for line in without.splitlines() if line.startswith("|")]
    assert not [line for line in tables if "79.8" in line]
    assert not [
        line for line in tables if "375 of 470" in line and "raw-product-gate-off" not in line
    ]
    assert "79.8" not in QA_SECTION
    record = " ".join(README[README.index("### The earlier closed-harness") :].split())
    assert "500 questions: 470 answerable questions and 30 abstention questions" in record
    assert "71.06 percent for `raw` and 86.60 percent for `raw-gate-off`" in record
    assert "The harness, the settings and the tree differ." in record
    assert "`treeSha`" in FLAT and "`a269a898523e15fc`" in FLAT
    assert metrics_of(RAW)["reproducibility"]["treeSha"]["value"] == "a269a898523e15fc"


def test_the_qa_section_has_short_sentences_and_no_local_path() -> None:
    prose = [ln for ln in QA_SECTION.splitlines() if ln and not ln.startswith(("|", "<!--", "#"))]
    sentences = re.split(r"(?<=[.!?])\s+", " ".join(prose))
    assert max(len(s.split()) for s in sentences) <= 25, max(
        sentences, key=lambda s: len(s.split())
    )
    assert "/Users" not in README and "/tmp" not in README and README.isascii()


def refusal_lines(run: str) -> int:
    path = RESULTS / run / "logs" / "run_qa.log.gz"
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return sum(
            line.startswith("error: ") and "the gate did not apply" in line for line in handle
        )


def test_the_raw_run_names_its_two_deadlines_and_the_addendum_value() -> None:
    for needed in (
        "The `raw` run used two recall deadlines.",
        "ran the first 343 recalls with the shipped deadline of 6 seconds and no deadline variable",
        "ran the last 157 recalls with a deadline of 60 seconds",
        "The value 60,000 in `addendum.json` names the longer deadline of the later recalls.",
        "An addendum holds one value only.",
        "No committed file records the deadline of each invocation.",
        "The twin ran its whole run with a deadline of 60 seconds.",
        "shows the deadline of the last 157 recalls only",
    ):
        assert needed in FLAT, needed
    assert "Both QA runs used" not in README and "the 60 second deadline" not in FLAT
    assert "both runs used a recall deadline" not in (RESULTS / "README.md").read_text()
    assert 343 + 157 == len(rows_of(RAW))


def test_the_refused_recalls_are_counted_from_the_log_and_leave_no_fallback_row() -> None:
    assert (refusal_lines(RAW), refusal_lines(TWIN)) == (18, 0)
    assert fallback_rows(RAW) == [] and fallback_rows(TWIN) == []
    assert (
        "The runner refused 18 recalls of the `raw` run because the gate missed its deadline."
        in FLAT
    )
    assert "Each refused question was asked again. The committed rows hold no fallback row." in FLAT
    assert "A loaded host can change what the gate delivers with no deadline miss." in FLAT


def test_the_figures_from_missing_run_directories_say_so_and_the_old_claims_are_gone() -> None:
    sentence = "These figures come from run directories that are not in this repository."
    assert FLAT.count(sentence) == 2
    assert FLAT.count("They cannot be recomputed from the committed files.") == 2
    assert "Nothing else changed." not in FLAT
    assert "The reader limit rose to 4,096 tokens, as for LoCoMo, after the runner asked." in FLAT
    assert "The `raw` run ingested the corpus again." in FLAT
    assert "probably because the reader used its limit on thinking" in FLAT
    assert "Other runners were active" not in FLAT
    assert "The host had other runners or a high load" in FLAT
    assert "Each run ran once" not in FLAT


def test_the_refused_turn_gives_the_text_and_the_rendered_content_sizes() -> None:
    assert "The text of the turn has 76,719 bytes." in FLAT
    assert "The rendered content that `memory_remember` checks has 76,750 bytes." in FLAT
    assert "Both are above the limit of 65,536 bytes." in FLAT


def test_the_results_table_says_what_the_accuracy_column_means() -> None:
    text = " ".join(README.split())
    assert "For the QA presets it is the judged accuracy over 500 questions." in text
