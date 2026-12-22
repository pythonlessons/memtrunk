"""The llm subset run, the repeat of the product gate-on run and the pinned run of the modes table.

Every number is recomputed from ``questions.jsonl``, ``metrics.json``, ``manifest.json`` and the
logs with the standard library, so a table cell and a number in a test come from different code.
"""

from __future__ import annotations

import gzip
import json
import math
import re
from pathlib import Path
from typing import Any

import pytest

from tests import locomo_benchmark_support as support

support.require_folder()
profiles = support.load_script("bench_profile")
tables = support.load_script("tables")

LME = profiles.LONGMEMEVAL
RESULTS = LME.folder / "results"
README = (LME.folder / "README.md").read_text(encoding="utf-8")
BENCHDOC = support.BENCHMARK_DOC.read_text(encoding="utf-8")
GATEDOC = (support.DOCS / "relevance-gate.md").read_text(encoding="utf-8")
BENCH = (support.REPOSITORY / "memtrunk_benchmarks" / "README.md").read_text(encoding="utf-8")
LLM = "20261125-4c2758d-llm"
REPEAT = "20261125-4c2758d-raw-product-gate-on"
FIRST = "20261125-49e7431-raw-product-gate-on"
NEW_FIRST = "20261129-8f66d68-raw-product-gate-on"
NEWEST_ON = "20261129-8f66d68-raw-product-gate-on-3"
STORE_SOURCE = "20261125-8b11a44-raw"
LLM_SECTION = README[
    README.index("### QA results of the `llm` mode") : README.index("### Diagnostic arms")
]
LLM_FLAT = " ".join(LLM_SECTION.split())
REPEAT_SECTION = README[
    README.index("#### One repeat of the product gate-on run") : README.index(
        "### Retrieval results"
    )
]
REPEAT_FLAT = " ".join(REPEAT_SECTION.split())
MARKER = "[stack lines removed: they matched generic text in the dataset]"


def rows_of(run: str) -> dict[str, dict[str, Any]]:
    path = RESULTS / run / "questions.jsonl"
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def json_of(run: str, name: str) -> Any:
    return json.loads((RESULTS / run / name).read_text(encoding="utf-8"))


def cells(table: str) -> dict[str, list[str]]:
    pattern = rf"<!-- results:begin history benchmark=longmemeval table={table} -->\n(.*?)\n<!-- results:end -->"
    found = re.search(pattern, README, re.DOTALL)
    assert found, table
    lines = [line for line in found.group(1).splitlines() if line.startswith("|")][2:]
    parsed = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
    return {line[0]: line[1:] for line in parsed}


def log_lines(run: str, name: str) -> list[str]:
    with gzip.open(RESULTS / run / "logs" / f"{name}.log.gz", "rt", encoding="utf-8") as handle:
        return handle.read().splitlines()


def sign_test(gained: int, lost: int) -> float:
    ties = gained + lost
    tail = sum(math.comb(ties, i) for i in range(min(gained, lost) + 1)) / 2**ties
    return min(1.0, 2 * tail) if ties else 1.0


def test_the_two_runs_are_committed_with_their_evidence_files() -> None:
    for run, preset, mode in ((LLM, "llm", "llm"), (REPEAT, "raw-product-gate-on", "raw")):
        names = {path.name for path in (RESULTS / run).iterdir()}
        assert {"SHA256SUMS", "manifest.json", "metrics.json", "questions.jsonl", "logs"} <= names
        record = json_of(run, "run.json")
        assert (record["kind"], record["preset"], record["mode"]) == ("qa", preset, mode)
        assert record["smoke"] is False and record["historical"] is False
        assert json_of(run, "manifest.json")["recall_deadline"] == {
            "effective_ms": 60000,
            "shipped_ms": 6000,
        }
        assert json_of(run, "metrics.json")["reproducibility"]["treeSha"]["value"].startswith(
            "4c2758d"
        )


def test_the_llm_cells_match_a_count_from_the_rows() -> None:
    rows = rows_of(LLM)
    assert len(rows) == 70
    by_type: dict[str, list[bool]] = {}
    for row in rows.values():
        by_type.setdefault(row["category"], []).append(bool(row["correct"]))
    assert {name: len(flags) for name, flags in by_type.items()} == {name: 10 for name in by_type}
    assert len(by_type) == 7 and sum(map(sum, by_type.values())) == 56
    types = cells("llm-types")
    assert types["All questions"][0] == "70"
    for name, flags in by_type.items():
        assert types[name][1].startswith(f"{sum(flags) / 10 * 100:.2f}% ({sum(flags)})"), name
    answerable = sum(sum(f) for n, f in by_type.items() if n != "abstention")
    metrics = list(cells("llm-metrics").values())[0]
    assert metrics[1].startswith("80.00% (56 of 70)") and metrics[2].startswith(
        f"{answerable / 60 * 100:.2f}% ({answerable} of 60)"
    )
    assert (answerable, sum(by_type["abstention"])) == (46, 10)
    assert (
        metrics[3] == "100.00"
        and metrics[7:9] == ["n/a", "n/a"]
        and metrics[9:] == ["False", "60,000"]
    )


def test_the_llm_notes_state_what_the_committed_files_record() -> None:
    metrics = json_of(LLM, "metrics.json")
    manifest = json_of(LLM, "manifest.json")
    reason = "an ingest run of this result did not complete: some summarizer calls may be missing"
    assert metrics["calls"]["writePathLlmCalls"] == {"value": None, "nullReason": reason}
    assert (
        metrics["cost"]["totalUsd"]["value"] is None
        and metrics["cost"]["stages"]["ingestSummarizer"]["usd"]["value"] is None
    )
    seconds = metrics["store"]["ingestWallSeconds"]["value"]
    assert (round(seconds), round(seconds / 3600, 1)) == (50103, 13.9)
    assert manifest["write_path"]["summarizerCalls"] == 3600
    assert manifest["corpus_result"]["undigested_sessions"]["count"] == 2
    assert metrics["resources"]["quietHost"]["value"] is False
    summary = json_of(LLM, "summary.json")
    assert (summary["overall"]["refused_answers"], summary["overall"]["truncated_answers"]) == (
        0,
        0,
    )
    assert not [
        ln
        for ln in log_lines(LLM, "run_qa")
        if "falling back to control" in ln or "did not apply" in ln
    ]
    for needed in (
        "It covers a 70-question subset, 10 per type, with seed 0. It is not comparable with the 500-question rows.",
        "The run used consolidation, the gate on, the reader prompt version 3 and the default render.",
        "It took 50,103 seconds, about 13.9 hours (`metrics.json`).",
        "The log `run_qa.log` shows 3 ingest stops. The runner resumed the ingest after each stop",
        "Two stops followed a failed digest. One stop followed a failed write to the store (`memory_capture_turn failed`).",
        "The operator saw a full disk when the write failed. No committed file records that cause.",
        "each resumed run used the same store.",
        "`metrics.json` records only a flag: an ingest run of this result did not complete.",
        "holds no write-path call count and no cost for this run.",
        "The manifest counts 3,600 summarizer calls.",
        "Two sessions have no digest",
        "The recall deadline was 60 seconds, as the manifest records. The shipped deadline is 6 seconds. The runner refused no recall.",
        "The field `quietHost` is false, so the latency is indicative only.",
        "This folder makes no comparison of the 70-question score with the 500-question rows.",
    ):
        assert needed in LLM_FLAT, needed
    assert not [
        w
        for w in ("better", "worse", "beats", "outperform", "improves", "hurts", "should adopt")
        if w in LLM_FLAT
    ]
    assert "5.68" not in README


def test_the_log_marker_replaces_every_traceback_stack() -> None:
    lines = log_lines(LLM, "run_qa")
    tracebacks = [
        i for i, ln in enumerate(lines) if ln.startswith("Traceback (most recent call last):")
    ]
    assert len(tracebacks) == 3
    assert all(lines[i + 1] == MARKER for i in tracebacks)
    assert not [ln for ln in lines if re.match(r'\s+File ".*", line [0-9]+', ln)]
    assert "The log `run_qa.log` holds 3 tracebacks." in LLM_FLAT
    assert f"The marker is `{MARKER}`." in LLM_FLAT
    assert "The original log stays local." in LLM_FLAT


def test_the_repeat_matches_a_count_from_the_rows() -> None:
    first, repeat = rows_of(FIRST), rows_of(REPEAT)
    assert first.keys() == repeat.keys() and len(first) == 500
    right = (
        sum(bool(r["correct"]) for r in first.values()),
        sum(bool(r["correct"]) for r in repeat.values()),
    )
    assert right == (369, 365)
    gained = sum(1 for q in first if repeat[q]["correct"] and not first[q]["correct"])
    lost = sum(1 for q in first if first[q]["correct"] and not repeat[q]["correct"])
    assert (gained, lost, gained + lost) == (8, 12, 20)
    assert f"{sign_test(gained, lost):.2f}" == "0.50"
    assert f"{(right[1] - right[0]) / 5:+.2f}" == "-0.80"
    paired = cells("pa-repeat")["All questions (500)"]
    assert paired[2:4] == ["-0.80 [-2.40, +1.00]", "8 / 12"]
    for needed in (
        "It scores 73.00 percent (365 of 500). The first run scored 73.80 percent (369 of 500).",
        "The two runs differ on 20 of the 500 questions. The repeat gained 8 questions and lost 12.",
        "is -0.80 points with a 95 percent interval of -2.40 to +1.00. The exact sign test gives p = 0.50.",
        "`quietHost` is false. So its recall latency is indicative only.",
        "This is one repeat only.",
    ):
        assert needed in REPEAT_FLAT, needed


def test_the_repeat_ran_on_the_store_of_the_first_run_and_on_a_busy_host() -> None:
    for run in (FIRST, REPEAT):
        assert (
            json_of(run, "metrics.json")["reproducibility"]["sourceRunId"]["value"] == STORE_SOURCE
        )
        assert json_of(run, "metrics.json")["store"]["databaseBytes"]["value"] == 2023555656
    assert json_of(FIRST, "metrics.json")["resources"]["quietHost"]["value"] is True
    assert json_of(REPEAT, "metrics.json")["resources"]["quietHost"]["value"] is False
    first, repeat = cells("pa-repeat-metrics").values()
    assert first[-1] == "True" and repeat[-1] == "False"
    assert float(repeat[-3].replace(",", "")) > float(first[-3].replace(",", ""))
    assert (
        "The repeat ran on the tree `4c2758d`. The first run ran on the tree `49e7431`."
        in REPEAT_FLAT
    )


def test_the_modes_table_shows_the_pinned_first_run_and_not_the_newer_repeat() -> None:
    chosen = tables.select_runs(RESULTS, ["raw-product-gate-on", "llm"])
    assert chosen["raw-product-gate-on"][0] == FIRST and chosen["llm"][0] == LLM
    newest = sorted(p.name for p in RESULTS.iterdir() if p.name.endswith("raw-product-gate-on"))[-1]
    assert newest == NEW_FIRST != FIRST
    row = next(ln for ln in README.splitlines() if ln.startswith("| raw | `raw-product-gate-on`"))
    assert "73.80" in row and f"`{FIRST}`" in row and NEW_FIRST not in row
    llm_row = next(ln for ln in README.splitlines() if ln.startswith("| llm | `llm`"))
    assert "| 70 (subset: per_type 10, seed 0) |" in llm_row and "80.00" in llm_row
    flat = " ".join(README.split())
    assert (
        "The row `raw-product-gate-on` shows the first run of that preset, which `history.toml` pins."
        in flat
    )
    assert (
        "The row `llm` covers 70 questions, 10 for each type. The row `llm-large` shows a partial "
        "run. It covers 325 of the 390 questions of a stratified sample. See the section Large llm "
        "run (partial). Neither row is comparable with the 500-question rows." in flat
    )


def test_a_pin_must_name_a_committed_run_of_the_same_preset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        tables, "pinned_runs", lambda results: {"raw-product-gate-on": "20261125-0000000-missing"}
    )
    with pytest.raises(
        ValueError, match="not a valid committed run of the preset raw-product-gate-on"
    ):
        tables.select_runs(RESULTS, ["raw-product-gate-on"])
    monkeypatch.setattr(tables, "pinned_runs", lambda results: {"raw-product-gate-on": LLM})
    with pytest.raises(
        ValueError, match="not a valid committed run of the preset raw-product-gate-on"
    ):
        tables.select_runs(RESULTS, ["raw-product-gate-on"])
    monkeypatch.setattr(tables, "pinned_runs", lambda results: {})
    assert (
        tables.select_runs(RESULTS, ["raw-product-gate-on"])["raw-product-gate-on"][0] == NEWEST_ON
    )


def test_the_readme_rows_name_the_subset_and_the_label() -> None:
    row = next(
        ln
        for ln in BENCHDOC.splitlines()
        if ln.startswith("| LongMemEval_S, consolidated, stratified subset of 70 questions")
    )
    assert (
        "56 of 70 correct (80.00%, 95% interval 69.2 to 87.7)." in row
        and "Not comparable with the 500-question rows." in row
    )
    old = next(
        ln
        for ln in BENCHDOC.splitlines()
        if ln.startswith("| LongMemEval_S, consolidated, stratified subset of 210 questions")
    )
    assert "not measured yet" in old
    bench_row = next(
        ln
        for ln in BENCH.splitlines()
        if ln.startswith("| LongMemEval_S, consolidated, stratified subset (`--sample-per-type 10")
    )
    assert (
        "56 of 70 correct (80.00%)" in bench_row
        and "Not comparable with the 500-question rows." in bench_row
    )
    assert "The consolidated arm has two runs on a 70-question subset." in " ".join(BENCH.split())
    intro = " ".join(README.split())
    assert (
        "Thirty-four runs are committed: two of the retrieval arm and thirty-two of the question answering arm."
        in intro
    )
    assert (
        "Nine runs are in the mode `llm`. Two of them use a subset of 70 questions. One is a partial run of 325 questions. Six use all 500 questions."
        in intro
    )
    assert (
        "The committed `llm` run has no recorded write-path cost, because its ingest did not complete in one run."
        in intro
    )


def test_the_new_sections_have_short_sentences_and_no_local_path() -> None:
    for section in (LLM_SECTION, REPEAT_SECTION):
        prose = [p for p in section.split("\n\n") if not p.startswith(("<!--", "####", "###"))]
        paragraphs = [" ".join(p.split()) for p in prose]
        sentences = [s for p in paragraphs for s in re.split(r"(?<=[.!?])\s+", p)]
        assert max(len(s.split()) for s in sentences) <= 25, max(
            sentences, key=lambda s: len(s.split())
        )
        assert max(len(re.split(r"(?<=[.!?])\s+", p)) for p in paragraphs) <= 7
        assert section.isascii() and not any(("/" + name) in section for name in ("Users", "tmp"))


def test_the_three_ingest_stops_come_from_the_committed_log() -> None:
    lines = log_lines(LLM, "run_qa")
    stops = [i for i, ln in enumerate(lines) if ln.startswith("== stage ingest failed")]
    assert len(stops) == 3
    kinds = []
    start = 0
    for stop in stops:
        block = "\n".join(lines[start:stop])
        kinds.append("write" if "memory_capture_turn failed" in block else "digest")
        start = stop
    assert kinds == ["digest", "write", "digest"]
    assert [ln for ln in lines if "memory_capture_turn failed" in ln] == [
        "RuntimeError: memory_capture_turn failed: Internal error"
    ]
    assert (
        "full disk" not in "\n".join(lines).lower() and "no space" not in "\n".join(lines).lower()
    )


def test_a_pin_to_a_smoke_or_historical_run_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    real = tables.valid_metrics(RESULTS / FIRST)
    monkeypatch.setattr(tables, "pinned_runs", lambda results: {"raw-product-gate-on": FIRST})
    for flag, value in (("smoke", True), ("historical", True)):
        changed = {**real, "run": {**real["run"], flag: value}}
        monkeypatch.setattr(tables, "valid_metrics", lambda directory, changed=changed: changed)
        with pytest.raises(
            ValueError, match="not a valid committed run of the preset raw-product-gate-on"
        ):
            tables.select_runs(RESULTS, ["raw-product-gate-on"])


def test_a_folder_without_history_toml_pins_nothing(tmp_path: Path) -> None:
    assert tables.pinned_runs(tmp_path) == {}
    assert tables.select_runs(tmp_path, ["raw-product-gate-on"]) == {"raw-product-gate-on": None}


def test_the_stated_counts_of_the_product_runs_agree_in_every_readme() -> None:
    packer_runs = [p for p in RESULTS.iterdir() if re.search(r"-(score|density)(-\d)?$", p.name)]
    assert len(packer_runs) == 12
    assert [r for r in (FIRST, REPEAT, NEWEST_ON)] and len(
        [p for p in RESULTS.iterdir() if "raw-product-gate-on" in p.name and p not in packer_runs]
    ) == 7
    assert len([p for p in RESULTS.iterdir() if p.name.endswith("raw-product-gate-on")]) == 4
    assert len([p for p in RESULTS.iterdir() if "raw-product-gate-off" in p.name]) == 6
    flat = {
        name: " ".join(text.split())
        for name, text in (
            ("benchdoc", BENCHDOC),
            ("gate", GATEDOC),
            ("bench", BENCH),
            ("lme", README),
        )
    }
    assert "one run each" not in " ".join(
        ln for ln in BENCHDOC.splitlines() if "LongMemEval_S" in ln and "82.27" in ln
    )
    assert "Each setting ran once." not in flat["benchdoc"]
    assert (
        "has twelve committed runs with the product render. Six use the default settings and the score packer, the shipped default before memtrunk-memory 0.28.0. They are the gate on three times (369, 365 and 365 of 500) and the gate off three times (404, 399 and 405 of 500). Six use the opt-in chat-history profile. They are the gate on three times (415, 411 and 408 of 500) and the gate off three times (426, 428 and 433 of 500)."
        in flat["benchdoc"]
    )
    assert "(mean of three runs: 369, 365 and 365 of 500)" in flat["benchdoc"] + " " + flat["bench"]
    assert (
        flat["bench"].count("(mean of three runs: 369, 365 and 365 of 500) with the gate on") == 2
    )
    assert flat["bench"].count("It scored 82.27% (415, 411 and 408 of 500) with the gate on") == 2
    assert (
        "has twelve committed `qa_bench` runs" in flat["bench"]
        and "has three committed `qa_bench` runs" not in flat["bench"]
        and "has six committed `qa_bench` runs" not in flat["bench"]
    )
    assert (
        "Twelve product-render runs on LongMemEval_S compare the gate on and off." in flat["gate"]
    )
    assert "Nineteen runs of the mode `raw` use the product render." in flat["lme"]
    assert (
        "Six of them use the default settings and the score packer, the shipped default before memtrunk-memory 0.28.0."
        in flat["lme"]
    )
    assert "Six use the opt-in chat-history profile." in flat["lme"]
    assert "one run for each setting" not in flat["lme"]
    assert "The gate on has a repeat run, which scores 73.00 percent." in flat["lme"]
    assert (
        "The repeat copied the same store, set the gate on explicitly and used the recall deadline of 60 seconds."
        in flat["lme"]
    )
    assert "A p value of 0.50 does not show that the two runs are equal." in flat["lme"]
    assert "The other runs of both arms did the same." in flat["benchdoc"]
    assert (
        "The presets `raw`, `raw-product-gate-on`, `raw-product-gate-off` and `llm` have more than one run."
        in flat["lme"]
    )
    assert "Eight presets have more than one run." in flat["lme"]
    assert (
        "Each preset runs at one seed. The section Repeat runs lists the presets that have more than one run."
        in flat["lme"]
    )
    assert "The text calls them both runs." not in flat["lme"]
    log = log_lines(REPEAT, "run_qa")
    assert next(ln for ln in log if ln.startswith("arm: ")).startswith("arm: selection=on k=150")
    assert json_of(REPEAT, "manifest.json")["from_run"]["runId"] == STORE_SOURCE


def test_the_results_note_names_the_llm_row_and_the_generated_page_shows_it() -> None:
    note = (
        "The presets `llm` and `llm-large` are the exception. The row `llm` covers a per-bucket "
        "sample of 70 questions. The row `llm-large` covers a stratified sample of 390 of the 500 "
        "questions. Neither row is comparable with the 500-question rows."
    )
    assert " ".join(note.split()) in " ".join(profiles.LONGMEMEVAL.results_note.split())
    page = " ".join((RESULTS / "RESULTS.md").read_text(encoding="utf-8").split())
    assert note in page
    render = support.load_script("render_results")
    assert "or the pinned run" in " ".join((render.__doc__ or "").split())


def _exact_sign_p(left: int, right: int) -> float:
    total = left + right
    tail = sum(math.comb(total, i) for i in range(min(left, right) + 1))
    return min(1.0, 2 * tail / 2**total) if total else 1.0


def _rows_by_run(ids: list[str]) -> list[dict[str, dict]]:
    return [
        {
            row["id"]: row
            for row in map(json.loads, (RESULTS / run / "questions.jsonl").read_text().splitlines())
        }
        for run in ids
    ]


def _packer_section() -> str:
    start = README.index("### Packer comparison: score order and density order\n")
    return " ".join(README[start : README.index("\n## ", start)].split())


RAW_SCORE = [f"20261208-50f156b-raw-product-gate-on-score{s}" for s in ("", "-2", "-3")]
RAW_DENSITY = [f"20261208-50f156b-raw-product-gate-on-density{s}" for s in ("", "-2", "-3")]
LLM_SCORE = [
    "20261209-f27d66f-llm-all-score",
    *(f"20261210-f27d66f-llm-all-score-{n}" for n in (2, 3)),
]
LLM_DENSITY = [f"20261210-f27d66f-llm-all-density{s}" for s in ("", "-2", "-3")]


@pytest.mark.parametrize(
    ("score", "density", "majority", "sign", "stable", "stable_text", "same_rows", "mean_block"),
    [
        (
            RAW_SCORE,
            RAW_DENSITY,
            # (p text, only the score side, only the density side)
            ("0.60", 14, 18),
            ("0.90", 28, 30),
            ("0.031", 6, 0),
            "Six questions are correct in all three score runs and wrong in all three density runs. "
            "No question goes the other way. An exact sign test on these two counts gives p 0.031.",
            "494, 486 and 493 of 500 questions",
            "15,272 characters for the score packer and 14,079 for the density packer",
        ),
        (
            LLM_SCORE,
            LLM_DENSITY,
            ("0.071", 10, 21),
            ("0.096", 28, 43),
            ("0.070", 1, 7),
            "Seven questions are correct in all three density runs and wrong in all three score runs. "
            "One goes the other way. An exact sign test on these two counts gives p 0.070.",
            "287, 287 and 288 questions",
            "18,723 and 18,725 characters",
        ),
    ],
)
def test_the_numbers_of_the_packer_section_follow_from_the_committed_rows(
    score: list[str],
    density: list[str],
    majority: tuple[str, int, int],
    sign: tuple[str, int, int],
    stable: tuple[str, int, int],
    stable_text: str,
    same_rows: str,
    mean_block: str,
) -> None:
    section = _packer_section()
    arms = {"score": _rows_by_run(score), "density": _rows_by_run(density)}
    ids = sorted(arms["score"][0])
    correct = {
        arm: [[run[i]["correct"] for i in ids] for run in runs] for arm, runs in arms.items()
    }
    votes = {arm: [sum(col) for col in zip(*runs, strict=True)] for arm, runs in correct.items()}

    voted = {arm: [v >= 2 for v in counts] for arm, counts in votes.items()}
    only_score = sum(a and not b for a, b in zip(voted["score"], voted["density"], strict=True))
    only_density = sum(b and not a for a, b in zip(voted["score"], voted["density"], strict=True))
    assert (only_score, only_density) == majority[1:]

    diffs = [d - s for s, d in zip(votes["score"], votes["density"], strict=True)]
    score_higher, density_higher = sum(x < 0 for x in diffs), sum(x > 0 for x in diffs)
    assert (score_higher, density_higher) == sign[1:]

    score_stable = sum(
        s == 3 and d == 0 for s, d in zip(votes["score"], votes["density"], strict=True)
    )
    density_stable = sum(
        d == 3 and s == 0 for s, d in zip(votes["score"], votes["density"], strict=True)
    )
    assert (score_stable, density_stable) == stable[1:]

    for p, left, right in (majority, sign, stable):
        assert _exact_sign_p(left, right) == pytest.approx(
            float(p), abs=0.5 * 10 ** -len(p.split(".")[1])
        )
    assert f"The exact sign test gives p {majority[0]}." in section
    assert f"of each question gives p {sign[0]}." in section
    assert stable_text in section
    assert f"gives p {_exact_sign_p(*stable[1:]):.3f}." in section

    same_counts = [
        sum(set(a[i]["delivered_ids"] or []) == set(b[i]["delivered_ids"] or []) for i in ids)
        for a, b in zip(arms["score"], arms["density"], strict=True)
    ]
    assert same_rows.replace(" of 500 questions", "").replace(" questions", "") == (
        f"{same_counts[0]}, {same_counts[1]} and {same_counts[2]}"
    )
    assert same_rows in section
    means = {
        arm: round(sum(r["formatted_chars"] for run in runs for r in run.values()) / (3 * len(ids)))
        for arm, runs in arms.items()
    }
    assert f"{means['score']:,}" in mean_block and f"{means['density']:,}" in mean_block
    assert mean_block in section


def test_the_order_and_length_counts_of_the_raw_packer_runs_follow_from_the_committed_rows() -> (
    None
):
    score, density = _rows_by_run(RAW_SCORE)[0], _rows_by_run(RAW_DENSITY)[0]
    same = [
        i
        for i, row in score.items()
        if row["delivered_ids"] and set(row["delivered_ids"]) == set(density[i]["delivered_ids"])
    ]
    order = [i for i in same if score[i]["delivered_ids"] != density[i]["delivered_ids"]]
    length = [i for i in same if score[i]["formatted_chars"] != density[i]["formatted_chars"]]
    assert set(length) <= set(order)
    section = _packer_section()
    assert (
        f"In {len(order)} of the {len(same)} questions of run 1 with the same non-empty rows"
        in section
    )
    assert f"In {len(length)} of them the block also differs in length." in section
