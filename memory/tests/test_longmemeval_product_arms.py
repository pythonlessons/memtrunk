"""The product-render QA runs of the LongMemEval folder and the README section that quotes them.

Every number is recomputed from ``questions.jsonl``, ``metrics.json``, ``manifest.json`` and the
logs with the standard library, so a table cell and a number in a test come from different code.
"""

from __future__ import annotations

import gzip
import json
import math
import re
from typing import Any

from tests import locomo_benchmark_support as support

support.require_folder()
profiles = support.load_script("bench_profile")

LME = profiles.LONGMEMEVAL
RESULTS = LME.folder / "results"
README = (LME.folder / "README.md").read_text(encoding="utf-8")
P_ON = "20261125-49e7431-raw-product-gate-on"
P_OFF = "20261125-49e7431-raw-product-gate-off"
NEW = "20261125-8b11a44-raw"
OLD = "20261124-a986e17-raw"
RUNS = (P_ON, P_OFF, NEW)
START = README.index("### QA results with the product render")
HEADLINE = README[START : README.index("### Retrieval results")]
FLAT = " ".join(HEADLINE.split())
DIAGNOSTIC = README[
    README.index("### Diagnostic arms") : README.index("### The earlier closed-harness")
]
CATEGORIES = LME.categories
ROW_FIELDS = {
    "category", "correct", "delivered", "delivered_ids", "formatted_chars", "gold_kept", "gold_total",
    "id", "judge_tokens", "kept", "pool", "question_type", "reader_chars", "reader_tokens",
    "scorer_ms", "split",
}  # fmt: skip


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


def groups(rows: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    found = {"All questions": list(rows)}
    for category in CATEGORIES:
        found[category] = [q for q, r in rows.items() if r["category"] == category]
    return found


def sign_test(gained: int, lost: int) -> float:
    ties = gained + lost
    tail = sum(math.comb(ties, i) for i in range(min(gained, lost) + 1)) / 2**ties
    return min(1.0, 2 * tail) if ties else 1.0


def test_the_three_runs_are_committed_with_their_evidence_files() -> None:
    for run, preset in (
        (P_ON, "raw-product-gate-on"),
        (P_OFF, "raw-product-gate-off"),
        (NEW, "raw"),
    ):
        names = {path.name for path in (RESULTS / run).iterdir()}
        assert {"SHA256SUMS", "manifest.json", "metrics.json", "questions.jsonl", "logs"} <= names
        assert "addendum.json" not in names, run
        record = json_of(run, "run.json")
        assert (record["kind"], record["preset"], record["smoke"]) == ("qa", preset, False)
        assert json_of(run, "manifest.json")["recall_deadline"] == {
            "effective_ms": 60000,
            "shipped_ms": 6000,
        }
        assert json_of(run, "metrics.json")["reproducibility"]["recallDeadlineMs"]["value"] == 60000


def test_the_product_runs_share_the_store_of_the_newer_raw_run() -> None:
    for run in (P_ON, P_OFF):
        reproducibility = json_of(run, "metrics.json")["reproducibility"]
        assert reproducibility["sourceRunId"]["value"] == NEW
        assert reproducibility["sourceManifestSha256"]["value"] == "2ccefff52ee6c18b"
    assert {json_of(r, "metrics.json")["store"]["databaseBytes"]["value"] for r in RUNS} == {
        2023555656
    }
    assert "Both runs copied the store of the run `20261125-8b11a44-raw` with `--from-run`." in FLAT
    assert "the two product runs and that run share one store" in FLAT


def test_the_product_arms_use_the_product_prompt_and_the_diagnostic_run_uses_version_3() -> None:
    for run in (P_ON, P_OFF):
        manifest = json_of(run, "manifest.json")
        assert manifest["settings"]["render"] == "product"
        assert manifest["reader"]["prompt_version"] == "product"
        assert (manifest["reader"]["max_tokens"], manifest["judge"]["max_tokens"]) == (4096, 1024)
    assert json_of(NEW, "manifest.json")["reader"]["prompt_version"] == 3
    assert "so the reader prompt version 3 does not apply" in FLAT
    assert "The judge reads the text after the last `Answer:` line of the reply." in FLAT


def test_the_exported_rows_hold_ids_and_numbers_only() -> None:
    for run in RUNS:
        for row in rows_of(run).values():
            assert set(row) == ROW_FIELDS, run
            texts = {k for k, v in row.items() if isinstance(v, str)}
            assert texts == {"id", "category", "split", "question_type"}, (run, texts)
            assert all(isinstance(i, int) for i in row["delivered_ids"])
            assert re.fullmatch(r"longmemeval-[0-9a-z_]+#[0-9]+", row["id"])


def test_the_score_cells_match_a_count_from_the_rows() -> None:
    expected = {P_ON: (369, 342, 27), P_OFF: (404, 375, 29), NEW: (357, 330, 27)}
    shown = list(cells("pa-metrics").values())
    types = cells("pa-types")
    for index, run in enumerate(RUNS):
        rows = rows_of(run)
        by_type = {
            name: [bool(rows[q]["correct"]) for q in ids] for name, ids in groups(rows).items()
        }
        overall = sum(by_type["All questions"])
        answerable = overall - sum(by_type["abstention"])
        assert (overall, answerable, sum(by_type["abstention"])) == expected[run]
        if index < 2:
            assert shown[index][0].startswith(f"{overall / 5:.2f}% ({overall} of 500)")
            assert shown[index][1].startswith(f"{answerable / 4.7:.2f}% ({answerable} of 470)")
            assert shown[index][2] == f"{sum(by_type['abstention']) / 30 * 100:.2f}"
        for name, flags in by_type.items():
            cell = types[name][1 + index]
            assert cell.startswith(f"{sum(flags) / len(flags) * 100:.2f}% ({sum(flags)})"), name
    assert [row[0][:6] for row in shown] == ["73.80%", "80.80%"]
    assert [row[1][:6] for row in shown] == ["72.77%", "79.79%"]


def check_pair(table: str, base: str, other: str) -> None:
    a, b = rows_of(base), rows_of(other)
    assert a.keys() == b.keys() and len(a) == 500
    shown = cells(table)
    for name, ids in groups(a).items():
        gained = sum(1 for q in ids if b[q]["correct"] and not a[q]["correct"])
        lost = sum(1 for q in ids if a[q]["correct"] and not b[q]["correct"])
        line = next(v for k, v in shown.items() if k == f"{name} ({len(ids)})")
        assert line[3] == f"{gained} / {lost}", (table, name)
        expected = sign_test(gained, lost)
        assert (line[4] == "< 0.0001" and expected < 0.0001) or abs(
            float(line[4]) - expected
        ) <= 0.0005 + 0.05 * expected, (table, name, line[4], expected)
        difference = (
            (
                sum(map(bool, (b[q]["correct"] for q in ids)))
                - sum(map(bool, (a[q]["correct"] for q in ids)))
            )
            / len(ids)
            * 100
        )
        assert line[2].startswith(f"{difference:+.2f} ["), (table, name)


def test_the_paired_tables_match_a_count_from_the_rows() -> None:
    check_pair("pa-paired", P_ON, P_OFF)
    check_pair("pa-render", NEW, P_ON)
    check_pair("diag-noise", OLD, NEW)
    assert cells("pa-paired")["All questions (500)"][3:] == ["54 / 19", "< 0.0001"]
    assert cells("pa-render")["All questions (500)"][3:] == ["27 / 15", "0.088"]
    assert cells("diag-noise")["All questions (500)"][3:] == ["13 / 16", "0.71"]


def test_the_context_and_cost_cells_match_metrics_json_and_the_rows() -> None:
    shown = list(cells("pa-cost").values())
    for index, run in enumerate(RUNS):
        rows = rows_of(run)
        mean = sum(r["reader_tokens"][0] for r in rows.values()) / 500
        metrics = json_of(run, "metrics.json")
        assert round(metrics["size"]["readerPromptTokens"]["mean"], 1) == round(mean, 1)
        assert shown[index][5] == f"{mean:,.1f}", run
        assert shown[index][-2] == f"{metrics['cost']['totalUsd']['value']:.2f}", run
        assert shown[index][-1] == "0" and metrics["calls"]["writePathLlmCalls"]["value"] == 0
    means = [float(row[5].replace(",", "")) for row in shown]
    assert [round(m, -2) for m in means[:2]] == [4700.0, 9000.0]
    assert [row[-2] for row in shown] == ["0.37", "0.60", "0.36"]


def test_the_latency_and_host_cells_match_metrics_json() -> None:
    latency, host = list(cells("pa-latency").values()), list(cells("pa-host").values())
    for index, run in enumerate(RUNS):
        metrics = json_of(run, "metrics.json")
        for column, (section, key) in enumerate(
            (("recallEndToEnd", "p50"), ("recallEndToEnd", "p95"), ("recallEndToEnd", "p99"),
             ("chainPerQuestion", "p50"), ("chainPerQuestion", "p95"), ("chainPerQuestion", "p99"))
        ):  # fmt: skip
            assert latency[index][column] == f"{metrics['latencyMs'][section][key]:,.1f}", (
                run,
                key,
            )
        quiet = metrics["resources"]["quietHost"]["value"]
        assert host[index][0] == str(quiet) and quiet is (run != NEW)
        assert host[index][1] == str(metrics["resources"]["concurrentJobs"]["value"])
    assert [row[0] for row in host] == ["True", "True", "False"]
    assert (
        "The field `quietHost` is true for both product\nruns and false for the diagnostic run."
        in HEADLINE
    )


def test_no_run_has_a_refused_recall_or_a_truncated_answer() -> None:
    for run in RUNS:
        with gzip.open(RESULTS / run / "logs" / "run_qa.log.gz", "rt", encoding="utf-8") as handle:
            text = handle.read()
        assert "falling back to control" not in text and "did not apply" not in text, run
        summary = json_of(run, "summary.json")
        assert (
            summary["overall"]["refused_answers"] == 0
            and summary["overall"]["truncated_answers"] == 0
        )
        assert summary["judge_unparsed"] == 0 and summary["complete"] is True
    assert "The runner refused no recall in these runs." in FLAT
    assert "The logs hold no line `falling back to control`." in FLAT


def test_the_headline_names_what_the_reader_gets_and_makes_no_install_claim() -> None:
    for needed in (
        "The reader gets the block of the recall tool, then the question and one wrapper sentence.",
        "The block has a budget of 24,000 characters, a header and an order by time.",
        "The reader gets no reader prompt and no system prompt",
        "The runner uses the session dates of the dataset as the times of the rows",
        "A row in an install has no such prefix.",
        "Both runs are measurements on the store of this benchmark.",
        "The gate is for the memories of coding sessions.",
        "These benchmarks measure something else.",
        "In this benchmark the runner writes all rows of a case in one ingest",
        "`memory_remember` has no timestamp argument.",
        "The results of the gate here are not what the gate of an install would see.",
        "It makes no claim to adopt a gate setting, and it changes no default.",
        "They differ in the render, which includes the reader prompt.",
        "All three runs used a recall deadline of 60 seconds.",
        "The manifests record it in `recall_deadline`.",
    ):
        assert needed in FLAT, needed
    assert not [
        w for w in ("better", "worse", "should adopt", "improves", "hurts", "because") if w in FLAT
    ]
    assert "72.00" not in HEADLINE
    assert (
        "20261125-a986e17-raw-gate-off" not in HEADLINE and "20261124-a986e17-raw`" not in HEADLINE
    )
    headline_table = "\n".join(f"{name}" for name in cells("pa-metrics"))
    assert (
        "71.40" not in "".join(" ".join(v) for v in cells("pa-metrics").values()) + headline_table
    )
    assert "install delivers" not in README and "an install gets" not in README


def test_the_dataset_prefix_length_is_computed_from_the_runner_format() -> None:
    when = "2031/01/04 (Sat) 09:30"
    assert [len(f"[{when}] {speaker}: ") for speaker in ("user", "assistant")] == [31, 36]
    assert "The prefix takes 31 characters for a user turn and 36 for an assistant turn." in FLAT
    source = (support.REPOSITORY / "memtrunk_benchmarks" / "_common.py").read_text(encoding="utf-8")
    assert 'return f"[{session.when}] {turn.speaker}: {bound_turn_text(turn.text)}"' in source


def test_the_diagnostic_section_is_labelled_and_the_old_figure_stays_apart() -> None:
    assert README.count("### Diagnostic arms: the reader reads every delivered row") == 1
    for needed in (
        "In these arms the reader gets the memory lines of every delivered row",
        "They are not the product render.",
        "Where this section says the `raw` run with no more words, it means the run of the older store.",
        "It is a reference for noise: two ingests of the same arm differ by a few questions.",
    ):
        assert needed in " ".join(DIAGNOSTIC.split()), needed
    assert "install" not in DIAGNOSTIC.split("#### Recall deadline")[0].replace("an install", "")
    record = " ".join(README[README.index("### The earlier closed-harness") :].split())
    assert "has the same count" not in record and "match of numbers only" not in record
    assert "This folder does not compare the figures." in record
    assert not [ln for ln in README.splitlines() if ln.startswith("|") and "79.8%" in ln]


def test_the_headline_has_short_sentences_and_short_paragraphs() -> None:
    for section in (HEADLINE, DIAGNOSTIC.split("The field `treeSha`")[0]):
        prose = [p for p in section.split("\n\n") if not p.startswith(("<!--", "###", "|"))]
        paragraphs = [" ".join(p.split()) for p in prose]
        sentences = [s for p in paragraphs for s in re.split(r"(?<=[.!?])\s+", p)]
        assert max(len(s.split()) for s in sentences) <= 25, max(
            sentences, key=lambda s: len(s.split())
        )
        assert max(len(re.split(r"(?<=[.!?])\s+", p)) for p in paragraphs) <= 7
    assert HEADLINE.isascii() and not any(("/" + name) in HEADLINE for name in ("Users", "tmp"))


def test_the_modes_table_lists_the_product_arms_with_their_numbers() -> None:
    packer_twins = ("`raw-product-gate-on-score`", "`raw-product-gate-on-density`")
    rows = [
        ln
        for ln in README.splitlines()
        if ln.startswith("| raw | `raw-product-gate-o")
        and ln.split("|")[2].strip() not in packer_twins
    ]
    arms = [ln for ln in rows if "-stronger`" not in ln and "-chat`" not in ln]
    chat = [ln for ln in rows if "-chat`" in ln]
    assert len(arms) == 2 and len(chat) == 2
    assert "73.80" in arms[0] and "80.80" in arms[1] and "0.37" in arms[0] and "0.60" in arms[1]
    assert "`20261125-49e7431-raw-product-gate-on`" in arms[0]
    assert "`20261125-49e7431-raw-product-gate-off`" in arms[1]
    assert all("no run yet" in ln for ln in chat)
    assert "`raw-product-gate-on-chat`" in chat[0] and "`raw-product-gate-off-chat`" in chat[1]
    assert "have no run under their own name" in " ".join(README.split())
    stronger = {ln.split("|")[2].strip(): ln for ln in rows if "-stronger`" in ln}
    assert len(rows) == 6 and len(stronger) == 2
    on = stronger["`raw-product-gate-on-stronger` (other models than its source)"]
    assert (
        "75.40" in on and "6.47" in on and "`20261128-4d6e0bc-raw-product-gate-on-stronger`" in on
    )
    assert "no run yet" in stronger["`raw-product-gate-off-stronger`"]


def test_the_recalled_rows_column_is_not_presented_as_what_the_product_reader_saw() -> None:
    header = next(
        ln
        for ln in README.splitlines()
        if ln.startswith("| Run | Reader prompt tokens") and "Rows recalled" in ln
    )
    assert "Delivered memories" not in header
    rows = list(cells("pa-cost").values())
    assert [row[4] for row in rows] == ["10.6", "151.3", "10.7"]
    for run, shown in zip(RUNS, rows, strict=True):
        delivered = sum(r["delivered"] for r in rows_of(run).values()) / 500
        assert shown[4] == f"{delivered:.1f}", run
    for needed in (
        "The column Rows recalled is the mean of the rows that the recall returned.",
        "The reader of a product run gets only the rows that fit the block of 24,000 characters.",
        "The committed rows do not hold that count.",
        "Measured outside the committed files, the block of the gate-on run holds 10.6 rows on average and 35 at most.",
        "The block of the gate-off run holds 21.4 rows on average and 49 at most.",
        "No file of this folder holds it, so you cannot recompute it here.",
    ):
        assert needed in FLAT, needed
    assert 10.6 == round(sum(r["delivered"] for r in rows_of(P_ON).values()) / 500, 1)
    assert "Delivered memories, mean" not in HEADLINE


def test_an_empty_block_is_counted_from_the_rows_and_pointed_to_the_gate_section() -> None:
    rows = rows_of(P_ON)
    empty = [q for q, r in rows.items() if r["kept"] == 0]
    assert len(empty) == 21
    assert all(rows[q]["delivered"] == 0 and rows[q]["reader_chars"] == 0 for q in empty)
    assert not [q for q, r in rows_of(P_OFF).items() if r["kept"] == 0]
    assert "In 21 questions the gate-on run kept no row, so the block is empty." in FLAT
    assert "The reader got only the question and the wrapper sentence." in FLAT
    assert (
        "has the column Kept 0 rows. It shows the same count for the diagnostic `raw` run" in FLAT
    )
    assert len([r for r in rows_of(OLD).values() if r["kept"] == 0]) == 21


def test_the_trees_and_the_host_state_stand_next_to_the_render_comparison() -> None:
    trees = {
        run: json_of(run, "metrics.json")["reproducibility"]["treeSha"]["value"] for run in RUNS
    }
    assert trees[P_ON].startswith("49e7431") and trees[P_OFF].startswith("49e7431")
    assert trees[NEW].startswith("8b11a44")
    quiet = {run: json_of(run, "metrics.json")["resources"]["quietHost"]["value"] for run in RUNS}
    assert quiet == {P_ON: True, P_OFF: True, NEW: False}
    assert json_of(NEW, "metrics.json")["resources"]["concurrentJobs"]["value"] == 2
    after = FLAT[FLAT.index("The difference is the product run minus the diagnostic run.") :]
    assert (
        "The product runs ran on the tree `49e7431`. The diagnostic `raw` run ran on the tree `8b11a44`."
        in after
    )
    assert (
        "`quietHost` is false and 2 other runners were active. Both product runs were on a quiet host."
        in after
    )
