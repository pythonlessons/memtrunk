"""The repeat runs and the stronger-model runs of the LoCoMo and LongMemEval folders.

Every number is recomputed from ``questions.jsonl``, ``metrics.json`` and ``manifest.json`` with the
standard library, so a table cell and a number in a test come from different code.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pytest
from tests import locomo_benchmark_support as support

support.require_folder()
history = support.load_script("history_tables")
profiles = support.load_script("bench_profile")
tables = support.load_script("tables")

LME = profiles.LONGMEMEVAL.folder
LOCOMO = support.LOCOMO
LME_RESULTS = LME / "results"
LOCOMO_RESULTS = LOCOMO / "results"
LME_README = (LME / "README.md").read_text(encoding="utf-8")
LOCOMO_README = (LOCOMO / "README.md").read_text(encoding="utf-8")

LOCOMO_RAW = [
    "20261124-a986e17-d2v3-raw", "20261128-50365e2-d2v3-raw", "20261128-e165596-d2v3-raw",
]  # fmt: skip
LOCOMO_LLM = [
    "20261124-78be133-d2v3-llm", "20261128-e165596-d2v3-llm", "20261128-e165596-d2v3-llm-2",
]  # fmt: skip
CHAT_ON = [
    "20261129-8f66d68-raw-product-gate-on", "20261129-8f66d68-raw-product-gate-on-2",
    "20261129-8f66d68-raw-product-gate-on-3",
]  # fmt: skip
CHAT_OFF = [
    "20261129-8f66d68-raw-product-gate-off", "20261129-8f66d68-raw-product-gate-off-2",
    "20261129-8f66d68-raw-product-gate-off-3",
]  # fmt: skip
GATE_ON = [
    "20261125-49e7431-raw-product-gate-on", "20261125-4c2758d-raw-product-gate-on",
    "20261128-e165596-raw-product-gate-on",
]  # fmt: skip
GATE_OFF = [
    "20261125-49e7431-raw-product-gate-off",
    "20261128-e165596-raw-product-gate-off",
    "20261128-e165596-raw-product-gate-off-2",
]
RAW = ["20261124-a986e17-raw", "20261125-8b11a44-raw", "20261128-e165596-raw"]
LLM = ["20261125-4c2758d-llm", "20261128-5ef45f9-llm"]
SOURCE_STORE = "20261125-8b11a44-raw"
NEW_STORE = "20261128-e165596-raw"
SONNET_LOCOMO = "20261128-e165596-raw-stronger"
SONNET_LME = "20261128-4d6e0bc-raw-product-gate-on-stronger"
HAIKU_LOCOMO = "20261128-50365e2-d2v3-raw"
LOCOMO_PROFILE = "20261128-b772bf6-d2v3-raw"

REPEATS = [
    (LOCOMO_RESULTS, LOCOMO_README, "repeats-d2v3-raw", LOCOMO_RAW),
    (LOCOMO_RESULTS, LOCOMO_README, "repeats-d2v3-llm", LOCOMO_LLM),
    (LME_RESULTS, LME_README, "repeats-gate-on", GATE_ON),
    (LME_RESULTS, LME_README, "repeats-gate-off", GATE_OFF),
    (LME_RESULTS, LME_README, "repeats-gate-on-chat", CHAT_ON),
    (LME_RESULTS, LME_README, "repeats-gate-off-chat", CHAT_OFF),
    (LME_RESULTS, LME_README, "repeats-raw", RAW),
    (LME_RESULTS, LME_README, "repeats-llm", LLM),
]


def rows_of(results: Path, run: str) -> dict[str, bool]:
    path = results / run / "questions.jsonl"
    rows = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    return {row["id"]: bool(row["correct"]) for row in rows}


def json_of(results: Path, run: str, name: str) -> Any:
    return json.loads((results / run / name).read_text(encoding="utf-8"))


def block(readme: str, benchmark: str, table: str) -> list[list[str]]:
    pattern = rf"<!-- results:begin history benchmark={benchmark} table={table} -->\n(.*?)\n<!-- results:end -->"
    found = re.search(pattern, readme, re.DOTALL)
    assert found, table
    lines = [line for line in found.group(1).splitlines() if line.startswith("|")][2:]
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]


def sign_p(gained: int, lost: int) -> float:
    n = gained + lost
    tail = sum(math.comb(n, i) for i in range(min(gained, lost) + 1))
    return min(1.0, 2 * tail / 2**n)


def paired(results: Path, first: str, other: str) -> tuple[int, int]:
    a, b = rows_of(results, first), rows_of(results, other)
    assert a.keys() == b.keys()
    return (
        sum(1 for q in a if b[q] and not a[q]),
        sum(1 for q in a if a[q] and not b[q]),
    )


def flat(text: str) -> str:
    return " ".join(text.split())


def benchmark_of(results: Path) -> str:
    return "locomo" if results == LOCOMO_RESULTS else "longmemeval"


@pytest.mark.parametrize(("results", "readme", "table", "runs"), REPEATS)
def test_a_repeat_table_matches_the_counts_the_mean_and_the_range_of_the_rows(
    results: Path, readme: str, table: str, runs: list[str]
) -> None:
    cells = block(readme, benchmark_of(results), table)
    assert len(cells) == len(runs) + 2
    totals = {len(rows_of(results, run)) for run in runs}
    assert len(totals) == 1
    total = totals.pop()
    counts = [sum(rows_of(results, run).values()) for run in runs]
    for line, run, right in zip(cells[: len(runs)], runs, counts, strict=True):
        assert line[0] == f"`{run}`"
        assert line[5] == f"{right:,} of {total:,}"
        assert line[6] == f"{100 * right / total:.2f}"
    mean, spread = cells[-2], cells[-1]
    assert mean[0] == f"Mean of {len(runs)} runs"
    assert mean[5] == f"{sum(counts) / len(counts):,.1f}"
    assert mean[6] == f"{sum(100 * c / total for c in counts) / len(counts):.2f}"
    assert spread[5] == f"{min(counts):,} to {max(counts):,}"
    assert spread[6] == f"{100 * min(counts) / total:.2f} to {100 * max(counts) / total:.2f}"


@pytest.mark.parametrize(("results", "readme", "table", "runs"), REPEATS)
def test_a_repeat_table_pairs_each_later_run_with_the_first_run(
    results: Path, readme: str, table: str, runs: list[str]
) -> None:
    cells = block(readme, benchmark_of(results), table)
    assert len(cells) == len(runs) + 2
    assert cells[0][7] == "" and cells[0][8] == ""
    for line, run in zip(cells[1 : len(runs)], runs[1:], strict=True):
        gained, lost = paired(results, runs[0], run)
        assert line[7] == f"{gained} / {lost}"
        assert line[8] == history.format_p(sign_p(gained, lost))


@pytest.mark.parametrize(("results", "readme", "table", "runs"), REPEATS)
def test_a_repeat_table_shows_the_tree_the_corpus_and_the_host_of_each_run(
    results: Path, readme: str, table: str, runs: list[str]
) -> None:
    cells = block(readme, benchmark_of(results), table)
    assert len(cells) == len(runs) + 2
    for line, run in zip(cells[: len(runs)], runs, strict=True):
        metrics = json_of(results, run, "metrics.json")
        source = metrics["reproducibility"]["sourceRunId"]["value"]
        assert line[1] == f"`{json_of(results, run, 'run.json')['tree'][:7]}`"
        assert line[2] == (f"`{source}`" if source else "own ingest")
        assert line[3] == str(metrics["resources"]["quietHost"]["value"])
        assert line[4] == str(metrics["resources"]["concurrentJobs"]["value"])


def test_a_repeats_table_refuses_runs_that_answer_other_questions() -> None:
    ctx = history.Context(LME_RESULTS, profiles.LONGMEMEVAL)
    with pytest.raises(ValueError, match="must answer the same questions"):
        history.repeats_table({"runs": [LLM[0], CHAT_ON[0]]}, ctx)


def test_the_headline_rows_keep_their_pinned_runs() -> None:
    pins = tables.select_runs(LME_RESULTS, ["raw", "raw-product-gate-on", "raw-product-gate-off"])
    assert {k: v[0] for k, v in pins.items()} == {
        "raw": SOURCE_STORE,
        "raw-product-gate-on": GATE_ON[0],
        "raw-product-gate-off": GATE_OFF[0],
    }
    more = tables.select_runs(LME_RESULTS, ["llm", "raw-product-gate-on-stronger"])
    assert more["llm"][0] == LLM[0] and more["raw-product-gate-on-stronger"][0] == SONNET_LME
    locomo = tables.select_runs(LOCOMO_RESULTS, ["d2v3-raw", "d2v3-llm", "raw-stronger"])
    assert {k: v[0] for k, v in locomo.items()} == {
        "d2v3-raw": LOCOMO_RAW[0],
        "d2v3-llm": LOCOMO_LLM[0],
        "raw-stronger": SONNET_LOCOMO,
    }


def test_the_profile_runs_and_the_default_runs_are_labelled_in_the_repeat_section() -> None:
    headings = [
        "### Product render, gate on, shipped default",
        "### Product render, gate on, chat-history profile (opt-in)",
        "### Product render, gate off, shipped default",
        "### Product render, gate off, chat-history profile (opt-in)",
    ]
    positions = [LME_README.index(heading) for heading in headings]
    assert positions == sorted(positions)
    text = flat(LME_README)
    assert "use the opt-in chat-history profile." in text
    assert (
        "The six other runs use the default settings and the score packer, the shipped default before memtrunk-memory 0.28.0."
        in text
    )
    assert "no stronger-model pair" in text
    for run in (*CHAT_ON, *CHAT_OFF):
        manifest = json_of(LME_RESULTS, run, "manifest.json")["settings"]
        assert manifest["injectionMaxRowChars"] == 500 and manifest["injectionRowExcerpt"] is True
    for run in (*GATE_ON, *GATE_OFF, SONNET_LME):
        manifest = json_of(LME_RESULTS, run, "manifest.json")["settings"]
        assert not {"selectionKeepFloor", "injectionMaxRowChars", "injectionRowExcerpt"} & set(manifest)


def test_the_product_repeats_on_the_new_tree_read_the_new_store() -> None:
    sources = {
        run: json_of(LME_RESULTS, run, "metrics.json")["reproducibility"]["sourceRunId"]["value"]
        for run in (*CHAT_ON, *CHAT_OFF, *GATE_ON, *GATE_OFF)
    }
    assert sources == {
        **{run: NEW_STORE for run in (*CHAT_ON, *CHAT_OFF)},
        GATE_ON[0]: SOURCE_STORE,
        GATE_ON[1]: SOURCE_STORE,
        GATE_ON[2]: NEW_STORE,
        GATE_OFF[0]: SOURCE_STORE,
        GATE_OFF[1]: NEW_STORE,
        GATE_OFF[2]: NEW_STORE,
    }
    for needed in (
        "The product runs on the tree `e165596` read the store of the run `20261128-e165596-raw`.",
        "The other product runs read the store of `20261125-8b11a44-raw`.",
        "So a run on the tree `e165596` is a repeat with a new ingest.",
    ):
        assert needed in flat(LME_README), needed


def test_the_stronger_rows_are_corpus_copies_with_other_models_and_the_same_prompts() -> None:
    for results, run, source, haiku in (
        (LOCOMO_RESULTS, SONNET_LOCOMO, HAIKU_LOCOMO, HAIKU_LOCOMO),
        (LME_RESULTS, SONNET_LME, SOURCE_STORE, GATE_ON[0]),
    ):
        metrics, manifest = (
            json_of(results, run, "metrics.json"),
            json_of(results, run, "manifest.json"),
        )
        base = json_of(results, haiku, "manifest.json")
        assert metrics["reproducibility"]["sourceRunId"]["value"] == source
        assert metrics["reproducibility"]["modelDifference"]
        assert manifest["reader"]["model"] == manifest["judge"]["model"] == "claude-sonnet-5-5"
        assert base["reader"]["model"] == base["judge"]["model"] == "claude-haiku-5-5"
        assert metrics["cost"]["pricePerMillion"]["reader"] == [2.0, 10.0]
        assert metrics["cost"]["pricePerMillion"]["judge"] == [2.0, 10.0]
        assert manifest["reader"]["prompt_sha256"] == base["reader"]["prompt_sha256"]
        assert manifest["judge"]["template_sha256"] == base["judge"]["template_sha256"]
        assert set(rows_of(results, run)) == set(rows_of(results, haiku))


@pytest.mark.parametrize(
    ("results", "readme", "pairs"),
    [
        (LOCOMO_RESULTS, LOCOMO_README, [(HAIKU_LOCOMO, SONNET_LOCOMO, 1248, 1362)]),
        (
            LME_RESULTS,
            LME_README,
            [(GATE_ON[0], SONNET_LME, 369, 377), (GATE_ON[1], SONNET_LME, 365, 377)],
        ),
    ],
)
def test_the_stronger_table_matches_the_paired_counts_of_the_rows(
    results: Path, readme: str, pairs: list[tuple[str, str, int, int]]
) -> None:
    cells = block(readme, benchmark_of(results), "stronger")
    for base, run, right_base, right_run in pairs:
        assert sum(rows_of(results, base).values()) == right_base
        assert sum(rows_of(results, run).values()) == right_run
        gained, lost = paired(results, base, run)
        assert gained - lost == right_run - right_base
        line = next(c for c in cells if c[0] == f"`{run}`" and c[5] == f"`{base}`")
        total = len(rows_of(results, run))
        assert line[6].startswith(f"{100 * (right_run - right_base) / total:+.2f} [")
        assert line[7] == f"{gained} / {lost}"
        assert line[8] == history.format_p(sign_p(gained, lost))
        assert line[2].split("%")[0] == f"{100 * right_run / total:.2f}"
        cost = json_of(results, run, "metrics.json")["cost"]["totalUsd"]["value"]
        assert line[4] == f"{cost:.2f}"


def test_the_stronger_text_states_the_counts_the_costs_and_the_gain_plainly() -> None:
    lme, locomo = flat(LME_README), flat(LOCOMO_README)
    for needed in (
        "The score depends on the reader and the judge model.",
        "A stronger-model row is never the headline.",
        "It copies the store of an earlier run. So it has the same recall and the same question ids.",
        "The Sonnet run scores 377 of 500.",
        "The paired differences against the Haiku runs are +1.60 and +2.40 points.",
        "Both 95 percent intervals include 0.",
        "The gate-on row gains little.",
        "At these prices the Sonnet run cost 6.47 USD and a Haiku run cost 0.37 USD.",
    ):
        assert needed in lme, needed
    for needed in (
        "The score depends on the reader and the judge model.",
        "A stronger-model row is never the headline.",
        "The Sonnet run scores 1,362 of 1,540 and the Haiku run scores 1,248.",
        "The Sonnet run gains 134 questions and loses 20.",
        "The paired difference is +7.40 points.",
        "At these prices the Sonnet run costs 29.94 USD and the Haiku run costs 1.83 USD.",
    ):
        assert needed in locomo, needed
    assert paired(LOCOMO_RESULTS, HAIKU_LOCOMO, SONNET_LOCOMO) == (134, 20)
    assert paired(LME_RESULTS, GATE_ON[0], SONNET_LME) == (25, 17)
    assert paired(LME_RESULTS, GATE_ON[1], SONNET_LME) == (27, 15)
    costs = [
        json_of(LOCOMO_RESULTS, run, "metrics.json")["cost"]["totalUsd"]["value"]
        for run in (SONNET_LOCOMO, HAIKU_LOCOMO)
    ]
    assert [round(c, 2) for c in costs] == [29.94, 1.83]


def test_the_repeat_text_states_the_means_the_ranges_and_the_noise() -> None:
    lme, locomo = flat(LME_README), flat(LOCOMO_README)
    for needed in (
        "The three runs score 415, 411 and 408 of 500. The mean is 411.3 and the range is 408 to 415.",
        "The three runs score 426, 428 and 433 of 500. The mean is 429.0 and the range is 426 to 433.",
        "The three runs score 369, 365 and 365 of 500. The mean is 366.3 and the range is 365 to 369.",
        "The three runs score 404, 399 and 405 of 500. The mean is 402.7 and the range is 399 to 405.",
        "In run 3 of the gate on, one reader call returned no answer text once. The resume of the run did the call again for that row.",
        "The three runs score 360, 357 and 346 of 500. The mean is 354.3 and the range is 346 to 360.",
        "The two runs score 56 and 59 of 70. The mean is 57.5 and the range is 56 to 59.",
        "One run is one estimate.",
        "The spread of the runs shows the noise of one run.",
        "The committed files do not show the cause of the lower score.",
    ):
        assert needed in lme, needed
    for needed in (
        "The three runs score 1,244, 1,248 and 1,255 of 1,540. The mean is 1,249.0 and the range is 1,244 to 1,255.",
        "The three runs score 1,301, 1,305 and 1,295 of 1,540. The mean is 1,300.3 and the range is 1,295 to 1,305.",
        "One run is one estimate.",
        "The spread of the runs shows the noise of one run.",
    ):
        assert needed in locomo, needed


def test_the_llm_subset_timing_and_cost_lines_come_from_the_manifests() -> None:
    serial, sharded = LLM
    first, second = (json_of(LME_RESULTS, run, "manifest.json") for run in LLM)
    metrics = [json_of(LME_RESULTS, run, "metrics.json") for run in LLM]
    assert set(rows_of(LME_RESULTS, serial)) == set(rows_of(LME_RESULTS, sharded))
    assert second["shards"] == 6 and len(second["shard_run_ids"]) == 6 and "shards" not in first

    def seconds(manifest: dict[str, Any]) -> float:
        from datetime import datetime

        start, end = (
            datetime.fromisoformat(manifest["timing"][k]) for k in ("started_at", "finished_at")
        )
        return (end - start).total_seconds()

    assert divmod(int(seconds(first)) // 60, 60) == (14, 50)
    assert divmod(int(seconds(second)) // 60, 60) == (2, 7)
    assert round(metrics[1]["store"]["ingestWallSeconds"]["value"]) == 43259
    assert round(metrics[0]["store"]["ingestWallSeconds"]["value"]) == 50103
    assert metrics[1]["calls"]["writePathLlmCalls"]["value"] == 3415
    assert metrics[0]["calls"]["writePathLlmCalls"]["value"] is None
    stages = metrics[1]["cost"]["stages"]
    assert round(stages["ingestSummarizer"]["usd"]["value"], 2) == 5.50
    assert round(metrics[1]["cost"]["totalUsd"]["value"], 2) == 5.57
    text = flat(LME_README)
    for needed in (
        "The serial run took 14 hours 50 minutes from start to finish. The sharded run took 2 hours 8 minutes.",
        "The shard ingests took 43,259 seconds of work in sum. The serial ingest took 50,103 seconds.",
        "It made 3,415 write-path calls. They cost 5.50 USD.",
        "The run cost 5.57 USD in total, at 0.10 and 0.50 USD per million tokens.",
        "The serial run records no write-path cost, because its ingest did not complete in one run.",
    ):
        assert needed in text, needed


def test_the_stronger_text_states_the_preflight_flag_and_names_no_cause() -> None:
    for readme, results, run in (
        (LOCOMO_README, LOCOMO_RESULTS, SONNET_LOCOMO),
        (LME_README, LME_RESULTS, SONNET_LME),
    ):
        assert json_of(results, run, "manifest.json")["preflight"]["passed"] is False
        text = flat(readme)
        assert (
            "The manifests of both stronger-model runs record `preflight.passed` as false." in text
        )
        assert "The file `preflight.json` of each run directory holds `passed: true`." in text
        assert "That file is not committed. The cause is not decided yet." in text


def test_the_run_notes_state_the_deadline_the_tree_and_the_scratch_tree() -> None:
    for results in (LOCOMO_RESULTS, LME_RESULTS):
        for path in results.glob("20261128-*"):
            deadline = json_of(results, path.name, "metrics.json")["reproducibility"]
            assert deadline["recallDeadlineMs"]["value"] == 60000, path.name
    locomo, lme = flat(LOCOMO_README), flat(LME_README)
    assert json_of(LOCOMO_RESULTS, HAIKU_LOCOMO, "run.json")["tree"].startswith("e165596")
    assert (
        "carries the id of the commit `50365e2`. Its manifest records the tree `e165596`" in locomo
    )
    assert "The two first runs predate the recall deadline field." in locomo
    assert json_of(LME_RESULTS, SONNET_LME, "run.json")["tree"].startswith("4d6e0bc")
    assert "ran from a scratch tree. The tree `4d6e0bc` is not in this repository." in lme
    assert "It is the public commit `4c2758d` with the change `50365e2` on top." in lme
    assert "Its rendering and doc files differ from `50365e2`. The run files are the same." in lme
    assert "The shipped deadline is 6 seconds. This changes no product default." in lme


def test_the_new_sections_have_short_sentences_ascii_text_and_no_local_path() -> None:
    for readme in (LME_README, LOCOMO_README):
        section = readme[
            readme.index("## Repeat runs\n") : readme.index("## Statistics and noise\n")
        ]
        prose = [p for p in section.split("\n\n") if not p.startswith(("<!--", "###", "## "))]
        paragraphs = [" ".join(p.split()) for p in prose]
        sentences = [s for p in paragraphs for s in re.split(r"(?<=[.!?])\s+", p)]
        assert max(len(s.split()) for s in sentences) <= 25, max(
            sentences, key=lambda s: len(s.split())
        )
        assert max(len(re.split(r"(?<=[.!?])\s+", p)) for p in paragraphs) <= 7
        assert section.isascii() and not any(("/" + name) in section for name in ("Users", "tmp"))
        assert ";" not in section.replace("&amp;", "")
        assert not [w for w in ("beats", "outperform", "better than") if w in section]


def test_the_counts_of_the_committed_runs_agree_in_the_folder_readmes() -> None:
    lme_dirs = [p for p in LME_RESULTS.iterdir() if p.is_dir()]
    retrieval = [p for p in lme_dirs if "retrieval" in p.name]
    assert (len(lme_dirs), len(retrieval)) == (34, 2)
    assert len([p for p in lme_dirs if p.name.endswith("-llm")]) == 2
    intro = flat(LME_README)
    assert (
        "Thirty-four runs are committed: two of the retrieval arm and thirty-two of the question answering arm."
        in intro
    )
    assert "Twenty-three of the question answering runs are in the mode `raw`." in intro
    locomo_dirs = [
        p for p in LOCOMO_RESULTS.iterdir() if p.is_dir() and not p.name.startswith("historical-")
    ]
    assert len(locomo_dirs) == 20
    assert "The folder holds twenty runs of the presets and 43 historical runs." in flat(
        LOCOMO_README
    )
    assert len([p for p in LOCOMO_RESULTS.iterdir() if p.name.startswith("historical-")]) == 43
    bench = flat((support.REPOSITORY / "benchmarks" / "README.md").read_text(encoding="utf-8"))
    assert "Twenty runs of the presets and 43 historical runs are committed." in bench
    assert "Thirty-four runs are committed: two of the retrieval arm and thirty-two" in bench
