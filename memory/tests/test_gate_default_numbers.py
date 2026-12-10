"""The gate-default statements of the READMEs, pinned against the committed files.

Every number is recomputed from ``questions.jsonl``, ``metrics.json`` and the manifests with the
standard library. The setting that turns the gate off is checked against the settings code.

The headline rows are the shipped default. The opt-in chat-history profile has its own rows, and
every row of it says that it is opt-in and not the product default.
"""

from __future__ import annotations

import gzip
import json
import re
from typing import Any

import pytest
from memtrunk_benchmarks import _qa_embedding_cache, _qa_reuse_run
from memtrunk_memory import hooks_cli
from memtrunk_memory.shared.settings import MemorySettings

from tests import locomo_benchmark_support as support

support.require_folder()
profiles = support.load_script("bench_profile")
render = support.load_script("render_results")
tables = support.load_script("tables")

LME = profiles.LONGMEMEVAL
LME_RESULTS = LME.folder / "results"
LOCOMO_RESULTS = support.LOCOMO / "results"
ROOT = (support.REPOSITORY / "README.md").read_text(encoding="utf-8")
BENCHDOC = support.BENCHMARK_DOC.read_text(encoding="utf-8")
COMPARISONDOC = (support.DOCS / "comparison.md").read_text(encoding="utf-8")
GATEDOC = (support.DOCS / "relevance-gate.md").read_text(encoding="utf-8")
HOWDOC = (support.DOCS / "how-it-works.md").read_text(encoding="utf-8")
DOC_PAGES = {
    f"docs/{page.name}": page.read_text(encoding="utf-8")
    for page in sorted(support.DOCS.glob("*.md"))
}
LME_README = (LME.folder / "README.md").read_text(encoding="utf-8")
LOCOMO_README = (support.LOCOMO / "README.md").read_text(encoding="utf-8")
BENCH_README = (support.REPOSITORY / "memtrunk_benchmarks" / "README.md").read_text(
    encoding="utf-8"
)
MEMORY_README = (support.REPOSITORY / "memory" / "README.md").read_text(encoding="utf-8")
CHANGELOG = (support.REPOSITORY / "CHANGELOG.md").read_text(encoding="utf-8")
PROFILE_ON = "20261129-8f66d68-raw-product-gate-on"
PROFILE_OFF = "20261129-8f66d68-raw-product-gate-off"
PROFILE_ON_RUNS = (PROFILE_ON, PROFILE_ON + "-2", PROFILE_ON + "-3")
PROFILE_OFF_RUNS = (PROFILE_OFF, PROFILE_OFF + "-2", PROFILE_OFF + "-3")
DEFAULT_ON = "20261125-49e7431-raw-product-gate-on"
DEFAULT_OFF = "20261125-49e7431-raw-product-gate-off"
DEFAULT_ON_RUNS = (
    DEFAULT_ON, "20261125-4c2758d-raw-product-gate-on", "20261128-e165596-raw-product-gate-on",
)  # fmt: skip
DEFAULT_OFF_RUNS = (
    DEFAULT_OFF, "20261128-e165596-raw-product-gate-off", "20261128-e165596-raw-product-gate-off-2",
)  # fmt: skip
OLD_ON = "20261124-a986e17-raw"
OLD_OFF = "20261125-a986e17-raw-gate-off"
PROFILE_LABEL = "Chat-history profile (opt-in, not the product default)"
LME_QA_START = LME_README.index("### QA results with the product render")
LME_INTRO = LME_README[LME_QA_START : LME_README.index("#### The shipped default")]
LME_DEFAULT_START = LME_README.index("#### The gate at the shipped default")
LME_DEFAULT_BLOCK = LME_README[
    LME_DEFAULT_START : LME_README.index("The next table pairs the diagnostic run")
]
LME_DEFAULT = " ".join(LME_DEFAULT_BLOCK.split())
LME_PROFILE_START = LME_README.index("#### The chat-history profile (opt-in)")
LME_PROFILE_BLOCK = LME_README[LME_PROFILE_START : LME_README.index("### Retrieval results")]
LME_PROFILE = " ".join(LME_PROFILE_BLOCK.split())
LME_TOP = LME_README[
    LME_README.index("**The result in short.**") : LME_README.index("- [Quick start]")
]
FIRST = BENCHDOC.index("<!-- results:begin history benchmark=longmemeval table=pa-main-paired -->")
ROOT_PROFILE_START = BENCHDOC.index("### The chat-history profile (opt-in)")
ROOT_SECTION = BENCHDOC[
    FIRST : BENCHDOC.index("The LoCoMo cells in the sections below ran on earlier states")
]
ROOT_FLAT = " ".join(ROOT_SECTION.split())
ROOT_DEFAULT = " ".join(BENCHDOC[FIRST:ROOT_PROFILE_START].split())
ROOT_PROFILE = " ".join(
    BENCHDOC[
        ROOT_PROFILE_START : BENCHDOC.index(
            "The gate is for the memories of coding sessions. LoCoMo and LongMemEval measure"
        )
    ].split()
)
DEFAULT_NUMBERS = (
    "73.27% (mean of three runs: 369, 365 and 365 of 500) with the gate on and the score packer, "
    "and 80.53% (404, 399 and 405 of 500) with the gate off."
)
PROFILE_NUMBERS = (
    "It scored 82.27% (415, 411 and 408 of 500) with the gate on and "
    "85.80% (426, 428 and 433 of 500) with the gate off."
)
TYPES = [
    "knowledge-update", "multi-session", "single-session-assistant", "single-session-preference",
    "single-session-user", "temporal-reasoning",
]  # fmt: skip
TYPE_VALUES = (
    r"(knowledge-update|multi-session|single-session-assistant|single-session-preference|"
    r"single-session-user|temporal-reasoning) ([+-][0-9]+[.][0-9]{2})"
)


def rows_of(run: str) -> dict[str, dict[str, Any]]:
    path = LME_RESULTS / run / "questions.jsonl"
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def metrics_of(run: str) -> Any:
    return json.loads((LME_RESULTS / run / "metrics.json").read_text(encoding="utf-8"))


def difference(category: str | None, runs: tuple[str, str] = (PROFILE_ON, PROFILE_OFF)) -> float:
    on, off = rows_of(runs[0]), rows_of(runs[1])
    ids = [q for q, r in on.items() if category is None or r["category"] == category]
    return (
        (sum(bool(off[q]["correct"]) for q in ids) - sum(bool(on[q]["correct"]) for q in ids))
        / len(ids)
        * 100
    )


def test_the_scores_and_the_paired_counts_of_the_profile_match_the_rows() -> None:
    on, off = rows_of(PROFILE_ON), rows_of(PROFILE_OFF)
    assert on.keys() == off.keys() and len(on) == 500
    right_on, right_off = (
        sum(bool(r["correct"]) for r in on.values()),
        sum(bool(r["correct"]) for r in off.values()),
    )
    assert (right_on, right_off) == (415, 426)
    gained = sum(1 for q in on if off[q]["correct"] and not on[q]["correct"])
    lost = sum(1 for q in on if on[q]["correct"] and not off[q]["correct"])
    assert (gained, lost) == (30, 19)
    assert f"{difference(None):+.2f}" == "+2.20"
    for text in (LME_PROFILE, ROOT_PROFILE):
        assert "83.00 percent" in text and "85.20 percent" in text
        assert "+2.20 points with a 95 percent interval of -0.40 to +5.00" in text
        assert "right alone on 30 questions" in text and "right alone on 19" in text
        assert "The exact sign test gives p = 0.15." in text
    assert (
        "| All questions (500) | 83.00 | 85.20 | +2.20 [-0.40, +5.00] | 30 / 19 | 0.15 |"
        in LME_README
    )


def test_the_scores_and_the_paired_counts_of_the_default_match_the_rows() -> None:
    on, off = rows_of(DEFAULT_ON), rows_of(DEFAULT_OFF)
    assert on.keys() == off.keys() and len(on) == 500
    assert (
        sum(bool(r["correct"]) for r in on.values()),
        sum(bool(r["correct"]) for r in off.values()),
    ) == (369, 404)
    gained = sum(1 for q in on if off[q]["correct"] and not on[q]["correct"])
    lost = sum(1 for q in on if on[q]["correct"] and not off[q]["correct"])
    assert (gained, lost) == (54, 19)
    assert f"{difference(None, (DEFAULT_ON, DEFAULT_OFF)):+.2f}" == "+7.00"
    row = "| All questions (500) | 73.80 | 80.80 | +7.00 [+3.80, +10.20] | 54 / 19 | < 0.0001 |"
    assert row in LME_README and row in BENCHDOC
    for text in (LME_DEFAULT, ROOT_DEFAULT):
        assert "73.80 percent" in text and "80.80 percent" in text
        assert "+7.00 points with a 95 percent interval of +3.80 to +10.20" in text
        assert "right alone on 54 questions" in text and "right alone on 19" in text


def summary_rows(readme: str) -> list[list[str]]:
    lines = readme.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("| Arm | Preset | Runs |"))
    return [[c.strip() for c in ln.strip("|").split("|")] for ln in lines[start + 2 : start + 6]]


def test_the_three_run_table_matches_the_metrics_of_the_committed_runs() -> None:
    expected = {
        "Shipped default, gate on": (DEFAULT_ON_RUNS, "73.27%", "365 to 369 of 500", "369", "4,675.4", "1.12"),
        "Shipped default, gate off": (DEFAULT_OFF_RUNS, "80.53%", "399 to 405 of 500", "404", "8,996.1", "1.80"),
        f"{PROFILE_LABEL}, gate on": (PROFILE_ON_RUNS, "82.27%", "408 to 415 of 500", "415", "5,529.1", "1.27"),
        f"{PROFILE_LABEL}, gate off": (PROFILE_OFF_RUNS, "85.80%", "426 to 433 of 500", "426", "9,399.1", "1.87"),
    }  # fmt: skip
    for readme in (BENCHDOC, LME_README):
        rows = summary_rows(readme)
        assert [cells[0] for cells in rows] == list(expected)
        for cells, (runs, mean, span, first, tokens, cost) in zip(
            rows, expected.values(), strict=True
        ):
            scores = [metrics_of(r)["scores"]["overall"]["correct"] for r in runs]
            assert cells[2] == "3"
            assert cells[3] == f"{sum(scores) / 3 / 5:.2f}%" == mean
            assert cells[4] == f"{min(scores)} to {max(scores)} of 500" == span
            assert cells[5] == f"{scores[0]} of 500" == f"{first} of 500"
            means = [metrics_of(r)["size"]["readerPromptTokens"]["mean"] for r in runs]
            assert cells[6] == f"{sum(means) / 3:,.1f}" == tokens
            costs = [metrics_of(r)["cost"]["totalUsd"]["value"] for r in runs]
            assert cells[7] == f"{sum(costs):.2f}" == cost
        assert [cells[1] for cells in rows][:2] == [
            "`raw-product-gate-on`",
            "`raw-product-gate-off`",
        ]
        assert rows[2][1].startswith("`raw-product-gate-on-chat`")
        assert rows[3][1].startswith("`raw-product-gate-off-chat`")


def test_the_profile_texts_state_the_settings_the_cost_and_that_the_profile_is_opt_in() -> None:
    for flat in (LME_PROFILE, ROOT_PROFILE):
        assert "The chat-history profile is not the product default." in flat
        assert "It is opt-in and off unless you set it." in flat
        assert "It is not tuned for coding sessions." in flat
        assert "The settings are opt-in and off by default, also in the local engine." in flat
        assert "the gate alone decides how many rows reach the block" in flat.lower()
        for variable in (
            "`MEMORY_SELECTION_KEEP_FLOOR=30`",
            "`MEMORY_INJECTION_MAX_ROW_CHARS=500`",
            "`MEMORY_INJECTION_ROW_EXCERPT=true`",
            "`MEMORY_INJECTION_ROW_CAP_EXEMPT_ROWS=3`",
        ):
            assert variable in flat, variable
        assert "That is 1.18 times as many, about 18 percent more." in flat
        assert "A run of 500 questions costs 0.42 USD for the reader and the judge." in flat
        assert "5,529.6 tokens for each question in the first run" in flat
        assert "held 4,692.5" in flat
    assert (
        "`raw-product-gate-on-chat`" in LME_PROFILE and "`raw-product-gate-off-chat`" in LME_PROFILE
    )
    assert "`--keep-floor 30 --max-row-chars 500 --row-excerpt --row-exempt-rows 3`" in LME_PROFILE
    first_on = metrics_of(PROFILE_ON)["size"]["readerPromptTokens"]["mean"]
    first_default = metrics_of(DEFAULT_ON)["size"]["readerPromptTokens"]["mean"]
    assert round(first_on / first_default, 2) == 1.18
    assert round(metrics_of(PROFILE_ON)["cost"]["totalUsd"]["value"], 2) == 0.42
    assert round(metrics_of(DEFAULT_ON)["cost"]["totalUsd"]["value"], 2) == 0.37


def test_the_first_screen_states_the_default_first_and_the_profile_as_opt_in() -> None:
    top = " ".join(LME_TOP.split())
    assert top.index("73.3 percent") < top.index("82.3 percent") < top.index("85.8 percent")
    for text in (
        top,
        " ".join(LME_INTRO.split()),
        " ".join(
            BENCHDOC[BENCHDOC.index("The raw arm on 500 questions has twelve") : FIRST].split()
        ),
    ):
        assert "369, 365 and 365 of 500" in text
        assert "415, 411 and 408 of 500" in text
    for text in (top, ROOT_PROFILE):
        assert "not the product default" in text
    assert "(369, 365 and 365 of 500)" in top
    assert "delivers few rows, about 11 for each question" in top
    assert "82.3 percent with the gate on (415, 411 and 408 of 500)" in top
    assert "85.8 percent with the gate off (426, 428 and 433 of 500)" in top
    assert "costs about 18 percent more reader tokens" in top
    assert "not tuned for coding sessions" in top
    assert "The gate alone decides the default size of the context." in top
    assert "delivers few rows, about 11 for each question" in " ".join(
        BENCHDOC[BENCHDOC.index("The raw arm on 500 questions has twelve") : FIRST].split()
    )
    assert metrics_of(DEFAULT_ON)["size"]["deliveredRows"]["mean"] < 11


def test_the_readme_benchmark_summary_states_the_default_and_the_profile() -> None:
    start = ROOT.index("## Benchmarks")
    top = " ".join(ROOT[start : ROOT.index("\n## ", start + 1)].split())
    assert (
        "With the gate on and the default settings, the score packer scores 73.3 percent on LongMemEval-S (369, 365 and 365 of 500)."
        in top
    )
    assert "delivers few rows, about 11 for each question" in top
    assert "82.3 percent with the gate on (415, 411 and 408 of 500)" in top
    assert "85.8 percent with the gate off (426, 428 and 433 of 500)" in top
    assert top.index("73.3 percent") < top.index("82.3 percent")
    assert "about 18 percent more reader tokens" in top
    assert "not the product default" in top and "not tuned for coding sessions" in top
    profile_link = "docs/benchmarks.md#the-chat-history-profile-opt-in"
    assert f"(https://github.com/pythonlessons/memtrunk/blob/main/{profile_link})" in top
    assert "### The chat-history profile (opt-in)" in BENCHDOC
    sentences = re.split(r"(?<=[.!?])\s+", top)
    assert max(len(s.split()) for s in sentences) <= 25


def test_no_text_says_that_the_default_scores_the_profile_numbers() -> None:
    profile_numbers = ("82.3", "82.27", "85.8", "85.80", "1,262", "81.95")
    documents = {
        "README.md": ROOT,
        **DOC_PAGES,
        "longmemeval": LME_README,
        "locomo": LOCOMO_README,
        "benchmarks": BENCH_README,
        "memory": MEMORY_README,
        "changelog": CHANGELOG,
    }
    unlabelled = []
    for name, document in documents.items():
        for block in document.split("\n\n"):
            if block.startswith(("<!--", "```")):
                continue
            if block.startswith("|") and not block.startswith("| LongMemEval_S, raw"):
                continue
            for sentence in re.split(r"(?<=[.!?])\s+", " ".join(block.split())):
                if any(number in sentence for number in profile_numbers) and not any(
                    word in sentence.lower() for word in ("opt-in", "profile", "keep floor")
                ):
                    unlabelled.append((name, sentence))
    assert unlabelled == []
    for readme in (ROOT, *DOC_PAGES.values(), LME_README, LOCOMO_README):
        assert (
            "new local defaults" not in readme.lower()
            and "old local defaults" not in readme.lower()
        )
        assert "new defaults" not in readme.lower() and "old defaults" not in readme.lower()


def test_the_difference_by_type_of_the_profile_matches_the_rows_and_the_paired_table() -> None:
    expected = [f"{difference(t):+.2f}" for t in TYPES]
    assert expected == ["-4.17", "+4.13", "-3.57", "-3.33", "+6.25", "+7.09"]
    found = re.findall(TYPE_VALUES, LME_PROFILE)
    assert [name for name, _ in found] == TYPES
    assert [value for _, value in found] == expected
    table = LME_README[LME_README.index("table=chat-paired -->") :]
    for name, value in zip(TYPES, expected, strict=True):
        line = next(ln for ln in table.splitlines() if ln.startswith(f"| {name} ("))
        assert f"| {value} [" in line, name


def test_the_difference_by_type_of_the_default_matches_the_rows_and_the_paired_table() -> None:
    default = (DEFAULT_ON, DEFAULT_OFF)
    expected = [f"{difference(t, default):+.2f}" for t in TYPES]
    assert expected == ["+2.78", "+6.61", "+0.00", "+3.33", "+7.81", "+13.39"]
    for text in (LME_DEFAULT, ROOT_DEFAULT):
        found = re.findall(TYPE_VALUES, text)
        assert [name for name, _ in found] == TYPES
        assert [value for _, value in found] == expected
    table = LME_README[LME_README.index("table=pa-paired -->") :]
    for name, value in zip(TYPES, expected, strict=True):
        line = next(ln for ln in table.splitlines() if ln.startswith(f"| {name} ("))
        assert f"| {value} [" in line, name


def test_the_context_figures_of_the_profile_match_the_metrics_and_the_rows() -> None:
    on, off = metrics_of(PROFILE_ON), metrics_of(PROFILE_OFF)
    assert round(on["size"]["deliveredRows"]["mean"], 1) == 28.9
    assert round(off["size"]["deliveredRows"]["mean"], 1) == 151.3
    tokens = (on["size"]["readerPromptTokens"]["mean"], off["size"]["readerPromptTokens"]["mean"])
    assert [round(t, 1) for t in tokens] == [5529.6, 9399.1]
    assert 0.55 < tokens[0] / tokens[1] < 0.65
    sizes_on = [r["formatted_chars"] for r in rows_of(PROFILE_ON).values()]
    sizes_off = [r["formatted_chars"] for r in rows_of(PROFILE_OFF).values()]
    assert round(sum(sizes_on) / 500) == 15213
    assert (min(sizes_off), max(sizes_off)) == (25367, 25440)
    assert "recalls 28.9 rows for each question" in LME_PROFILE
    assert "The gate-off run recalls 151.3 rows." in LME_PROFILE
    assert "15,213 characters on average over all 500 questions with the gate on" in LME_PROFILE
    assert "every block has 25,367 to 25,440 characters" in LME_PROFILE
    assert "5,529.6 tokens with the gate on and 9,399.1 with the gate off" in LME_PROFILE
    assert "So the profile with the gate on sends about 59 percent of the context." in LME_PROFILE
    assert "recalls 28.9 rows for each question" in ROOT_PROFILE
    assert "15,213 characters on average over all 500 questions" in ROOT_PROFILE


def test_the_context_figures_of_the_default_keep_their_rows() -> None:
    on, off = metrics_of(DEFAULT_ON), metrics_of(DEFAULT_OFF)
    assert round(on["size"]["deliveredRows"]["mean"], 1) == 10.6
    assert round(off["size"]["deliveredRows"]["mean"], 1) == 151.3
    tokens = (on["size"]["readerPromptTokens"]["mean"], off["size"]["readerPromptTokens"]["mean"])
    assert [round(t, 1) for t in tokens] == [4692.5, 8996.6]
    assert 0.45 < tokens[0] / tokens[1] < 0.55
    sizes_on = [r["formatted_chars"] for r in rows_of(DEFAULT_ON).values()]
    sizes_off = [r["formatted_chars"] for r in rows_of(DEFAULT_OFF).values()]
    assert round(sum(sizes_on) / 500) == 13164
    assert (min(sizes_off), max(sizes_off)) == (25404, 25440)
    for text in (LME_DEFAULT, ROOT_DEFAULT):
        assert "recalls 10.6 rows for each question" in text
        assert "13,164 characters on average over all 500 questions with the gate on" in text
        assert "every block has 25,404 to 25,440 characters" in text
        assert "4,692.5 tokens with the gate on and 8,996.6 with the gate off" in text
        assert "So the gate sends about half of the context." in text


def test_the_gold_loss_of_the_diagnostic_arms_matches_the_rows() -> None:
    on, off = rows_of(OLD_ON), rows_of(OLD_OFF)
    answerable = [q for q, r in on.items() if r["gold_total"]]
    lost = [q for q in answerable if off[q]["gold_kept"] > on[q]["gold_kept"]]
    assert len(answerable) == 470 and sum(on[q]["gold_total"] for q in answerable) == 890
    assert len(lost) == 72 and sum(off[q]["gold_kept"] - on[q]["gold_kept"] for q in lost) == 102
    assert "72 of the 470 answerable questions lost a gold session" in " ".join(GATEDOC.split())
    assert "That is 102 of 890 gold sessions." in " ".join(GATEDOC.split())


def grid_rows() -> dict[tuple[str, str], list[str]]:
    start = BENCHDOC.index("<!-- results:begin history benchmark=locomo table=grid -->")
    lines = BENCHDOC[start : BENCHDOC.index("<!-- results:end -->", start)].splitlines()[3:]
    parsed = [[c.strip().strip("`") for c in ln.strip("|").split("|")] for ln in lines]
    return {(p[0], p[1]): p for p in parsed}


def test_the_locomo_statement_matches_the_committed_grid_and_the_canonical_runs() -> None:
    grid = grid_rows()
    for (corpus, k), row in grid.items():
        p = float(row[6])
        if corpus == "grid-cons":
            assert p > 0.05, (corpus, k)
    for k in ("10", "25"):
        assert grid[("grid-raw", k)][4].startswith("-") and float(grid[("grid-raw", k)][6]) < 0.05
    assert (
        grid[("grid-raw", "none")][4].startswith("+") and grid[("grid-raw", "none")][6] == "0.045"
    )
    assert grid[("grid-raw", "50")][6] == "0.31"
    for run in (
        "20261124-78be133-d2v3-llm", "20261124-a986e17-d2v3-raw", "20261128-b772bf6-d2v3-raw",
    ):  # fmt: skip
        manifest = json.loads((LOCOMO_RESULTS / run / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["settings"]["selection"]["mode"] == "on", run
    canonical = [
        p.name
        for p in LOCOMO_RESULTS.iterdir()
        if p.is_dir() and not p.name.startswith("historical-")
    ]
    packer = [
        f"20261210-f27d66f-d2v3-{preset}{suffix}"
        for preset in ("raw-score", "raw", "llm-score", "llm")
        for suffix in ("", "-2", "-3")
    ]
    assert sorted(canonical) == sorted([
        "20261124-78be133-d2v3-llm", "20261124-a986e17-d2v3-raw",
        "20261128-50365e2-d2v3-raw", "20261128-b772bf6-d2v3-raw", "20261128-e165596-d2v3-llm",
        "20261128-e165596-d2v3-llm-2", "20261128-e165596-d2v3-raw", "20261128-e165596-raw-stronger",
        *packer,
    ])  # fmt: skip
    pinned = tables.select_runs(LOCOMO_RESULTS, ("d2v3-raw", "d2v3-llm", "raw-stronger"))
    assert {k: v[0] for k, v in pinned.items()} == {
        "d2v3-raw": "20261124-a986e17-d2v3-raw", "d2v3-llm": "20261124-78be133-d2v3-llm",
        "raw-stronger": "20261128-e165596-raw-stronger",
    }  # fmt: skip
    for needed in (
        "On LoCoMo, the committed gate grid compares the gate on and off at an 8,000-character budget with reader prompt v2.",
        "The two canonical LoCoMo runs have the gate on, and the repository holds no canonical LoCoMo run with the gate off.",
        "On the consolidated corpus, no pair differs at the 0.05 level.",
        "the gate-on cell scores lower at `k` 10 and 25 and higher at `k` none.",
    ):
        assert needed in ROOT_FLAT, needed
    raw = json.loads(
        (LOCOMO_RESULTS / "20261124-a986e17-d2v3-raw" / "metrics.json").read_text(encoding="utf-8")
    )
    overall = raw["scores"]["overall"]
    assert (overall["correct"], round(overall["accuracy"] * 100, 2)) == (1244, 80.78)
    profile = json.loads(
        (LOCOMO_RESULTS / "20261128-b772bf6-d2v3-raw" / "metrics.json").read_text(encoding="utf-8")
    )["scores"]["overall"]
    assert (profile["correct"], round(profile["accuracy"] * 100, 2)) == (1262, 81.95)
    assert (
        "With the opt-in chat-history profile, which is not the product default, the raw run "
        "`20261128-b772bf6-d2v3-raw` scores 81.95% (1,262 of 1,540)."
        in " ".join(COMPARISONDOC.split())
    )


def test_the_locomo_readme_states_the_default_and_the_profile_from_the_committed_runs() -> None:
    flat = " ".join(LOCOMO_README.split())
    default = [
        json.loads((LOCOMO_RESULTS / r / "metrics.json").read_text(encoding="utf-8"))
        for r in (
            "20261124-a986e17-d2v3-raw", "20261128-50365e2-d2v3-raw", "20261128-e165596-d2v3-raw",
        )
    ]  # fmt: skip
    counts = [m["scores"]["overall"]["correct"] for m in default]
    assert counts == [1244, 1248, 1255] and sum(counts) / 3 == 1249.0
    assert "scores 81.95 percent (1,262 of 1,540)" in flat
    assert "scored 1,244, 1,248 and 1,255 of 1,540. Their mean is 1,249.0 (81.10 percent)." in flat
    first = flat[flat.index("**The result in short.**") :]
    assert first.index("81.1 percent") < first.index("81.95 percent")
    assert "is not the product default" in flat and "not tuned for coding sessions" in flat
    manifest = json.loads(
        (LOCOMO_RESULTS / "20261128-b772bf6-d2v3-raw" / "manifest.json").read_text(encoding="utf-8")
    )
    settings = manifest["settings"]
    assert settings["selectionKeepFloor"] == 30
    assert not [k for k in settings if k.startswith("injectionMaxRow")]
    assert "injectionRowExcerpt" not in settings and "injectionRowCapExemptRows" not in settings
    assert "records the keep floor of 30 only" in flat
    llm = [
        json.loads(ln)
        for ln in (LOCOMO_RESULTS / "20261128-e165596-d2v3-llm" / "questions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(llm) == 1540 and sum(1 for r in llm if 1 <= r["kept"] <= 29) == 168
    assert "has 168 of 1,540 blocks that keep 1 to 29 rows" in flat
    assert "The consolidated arm `d2v3-llm` was not run again." in flat
    assert "## The chat-history profile (opt-in)" in LOCOMO_README


def test_the_benchmark_page_table_rows_say_what_is_committed() -> None:
    flat = " ".join(BENCHDOC.split())
    row = next(ln for ln in BENCHDOC.splitlines() if ln.startswith("| LongMemEval_S, raw turns |"))
    assert DEFAULT_NUMBERS in row and PROFILE_NUMBERS in row and "not measured yet" not in row
    assert row.index("73.27%") < row.index("82.27%")
    assert "is not the product default" in row
    consolidated = next(
        ln for ln in BENCHDOC.splitlines() if ln.startswith("| LongMemEval_S, consolidated")
    )
    assert "not measured yet" in consolidated
    comparison = next(
        ln for ln in COMPARISONDOC.splitlines() if ln.startswith("| **MemTrunk** | 83.90%")
    )
    assert (
        "In raw mode, with no write-path LLM call, the canonical run scores 80.78% (1,244 of 1,540)."
        in comparison
    )
    assert f"| {DEFAULT_NUMBERS} Product render, `claude-haiku-5-5` reader and judge" in comparison
    assert (
        "The opt-in chat-history profile is not the product default. " + PROFILE_NUMBERS
        in comparison
    )
    assert "not measured here" not in comparison
    assert "These figures are not reproducible here." in flat
    assert [ln for ln in BENCHDOC.splitlines() if "79.8%" in ln and "| " in ln[:2]] == []
    assert "It is the only LoCoMo measurement of the gate that this repository holds." in flat
    assert "The QA grid is the only measurement that this repository holds." not in flat
    assert "This repository holds no\n  measurement." not in BENCHDOC


def test_the_off_setting_is_the_environment_variable_that_the_settings_code_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hooks_cli, "selection_blocker", lambda settings=None: None)
    monkeypatch.delenv("MEMORY_LOCAL_SELECTION", raising=False)
    default = MemorySettings(_env_file=None)
    assert "memory_local_selection" not in default.model_fields_set
    assert hooks_cli.local_selection_mode(default) == "on"
    monkeypatch.setenv("MEMORY_LOCAL_SELECTION", "off")
    explicit = MemorySettings(_env_file=None)
    assert "memory_local_selection" in explicit.model_fields_set
    assert explicit.memory_local_selection == "off"
    assert hooks_cli.local_selection_mode(explicit) == "off"
    monkeypatch.setenv("MEMORY_LOCAL_SELECTION", "maybe")
    with pytest.raises(ValueError, match="MEMORY_LOCAL_SELECTION must be one of on, off"):
        MemorySettings(_env_file=None)


def test_the_readmes_name_the_off_setting_and_make_no_other_claim() -> None:
    sentence = "set `MEMORY_LOCAL_SELECTION=off` in the environment of the process that runs the hooks and the MCP server."
    assert sentence in LME_DEFAULT and sentence in ROOT_FLAT
    assert "run `export MEMORY_LOCAL_SELECTION=off` before you start Claude Code." in LME_DEFAULT
    assert (
        "The runner option `--selection off` sets the same setting for a benchmark run."
        in LME_DEFAULT
    )
    section = (support.REPOSITORY / "memtrunk_benchmarks" / "_qa_selection.py").read_text(
        encoding="utf-8"
    )
    assert (
        "def apply_mode(mode: LocalSelectionMode) -> None:" in section
        and "memory_local_selection = mode" in section
    )
    for text in (LME_DEFAULT, ROOT_FLAT):
        assert "In the local engine the gate is on by default." in text
        assert "The gate is for the memories of coding sessions." in text or text is LME_DEFAULT
        assert not [
            w
            for w in (
                "better",
                "worse",
                "should adopt",
                "improves",
                "hurts",
                "because",
                "we recommend",
            )
            if w in text
        ]
    assert (
        "The gate is for the memories of coding sessions. LoCoMo and LongMemEval measure recall from chat histories."
        in ROOT_FLAT
    )
    assert "The results are not what the gate sees in an install." in ROOT_FLAT


def test_the_new_paragraphs_have_short_sentences_and_no_local_path() -> None:
    for section in (
        LME_TOP,
        LME_INTRO,
        LME_PROFILE_BLOCK,
        LME_DEFAULT_BLOCK,
        BENCHDOC[BENCHDOC.index("The raw arm on 500 questions has twelve") : FIRST],
        ROOT_SECTION,
        LOCOMO_README[
            LOCOMO_README.index("**The result in short.**") : LOCOMO_README.index("- [Quick start]")
        ],
        LOCOMO_README[
            LOCOMO_README.index("## The chat-history profile (opt-in)") : LOCOMO_README.index(
                "<!-- results:begin history benchmark=locomo table=chat-locomo -->"
            )
        ],
    ):
        prose = [p for p in section.split("\n\n") if not p.startswith(("<!--", "####", "###", "|"))]
        paragraphs = [" ".join(p.split()) for p in prose]
        sentences = [s for p in paragraphs for s in re.split(r"(?<=[.!?])\s+", p)]
        assert max(len(s.split()) for s in sentences) <= 25, max(
            sentences, key=lambda s: len(s.split())
        )
        assert max(len(re.split(r"(?<=[.!?])\s+", p)) for p in paragraphs) <= 7
        assert section.isascii() and not any(("/" + name) in section for name in ("Users", "tmp"))


def test_a_shared_document_keeps_the_blocks_of_another_benchmark(tmp_path: Any) -> None:
    results = LME_RESULTS
    foreign = "<!-- results:begin history benchmark=locomo table=grid -->\nkeep this\n<!-- results:end -->"
    own = "<!-- results:begin history benchmark=longmemeval table=pa-main-paired -->\nold\n<!-- results:end -->"
    metrics = "<!-- results:begin metrics run=20261124-78be133-d2v3-llm section=size -->\nkeep\n<!-- results:end -->"
    text = f"{foreign}\n\n{own}\n\n{metrics}\n"
    out = render.generated_text(text, results, "README.md", "longmemeval")
    assert (
        foreign in out and metrics in out and "old" not in out and "| All questions (500) |" in out
    )
    with pytest.raises(render.BlockError):
        render.generated_text(text, results, "README.md")


def test_the_default_is_qualified_and_the_runs_name_their_gate_setting_and_deadline() -> None:
    qualification = (
        "In the local engine the gate is on by default. It needs the local embedder, the model in the cache, "
        "NumPy and a verified weights file. The HTTP memory service and a lexical-only install run with the gate off."
    )
    for text in (LME_DEFAULT, ROOT_FLAT):
        assert qualification in text
    assert "The runner set the gate explicitly in both runs" in LME_DEFAULT
    assert (
        "The runner set the gate explicitly in both runs, and both used a recall deadline of 60 seconds."
        in ROOT_FLAT
    )
    assert "Both used a recall deadline of 60 seconds." in LME_DEFAULT
    for run in (PROFILE_ON, PROFILE_OFF, DEFAULT_ON, DEFAULT_OFF):
        manifest = json.loads((LME_RESULTS / run / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["recall_deadline"]["effective_ms"] == 60000
        with gzip.open(LME_RESULTS / run / "logs" / "run_qa.log.gz", "rt", encoding="utf-8") as log:
            arm = next(line for line in log if line.startswith("arm: "))
        assert arm.startswith(
            "arm: selection=" + ("on" if run.endswith("gate-on") else "off") + " k=150"
        ), run
    table = GATEDOC[
        GATEDOC.index("## Turn the gate on or off") : GATEDOC.index("## What the gate costs")
    ]
    assert "| The HTTP memory service | off, until you set `MEMORY_LOCAL_SELECTION=on` |" in table
    assert "| Lexical-only recall, or the model is not installed | off |" in table


def test_the_block_mean_names_the_empty_blocks_and_the_abstention_bucket() -> None:
    sizes = [r["formatted_chars"] for r in rows_of(PROFILE_ON).values()]
    full = [s for s in sizes if s]
    assert (len(sizes) - len(full), len(full)) == (22, 478)
    assert f"{sum(full) / len(full):,.1f}" == "15,913.1"
    assert f"{difference('abstention'):+.2f}" == "-3.33"
    assert "The 22 empty blocks count as 0." in LME_PROFILE
    assert "The mean over the 478 blocks that are not empty is 15,913.1 characters." in LME_PROFILE
    assert "The 30 abstention questions are a separate bucket: -3.33." in LME_PROFILE
    default_sizes = [r["formatted_chars"] for r in rows_of(DEFAULT_ON).values()]
    default_full = [s for s in default_sizes if s]
    assert (len(default_sizes) - len(default_full), len(default_full)) == (21, 479)
    assert f"{sum(default_full) / len(default_full):,.1f}" == "13,741.5"
    assert f"{difference('abstention', (DEFAULT_ON, DEFAULT_OFF)):+.2f}" == "+6.67"
    for text in (LME_DEFAULT, ROOT_DEFAULT):
        assert "The 21 empty blocks count as 0." in text
        assert "The mean over the 479 blocks that are not empty is 13,741.5 characters." in text
        assert "The 30 abstention questions are a separate bucket: +6.67." in text
    grid = grid_rows()
    assert len(grid) == 8 and grid[("grid-raw", "50")][6] == "0.31"
    assert "The pair at `k` 50 does not differ." in ROOT_FLAT
    assert (
        "The p value of 0.045 at `none` is one of eight pairs, with no correction for that."
        in ROOT_FLAT
    )


def test_the_off_switch_text_carries_its_hedge_and_the_form_that_the_cli_help_shows() -> None:
    for text in (LME_DEFAULT, ROOT_FLAT):
        assert (
            "does not check how Claude Code passes the shell environment to a stdio MCP server."
            in text
        )
        assert "Restart Claude Code after the change, so that the MCP server starts again." in text
        assert "`claude mcp add NAME -e MEMORY_LOCAL_SELECTION=off -- COMMAND`" in text
        assert "That form comes from the help of `claude mcp add`." in text


def test_the_benchmark_readme_names_the_committed_longmemeval_runs() -> None:
    flat = " ".join(BENCH_README.split())
    row = next(ln for ln in BENCH_README.splitlines() if ln.startswith("| **MemTrunk** |"))
    assert DEFAULT_NUMBERS in row and PROFILE_NUMBERS in row and "not measured here" not in row
    assert row.index("73.27%") < row.index("82.27%")
    arm = next(
        ln for ln in BENCH_README.splitlines() if ln.startswith("| LongMemEval_S, raw turns |")
    )
    assert DEFAULT_NUMBERS in arm and PROFILE_NUMBERS in arm
    assert "not measured yet" not in arm and "QA-RESULTS: longmemeval-s-raw" in arm
    assert "is not the product default" in arm
    consolidated = next(
        ln for ln in BENCH_README.splitlines() if ln.startswith("| LongMemEval_S, consolidated")
    )
    assert "not measured yet" in consolidated
    assert (
        "The LongMemEval_S raw arm has twelve committed `qa_bench` runs with the product render. The consolidated arm has two runs on a 70-question subset."
        in flat
    )
    assert "are not measured yet. See the section" not in flat
    assert (
        "79.8% (375/470 answerable)" in flat and "These figures are not reproducible here." in flat
    )


def test_a_shared_document_block_with_no_benchmark_attribute_is_an_error() -> None:
    text = "<!-- results:begin history table=pa-main-paired -->\nx\n<!-- results:end -->\n"
    with pytest.raises(render.BlockError, match="no benchmark attribute"):
        render.generated_text(text, LME_RESULTS, "README.md", "longmemeval")
    gold = "<!-- results:begin gold-notes -->\nx\n<!-- results:end -->\n"
    with pytest.raises(render.BlockError, match="no benchmark attribute"):
        render.generated_text(gold, LME_RESULTS, "README.md", "longmemeval")


SCORE_ORDER_FIGURES = ("73.3", "73.27", "73.80", "369, 365 and 365")
SCORE_ORDER_WORDS = ("score packer", "score order", "before memtrunk-memory 0.28.0")
LABEL_ROWS = ("| Shipped default,", "| `raw-product-gate-on", "| raw | `raw-product-gate-on")
BENCHMARKS_README = (support.REPOSITORY / "benchmarks" / "README.md").read_text(encoding="utf-8")


def unqualified_default_claims(document: str) -> list[str]:
    """Sentences that give a score-order figure and name a default without the packer order."""
    claims = []
    for block in document.split("\n\n"):
        if block.startswith(("<!--", "```")):
            continue
        lines = (
            [line for line in block.splitlines() if not line.startswith(LABEL_ROWS)]
            if block.startswith("|")
            else [block]
        )
        for sentence in re.split(r"(?<=[.!?])\s+", " ".join(" ".join(lines).split())):
            lowered = sentence.lower()
            if (
                any(figure in sentence for figure in SCORE_ORDER_FIGURES)
                and "default" in lowered
                and not any(word in lowered for word in SCORE_ORDER_WORDS)
            ):
                claims.append(sentence)
    return claims


def flat(text: str) -> str:
    return " ".join(text.split())


def test_the_old_default_figure_wording_is_flagged_and_the_new_wording_is_not() -> None:
    old = [
        "The shipped default (the gate on) scores 73.3 percent on LongMemEval-S (369, 365 and 365 of 500).",
        "The shipped default scores 73.3 percent on LongMemEval_S with the gate on.",
        "| LongMemEval_S, raw turns | 500 | 73.27% (mean of three runs: 369, 365 and 365 of 500) with the gate on, the shipped default, and 80.53% (404, 399 and 405 of 500) with the gate off. |",
        "On LongMemEval-S with the public gate, the shipped default scores 73.3 percent with the gate on.",
    ]
    for sentence in old:
        assert unqualified_default_claims(sentence), sentence
    new = [
        "With the gate on and the default settings, the score packer scores 73.3 percent on LongMemEval-S (369, 365 and 365 of 500).",
        "With the default settings and the score packer, the shipped default before memtrunk-memory 0.28.0, the gate on scored 73.80, 73.00 and 73.00 percent.",
    ]
    for sentence in new:
        assert unqualified_default_claims(sentence) == [], sentence


def test_the_runs_behind_the_73_figures_packed_in_score_order_with_a_60_second_deadline() -> None:
    for run in (*DEFAULT_ON_RUNS, *DEFAULT_OFF_RUNS, *PROFILE_ON_RUNS, *PROFILE_OFF_RUNS):
        manifest = json.loads((LME_RESULTS / run / "manifest.json").read_text(encoding="utf-8"))
        assert "packerMode" not in manifest["settings"], run
        assert manifest["versions"]["memtrunk-memory"].startswith("0.18."), run
        assert manifest["recall_deadline"]["effective_ms"] == 60000, run
        assert manifest["recall_deadline"]["shipped_ms"] == 6000, run
    for run in DEFAULT_ON_RUNS:
        manifest = json.loads((LME_RESULTS / run / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["settings"]["selection"]["mode"] == "on", run
        assert not {"selectionKeepFloor", "injectionMaxRowChars"} & manifest["settings"].keys(), run


def test_the_lme_raw_density_runs_use_the_chat_history_profile_so_none_has_the_default_settings() -> (
    None
):
    density = []
    for path in sorted(LME_RESULTS.iterdir()):
        manifest_path = path / "manifest.json"
        if not manifest_path.is_file() or "-raw-" not in path.name:
            continue
        settings = json.loads(manifest_path.read_text(encoding="utf-8"))["settings"]
        if settings.get("packerMode") != "density":
            continue
        density.append(path.name)
        assert settings["selectionKeepFloor"] == 30, path.name
        assert settings["injectionMaxRowChars"] == 500, path.name
        assert settings["injectionRowExcerpt"] is True, path.name
        assert settings["injectionRowCapExemptRows"] == 3, path.name
    assert len(density) == 3 and all("raw-product-gate-on-density" in name for name in density)


def test_no_text_gives_a_score_order_figure_as_the_current_default() -> None:
    documents = {
        "README.md": ROOT,
        **DOC_PAGES,
        "longmemeval": LME_README,
        "locomo": LOCOMO_README,
        "benchmarks": BENCH_README,
        "benchmarks folder": BENCHMARKS_README,
        "memory": MEMORY_README,
    }
    for name, document in documents.items():
        assert unqualified_default_claims(document) == [], name


def test_the_texts_say_that_density_is_the_default_and_that_the_comparison_shows_no_gain() -> None:
    start = ROOT.index("## Benchmarks")
    root = flat(ROOT[start : ROOT.index("\n## ", start + 1)])
    lme = flat(LME_TOP)
    benchdoc = flat(BENCHDOC)
    for text in (root, lme):
        assert "packed in score order" in text
        assert "became the default in 0.28.0" in text
        assert "found no proven gain for the density packer" in text
        assert "the majority-of-three test shows no difference at the 0.05 level" in text
        assert "p 0.5966 in raw mode, p 0.0708 in consolidated mode" in text
        assert "significantly lower" in text
        assert "No committed" in text and "density packer" in text
        assert "improves accuracy" not in text
    assert (
        "memtrunk-memory 0.18.0 and 0.18.1" in root and "memtrunk-memory 0.18.0 and 0.18.1" in lme
    )
    assert "The density packer became the default in memtrunk-memory 0.28.0." in benchdoc
    assert "found no proven gain for it" in benchdoc
    benchdoc_claim = "No committed raw run of LongMemEval_S measures the density packer with the default settings"
    assert benchdoc_claim in benchdoc
    assert "No committed raw run measures the density packer on LongMemEval_S with" in lme
    assert (
        "No committed run measures the density packer on LongMemEval_S in raw mode with the default settings."
        in flat(BENCHMARKS_README)
    )
    assert (
        "The label shipped default in this table and in the tables below names the default settings of memtrunk-memory 0.18.0 and 0.18.1."
        in benchdoc
    )
    assert (
        "The label shipped default in this table and in the sections below names the default settings of memtrunk-memory 0.18.0 and 0.18.1."
        in flat(LME_README)
    )
    for name, text in (
        ("comparison", flat(COMPARISONDOC)),
        ("gate", flat(GATEDOC)),
        ("memory", flat(MEMORY_README)),
        ("bench", flat(BENCH_README)),
    ):
        assert "score packer" in text or "score order" in text, name
    assert (
        flat(COMPARISONDOC).count(
            "packed in score order, before the density default of memtrunk-memory 0.28.0"
        )
        == 2
    )
    assert (
        flat(BENCH_README).count(
            "packed in score order, before the density default of memtrunk-memory 0.28.0"
        )
        == 2
    )
    assert "found no proven gain for it" in flat(GATEDOC)
    assert "found no proven gain for the density packer" in flat(MEMORY_README)
    assert "no proven gain" in flat(BENCHMARKS_README)
    assert "73.27 percent on LongMemEval_S, packed in score order" in flat(BENCHMARKS_README)


def test_the_changelog_corrects_the_old_entries_in_the_unreleased_section_only() -> None:
    unreleased, released = CHANGELOG.split("\n## [0.8.0]", 1)
    note = flat(unreleased)
    assert (
        "Correction to the entries of 0.8.0 that call the LongMemEval_S figure 73.27 percent"
        in note
    )
    assert "packed in score order, with memtrunk-memory 0.18.0 and 0.18.1" in note
    assert "no committed raw run of LongMemEval_S measures it with the default settings" in note
    assert "Correction to the entries of 0.8.0" not in released
    assert "The headline LongMemEval_S results are the shipped default." in released


def test_the_embedding_cache_note_gives_the_cosine_and_the_manifest_keys() -> None:
    assert (_qa_embedding_cache.KEY, _qa_reuse_run.KEY) == ("embedding_cache", "reuse")
    source = support.REPOSITORY / "memory" / "memtrunk_memory" / "clients" / "embedding_cache.py"
    assert "0.980 to 0.997" in source.read_text(encoding="utf-8")
    note = flat(BENCHMARKS_README)
    assert (
        "Compare two runs only when their manifests match on the embedding cache and on reuse."
        in note
    )
    assert "0.980 to 0.997" in note
    assert (
        "Check `embedding_cache.enabled` and `reuse` in the `manifest.json` of both runs." in note
    )
    assert "A reused case keeps the vectors of its source build." in note
    pointer = (
        "Compare two runs only when `embedding_cache.enabled` and `reuse` in their manifests match."
    )
    assert pointer in flat(LME_README) and pointer in flat(LOCOMO_README)
    assert "0.980 to 0.997" in flat(BENCH_README)
    paragraph = note[note.index("Compare two runs only when") : note.index("has the details.")]
    assert max(len(s.split()) for s in re.split(r"(?<=[.!?])\s+", paragraph)) <= 25
