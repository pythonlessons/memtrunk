"""The gate tables of the LongMemEval README and the section that quotes them.

The tests recompute every number from ``questions.jsonl`` with the standard library, so a table
cell and a number in a test come from different code. A small synthetic run checks the edges of
each renderer: a percentile, a bucket limit, a gate that kept exactly 5 rows and a question that
gained gold.
"""

from __future__ import annotations

import json
import math
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from memtrunk_memory.admin import mcp
from tests import locomo_benchmark_support as support

support.require_folder()
gate = support.load_script("gate_tables")
history = support.load_script("history_tables")
verify = support.load_script("verify_results")
profiles = support.load_script("bench_profile")

LME = profiles.LONGMEMEVAL
RESULTS = LME.folder / "results"
README = (LME.folder / "README.md").read_text(encoding="utf-8")
ON = "20261124-a986e17-raw"
OFF = "20261125-a986e17-raw-gate-off"
RET_ON = "20261124-a986e17-retrieval-gate-on"
RET_OFF = "20261124-a986e17-retrieval-gate-off"
START = README.index("### What the gate does on this benchmark")
SECTION = README[START : README.index("\n## Recall deadline\n")]
FLAT = " ".join(SECTION.split())
TABLES = (
    "gate-checks", "gate-size", "gate-reader", "gate-small", "gate-gold", "gate-paired",
    "gate-gained", "gate-lost", "gate-bucket", "gate-ingest",
)  # fmt: skip
CATEGORIES = LME.categories


def rows_of(run: str) -> dict[str, dict[str, Any]]:
    path = RESULTS / run / "questions.jsonl"
    return {
        row["id"]: row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())
    }


def cells(table: str) -> dict[str, list[str]]:
    """The rows of one generated table of the README, by their first cell."""
    pattern = rf"<!-- results:begin history benchmark=longmemeval table={table} -->\n(.*?)\n<!-- results:end -->"
    found = re.search(pattern, README, re.DOTALL)
    assert found, table
    lines = [line for line in found.group(1).splitlines() if line.startswith("|")][2:]
    parsed = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
    return {line[0]: line[1:] for line in parsed}


def rank(values: list[float], p: int) -> float:
    return sorted(values)[math.ceil(len(values) * p / 100) - 1]


def groups(rows: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    found = {"All questions": list(rows)}
    for category in CATEGORIES:
        if ids := [q for q, r in rows.items() if r["category"] == category]:
            found[category] = ids
    return found


def test_every_gate_table_is_a_current_block_of_the_readme() -> None:
    for table in TABLES:
        assert cells(table), table
        assert f"table={table} -->" in SECTION
    assert verify.main(["--benchmark", "longmemeval"]) == 0
    assert "placeholder" not in SECTION


def test_the_pool_kept_and_delivered_cells_match_a_count_from_the_rows() -> None:
    rows = rows_of(ON)
    shown = cells("gate-size")
    assert shown["All questions"][0] == "500"
    for name, ids in groups(rows).items():
        for column, field in enumerate(("pool", "kept", "delivered"), start=1):
            values = [rows[q][field] for q in ids]
            expected = (
                f"{sum(values) / len(values):.1f} / {rank(values, 50):,g} / {rank(values, 95):,g}"
            )
            assert shown[name][column] == expected, (name, field)
    assert shown["All questions"][1:] == ["151.3 / 150 / 155", "11.8 / 9 / 30", "10.6 / 9 / 23"]


def test_the_reader_cells_match_a_count_from_the_rows_and_the_prose_rounds_them() -> None:
    on, off = rows_of(ON), rows_of(OFF)
    shown = cells("gate-reader")
    for name, ids in groups(on).items():
        tokens_on = sum(on[q]["reader_tokens"][0] for q in ids)
        tokens_off = sum(off[q]["reader_tokens"][0] for q in ids)
        chars_off = sum(off[q]["reader_chars"] for q in ids) / len(ids)
        assert shown[name][3] == f"{chars_off:,.1f}", name
        assert shown[name][4] == f"{tokens_off / len(ids):,.1f}", name
        assert shown[name][5] == f"{tokens_off / tokens_on:.1f}", name
    mean_on = sum(r["reader_tokens"][0] for r in on.values()) / 500
    mean_off = sum(r["reader_tokens"][0] for r in off.values()) / 500
    assert round(mean_on, -2) == 4500 and round(mean_off, -3) == 50000
    assert "about 50,000 prompt tokens for each question" in FLAT
    assert "gate-on arm gives about 4,500" in FLAT


def test_the_check_table_counts_hold_in_every_question() -> None:
    on, off = rows_of(ON), rows_of(OFF)
    assert on.keys() == off.keys() and len(on) == 500
    assert all(off[q]["delivered"] == on[q]["pool"] for q in on)
    assert all(set(on[q]["delivered_ids"]) <= set(off[q]["delivered_ids"]) for q in on)
    assert all(off[q]["pool"] is None and off[q]["kept"] is None for q in off)
    shown = cells("gate-checks")
    assert len(shown) == 5 and all(v == ["500", "500"] for v in shown.values())
    assert "The pool ids are not committed" in FLAT


def test_the_small_gate_cells_match_a_count_from_the_rows() -> None:
    rows = rows_of(ON)
    shown = cells("gate-small")
    for name, ids in groups(rows).items():
        zero = sum(rows[q]["kept"] == 0 for q in ids)
        few = sum(rows[q]["kept"] < 5 for q in ids)
        cut = sum(rows[q]["kept"] > rows[q]["delivered"] for q in ids)
        n = len(ids)
        assert shown[name][1:] == [
            f"{zero} ({zero / n * 100:.1f}%)", f"{few} ({few / n * 100:.1f}%)", str(cut)
        ], name  # fmt: skip
    assert shown["All questions"][1:] == ["21 (4.2%)", "113 (22.6%)", "68"]


def test_the_gold_cells_match_the_row_counts_and_abstention_has_no_gold() -> None:
    on, off = rows_of(ON), rows_of(OFF)
    assert all(r["gold_total"] == 0 for r in on.values() if r["category"] == "abstention")
    shown = cells("gate-gold")
    assert "abstention" not in shown
    ids = [q for q in on if on[q]["gold_total"]]
    assert len(ids) == 470 and shown["All questions"][0] == "470"
    lost = [off[q]["gold_kept"] - on[q]["gold_kept"] for q in ids]
    assert min(lost) >= 0
    assert shown["All questions"][1:] == [
        str(sum(on[q]["gold_total"] for q in ids)), str(sum(off[q]["gold_kept"] for q in ids)),
        str(sum(on[q]["gold_kept"] for q in ids)), str(sum(x > 0 for x in lost)), str(sum(lost)), "0",
    ]  # fmt: skip
    assert shown["All questions"][1:] == ["890", "888", "786", "72", "102", "0"]
    for category in CATEGORIES[:-1]:
        part = [q for q in ids if on[q]["category"] == category]
        assert int(shown[category][5]) == sum(
            off[q]["gold_kept"] - on[q]["gold_kept"] for q in part
        )


def test_the_paired_and_profile_cells_match_a_count_from_the_rows() -> None:
    on, off = rows_of(ON), rows_of(OFF)
    gained = [q for q in on if off[q]["correct"] and not on[q]["correct"]]
    lost = [q for q in on if on[q]["correct"] and not off[q]["correct"]]
    assert (len(gained), len(lost)) == (87, 14)
    paired = cells("gate-paired")
    for name, ids in groups(on).items():
        g, lo = (sum(q in set(s) for q in ids) for s in (gained, lost))
        both = sum(bool(on[q]["correct"]) and bool(off[q]["correct"]) for q in ids)
        assert paired[name][1:3] == [str(g), str(lo)] and paired[name][3] == str(both), name
        assert paired[name][5] == f"{g - lo:+d}", name
    for table, chosen in (("gate-gained", gained), ("gate-lost", lost)):
        shown = cells(table)
        for name, ids in groups({q: on[q] for q in chosen}).items():
            flags = [
                (
                    on[q]["kept"] == 0, on[q]["kept"] < 5, on[q]["gold_kept"] < on[q]["gold_total"],
                    off[q]["gold_kept"] > on[q]["gold_kept"],
                )
                for q in ids
            ]  # fmt: skip
            expected = [str(sum(f[k] for f in flags)) for k in range(4)] + [
                str(sum(not any(f) for f in flags))
            ]
            assert shown[name][1:] == expected, (table, name)
    assert cells("gate-gained")["All questions"][1:] == ["15", "47", "53", "53", "26"]
    assert cells("gate-lost")["All questions"][1:] == ["0", "1", "0", "0", "13"]


def test_the_bucket_cells_match_a_count_from_the_rows() -> None:
    on, off = rows_of(ON), rows_of(OFF)
    shown = cells("gate-bucket")
    for name, low, high in (
        ("0", 0, 0),
        ("1 to 4", 1, 4),
        ("5 to 9", 5, 9),
        ("10 or more", 10, 999),
    ):
        ids = [q for q in on if low <= on[q]["kept"] <= high]
        right_on = sum(bool(on[q]["correct"]) for q in ids)
        right_off = sum(bool(off[q]["correct"]) for q in ids)
        assert shown[name][0] == str(len(ids)), name
        assert shown[name][1] == f"{right_on / len(ids) * 100:.2f}% ({right_on})", name
        assert shown[name][2] == f"{right_off / len(ids) * 100:.2f}% ({right_off})", name
    assert sum(int(shown[n][0]) for n in ("0", "1 to 4", "5 to 9", "10 or more")) == 500
    assert shown["0"][:3] == ["21", "14.29% (3)", "85.71% (18)"]


def test_the_ingest_seconds_for_one_case_come_from_the_wall_time_and_the_case_count() -> None:
    shown = cells("gate-ingest")
    for run, label in (
        (RET_ON, "Gate on (`retrieval-gate-on`)"),
        (RET_OFF, "Gate off (`retrieval-gate-off`)"),
        (ON, "Gate on (`raw`)"),
    ):
        metrics = json.loads((RESULTS / run / "metrics.json").read_text(encoding="utf-8"))
        seconds = metrics["store"]["ingestWallSeconds"]["value"]
        extra = RESULTS / run / "abstention.jsonl"
        cases = len(rows_of(run)) + (
            len(extra.read_text(encoding="utf-8").splitlines()) if extra.is_file() else 0
        )
        assert cases == 500
        assert shown[label] == ["500", f"{seconds:,.1f}", f"{seconds / 500:.1f}"], run
    assert "The longest case is\nnot recorded." in SECTION


def test_the_section_states_the_limits_and_makes_no_cause_claim() -> None:
    for needed in (
        "This section describes the diagnostic arms of the QA runs.",
        "In these arms the reader reads every delivered row.",
        "The gate is for the memories of coding sessions.",
        "LoCoMo and LongMemEval measure something else",
        "They do not show what it does in an install.",
        "`memory_remember` has no argument for a timestamp",
        "The gate here sees almost no differences in age between the rows of a case.",
        "So the gate here does not see what the gate of an install sees.",
        "They hold no pool row ids, no kept row ids, no selection reason of each row and no gold session ids.",
        "The gold session ids of the dataset are not committed.",
        "The product-render arms are in the section QA results with the product render.",
        "An install can have rows that differ in age by hours and days.",
        "The scores in the section Diagnostic arms belong to these arms.",
        "They do not show why the arms differ.",
    ):
        assert needed in FLAT, needed
    assert not [
        w for w in ("better", "worse", "should adopt", "improves", "hurts", "because") if w in FLAT
    ]
    assert not re.search(r"\b(trai" r"ned|trai" r"ning|fit" r"ted|dist" r"illed)\b", FLAT)
    assert "72.00" not in SECTION and "86.60" not in SECTION
    assert not any(("/" + name) in SECTION for name in ("Users", "tmp")) and SECTION.isascii()


def test_the_section_has_short_sentences_and_short_paragraphs() -> None:
    prose = [p for p in SECTION.split("\n\n") if not p.startswith(("<!--", "###"))]
    paragraphs = [" ".join(p.split()) for p in prose]
    sentences = [s for p in paragraphs for s in re.split(r"(?<=[.!?])\s+", p)]
    assert max(len(s.split()) for s in sentences) <= 25, max(
        sentences, key=lambda s: len(s.split())
    )
    assert max(len(re.split(r"(?<=[.!?])\s+", p)) for p in paragraphs) <= 7


def test_memory_remember_takes_no_timestamp() -> None:
    tool = next(t for t in mcp.tool_definitions() if t["name"] == "memory_remember")
    properties = set(tool["inputSchema"]["properties"])
    assert not {p for p in properties if re.search(r"time|date|created|\bts\b|age", p)}, properties


def synthetic(rows: dict[str, dict[str, Any]]) -> Any:
    """A context that holds one run named ``on`` and one named ``off``."""
    return SimpleNamespace(
        rows=lambda name: {"on": rows, "off": rows}[name],
        profile=SimpleNamespace(categories=("a", "b")),
        results=Path("."),
    )


def row(**fields: Any) -> dict[str, Any]:
    base = {
        "category": "a", "correct": True, "pool": 150, "kept": 5, "delivered": 5, "reader_chars": 100,
        "reader_tokens": [10, 1], "gold_total": 1, "gold_kept": 1, "delivered_ids": [1],
    }  # fmt: skip
    return base | fields


def test_the_percentile_is_the_nearest_rank_and_not_an_interpolation() -> None:
    assert gate.percentile([1, 2, 3, 4], 50) == 2
    assert gate.percentile(list(range(1, 21)), 95) == 19
    assert gate.percentile([7], 95) == 7
    assert gate.spread([1, 2, 3, 4]) == "2.5 / 2 / 4"


def test_a_gate_that_kept_exactly_five_rows_is_not_a_small_gate() -> None:
    rows = {
        "q1": row(kept=5),
        "q2": row(kept=4),
        "q3": row(kept=0, delivered=0),
        "q4": row(kept=9, delivered=7),
    }
    table = gate.small_table({"on": "on"}, synthetic(rows))
    first = next(line for line in table.splitlines() if line.startswith("| All questions"))
    assert [c.strip() for c in first.strip("|").split("|")][1:] == [
        "4",
        "1 (25.0%)",
        "2 (50.0%)",
        "1",
    ]


def test_the_kept_buckets_split_at_four_five_nine_and_ten() -> None:
    rows = {f"q{k}": row(kept=k) for k in (0, 1, 4, 5, 9, 10, 40)}
    table = gate.bucket_table({"on": "on", "off": "off"}, synthetic(rows))
    counts = {
        c[0].strip(): c[1].strip()
        for c in (line.strip("|").split("|") for line in table.splitlines()[2:])
    }
    assert counts == {"0": "1", "1 to 4": "2", "5 to 9": "2", "10 or more": "2"}


def test_an_outcome_is_gained_only_when_the_gate_off_run_alone_is_right() -> None:
    on = {"q": row(correct=False)}
    off = {"q": row(correct=True)}
    assert gate.outcome(on, off, "q") == "gained"
    assert gate.outcome(off, on, "q") == "lost"
    assert gate.outcome(on, on, "q") == "both wrong" and gate.outcome(off, off, "q") == "both right"


def test_more_gold_under_the_gate_is_counted_and_not_hidden_in_the_lost_count() -> None:
    on = {"q1": row(gold_kept=1), "q2": row(gold_kept=2, gold_total=2)}
    off = {"q1": row(gold_kept=0), "q2": row(gold_kept=1, gold_total=2)}
    ctx = SimpleNamespace(
        rows=lambda name: {"on": on, "off": off}[name],
        profile=SimpleNamespace(categories=("a",)),
        results=Path("."),
    )
    table = gate.gold_table({"on": "on", "off": "off"}, ctx)
    first = [c.strip() for c in table.splitlines()[2].strip("|").split("|")]
    assert first[2:] == ["3", "1", "3", "0", "0", "2"]


def test_the_gate_renderers_are_registered_with_the_history_tables() -> None:
    assert set(gate.RENDERERS) <= set(history.RENDERERS)
    assert history.RENDERERS["gate-size"] is gate.size_table
    assert {spec["kind"] for spec in map(history.load_spec(RESULTS).get, TABLES)} <= set(
        gate.RENDERERS
    )


def test_the_check_table_counts_a_question_where_a_gate_on_row_is_not_in_the_gate_off_rows() -> (
    None
):
    on = {
        "q1": row(delivered_ids=[1, 2], delivered=2, pool=3, kept=2),
        "q2": row(delivered_ids=[1, 9], delivered=2, pool=3, kept=2),
    }
    off = {
        "q1": row(delivered_ids=[1, 2, 3], delivered=3, pool=None, kept=None),
        "q2": row(delivered_ids=[1, 2, 3], delivered=4, pool=None, kept=None),
    }
    ctx = SimpleNamespace(rows=lambda name: {"on": on, "off": off}[name])
    table = gate.checks_table({"on": "on", "off": "off"}, ctx)
    held = [[c.strip() for c in line.strip("|").split("|")] for line in table.splitlines()[2:]]
    assert [count for _, count, _ in held] == ["1", "1", "2", "2", "2"]
    assert held[1][0].startswith("Every gate-on delivered row id")


def test_the_kept_above_delivered_questions_reached_the_block_budget_and_four_lost_gold() -> None:
    on, off = rows_of(ON), rows_of(OFF)
    cut = [q for q in on if on[q]["kept"] > on[q]["delivered"]]
    sizes = [on[q]["formatted_chars"] for q in cut]
    assert (len(cut), min(sizes), max(sizes)) == (68, 25421, 25440)
    lost = [q for q in on if off[q]["gold_kept"] > on[q]["gold_kept"]]
    assert (len(lost), len(set(lost) & set(cut))) == (72, 4)
    assert cells("gate-small")["All questions"][3] == "68"
    assert cells("gate-gold")["All questions"][4] == "72"
    for needed in (
        "In these questions the block of the recall tool reached its budget of 24,000 characters.",
        "The block has 25,421 to 25,440 characters (`formatted_chars`) in all 68 questions.",
        "The gate-off arm is not cut by it.",
        "The gold table below counts 72 questions that lost a gold session. 4 of them are in this group",
    ):
        assert needed in FLAT, needed
    assert "lost by the gate" not in SECTION and "lost between the arms" in SECTION


def test_a_profile_table_with_an_unknown_outcome_is_rejected_by_name() -> None:
    rows = {"q": row()}
    ctx = SimpleNamespace(rows=lambda name: rows, profile=SimpleNamespace(categories=("a",)))
    spec = {"id": "gate-x", "outcome": "gain", "on": "on", "off": "off"}
    with pytest.raises(ValueError, match="gate-x.*'gain'.*gained, lost, both right, both wrong"):
        gate.profile_table(spec, ctx)
    assert gate.profile_table(spec | {"outcome": "both right"}, ctx)


def test_the_case_count_ends_a_line_at_a_newline_only() -> None:
    with tempfile.TemporaryDirectory() as folder:
        extra = Path(folder) / "abstention.jsonl"
        extra.write_text(
            json.dumps({"id": "a\u2028b"}, ensure_ascii=False)
            + "\n"
            + json.dumps({"id": "c"})
            + "\n",
            encoding="utf-8",
        )
        assert gate.case_count(Path(folder), {"q": row()}) == 3
