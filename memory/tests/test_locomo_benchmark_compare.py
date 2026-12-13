"""The paired statistics of the LoCoMo benchmark folder against recorded values.

The fixture holds the correct flag of 400 question ids for four recorded cells. The expected
numbers come from the paired script that the method was first written in.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest
from tests import locomo_benchmark_support as support

support.require_folder()
stats = support.load_script("bench_stats")
compare = support.load_script("compare_runs")

PAIRS = support.load_pairs()


def rows_of(name: str) -> list[dict[str, object]]:
    return [
        {"id": question, "category": category, "correct": flag == "1"}
        for question, category, flag in zip(
            PAIRS["ids"], PAIRS["categories"], PAIRS["runs"][name], strict=True
        )
    ]


@pytest.mark.parametrize("pair", sorted(PAIRS["expected"]))
def test_paired_scopes_match_the_recorded_values(pair: str) -> None:
    first, second = pair.split("__")
    a = {row["id"]: row for row in rows_of(first)}
    b = {row["id"]: row for row in rows_of(second)}
    scopes = stats.paired_scopes(a, b)
    assert set(scopes) == set(PAIRS["expected"][pair])
    for scope, want in PAIRS["expected"][pair].items():
        got = scopes[scope]
        assert (got.questions, got.gained, got.lost) == (want["n"], want["gained"], want["lost"])
        assert f"{got.accuracy_a:.2f}" == f"{want['a']:.2f}"
        assert f"{got.accuracy_b:.2f}" == f"{want['b']:.2f}"
        assert f"{got.difference:+.2f}" == f"{want['d']:+.2f}"
        assert f"{got.low:+.2f}" == f"{want['lo']:+.2f}"
        assert f"{got.high:+.2f}" == f"{want['hi']:+.2f}"
        assert f"{got.p_value:.4f}" == f"{want['p']:.4f}"


def test_sign_test_known_values() -> None:
    assert stats.sign_test(0, 0) == 1.0
    assert stats.sign_test(10, 10) == 1.0
    assert stats.sign_test(9, 0) == pytest.approx(2 / 512)
    assert stats.sign_test(75, 28) < 0.0001


def test_wilson_matches_a_published_row() -> None:
    low, high = stats.wilson(1292, 1540)
    assert (round(low, 1), round(high, 1)) == (82.0, 85.6)


def test_wilson_of_nothing_is_zero() -> None:
    assert stats.wilson(0, 0) == (0.0, 0.0)


def test_split_follows_the_frozen_conversations() -> None:
    assert support.load_script("bench_profile").locomo_split("locomo-conv-26#3") == "dev"
    assert support.load_script("bench_profile").locomo_split("locomo-conv-50#0") == "held-out"
    assert support.load_script("bench_profile").locomo_split("locomo-smoke-1#0") == "other"


def test_bootstrap_is_deterministic() -> None:
    differences = [1, 0, -1, 0, 1, 1, 0, 0, -1, 0] * 20
    assert stats.bootstrap_interval(differences) == stats.bootstrap_interval(differences)
    low, high = stats.bootstrap_interval(differences)
    assert low < sum(differences) / len(differences) * 100 < high
    assert not math.isnan(low)


def plain_interval(differences: list[int], seed: int, resamples: int) -> tuple[float, float]:
    rng = random.Random(seed)
    size = len(differences)
    means = sorted(
        sum(differences[rng.randrange(size)] for _ in range(size)) / size * 100
        for _ in range(resamples)
    )
    return means[round(resamples * 0.025)], means[round(resamples * 0.975) - 1]


@pytest.mark.parametrize("size", [1, 7, 200, 1540])
def test_the_bootstrap_interval_equals_the_plain_resampling_loop(size: int) -> None:
    differences = [(1, 0, -1, 0, 1, 1, 0)[i % 7] for i in range(size)]
    for seed, resamples in ((7, 50), (11, 30)):
        assert stats.bootstrap_interval(
            differences, seed=seed, resamples=resamples
        ) == plain_interval(differences, seed, resamples)


def test_cli_prints_the_table_and_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a = support.write_questions(tmp_path / "a", rows_of("d2"))
    b = support.write_questions(tmp_path / "b", rows_of("d2v3"))
    assert compare.main([str(a), str(b)]) == 0
    table = capsys.readouterr().out
    assert "all" in table and "held-out" in table and "gained" in table
    assert compare.main([str(a), str(b), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["all"]["gained"] == PAIRS["expected"]["d2__d2v3"]["all"]["gained"]


def test_ids_file_adds_the_variants(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a = support.write_questions(tmp_path / "a", rows_of("d2"))
    b = support.write_questions(tmp_path / "b", rows_of("d2v3"))
    ids = tmp_path / "ids.txt"
    ids.write_text("\n".join(PAIRS["ids"][:40]) + "\n", encoding="utf-8")
    assert compare.main([str(a), str(b), "--ids-file", str(ids), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["listed only"]["questions"] == 40
    assert data["all without listed"]["questions"] == 360


def test_cli_fails_on_a_missing_result(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert compare.main([str(tmp_path / "x"), str(tmp_path / "y")]) == 1
    assert "error" in capsys.readouterr().err
