"""The log-bucket histograms of the ingest timers and their use in the metrics bundle.

The runner writes the histograms. The bundle pools the histograms of all cases and reports
approximate percentiles with a bucket resolution of 5 percent. The mean and the max stay exact.
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from memtrunk_benchmarks import _common
from tests import locomo_benchmark_support as support

support.require_folder()
su = support.load_script("stats_util")
build = support.load_script("metrics_build")
schema = support.load_script("metrics_schema")

PERCENTS = {"p50": 50, "p90": 90, "p95": 95, "p99": 99}


def histogram_of(samples: list[float]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in samples:
        key = str(su.bucket_index(value))
        counts[key] = counts.get(key, 0) + 1
    return counts


def lognormal(count: int, seed: int, sigma: float = 1.0) -> list[float]:
    rng = random.Random(seed)
    return [math.exp(rng.gauss(0.0, sigma)) for _ in range(count)]


def test_the_bucket_math_follows_the_documented_formula() -> None:
    assert su.bucket_index(0.01) == 0 and su.bucket_index(0.0) == 0 and su.bucket_index(-5.0) == 0
    assert su.bucket_index(0.0105) == 1 and su.bucket_index(0.01049) == 0
    assert su.bucket_index(100_000.0) == 330 and su.bucket_index(10**9) == 330
    assert su.bucket_index(1.0) == int(math.log(100) / math.log(1.05))
    values = [0.01 * 1.3**n for n in range(60)]
    assert [su.bucket_index(v) for v in values] == sorted(su.bucket_index(v) for v in values)
    assert su.bucket_value(1) / su.bucket_value(0) == pytest.approx(1.05)


def test_a_bucket_value_is_within_half_a_ratio_of_every_member() -> None:
    for value in lognormal(5000, 1, sigma=3.0):
        clipped = min(max(value, 0.01), 100_000.0)
        middle = su.bucket_value(su.bucket_index(value))
        assert 1 / 1.05**0.5 - 1e-9 <= middle / clipped <= 1.05**0.5 + 1e-9


def test_the_runner_and_the_bundle_use_the_same_bucket() -> None:
    rng = random.Random(3)
    probes = [0.0, 0.01, 0.0100001, 1.0, 1000.0, 99_999.0, 100_000.0, 1e7]
    probes += [math.exp(rng.uniform(-9, 14)) for _ in range(2000)]
    assert all(_common.histogram_bucket(v) == su.bucket_index(v) for v in probes)
    assert (_common.HISTOGRAM_RATIO, _common.HISTOGRAM_FLOOR_MS) == (
        su.HISTOGRAM_RATIO,
        su.HISTOGRAM_FLOOR_MS,
    )


def test_the_ingest_timer_keeps_the_report_and_adds_the_histogram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter([0.002, 0.040, 0.0008])
    monkeypatch.setattr(_common.time, "perf_counter", lambda: next(clock))
    timer = _common.IngestTimer()
    timer.record("capture", 0.0)  # 2 ms
    timer.record("remember", 0.0)  # 40 ms
    timer.record("capture", 0.0, turns=4)  # 0.8 ms in all: 0.2 ms for each of 4 turns
    report = timer.report()
    assert report["capture"]["count"] == 5 and report["remember"]["count"] == 1
    assert report["remember"]["max"] == pytest.approx(40.0, abs=0.01)
    histograms = timer.histograms()
    assert (histograms["ratio"], histograms["floorMs"]) == (1.05, 0.01)
    capture = histograms["steps"]["capture"]
    assert sum(capture.values()) == 5 and all(isinstance(k, str) for k in capture)
    assert capture[str(su.bucket_index(0.2))] == 4
    assert histograms["steps"]["consolidate"] == {}
    assert json.loads(json.dumps(histograms)) == histograms


def test_histograms_of_several_cases_add_up() -> None:
    first, second = lognormal(300, 4), lognormal(500, 5)
    pooled = su.pool_histograms([histogram_of(first), histogram_of(second)])
    assert sum(pooled.values()) == 800
    assert pooled == su.pool_histograms([histogram_of(first + second)])


def merged(samples_by_case: list[list[float]]) -> dict[str, Any]:
    cases = [su.stat(samples, "x") for samples in samples_by_case]
    histograms = [histogram_of(samples) for samples in samples_by_case]
    return su.merge_case_stats(cases, "no data", histograms, ratio=1.05, floor_ms=0.01)


@pytest.mark.parametrize(("seed", "sigma"), [(1, 0.5), (2, 1.0), (3, 2.0)])
def test_pooled_percentiles_stay_within_five_percent_of_the_exact_ones(
    seed: int, sigma: float
) -> None:
    parts = [
        lognormal(count, seed * 10 + index, sigma)
        for index, count in enumerate((4000, 2500, 7000, 900))
    ]
    everything = sorted(v for part in parts for v in part)
    result = merged(parts)
    for name, percent in PERCENTS.items():
        exact = su.percentile(everything, percent)
        assert result[name] == pytest.approx(exact, rel=0.05), name
    assert result["count"] == len(everything)
    assert result["mean"] == pytest.approx(sum(everything) / len(everything), rel=1e-4)
    assert result["max"] == pytest.approx(everything[-1], abs=1e-3) and result["nullReason"] is None
    assert result["p50"] <= result["p90"] <= result["p95"] <= result["p99"] <= result["max"]


def test_one_case_keeps_its_exact_quantiles() -> None:
    samples = lognormal(1000, 8)
    only = su.stat(samples, "x")
    result = su.merge_case_stats([only], "r", [histogram_of(samples)], ratio=1.05, floor_ms=0.01)
    assert result["p50"] == only["p50"] and result["p99"] == only["p99"]


def test_rows_without_a_histogram_keep_null_percentiles_with_a_reason() -> None:
    parts = [lognormal(200, 1), lognormal(300, 2)]
    cases = [su.stat(p, "x") for p in parts]
    none = su.merge_case_stats(cases, "r")
    assert none["p50"] is None and none["count"] == 500 and none["max"] is not None
    assert "no histogram" in none["nullReason"]
    partial = su.merge_case_stats(
        cases, "r", [histogram_of(parts[0]), None], ratio=1.05, floor_ms=0.01
    )
    assert partial["p95"] is None and "no histogram" in partial["nullReason"]


def test_the_histogram_stays_small_for_any_corpus() -> None:
    realistic = histogram_of(lognormal(200_000, 6, sigma=1.0))
    assert len(realistic) < 200
    rng = random.Random(9)
    widest = histogram_of([math.exp(rng.uniform(-12, 20)) for _ in range(100_000)])
    assert len(widest) == 331 and max(map(int, widest)) == 330
    assert len(json.dumps(widest)) < 6000


def ingest_rows_with_histograms(
    run_dir: Path, *, drop: bool = False, cases: int = 2
) -> list[list[float]]:
    parts = [lognormal(40, 20 + i) for i in range(2)]
    path = run_dir / "ingest.jsonl"
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()][:cases]
    for row, samples in zip(rows, parts, strict=False):
        stat = su.stat(samples, "x")
        row["timings"] = {
            "capture": stat,
            "remember": stat,
            "consolidate": su.stat([1.0, 2.0], "x"),
        }
        if not drop:
            hist = histogram_of(samples)
            row["timingHistograms"] = {
                "ratio": 1.05, "floorMs": 0.01,
                "steps": {"capture": hist, "remember": hist, "consolidate": histogram_of([1.0, 2.0])},
            }  # fmt: skip
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return parts


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    dataset = support.mini_dataset(tmp_path / "locomo10.json")
    return support.instrument_run(support.synthetic_run(tmp_path / "run", dataset))


def build_of(directory: Path) -> dict[str, Any]:
    rows = [
        {"id": json.loads(line)["id"], "category": "multi-hop", "split": support.load_script("bench_profile").locomo_split(json.loads(line)["id"]), "correct": json.loads(line)["correct"]}
        for line in (directory / "judge.jsonl").read_text("utf-8").splitlines()
    ]  # fmt: skip
    return build.build_metrics(
        directory, rows, run_id="20261123-abc1234-d2v3-llm", benchmark="locomo", mode="llm",
        preset="d2v3-llm", env={}, prices={}, abstention_reason="x",
    )  # fmt: skip


def test_the_bundle_pools_the_histograms_of_all_cases(run_dir: Path) -> None:
    parts = ingest_rows_with_histograms(run_dir)
    metrics = build_of(run_dir)
    capture = metrics["latencyMs"]["ingestPerTurn"]["capture"]
    everything = sorted(v for part in parts for v in part)
    assert capture["count"] == 80 and capture["nullReason"] is None
    assert capture["p95"] == pytest.approx(su.percentile(everything, 95), rel=0.05)
    assert capture["max"] == pytest.approx(everything[-1], abs=1e-3)
    assert metrics["latencyMs"]["ingestConsolidatePerSession"]["count"] == 4
    assert (
        "approximate" in metrics["latencyMs"]["basis"]
        and "5 percent" in metrics["latencyMs"]["basis"]
    )
    assert schema.metrics_problems(metrics) == []


def test_the_bundle_keeps_null_percentiles_for_a_run_without_histograms(run_dir: Path) -> None:
    ingest_rows_with_histograms(run_dir, drop=True)
    capture = build_of(run_dir)["latencyMs"]["ingestPerTurn"]["capture"]
    assert capture["p50"] is None and "no histogram" in capture["nullReason"]
    assert capture["count"] == 80 and capture["max"] is not None


def test_the_bundle_gives_exact_quantiles_for_a_one_case_run(run_dir: Path) -> None:
    parts = ingest_rows_with_histograms(run_dir, cases=1)
    capture = build_of(run_dir)["latencyMs"]["ingestPerTurn"]["capture"]
    assert capture["p50"] == su.stat(parts[0], "x")["p50"] and capture["nullReason"] is None


@pytest.mark.timeout(90)
def test_a_smoke_ingest_row_holds_the_histogram_and_the_summary_does_not(tmp_path: Path) -> None:
    out = tmp_path / "smoke"
    done = subprocess.run(
        [sys.executable, "-m", "memtrunk_benchmarks.qa_bench", "--benchmark", "locomo", "--smoke", "--speakers", "name", "--out", str(out)],
        capture_output=True, text=True, timeout=80, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    rows = [json.loads(line) for line in (out / "ingest.jsonl").read_text("utf-8").splitlines()]
    for row in rows:
        steps = row["timingHistograms"]["steps"]
        assert sum(steps["capture"].values()) == row["timings"]["capture"]["count"]
        assert sum(steps["remember"].values()) == row["timings"]["remember"]["count"]
        assert len(steps["capture"]) <= 331
    assert "timingHistograms" not in (out / "summary.json").read_text("utf-8")
    assert "timingHistograms" not in (out / "recall.jsonl").read_text("utf-8")


def test_an_approximate_percentile_never_rounds_above_the_exact_max() -> None:
    top = 1.2351
    first = su.stat([top] * 40, "x") | {"max": top, "mean": top}
    second = su.stat([0.9, 1.0] * 20, "x") | {"max": 1.0}
    hist = {str(su.bucket_index(top)): 40}
    result = su.merge_case_stats(
        [first, second], "r", [hist, histogram_of([0.9, 1.0] * 20)], ratio=1.05, floor_ms=0.01
    )
    assert result["max"] == top
    assert all(result[name] <= top for name in PERCENTS)
    assert result["p50"] <= result["p90"] <= result["p95"] <= result["p99"] <= result["max"]


def test_an_approximate_stat_is_flagged_and_rounded_to_three_figures() -> None:
    parts = [lognormal(300, 31), lognormal(400, 32)]
    result = merged(parts)
    assert result["approximate"] is True and result["nullReason"] is None
    for name in PERCENTS:
        assert float(f"{result[name]:.3g}") == result[name]
    assert merged([parts[0]])["approximate"] is False
    assert (
        su.stat([1.0, 2.0], "x")["approximate"] is False
        and su.null_stat("x")["approximate"] is False
    )
    no_histogram = su.merge_case_stats([su.stat(p, "x") for p in parts], "r")
    assert no_histogram["approximate"] is False and no_histogram["p50"] is None


def test_the_schema_and_the_tables_know_the_flag(run_dir: Path) -> None:
    tables = support.load_script("tables")
    ingest_rows_with_histograms(run_dir)
    metrics = build_of(run_dir)
    capture = metrics["latencyMs"]["ingestPerTurn"]["capture"]
    assert capture["approximate"] is True and schema.metrics_problems(metrics) == []
    assert "(approximate: bucket resolution 5 percent)" in tables.leaf_text(capture)
    broken = json.loads(json.dumps(metrics))
    del broken["latencyMs"]["reader"]["approximate"]
    assert schema.metrics_problems(broken)
    broken = json.loads(json.dumps(metrics))
    broken["latencyMs"]["ingestPerTurn"]["capture"]["p50"] = None
    assert schema.semantic_problems(broken)


def test_the_two_bucket_functions_are_pinned_and_refuse_nan() -> None:
    nan = float("nan")
    with pytest.raises(ValueError, match="not NaN"):
        su.bucket_index(nan)
    with pytest.raises(ValueError, match="not NaN"):
        _common.histogram_bucket(nan)
    assert su.bucket_index(float("inf")) == _common.histogram_bucket(float("inf")) == 330
    assert su.bucket_index(float("-inf")) == _common.histogram_bucket(float("-inf")) == 0


def test_a_time_below_the_floor_reads_at_most_the_exact_max() -> None:
    samples = [0.001, 0.002, 0.003]
    merged_stats = su.merge_case_stats(
        [su.stat(samples, "x"), su.stat(samples, "x")],
        "r",
        [histogram_of(samples)] * 2,
        ratio=1.05,
        floor_ms=0.01,
    )
    assert merged_stats["p99"] == merged_stats["max"] == 0.003
    assert su.bucket_value(0) == pytest.approx(0.0102, abs=1e-4)
