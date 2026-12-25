"""The extra rounds of the two CPU time ratio helpers, tested with fake timings.

No test here reads a real clock, so the load of the host changes no result."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator

import pytest

from tests import _cpu_ratio as cpu_ratio
from tests import test_text_scrub_shapes as shapes

FIRST = 3
LINEAR = (1.0, 4.0)
QUADRATIC = (1.0, 16.0)
SLOW_LARGE = (1.0, 9.0)


def _rounds(*times: tuple[float, float]) -> tuple[Callable[[], tuple[float, float]], Iterator]:
    """One fake round for each call, and the rounds that no call took. A call too many fails."""
    left = iter(times)
    return left.__next__, left


def test_a_linear_result_on_the_first_pass_runs_no_extra_round() -> None:
    one_round, left = _rounds(*[LINEAR] * (FIRST + 1))
    assert cpu_ratio.settle(one_round, FIRST) == (1.0, 4.0, 4.0)
    assert len(list(left)) == 1


def test_a_slow_burst_in_the_first_rounds_passes_after_more_rounds() -> None:
    one_round, left = _rounds(*[SLOW_LARGE] * FIRST, LINEAR, LINEAR)
    assert cpu_ratio.settle(one_round, FIRST) == (1.0, 4.0, 4.0)
    assert len(list(left)) == 1


def test_each_time_is_the_fastest_of_all_rounds() -> None:
    one_round, _ = _rounds((2.5, 4.0), SLOW_LARGE, (2.0, 9.0))
    assert cpu_ratio.settle(one_round, FIRST) == (1.0, 4.0, 4.0)


def test_quadratic_timings_fail_after_the_last_round() -> None:
    one_round, left = _rounds(*[QUADRATIC] * cpu_ratio.MAX_ROUNDS)
    assert cpu_ratio.settle(one_round, FIRST) == (1.0, 16.0, 16.0)
    assert not list(left)


def test_a_late_slow_small_run_does_not_hide_quadratic_timings() -> None:
    late = (4.0, 16.0)
    one_round, _ = _rounds(*[QUADRATIC] * FIRST, *[late] * (cpu_ratio.MAX_ROUNDS - FIRST))
    assert cpu_ratio.settle(one_round, FIRST)[2] == 16.0


def test_a_ratio_of_exactly_the_limit_gets_more_rounds() -> None:
    one_round, left = _rounds(*[(1.0, cpu_ratio.MAX_RATIO)] * FIRST, LINEAR)
    assert cpu_ratio.settle(one_round, FIRST)[2] == 4.0
    assert not list(left)


def test_a_large_run_at_the_hang_ceiling_gets_no_extra_round() -> None:
    hung = (1.0, cpu_ratio.HANG_CEILING_SEC)
    one_round, left = _rounds(*[hung] * (FIRST + 1))
    assert cpu_ratio.settle(one_round, FIRST)[1] == cpu_ratio.HANG_CEILING_SEC
    assert len(list(left)) == 1


def test_a_small_time_under_the_floor_counts_as_the_floor() -> None:
    fast = (cpu_ratio.FLOOR_SEC / 10, cpu_ratio.FLOOR_SEC)
    one_round, left = _rounds(*[fast] * (FIRST + 1))
    assert cpu_ratio.settle(one_round, FIRST)[2] == 1.0
    assert len(list(left)) == 1


def _fake_grows(
    monkeypatch: pytest.MonkeyPatch, small: list[float], large: Iterable[float]
) -> None:
    monkeypatch.setattr(cpu_ratio, "_cpu_seconds", lambda call: call())
    cpu_ratio.assert_grows_linearly(iter(small).__next__, iter(large).__next__)


def _fake_scales(
    monkeypatch: pytest.MonkeyPatch, small: list[float], large: Iterable[float]
) -> None:
    """Each round takes ``SCALE_DOWN`` small runs and one large run."""
    monkeypatch.setattr(shapes, "_cpu_seconds", lambda scrub, text: scrub(text))
    monkeypatch.setattr(shapes, "calibrated_count", lambda build, scrub, count: count)
    runs = {2: iter(t for t in small for _ in range(shapes.SCALE_DOWN)), 8: iter(large)}
    shapes.assert_scales_linearly(lambda n: "a" * n, 8, lambda text: next(runs[len(text)]))


HELPERS = [
    pytest.param(_fake_grows, cpu_ratio.RUNS, id="assert_grows_linearly"),
    pytest.param(_fake_scales, shapes.TIMING_RUNS, id="assert_scales_linearly"),
]


@pytest.mark.parametrize(("helper", "first"), HELPERS)
def test_each_helper_runs_only_its_first_rounds_for_a_linear_scan(
    monkeypatch: pytest.MonkeyPatch, helper: Callable, first: int
) -> None:
    large = iter([4.0] * (first + 1))
    helper(monkeypatch, [1.0] * (first + 1), large)
    assert len(list(large)) == 1


@pytest.mark.parametrize(("helper", "first"), HELPERS)
def test_each_helper_passes_a_linear_scan_after_a_slow_burst(
    monkeypatch: pytest.MonkeyPatch, helper: Callable, first: int
) -> None:
    helper(monkeypatch, [1.0] * (first + 1), [9.0] * first + [4.0])


@pytest.mark.parametrize(("helper", "first"), HELPERS)
@pytest.mark.parametrize("large", [cpu_ratio.MAX_RATIO, 16.0], ids=["at-the-limit", "quadratic"])
def test_each_helper_fails_a_ratio_that_stays_too_high(
    monkeypatch: pytest.MonkeyPatch, helper: Callable, first: int, large: float
) -> None:
    rounds = cpu_ratio.MAX_ROUNDS
    with pytest.raises(AssertionError, match=f"ratio {large:.1f}"):
        helper(monkeypatch, [1.0] * rounds, [large] * rounds)
