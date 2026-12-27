"""The rule of the CPU time check, tested with fixed times.

No result here depends on a clock, so the load of the host changes no result."""

from __future__ import annotations

import gc
import math
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from tests import _cpu_ratio as cpu_ratio
from tests import test_text_scrub_shapes as shapes

LINEAR = (4.0, 4.0)
QUADRATIC = (4.0, 16.0)
TOO_SHORT = cpu_ratio.FLOOR_SEC / 10
MODEL_RUN = 0.03
CAP = 1_000_000
LOWEST = cpu_ratio.FAST_MIN_SIZE
# Taken at import, before the fixture below puts the fixed times in its place.
CPU_SECONDS = cpu_ratio._cpu_seconds


@pytest.fixture(autouse=True)
def _each_call_returns_its_own_cpu_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cpu_ratio, "_cpu_seconds", lambda call: call())


class _Script:
    """Fixed times for each round: the sum of the small runs and the large run.

    The input is its own size, so the work knows which run it is. *probes* are the times of the
    runs that look for the size. A run more than the script holds fails."""

    def __init__(self, *rounds: tuple[float, float], probes: tuple[float, ...] = (1.0, 1.0)):
        small = [total / cpu_ratio.SCALE for total, _ in rounds for _ in range(cpu_ratio.SCALE)]
        self.left = {1: iter([*probes, *small]), 4: iter([large for _, large in rounds])}
        self.sizes: list[int] = []

    def work(self, size: int) -> float:
        self.sizes.append(size)
        return next(self.left[size])

    def measure(self, **options: bool) -> cpu_ratio.Growth:
        return cpu_ratio.measure(lambda size: size, 1, self.work, **options)


def _cost_per_size(seconds: float, power: int = 1) -> tuple[Callable[[int], float], list[int]]:
    """Work that costs *seconds* times its size to the *power*, and the sizes of all its runs."""
    sizes: list[int] = []

    def work(size: int) -> float:
        sizes.append(size)
        return seconds * size**power

    return work, sizes


@pytest.mark.parametrize(
    ("times", "ratio", "linear"),
    [
        pytest.param(LINEAR, 1.0, True, id="linear"),
        pytest.param(QUADRATIC, 4.0, False, id="quadratic"),
        pytest.param((4.0, 7.96), 1.99, True, id="under-the-limit"),
        pytest.param((4.0, 8.0), 2.0, False, id="at-the-limit"),
    ],
)
def test_the_ratio_is_the_large_run_over_the_sum_of_the_small_runs(
    times: tuple[float, float], ratio: float, linear: bool
) -> None:
    growth = _Script(*[times] * cpu_ratio.ROUNDS).measure()
    assert (growth.small, growth.large, growth.ratio, growth.linear) == (*times, ratio, linear)


@pytest.mark.parametrize("times", [LINEAR, QUADRATIC], ids=["passes", "fails"])
def test_a_check_runs_a_fixed_number_of_rounds_with_the_large_run_in_the_middle(
    times: tuple[float, float],
) -> None:
    script = _Script(*[times] * (cpu_ratio.ROUNDS + 1))
    script.measure()
    assert script.sizes == [1, 1] + [1, 1, 4, 1, 1] * cpu_ratio.ROUNDS


@pytest.mark.parametrize(("slow", "linear"), [(1, True), (2, True), (3, False)])
def test_the_median_round_decides_for_linear_work(slow: int, linear: bool) -> None:
    rounds = [(4.0, 12.0)] * slow + [LINEAR] * (cpu_ratio.ROUNDS - slow)
    assert _Script(*rounds).measure().linear is linear


@pytest.mark.parametrize(("fast", "linear"), [(1, False), (2, False), (3, True)])
def test_the_median_round_decides_for_quadratic_work(fast: int, linear: bool) -> None:
    rounds = [(4.0, 6.0)] * fast + [QUADRATIC] * (cpu_ratio.ROUNDS - fast)
    assert _Script(*rounds).measure().linear is linear


@pytest.mark.parametrize("small", [4.0, 200.0], ids=["slow", "slow-on-both-sides"])
@pytest.mark.parametrize("before", [0, 2], ids=["first-round", "third-round"])
def test_a_large_run_at_the_hang_ceiling_fails_and_ends_the_rounds(
    small: float, before: int
) -> None:
    hung = (small, cpu_ratio.HANG_CEILING_SEC)
    script = _Script(*[LINEAR] * before, *[hung] * (cpu_ratio.ROUNDS - before))
    growth = script.measure()
    assert (growth.large, growth.linear) == (cpu_ratio.HANG_CEILING_SEC, False)
    assert script.sizes == [1, 1] + [1, 1, 4, 1, 1] * (before + 1)


def test_a_short_input_gets_longer_until_a_small_run_takes_the_floor() -> None:
    work, sizes = _cost_per_size(cpu_ratio.FLOOR_SEC * 0.3)
    growth = cpu_ratio.measure(lambda size: size, 1, work)
    assert (growth.size, growth.ratio) == (4, 1.0)
    assert sizes[:6] == [1, 1, 2, 2, 4, 4]
    assert set(sizes[6:]) == {4, 16}


def test_a_slow_first_call_does_not_end_the_search_for_the_size() -> None:
    script = _Script(probes=(1.0, TOO_SHORT))
    script.left[2] = iter([1.0, 1.0] + [1.0] * cpu_ratio.SCALE * cpu_ratio.ROUNDS)
    script.left[8] = iter([4.0] * cpu_ratio.ROUNDS)
    assert script.measure().size == 2


def test_work_that_stays_too_short_to_time_fails_with_its_largest_size() -> None:
    work, sizes = _cost_per_size(TOO_SHORT, power=0)
    largest = 1 << cpu_ratio.MAX_DOUBLINGS
    with pytest.raises(AssertionError, match=f"cannot get long enough: .* at size {largest},"):
        cpu_ratio.measure(lambda size: size, 1, work)
    assert max(sizes) == largest


def test_fast_is_linear_ends_the_check_after_one_short_large_run() -> None:
    work, sizes = _cost_per_size(TOO_SHORT, power=0)
    assert cpu_ratio.measure(lambda size: size, LOWEST, work, fast_is_linear=True).linear
    assert sizes == [LOWEST * cpu_ratio.SCALE]


def test_fast_is_linear_does_not_trust_one_slow_first_run() -> None:
    times = iter([1.0, TOO_SHORT])
    growth = cpu_ratio.measure(
        lambda size: size, LOWEST, lambda _: next(times), fast_is_linear=True
    )
    assert (growth.large, growth.linear) == (TOO_SHORT, True)


def test_fast_is_linear_still_measures_a_large_run_over_the_floor() -> None:
    work, _ = _cost_per_size(cpu_ratio.FLOOR_SEC / 8 / LOWEST**2, power=2)
    growth = cpu_ratio.measure(lambda size: size, LOWEST, work, fast_is_linear=True)
    assert (growth.size, growth.ratio) == (4 * LOWEST, 4.0)


def test_fast_is_linear_does_not_count_under_the_lowest_size() -> None:
    work, _ = _cost_per_size(cpu_ratio.FLOOR_SEC / 8 / LOWEST)
    growth = cpu_ratio.measure(lambda size: size, LOWEST - 1, work, fast_is_linear=True)
    assert (growth.size, growth.ratio) == (16 * (LOWEST - 1), 1.0)


def test_a_small_run_under_2_ms_is_too_short() -> None:
    work, _ = _cost_per_size(0.0003)
    assert cpu_ratio.measure(lambda size: size, 1, work).size == 8


@pytest.mark.parametrize(("power", "large"), [(1, 4.0), (2, 16.0)], ids=["linear", "quadratic"])
def test_a_str_input_stops_at_the_upper_size_and_a_run_gets_more_calls(
    power: int, large: float
) -> None:
    work, sizes = _cost_per_size(0.25, power=power)
    growth = cpu_ratio.measure(
        lambda size: "a" * size, CAP // 4, lambda text: work(len(text) / CAP), wanted=1.0
    )
    assert growth == cpu_ratio.Growth(CAP, 4.0, large, large / 4.0, calls=4)
    assert max(sizes) == cpu_ratio.SCALE
    assert sizes.count(cpu_ratio.SCALE) == 4 * cpu_ratio.ROUNDS
    assert "at size 4000000 with 4 calls in each run, ratio" in str(growth)


def test_a_str_input_too_short_to_time_at_the_upper_size_fails() -> None:
    work, sizes = _cost_per_size(1.0 / cpu_ratio.MAX_CALLS / 2, power=0)
    with pytest.raises(AssertionError, match=f"cannot get long enough: .* at size {CAP},"):
        cpu_ratio.measure(
            lambda size: "a" * size, CAP // 2, lambda text: work(len(text)), wanted=1.0
        )
    assert max(sizes) == CAP


def test_a_call_at_the_hang_ceiling_ends_a_run_of_many_calls() -> None:
    times = {CAP: 0.25, CAP * cpu_ratio.SCALE: cpu_ratio.HANG_CEILING_SEC}
    sizes: list[int] = []

    def work(text: str) -> float:
        sizes.append(len(text))
        return times[len(text)]

    growth = cpu_ratio.measure(lambda size: "a" * size, CAP, work, wanted=1.0)
    assert (growth.large, growth.linear) == (cpu_ratio.HANG_CEILING_SEC, False)
    assert sizes.count(CAP * cpu_ratio.SCALE) == 1


def test_the_clock_is_the_cpu_time_of_the_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    times = iter([1.0, 3.5])
    monkeypatch.setattr(cpu_ratio, "time", SimpleNamespace(thread_time=lambda: next(times)))
    assert CPU_SECONDS(lambda: None) == 2.5


def test_the_failure_message_holds_the_times_and_the_ratio() -> None:
    work, _ = _cost_per_size(1.0, power=2)
    message = r"name: 4\.0000s for 4 runs at size 1, 16\.0000s for one run at size 4, ratio 4\.00"
    with pytest.raises(AssertionError, match=message):
        cpu_ratio.assert_grows_linearly(lambda size: size, 1, work, "name:")


def test_the_scrub_helper_takes_the_large_size() -> None:
    work, sizes = _cost_per_size(1.0)
    shapes.assert_scales_linearly(lambda size: "a" * size, 8, lambda text: work(len(text)))
    assert set(sizes) == {2, 8}


def test_the_scrub_helper_grows_its_input_until_a_small_run_takes_30_ms() -> None:
    work, sizes = _cost_per_size(0.001)
    shapes.assert_scales_linearly(lambda size: "a" * size, 8, lambda text: work(len(text)))
    assert sorted(set(sizes)) == [2, 4, 8, 16, 32, 128]


def test_the_scrub_helper_fails_for_quadratic_work() -> None:
    work, _ = _cost_per_size(1.0, power=2)
    with pytest.raises(AssertionError, match=r"ratio 4\.00"):
        shapes.assert_scales_linearly(lambda size: "a" * size, 8, lambda text: work(len(text)))


@dataclass
class _Host:
    """A model of a host that changes its speed. It is not a record of a real host.

    The host is slow. In a fast moment it is *gain* times faster. A moment starts at *start*, lasts
    *length* and comes again after each *period*. Times are CPU seconds, and *work* is the CPU
    time on the fast host."""

    gain: float
    start: float
    length: float
    period: float = math.inf
    now: float = 0.0

    def seconds(self, work: float) -> float:
        began = self.now
        while work > 1e-12:
            fast, until = self._state()
            pace = 1.0 if fast else self.gain
            step = max(min(work * pace, until - self.now), 1e-9)
            self.now += step
            work -= step / pace
        return self.now - began

    def _state(self) -> tuple[bool, float]:
        """Whether the host is fast now, and when that changes."""
        if (since := self.now - self.start + 1e-9) < 0:
            return False, self.start
        phase = since if math.isinf(self.period) else since % self.period
        if phase < self.length:
            return True, self.now + self.length - phase
        return False, self.now + self.period - phase


def _on_host(monkeypatch: pytest.MonkeyPatch, host: _Host, small: float, power: int) -> bool:
    """The verdict of the rule on *host* for work that takes *small* at the small size."""
    monkeypatch.setattr(cpu_ratio, "_cpu_seconds", lambda call: host.seconds(call()))
    cost = {1: small, 4: small * cpu_ratio.SCALE**power}
    return cpu_ratio.measure(lambda size: size, 1, cost.__getitem__).linear


def _rule_before(host: _Host, small: float) -> tuple[float, float, float]:
    """The earlier rule: the fastest of the small runs against the fastest of the large runs, up
    to 12 rounds, with a limit of 8. A round held 4 small runs and then 1 large run."""
    fastest_small = fastest_large = ratio = math.inf
    for done in range(1, 13):
        fastest_small = min(fastest_small, *(host.seconds(small) for _ in range(4)))
        fastest_large = min(fastest_large, host.seconds(small * 4))
        ratio = fastest_large / max(fastest_small, 0.002)
        if done >= 4 and ratio < 8:
            break
    return fastest_small, fastest_large, ratio


# The fastest small and large CPU seconds of linear cases that the earlier rule failed: one pair
# from a single failure of one case, and 34 pairs from one CI job. An instruction count of the
# cases of that job gave a ratio of 4.0, so the speed of the host made the ratio.
MEASURED = [
    (0.0376, 0.3588),
    (0.0289, 0.2718), (0.0451, 0.3819), (0.0358, 0.3174), (0.0430, 0.3669), (0.0289, 0.2328),
    (0.0586, 0.4845), (0.0531, 0.4318), (0.0346, 0.3009), (0.0349, 0.3273), (0.0408, 0.3648),
    (0.0335, 0.2758), (0.0348, 0.2863), (0.0417, 0.3599), (0.0337, 0.2788), (0.0185, 0.1536),
    (0.0302, 0.3022), (0.0329, 0.2950), (0.0351, 0.3707), (0.0381, 0.3781), (0.0331, 0.3179),
    (0.0263, 0.2264), (0.0342, 0.2900), (0.0194, 0.1998), (0.0386, 0.3511), (0.0295, 0.2594),
    (0.0465, 0.3882), (0.0370, 0.3057), (0.0263, 0.2318), (0.0346, 0.3652), (0.0211, 0.1744),
    (0.0527, 0.4973), (0.0353, 0.3018), (0.0333, 0.3157), (0.0256, 0.2636),
]  # fmt: skip


@pytest.mark.parametrize(("small", "large"), MEASURED)
def test_a_model_of_a_host_with_one_fast_moment_repeats_a_measured_failure(
    monkeypatch: pytest.MonkeyPatch, small: float, large: float
) -> None:
    """A model, not a replay: the measurements hold only the two fastest times. The host of the
    model is ``large / (4 * small)`` times slower than in its one fast moment, which covers the
    first small run of the earlier rule."""
    gain = large / (4 * small)
    before = _rule_before(_Host(gain, 0.0, 1.5 * small), small)
    assert before == pytest.approx((small, large, large / small))
    assert before[2] >= 8
    for step in range(100):
        start = small * gain * step / 2
        assert _on_host(monkeypatch, _Host(gain, start, 1.5 * small), small, 1)
        assert not _on_host(monkeypatch, _Host(gain, start, 1.5 * small), small, 2)


@pytest.mark.parametrize("gain", [2.65, 10.0])
def test_one_fast_moment_of_any_start_and_length_changes_no_verdict(
    monkeypatch: pytest.MonkeyPatch, gain: float
) -> None:
    """A moment has two edges, so it changes the speed inside two rounds at most."""
    wrong = []
    for start in range(40):
        for length in range(1, 41):
            moment = (gain, start * gain * MODEL_RUN, length * 1.5 * MODEL_RUN)
            if not _on_host(monkeypatch, _Host(*moment), MODEL_RUN, 1):
                wrong.append(("linear fails", start, length))
            if _on_host(monkeypatch, _Host(*moment), MODEL_RUN, 2):
                wrong.append(("quadratic passes", start, length))
    assert not wrong


def test_a_change_of_speed_under_the_limit_changes_no_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wrong = []
    for period in range(1, 41):
        for tenths in range(1, 10):
            gain, length = cpu_ratio.MAX_RATIO - 0.1, period * tenths / 10 * MODEL_RUN
            moments = (gain, 0.0, length, period * MODEL_RUN)
            if not _on_host(monkeypatch, _Host(*moments), MODEL_RUN, 1):
                wrong.append(("linear fails", period, tenths))
            if _on_host(monkeypatch, _Host(*moments), MODEL_RUN, 2):
                wrong.append(("quadratic passes", period, tenths))
    assert not wrong


@pytest.mark.parametrize("enabled", [True, False])
def test_cpu_seconds_runs_the_call_with_the_collector_off_and_restores_it(enabled: bool) -> None:
    before, seen = gc.isenabled(), []
    try:
        (gc.enable if enabled else gc.disable)()
        cpu_ratio.cpu_seconds(lambda: seen.append(gc.isenabled()))
        assert seen == [False] and gc.isenabled() is enabled
    finally:
        (gc.enable if before else gc.disable)()


@pytest.mark.parametrize("enabled", [True, False])
def test_cpu_seconds_restores_the_collector_when_the_call_raises(enabled: bool) -> None:
    before = gc.isenabled()
    try:
        (gc.enable if enabled else gc.disable)()
        with pytest.raises(ZeroDivisionError):
            cpu_ratio.cpu_seconds(lambda: 1 / 0)
        assert gc.isenabled() is enabled
    finally:
        (gc.enable if before else gc.disable)()
