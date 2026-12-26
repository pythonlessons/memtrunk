"""A check that work grows in step with its input, measured in CPU time and never in wall time.

A round runs the small input ``SCALE`` times and the large input one time, and the large input is
``SCALE`` times the small one. Half of the small runs go before the large run and half go after
it. The ratio of a round is the large time divided by the sum of the small times. Linear work
gives 1 and quadratic work gives ``SCALE``. The median of ``ROUNDS`` rounds decides, and no round
runs again.

A shared host changes its speed. A short fast moment helps a short run more than a long run, so
the two sides of a round do the same work and take the same time when the work is linear. Then a
change of speed of less than ``MAX_RATIO`` times cannot change the verdict of exactly linear or
exactly quadratic work. A larger change can change it only when the speed changes inside at least
three of the five rounds.

A run that takes less than ``FLOOR_SEC`` can hide its growth behind a fixed cost, so the input
gets longer until a small run takes that long. A call with ``fast_is_linear`` can end before
that. A caller can ask for a longer run, because a short input can hide a quadratic part behind
the linear part.

Work that costs more for each character at a larger size, for example a copy of many megabytes,
can fail. So a str input does not grow past ``MAX_SMALL_LENGTH`` characters. At that length a
run can call the work more than one time.
"""

from __future__ import annotations

import gc
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

SCALE = 4
MAX_RATIO = 2.0
ROUNDS = 5
FLOOR_SEC = 0.002
FAST_MIN_SIZE = 50_000
MAX_DOUBLINGS = 8
MAX_SMALL_LENGTH = 1_000_000
MAX_CALLS = 1_000
HANG_CEILING_SEC = 30.0


@dataclass(frozen=True, slots=True)
class Growth:
    """The round with the median ratio. *small* is the sum of its ``SCALE`` small runs."""

    size: int
    small: float
    large: float
    ratio: float
    calls: int = 1

    @property
    def linear(self) -> bool:
        return self.ratio < MAX_RATIO and self.large < HANG_CEILING_SEC

    def __str__(self) -> str:
        calls = f" with {self.calls} calls in each run" if self.calls > 1 else ""
        return (
            f"{self.small:.4f}s for {SCALE} runs at size {self.size}, "
            f"{self.large:.4f}s for one run at size {self.size * SCALE}{calls}, "
            f"ratio {self.ratio:.2f}"
        )


def _cpu_seconds(call: Callable[[], object]) -> float:
    start = time.thread_time()
    call()
    return time.thread_time() - start


def cpu_seconds(call: Callable[[], object]) -> float:
    """The CPU time of *call* on this thread, with the garbage collector off.

    A wall clock also counts the time that other processes hold the CPU. A busy runner can then
    fail a check of the run time. A live collector can start a full collection inside the call.
    That time counts on this thread, and it grows with the heap of the test worker.
    """
    enabled = gc.isenabled()
    gc.disable()
    try:
        return _cpu_seconds(call)
    finally:
        if enabled:
            gc.enable()


def _run_seconds(call: Callable[[], object], calls: int) -> float:
    """The CPU time of one run of *calls* calls. A run at ``HANG_CEILING_SEC`` makes no more."""
    spent = 0.0
    for _ in range(calls):
        if (spent := spent + _cpu_seconds(call)) >= HANG_CEILING_SEC:
            break
    return spent


def _long_enough(
    build: Callable[[int], Any], size: int, work: Callable[[Any], object], wanted: float
) -> tuple[int, int]:
    """The small size, doubled from *size*, and the calls of one run, so a run takes *wanted*.

    A str input of more than ``MAX_SMALL_LENGTH`` characters is not a next size. The run then
    gets more calls. The faster of two calls counts, so the cost of a first call does not end the
    search."""
    for doubling in range(MAX_DOUBLINGS + 1):
        tried = size << doubling
        built = build(tried)
        run = partial(work, built)
        if (fastest := min(_cpu_seconds(run), _cpu_seconds(run))) >= wanted:
            return tried, 1
        if isinstance(built, str) and len(build(tried * 2)) > MAX_SMALL_LENGTH:
            if fastest * MAX_CALLS >= wanted:
                return tried, math.ceil(wanted / fastest)
            break
    raise AssertionError(
        f"the input cannot get long enough: a run takes {fastest:.6f}s at size {tried}, "
        f"under the floor of {wanted}s"
    )


def measure(
    build: Callable[[int], Any],
    size: int,
    work: Callable[[Any], object],
    *,
    wanted: float = FLOOR_SEC,
    fast_is_linear: bool = False,
) -> Growth:
    """The growth of *work* from ``build(size)`` to ``build(size * SCALE)``.

    With *fast_is_linear* and a *size* of ``FAST_MIN_SIZE`` or more, a run of the large input
    under ``FLOOR_SEC``, the first or the second, ends the check with a ratio of 0. A quadratic
    scan of a smaller input can end under that time. A fast run does not prove linear work: a
    scan that is quadratic in a rare part of the input can still pass. Set it only where
    quadratic work on that input cannot be that fast, and say why at the call.

    Without that early end, *size* grows until a small run takes *wanted* CPU seconds. A str input
    stops at the upper size, and a run then makes more calls. Both sides then get the same number
    of calls in a run. A large run of ``HANG_CEILING_SEC`` ends the rounds and fails the check."""
    if fast_is_linear and size >= FAST_MIN_SIZE:
        run = partial(work, build(size * SCALE))
        if (spent := _cpu_seconds(run)) < FLOOR_SEC or (spent := _cpu_seconds(run)) < FLOOR_SEC:
            return Growth(size, 0.0, spent, 0.0)
    size, calls = _long_enough(build, size, work, wanted)
    small = partial(_run_seconds, partial(work, build(size)), calls)
    large = partial(_run_seconds, partial(work, build(size * SCALE)), calls)
    rounds: list[tuple[float, float]] = []
    for _ in range(ROUNDS):
        before = sum(small() for _ in range(SCALE // 2))
        spent = large()
        total = before + sum(small() for _ in range(SCALE // 2))
        if spent >= HANG_CEILING_SEC:
            return Growth(size, total, spent, spent / total, calls)
        rounds.append((total, spent))
    median_small, median_large = sorted(rounds, key=lambda r: r[1] / r[0])[len(rounds) // 2]
    return Growth(size, median_small, median_large, median_large / median_small, calls)


def assert_grows_linearly(
    build: Callable[[int], Any],
    size: int,
    work: Callable[[Any], object],
    label: str = "",
    *,
    wanted: float = FLOOR_SEC,
    fast_is_linear: bool = False,
) -> None:
    growth = measure(build, size, work, wanted=wanted, fast_is_linear=fast_is_linear)
    assert growth.linear, f"{label} {growth}"
