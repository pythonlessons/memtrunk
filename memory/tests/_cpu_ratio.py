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
gets longer until a small run takes that long.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

SCALE = 4
MAX_RATIO = 2.0
ROUNDS = 5
FLOOR_SEC = 0.002
MAX_DOUBLINGS = 8
HANG_CEILING_SEC = 30.0


@dataclass(frozen=True, slots=True)
class Growth:
    """The round with the median ratio. *small* is the sum of its ``SCALE`` small runs."""

    size: int
    small: float
    large: float
    ratio: float

    @property
    def linear(self) -> bool:
        return self.ratio < MAX_RATIO and self.large < HANG_CEILING_SEC

    def __str__(self) -> str:
        return (
            f"{self.small:.4f}s for {SCALE} runs at size {self.size}, "
            f"{self.large:.4f}s for one run at size {self.size * SCALE}, ratio {self.ratio:.2f}"
        )


def _cpu_seconds(call: Callable[[], object]) -> float:
    start = time.thread_time()
    call()
    return time.thread_time() - start


def _long_enough(build: Callable[[int], Any], size: int, work: Callable[[Any], object]) -> int:
    """The first size, doubled from *size*, where one run takes ``FLOOR_SEC``.

    The faster of two runs counts, so the cost of a first call does not end the search."""
    for doubling in range(MAX_DOUBLINGS + 1):
        run = partial(work, build(size << doubling))
        if (fastest := min(_cpu_seconds(run), _cpu_seconds(run))) >= FLOOR_SEC:
            return size << doubling
    raise AssertionError(
        f"the input cannot get long enough: a run takes {fastest:.6f}s at size "
        f"{size << MAX_DOUBLINGS}, under the floor of {FLOOR_SEC}s"
    )


def measure(
    build: Callable[[int], Any],
    size: int,
    work: Callable[[Any], object],
    *,
    fast_is_linear: bool = False,
) -> Growth:
    """The growth of *work* from ``build(size)`` to ``build(size * SCALE)``.

    *size* grows first, until a small run takes ``FLOOR_SEC``. With *fast_is_linear*, a run of the
    large input under ``FLOOR_SEC``, the first or the second, ends the check with a ratio of 0.
    Set it only where superlinear work on that input cannot be that fast, and say why at the
    call. A large run of ``HANG_CEILING_SEC`` ends the rounds and fails the check."""
    if fast_is_linear:
        run = partial(work, build(size * SCALE))
        if (spent := _cpu_seconds(run)) < FLOOR_SEC or (spent := _cpu_seconds(run)) < FLOOR_SEC:
            return Growth(size, 0.0, spent, 0.0)
    size = _long_enough(build, size, work)
    small = partial(work, build(size))
    large = partial(work, build(size * SCALE))
    rounds: list[tuple[float, float]] = []
    for _ in range(ROUNDS):
        before = sum(_cpu_seconds(small) for _ in range(SCALE // 2))
        spent = _cpu_seconds(large)
        total = before + sum(_cpu_seconds(small) for _ in range(SCALE // 2))
        if spent >= HANG_CEILING_SEC:
            return Growth(size, total, spent, spent / total)
        rounds.append((total, spent))
    median_small, median_large = sorted(rounds, key=lambda r: r[1] / r[0])[len(rounds) // 2]
    return Growth(size, median_small, median_large, median_large / median_small)


def assert_grows_linearly(
    build: Callable[[int], Any],
    size: int,
    work: Callable[[Any], object],
    label: str = "",
    *,
    fast_is_linear: bool = False,
) -> None:
    growth = measure(build, size, work, fast_is_linear=fast_is_linear)
    assert growth.linear, f"{label} {growth}"
