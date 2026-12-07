"""A check that work grows in step with its input, measured in CPU time and never in wall time.

A loaded host stretches wall time but not the CPU time of the calling thread. The two calls differ
only in input size by ``SCALE``. Linear work gives a ratio near ``SCALE`` and quadratic work gives
a ratio near ``SCALE`` squared. The test fails above ``MAX_RATIO``. No absolute time bound depends
on the speed of the host, apart from the loose ``HANG_CEILING_SEC`` that no runner comes near.
"""

from __future__ import annotations

import time
from collections.abc import Callable

SCALE = 4
MAX_RATIO = 8.0
FLOOR_SEC = 0.002
RUNS = 3
HANG_CEILING_SEC = 30.0


def _cpu_seconds(call: Callable[[], object]) -> float:
    start = time.thread_time()
    call()
    return time.thread_time() - start


def measure(small: Callable[[], object], large: Callable[[], object]) -> tuple[float, float, float]:
    """CPU seconds of the fastest ``small`` run, of the fastest ``large`` run, and their ratio.

    The runs of the two calls alternate, so one slow burst of the host covers at most one round.
    The ratio divides by the small time or by ``FLOOR_SEC``, whichever is larger, so a run too fast
    to time cannot give a huge ratio."""
    small_runs, large_runs = [], []
    for _ in range(RUNS):
        small_runs.append(_cpu_seconds(small))
        large_runs.append(_cpu_seconds(large))
    fastest_small, fastest_large = min(small_runs), min(large_runs)
    return fastest_small, fastest_large, fastest_large / max(fastest_small, FLOOR_SEC)


def grows_linearly(small: Callable[[], object], large: Callable[[], object]) -> bool:
    _, fastest_large, ratio = measure(small, large)
    return ratio < MAX_RATIO and fastest_large < HANG_CEILING_SEC


def assert_grows_linearly(
    small: Callable[[], object], large: Callable[[], object], label: str = ""
) -> None:
    fastest_small, fastest_large, ratio = measure(small, large)
    detail = f"{label} {fastest_small:.4f}s small, {fastest_large:.4f}s large, ratio {ratio:.1f}"
    assert ratio < MAX_RATIO, detail
    assert fastest_large < HANG_CEILING_SEC, detail
