"""A check that work grows in step with its input, measured in CPU time and never in wall time.

A loaded host stretches wall time but not the CPU time of the calling thread. The two calls differ
only in input size by ``SCALE``. Linear work gives a ratio near ``SCALE`` and quadratic work gives
a ratio near ``SCALE`` squared. The test fails at ``MAX_RATIO`` or above, after the extra rounds of
``settle``. No absolute time bound depends on the speed of the host, apart from the loose
``HANG_CEILING_SEC`` that no runner comes near.
"""

from __future__ import annotations

import time
from collections.abc import Callable

SCALE = 4
MAX_RATIO = 8.0
FLOOR_SEC = 0.002
RUNS = 3
MAX_ROUNDS = 12
HANG_CEILING_SEC = 30.0


def _cpu_seconds(call: Callable[[], object]) -> float:
    start = time.thread_time()
    call()
    return time.thread_time() - start


def settle(
    one_round: Callable[[], tuple[float, float]], first_rounds: int
) -> tuple[float, float, float]:
    """The fastest small time, the fastest large time and their ratio, over all rounds.

    *one_round* returns the small and the large time of one round. *first_rounds* rounds always
    run. A ratio at ``MAX_RATIO`` or above then gets more rounds, up to ``MAX_ROUNDS`` in total,
    because a slow host can cover each large run of a few rounds. A large time at
    ``HANG_CEILING_SEC`` gets no more rounds. The ratio divides by the small time or by
    ``FLOOR_SEC``, whichever is larger, so a run too fast to time cannot give a huge ratio."""
    fastest_small = fastest_large = float("inf")
    for done in range(1, MAX_ROUNDS + 1):
        small, large = one_round()
        fastest_small, fastest_large = min(fastest_small, small), min(fastest_large, large)
        ratio = fastest_large / max(fastest_small, FLOOR_SEC)
        if done >= first_rounds and (ratio < MAX_RATIO or fastest_large >= HANG_CEILING_SEC):
            break
    return fastest_small, fastest_large, ratio


def measure(small: Callable[[], object], large: Callable[[], object]) -> tuple[float, float, float]:
    """CPU seconds of the fastest ``small`` run, of the fastest ``large`` run, and their ratio.

    The runs of the two calls alternate, so one slow burst of the host does not cover each run of
    one call only. ``settle`` sets the number of rounds, ``RUNS`` or more."""
    return settle(lambda: (_cpu_seconds(small), _cpu_seconds(large)), RUNS)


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
