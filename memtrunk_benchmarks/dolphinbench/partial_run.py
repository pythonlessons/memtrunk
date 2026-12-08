"""The ``evaluate`` stage of a run without a model judge: ``python -m ...partial_run CONFIG``.

The stage runs the official ``evaluate`` with the partial runner. The agent calls cost money.
Starting the chain or this stage is the consent to paid agent calls, because the stage always
passes ``--confirm-paid-calls``.
The judge never runs. After a successful run the stage prints the partial banner and the path of
``partial/summary.json``, because the official ``main`` prints only ``evaluate complete``.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

from . import partial
from .partial import run_partial
from .rundir import load_config


def main(argv: Sequence[str]) -> int:
    if len(argv) != 1:
        print(
            "usage: python -m memtrunk_benchmarks.dolphinbench.partial_run CONFIG",
            file=sys.stderr,
        )
        return 2
    code = run_partial(["--config", argv[0], "--confirm-paid-calls"]) or 0
    if code == 0:
        summary = load_config(Path(argv[0])).output / "partial" / "summary.json"
        print(f"{partial.BANNER}\nsummary: {summary}")
    return code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
