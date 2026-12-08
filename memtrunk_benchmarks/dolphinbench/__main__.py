"""Command line of the DolphinBench runner: ``python -m memtrunk_benchmarks.dolphinbench``.

Only ``run`` starts paid work. Exit status 0 is success, 1 is a failed check, and 2 is a refusal
or a usage error. Every message is safe to print: none holds a key or an endpoint.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

from .. import _qa_llm
from . import adapter, agent_loop, report, runs, smoke
from . import ledger as _ledger
from .rundir import GRADING_MODES, RunError, load_config

PROG = "python -m memtrunk_benchmarks.dolphinbench"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=PROG, description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, help_text: str) -> argparse.ArgumentParser:
        return commands.add_parser(name, help=help_text, description=help_text)

    def config(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--config", type=Path, required=True, help="the run.yaml file")

    init = command("init", "write run.yaml in a new run directory (no network)")
    init.add_argument(
        "--dolphinbench", type=Path, required=True, help="the DolphinBench clone"
    )
    init.add_argument("--run-dir", type=Path, required=True)
    init.add_argument("--model", default=agent_loop.DEFAULT_MODEL)
    init.add_argument("--memory-mode", choices=adapter.MEMORY_MODES, default="hooks")
    init.add_argument("--arm", choices=[adapter.ARM], default=adapter.ARM)
    config(
        command(
            "check",
            "offline preflight: prepare, environment names, sizes (no model call)",
        )
    )
    check_env = command(
        "check-env", "check the environment of a stage process (used by the script)"
    )
    check_env.add_argument("--grading", choices=GRADING_MODES, required=True)
    check_env.add_argument(
        "--record", type=Path, help="write the names that are set to this file"
    )
    estimate = command(
        "estimate", "ESTIMATE the cost from the release files (no network)"
    )
    estimate.add_argument("--dolphinbench", type=Path, required=True)
    estimate.add_argument("--model", default=agent_loop.DEFAULT_MODEL)
    estimate.add_argument("--json", action="store_true")
    command("smoke", "run the adapter end to end offline, with no clone").add_argument(
        "--json", action="store_true"
    )
    run = command(
        "run",
        "start the chain: ingest, evaluate, package (spends money). Starting the chain is the "
        "consent to paid agent calls: the stages pass --confirm-paid-calls",
    )
    config(run)
    run.add_argument(
        "--budget-usd",
        type=float,
        help="the spend ceiling in USD (required, at most 500 without --allow-large-budget)",
    )
    run.add_argument(
        "--yes", action="store_true", help="confirm that the run spends money"
    )
    run.add_argument(
        "--allow-large-budget",
        action="store_true",
        help="allow a ceiling above 500 USD",
    )
    run.add_argument("--grading", choices=("auto", *GRADING_MODES), default="auto")
    run.add_argument(
        "--env-file", type=Path, help="a file with mode 0600 that the stages source"
    )
    run.set_defaults(foreground=False)
    where = run.add_mutually_exclusive_group()
    where.add_argument(
        "--detach", dest="foreground", action="store_false", help="the default"
    )
    where.add_argument("--foreground", dest="foreground", action="store_true")
    config(command("status", "show the state of a run from disk"))
    stop = command("stop", "send SIGTERM to the chain and wait (never SIGKILL)")
    config(stop)
    stop.add_argument("--wait", type=float, default=120.0, help="seconds to wait")
    reconcile = command(
        "reconcile", "list and repair markers of uncertain interactions"
    )
    config(reconcile)
    reconcile.add_argument(
        "--clear-interrupted",
        action="store_true",
        help="add a worst-case ledger row for each marker, then remove it (no chain may run)",
    )
    reconcile.add_argument(
        "--forwarder-ledger", type=Path, help="a second ledger file to compare"
    )
    reconcile.add_argument("--tolerance-usd", type=float, default=0.01)
    collect = command("collect", "write the versioned results folder of a finished run")
    config(collect)
    collect.add_argument(
        "--results-dir",
        type=Path,
        help="default: memtrunk_benchmarks/dolphinbench/results when this package is an editable "
        "checkout inside a git work tree that you can write to, else ./results",
    )
    collect.add_argument("--allow-incomplete", action="store_true")
    return parser


def _init(args: argparse.Namespace) -> int:
    path = runs.init(
        args.dolphinbench,
        args.run_dir,
        model=args.model,
        memory_mode=args.memory_mode,
        arm=args.arm,
    )
    print(f"wrote {path}\nnext: {PROG} check --config {path}")
    return 0


def _check(args: argparse.Namespace) -> int:
    print(runs.format_check(runs.check(load_config(args.config))))
    return 0


def _check_env(args: argparse.Namespace) -> int:
    problems, names = runs.check_env(args.grading, os.environ, record=args.record)
    print(
        "\n".join(
            f"{name}: {'yes' if is_set else 'no'}" for name, is_set in names.items()
        )
    )
    for problem in problems:
        print(f"problem: {problem}", file=sys.stderr)
    return 1 if problems else 0


def _estimate(args: argparse.Namespace) -> int:
    with tempfile.TemporaryDirectory(prefix="dolphinbench-estimate-") as directory:
        probe = report.probe_release(args.dolphinbench.resolve(), cwd=Path(directory))
    figures = report.estimate(probe["personas"], args.model)
    print(
        json.dumps(figures, indent=2) if args.json else report.format_estimate(figures)
    )
    return 0


def _smoke(args: argparse.Namespace) -> int:
    result = smoke.run_smoke()
    print(json.dumps(result, indent=2) if args.json else smoke.format_smoke(result))
    return 0 if smoke.smoke_ok(result) else 1


def _run(args: argparse.Namespace) -> int:
    return runs.run(
        args.config,
        budget_usd=args.budget_usd,
        yes=args.yes,
        grading=args.grading,
        env_file=args.env_file,
        foreground=args.foreground,
        allow_large_budget=args.allow_large_budget,
    )


def _status(args: argparse.Namespace) -> int:
    print(runs.format_status(runs.status(load_config(args.config))))
    return 0


def _stop(args: argparse.Namespace) -> int:
    result = runs.stop(load_config(args.config), wait=args.wait)
    print(result["message"])
    if "status" in result:
        print(runs.format_status(result["status"]))
    return 0 if result["stopped"] or result["holder"] is None else 1


def _reconcile(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    print(
        runs.format_reconcile(
            runs.reconcile(config, clear_interrupted=args.clear_interrupted)
        )
    )
    if args.forwarder_ledger is None:
        return 0
    result = runs.forwarder_reconcile(
        config, args.forwarder_ledger, tolerance_usd=args.tolerance_usd
    )
    print(runs.format_forwarder(result))
    return 0 if result.ok else 1


def _collect(args: argparse.Namespace) -> int:
    folder = report.collect(
        load_config(args.config),
        results_dir=args.results_dir,
        allow_incomplete=args.allow_incomplete,
    )
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    print(
        f"wrote {folder}\ngrading: {manifest['grading']}, "
        f"leaderboard_valid: {str(manifest['leaderboard_valid']).lower()}, "
        f"incomplete: {str(manifest['incomplete']).lower()}"
    )
    return 0


HANDLERS: dict[str, Callable[[argparse.Namespace], int]] = {
    "init": _init,
    "check": _check,
    "check-env": _check_env,
    "estimate": _estimate,
    "smoke": _smoke,
    "run": _run,
    "status": _status,
    "stop": _stop,
    "reconcile": _reconcile,
    "collect": _collect,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return HANDLERS[args.command](args)
    except (RunError, _qa_llm.ConfigError, _ledger.LedgerError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
