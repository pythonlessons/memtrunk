#!/usr/bin/env python3
"""Export a merged run that a newer tree joined.

``run.sh --merge-shards`` exports a join with the environment of the tree that runs it. That is
right when the shards ran on the same commit. When a newer tree joins the shards, the record must
name the tree that ran the shards. This script takes that record from a JSON file, copies the
``run_env.json`` of a shard into the merged run, and then runs the same steps as ``run.sh``: the
export, the check of the result, the row of the index and the refresh of the generated tables.

Make the record with ``collect_env.py --repo DIR --out FILE``, where DIR is a checkout of the tree
that ran the shards.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import bench_run
import export_run
from bench_profile import PROFILES, Profile


def _shard_record(run: Path, manifest: dict[str, Any], shard_dir: Path | None) -> Path:
    """The ``run_env.json`` of a shard of this run."""
    if shard_dir is not None:
        return shard_dir / export_run.ENVIRONMENT_RECORD
    names = manifest.get("shard_run_ids") or []
    if not names:
        raise bench_run.RunFailed(
            f"{run.name}: manifest.json names no shard: this is not a merged run"
        )
    return run.parent / names[0] / export_run.ENVIRONMENT_RECORD


def export_merged(
    run: Path,
    results: Path,
    *,
    preset_name: str,
    env: Path,
    dataset: Path | None,
    smoke: bool,
    config_path: Path | None,
    run_id: str | None = None,
    shard_dir: Path | None = None,
    profile: Profile,
) -> Path:
    """Export the merged run *run* into *results* and return the result directory."""
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if "shard_run_ids" not in manifest:
        raise bench_run.RunFailed(
            f"{run.name}: not a merged run: manifest.json has no shard_run_ids"
        )
    preset = bench_run.load_preset(preset_name, profile=profile)
    config = None
    if config_path is not None:
        config, _ = bench_run.load_config(config_path, preset, check_files=not smoke)
    if not smoke and config is None:
        raise bench_run.RunFailed("--config is required, or use --smoke")
    if not (run / export_run.ENVIRONMENT_RECORD).is_file():
        record = _shard_record(run, manifest, shard_dir)
        if not record.is_file():
            raise bench_run.RunFailed(f"{record} is missing: pass --shard-dir")
        shutil.copyfile(record, run / export_run.ENVIRONMENT_RECORD)
    env_report = json.loads(env.read_text(encoding="utf-8"))
    return bench_run.finalize(
        run, results, run_id or run.name, preset, config, dataset, bench_run.Console(),
        smoke=smoke, profile=profile, env_report=env_report,
    )  # fmt: skip


def main(argv: Sequence[str] | None = None, default_benchmark: str = "longmemeval") -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--benchmark", choices=sorted(PROFILES), default=default_benchmark)
    parser.add_argument("run", type=Path, help="the merged run directory")
    parser.add_argument("--results-dir", type=Path, required=True, help="the results directory")
    parser.add_argument("--env", type=Path, required=True, help="the JSON of collect_env.py")
    parser.add_argument("--preset", required=True)
    parser.add_argument("--config", type=Path, help="the LLM config, for the prices and the hosts")
    parser.add_argument("--run-id", help="the id of the result (default: the name of the run)")
    parser.add_argument("--shard-dir", type=Path, help="a shard whose run_env.json to copy")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path)
    source.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    try:
        final = export_merged(
            args.run, args.results_dir, preset_name=args.preset, env=args.env,
            dataset=args.dataset, smoke=args.smoke, config_path=args.config,
            run_id=args.run_id, shard_dir=args.shard_dir, profile=PROFILES[args.benchmark],
        )  # fmt: skip
    except (bench_run.RunFailed, bench_run.ConfigError, export_run.ExportError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(final)
    return 0


if __name__ == "__main__":
    sys.exit(main())
