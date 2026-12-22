"""List the finished benchmark stores that a new build can reuse.

    python -m memtrunk_benchmarks.catalog list [--stores-dir DIR] [--json]

The command only reads. The default stores directory is ``$MEMTRUNK_BENCH_STORES``, then
``~/memtrunk-bench/stores``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from . import _qa_catalog


def _records(catalog: _qa_catalog.Catalog) -> list[dict[str, Any]]:
    readable = [
        {
            "path": str(source.run_dir),
            "kind": source.kind,
            "benchmark": source.benchmark,
            "datasetSha256": source.dataset_sha256,
            "mode": source.profile["mode"],
            "memoryVersion": source.memory_version,
            "epoch": source.epoch,
            "cases": source.cases,
            "manifestSha256": source.manifest_sha256,
            "unreadable": None,
        }
        for source in catalog.sources
    ]
    bad = [{"path": str(path), "unreadable": reason} for path, reason in catalog.unreadable]
    return sorted(readable + bad, key=lambda record: record["path"])


def _line(record: dict[str, Any]) -> str:
    if record["unreadable"]:
        return f"{record['path']}: unreadable. {record['unreadable']}."
    return (
        f"{record['path']}: {record['kind']}, {record['benchmark']}, "
        f"dataset {(record['datasetSha256'] or 'none')[:12]}, mode {record['mode']}, "
        f"memtrunk-memory {record['memoryVersion']} (epoch {record['epoch']}), "
        f"{record['cases']} cases"
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m memtrunk_benchmarks.catalog", description=__doc__
    )
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="list the finished stores and their cases")
    listing.add_argument("--stores-dir", help="the stores directory")
    listing.add_argument("--json", action="store_true", help="print JSON")
    return parser


def _totals(records: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "sources": sum(not record["unreadable"] for record in records),
        "cases": sum(record.get("cases", 0) for record in records),
        "unreadable": sum(bool(record["unreadable"]) for record in records),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    stores = _qa_catalog.resolve_stores_dir(args.stores_dir)
    records = _records(_qa_catalog.scan(stores))
    totals = _totals(records)
    if args.json:
        print(json.dumps({"sources": records, "totals": totals}, indent=2))
    elif records:
        print("\n".join(map(_line, records)))
        print(
            f"Total: {totals['sources']} sources, {totals['cases']} cases, "
            f"{totals['unreadable']} unreadable."
        )
    else:
        print(f"No finished store found in {stores}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
