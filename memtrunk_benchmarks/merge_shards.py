"""Join the shard runs of one QA benchmark run into one normal run directory.

A shard run (``qa_bench --shard I/N``) holds the questions at the plan positions that are I-1
modulo N. This module checks that the shards belong together and are finished, copies their rows
into one new directory in the order of the plan, and runs the normal report stage on the joined
rows. It scores nothing itself: ``summary.json`` comes from ``qa_bench.build_summary``. A shard
directory is only read. The joined directory passes the same checks as a run of one process.

    python -m memtrunk_benchmarks.merge_shards --out RUN --shards DIR1 DIR2 ... --dataset FILE

The dataset file is needed to rebuild the plan: the plan gives the order of the rows and the gold
answers of the summary.

A shard that cannot finish can be left out with ``--without-shards I``. The merge then makes a
partial run. It holds the questions of the shards that are present, and the manifest names the
missing shards and the number of questions that they own. The option never works silently: the
merge refuses unless every missing shard is named and no named shard is finished.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

from . import _qa_consolidate, _qa_embedding_cache, _qa_reuse_run, _qa_store, qa_bench
from .qa_bench import RunRefused

ROW_FILES: Final = (
    "ingest",
    "recall",
    "read",
    "judge",
    "summarizer_calls",
    "errors",
    "gold",
)
COVERED_FILES: Final = ("ingest", "recall", "read", "judge")
_PER_SHARD: Final = frozenset(
    {
        "shard",
        "questions",
        "selection",
        "timing",
        "throughput",
        "preflight",
        "write_path",
        "corpus_result",
        "from_run",
        _qa_embedding_cache.KEY,
        _qa_reuse_run.KEY,
    }
)
_SELECTION_RULE: Final = ("rule", "per_bucket", "seed", "available")
_ENVIRONMENT_NAME: Final = "run_env.json"


@dataclass(frozen=True, slots=True)
class Shard:
    path: Path
    manifest: dict[str, Any]
    stages: dict[str, Any] | None
    environment: Any
    rows: dict[str, dict[str, dict[str, Any]]]

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def index(self) -> int:
        return int(self.manifest["shard"]["index"])

    @property
    def count(self) -> int:
        return int(self.manifest["shard"]["count"])


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        raise RunRefused(f"{path.parent.name}: {path.name} cannot be read") from None


def _finished(stages: Mapping[str, Any], stage: str) -> bool:
    runs = [run for run in stages["stages"].get(stage, {}).get("runs", []) if "nestedIn" not in run]
    return bool(runs) and runs[-1].get("completed") is True


def _load(path: Path) -> Shard:
    if not path.is_dir():
        raise RunRefused(f"{path.name}: not a directory")
    manifest = _read_json(path / "manifest.json")
    if not isinstance(manifest, dict) or "shard" not in manifest:
        raise RunRefused(f"{path.name}: not a shard run: manifest.json has no shard")
    summary = _read_json(path / "summary.json")
    stages = _read_json(path / "stages.json")
    if (
        not (path / "DONE").is_file()
        or not isinstance(summary, dict)
        or not summary.get("complete")
    ):
        raise RunRefused(
            f"{path.name}: the shard is not finished (no DONE file or an incomplete summary): "
            "resume it first"
        )
    copied = "from_run" in manifest  # a copy ingests nothing, so its stages.json has no ingest run
    if stages is not None and (
        open_stages := [
            name
            for name in _qa_store.STAGES
            if not (copied and name == "ingest") and not _finished(stages, name)
        ]
    ):
        raise RunRefused(
            f"{path.name}: the shard has no completed run of the stage {', '.join(open_stages)}"
        )
    names = sorted(file.stem for file in path.glob("*.jsonl"))
    if unknown := [name for name in names if name not in ROW_FILES]:
        raise RunRefused(f"{path.name}: {unknown[0]}.jsonl is a file that a merge cannot place")
    rows = {name: _qa_store.load_rows(path / f"{name}.jsonl") for name in names}
    return Shard(path, manifest, stages, _read_json(path / _ENVIRONMENT_NAME), rows)


def _shard_of(path: Path) -> tuple[int, int] | None:
    """The index and the count that the manifest of a directory names, or None.

    A directory that holds no readable shard manifest is no shard of a launch. The load of the
    merge refuses it with its own message."""
    try:
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    shard = manifest.get("shard") if isinstance(manifest, dict) else None
    if isinstance(shard, dict) and isinstance(shard.get("index"), int):
        return shard["index"], shard.get("count", 0)
    return None


def _refuse_finished(path: Path, index: int) -> None:
    summary = _read_json(path / "summary.json")
    if (path / "DONE").is_file() and isinstance(summary, dict) and summary.get("complete"):
        raise RunRefused(
            f"{path.name}: shard {index} is finished: it cannot be named in --without-shards"
        )


def _unfinished_named(paths: Sequence[Path], without: Sequence[int]) -> list[Path]:
    """The directories to load: those that are no named shard.

    A named shard must be unfinished. A finished shard is data that the merge would throw away,
    so the merge refuses it. The merge looks at a given directory of a named shard, and at the
    directories next to the given ones, which a launch names by the shard index."""
    if not without:
        return list(paths)
    kept, seen = [], set()
    for path in paths:
        found = _shard_of(path) if path.is_dir() else None
        if found is None or found[0] not in without:
            kept.append(path)
            continue
        seen.add(found[0])
        _refuse_finished(path, found[0])
    for path in kept:
        if (found := _shard_of(path) if path.is_dir() else None) is None:
            continue
        own, count = found
        for index in (i for i in without if i not in seen):
            twin = path.parent / path.name.replace(f"shard{own}of{count}", f"shard{index}of{count}")
            if twin != path and twin.is_dir():
                seen.add(index)
                _refuse_finished(twin, index)
    return kept


def _ordered(shards: Sequence[Shard], without: Sequence[int] = ()) -> list[Shard]:
    """The shards by index. Refuse when one is missing, given twice or of another count.

    A missing shard is accepted only when *without* names it. A named shard must be missing and
    a shard of this run."""
    if not shards:
        raise RunRefused("no finished shard is given: there is nothing to join")
    count = shards[0].count
    if odd := next((shard for shard in shards if shard.count != count), None):
        raise RunRefused(
            f"{odd.name} is shard {odd.index}/{odd.count} but {shards[0].name} has {count} shards"
        )
    seen: dict[int, Shard] = {}
    for shard in shards:
        if (twin := seen.setdefault(shard.index, shard)) is not shard:
            raise RunRefused(
                f"shard {shard.index}/{count} is given twice ({twin.name}, {shard.name})"
            )
    if len(set(without)) != len(without):
        raise RunRefused("--without-shards names a shard twice")
    if outside := [str(index) for index in without if not 1 <= index <= count]:
        raise RunRefused(
            f"--without-shards names shard {', '.join(outside)}: the run has {count} shards"
        )
    if missing := [
        str(index) for index in range(1, count + 1) if index not in seen and index not in without
    ]:
        raise RunRefused(
            f"shard {', '.join(missing)} of {count} is missing: give all {count} shards, or name "
            "the missing shard with --without-shards to make a partial run"
        )
    return [seen[index] for index in range(1, count + 1) if index in seen]


def _comparable(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The manifest without what differs by design between shards of one run."""
    kept = {key: value for key, value in manifest.items() if key not in _PER_SHARD}
    kept["from_run"] = "from_run" in manifest
    if manifest["dataset"]["name"] == "smoke":
        kept["dataset"] = {"name": "smoke"}
    kept["selection"] = {key: manifest["selection"].get(key) for key in _SELECTION_RULE}
    memory = manifest["memory"]
    kept["memory"] = {
        key: value for key, value in memory.items() if key != "embedder_url_fingerprint"
    } | {"embedder_url_fingerprint_set": memory.get("embedder_url_fingerprint") is not None}
    kept["write_path"] = {
        key: value
        for key, value in (manifest.get("write_path") or {}).items()
        if key not in {"summarizerCalls", "summarizerCallsCarried", _qa_consolidate.LOOKAHEAD_KEY}
    }
    return kept


def _lookahead_record(shards: Sequence[Shard]) -> dict[str, Any]:
    """The lookahead that built the corpus: one number when the shards agree, else the sorted
    numbers. The stored corpus is the same for every value, so shards may differ in it."""
    values = {
        value
        for shard in shards
        if (value := (shard.manifest.get("write_path") or {}).get(_qa_consolidate.LOOKAHEAD_KEY))
        is not None
    }
    if not values:
        return {}
    return {_qa_consolidate.LOOKAHEAD_KEY: min(values) if len(values) == 1 else sorted(values)}


def _check_alike(shards: Sequence[Shard]) -> None:
    base = shards[0]
    want = _comparable(base.manifest)
    for shard in shards[1:]:
        have = _comparable(shard.manifest)
        for key in sorted(want.keys() | have.keys()):
            if want.get(key) != have.get(key):
                name = qa_bench._differing(key, want.get(key), have.get(key))
                raise RunRefused(
                    f"{shard.name} differs from {base.name} in {name!r}: "
                    "the shards of one run must share every setting"
                )
        if shard.environment != base.environment:
            raise RunRefused(
                f"{shard.name} differs from {base.name} in {_ENVIRONMENT_NAME}: the shards "
                "must run on one tree with one environment"
            )
        if (shard.stages is None) != (base.stages is None):
            raise RunRefused(f"stages.json is in {base.name} or {shard.name} only")


def _full_plan(manifest: Mapping[str, Any], dataset: Path | None, *, smoke: bool) -> qa_bench.Plan:
    if smoke != bool(manifest["settings"].get("smoke")):
        raise RunRefused("--smoke must match the shards: pass it for smoke shards only")
    settings = manifest["settings"]
    try:
        return qa_bench.load_plan(
            qa_bench.SPECS[manifest["benchmark"]],
            smoke=smoke,
            dataset=dataset,
            include_adversarial=settings["include_adversarial"],
            limit=settings["limit"],
            seed=settings["seed"],
            sample_per_type=manifest["selection"]["per_bucket"],
        )
    except OSError as exc:
        raise RunRefused(f"--dataset cannot be read: {exc.strerror}") from None
    except (ValueError, KeyError, TypeError) as exc:
        raise RunRefused(f"the dataset file is not in the expected format: {exc!r}") from None


def _check_cover(shards: Sequence[Shard], plan: qa_bench.Plan, entry: Mapping[str, str]) -> None:
    """Each shard holds the dataset and the questions that the plan gives it, and every row of it."""
    for shard in shards:
        recorded = shard.manifest["dataset"]
        if (
            (recorded["name"] != "smoke")
            if entry["name"] == "smoke"
            else (recorded["sha256"] != entry["sha256"])
        ):
            raise RunRefused(f"{shard.name} was made with another dataset than --dataset")
        expected = qa_bench.shard_items(plan.items, shard.index, shard.count)
        held = shard.manifest["selection"]
        if shard.manifest["questions"] != len(expected) or held[
            "question_ids_sha256"
        ] != qa_bench.question_ids_sha256(expected):
            raise RunRefused(
                f"{shard.name} holds other questions than shard {shard.index}/{shard.count} of "
                "this plan: the dataset, --limit or --sample-per-type or --seed differs"
            )
        wanted = {
            "ingest": {item.case for item in expected},
        } | {name: {item.id for item in expected} for name in COVERED_FILES[1:]}
        for name in COVERED_FILES:
            if set(shard.rows.get(name, {})) != wanted[name]:
                raise RunRefused(f"{shard.name}: {name}.jsonl does not hold exactly its questions")


def _present_plan(plan: qa_bench.Plan, shards: Sequence[Shard]) -> qa_bench.Plan:
    """The plan that the present shards cover: the plan itself when no shard is missing.

    A missing shard owns the plan positions of its index, by the rule of ``shard_items``."""
    count, present = shards[0].count, {shard.index for shard in shards}
    if len(present) == count:
        return plan
    items = tuple(
        item for position, item in enumerate(plan.items) if position % count + 1 in present
    )
    needed, chosen = {item.case for item in items}, Counter(item.bucket for item in items)
    selection = dict(plan.selection) | {
        "selected": len(items),
        "by_bucket": {
            name: [chosen[name], found] for name, (_, found) in plan.selection["by_bucket"].items()
        },
        "question_ids_sha256": qa_bench.question_ids_sha256(items),
    }
    cases = tuple(case for case in plan.cases if case.user_id in needed)
    return replace(plan, cases=cases, items=items, selection=selection)


def _position(
    name: str, row: Mapping[str, Any], items: Mapping[str, int], cases: Mapping[str, int],
    stores: Mapping[str, str],
) -> int | None:  # fmt: skip
    match name:
        case "ingest":
            return cases.get(row["id"])
        case "summarizer_calls":
            return cases.get(row["case"])
        case "errors":
            return items.get(row["item"])
        case "gold":
            return cases.get(stores.get(row["id"], ""))
        case _:
            return items.get(row["id"])


def _joined_rows(shards: Sequence[Shard], plan: qa_bench.Plan) -> dict[str, list[dict[str, Any]]]:
    """The rows of every file in the order of the plan.

    A row sorts by the plan position of its question, then by shard, then by its place in its
    file. A row of a shard that belongs to another shard means a repeated question: refuse."""
    items = {item.id: number for number, item in enumerate(plan.items)}
    cases = {item.case: number for number, item in enumerate(plan.items)}
    found: dict[str, list[tuple[tuple[int, int, int], dict[str, Any]]]] = {}
    for shard in shards:
        stores = {row["store_user"]: row["id"] for row in shard.rows.get("ingest", {}).values()}
        for name, rows in shard.rows.items():
            for order, row in enumerate(rows.values()):
                if (position := _position(name, row, items, cases, stores)) is None:
                    if name != "gold":
                        raise RunRefused(
                            f"{shard.name}: a row of {name}.jsonl is no question of the plan"
                        )
                    position = len(items)
                elif position % shard.count != shard.index - 1:
                    raise RunRefused(
                        f"{shard.name}: a row of {name}.jsonl belongs to shard "
                        f"{position % shard.count + 1}: a question is in two shards"
                    )
                found.setdefault(name, []).append(((position, shard.index, order), row))
    return {
        name: [row for _, row in sorted(entries, key=lambda entry: entry[0])]
        for name, entries in found.items()
    }


def _joined_stages(shards: Sequence[Shard]) -> dict[str, Any] | None:
    """stages.json of the joined run: the runs of every shard, with the time of the whole.

    ``wallSeconds`` is the sum over the shards, as the sum of the runs of one process is.
    ``elapsedWallSeconds`` is the longest shard: the time that the run took on the clock."""
    if shards[0].stages is None:
        return None
    names = {name: None for shard in shards for name in shard.stages["stages"]}  # type: ignore[index]
    stages: dict[str, Any] = {}
    for name in names:
        parts = [
            (shard.index, shard.stages["stages"][name])  # type: ignore[index]
            for shard in shards
            if name in shard.stages["stages"]  # type: ignore[index]
        ]
        stages[name] = {
            "wallSeconds": round(sum(entry["wallSeconds"] for _, entry in parts), 3),
            "elapsedWallSeconds": max(entry["wallSeconds"] for _, entry in parts),
            "runs": [{**run, "shard": index} for index, entry in parts for run in entry["runs"]],
        }
    return {
        "schema": shards[0].stages["schema"],  # type: ignore[index]
        "environment": shards[0].stages["environment"],  # type: ignore[index]
        "stages": stages,
    }


def _joined_manifest(
    shards: Sequence[Shard],
    plan: qa_bench.Plan,
    entry: Mapping[str, str],
    calls: int,
    *,
    planned: int,
) -> dict[str, Any]:
    first = shards[0].manifest
    ceilings = [shard.manifest["throughput"]["max_total_tokens"] for shard in shards]
    ceiling = None if None in ceilings else sum(ceilings)
    manifest = {
        key: value
        for key, value in first.items()
        if key not in {"shard", "corpus_result", "from_run"}
    }
    manifest |= {
        "questions": len(plan.items),
        "selection": dict(plan.selection),
        "dataset": dict(entry),
        "shards": shards[0].count,
        "shard_run_ids": [shard.name for shard in shards],
        "preflight": (
            first["preflight"]
            if all(shard.manifest["preflight"].get("passed") for shard in shards)
            else {"passed": False}
        ),
        "throughput": {
            **first["throughput"],
            "max_total_tokens": ceiling,
            "ceiling_history": [ceiling],
        },
        "timing": {
            "started_at": min(shard.manifest["timing"]["started_at"] for shard in shards),
            "finished_at": max(shard.manifest["timing"]["finished_at"] for shard in shards),
        },
    }
    if blocks := [b for shard in shards if (b := shard.manifest.get(_qa_embedding_cache.KEY))]:
        manifest[_qa_embedding_cache.KEY] = _qa_embedding_cache.merged(blocks)
    manifest.pop(_qa_reuse_run.KEY, None)
    if reuse := [b for shard in shards if (b := shard.manifest.get(_qa_reuse_run.KEY))]:
        manifest[_qa_reuse_run.KEY] = _qa_reuse_run.merged(reuse)
    if "write_path" in first:
        manifest["write_path"] = {
            **first["write_path"],
            **_lookahead_record(shards),
            "summarizerCalls": calls,
            **(
                {"summarizerCallsCarried": manifest[_qa_reuse_run.KEY]["summarizerCallsCarried"]}
                if _qa_reuse_run.KEY in manifest
                else {}
            ),
        }
    if "from_run" in first:
        manifest["from_run_shards"] = [shard.manifest["from_run"] for shard in shards]
    if missing := [i for i in range(1, shards[0].count + 1) if i not in {s.index for s in shards}]:
        manifest |= {
            "missing_shards": missing,
            "planned_questions": planned,
            "missing_questions": planned - len(plan.items),
        }
    return manifest


def _check_target(out: Path) -> None:
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise RunRefused("--out must be a new or empty directory: a merge never edits a run")


def merge(
    shards: Sequence[Path],
    out: Path,
    *,
    dataset: Path | None,
    smoke: bool = False,
    without: Sequence[int] = (),
) -> dict[str, Any]:
    """Join the shard directories into *out*. Return the manifest of the joined run.

    With *without* the run is partial: the named shards are left out, and the run holds the
    questions of the other shards."""
    loaded = _ordered([_load(path) for path in _unfinished_named(shards, without)], without)
    _check_alike(loaded)
    full = _full_plan(loaded[0].manifest, dataset, smoke=smoke)
    entry = qa_bench._dataset_entry(argparse.Namespace(dataset=None if smoke else dataset), full)
    _check_cover(loaded, full, entry)
    rows = _joined_rows(loaded, full)
    plan = _present_plan(full, loaded)
    _check_target(out)
    manifest = _joined_manifest(
        loaded, plan, entry, len(rows.get("summarizer_calls", [])), planned=len(full.items)
    )
    with _qa_store.RunDir(out) as run:
        for name, joined in rows.items():
            for row in joined:
                run.append(name, row)
        if (stages := _joined_stages(loaded)) is not None:
            run.write_json("stages.json", stages)
        summary = qa_bench.build_summary(run, plan, qa_bench.SPECS[manifest["benchmark"]], manifest)
        run.write_json("summary.json", summary)
        if not summary["complete"]:
            raise RunRefused("the joined rows give an incomplete summary")
        manifest["corpus_result"] = qa_bench._corpus_result(run)
        run.write_json("manifest.json", manifest)
        run.path("DONE").write_text("done\n", encoding="utf-8")
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m memtrunk_benchmarks.merge_shards",
        description="Join the shard runs of one QA run into one run directory.",
    )
    parser.add_argument("--out", type=Path, required=True, help="the new run directory")
    parser.add_argument(
        "--shards",
        type=Path,
        nargs="+",
        required=True,
        metavar="DIR",
        help="every shard",
    )
    parser.add_argument(
        "--without-shards",
        type=int,
        nargs="+",
        default=(),
        metavar="I",
        help="make a partial run: leave out the named shards, which must be missing or unfinished. "
        "The merge refuses when another shard is missing or when a named shard is finished",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path, help="the dataset file that the shards used")
    source.add_argument("--smoke", action="store_true", help="the shards are smoke shards")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        manifest = merge(
            args.shards,
            args.out,
            dataset=args.dataset,
            smoke=args.smoke,
            without=args.without_shards,
        )
    except (RunRefused, _qa_store.StoreError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    note = (
        f", partial, shards {manifest['missing_shards']} missing"
        if manifest.get("missing_shards")
        else ""
    )
    print(
        f"joined {len(manifest['shard_run_ids'])} shards: {manifest['questions']} questions in {args.out}{note}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
