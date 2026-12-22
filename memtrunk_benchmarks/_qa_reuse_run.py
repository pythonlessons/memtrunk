"""The reuse step of the QA runner: find finished cases, load them, and record what happened.

The runner asks the catalog of finished stores (``_qa_catalog``) for the cases of the run. With
``--reuse auto`` or ``--reuse partial`` it copies each case that a compatible store holds into the
new run directory (``_qa_reuse``) before the ingest stage, so the ingest stage builds only the
other cases. Mode ``auto`` refuses to start when it would build a case that a store of the same
dataset holds but cannot supply. Mode ``partial`` builds those cases. With
``--reuse never`` it builds every case and says what that costs. The decision happens once for a
run directory and the manifest keeps it under ``reuse``. A resume loads the cases that the first
launch did not finish and does not decide again.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from . import _qa_catalog, _qa_reuse, _qa_store

KEY: Final = "reuse"
AUTO: Final = "auto"
NEVER: Final = "never"
PARTIAL: Final = "partial"
SKIPPED: Final = "skipped"
MIXED: Final = "mixed"
MODES: Final = (AUTO, NEVER, PARTIAL)
BANNER: Final = "!" * 78
REFUSED_EXIT: Final = 20
TINY_CASES: Final = 10
TINY_USD: Final = 1.0
TINY_HOURS: Final = 0.25
FRESH_NOTE: Final = "No finished store of this dataset exists: building every case fresh."
UNREADABLE_FRESH_NOTE: Final = (
    "No readable finished store of this dataset exists: building every case fresh. "
    "An unreadable store may hold this dataset."
)
_SECONDS_PER_HOUR: Final = 3600
_LISTED_CASES: Final = 10

Usd = Callable[[Collection[str]], "list[float] | None"]
Say = Callable[[str], None]


class ReuseStopped(Exception):
    """A case cannot load from a finished store. The message is safe to print."""


class NearMatchRefused(Exception):
    """A store of the same dataset holds cases that the run would build again. ``lines`` is the text."""

    def __init__(self, lines: Sequence[str]) -> None:
        super().__init__("\n".join(lines))
        self.lines = list(lines)


@dataclass(frozen=True, slots=True)
class View:
    """What the stores hold for the cases of a run, and what loading all of it saves.

    ``repaid`` is the cost of one build of the cases that only near stores hold. It is not part of
    ``available``, which the manifest records as the saving of loading."""

    match: _qa_catalog.Match
    stores: Path
    available: dict[str, Any]
    repaid: dict[str, Any]
    repaid_timed: bool


@dataclass(frozen=True, slots=True)
class Decision:
    """The cases that the runner still has to load, each with its sources in the order to try."""

    pending: dict[str, list[_qa_catalog.Entry]]


def open_catalog(stores: Path) -> _qa_catalog.Catalog | None:
    """The catalog of *stores*, or None when the directory holds no store."""
    catalog = _qa_catalog.scan(stores)
    return catalog if catalog.sources or catalog.unreadable else None


def saving(entries: Sequence[_qa_catalog.Entry], usd: Usd) -> dict[str, Any]:
    """What a build of *entries* costs: the summarizer calls, the USD and the ingest seconds."""
    if not entries:
        return _nothing()
    rows = [entry.ingest_row for entry in entries]
    return {
        "summarizerCalls": sum(int(row.get("summarizer_calls") or 0) for row in rows),
        "usd": usd([entry.case_id for entry in entries]),
        "ingestSeconds": round(sum(float(row.get("ingestWallS") or 0) for row in rows), 1),
    }


def _nothing() -> dict[str, Any]:
    return {"summarizerCalls": 0, "usd": [0.0, 0.0], "ingestSeconds": 0.0}


def consult(
    catalog: _qa_catalog.Catalog,
    request: Mapping[str, Any],
    case_ids: Sequence[str],
    stores: Path,
    usd: Usd,
) -> View | None:
    """Match the cases of a run with the catalog. None when no store holds any of them."""
    if not (match := catalog.match(request, case_ids)).sources:
        return None
    near = [holders[0].entry for holders in match.near.values()]
    timed = all(entry.ingest_row.get("ingestWallS") is not None for entry in near)
    return View(match, stores, saving(list(match.reusable.values()), usd), saving(near, usd), timed)


def to_build(view: View | None, mode: str) -> set[str] | None:
    """The cases that the ingest stage builds, or None when reuse changes nothing."""
    return set(view.match.missing) if view and mode != NEVER and view.match.reusable else None


def _record(entry: _qa_catalog.Entry) -> dict[str, Any]:
    return {
        "case": entry.case_id,
        "storeUser": entry.store_user,
        "source": _qa_catalog.label(entry.run_dir, entry.kind),
        "sourceManifestSha256": entry.manifest_sha256,
        "digest": entry.digest,
        "lookahead": entry.lookahead,
        "summarizerCalls": int(entry.ingest_row.get("summarizer_calls") or 0),
        "sourceMemoryVersion": entry.memory_version,
    }


def _rejected(view: View) -> list[dict[str, Any]]:
    kinds = {use.run_dir: use.kind for use in view.match.sources}
    return [
        {
            "source": _qa_catalog.label(item.source_dir, kinds[item.source_dir]),
            "reasons": item.reasons,
            "cases": item.cases,
        }
        for item in view.match.rejected
    ]


def block(view: View, mode: str) -> dict[str, Any]:
    """The manifest block of a decision, before any case loads. The saving is an estimate."""
    chosen = sorted(view.match.reusable.values(), key=lambda entry: entry.case_id)
    loading = mode != NEVER
    return {
        "mode": mode,
        "reason": None,
        "storesDir": view.stores.name,
        "requested": view.match.requested,
        "reused": [_record(entry) for entry in chosen] if loading else [],
        "built": [],
        "rejected": _rejected(view),
        "summarizerCallsCarried": 0,
        "saving": view.available if loading else _nothing(),
        **({} if loading else {"available": view.available}),
    }


def skipped(reason: str, requested: int) -> dict[str, Any]:
    """The block of a run that does no reuse, with the reason."""
    return {
        "mode": SKIPPED,
        "reason": reason,
        "requested": requested,
        "reused": [],
        "built": [],
        "rejected": [],
        "summarizerCallsCarried": 0,
        "saving": _nothing(),
    }


def _usd_text(usd: list[float] | None) -> str:
    if usd is None:
        return "USD price unknown"
    low, high = usd
    return f"USD {low:.2f}" if low == high else f"USD {low:.2f} to {high:.2f}"


def _cost_text(figures: Mapping[str, Any], *, timed: bool = True) -> str:
    hours = f"{figures['ingestSeconds'] / _SECONDS_PER_HOUR:.1f} ingest hours"
    return (
        f"{figures['summarizerCalls']:,} summarizer calls, {_usd_text(figures['usd'])}, "
        f"{hours if timed else 'an ingest time that no row records'}"
    )


def _cases(count: int) -> str:
    return f"{count} case" if count == 1 else f"{count} cases"


def _rejected_lines(rejected: Sequence[Mapping[str, Any]]) -> list[str]:
    """One line for each store. The shards of one store with the same reasons share a line."""
    groups: dict[tuple[str, tuple[str, ...]], list[Mapping[str, Any]]] = {}
    for item in rejected:
        groups.setdefault((item["source"].split("/")[0], tuple(item["reasons"])), []).append(item)
    return [
        f"Found store "
        f"{group[0]['source'] if len(group) == 1 else f'{store} ({len(group)} shards)'}: "
        f"{_cases(sum(item['cases'] for item in group))} requested, not reused: "
        f"{'. '.join(reasons)}."
        for (store, reasons), group in groups.items()
    ]


def guard_lines(view: View, mode: str) -> list[str]:
    """The text that the runner prints before any work: the coverage, the saving and the warnings."""
    match = view.match
    lines: list[str] = []
    if mode == NEVER and (match.reusable or match.near):
        lines += [
            BANNER,
            f"FRESH BUILD REQUESTED: --reuse never builds all {_cases(match.requested)} again.",
            *(
                [
                    f"Finished stores already hold {len(match.reusable)} of these cases.",
                    f"This build pays for them a second time: {_cost_text(view.available)}.",
                    "Remove --reuse never to load them instead.",
                ]
                if match.reusable
                else []
            ),
            *(
                [
                    f"Finished stores of this dataset hold {_cases(len(match.near))} of these "
                    "that they cannot supply.",
                    "This build pays for them a second time: "
                    f"{_cost_text(view.repaid, timed=view.repaid_timed)}.",
                    "Change the request to match a store to load them instead.",
                ]
                if match.near
                else []
            ),
            BANNER,
        ]
    elif match.reusable:
        verb = "loads" if match.requested == 1 else "load"
        remain = "remains" if len(match.missing) == 1 else "remain"
        lines += [
            (
                f"Reuse: {len(match.reusable)} of {_cases(match.requested)} {verb} from finished "
                f"stores (directory `{view.stores.name}`)."
            ),
            f"{'Reuse is the default. ' if mode == AUTO else ''}"
            "Pass --reuse never to build these cases again.",
            *(
                f"  {_qa_catalog.label(use.run_dir, use.kind)}: {_cases(use.reused)}"
                for use in match.sources
                if use.reused
            ),
            f"Build: {_cases(len(match.missing))} {remain} to build.",
            f"Saving: about {_cost_text(view.available)}.",
        ]
    lines += _rejected_lines(_rejected(view))
    return lines + _unreadable_lines(match.unreadable)


def _unreadable_lines(unreadable: Iterable[_qa_catalog.Unreadable]) -> list[str]:
    return [f"Unreadable store {path.name}: {reason}." for path, reason in unreadable]


def fresh_lines(catalog: _qa_catalog.Catalog | None, view: View | None) -> list[str]:
    """The note of a run that finds no store of its dataset. It lists the unreadable stores that
    *view* does not already list, because one of them may hold the dataset."""
    if not (unreadable := catalog.unreadable if catalog else ()):
        return [FRESH_NOTE]
    return [UNREADABLE_FRESH_NOTE, *([] if view else _unreadable_lines(unreadable))]


_PROFILE_WORDS: Final = {
    "mode": "write mode",
    "switches.memorySynthesisEnabled": "synthesis",
    "switches.memoryDigestPitfallEnabled": "digest pitfall check",
    "switches.memoryDedupAdjudicatorEnabled": "dedup adjudicator",
    "switches.memoryDedupAdjudicatorConfidenceBar": "dedup adjudicator confidence bar",
    "switches.memoryDedupCandidateFloor": "dedup candidate floor",
    "switches.memoryKnownFactsEnabled": "known facts",
    "switches.memoryKnownFactsK": "known facts count",
    "switches.memoryKnownFactsMaxChars": "known facts size limit",
    "switches.memoryFactQualityGateEnabled": "fact quality gate",
    "switches.digestChunkChars": "digest chunk size",
    "switches.memoryConsolidationWindowChars": "consolidation window size",
    "summarizer.provider": "summarizer provider",
    "summarizer.model": "summarizer model",
    "summarizer.protocol": "summarizer protocol",
    "embedder.provider": "embedder provider",
    "embedder.name": "embedder name",
    "embedder.onnx_sha256": "embedder model file",
    "settings.ingest": "ingest arm",
    "settings.speakers": "speaker labels",
    "settings.captions": "image captions",
    "memory.corpus": "stored corpus",
}
_MODE_WORDS: Final = {"llm": "consolidated", "raw": "raw"}


def _value_text(key: str, value: Any) -> str:
    if value is None:
        return "not set"
    if isinstance(value, bool):
        return "on" if value else "off"
    if key == "mode":
        return _MODE_WORDS.get(value, str(value))
    return f"{str(value)[:12]}..." if key.endswith("sha256") else str(value)


def _difference_text(difference: _qa_catalog.Difference) -> str:
    """A difference in plain words. A key without a name here keeps the raw text of the catalog."""
    if (word := _PROFILE_WORDS.get(difference.key)) is None:
        return difference.text()
    return (
        f"{word.capitalize()}: {_value_text(difference.key, difference.source)} in the store, "
        f"{_value_text(difference.key, difference.request)} in the request"
    )


def _reason_text(near: _qa_catalog.Near) -> str:
    return " ".join(f"{text}." for text in [*map(_difference_text, near.differences), *near.others])


def _listing(case_ids: Sequence[str]) -> str:
    shown = ", ".join(case_ids[:_LISTED_CASES])
    more = len(case_ids) - _LISTED_CASES
    return f"{shown} and {more} more" if more > 0 else shown


def _store_lines(near: Mapping[str, Sequence[_qa_catalog.Near]]) -> list[str]:
    """One line for each near store. The shards of one store with the same reasons share a line."""
    items = {item.entry.run_dir: item for holders in near.values() for item in holders}
    counts = Counter(item.entry.run_dir for holders in near.values() for item in holders)
    groups: dict[tuple[str, str], list[Path]] = {}
    for path, item in sorted(items.items()):
        parent = _qa_catalog.label(path, item.entry.kind).split("/")[0]
        groups.setdefault((parent, _reason_text(item)), []).append(path)
    lines = []
    for (parent, reason), paths in groups.items():
        kind = items[paths[0]].entry.kind
        name, verb = (
            (f"Shards of {parent} ({len(paths)} shards)", "hold")
            if len(paths) > 1
            else (
                f"{'Shard' if kind == 'shard' else 'Store'} {_qa_catalog.label(paths[0], kind)}",
                "holds",
            )
        )
        total = sum(counts[path] for path in paths)
        lines.append(f"  {name} {verb} {_cases(total)} of these. {reason}")
    return lines


def _way_out_match(near: Mapping[str, Sequence[_qa_catalog.Near]]) -> str:
    """The third way out: name the settings of the request that differ, without repeats."""
    names = dict.fromkeys(
        _PROFILE_WORDS.get(difference.key, difference.key)
        for holders in near.values()
        for item in holders
        for difference in item.differences
    )
    return (
        f"  Change the request to match a store. These settings differ: {', '.join(names)}."
        if names
        else "  Change the request to match a store, as the reasons above say."
    )


def _tiny(match: _qa_catalog.Match, hours: float | None, usd: Usd) -> bool:
    """True when the build is small enough that a refusal costs more than the build."""
    build = usd(sorted(match.missing))
    return (
        len(match.missing) < TINY_CASES
        and build is not None
        and build[1] < TINY_USD
        and hours is not None
        and hours < TINY_HOURS
    )


def refusal_lines(view: View | None, mode: str, usd: Usd) -> list[str]:
    """The text of a refusal, or an empty list when the run may build.

    Mode auto refuses when a store of the same dataset holds a case that no compatible store
    holds, unless the build is tiny. The ingest hours come from the rows of those stores. A row
    without a recorded time makes the hours unknown, and an unknown time is never tiny."""
    if mode != AUTO or view is None or not (near := view.match.near):
        return []
    match, figures, timed = view.match, view.repaid, view.repaid_timed
    if _tiny(match, figures["ingestSeconds"] / _SECONDS_PER_HOUR if timed else None, usd):
        return []
    loads = len(match.reusable)
    return [
        BANNER,
        "REFUSED: --reuse auto does not build cases that a finished store of this dataset holds.",
        *(
            [
                f"{loads} of {_cases(match.requested)} load from finished stores.",
                f"{_cases(len(match.missing))} would be built: {_listing(match.missing)}.",
            ]
            if loads
            else []
        ),
        (
            f"A fresh build would repeat {_cases(len(near))} that these stores already hold: "
            f"{_listing(list(near))}."
        ),
        "These stores cannot supply them:",
        *_store_lines(near),
        f"The stores would repay about {_cost_text(figures, timed=timed)}.",
        "Choose one way out:",
        "  --reuse never: build every case fresh on purpose. This pays for these cases again.",
        *(
            [
                f"  --reuse partial: load the {_cases(loads)} that match and build the other "
                f"{len(match.missing)}."
            ]
            if loads
            else []
        ),
        _way_out_match(near),
        BANNER,
    ]


def decide(
    run: _qa_store.RunDir, manifest: dict[str, Any], *, view: View | None, mode: str, say: Say
) -> Decision | None:
    """Record the decision of this run directory once and return the cases to load.

    A manifest that holds a block keeps it, and the cases without an ingest row still load. A run
    directory that has ingest rows and no block started without reuse, so it decides nothing."""
    if stored := manifest.get(KEY):
        return _resume(run, stored, view, say)
    if view is None or run.rows("ingest"):
        return None
    manifest[KEY] = block(view, mode)
    run.write_json("manifest.json", manifest)
    if mode == NEVER or not view.match.reusable:
        return None
    return Decision({case: view.match.candidates[case] for case in view.match.reusable})


def _resume(
    run: _qa_store.RunDir, stored: Mapping[str, Any], view: View | None, say: Say
) -> Decision | None:
    if stored["mode"] == SKIPPED:
        return None
    done = run.rows("ingest")
    wanted = [item for item in stored["reused"] if item["case"] not in done]
    loaded = sum("reusedFrom" in row for row in done.values())
    say(
        "Reuse: the first decision of this run directory stays: "
        f"{_cases(loaded)} loaded from finished stores, {len(done) - loaded} built."
        + (f" {_cases(len(wanted))} still load." if wanted else "")
    )
    if not wanted:
        return None
    pending: dict[str, list[_qa_catalog.Entry]] = {}
    for item in wanted:
        case = item["case"]
        if not view or not (entries := view.match.candidates.get(case)):
            raise ReuseStopped(
                f"case {case} loads from {item['source']} in this run directory, and no finished "
                "store holds a usable copy of it now. Give the stores with --stores-dir, or "
                "start a new run directory with --reuse never, which costs money"
            )
        pending[case] = sorted(
            entries,
            key=lambda entry: (
                _qa_catalog.label(entry.run_dir, entry.kind) != item["source"]
                or entry.manifest_sha256 != item["sourceManifestSha256"]
            ),
        )
    return Decision(pending)


def _note_refusal(record: dict[str, Any], rejected: list[dict[str, Any]], reason: str) -> None:
    source = record["source"]
    if into := next((item for item in rejected if item["source"] == source), None):
        into["cases"] += 1
        into["reasons"] = list(dict.fromkeys([*into["reasons"], reason]))
    else:
        rejected.append({"source": source, "reasons": [reason], "cases": 1})


def _refusal(
    run: _qa_store.RunDir, entry: _qa_catalog.Entry, dest: Path, *, need_gold: bool
) -> str | None:
    """Load one case from one source. The reason when the source refuses it, else None."""
    if need_gold and _qa_reuse.gold_for(entry) is None:
        return "the source holds no gold map, and this run records one"
    try:
        _qa_reuse.import_case(entry, dest, run=run)
    except _qa_reuse.ReuseRefused as exc:
        return str(exc)
    return None


def load(
    run: _qa_store.RunDir,
    manifest: dict[str, Any],
    decision: Decision,
    dest: Path,
    say: Say,
    *,
    need_gold: bool,
) -> None:
    """Copy each pending case into the run directory, trying the next source after a refusal.

    Call this after the engine made the schema and before it writes. Stop with ReuseStopped when
    every source of a case refuses it. A case that loaded before the stop stays loaded."""
    stored = manifest[KEY]
    try:
        for case, entries in sorted(decision.pending.items()):
            refusals: list[str] = []
            for entry in entries:
                if reason := _refusal(run, entry, dest, need_gold=need_gold):
                    _note_refusal(_record(entry), stored["rejected"], reason)
                    refusals.append(f"  {_qa_catalog.label(entry.run_dir, entry.kind)}: {reason}")
                    continue
                stored["reused"] = sorted(
                    [item for item in stored["reused"] if item["case"] != case] + [_record(entry)],
                    key=lambda item: item["case"],
                )
                break
            else:
                raise ReuseStopped(
                    f"case {case} cannot load from any finished store:\n"
                    + "\n".join(refusals)
                    + "\nRun again with --reuse never to build this case fresh, which costs money"
                )
    finally:
        run.write_json("manifest.json", manifest)
    say(f"Reuse: loaded {_cases(len(decision.pending))} from finished stores.")


def finish(run: _qa_store.RunDir, manifest: dict[str, Any]) -> None:
    """Rebuild what the block says about the cases from the rows of the run directory."""
    if not (stored := manifest.get(KEY)) or stored["mode"] == SKIPPED:
        return
    rows = run.rows("ingest")
    loaded = {case: row for case, row in rows.items() if "reusedFrom" in row}
    stored["reused"] = [
        {**item, "digest": loaded[item["case"]]["corpusSha256"]}
        for item in stored["reused"]
        if item["case"] in loaded
    ]
    stored["built"] = sorted(case for case in rows if case not in loaded)
    stored["summarizerCallsCarried"] = sum(
        row.get("case") in loaded for row in run.rows("summarizer_calls").values()
    )


def _total(figures: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    parts = list(figures)
    usd = [part["usd"] for part in parts]
    return {
        "summarizerCalls": sum(part["summarizerCalls"] for part in parts),
        "usd": None if None in usd else [round(sum(pair[i] for pair in usd), 4) for i in (0, 1)],
        "ingestSeconds": round(sum(part["ingestSeconds"] for part in parts), 1),
    }


def merged(blocks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The block of a joined run: the lists join, the counts add up, and the modes may differ."""
    modes = {item["mode"] for item in blocks}
    rejected: dict[str, dict[str, Any]] = {}
    for item in blocks:
        for entry in item["rejected"]:
            into = rejected.setdefault(entry["source"], {**entry, "reasons": [], "cases": 0})
            into["cases"] += entry["cases"]
            into["reasons"] = list(dict.fromkeys([*into["reasons"], *entry["reasons"]]))
    stores = {item["storesDir"] for item in blocks if "storesDir" in item}
    return {
        "mode": next(iter(modes)) if len(modes) == 1 else MIXED,
        "reason": next((item["reason"] for item in blocks if item["reason"]), None),
        **({"storesDir": next(iter(stores))} if len(stores) == 1 else {}),
        "requested": sum(item["requested"] for item in blocks),
        "reused": sorted((r for item in blocks for r in item["reused"]), key=lambda r: r["case"]),
        "built": sorted(case for item in blocks for case in item["built"]),
        "rejected": [rejected[source] for source in sorted(rejected)],
        "summarizerCallsCarried": sum(item["summarizerCallsCarried"] for item in blocks),
        "saving": _total(item["saving"] for item in blocks),
        **(
            {"available": _total(item["available"] for item in blocks if "available" in item)}
            if any("available" in item for item in blocks)
            else {}
        ),
        "shards": len(blocks),
    }
