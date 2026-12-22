"""The catalog of finished benchmark stores that a new build can reuse.

A finished store is a run directory with a ``DONE`` file and a ``manifest.json``. The catalog reads
the manifest and the ``ingest.jsonl`` of each one and lists every case that it holds. A request
manifest then asks which cases a finished store can supply and which cases need a new build.

The catalog only reads. It never writes a file under the stores directory and never opens a
database. ``_qa_reuse`` opens the databases of the sources that a match picks.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple

from . import _qa_store

# An unknown version is never reused. A release that changes what a build stores (the digest
# prompt, the schema, the stored columns) must get a new epoch here.
WRITE_PATH_EPOCHS: Final[dict[str, int]] = {
    "0.28.0": 1,
    "0.29.0": 1,
    "0.30.0": 1,
    "0.31.0": 1,
    "0.32.0": 1,
    "0.33.0": 1,
}
STORES_ENV: Final = "MEMTRUNK_BENCH_STORES"
DEFAULT_STORES: Final = "~/memtrunk-bench/stores"
_LOOKAHEAD: Final = "consolidationLookahead"
_MODES: Final = {"on": "llm", "off": "raw"}


def resolve_stores_dir(arg: str | Path | None = None) -> Path:
    """The stores directory: the argument, then the environment, then the default."""
    return Path(arg or os.environ.get(STORES_ENV) or DEFAULT_STORES).expanduser()


def profile(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The write path of a build as a flat dict. Two builds with equal profiles store the same corpus.

    A key that the manifest lacks is None. A raw build has no summarizer and no switches. So two
    raw profiles are equal. The runner writes the settings ``ingest`` and ``speakers`` only when
    they are not default. So a missing value means the default.

    The profile has no lookahead. The stored result is the same for every lookahead value.
    """
    memory, settings = manifest.get("memory") or {}, manifest.get("settings") or {}
    mode = _MODES.get(memory.get("consolidation") or "")
    llm = mode == "llm"
    embedder = memory.get("embedding_model") or {}
    summarizer = (memory.get("summarizer") or {}) if llm else {}
    switches = (memory.get("consolidation_switches") or {}) if llm else {}
    return {
        "mode": mode,
        **{f"switches.{name}": value for name, value in sorted(switches.items())},
        "summarizer.provider": summarizer.get("provider"),
        "summarizer.model": summarizer.get("model"),
        "summarizer.protocol": summarizer.get("protocol"),
        "embedder.provider": memory.get("embedding_provider"),
        "embedder.name": embedder.get("name"),
        "embedder.onnx_sha256": embedder.get("onnx_sha256"),
        "settings.ingest": settings.get("ingest", "bench"),
        "settings.speakers": settings.get("speakers", "role"),
        "settings.captions": bool(settings.get("captions")),
        "memory.corpus": memory.get("corpus"),
    }


@dataclass(frozen=True, slots=True)
class Facts:
    """What decides whether a store can supply a case to a request."""

    benchmark: str | None
    dataset_sha256: str | None
    memory_version: str | None
    profile: dict[str, Any]

    @property
    def epoch(self) -> int | None:
        return WRITE_PATH_EPOCHS.get(self.memory_version or "")

    @property
    def embedder(self) -> dict[str, Any]:
        return {
            name: self.profile.get(f"embedder.{name}")
            for name in ("provider", "name", "onnx_sha256")
        }


def facts_of(manifest: Mapping[str, Any]) -> Facts:
    return Facts(
        benchmark=manifest.get("benchmark"),
        dataset_sha256=(manifest.get("dataset") or {}).get("sha256"),
        memory_version=(manifest.get("versions") or {}).get("memtrunk-memory"),
        profile=profile(manifest),
    )


def label(run_dir: Path, kind: str) -> str:
    """The name of a source in a record: parent and name for a shard, the name for a single run."""
    return f"{run_dir.parent.name}/{run_dir.name}" if kind == "shard" else run_dir.name


@dataclass(frozen=True, slots=True)
class Source(Facts):
    """A finished run directory that holds cases."""

    run_dir: Path
    kind: Literal["shard", "single"]
    manifest_sha256: str
    db_path: Path
    cases: int
    lookahead: int


@dataclass(frozen=True, slots=True)
class Entry(Source):
    """One case of one source."""

    case_id: str
    store_user: str
    ingest_row: dict[str, Any]

    @property
    def digest(self) -> str | None:
        """The digest that the build recorded for this case. None for a build that records none."""
        return self.ingest_row.get("corpusSha256")


class Unreadable(NamedTuple):
    run_dir: Path
    reason: str


class Rejected(NamedTuple):
    source_dir: Path
    reasons: list[str]
    cases: int


@dataclass(frozen=True, slots=True)
class SourceUse:
    run_dir: Path
    kind: str
    cases: int
    reused: int


class Difference(NamedTuple):
    """One key of the write-path profile that differs between a request and a source."""

    key: str
    request: Any
    source: Any

    def text(self) -> str:
        return f"{self.key} differs: request {self.request!r}, source {self.source!r}"


class Near(NamedTuple):
    """A source of the same benchmark and dataset that cannot supply a case of the request.

    ``reasons`` is the full output of ``compatible``. For a source of the same dataset it starts
    with the ``differences`` and goes on with the reasons that name no profile key."""

    entry: Entry
    reasons: list[str]
    differences: list[Difference]

    @property
    def others(self) -> list[str]:
        return self.reasons[len(self.differences) :]


@dataclass(frozen=True, slots=True)
class Match:
    requested: int
    reusable: dict[str, Entry]
    missing: list[str]
    rejected: list[Rejected]
    sources: list[SourceUse]
    unreadable: list[Unreadable]
    candidates: dict[str, list[Entry]] = field(default_factory=dict)
    near: dict[str, list[Near]] = field(default_factory=dict)

    def summary_lines(self) -> list[str]:
        lines = [
            f"Finished stores hold {len(self.reusable)} of {self.requested} requested cases.",
            f"{len(self.missing)} cases need a new build.",
        ]
        lines += [
            f"Source {use.run_dir}: {use.kind}, {use.cases} cases, {use.reused} reused."
            for use in self.sources
        ]
        lines += [
            f"Rejected {path}: it holds {cases} of the requested cases. {'. '.join(reasons)}."
            for path, reasons, cases in self.rejected
        ]
        lines += [f"Unreadable {path}: {reason}." for path, reason in self.unreadable]
        return lines


def profile_differences(ask: Facts, have: Facts) -> list[Difference]:
    """The profile keys that differ. When the modes differ, only the mode is reported."""
    keys = (
        ["mode"]
        if ask.profile["mode"] != have.profile["mode"]
        else sorted(ask.profile.keys() | have.profile.keys())
    )
    return [
        Difference(key, ask.profile.get(key), have.profile.get(key))
        for key in keys
        if ask.profile.get(key) != have.profile.get(key)
    ]


def same_dataset(ask: Facts, have: Facts) -> bool:
    return (ask.benchmark, ask.dataset_sha256) == (have.benchmark, have.dataset_sha256)


def compatible(request: Mapping[str, Any] | Facts, source: Mapping[str, Any] | Facts) -> list[str]:
    """The reasons why *source* cannot supply cases to *request*. An empty list means it can.

    The check covers what the stored corpus depends on. The launcher, python and httpx versions,
    the reader, the judge, k, the render and the packer act after ingest, so it skips them.
    When the modes differ, only the mode is reported.
    """
    ask = request if isinstance(request, Facts) else facts_of(request)
    have = source if isinstance(source, Facts) else facts_of(source)
    reasons = [
        f"{name} differs: request {a or 'none'}, source {b or 'none'}"
        for name, a, b in (
            ("benchmark", ask.benchmark, have.benchmark),
            ("dataset sha256", ask.dataset_sha256, have.dataset_sha256),
        )
        if a != b
    ]
    reasons += [difference.text() for difference in profile_differences(ask, have)]
    for side, side_facts in (("request", ask), ("source", have)):
        if side_facts.profile["mode"] is None:
            reasons.append(f"write mode is not recorded in the {side} manifest")
        if side_facts.embedder["onnx_sha256"] is None:
            reasons.append(f"embedder onnx sha256 is not recorded in the {side} manifest")
        if side_facts.epoch is None:
            reasons.append(
                f"memtrunk-memory {side_facts.memory_version or 'unknown'} in the {side} "
                "manifest has no write-path epoch"
            )
    if None not in (ask.epoch, have.epoch) and ask.epoch != have.epoch:
        reasons.append(f"write-path epoch differs: request {ask.epoch}, source {have.epoch}")
    return reasons


@dataclass(frozen=True, slots=True)
class Catalog:
    sources: tuple[Source, ...]
    entries: tuple[Entry, ...]
    unreadable: tuple[Unreadable, ...]

    def holds_dataset(self, request_manifest: Mapping[str, Any]) -> bool:
        """True when a source has the benchmark and the dataset of the request, whatever it holds."""
        ask = facts_of(request_manifest)
        return any(same_dataset(ask, source) for source in self.sources)

    def match(self, request_manifest: Mapping[str, Any], case_ids: Collection[str]) -> Match:
        """Pick a source for each requested case. The first compatible source wins.

        A source with a recorded digest comes first, then the sorted source path. ``candidates``
        holds every compatible source of a case in that order, for a caller that must fall back.
        ``near`` lists, for each case that no compatible source holds, the sources of the same
        benchmark and dataset that hold it and cannot supply it."""
        ask = facts_of(request_manifest)
        reasons = {source.run_dir: compatible(ask, source) for source in self.sources}
        by_case: dict[str, list[Entry]] = {}
        for entry in sorted(self.entries, key=lambda e: (e.digest is None, str(e.run_dir))):
            by_case.setdefault(entry.case_id, []).append(entry)
        reusable: dict[str, Entry] = {}
        candidates: dict[str, list[Entry]] = {}
        near: dict[str, list[Near]] = {}
        overlap: dict[Path, int] = {}
        for case_id in case_ids:
            holders = by_case.get(case_id, [])
            for entry in holders:
                overlap[entry.run_dir] = overlap.get(entry.run_dir, 0) + 1
            if fit := [e for e in holders if not reasons[e.run_dir]]:
                reusable[case_id], candidates[case_id] = fit[0], fit
            elif lookalikes := [
                Near(e, reasons[e.run_dir], profile_differences(ask, e))
                for e in holders
                if same_dataset(ask, e)
            ]:
                near[case_id] = lookalikes
        reused = {
            path: sum(entry.run_dir == path for entry in reusable.values()) for path in overlap
        }
        by_path = {source.run_dir: source for source in self.sources}
        return Match(
            requested=len(case_ids),
            reusable=reusable,
            missing=[case_id for case_id in case_ids if case_id not in reusable],
            rejected=[
                Rejected(path, reasons[path], overlap[path])
                for path in sorted(overlap)
                if reasons[path]
            ],
            sources=[
                SourceUse(path, by_path[path].kind, by_path[path].cases, reused[path])
                for path in sorted(overlap)
            ],
            unreadable=list(self.unreadable),
            candidates=candidates,
            near=near,
        )


def _is_run(path: Path) -> bool:
    return (path / "DONE").is_file() and (path / "manifest.json").is_file()


def _subdirs(path: Path) -> list[Path]:
    try:
        return sorted(p for p in path.iterdir() if p.is_dir() and not p.name.startswith("."))
    except OSError:
        return []


def _run_dirs(root: Path) -> list[Path]:
    """The finished run directories at depth 0, 1 and 2 below *root*. No directory is entered below."""
    found = [root] if _is_run(root) else []
    for child in _subdirs(root):
        if _is_run(child):
            found.append(child)
        else:
            found += [grandchild for grandchild in _subdirs(child) if _is_run(grandchild)]
    return found


def _values(item: Facts, cls: type[Facts]) -> dict[str, Any]:
    """The fields of *cls* that *item* holds, so a subclass can start from its parent."""
    return {f.name: getattr(item, f.name) for f in fields(cls)}


def _read(run_dir: Path) -> tuple[Source, list[Entry]] | Unreadable:
    manifest_path, ingest_path = run_dir / "manifest.json", run_dir / "ingest.jsonl"
    try:
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw)
    except (OSError, ValueError) as exc:
        return Unreadable(run_dir, f"manifest.json cannot be read ({type(exc).__name__})")
    if not isinstance(manifest, dict):
        return Unreadable(run_dir, "manifest.json is not an object")
    if not (db_path := run_dir / "store" / "benchmark.db").is_file():
        return Unreadable(run_dir, "store/benchmark.db is missing")
    if not ingest_path.is_file():
        return Unreadable(run_dir, "ingest.jsonl is missing")
    try:
        rows = _qa_store.load_rows(ingest_path)
    except (_qa_store.StoreError, OSError) as exc:
        return Unreadable(run_dir, f"ingest.jsonl cannot be read: {exc}")
    if missing := [
        case for case, row in rows.items() if not isinstance(row.get("store_user"), str)
    ]:
        return Unreadable(run_dir, f"the ingest row of {missing[0]} names no store_user")
    source = Source(
        **_values(facts_of(manifest), Facts),
        run_dir=run_dir,
        kind="shard" if "shard" in manifest else "single",
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
        db_path=db_path,
        cases=len(rows),
        lookahead=(manifest.get("write_path") or {}).get(_LOOKAHEAD) or 1,
    )
    return source, [
        Entry(
            **_values(source, Source),
            case_id=case,
            store_user=row["store_user"],
            ingest_row=row,
        )
        for case, row in rows.items()
    ]


def scan(stores_dir: Path) -> Catalog:
    """Every finished run directory under *stores_dir*. A missing directory gives an empty catalog."""
    sources: list[Source] = []
    entries: list[Entry] = []
    unreadable: list[Unreadable] = []
    for run_dir in _run_dirs(stores_dir):
        if isinstance(read := _read(run_dir), Unreadable):
            unreadable.append(read)
        else:
            sources.append(read[0])
            entries += read[1]
    return Catalog(tuple(sources), tuple(entries), tuple(unreadable))
