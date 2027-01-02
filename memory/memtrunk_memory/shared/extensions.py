"""The extension seam: how an optional add-on package plugs into ``memtrunk_memory``.

An add-on is a ``MemoryExtension``: a bag of optional hooks plus an optional *overlay root*, a
directory laid out like this package (``<overlay_root>/<subpackage>/<module>.py``) whose modules
import as ``memtrunk_memory.<subpackage>.<module>`` when the package itself has no such module.
With no add-on installed every getter below answers "nothing registered" and the package runs
exactly as shipped.

Discovery runs once, when ``memtrunk_memory`` is first imported (``install_overlay_finder``):
``MEMTRUNK_MEMORY_EXTENSIONS=module:ATTR`` names an extension explicitly, the
``memtrunk_memory.extensions`` entry-point group lists installed ones, and an importable
add-on package with a known name is picked up by name. ``MEMTRUNK_MEMORY_EXTENSIONS=off``
(or ``0``, ``false``, ``none``) turns the whole mechanism off, discovery and overlay alike.

Erase safety for hooks
----------------------

An erase can commit while a hook waits for a model call. Core cannot check a write that a hook
makes in its own transaction. A hook that stores user text there does these steps:

1. Read the source rows with ``id`` and the identity columns. Close that transaction.
2. Make the slow call with no open transaction.
3. Open the write transaction after the last slow call. Before any other statement in it, call
   ``repositories.erase_guard.require_sources(session, user_id, rows)``.
4. If it raises ``repositories.erase_guard.SourceErasedError``, roll back and store nothing.

A hook that can store a part calls ``repositories.erase_guard.surviving`` instead. It returns the
ids of the rows that remain. For captured turns (``memory_capture_turn``), call
``repositories.erase_guard.surviving_turns`` with ``(userId, id)`` pairs. A memory row of a
captured turn needs ``surviving_turns(..., hold=True)``, or it can miss the stored place of the turn.

The identity columns are ``ts``, ``role``, ``content``, ``project``, ``sessionId``,
``sessionContentId`` and ``enrichedAt``. The check compares each one that a row carries. The
``id`` alone is not enough. An older SQLite file can have given one id to two rows in turn. A file
that has no table rebuild yet can still do that.

On PostgreSQL the guard takes a shared lock of the user and never waits for that lock. With
``hold=True`` it can wait for the row lock of a sweep. On SQLite it takes the write lock. Call it
before any ``repositories.graph.upsert_entities``. Commit soon after the call, because an erase
waits for the transaction.

The hooks:

* ``after_digest``: core calls ``hook(sm, user_id=..., session_id=..., digest_id=...,
  cutoff_iso=..., limiter=...)`` after it commits the digest. The sources are the
  ``session_memory`` row ``digest_id`` and the turns that the hook reads. Set
  ``after_digest_timeout_s``, because without it the timeout is zero.
* ``inblock_dropped``: each row in ``drops`` carries ``id`` and every identity column except
  ``sessionContentId`` and ``enrichedAt``. Pass the rows as they are. A shared recall can hold
  the row of another user, so call the guard for each owner with ``row["userId"]``. Core copies
  the stored ``content`` into the row. If a selection provider changed a compared value, the
  check fails.
* ``inblock_dropped`` also has an owner of the event, the ``user_id`` of the evidence. A hook can
  store the row of another owner under this user, and the check of that owner does not see an
  erase of this user. Such a hook reads ``userId`` and ``ts`` of the ``memory_injection_event``
  row ``event_id`` before its slow call. In the write transaction it calls
  ``repositories.erase_guard.require_no_erase(session, evidence.user_id)``. Then it stores
  nothing unless that row still has both values. A session erase of its session and a project
  delete of its project remove the row in their own transaction. A user purge can remove it late.
  So the purge calls ``erase_user`` in the transaction that deletes the last event of the user.
  After that commit, a row that the hook stored before is gone, and a later check finds no event.
* ``dedup_labels``: no own check is necessary. Core checks the sources in the transaction that
  calls the hook. A write whose source is gone rolls that transaction back. A dry-run sweep does
  not roll back. It drops the claims of the erased seeds before it calls the hook. This holds
  only for writes through the session that the hook receives.

The guard covers only the race with an erase. The registered ``ErasureProvider`` still erases the
rows that exist when an erase runs. A user purge drains the tables in
``repositories.purge.PURGE_TABLES``. For other tables it calls ``before_erasure`` and then
``erase_user``. A hook checks its sources in ``memory_capture_turn``, ``session_memory`` or
``memory_injection_event``. ``erase_user`` runs in the transaction that deletes the last rows of
each of these three tables. So after that transaction commits, a check on a row that the purge
deleted fails, and each add-on row that a hook stored from such a row is gone.

A purge does not stop capture or recall. A turn, a memory or an event that a live writer adds after
the purge drained its table stays, and a hook can store a row from it. The count that the purge
returns after the drain (``PurgeReport.remaining``) shows the source row. A second purge removes
the source row and calls ``erase_user`` again.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.metadata
import importlib.util
import os
import sys
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

from .capture import CaptureExcerpt, CaptureExcerptsResult
from .dedup_label_batch import DedupLabelBatch
from .selection import SelectionProvider

if TYPE_CHECKING:
    from sqlalchemy import ColumnElement, Select
    from sqlalchemy.ext.asyncio import AsyncSession

ENV_VAR = "MEMTRUNK_MEMORY_EXTENSIONS"
ENTRY_POINT_GROUP = "memtrunk_memory.extensions"
_PRO_PACKAGE = "memtrunk_memory_pro"
_OFF_VALUES = frozenset({"off", "0", "false", "none"})
_PACKAGE = "memtrunk_memory"

DEFAULT_LABELS: tuple[str, ...] = (
    "helpful",
    "neutral",
    "harmful",
    "unnecessary",
    "stale_or_contradictory",
)

_T = TypeVar("_T")
Worker = tuple[str, Callable[[], Any], Callable[[], Awaitable[None]]]


class ErasureProvider(Protocol):
    """How an add-on erases the rows it owns, next to the rows core erases itself.

    Every method that takes a session runs in the caller's transaction and never commits. Core
    scopes each call to one owner before it calls: ``user_id`` is that owner, and a provider
    must delete only that owner's rows. ``before_erasure`` runs first, outside any transaction,
    and an exception from it aborts the erasure.

    With no registered provider, core erases only the rows it owns. A registered provider deletes
    the add-on rows that name the erased memories and events itself. When a project is deleted,
    core deletes the injection events of that project, their signals and its consolidation jobs
    after ``erase_project`` returns.

    A hook that writes after a slow call also needs the erase guard. See "Erase safety for hooks"
    in the module docstring.
    """

    async def before_erasure(self, owner_id: str) -> None: ...

    async def erase_for_memories(
        self,
        session: AsyncSession,
        *,
        user_id: str,
        memory_ids: Select[Any],
        event_ids: Select[Any],
        protected_event_ids: Select[Any] | None,
    ) -> dict[str, int]:
        """Runs before core deletes the memory and event rows that the scopes select."""

    async def erase_for_sessions(
        self, session: AsyncSession, *, user_id: str, project: str | None, session_ids: list[str]
    ) -> int: ...

    async def erase_project(
        self, session: AsyncSession, *, user_id: str, project: str | None
    ) -> int:
        """Runs before core deletes the project's memory rows. Returns the count of excerpts."""

    async def erase_user(self, session: AsyncSession, *, user_id: str) -> None:
        """Delete the rows that the add-on holds for *user_id*. A user purge calls this under the
        erase lock of the user, in the transaction that deletes the last rows of
        ``memory_capture_turn``, of ``session_memory`` and of ``memory_injection_event``, each time
        before the delete. It also calls it for a table with no row of the user. So one purge calls
        it three times, and the method must be safe to repeat. An exception rolls that transaction
        back and stops the purge with ``MemoryPurgeError``. ``repositories.principals`` calls it
        too, for a removed user and for a withdrawal of the usefulness judge consent."""


@dataclass(frozen=True, slots=True)
class InblockDrop:
    """One row that the in-block near-duplicate drop removed from a delivery.

    ``row`` is the recall row as the drop saw it, content included. ``kept_id`` is the kept row
    with the highest cosine and ``cosine`` is that value rounded to six places."""

    row: Mapping[str, Any]
    kept_id: int
    cosine: float


@dataclass(frozen=True, slots=True, kw_only=True)
class InblockDropEvidence:
    """What an ``inblock_dropped`` hook receives, once the injection event is stored.

    ``event_id`` is the ``memory_injection_event`` row that holds the content-free record in its
    ``inblockDedup`` column. ``drops`` is never empty and follows drop order. The rows hold user
    content: a hook that stores any of it applies its own consent gate. It also follows "Erase
    safety for hooks" in the module docstring."""

    event_id: int
    user_id: str
    session_id: str
    project: str | None
    threshold: float
    drops: tuple[InblockDrop, ...]


class _NoErasure:
    async def before_erasure(self, owner_id: str) -> None:
        return None

    async def erase_for_memories(
        self,
        session: AsyncSession,
        *,
        user_id: str,
        memory_ids: Select[Any],
        event_ids: Select[Any],
        protected_event_ids: Select[Any] | None,
    ) -> dict[str, int]:
        return {}

    async def erase_for_sessions(
        self, session: AsyncSession, *, user_id: str, project: str | None, session_ids: list[str]
    ) -> int:
        return 0

    async def erase_project(
        self, session: AsyncSession, *, user_id: str, project: str | None
    ) -> int:
        return 0

    async def erase_user(self, session: AsyncSession, *, user_id: str) -> None:
        return None


@dataclass(frozen=True, slots=True, kw_only=True)
class KnobRegistration:
    """Extra admin knobs: their ``defaults``, the ``setting_keys`` the settings view shows and the
    optional ``derived_writes`` that returns more raw rows to store with a knob update."""

    defaults: Mapping[str, Any] = field(default_factory=dict)
    setting_keys: tuple[str, ...] = ()
    derived_writes: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None

    def __post_init__(self) -> None:
        if hidden := sorted(set(self.defaults) - set(self.setting_keys)):
            raise ValueError(f"knob defaults without a setting key: {hidden}")


@dataclass(frozen=True, slots=True, kw_only=True)
class MemoryExtension:
    overlay_root: Path | None = None
    # Runs after a digest commits. A hook that stores user text follows "Erase safety for hooks"
    # in the module docstring. It runs in a send scope, so see the send rule at ``dedup_labels``.
    after_digest: Callable[..., Awaitable[Any]] | None = None
    after_digest_timeout_s: Callable[[], float] | None = None
    workers: tuple[Worker, ...] = ()
    selection: SelectionProvider | None = None
    erasure: ErasureProvider | None = None
    # Returns a predicate over SessionMemory that is true for every row the retention sweep must
    # keep. It joins the expiry clause as one conjunct and runs once per sweep batch, so write it
    # as a correlated EXISTS over an indexed key. It never limits erasure: a purge or a project
    # delete removes a held row too. Only the hold of the first registered add-on applies. The
    # sweep ignores the hold of a second add-on without a warning.
    retention_hold: Callable[[], ColumnElement[bool]] | None = None
    # Returns a predicate over MemoryCaptureTurn that is true for a turn whose new memory row
    # ``retention_hold`` would keep. Enrichment skips an old turn with no row when the sweep would
    # delete the new row again. It does not skip a turn for which this predicate is true or NULL.
    # None says that the hold keeps only rows that exist. Set the field when the hold can keep a row
    # that does not exist yet, such as each row of one user, or a row by a column that is NULL in a
    # new row. Only the field of the extension whose ``retention_hold`` applies counts. In a
    # subquery over SessionMemory use an alias, because the backlog query joins that table. Without
    # an alias that query raises, and enrichment selects no turn at all. A backlog cursor finds a
    # turn that the predicate starts to cover at its next full search.
    retention_hold_turns: Callable[[], ColumnElement[bool]] | None = None
    # Returns a predicate over MemoryInjectionEvent, true or NULL for each event that the age sweep
    # must keep with its signals and recall query, or None when nothing is held. Asked once per tick
    # with no timeout. After an exception, that tick deletes no event or recall query. It never
    # limits erasure. A principal delete or prune keeps events, so hold none of a removed person.
    # Use an indexed EXISTS: it runs in each batch. The first add-on that sets this field counts.
    event_retention_hold: Callable[[], Awaitable[ColumnElement[bool] | None]] | None = None
    # Receives the rows that the in-block drop removed from one delivery, after the injection
    # event commits. It runs off the request path and best-effort: core logs an exception from it
    # and goes on. Core calls it only when at least one row was dropped. Core sets no timeout, so
    # a slow hook holds only its own background task. Each ``InblockDrop.row`` is the live recall
    # row dict, so the hook must not change it. A hook that stores user text follows "Erase safety
    # for hooks" in the module docstring.
    inblock_dropped: Callable[[InblockDropEvidence], Awaitable[None]] | None = None
    # Receives the claims of one dedup adjudication run with their verdicts. Core calls it inside
    # the transaction of the write that the verdicts decided, in a savepoint of that session, and
    # never commits. Core logs an exception from it, rolls the savepoint back and goes on, so an
    # error of a hook can neither change a verdict action nor fail the write. The hook is not
    # called for a claim with no model answer, or for an ingest that applies its plan with no
    # session. Core calls it in a send scope (``shared/send_gate.py``). So in a digest job, a
    # mining stage, a report stage and the duplicate sweep, a request of the hook through the
    # async model clients of this package reads the memory state first. After a refused request core
    # does not commit that write. A hook in a send scope sends through the async client wrappers.
    # A synchronous call of the package's remote embedder or reranker client on the event loop is
    # refused there, also with memory on. A hook that is off must return at once, because core
    # builds the batch before it knows. Core sets no timeout, so a slow hook delays the write. A
    # hook that catches its own database error inside the savepoint can leave the session aborted.
    # Let such an exception reach core, which rolls the savepoint back.
    dedup_labels: Callable[[AsyncSession, DedupLabelBatch], Awaitable[None]] | None = None
    capture_excerpts: (
        Callable[[Sequence[CaptureExcerpt]], Awaitable[CaptureExcerptsResult]] | None
    ) = None
    admit_claim_run: Callable[..., Awaitable[bool]] | None = None
    knobs: KnobRegistration | None = None
    # A validator must not put a setting value in its exception message: the message propagates
    # at service boot.
    config_validators: tuple[Callable[[], None], ...] = ()
    admin_operations: Callable[[Callable[..., Any]], Iterable[Any]] | None = None
    prepare_candidate: Callable[..., Any] | None = None
    api_exports: Callable[[], dict[str, Any]] | None = None
    service_routes: Callable[[Any], None] | None = None
    labels: tuple[str, ...] = DEFAULT_LABELS


_registered: list[MemoryExtension] = []
_loaded = False


def extensions_disabled() -> bool:
    return os.environ.get(ENV_VAR, "").strip().lower() in _OFF_VALUES


def register_extension(extension: MemoryExtension) -> None:
    if not any(known is extension for known in _registered):
        _registered.append(extension)


def _active() -> list[MemoryExtension]:
    return [] if extensions_disabled() else _registered


def _load_spec(spec: str) -> MemoryExtension:
    module_name, _, attr = spec.partition(":")
    if not module_name or not attr:
        raise ValueError(f"{ENV_VAR} must be 'off' or 'module:ATTR', got {spec!r}")
    return getattr(importlib.import_module(module_name), attr)


def ensure_extensions_loaded() -> None:
    """Discover and register every available extension, once; a no-op while disabled."""
    global _loaded
    if _loaded or extensions_disabled():
        return
    _loaded = True
    if spec := os.environ.get(ENV_VAR, "").strip():
        register_extension(_load_spec(spec))
    for entry_point in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP):
        register_extension(entry_point.load())
    if importlib.util.find_spec(_PRO_PACKAGE) is not None:
        # A package imported before memtrunk_memory is still mid-import here and registers itself
        # once it finishes, so a missing EXTENSION is not an error.
        pro = importlib.import_module(_PRO_PACKAGE)
        if (extension := getattr(pro, "EXTENSION", None)) is not None:
            register_extension(extension)


class _OverlayFinder(importlib.abc.MetaPathFinder):
    """Serves ``memtrunk_memory.<subpackage>.<module>`` from a registered overlay root.

    Appended after the regular finders, so a module the package itself ships always wins and an
    overlay only fills in names the package does not have."""

    def find_spec(
        self, fullname: str, path: Any = None, target: Any = None
    ) -> importlib.machinery.ModuleSpec | None:
        if extensions_disabled() or not fullname.startswith(f"{_PACKAGE}."):
            return None
        match fullname.split("."):
            case [_, subpackage, module]:
                for extension in _registered:
                    if extension.overlay_root is None:
                        continue
                    candidate = extension.overlay_root / subpackage / f"{module}.py"
                    if candidate.is_file():
                        return importlib.util.spec_from_file_location(fullname, candidate)
        return None


def install_overlay_finder() -> None:
    if not any(isinstance(finder, _OverlayFinder) for finder in sys.meta_path):
        sys.meta_path.append(_OverlayFinder())
    ensure_extensions_loaded()


def _first(values: Iterable[_T | None]) -> _T | None:
    return next((value for value in values if value is not None), None)


def get_after_digest() -> Callable[..., Awaitable[Any]] | None:
    return _first(e.after_digest for e in _active())


def get_after_digest_timeout_s() -> Callable[[], float] | None:
    return _first(e.after_digest_timeout_s for e in _active())


def get_workers() -> tuple[Worker, ...]:
    return tuple(worker for e in _active() for worker in e.workers)


def get_selection() -> SelectionProvider | None:
    return _first(e.selection for e in _active())


def get_erasure() -> ErasureProvider | None:
    return _first(e.erasure for e in _active())


def erasure_provider() -> ErasureProvider:
    """The registered provider, else one that erases nothing."""
    return get_erasure() or _NoErasure()


def get_retention_hold() -> Callable[[], ColumnElement[bool]] | None:
    return _first(e.retention_hold for e in _active())


def get_retention_hold_turns() -> Callable[[], ColumnElement[bool]] | None:
    """The ``retention_hold_turns`` of the extension whose ``retention_hold`` applies."""
    return next((e.retention_hold_turns for e in _active() if e.retention_hold is not None), None)


def get_event_retention_hold() -> Callable[[], Awaitable[ColumnElement[bool] | None]] | None:
    return _first(e.event_retention_hold for e in _active())


def get_inblock_dropped() -> Callable[[InblockDropEvidence], Awaitable[None]] | None:
    return _first(e.inblock_dropped for e in _active())


def get_dedup_labels() -> Callable[[AsyncSession, DedupLabelBatch], Awaitable[None]] | None:
    return _first(e.dedup_labels for e in _active())


def get_capture_excerpts() -> (
    Callable[[Sequence[CaptureExcerpt]], Awaitable[CaptureExcerptsResult]] | None
):
    return _first(e.capture_excerpts for e in _active())


def get_admit_claim_run() -> Callable[..., Awaitable[bool]] | None:
    return _first(e.admit_claim_run for e in _active())


def get_knob_defaults() -> dict[str, Any]:
    return {key: value for e in _active() if e.knobs for key, value in e.knobs.defaults.items()}


def get_setting_keys() -> tuple[str, ...]:
    return tuple(key for e in _active() if e.knobs for key in e.knobs.setting_keys)


def derived_knob_writes(updates: Mapping[str, Any]) -> dict[str, Any]:
    """The extra raw rows that the registered extensions want stored with the knob *updates*."""
    return {
        key: value
        for e in _active()
        if e.knobs and e.knobs.derived_writes
        for key, value in e.knobs.derived_writes(updates).items()
    }


def get_config_validators() -> tuple[Callable[[], None], ...]:
    return tuple(validator for e in _active() for validator in e.config_validators)


def run_config_validators() -> None:
    """Run every registered validator. The first failure propagates."""
    for validator in get_config_validators():
        validator()


def get_admin_operations(op: Callable[..., Any]) -> tuple[Any, ...]:
    return tuple(
        operation for e in _active() if e.admin_operations for operation in e.admin_operations(op)
    )


def get_prepare_candidate() -> Callable[..., Any] | None:
    return _first(e.prepare_candidate for e in _active())


def get_service_routes() -> tuple[Callable[[Any], None], ...]:
    return tuple(e.service_routes for e in _active() if e.service_routes)


def get_labels() -> tuple[str, ...]:
    return next((e.labels for e in _active()), DEFAULT_LABELS)


def _api_exports() -> dict[str, Any]:
    exports = (e.api_exports() for e in _active() if e.api_exports)
    return {name: value for group in exports for name, value in group.items()}


def registered_export_names() -> set[str]:
    return set(_api_exports())


def apply_api_exports(namespace: dict[str, Any], exported: list[str]) -> None:
    """Bind every registered extension export into *namespace* and list it in *exported*."""
    exports = _api_exports()
    namespace.update(exports)
    exported.extend(name for name in exports if name not in exported)
