"""The in-process provider of the recall-selection seam.

The provider scores the rows that recall returned with a verified artifact and keeps the rows at or
above the artifact's threshold. In the packer mode ``score`` the kept rows stay best score first.
In the default mode ``density`` they go by probability per charged character, and the block keeps
that order. The gate alone decides how many rows reach the block. With the opt-in setting
``MEMORY_SELECTION_KEEP_FLOOR`` above 0, a short selection gets the dropped rows as a fill. The
default is 0, because rows below the threshold are not the behavior of the product. This is the
only reader of the floor. It answers only when the setting ``MEMORY_LOCAL_SELECTION`` is ``on`` and
a registered artifact file is installed. Otherwise ``local_selection_provider`` returns
``NoSelection`` and recall runs as before. ``select`` may raise. Core then delivers the rows that
recall chose.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from time import monotonic
from typing import Any, Final

from ..retrieval.query_construction import is_multi_hop_shaped
from ..retrieval.recall import current_embedder_model, fetch_owner_vectors
from ..retrieval.temporal import parse_time_window
from ..shared.platform.engine import get_memory_sessionmaker
from ..shared.platform.logs import logger
from ..shared.runtime_config import (
    effective_recall_deadline_ms,
    get_settings,
    recall_exclude_digested_raw_days,
    recall_exclude_subagent_working_days,
)
from ..shared.selection import (
    Finalized,
    NoSelection,
    RecallContext,
    RenderedBlock,
    Selection,
    SelectionProvider,
)
from ..shared.selection_artifact import (
    ENCODER_NAME,
    artifact_directory,
    installed_artifact,
    load_artifact,
)
from ..shared.selection_features import candidate_meta, extra_columns
from ..shared.selection_scoring import (
    MAX_CANDIDATES,
    SelectionError,
    SelectionModel,
    keep_order,
    selection_scores,
)
from .injection import (
    effective_injection_max_chars,
    effective_injection_max_row_chars,
    effective_selection_keep_floor,
)
from .pack_density import density_order, effective_packer_mode

POOL_SIZE: Final = 150
MIN_INJECTION_CHARS: Final = 8000
_SCORING_CAP_S = 0.75
_MARGIN_S = 0.25


def fill_to_floor(
    kept: list[dict[str, Any]], pool: Sequence[dict[str, Any]], floor: int
) -> list[dict[str, Any]]:
    """Fill a short selection up to *floor* rows with the rows that the gate dropped.

    The fill takes the dropped rows in the order of *pool*, which is the recall order, best first.
    A selection with no row stays empty, because an empty block is a decision of the gate. A
    selection of *floor* rows or more does not change."""
    if not 1 <= len(kept) < floor:
        return kept
    taken = {row["id"] for row in kept}
    return [*kept, *islice((row for row in pool if row["id"] not in taken), floor - len(kept))]


_loaded: tuple[tuple[str, int, int, int], LocalSelectionProvider | None] | None = None
_noted: set[str] = set()
_load_lock = threading.Lock()


def reset_for_testing() -> None:
    global _loaded
    _loaded = None
    _noted.clear()


def _note_once(key: str, message: str) -> None:
    if key not in _noted:
        _noted.add(key)
        logger.warn(f"[memory] local selection is off: {message}")


@dataclass(frozen=True, slots=True)
class LocalSelectionPlan:
    """``query_vector`` is filled in place by recall. An empty list means no vector was made."""

    started: float
    query_vector: list[float] = field(default_factory=list)

    def recall_overrides(self) -> dict[str, Any]:
        return {
            "pool_k": POOL_SIZE,
            "candidates_override": POOL_SIZE,
            "rerank": False,
            "query_vector_out": self.query_vector,
        }


def _scoring_deadline(started: float) -> float:
    """A monotonic instant: the recall budget that is left minus a margin, capped at 0.75 s."""
    budget_ms = effective_recall_deadline_ms()
    now = monotonic()
    if not budget_ms:
        return now + _SCORING_CAP_S
    return now + min(_SCORING_CAP_S, budget_ms / 1000 - (now - started) - _MARGIN_S)


class LocalSelectionProvider:
    def __init__(self, model: SelectionModel) -> None:
        self._model = model

    async def plan(self, user_id: str, session_id: str) -> LocalSelectionPlan | None:
        if (
            effective_injection_max_chars() < MIN_INJECTION_CHARS
            or recall_exclude_subagent_working_days() > 0
            or recall_exclude_digested_raw_days() > 0
        ):
            return None
        if (model := current_embedder_model()) is not None and model != ENCODER_NAME:
            _note_once("encoder", "the embedding model is not the one the artifact was made for")
            return None
        return LocalSelectionPlan(started=monotonic())

    async def select(self, ctx: RecallContext, plan: Any) -> Selection | None:
        rows = ctx.rows
        if (
            not isinstance(plan, LocalSelectionPlan)
            or not plan.query_vector
            or not 1 <= len(rows) <= MAX_CANDIDATES
        ):
            return None
        if current_embedder_model() != ENCODER_NAME:
            _note_once("encoder", "the embedding model is not the one the artifact was made for")
            return None
        stored = await fetch_owner_vectors(
            get_memory_sessionmaker(), user_id=ctx.user_id, ids=[row["id"] for row in rows]
        )
        if stored is None:
            return None
        meta = candidate_meta(rows, ctx.pool_ids, ctx.features_by_id, now=ctx.request_now)
        extra = extra_columns(
            rows,
            ctx.pool_ids,
            ctx.features_by_id,
            query_text=ctx.query_text,
            query_multihop=is_multi_hop_shaped(ctx.query_text),
            query_time_window=parse_time_window(ctx.query_text, now=ctx.request_now) is not None,
        )
        scores = await asyncio.to_thread(
            selection_scores,
            self._model,
            plan.query_vector,
            [stored.get(row["id"]) for row in rows],
            meta,
            extra,
            deadline=_scoring_deadline(plan.started),
        )
        probabilities = {row["id"]: p for row, p in zip(rows, scores, strict=True)}
        kept = [rows[i] for i in keep_order(scores, self._model.threshold)]
        packed = effective_packer_mode() == "density"
        if packed:
            kept = density_order(
                kept,
                probabilities,
                budget=effective_injection_max_chars(),
                row_cap=effective_injection_max_row_chars(),
            )
        return Selection(
            rows=fill_to_floor(kept, rows, effective_selection_keep_floor()),
            scores=probabilities,
            pack_order=packed,
        )

    def finalize(
        self, ctx: RecallContext, selection: Selection, rendered: RenderedBlock
    ) -> Finalized:
        # A non-empty ``scores`` shows that scoring ran, so an empty ``rows`` was a decision.
        return Finalized(
            gate_empty=not selection.rows and bool(selection.scores),
            access_ids=rendered.rendered_ids if selection.scores else None,
        )

    def snapshot(self, ctx: RecallContext) -> dict[str, Any] | None:
        return None

    async def score_control(
        self, experiment: dict[str, Any], ctx: RecallContext, plan: Any, snapshot: dict[str, Any]
    ) -> None:
        return None

    def status(self) -> dict[str, Any]:
        return {"source": "local", "ready": True}


def _provider_for(path: Path) -> LocalSelectionProvider | None:
    """The provider for the installed file. One load per file state, and a failure is final."""
    global _loaded
    info = path.stat()
    key = (str(path), info.st_size, info.st_mtime_ns, info.st_ino)
    with _load_lock:
        if _loaded is not None and _loaded[0] == key:
            return _loaded[1]
        provider: LocalSelectionProvider | None = None
        try:
            provider = LocalSelectionProvider(load_artifact(path))
        except SelectionError as exc:
            _note_once(f"load:{key}", f"the artifact did not load ({exc})")
        except OSError:
            _note_once(f"load:{key}", "the artifact file could not be read")
        _loaded = (key, provider)
        return provider


def local_selection_provider() -> SelectionProvider:
    """The in-process provider when the knob is on and a verified artifact is installed."""
    settings = get_settings()
    if settings.memory_local_selection != "on":
        return NoSelection()
    if (directory := artifact_directory(settings.memory_local_embedder_cache_dir)) is None:
        return NoSelection()
    if (path := installed_artifact(directory)) is None:
        return NoSelection()
    try:
        return _provider_for(path) or NoSelection()
    except OSError:
        return NoSelection()
