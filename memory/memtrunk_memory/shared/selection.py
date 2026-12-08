"""The recall-selection seam: how an add-on decides which recalled rows reach the model.

Core recall asks one ``SelectionProvider`` at five points. ``plan`` runs before recall and may
widen it. ``select`` picks the delivery rows. ``finalize`` runs after core renders the block.
``snapshot`` builds the per-event candidate record. ``score_control`` annotates the event off the
request path. ``NoSelection`` answers "nothing selected" at every point.

This module imports nothing from another sub-package, so every layer may import it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True, slots=True, kw_only=True)
class RecallContext:
    """One request's recall result, as the provider sees it. ``rows`` is best-first."""

    rows: list[dict[str, Any]]
    pool_ids: list[Any]
    features_by_id: dict[int, dict[str, Any]]
    user_id: str
    session_id: str
    query_text: str
    raw_query: str
    question_type: str | None
    request_now: str
    effective_project: str | None
    scoped_project: str | list[str] | None


@dataclass(slots=True)
class Selection:
    """What ``select`` decided: the delivery ``rows``, the event's ``experiment`` annotation, the
    ``snapshot`` stored with the event and the per-row ``scores`` keyed by row id. ``pack_order``
    is true when ``rows`` are in the order the packer must take them. The block then lists its
    rows in that order and not by time."""

    rows: list[dict[str, Any]]
    experiment: dict[str, Any] | None = None
    snapshot: dict[str, Any] | None = None
    scores: dict[Any, float] = field(default_factory=dict)
    pack_order: bool = False


class RenderedBlock(Protocol):
    """The block core rendered. ``rendered_chars`` parallels ``rendered_ids``."""

    @property
    def text(self) -> str | None: ...

    @property
    def rendered_ids(self) -> list[int]: ...

    @property
    def rendered_chars(self) -> list[int]: ...


@dataclass(frozen=True, slots=True)
class Finalized:
    """``gate_empty`` marks a block the provider emptied on purpose, so the event reads as an
    abstain. ``access_ids`` replaces the delivery row ids in the access-count bump when not None."""

    gate_empty: bool = False
    access_ids: list[int] | None = None


class RecallPlan(Protocol):
    def recall_overrides(self) -> dict[str, Any]:
        """Extra keyword arguments for ``recall``."""


class SelectionProvider(Protocol):
    """Core guards only ``select``: a raising ``select`` leaves control's rows delivered.

    ``plan``, ``finalize`` and ``score_control`` must not raise. A raising ``plan`` or
    ``finalize`` drops the recall for that request. A raising ``score_control`` loses that
    request's event row.

    A provider may also define ``status()``. It takes no arguments and returns a small flat
    mapping for health reports. ``GET /healthz`` is open, so it shows only the part of the mapping
    that passes a filter. A key is 1 to 32 ASCII letters or digits and starts with a lowercase
    letter. A value is a ``bool``, an ``int``, ``None`` or a ``str`` of at most 64 characters. The
    report keeps at most 8 entries. Put no user data, path or key in the mapping. ``status()``
    must return fast. The report leaves it out when the call raises, runs late or returns no
    mapping. A provider without ``status()`` works as before. ``NoSelection`` and the local
    provider define it.
    """

    async def plan(self, user_id: str, session_id: str) -> RecallPlan | None: ...

    async def select(self, ctx: RecallContext, plan: Any) -> Selection | None: ...

    def finalize(
        self, ctx: RecallContext, selection: Selection, rendered: RenderedBlock
    ) -> Finalized: ...

    def snapshot(self, ctx: RecallContext) -> dict[str, Any] | None: ...

    async def score_control(
        self, experiment: dict[str, Any], ctx: RecallContext, plan: Any, snapshot: dict[str, Any]
    ) -> None: ...


class NoSelection:
    """The null provider: recall runs as plain control, and the event row carries no annotation."""

    async def plan(self, user_id: str, session_id: str) -> RecallPlan | None:
        return None

    async def select(self, ctx: RecallContext, plan: Any) -> Selection | None:
        return None

    def finalize(
        self, ctx: RecallContext, selection: Selection, rendered: RenderedBlock
    ) -> Finalized:
        return Finalized()

    def snapshot(self, ctx: RecallContext) -> dict[str, Any] | None:
        return None

    async def score_control(
        self, experiment: dict[str, Any], ctx: RecallContext, plan: Any, snapshot: dict[str, Any]
    ) -> None:
        return None

    def status(self) -> dict[str, Any]:
        return {"source": "none", "ready": False}
