"""Pure scorer for local recall selection.

The scorer maps one query vector, the stored vectors of the candidate rows, seven metadata values
per row and ``EXTRA_WIDTH`` text-derived numbers per row to one probability per row. It is
deterministic and does no I/O. ``numpy`` loads inside the functions that need it, so importing this
module never requires it. This module imports nothing from another sub-package.

The feature matrix has ``FEATURE_WIDTH`` columns in this order: the metadata block
(``REGISTRY_SIZE``), three query-adapter columns, ``RELATIVE_WIDTH`` columns that compare a row with
the other rows of the request, the ``STREAM_WIDTH`` recall-stream numbers, the ``LEXICAL_WIDTH``
lexical numbers and two products of the adapter probability with lexical numbers.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from math import log1p
from time import monotonic
from typing import Any, Final

from .row_class import row_class

EMBEDDING_DIM: Final = 384
MAX_CANDIDATES: Final = 200
STREAM_WIDTH: Final = 13
LEXICAL_WIDTH: Final = 18
EXTRA_WIDTH: Final = STREAM_WIDTH + LEXICAL_WIDTH
RELATIVE_WIDTH: Final = 14
MAX_NUMBER: Final = 2**53 - 1

ROLES = ("agent_report", "assistant", "doc", "fact", "other", "procedure", "summary", "user")
TIERS = (
    "agent_reported",
    "episodic",
    "knowledge",
    "other",
    "procedural",
    "semantic",
    "working",
)
ROW_CLASSES = ("agent", "distilled", "doc", "other", "raw")
KNOWLEDGE_TYPES = (
    "architecture",
    "bug",
    "constraint",
    "convention",
    "decision",
    "domain",
    "fact",
    "other",
    "pattern",
    "pitfall",
    "preference",
    "security",
    "setup",
    "workflow",
)
TIER_ROLE_PAIRS = (
    ("agent_reported", "agent_report"),
    ("episodic", "assistant"),
    ("episodic", "summary"),
    ("episodic", "user"),
    ("knowledge", "doc"),
    ("procedural", "procedure"),
    ("semantic", "fact"),
    ("working", "assistant"),
    ("working", "user"),
    ("other", "other"),
)
_ROLE_SLOT: dict[Any, int] = {value: slot for slot, value in enumerate(ROLES)}
_TIER_SLOT: dict[Any, int] = {value: slot for slot, value in enumerate(TIERS)}
_CLASS_SLOT: dict[Any, int] = {value: slot for slot, value in enumerate(ROW_CLASSES)}
_TYPE_SLOT: dict[Any, int] = {value: slot for slot, value in enumerate(KNOWLEDGE_TYPES)}
_PAIR_SLOT: dict[Any, int] = {value: slot for slot, value in enumerate(TIER_ROLE_PAIRS)}
_AGE_SLOTS = 6
_AGE_EDGE_DAYS = (1, 7, 30, 90)
_AGE_EDGE_SLOT = (0, 1, 3, 2, 4)
_AGE_UNKNOWN_SLOT = 5
_NUMERIC = 8
_ROLE_AT = _NUMERIC
_TIER_AT = _ROLE_AT + len(ROLES)
_AGE_AT = _TIER_AT + len(TIERS)
_CLASS_AT = _AGE_AT + _AGE_SLOTS
_TYPE_AT = _CLASS_AT + len(ROW_CLASSES)
_PAIR_AT = _TYPE_AT + len(KNOWLEDGE_TYPES)
REGISTRY_SIZE: Final = _PAIR_AT + len(TIER_ROLE_PAIRS)
FEATURE_WIDTH: Final = REGISTRY_SIZE + 3 + RELATIVE_WIDTH + EXTRA_WIDTH + 2

_RELATIVE_EPS = 1e-9
_PERCENT_ABOVE_MAX = 10.0
_CLIP_Z = 8.0

MetaRow = tuple[
    int | None, float | None, int | None, float | None, str | None, str | None, str | None
]


class SelectionError(ValueError):
    """A scorer or loader refusal. The message is a short reason code and never carries input."""


def check_deadline(deadline: float) -> None:
    if not (math.isfinite(deadline) and monotonic() < deadline):
        raise SelectionError("deadline")


def numpy_module() -> Any:
    import numpy as np  # noqa: PLC0415 - optional dependency (the `local` extra)

    return np


@dataclass(frozen=True, slots=True, eq=False)
class SelectionModel:
    """The query adapter, the two gated layers, the output layer and the calibrator.

    The arrays are ``numpy`` float64. ``w_mat`` is the 384 by 384 adapter matrix. The layers
    ``w1*`` and ``w2*`` are stored input by output.
    """

    threshold: float
    adapter_a: float
    adapter_b: float
    adapter_scale: float
    adapter_shift: float
    w_mat: Any
    mean: Any
    den: Any
    w1u: Any
    b1u: Any
    w1v: Any
    b1v: Any
    w2u: Any
    b2u: Any
    w2v: Any
    b2v: Any
    w_out: Any
    b_out: float
    alpha: float
    beta: float
    bias: float
    cal_a: float
    cal_b: float
    cal_blend: float
    cal_x: Any
    cal_y: Any


def _metadata_features(meta: MetaRow) -> list[float]:
    """The ``REGISTRY_SIZE`` metadata columns of one row: eight numbers, then one-hot blocks."""
    chars, age, rank, dense, tier, role, knowledge_type = meta
    x = [0.0] * REGISTRY_SIZE
    x[0] = log1p(max(chars or 0, 0))
    if age is None:
        x[_AGE_AT + _AGE_UNKNOWN_SLOT] = 1.0
    else:
        days = max(age, 0) / 86400
        x[1] = log1p(days)
        x[2] = 1.0
        x[_AGE_AT + _AGE_EDGE_SLOT[bisect_right(_AGE_EDGE_DAYS, days)]] = 1.0
    if rank is not None:
        x[3] = log1p(rank - 1)
        x[4] = 1.0
    if dense is not None:
        x[5] = float(dense)
        x[6] = 1.0
    if tier == "episodic" and (role == "user" or role == "assistant"):
        x[7] = 1.0
    x[_ROLE_AT + _ROLE_SLOT.get(role, _ROLE_SLOT["other"])] = 1.0
    x[_TIER_AT + _TIER_SLOT.get(tier, _TIER_SLOT["other"])] = 1.0
    x[_CLASS_AT + _CLASS_SLOT[row_class(tier, role)]] = 1.0
    x[_TYPE_AT + _TYPE_SLOT.get(knowledge_type, _TYPE_SLOT["other"])] = 1.0
    x[_PAIR_AT + _PAIR_SLOT.get((tier, role), _PAIR_SLOT[("other", "other")])] = 1.0
    return x


def _sigmoid(x: Any) -> Any:
    return 0.5 * (1.0 + numpy_module().tanh(0.5 * x))


def _block(x: Any) -> tuple[Any, ...]:
    """Z-score, min-max, gap to the best, gap to the third best and normalized rank (0 is best)."""
    np = numpy_module()
    n = len(x)
    xs = np.sort(x)
    third = xs[max(n - 3, 0)]
    rank = n - np.searchsorted(xs, x, side="right")
    return (
        (x - x.mean()) / (x.std() + _RELATIVE_EPS),
        (x - xs[0]) / (xs[-1] - xs[0] + _RELATIVE_EPS),
        xs[-1] - x,
        third - x,
        rank / max(n - 1, 1),
    )


def _relative(logit: Any, cos: Any) -> Any:
    """The ``RELATIVE_WIDTH`` columns that place each row among the rows of its request."""
    np = numpy_module()
    z, mm, gap1, gap3, rank = _block(logit)
    p = _sigmoid(logit)
    pct = np.clip(p / (p.mean() + _RELATIVE_EPS) - 1.0, -1.0, _PERCENT_ABOVE_MAX)
    cz, cmm, cgap1, _, crank = _block(cos)
    n = len(logit)
    return np.column_stack(
        [cos, z, mm, gap1, gap3, rank, pct, cz, cmm, cgap1, crank, np.full(n, log1p(n)),
         np.full(n, logit.max()), np.full(n, logit.std())]
    )  # fmt: skip


def _gated_layer(x: Any, w_u: Any, b_u: Any, w_v: Any, b_v: Any) -> Any:
    u, v = x @ w_u + b_u, x @ w_v + b_v
    return u * (v * _sigmoid(v))


def selection_scores(
    model: SelectionModel,
    query: Sequence[float],
    docs: Sequence[Sequence[float] | None],
    meta: Sequence[MetaRow],
    extra: Sequence[Sequence[float]],
    *,
    deadline: float,
) -> list[float]:
    """Calibrated probability per candidate row. A row with a ``None`` vector has cosine 0.

    ``extra`` holds ``EXTRA_WIDTH`` numbers per row. ``deadline`` is a ``time.monotonic`` instant.
    """
    np = numpy_module()
    n = len(docs)
    if not (
        n == len(meta) == len(extra)
        and all(doc is None or len(doc) == EMBEDDING_DIM for doc in docs)
    ):
        raise SelectionError("features")
    check_deadline(deadline)
    if not n:
        return []
    try:
        extra_arr = np.asarray(extra, dtype=np.float64)
        q_arr = np.asarray(query, dtype=np.float64)
        d_mat = np.zeros((n, EMBEDDING_DIM))
        for i, doc in enumerate(docs):
            if doc is not None:
                d_mat[i] = doc
    except (ValueError, TypeError):
        raise SelectionError("features") from None
    if not (
        extra_arr.shape == (n, EXTRA_WIDTH)
        and bool(np.isfinite(extra_arr).all())
        and float(np.abs(extra_arr).max()) <= MAX_NUMBER
        and q_arr.shape == (EMBEDDING_DIM,)
        and bool(np.isfinite(q_arr).all())
    ):
        raise SelectionError("features")
    q_norm = float(np.linalg.norm(q_arr))
    if q_norm > 0.0:
        q_u = q_arr / q_norm
        moved = q_u + model.w_mat @ q_u
        moved_norm = float(np.linalg.norm(moved))
        q_a = moved / moved_norm if moved_norm > 0.0 else np.zeros(EMBEDDING_DIM)
    else:
        q_u = q_a = np.zeros(EMBEDDING_DIM)
    d_norm = np.linalg.norm(d_mat, axis=1)
    d_ok = d_norm > 0.0
    d_u = d_mat / np.where(d_ok, d_norm, 1.0)[:, None]
    vector_present = (d_ok & (q_norm > 0.0)).astype(np.float64)
    raw_cos, cos_a = d_u @ q_u, d_u @ q_a
    logit_a = (
        model.adapter_scale * (model.adapter_a * cos_a + model.adapter_b) + model.adapter_shift
    )
    prob_a = _sigmoid(logit_a)
    stream, lexical = extra_arr[:, :STREAM_WIDTH], extra_arr[:, STREAM_WIDTH:]
    overlap = np.maximum.reduce([lexical[:, 6], lexical[:, 8], lexical[:, 10], lexical[:, 13]])
    x = np.concatenate(
        [
            np.asarray([_metadata_features(row) for row in meta], dtype=np.float64),
            np.column_stack([logit_a, prob_a, vector_present]),
            _relative(logit_a, raw_cos),
            stream,
            lexical,
            np.column_stack([prob_a * lexical[:, 2], prob_a * overlap]),
        ],
        axis=1,
    )
    check_deadline(deadline)
    z = np.clip((x - model.mean) / model.den, -_CLIP_Z, _CLIP_Z)
    h2 = _gated_layer(
        _gated_layer(z, model.w1u, model.b1u, model.w1v, model.b1v),
        model.w2u,
        model.b2u,
        model.w2v,
        model.b2v,
    )
    logit = model.alpha * logit_a + model.beta * (h2 @ model.w_out + model.b_out) + model.bias
    p_curve = _sigmoid(model.cal_a * logit + model.cal_b)
    p = (1.0 - model.cal_blend) * p_curve + model.cal_blend * np.interp(
        p_curve, model.cal_x, model.cal_y
    )
    check_deadline(deadline)
    if not bool(np.isfinite(p).all()):
        raise SelectionError("numeric")
    return [float(v) for v in np.clip(p, 0.0, 1.0).tolist()]


def keep_order(scores: Sequence[float], threshold: float) -> list[int]:
    """Indices with ``score >= threshold``, best score first, ties in input order."""
    return sorted(
        (i for i, p in enumerate(scores) if p >= threshold), key=lambda i: (-scores[i], i)
    )
