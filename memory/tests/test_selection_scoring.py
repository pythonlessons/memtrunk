"""Golden parity of the selection scorer and of the feature builders, plus their edge cases.

The golden file holds seeded synthetic requests, the recipe seed of the stub artifact and golden
values for the seeded inputs. Vectors are exact in float32, and no rounding step runs on them.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from time import monotonic
from typing import Any

import pytest

from memtrunk_memory.shared import selection_artifact as art
from memtrunk_memory.shared.models import MEMORY_ROLES, MEMORY_TIERS
from memtrunk_memory.shared.selection_features import (
    candidate_meta,
    extra_columns,
    lexical_columns,
    recall_stream_columns,
)
from memtrunk_memory.shared.selection_scoring import (
    EXTRA_WIDTH,
    FEATURE_WIDTH,
    KNOWLEDGE_TYPES,
    LEXICAL_WIDTH,
    REGISTRY_SIZE,
    ROLES,
    STREAM_WIDTH,
    TIERS,
    SelectionError,
    SelectionModel,
    keep_order,
    selection_scores,
)
from tests.selection_stub import build_stub, canonical_bytes, needs_numpy, stub_pin

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "selection_golden.json").read_text())
CASES = GOLDEN["cases"]
SCORE_TOLERANCE = GOLDEN["tolerance"]
RATIO_TOLERANCE = GOLDEN["ratioTolerance"]


@pytest.fixture(scope="module")
def model() -> SelectionModel:
    stub = build_stub()
    return art.decode_artifact(canonical_bytes(stub), *stub_pin(stub))


def features_by_id(case: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {entry["id"]: entry["features"] for entry in case["pool"]}


def built_extra(case: dict[str, Any]) -> list[list[float]]:
    return extra_columns(
        case["rows"],
        case["poolIds"],
        features_by_id(case),
        query_text=case["queryText"],
        query_multihop=case["multihop"],
        query_time_window=case["timeWindow"],
    )


def built_meta(case: dict[str, Any]) -> list[Any]:
    return candidate_meta(case["rows"], case["poolIds"], features_by_id(case), now=case["now"])


def far_deadline() -> float:
    return monotonic() + 60


def test_golden_header_binds_the_stub_recipe() -> None:
    assert GOLDEN["format"] == 1
    assert GOLDEN["stubSha256"] == hashlib.sha256(canonical_bytes(build_stub())).hexdigest()
    assert GOLDEN["threshold"] == build_stub()["threshold"]
    assert SCORE_TOLERANCE == 1e-9


def test_layout_constants() -> None:
    assert (REGISTRY_SIZE, STREAM_WIDTH, LEXICAL_WIDTH, EXTRA_WIDTH) == (58, 13, 18, 31)
    assert FEATURE_WIDTH == 108


def test_enumerations_match_the_stored_vocabulary() -> None:
    assert set(TIERS) == {*MEMORY_TIERS, "other"}
    assert set(ROLES) == {
        *(r for r in MEMORY_ROLES if r != "agent_reported"),
        "agent_report",
        "other",
    }
    assert list(KNOWLEDGE_TYPES) == sorted(KNOWLEDGE_TYPES)


@pytest.mark.parametrize("index", range(len(CASES)))
def test_meta_matches_golden(index: int) -> None:
    case = CASES[index]
    assert [list(row) for row in built_meta(case)] == case["expectedMeta"]


@pytest.mark.parametrize("index", range(len(CASES)))
def test_extra_columns_match_golden(index: int) -> None:
    case = CASES[index]
    got, want = built_extra(case), case["expectedExtra"]
    assert len(got) == len(want) == len(case["rows"])
    for got_row, want_row in zip(got, want, strict=True):
        assert len(got_row) == EXTRA_WIDTH
        assert got_row == pytest.approx(want_row, abs=RATIO_TOLERANCE, rel=0)


@needs_numpy
@pytest.mark.parametrize("index", range(len(CASES)))
def test_scores_match_golden_on_the_golden_features(model: SelectionModel, index: int) -> None:
    case = CASES[index]
    scores = selection_scores(
        model,
        case["queryVector"],
        case["docVectors"],
        case["expectedMeta"],
        case["expectedExtra"],
        deadline=far_deadline(),
    )
    assert scores == pytest.approx(case["expectedScores"], abs=SCORE_TOLERANCE, rel=0)
    assert keep_order(scores, model.threshold) == case["expectedKeep"]


@needs_numpy
@pytest.mark.parametrize("index", range(len(CASES)))
def test_scores_match_golden_from_the_raw_request(model: SelectionModel, index: int) -> None:
    case = CASES[index]
    scores = selection_scores(
        model,
        case["queryVector"],
        case["docVectors"],
        built_meta(case),
        built_extra(case),
        deadline=far_deadline(),
    )
    assert scores == pytest.approx(case["expectedScores"], abs=SCORE_TOLERANCE, rel=0)
    assert keep_order(scores, model.threshold) == case["expectedKeep"]


def test_golden_keeps_some_rows_and_drops_some() -> None:
    kept = [len(case["expectedKeep"]) for case in CASES]
    sizes = [len(case["rows"]) for case in CASES]
    assert any(0 < k < n for k, n in zip(kept, sizes, strict=True))


@needs_numpy
def test_scores_are_probabilities_and_empty_input_gives_empty_output(
    model: SelectionModel,
) -> None:
    case = CASES[0]
    scores = selection_scores(
        model, case["queryVector"], case["docVectors"], case["expectedMeta"],
        case["expectedExtra"], deadline=far_deadline(),
    )  # fmt: skip
    assert all(0.0 <= p <= 1.0 for p in scores)
    assert selection_scores(model, case["queryVector"], [], [], [], deadline=far_deadline()) == []


@needs_numpy
@pytest.mark.parametrize("deadline", [0.0, -1.0, math.inf, math.nan])
def test_expired_or_invalid_deadline_raises(model: SelectionModel, deadline: float) -> None:
    case = CASES[0]
    with pytest.raises(SelectionError, match="deadline"):
        selection_scores(
            model, case["queryVector"], case["docVectors"], case["expectedMeta"],
            case["expectedExtra"], deadline=deadline,
        )  # fmt: skip


@needs_numpy
def test_scorer_refuses_malformed_inputs(model: SelectionModel) -> None:
    case = CASES[0]
    args = (case["queryVector"], case["docVectors"], case["expectedMeta"], case["expectedExtra"])
    query, docs, meta, extra = args
    bad = [
        (query[:-1], docs, meta, extra),
        (query, docs[:-1], meta, extra),
        (query, docs, meta[:-1], extra),
        (query, docs, meta, extra[:-1]),
        (query, docs, meta, [row[:-1] for row in extra]),
        (query, [[0.0] * 383, *docs[1:]], meta, extra),
        (query, docs, meta, [[math.nan, *row[1:]] for row in extra]),
        (query[:-1] + [math.inf], docs, meta, extra),
    ]
    for arguments in bad:
        with pytest.raises(SelectionError):
            selection_scores(model, *arguments, deadline=far_deadline())


def test_keep_order_sorts_by_score_then_input_order() -> None:
    assert keep_order([0.5, 0.9, 0.5, 0.2, 0.7], 0.5) == [1, 4, 0, 2]
    assert keep_order([0.1, 0.2], 0.5) == []
    assert keep_order([], 0.5) == []


def test_candidate_meta_values_and_gaps() -> None:
    rows = [
        {"id": 1, "content": "abc", "tier": "episodic", "role": "agent_reported",
         "knowledgeType": "bug", "ts": "2026-10-01T00:00:00.000Z"},
        {"id": 2, "content": None, "tier": "weird", "role": "weird", "knowledgeType": "weird"},
    ]  # fmt: skip
    features = {1: {"denseScore": 0.123456789}}
    meta = candidate_meta(rows, [9, 1], features, now="2026-10-03T00:00:00.000Z")
    assert meta[0] == (3, 172800.0, 2, 0.123457, "episodic", "agent_report", "bug")
    assert meta[1] == (0, None, None, None, "other", "other", "other")
    assert candidate_meta(rows, [1], {}, now="not a time")[0][1] is None


def test_recall_stream_columns_values() -> None:
    options = {"query_chars": 9, "query_multihop": True, "query_time_window": False}
    rows = [
        {"fusedScore": 1.0, "lexicalScore": 2.0, "lexicalRank": 1, "denseScore": 0.5,
         "denseRank": 3, "conceptRank": 2, "chunkHit": True},
        {"fusedScore": 3.0},
        {},
    ]  # fmt: skip
    first, second, third = recall_stream_columns(rows, **options)
    assert len(first) == STREAM_WIDTH
    assert first[:3] == [2.0, 1.0, 0.5]
    assert first[3] == 1.0
    assert first[4] == pytest.approx((1.0 - 2.0) / (1.0 + 1e-9))
    assert first[5:10] == [1.0, 0.25, 1.0, 1.0, 1.0]
    assert first[10:] == [math.log1p(9), 1.0, 0.0]
    assert second[:3] == [0.0, 0.0, 0.0] and second[3] == 3.0 and second[8] == 0.0
    assert third[3:5] == [0.0, 0.0]
    assert recall_stream_columns([], **options) == []


def test_lexical_columns_values() -> None:
    rows = lexical_columns("alpha beta", ["alpha beta", "gamma", ""])
    assert all(len(row) == LEXICAL_WIDTH for row in rows)
    assert rows[0][0] == 1.0 and rows[0][1] == 1.0
    assert rows[1][:3] == [0.0, 0.0, 0.0]
    assert rows[2][:3] == [0.0, 0.0, 0.0]
    assert rows[0][15] == pytest.approx(math.log1p(len("alpha beta")))
    assert lexical_columns("", ["anything"]) == [[0.0] * 15 + [0.0, 0.0, 0.0]]


def test_lexical_columns_see_code_paths_and_versions() -> None:
    query = "see src/app/core.py and my_func at v1.2.3 with `exact span` --dry-run"
    row = lexical_columns(
        query, ["the file src/app/core.py has my_func v1.2.3 exact span --dry-run"]
    )[0]
    code, has_code, path, has_path, numver, has_numver, flag_env, quoted = (
        row[6], row[7], row[8], row[9], row[10], row[11], row[12], row[13],
    )  # fmt: skip
    assert (has_code, has_path, has_numver) == (1.0, 1.0, 1.0)
    assert code == path == numver == flag_env == quoted == 1.0


def test_extra_columns_give_unpooled_rows_a_blank_stream_block() -> None:
    rows = [{"id": 5, "content": "x"}, {"id": 6, "content": "y"}]
    extra = extra_columns(
        rows,
        [5],
        {5: {"lexicalScore": 2.0}},
        query_text="x",
        query_multihop=False,
        query_time_window=False,
    )
    assert extra[0][0] == 2.0
    assert (
        extra[1][:STREAM_WIDTH]
        == extra_columns(
            [{"id": 7, "content": "y"}],
            [],
            {},
            query_text="x",
            query_multihop=False,
            query_time_window=False,
        )[0][:STREAM_WIDTH]
    )
    assert extra[1][0] == 0.0 and all(len(row) == EXTRA_WIDTH for row in extra)


@needs_numpy
def test_percent_above_mean_is_capped() -> None:
    np = pytest.importorskip("numpy")
    from memtrunk_memory.shared.selection_scoring import _relative

    logit = np.array([3.0] + [-4.0] * 29)
    block = _relative(logit, np.zeros(30))
    assert block[0, 6] == 10.0
    assert block[1, 6] > -1.0
