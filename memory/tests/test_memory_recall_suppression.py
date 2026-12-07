"""Auto-recall suppression: stop re-surfacing memories a reader never once acted on.

The gate reads the EXISTING memory_label_stat rollup — a memory is suppressed for one
reader once it has N+ ``neutral`` labels and zero ``attributed`` ones. Default OFF (0),
where nothing queries the label store at all.

Three seams, each with its own failure mode, and each covered below:

- the RESOLVER (memory/shared/recall_suppression.py) — tri-state, so a stored 0 must read
  back as a real "off" rather than "inherit the env default", or the gate can never be
  switched off from the UI once armed;
- the FILTER inside recall() — applied BEFORE _finalize_recall rather than at the
  post-finalize seam the other row filters share, so a suppressed row frees its top-k slot
  instead of shrinking the injected block; carrying a mandatory fail-open valve, since
  strict filtering empties an otherwise non-empty result whenever every candidate is
  suppressed;
- the REQUEST PATH (memory/injection/recall_injection.py) — resolve-once-per-request,
  short-circuit to None when off (no session, no query, no allocation), fail open UNCACHED
  on a label-read error so a transient failure re-queries next request.

The repository predicate itself (threshold semantics, per-reader scoping, which scopeKinds
are read) is covered in the host application's label-stat tests, beside the table it reads.
"""

from __future__ import annotations

import types
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from tests.settings_support import reset_settings_caches
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.repositories.session_memory import insert_memories
from memtrunk_memory.clients.embedder_client import get_embedder, reset_models_for_testing
from memtrunk_memory.injection import recall_injection as inj
from memtrunk_memory.injection.loop_reading import run_hop
from memtrunk_memory.retrieval.recall import effective_recall_config_fingerprint, recall
from memtrunk_memory.shared.recall_suppression import (
    RecallSuppressionScope,
    effective_recall_suppress_min_neutral,
)

_QUERY = "postgres storage"
_LABEL_STAT = "memtrunk_memory.repositories.label_stat.suppressed_memory_ids"


@pytest.fixture(autouse=True)
def _isolate_memory_module_state(monkeypatch):
    """Force provider=fake for embedder/reranker (never touch real fastembed) and reset the
    lazy singletons around every test — mirrors the same-named fixture in the other recall
    tests. MEMORY_SESSION_VOTE off because the vote join appends rows PAST the top-k
    slice, which would make every k-slot assertion below vacuous."""
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_SESSION_VOTE", "false")
    reset_settings_caches()
    reset_models_for_testing()
    yield
    reset_models_for_testing()
    reset_settings_caches()


def _store_settings(monkeypatch, **values: Any) -> None:
    """Pin the admin server-settings snapshot every runtime_config resolver reads. Patched
    at knob_store, which runtime_config's resolvers look up at call time."""
    monkeypatch.setattr(knob_store, "knob_snapshot", lambda: dict(values))


def _req() -> types.SimpleNamespace:
    return types.SimpleNamespace(state=types.SimpleNamespace())


def _recalled_rows() -> list[dict[str, Any]]:
    """What a stubbed recall() hands back — shaped like recall's real return so the block
    builder produces a block and the loop context actually gets constructed."""
    return [
        {
            "id": 1,
            "sessionId": "s1",
            "ts": "2026-07-10T09:00:00.000Z",
            "role": "user",
            "content": "How do I deploy the tunnel?",
            "score": 0.9,
        }
    ]


async def _seed(db_session, count: int) -> list[int]:
    """*count* rows that all match _QUERY lexically and densely, each in its OWN session so
    the per-session diversity cap never binds — the pool arithmetic is what we measure."""
    embedder = get_embedder()
    rows = []
    for i in range(count):
        content = f"{_QUERY} note number {i}"
        rows.append(
            {
                "sessionContentId": i + 1,
                "userId": "u1",
                "sessionId": f"s{i}",
                "ts": f"2026-07-11T00:{i:02d}:00.000Z",
                "role": "user",
                "content": content,
                "embedding": embedder.embed_documents([content])[0],
                "importance": None,
                "concepts": None,
                "enrichedAt": "2026-07-11T00:00:00.000Z",
            }
        )
    assigned = await insert_memories(db_session, rows)
    await db_session.commit()
    return assigned


# ─── the scope object ─────────────────────────────────────────────────────────


def test_an_int_row_id_matches_its_text_scope_key():
    """scopeKey is the memory id AS TEXT (the label table's column is a String), while a
    recalled row carries the id in its native int column type. is_suppressed bridges the
    two; an == comparison without the coercion would silently never match anything."""
    scope = RecallSuppressionScope(frozenset({"42"}))

    assert scope.is_suppressed(42)
    assert scope.is_suppressed("42")
    assert not scope.is_suppressed(43)


def test_an_empty_scope_suppresses_nothing():
    scope = RecallSuppressionScope(frozenset())

    assert not scope.is_suppressed(1)
    assert not scope.is_suppressed("anything")


# ─── the resolver (tri-state) ─────────────────────────────────────────────────


def test_an_unset_row_inherits_the_env_default(monkeypatch):
    monkeypatch.setenv("MEMORY_RECALL_SUPPRESS_MIN_NEUTRAL", "7")
    reset_settings_caches()
    _store_settings(monkeypatch)

    assert effective_recall_suppress_min_neutral() == 7


def test_a_stored_zero_survives_as_a_real_zero(monkeypatch):
    """The reason this knob resolves through optional_int_setting: 0 means "off", and
    int_setting's ``admin or env_default`` would read a deliberate 0 back as "unset" —
    making a gate that had been armed impossible to switch off again from the UI."""
    monkeypatch.setenv("MEMORY_RECALL_SUPPRESS_MIN_NEUTRAL", "7")
    reset_settings_caches()
    _store_settings(monkeypatch, memoryRecallSuppressMinNeutral=0)

    assert effective_recall_suppress_min_neutral() == 0


def test_a_stored_value_wins_over_the_env_default(monkeypatch):
    monkeypatch.setenv("MEMORY_RECALL_SUPPRESS_MIN_NEUTRAL", "7")
    reset_settings_caches()
    _store_settings(monkeypatch, memoryRecallSuppressMinNeutral=3)

    assert effective_recall_suppress_min_neutral() == 3


@pytest.mark.parametrize(("stored", "expected"), [(99_999, 1000), (-5, 0)])
def test_the_clamp_binds_an_out_of_range_stored_value(monkeypatch, stored, expected):
    """The clamp is the guard, not a preference, so it binds the admin value too — and
    lo=0 must admit 0, since that is this knob's own off switch."""
    _store_settings(monkeypatch, memoryRecallSuppressMinNeutral=stored)

    assert effective_recall_suppress_min_neutral() == expected


def test_a_malformed_stored_value_falls_back_to_the_env_default(monkeypatch):
    monkeypatch.setenv("MEMORY_RECALL_SUPPRESS_MIN_NEUTRAL", "4")
    reset_settings_caches()
    _store_settings(monkeypatch, memoryRecallSuppressMinNeutral="not-a-number")

    assert effective_recall_suppress_min_neutral() == 4


def test_the_fingerprint_carries_the_threshold(monkeypatch):
    """The injection-quality instrument groups events by configFingerprint, so two events
    scored under different suppression thresholds must not compare as one config."""
    _store_settings(monkeypatch, memoryRecallSuppressMinNeutral=3)
    armed = effective_recall_config_fingerprint()
    _store_settings(monkeypatch, memoryRecallSuppressMinNeutral=0)
    off = effective_recall_config_fingerprint()

    assert "suppressMinNeutral=3" in armed
    assert "suppressMinNeutral=0" in off
    assert armed != off


def test_the_fingerprint_carries_the_recency_weight_only_off_the_default(monkeypatch):
    """Two recalls that differ only in the recency weight rank rows differently, so they
    must not share a fingerprint. The default weight adds nothing, which keeps every stored
    default fingerprint unchanged."""
    reset_settings_caches()
    _store_settings(monkeypatch)
    baseline = effective_recall_config_fingerprint()
    _store_settings(monkeypatch, memoryRecencyWeight=0.1)
    explicit_default = effective_recall_config_fingerprint()
    _store_settings(monkeypatch, memoryRecencyWeight=0.3)
    raised = effective_recall_config_fingerprint()
    _store_settings(monkeypatch, memoryRecencyWeight=0.0)
    off = effective_recall_config_fingerprint()

    assert "recencyWeight" not in baseline
    assert explicit_default == baseline
    assert raised == f"{baseline};recencyWeight=0.3"
    assert off == f"{baseline};recencyWeight=0.0"
    assert len({baseline, raised, off}) == 3


def test_the_recency_weight_tail_follows_the_other_optional_tails(monkeypatch):
    reset_settings_caches()
    _store_settings(monkeypatch, memoryRecencyWeight=0.3, memoryRecallExcludeSubagentWorkingDays=7)
    fingerprint = effective_recall_config_fingerprint()

    assert fingerprint.endswith(";excl=sw7,dr0;recencyWeight=0.3")


def test_an_env_recency_weight_off_the_default_reaches_the_fingerprint(monkeypatch):
    monkeypatch.setenv("MEMORY_RECENCY_WEIGHT", "0.25")
    reset_settings_caches()
    _store_settings(monkeypatch)

    assert effective_recall_config_fingerprint().endswith(";recencyWeight=0.25")


# ─── the filter inside recall() ───────────────────────────────────────────────


class TestRecallFiltering:
    async def test_a_suppressed_row_is_dropped_and_frees_its_k_slot(self, db_session):
        """Placement is the point: pre-finalize a suppressed row frees its slot for the
        next-best candidate, so the caller still gets a FULL k rows. Post-finalize (where
        exclude_scope filters) the row would already have spent its slot and the injected
        block would come back one short."""
        assigned = await _seed(db_session, 5)
        unfiltered = await recall(get_memory_sessionmaker(), user_id="u1", query=_QUERY, k=3)
        assert len(unfiltered) == 3
        victim = unfiltered[0]["id"]

        got = await recall(
            get_memory_sessionmaker(),
            user_id="u1",
            query=_QUERY,
            k=3,
            suppress_scope=RecallSuppressionScope(frozenset({str(victim)})),
        )

        assert len(got) == 3, "the freed slot must be backfilled from deeper in the pool"
        assert victim not in {row["id"] for row in got}
        assert set(assigned) >= {row["id"] for row in got}

    async def test_it_returns_one_row_fewer_once_the_pool_is_only_as_deep_as_k(self, db_session):
        """The other side of the same coin: there is no next-best candidate to promote when
        the pool is exhausted, so the result legitimately shrinks."""
        await _seed(db_session, 3)
        unfiltered = await recall(get_memory_sessionmaker(), user_id="u1", query=_QUERY, k=3)
        assert len(unfiltered) == 3
        victim = unfiltered[0]["id"]

        got = await recall(
            get_memory_sessionmaker(),
            user_id="u1",
            query=_QUERY,
            k=3,
            suppress_scope=RecallSuppressionScope(frozenset({str(victim)})),
        )

        assert len(got) == 2
        assert victim not in {row["id"] for row in got}

    async def test_the_fail_open_valve_keeps_every_candidate_when_all_are_suppressed(
        self, db_session
    ):
        """The valve is not defensive padding. A shallow candidate pool makes "every
        candidate suppressed" the common case rather than the corner one, and returning
        nothing is strictly worse for the caller than returning memories that have so far
        gone unused — so the whole filter is abandoned for that call."""
        assigned = await _seed(db_session, 3)

        got = await recall(
            get_memory_sessionmaker(),
            user_id="u1",
            query=_QUERY,
            suppress_scope=RecallSuppressionScope(frozenset(str(i) for i in assigned)),
        )

        assert {row["id"] for row in got} == set(assigned)

    async def test_the_valve_does_not_fire_while_one_row_survives(self, db_session):
        """The valve triggers on EMPTY, not on "mostly suppressed" — otherwise a single
        surviving row would be discarded in favour of the suppressed ones."""
        assigned = await _seed(db_session, 3)
        survivor = assigned[-1]

        got = await recall(
            get_memory_sessionmaker(),
            user_id="u1",
            query=_QUERY,
            suppress_scope=RecallSuppressionScope(
                frozenset(str(i) for i in assigned if i != survivor)
            ),
        )

        assert {row["id"] for row in got} == {survivor}

    async def test_an_empty_scope_leaves_the_result_byte_identical(self, db_session):
        await _seed(db_session, 4)

        off = await recall(get_memory_sessionmaker(), user_id="u1", query=_QUERY)
        empty = await recall(
            get_memory_sessionmaker(),
            user_id="u1",
            query=_QUERY,
            suppress_scope=RecallSuppressionScope(frozenset()),
        )

        assert [(r["id"], r["score"]) for r in off] == [(r["id"], r["score"]) for r in empty]


# ─── the request path ─────────────────────────────────────────────────────────


class TestSuppressionScopeResolution:
    async def test_no_label_query_fires_at_the_shipped_default(self, db_engine, monkeypatch):
        """Zero hot-path work when off: below 1 the resolver returns None before
        opening a session, so an operator who never armed the gate pays one dict lookup."""
        _store_settings(monkeypatch, memoryRecallSuppressMinNeutral=0)
        spy = AsyncMock(return_value=frozenset())

        with patch(_LABEL_STAT, spy):
            scope = await inj._suppression_scope(_req(), "u1")

        assert scope is None
        spy.assert_not_awaited()

    async def test_an_armed_gate_reads_the_label_store_once_per_request(
        self, db_engine, monkeypatch
    ):
        """Cached on request.state, so the ledger replay path and every evidence hop inside
        one request share a single read."""
        _store_settings(monkeypatch, memoryRecallSuppressMinNeutral=3)
        spy = AsyncMock(return_value=frozenset({"7"}))
        request = _req()

        with patch(_LABEL_STAT, spy):
            first = await inj._suppression_scope(request, "u1")
            second = await inj._suppression_scope(request, "u1")

        assert first is second
        assert first.suppressed == frozenset({"7"})
        assert spy.await_count == 1
        assert spy.await_args.kwargs["min_neutral"] == 3

    async def test_a_label_read_failure_suppresses_nothing_and_is_not_cached(
        self, db_engine, monkeypatch
    ):
        """Fail-open: a label-store outage must never cost the reader their memories. And
        deliberately UNCACHED in that branch — caching the empty scope would pin
        "suppress nothing" for the rest of the request instead of retrying."""
        _store_settings(monkeypatch, memoryRecallSuppressMinNeutral=3)
        spy = AsyncMock(side_effect=RuntimeError("label store down"))
        request = _req()

        with patch(_LABEL_STAT, spy):
            first = await inj._suppression_scope(request, "u1")
            second = await inj._suppression_scope(request, "u1")

        assert first.suppressed == frozenset()
        assert second.suppressed == frozenset()
        assert spy.await_count == 2, "a transient failure must re-query, not stick"
        assert not hasattr(request.state, "_memory_suppress_scope")

    async def test_recall_scope_carries_the_resolved_scope(self, db_engine, monkeypatch):
        _store_settings(monkeypatch, memoryRecallSuppressMinNeutral=3)

        with patch(_LABEL_STAT, AsyncMock(return_value=frozenset({"9"}))):
            scope = await inj._recall_scope(_req(), "u1", "proj-a")

        assert scope.suppress_scope is not None
        assert scope.suppress_scope.is_suppressed(9)

    async def test_recall_scope_carries_none_when_the_gate_is_off(self, db_engine, monkeypatch):
        _store_settings(monkeypatch, memoryRecallSuppressMinNeutral=0)

        scope = await inj._recall_scope(_req(), "u1", "proj-a")

        assert scope.suppress_scope is None


class TestSuppressionReachesRecall:
    """_build_recalled_memory is the production caller; these assert what it hands down."""

    def _patches(self, module, spy):
        return (
            patch.object(module, "memory_injection_enabled", return_value=True),
            patch.object(module, "_memory_opt_in", return_value=True),
            patch.object(module, "recall", spy),
            patch.object(module, "loop_reading_enabled", return_value=True),
            patch.object(module, "loop_reading_max_hops", return_value=2),
        )

    async def _run(self, monkeypatch, *, min_neutral: int, suppressed: frozenset[str]):
        _store_settings(monkeypatch, memoryRecallSuppressMinNeutral=min_neutral)
        # Non-empty, or _build_recalled_memory short-circuits to None before it ever builds
        # the loop context the last assertion below reads.
        spy = AsyncMock(return_value=_recalled_rows())
        stack = self._patches(inj, spy)
        with patch(_LABEL_STAT, AsyncMock(return_value=suppressed)):
            for ctx in stack:
                ctx.start()
            try:
                result = await inj._build_recalled_memory(
                    _req(), lambda: "How?", "u1", None, attribution_session_id="attr-session-1"
                )
            finally:
                for ctx in stack:
                    ctx.stop()
        return spy, result

    async def test_recall_receives_no_scope_when_the_gate_is_off(self, db_engine, monkeypatch):
        spy, _ = await self._run(monkeypatch, min_neutral=0, suppressed=frozenset())

        assert spy.await_args.kwargs["suppress_scope"] is None

    async def test_recall_receives_the_resolved_scope_when_armed(self, db_engine, monkeypatch):
        spy, _ = await self._run(monkeypatch, min_neutral=3, suppressed=frozenset({"5"}))

        scope = spy.await_args.kwargs["suppress_scope"]
        assert scope is not None
        assert scope.is_suppressed(5)
        assert not scope.is_suppressed(6)

    async def test_the_hop_context_carries_the_scope(self, db_engine, monkeypatch):
        """An evidence hop re-queries mid-answer, so a context that dropped the scope would
        surface exactly the rows the eager recall suppressed."""
        _, result = await self._run(monkeypatch, min_neutral=3, suppressed=frozenset({"5"}))

        assert result is not None and result.loop is not None
        assert result.loop.suppress_scope is not None
        assert result.loop.suppress_scope.is_suppressed(5)


async def test_run_hop_forwards_the_scope_into_its_own_recall(db_engine):
    """The last link in the chain: the host's Claude pool passes loop_ctx.suppress_scope to run_hop,
    which must hand it to recall rather than dropping it on the floor."""
    spy = AsyncMock(return_value=[])
    scope = RecallSuppressionScope(frozenset({"5"}))

    with patch("memtrunk_memory.injection.loop_reading.recall", spy):
        await run_hop(
            get_memory_sessionmaker(),
            user_id="u1",
            query=_QUERY,
            project=None,
            now=None,
            seen_ids=set(),
            suppress_scope=scope,
            cross_project=False,
        )

    assert spy.await_args.kwargs["suppress_scope"] is scope
