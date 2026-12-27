"""Outcome instrument v2: kept-prefix scoring, the composite owner+session+correlation
join, the mature walk-forward, the same-user different-session placebo, the separate ".v2" label
scopes, cleanup, the default-OFF writer gate and byte-identical default rendering.

Counting/arithmetic of the shared label store and the pure detector have their own files; this
file pins the v2 composition and, above all, its owner-safety and measurement-honesty edges.
"""

from __future__ import annotations

import ast
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import Request
from sqlalchemy import select

from memtrunk_memory.shared.settings import get_memory_settings
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.models import (
    MemoryInjectionEvent,
    MemoryInjectionSignal,
    MemoryLabelStat,
    SessionMemory,
)
from memtrunk_memory.repositories import injection_event
from memtrunk_memory.repositories import session_memory
from memtrunk_memory.injection import hop_render, injection, loop_reading, recall_injection
from memtrunk_memory.observability import injection_signal_worker as worker
from memtrunk_memory.repositories import label_stat, purge, recall_stat, session_erasure
from memtrunk_memory.shared import ledger_gate
from memtrunk_memory.shared.project_scope import ProjectInjectScope
from memtrunk_memory.shared.render_text import rendered_row_content
from memtrunk_memory.shared.models import MemoryCaptureTurn
from tests.capture_support import capture_turn

USER, OTHER = "u1", "u2"
_BASE = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)
_MEMORY_TEXT = "Use app/config.py to add the new setting."
_ATTRIBUTING = "I added the field to config.py as requested."
_UNRELATED = "Thanks, I will review the pull request this afternoon and merge if tests pass."
_FULL = len(rendered_row_content(_MEMORY_TEXT))
_GOLDEN = Path(__file__).parent / "fixtures" / "memory_render_golden.json"


def _ts(seconds: float = 0.0) -> str:
    return worker._iso_at(_BASE + timedelta(seconds=seconds))


def _padded(text: str, clean_length: int) -> str:
    """*text* extended with non-distinctive filler to exactly *clean_length* characters."""
    return text + " " + "x" * (clean_length - len(text) - 1)


def _event(**overrides: Any) -> MemoryInjectionEvent:
    ids = overrides.pop("renderedIds", [1])
    fields: dict[str, Any] = {
        "ts": _ts(0),
        "userId": USER,
        "sessionId": "s1",
        "correlationId": "c1",
        "project": "proj",
        "outcome": "injected",
        "rowCount": len(ids),
        "injectedChars": 10,
        "candidateIds": ids,
        "candidateScores": [0.9] * len(ids),
        "candidateDenseScores": [0.5] * len(ids),
        "renderedIds": ids,
        "renderedChars": [_FULL] * len(ids),
        "scorerVersion": 2,
        "poolIds": ids,
    }
    fields.update(overrides)
    return MemoryInjectionEvent(**fields)


def _turn(
    seconds: float,
    text: str,
    *,
    corr: str | None = "c1",
    session: str | None = "s1",
    user: str = USER,
    tool: str | None = None,
    role: str = "assistant",
) -> MemoryCaptureTurn:
    return capture_turn(
        ts=_ts(seconds),
        userId=user,
        sessionId=session,
        correlationId=corr,
        role=role,
        content=text,
        toolUses=tool,
    )


def _memory(content: str = _MEMORY_TEXT, **overrides: Any) -> SessionMemory:
    fields: dict[str, Any] = {
        "userId": USER,
        "sessionId": "s-mem",
        "ts": "2026-07-01T00:00:00.000Z",
        "role": "user",
        "content": content,
        "project": "proj",
        "tier": "semantic",
        "knowledgeType": "fact",
        "enrichedAt": "2026-07-01T00:00:01.000Z",
    }
    fields.update(overrides)
    return SessionMemory(**fields)


@pytest.fixture
def ledger_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(worker, "memory_ledger_enabled", lambda: True)


@pytest.fixture(autouse=True)
def _ledger_off_and_clean_state(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(worker, "memory_ledger_enabled", lambda: False)
    worker._reset_state()
    yield
    worker._reset_state()


async def _seed(*objects: Any) -> None:
    async with get_memory_sessionmaker()() as session:
        session.add_all(objects)
        await session.commit()


async def _seed_memory(content: str = _MEMORY_TEXT, **overrides: Any) -> int:
    row = _memory(content, **overrides)
    await _seed(row)
    return row.id


async def _score_batch() -> list[int]:
    return list(await worker._process_batch(get_memory_sessionmaker(), limit=50))


async def _labels() -> dict[tuple[str, str, str], int]:
    async with get_memory_sessionmaker()() as session:
        rows = (await session.scalars(select(MemoryLabelStat))).all()
    return {(r.scopeKind, r.scopeKey, r.label): r.count for r in rows}


async def _signals() -> list[MemoryInjectionSignal]:
    async with get_memory_sessionmaker()() as session:
        return list(
            (
                await session.scalars(
                    select(MemoryInjectionSignal).order_by(MemoryInjectionSignal.id)
                )
            )
        )


async def _events() -> dict[int, MemoryInjectionEvent]:
    async with get_memory_sessionmaker()() as session:
        return {e.id: e for e in (await session.scalars(select(MemoryInjectionEvent))).all()}


async def _scored_event(event: MemoryInjectionEvent) -> MemoryInjectionEvent:
    return (await _events())[event.id]


# ─── shared render normalizer and kept-length parity ─────────────────────────────────────


class TestRenderedCharsParallelArrays:
    """renderedChars is the kept-content length of each rendered row, parallel to renderedIds,
    excluding the truncation ellipsis — measured against the normalized (collapsed, escaped)
    text so a scorer can reproduce the exact prefix the model was shown."""

    @pytest.fixture
    def golden(self) -> list[dict[str, Any]]:
        return json.loads(_GOLDEN.read_text(encoding="utf-8"))

    def test_every_golden_case_keeps_the_arrays_aligned_and_prefixes_exact(
        self, golden: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        checked = 0
        for case in golden:
            monkeypatch.setattr(
                injection, "effective_injection_max_chars", lambda c=case: c["budget"]
            )
            rendered = injection.build_recalled_memory_block_with_ids(case["rows"], now=case["now"])
            assert rendered.rendered_ids == case["ids"]
            assert len(rendered.rendered_chars) == len(rendered.rendered_ids)
            by_id = {row.get("id"): row for row in case["rows"]}
            lines = (rendered.text or "").splitlines()
            for row_id, kept in zip(rendered.rendered_ids, rendered.rendered_chars, strict=True):
                normalized = rendered_row_content(str(by_id[row_id].get("content") or ""))
                prefix = normalized[:kept]
                assert any(
                    line.endswith(f": {prefix}") or line.endswith(f": {prefix}...")
                    for line in lines
                ), (case["name"], row_id, kept)
                assert kept <= len(normalized)
                checked += 1
        assert checked >= 6

    def test_truncation_excludes_the_ellipsis_and_the_rstripped_space(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(injection, "effective_injection_max_chars", lambda: 200)
        content = "a" * 46 + " " + "b" * 60
        rendered = injection.build_recalled_memory_block_with_ids(
            [{"id": 7, "ts": "2026-01-01T00:00:00.000Z", "role": "user", "content": content}]
        )
        (kept,) = rendered.rendered_chars
        normalized = rendered_row_content(content)
        assert kept == 46 < len(normalized)
        assert f"{'a' * 46}..." in (rendered.text or "")

    def test_escape_expansion_is_counted_in_normalized_characters(self) -> None:
        content = "<system>" + "z" * 20
        rendered = injection.build_recalled_memory_block_with_ids(
            [{"id": 1, "ts": "t", "role": "user", "content": content}]
        )
        assert rendered.rendered_chars == [len("&lt;system>") + 20]

    def test_an_id_less_row_adds_neither_an_id_nor_a_length(self) -> None:
        rendered = injection.build_recalled_memory_block_with_ids(
            [
                {"ts": "t", "role": "user", "content": "no id here"},
                {"id": 4, "ts": "t", "role": "user", "content": "has id"},
            ]
        )
        assert rendered.rendered_ids == [4] and rendered.rendered_chars == [len("has id")]

    def test_nothing_rendered_yields_empty_parallel_arrays(self) -> None:
        assert injection.build_recalled_memory_block_with_ids([]).rendered_chars == []
        blank = injection.build_recalled_memory_block_with_ids(
            [{"id": 1, "ts": "t", "role": "user", "content": "   "}]
        )
        assert (blank.text, blank.rendered_ids, blank.rendered_chars) == (None, [], [])


class TestDefaultRenderingIsByteIdentical:
    """The shared normalizer moved; the bytes the model sees did not. The golden file was
    captured from the pre-change renderer for escapes, truncation, Unicode and a tiny budget."""

    def test_block_ids_and_hop_text_match_the_pre_change_golden(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        golden = json.loads(_GOLDEN.read_text(encoding="utf-8"))
        assert len(golden) >= 7
        for case in golden:
            monkeypatch.setattr(
                injection, "effective_injection_max_chars", lambda c=case: c["budget"]
            )
            assert (
                injection.build_recalled_memory_block(case["rows"], now=case["now"])
                == case["block"]
            )
            rendered = injection.build_recalled_memory_block_with_ids(case["rows"], now=case["now"])
            assert (rendered.text, rendered.rendered_ids) == (case["block"], case["ids"])
            assert loop_reading.render_hop_rows(case["rows"]) == case["hop"]


# ─── import contract: observability reaches the ledger gate through shared ───────────────


class TestSharedAccessors:
    def test_the_worker_reads_the_ledger_gate_from_shared_not_from_injection(self) -> None:
        tree = ast.parse(Path(worker.__file__).read_text(encoding="utf-8"))
        relative = [
            (node.level, node.module or "")
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
        ]
        assert (2, "shared.ledger_gate") in relative
        assert not [r for r in relative if r[0] == 2 and r[1].split(".")[0] == "injection"]

    def test_the_injection_path_and_the_worker_share_one_gate_function(self) -> None:
        assert recall_injection.memory_ledger_enabled is ledger_gate.memory_ledger_enabled

    def test_render_helpers_have_one_shared_home(self) -> None:
        from memtrunk_memory.shared import render_text

        assert hop_render.rendered_row_content is render_text.rendered_row_content
        assert injection.rendered_row_content is render_text.rendered_row_content
        assert worker.rendered_row_content is render_text.rendered_row_content
        assert not hasattr(injection, "escape_forged_tags")


# ─── the composite (owner, session, correlation) join ────────────────────────────────────


class TestCompositeJoin:
    async def _fetch(self, event: MemoryInjectionEvent, *turns: MemoryCaptureTurn) -> Any:
        await _seed(event, *turns)
        async with get_memory_sessionmaker()() as session:
            return await worker._fetch_correlated_replies(session, [event])

    async def test_the_matching_triple_joins(self, db_engine) -> None:
        event = _event()
        got = await self._fetch(event, _turn(5, "reply one"), _turn(9, "reply two"))
        assert got[event.id].text == "reply one\n\nreply two"
        assert got[event.id].latest_ts == _ts(9)

    async def test_same_correlation_id_across_users_never_joins(self, db_engine) -> None:
        event = _event()
        assert await self._fetch(event, _turn(5, "other owner", user=OTHER)) == {}

    async def test_same_correlation_id_across_the_same_users_sessions_never_joins(
        self, db_engine
    ) -> None:
        event = _event()
        assert await self._fetch(event, _turn(5, "other session", session="s2")) == {}

    async def test_same_session_id_across_users_with_a_different_correlation_never_joins(
        self, db_engine
    ) -> None:
        event = _event()
        assert await self._fetch(event, _turn(5, "x", user=OTHER, corr="c9")) == {}

    async def test_null_correlation_never_broadens_the_join(self, db_engine) -> None:
        event = _event(correlationId=None)
        got = await self._fetch(
            event, _turn(5, "an unattributed row", corr=None), _turn(6, "another", corr="c1")
        )
        assert got == {}

    async def test_null_session_never_broadens_the_join(self, db_engine) -> None:
        event = _event(sessionId=None)
        got = await self._fetch(event, _turn(5, "a session-less row", session=None))
        assert got == {}

    async def test_a_user_role_row_never_counts_as_a_reply(self, db_engine) -> None:
        event = _event()
        assert await self._fetch(event, _turn(5, "the user's own words", role="user")) == {}

    async def test_a_forged_foreign_row_cannot_be_scored_against_an_owners_event(
        self, db_engine
    ) -> None:
        """A foreign owner's turn carrying every client-controllable label the event has
        (session id, correlation id) still cannot attribute the owner's memory."""
        memory_id = await _seed_memory()
        event = _event(renderedIds=[memory_id])
        await _seed(event, _turn(5, _ATTRIBUTING, user=OTHER))
        await _score_batch()
        stamped = await _scored_event(event)
        assert stamped.replySource == "miss" and stamped.signalsAt is not None
        assert await _signals() == [] and await _labels() == {}

    async def test_another_owners_memory_id_scores_as_no_content(self, db_engine) -> None:
        foreign_memory = await _seed_memory(userId=OTHER)
        event = _event(renderedIds=[foreign_memory])
        await _seed(event, _turn(5, _ATTRIBUTING))
        await _score_batch()
        (signal,) = await _signals()
        assert (signal.attributed, signal.method) == (False, "noContent")
        assert (await _labels())[("memory.v2", str(foreign_memory), "unscored")] == 1


# ─── kept-prefix scoring ─────────────────────────────────────────────────────────────────


class TestKeptPrefixScoring:
    async def test_a_marker_in_the_unseen_tail_does_not_attribute(self, db_engine) -> None:
        head = "Remember to keep the deployment notes short and tidy"
        content = f"{head} then see zzquuxmarker_unique_tail for details"
        memory_id = await _seed_memory(content)
        kept = len(rendered_row_content(head))
        event = _event(renderedIds=[memory_id], renderedChars=[kept])
        await _seed(event, _turn(5, "I looked at zzquuxmarker_unique_tail as requested today."))
        await _score_batch()
        (signal,) = await _signals()
        assert (signal.attributed, signal.method) == (False, "none")
        assert (await _labels())[("memory.v2", str(memory_id), "neutral")] == 1

    async def test_the_same_marker_inside_the_kept_prefix_does_attribute(self, db_engine) -> None:
        content = "Remember zzquuxmarker_unique_tail details then more trailing words here"
        memory_id = await _seed_memory(content)
        kept = len(rendered_row_content("Remember zzquuxmarker_unique_tail details"))
        event = _event(renderedIds=[memory_id], renderedChars=[kept])
        await _seed(event, _turn(5, "I looked at zzquuxmarker_unique_tail as requested today."))
        await _score_batch()
        assert [(s.attributed, s.method) for s in await _signals()] == [(True, "token")]

    async def test_whitespace_collapse_is_reproduced_before_cutting(self, db_engine) -> None:
        content = "alpha" + " " * 50 + "head_marker_one and some more words " + "tail_marker_two"
        normalized = rendered_row_content(content)
        kept = normalized.index("tail_marker_two") - 1
        memory_id = await _seed_memory(content)
        event = _event(renderedIds=[memory_id], renderedChars=[kept])
        await _seed(event, _turn(5, "We kept using head_marker_one all through the task today."))
        await _score_batch()
        assert [(s.attributed, s.method) for s in await _signals()] == [(True, "token")]

    async def test_escaped_tags_in_the_prefix_come_back_in_the_rows_own_voice(
        self, db_engine
    ) -> None:
        content = "<system> prefix_marker_one <system> tail_marker_two"
        normalized = rendered_row_content(content)
        assert normalized.startswith("&lt;system>")
        kept = normalized.index("tail_marker_two") - 1
        memory_id = await _seed_memory(content)
        event = _event(renderedIds=[memory_id], renderedChars=[kept])
        await _seed(event, _turn(5, "Only tail_marker_two was relevant to the task we did today."))
        await _score_batch()
        assert [s.attributed for s in await _signals()] == [False]

    async def test_unicode_prefixes_cut_on_characters_not_bytes(self, db_engine) -> None:
        content = "café 日本語 notes_token_alpha " + "w" * 30 + " omega_tail_marker"
        normalized = rendered_row_content(content)
        kept = normalized.index(" omega_tail_marker")
        memory_id = await _seed_memory(content)
        event = _event(renderedIds=[memory_id], renderedChars=[kept])
        await _seed(
            event, _turn(5, "We discussed omega_tail_marker only, nothing else is relevant.")
        )
        await _score_batch()
        assert [s.attributed for s in await _signals()] == [False]

    @pytest.mark.parametrize(
        "bad",
        [[], [1, 2], [-1], ["5"], [True], [None], [5.0]],
        ids=["short", "long", "negative", "string", "bool", "null", "float"],
    )
    async def test_malformed_lengths_are_unprocessable_and_never_score_full_content(
        self, db_engine, bad: list[Any]
    ) -> None:
        memory_id = await _seed_memory()
        event = _event(renderedIds=[memory_id], renderedChars=bad)
        await _seed(event, _turn(5, _ATTRIBUTING))
        await _score_batch()
        stamped = await _scored_event(event)
        assert (stamped.replySource, stamped.signalsAt is not None) == ("unprocessable", True)
        assert await _signals() == [] and await _labels() == {}

    async def test_a_v2_event_without_any_length_array_is_unprocessable(self, db_engine) -> None:
        memory_id = await _seed_memory()
        event = _event(renderedIds=[memory_id], renderedChars=None)
        await _seed(event, _turn(5, _ATTRIBUTING))
        await _score_batch()
        assert (await _scored_event(event)).replySource == "unprocessable"
        assert await _labels() == {}

    async def test_a_deleted_row_stays_unscored_not_neutral(self, db_engine) -> None:
        event = _event(renderedIds=[999_001], renderedChars=[_FULL])
        await _seed(event, _turn(5, _ATTRIBUTING))
        await _score_batch()
        (signal,) = await _signals()
        assert signal.method == "noContent"
        labels = await _labels()
        assert labels[("memory.v2", "999001", "unscored")] == 1
        assert labels[("project.v2", "proj", "unscored")] == 1
        assert not any(label == "neutral" for (_k, _s, label) in labels)

    async def test_a_zero_kept_length_is_unscored(self, db_engine) -> None:
        memory_id = await _seed_memory()
        event = _event(renderedIds=[memory_id], renderedChars=[0])
        await _seed(event, _turn(5, _ATTRIBUTING))
        await _score_batch()
        assert [s.method for s in await _signals()] == ["noContent"]

    async def test_all_five_real_scopes_are_written_under_the_v2_suffix(self, db_engine) -> None:
        memory_id = await _seed_memory()
        event = _event(renderedIds=[memory_id])
        await _seed(event, _turn(5, _ATTRIBUTING))
        await _score_batch()
        assert {kind for (kind, _k, _l) in await _labels()} == {
            "memory.v2",
            "project.v2",
            "tier.v2",
            "knowledgeType.v2",
            "ageBucket.v2",
        }


# ─── reply resolution: aggregation, walk-forward, maturity ───────────────────────────────


async def _resolve(*events_and_turns: Any) -> dict[int, worker._ResolvedReply]:
    await _seed(*events_and_turns)
    async with get_memory_sessionmaker()() as session:
        events = list((await session.scalars(select(MemoryInjectionEvent))).all())
        correlated = await worker._fetch_correlated_replies(session, events)
        return await worker._resolve_replies(session, events, correlated)


class TestAggregationAndWalkForward:
    async def test_correlated_turns_are_aggregated_not_just_the_earliest(self, db_engine) -> None:
        event = _event()
        resolved = (
            await _resolve(
                event,
                _turn(5, _padded("first turn", 120)),
                _turn(9, _padded("second turn", 120)),
            )
        )[event.id]
        assert resolved.source == "correlated"
        assert resolved.text.startswith("first turn") and "second turn" in resolved.text

    async def test_a_reply_under_200_clean_chars_walks_and_one_at_200_does_not(
        self, db_engine, ledger_on
    ) -> None:
        short_event = _event(correlationId="c-short")
        full_event = _event(correlationId="c-full", sessionId="s2", ts=_ts(0))
        resolved = await _resolve(
            short_event,
            full_event,
            _turn(5, "y" * 199, corr="c-short"),
            _turn(50, "later short", corr="c-later-1"),
            _turn(5, "y" * 200, corr="c-full", session="s2"),
            _turn(50, "later full", corr="c-later-2", session="s2"),
        )
        assert resolved[short_event.id].source == "correlatedPlusWalked"
        assert resolved[short_event.id].text.endswith("later short")
        assert resolved[full_event.id].source == "correlated"
        assert "later full" not in resolved[full_event.id].text

    async def test_a_long_tool_use_preamble_still_walks(self, db_engine, ledger_on) -> None:
        event = _event()
        resolved = (
            await _resolve(
                event,
                _turn(5, _padded("Let me read the file", 400), tool='[{"name":"Read"}]'),
                _turn(60, "the follow-up after the tool result", corr="c-later"),
            )
        )[event.id]
        assert resolved.source == "correlatedPlusWalked"
        assert resolved.text.endswith("the follow-up after the tool result")

    async def test_a_miss_with_a_late_follow_up_is_walked_only(self, db_engine, ledger_on) -> None:
        event = _event()
        resolved = (await _resolve(event, _turn(60, "only a later turn", corr="c-later")))[event.id]
        assert (resolved.source, resolved.text) == ("walkedOnly", "only a later turn")

    async def test_the_walk_is_bounded_to_900_seconds_inclusive(self, db_engine, ledger_on) -> None:
        inside, outside = (
            _event(correlationId="c-in"),
            _event(correlationId="c-out", sessionId="s2"),
        )
        resolved = await _resolve(
            inside,
            outside,
            _turn(900, "exactly at the window edge", corr="x1"),
            _turn(900.001, "one millisecond past the window", corr="x2", session="s2"),
        )
        assert resolved[inside.id].text == "exactly at the window edge"
        assert resolved[outside.id].source == "miss"

    async def test_the_walk_takes_at_most_three_later_turns(self, db_engine, ledger_on) -> None:
        event = _event()
        resolved = (
            await _resolve(event, *(_turn(10 * n, f"later-{n}", corr=f"x{n}") for n in range(1, 6)))
        )[event.id]
        assert resolved.text == "later-1\n\nlater-2\n\nlater-3"

    async def test_ledger_off_never_walks(self, db_engine) -> None:
        event = _event()
        resolved = (await _resolve(event, _turn(60, "a later turn", corr="c-later")))[event.id]
        assert (resolved.source, resolved.text) == ("miss", None)

    async def test_ledger_off_keeps_the_correlated_text_alone(self, db_engine) -> None:
        event = _event()
        resolved = (
            await _resolve(event, _turn(5, "thin", tool="[]"), _turn(60, "later", corr="c-later"))
        )[event.id]
        assert (resolved.source, resolved.text) == ("correlated", "thin")

    async def test_the_walk_uses_the_shared_ledger_accessor_once_per_batch(
        self, db_engine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = []
        monkeypatch.setattr(worker, "memory_ledger_enabled", lambda: calls.append(1) or True)
        events = [_event(correlationId=f"c{n}", sessionId=f"s{n}") for n in range(3)]
        await _resolve(*events)
        assert len(calls) == 1

    async def test_a_walk_never_crosses_into_another_owners_or_sessions_turns(
        self, db_engine, ledger_on
    ) -> None:
        event = _event()
        resolved = (
            await _resolve(
                event,
                _turn(30, "other owner same session id", user=OTHER, corr="x1"),
                _turn(31, "same owner other session", session="s-other", corr="x2"),
                _turn(32, "a user-role turn", role="user", corr="x3"),
                _turn(33, "imported row without a correlation id", corr=None),
            )
        )[event.id]
        assert resolved.source == "miss"

    async def test_an_event_without_the_full_key_is_a_miss_and_never_walks(
        self, db_engine, ledger_on
    ) -> None:
        no_session = _event(sessionId=None, correlationId="c-ns")
        no_corr = _event(correlationId=None, sessionId="s-nc")
        resolved = await _resolve(
            no_session,
            no_corr,
            _turn(30, "a later turn", corr="x1", session=None),
            _turn(30, "a later turn", corr="x2", session="s-nc"),
        )
        assert resolved[no_session.id].source == "miss"
        assert resolved[no_corr.id].source == "miss"


class TestNextEventCap:
    async def test_a_turn_at_or_after_the_next_same_session_event_is_excluded_from_the_earlier(
        self, db_engine, ledger_on
    ) -> None:
        first = _event(correlationId="c1", ts=_ts(0))
        second = _event(correlationId="c2", ts=_ts(60))
        resolved = await _resolve(
            first,
            second,
            _turn(30, "belongs to the first window", corr="x1"),
            _turn(60, "exactly at the boundary", corr="x2"),
            _turn(90, "after the next event", corr="x3"),
        )
        assert resolved[first.id].text == "belongs to the first window"
        assert resolved[second.id].text == "after the next event"

    async def test_same_timestamp_events_break_by_id_the_lower_id_has_no_window(
        self, db_engine, ledger_on
    ) -> None:
        earlier = _event(correlationId="c1", ts=_ts(0))
        later = _event(correlationId="c2", ts=_ts(0))
        resolved = await _resolve(earlier, later, _turn(30, "after both", corr="x1"))
        assert earlier.id < later.id
        assert resolved[earlier.id].source == "miss"
        assert resolved[later.id].text == "after both"

    async def test_unrelated_sessions_and_owners_do_not_cap_the_walk(
        self, db_engine, ledger_on
    ) -> None:
        event = _event(correlationId="c1")
        other_session = _event(correlationId="c2", sessionId="s-other", ts=_ts(10))
        other_owner = _event(correlationId="c3", userId=OTHER, ts=_ts(10))
        resolved = await _resolve(
            event, other_session, other_owner, _turn(30, "a later turn", corr="x1")
        )
        assert resolved[event.id].text == "a later turn"

    async def test_a_different_project_event_in_the_same_session_still_caps(
        self, db_engine, ledger_on
    ) -> None:
        event = _event(correlationId="c1", project="proj-a")
        sibling = _event(correlationId="c2", project="proj-b", ts=_ts(20))
        resolved = await _resolve(event, sibling, _turn(30, "after the sibling", corr="x1"))
        assert resolved[event.id].source == "miss"

    async def test_next_event_lookup_sql_never_returns_another_owners_rows(self, db_engine) -> None:
        mine = _event(correlationId="c1", ts=_ts(0))
        theirs = _event(correlationId="c2", userId=OTHER, ts=_ts(10))
        await _seed(mine, theirs)
        fetched: list[Any] = []
        async with get_memory_sessionmaker()() as session:
            real_execute = session.execute

            async def spy(*args: Any, **kwargs: Any) -> Any:
                rows = (await real_execute(*args, **kwargs)).all()
                fetched.extend(rows)
                return SimpleNamespace(all=lambda: rows)

            session.execute = spy
            assert (
                await injection_event.select_next_event_ts(session, [mine], horizon_ts=_ts(900))
                == {}
            )
        assert [row[0] for row in fetched] == [mine.id]

    async def test_next_event_lookup_skips_sessionless_events(self, db_engine) -> None:
        event = _event(sessionId=None)
        sibling = _event(sessionId=None, ts=_ts(10))
        await _seed(event, sibling)
        async with get_memory_sessionmaker()() as session:
            assert (
                await injection_event.select_next_event_ts(session, [event], horizon_ts=_ts(900))
                == {}
            )


class TestMaturation:
    async def test_a_young_v2_event_is_held_and_a_young_legacy_event_is_not(
        self, db_engine
    ) -> None:
        from memtrunk_memory.shared.platform.clock import now_iso

        young_v2 = _event(ts=now_iso())
        young_legacy = _event(ts=now_iso(), scorerVersion=None, renderedChars=None)
        await _seed(young_v2, young_legacy)
        scored = await _score_batch()
        events = await _events()
        assert scored == [young_legacy.id]
        assert events[young_v2.id].signalsAt is None
        assert events[young_legacy.id].signalsAt is not None

    async def test_a_join_miss_is_stamped_only_after_maturity(
        self, db_engine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        event = _event()
        await _seed(event)
        monkeypatch.setattr(worker, "_maturation_ceiling", lambda: _ts(-1))
        assert await _score_batch() == []
        assert (await _scored_event(event)).signalsAt is None
        monkeypatch.setattr(worker, "_maturation_ceiling", lambda: _ts(0))
        assert await _score_batch() == [event.id]
        stamped = await _scored_event(event)
        assert (stamped.replySource, stamped.signalsAt is not None) == ("miss", True)
        assert await _signals() == [] and await _labels() == {}

    def test_the_ceiling_is_exactly_the_walk_window_behind_now(self) -> None:
        earliest = datetime.now(UTC) - timedelta(seconds=900, milliseconds=1)
        ceiling = worker._parse_iso(worker._maturation_ceiling())
        assert ceiling is not None
        assert earliest < ceiling <= datetime.now(UTC) - timedelta(seconds=900)

    async def test_the_quarantine_of_a_v2_event_records_unprocessable(self, db_engine) -> None:
        event = _event()
        await _seed(event)
        await worker._quarantine_event(get_memory_sessionmaker(), event.id)
        stamped = await _scored_event(event)
        assert (stamped.replySource, stamped.signalsAt is not None) == ("unprocessable", True)

    async def test_the_quarantine_of_a_legacy_event_is_unchanged(self, db_engine) -> None:
        event = _event(scorerVersion=None, renderedChars=None)
        await _seed(event)
        await worker._quarantine_event(get_memory_sessionmaker(), event.id)
        stamped = await _scored_event(event)
        assert (stamped.replySource, stamped.signalsAt is not None) == (None, True)


# ─── placebo ─────────────────────────────────────────────────────────────────────────────


def _candidate(
    text_length: int, *, session: str = "s-other", corr: str = "c-p", seconds: float = -3600
) -> worker._PlaceboCandidate:
    return worker._PlaceboCandidate(
        session_id=session, correlation_id=corr, text="p" * text_length, ts=_ts(seconds)
    )


def _pick(candidates: list[worker._PlaceboCandidate], *, session: str | None = "s1") -> Any:
    return worker._select_placebo(
        candidates,
        session_id=session,
        reply_length=100,
        window_start=_ts(-7 * 86400),
        window_end=_ts(0),
    )


class TestPlaceboSelection:
    def test_only_a_different_session_inside_the_window_within_20_percent_qualifies(self) -> None:
        winner = _candidate(110, corr="c-ok")
        candidates = [
            _candidate(100, session="s1", corr="same-session"),
            _candidate(100, seconds=-8 * 86400, corr="too-old"),
            _candidate(100, seconds=1, corr="after-the-event"),
            _candidate(79, corr="too-short"),
            _candidate(121, corr="too-long"),
            winner,
        ]
        assert _pick(candidates) is winner

    def test_the_length_bounds_are_inclusive_at_exactly_20_percent(self) -> None:
        assert _pick([_candidate(80)]) is not None
        assert _pick([_candidate(120)]) is not None

    def test_a_candidate_just_outside_20_percent_never_qualifies(self) -> None:
        assert _pick([_candidate(79)]) is None
        assert _pick([_candidate(121)]) is None

    def test_nothing_eligible_is_none_not_a_fallback(self) -> None:
        assert _pick([_candidate(100, session="s1")]) is None
        assert _pick([]) is None

    def test_a_sessionless_reference_event_never_matches_a_candidate_by_accident(self) -> None:
        assert _pick([_candidate(100)], session=None) is not None

    def test_nearest_length_then_newest_then_correlation_id_is_a_stable_total_order(self) -> None:
        nearest = _candidate(100, corr="z", seconds=-9000)
        newer = _candidate(99, corr="m", seconds=-100)
        older = _candidate(99, corr="a", seconds=-5000)
        by_id_a = _candidate(98, corr="a", seconds=-100)
        by_id_b = _candidate(98, corr="b", seconds=-100)
        by_session = _candidate(98, corr="b", seconds=-100, session="s-zz")
        assert _pick([older, newer, nearest]) is nearest
        assert _pick([older, newer]) is newer
        tied = [by_session, by_id_b, by_id_a]
        for ordering in (tied, tied[::-1], tied[1:] + tied[:1]):
            assert _pick(ordering) is by_id_a
        assert _pick([by_id_b, by_session]) is by_id_b


class TestPlaceboPool:
    async def test_the_pool_is_owner_session_and_window_scoped_in_sql(self, db_engine) -> None:
        event = _event()
        await _seed(
            event,
            _turn(-100, "mine, other session", corr="p1", session="s-other"),
            _turn(-100, "someone else's", corr="p2", session="s-other", user=OTHER),
            _turn(-100, "no session", corr="p3", session=None),
            _turn(-100, "no correlation", corr=None, session="s-other"),
            _turn(-100, "a user turn", corr="p4", session="s-other", role="user"),
            _turn(-8 * 86400, "outside the lookback", corr="p5", session="s-other"),
            _turn(5, "after the event", corr="p6", session="s-other"),
        )
        async with get_memory_sessionmaker()() as session:
            pool = await worker._fetch_placebo_pool(session, [event])
        assert set(pool) == {USER}
        assert [c.correlation_id for c in pool[USER]] == ["p1"]

    async def test_the_pool_is_capped_at_200_raw_assistant_rows_newest_first(
        self, db_engine
    ) -> None:
        event = _event()
        await _seed(
            event,
            *(
                _turn(-1000 + n, f"turn {n}", corr=f"p{n:03d}", session="s-other")
                for n in range(250)
            ),
        )
        async with get_memory_sessionmaker()() as session:
            pool = await worker._fetch_placebo_pool(session, [event])
        kept = {c.correlation_id for c in pool[USER]}
        assert len(kept) == 200
        assert "p249" in kept and "p050" in kept and "p049" not in kept


class TestPlaceboScoring:
    async def _score_with_placebo(
        self, real_reply: str, placebo_reply: str, *, placebo_session: str = "s-other"
    ) -> int:
        memory_id = await _seed_memory()
        event = _event(renderedIds=[memory_id])
        await _seed(
            event,
            _turn(5, real_reply),
            _turn(-3600, placebo_reply, corr="c-placebo", session=placebo_session),
        )
        await _score_batch()
        return memory_id

    async def test_a_paired_real_and_placebo_label_are_written_for_the_same_row(
        self, db_engine
    ) -> None:
        await self._score_with_placebo(_padded(_ATTRIBUTING, 250), _padded(_UNRELATED, 240))
        labels = await _labels()
        assert labels[("pairedTier.v2", "semantic", "attributed")] == 1
        assert labels[("placeboTier.v2", "semantic", "neutral")] == 1
        (signal,) = await _signals()
        assert (signal.method, signal.placeboMethod) == ("token", "none")

    async def test_the_paired_denominators_are_identical_by_construction(self, db_engine) -> None:
        await self._score_with_placebo(_padded(_ATTRIBUTING, 250), _padded(_UNRELATED, 240))
        async with get_memory_sessionmaker()() as session:
            aggregate = await label_stat.label_aggregate_v2(session, USER)
        row = aggregate["placeboExcess"]["semantic"]
        assert row["paired"]["total"] == row["placebo"]["total"] == row["n"] == 1
        assert row["paired"]["labelRows"] == row["placebo"]["labelRows"]
        assert row["placeboExcess"] == pytest.approx(1.0)
        assert row["placeboExcessPp"] == pytest.approx(100.0)

    async def test_an_unmeasurable_placebo_excludes_the_pair_on_both_sides(self, db_engine) -> None:
        await self._score_with_placebo("x" * 22, "x" * 18)
        labels = await _labels()
        assert labels[("pairedTier.v2", "semantic", "unscored")] == 1
        assert labels[("placeboTier.v2", "semantic", "unscored")] == 1
        async with get_memory_sessionmaker()() as session:
            row = (await label_stat.label_aggregate_v2(session, USER))["placeboExcess"]["semantic"]
        assert row["paired"]["total"] == row["placebo"]["total"] == 0
        assert row["paired"]["unscored"] == row["placebo"]["unscored"] == 1
        assert row["placeboExcess"] is None and row["placeboExcessPp"] is None

    async def test_no_eligible_placebo_is_absent_not_negative(self, db_engine) -> None:
        memory_id = await _seed_memory()
        event = _event(renderedIds=[memory_id])
        await _seed(
            event,
            _turn(5, _padded(_ATTRIBUTING, 250)),
            _turn(-3600, _padded(_UNRELATED, 250), corr="c-same-session", session="s1"),
            _turn(-3600, _padded(_UNRELATED, 250), corr="c-foreign", session="s-o", user=OTHER),
        )
        await _score_batch()
        labels = await _labels()
        assert not [k for (k, _s, _l) in labels if k in {"pairedTier.v2", "placeboTier.v2"}]
        assert labels[("memory.v2", str(memory_id), "attributed")] == 1
        (signal,) = await _signals()
        assert signal.placeboMethod is None
        async with get_memory_sessionmaker()() as session:
            assert (await label_stat.label_aggregate_v2(session, USER))["placeboExcess"] == {}

    async def test_a_length_mismatched_candidate_is_not_used(self, db_engine) -> None:
        await self._score_with_placebo(_padded(_ATTRIBUTING, 250), _padded(_UNRELATED, 400))
        assert [s.placeboMethod for s in await _signals()] == [None]

    async def test_a_candidate_from_the_same_session_is_never_the_placebo(self, db_engine) -> None:
        await self._score_with_placebo(
            _padded(_ATTRIBUTING, 250), _padded(_UNRELATED, 250), placebo_session="s1"
        )
        assert [s.placeboMethod for s in await _signals()] == [None]

    async def test_one_owners_pool_never_serves_another_owners_event_in_the_same_batch(
        self, db_engine
    ) -> None:
        mine = await _seed_memory()
        theirs = await _seed_memory(userId=OTHER)
        event_a = _event(renderedIds=[mine], correlationId="c-a")
        event_b = _event(renderedIds=[theirs], correlationId="c-b", userId=OTHER)
        await _seed(
            event_a,
            event_b,
            _turn(5, _padded(_ATTRIBUTING, 250), corr="c-a"),
            _turn(5, _padded(_ATTRIBUTING, 250), corr="c-b", user=OTHER),
            _turn(-3600, _padded(_UNRELATED, 250), corr="c-pb", session="s-o", user=OTHER),
        )
        assert sorted(await _score_batch()) == [event_a.id, event_b.id]
        placebo_by_event = {s.eventId: s.placeboMethod for s in await _signals()}
        assert placebo_by_event == {event_a.id: None, event_b.id: "none"}

    async def test_a_miss_event_gets_no_placebo(self, db_engine) -> None:
        memory_id = await _seed_memory()
        event = _event(renderedIds=[memory_id])
        await _seed(event, _turn(-3600, _padded(_UNRELATED, 250), corr="c-p", session="s-o"))
        await _score_batch()
        assert await _signals() == []


# ─── version namespaces, v1 isolation, suppression ───────────────────────────────────────


class TestVersionNamespaces:
    async def test_a_mixed_legacy_and_v2_batch_never_mixes_label_namespaces(
        self, db_engine
    ) -> None:
        memory_id = await _seed_memory()
        legacy = _event(
            renderedIds=[memory_id],
            scorerVersion=None,
            renderedChars=None,
            correlationId="c-legacy",
            ts=_ts(-10),
        )
        v2 = _event(renderedIds=[memory_id], correlationId="c-v2")
        await _seed(
            legacy,
            v2,
            _turn(-5, _ATTRIBUTING, corr="c-legacy"),
            _turn(5, _UNRELATED, corr="c-v2"),
        )
        assert len(await _score_batch()) == 2
        labels = await _labels()
        assert labels[("memory", str(memory_id), "attributed")] == 1
        assert labels[("memory.v2", str(memory_id), "neutral")] == 1
        assert ("memory", str(memory_id), "neutral") not in labels
        assert ("memory.v2", str(memory_id), "attributed") not in labels
        assert sum(c for (k, _s, _l), c in labels.items() if k == "project") == 1
        assert sum(c for (k, _s, _l), c in labels.items() if k == "project.v2") == 1
        events = await _events()
        assert (events[legacy.id].replySource, events[legacy.id].scorerVersion) == (None, None)
        assert (events[v2.id].replySource, events[v2.id].scorerVersion) == ("correlated", 2)

    async def test_the_legacy_path_still_uses_the_earliest_correlated_row_and_full_content(
        self, db_engine
    ) -> None:
        memory_id = await _seed_memory()
        legacy = _event(
            renderedIds=[memory_id], scorerVersion=None, renderedChars=None, sessionId=None
        )
        await _seed(
            legacy,
            _turn(5, _ATTRIBUTING, session="whatever"),
            _turn(9, _UNRELATED, session="whatever"),
        )
        await _score_batch()
        assert [(s.attributed, s.method) for s in await _signals()] == [(True, "token")]
        assert not [k for (k, _s, _l) in await _labels() if k.endswith(".v2")]

    async def test_the_v1_aggregate_ignores_v2_labels_and_v2_reads_only_v2(self, db_engine) -> None:
        async with get_memory_sessionmaker()() as session:
            await label_stat.record_labels(
                session,
                user_id=USER,
                seen_at=_ts(0),
                labels=[
                    ("memory", "1", "attributed"),
                    ("memory.v2", "1", "neutral"),
                    ("memory.v2", "2", "attributed"),
                    ("tier", "semantic", "attributed"),
                    ("tier.v2", "semantic", "neutral"),
                ],
            )
            await session.commit()
            v1 = await label_stat.label_aggregate(session, USER)
            v2 = await label_stat.label_aggregate_v2(session, USER)
        assert (v1["totalLabeled"], v1["attributed"], v1["neutral"]) == (1, 1, 0)
        assert v1["byScopeKind"]["tier"]["semantic"]["neutral"] == 0
        assert "v2" not in v1
        assert (v2["totalLabeled"], v2["attributed"], v2["neutral"]) == (2, 1, 1)
        assert v2["byScopeKind"]["tier"]["semantic"]["neutral"] == 1
        assert set(v2["byScopeKind"]) == {"tier", "knowledgeType", "ageBucket", "project"}

    async def test_no_v2_rows_means_no_v2_aggregate(self, db_engine) -> None:
        async with get_memory_sessionmaker()() as session:
            assert await label_stat.label_aggregate_v2(session, USER) is None

    async def test_suppression_stays_v1_only(self, db_engine) -> None:
        async with get_memory_sessionmaker()() as session:
            await label_stat.record_labels(
                session,
                user_id=USER,
                seen_at=_ts(0),
                labels=[("memory.v2", "50", "neutral")] * 10 + [("memory", "60", "neutral")] * 3,
            )
            await session.commit()
            assert await label_stat.suppressed_memory_ids(session, user_id=USER, min_neutral=3) == {
                "60"
            }
        from memtrunk_memory.shared.recall_suppression import effective_recall_suppress_min_neutral

        assert effective_recall_suppress_min_neutral() == 0

    async def test_retry_after_a_mid_batch_failure_cannot_duplicate_labels(
        self, db_engine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        memory_id = await _seed_memory()
        first = _event(renderedIds=[memory_id], correlationId="c-a", ts=_ts(0))
        second = _event(renderedIds=[memory_id], correlationId="c-b", ts=_ts(1))
        await _seed(
            first, second, _turn(5, _ATTRIBUTING, corr="c-a"), _turn(6, _ATTRIBUTING, corr="c-b")
        )
        real = worker.record_labels
        calls = 0

        async def flaky(*args: Any, **kwargs: Any) -> None:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("synthetic failure after the first event's labels were staged")
            await real(*args, **kwargs)

        monkeypatch.setattr(worker, "record_labels", flaky)
        with pytest.raises(worker._BatchScoringError):
            await _score_batch()
        assert await _labels() == {} and await _signals() == []
        assert all(
            e.signalsAt is None and e.replySource is None for e in (await _events()).values()
        )

        monkeypatch.setattr(worker, "record_labels", real)
        assert len(await _score_batch()) == 2
        assert (await _labels())[("memory.v2", str(memory_id), "attributed")] == 2
        assert len(await _signals()) == 2
        assert await _score_batch() == []
        assert (await _labels())[("memory.v2", str(memory_id), "attributed")] == 2


# ─── cleanup ─────────────────────────────────────────────────────────────────────────────


class TestCleanup:
    async def _seed_labelled_memories(self) -> tuple[int, int]:
        doomed = await _seed_memory(project="proj-a", sessionId="s-del")
        kept = await _seed_memory(project="proj-b", sessionId="s-keep")
        async with get_memory_sessionmaker()() as session:
            await label_stat.record_labels(
                session,
                user_id=USER,
                seen_at=_ts(0),
                labels=[
                    (kind, str(memory_id), "attributed")
                    for memory_id in (doomed, kept)
                    for kind in ("memory", "memory.v2")
                ]
                + [("tier.v2", "semantic", "attributed"), ("pairedTier.v2", "semantic", "neutral")],
            )
            await session.commit()
        return doomed, kept

    async def test_a_project_delete_removes_that_projects_memory_v2_labels(self, db_engine) -> None:
        doomed, kept = await self._seed_labelled_memories()
        async with get_memory_sessionmaker()() as session:
            removed = await label_stat.delete_memory_labels_for_project(
                session, user_id=USER, project="proj-a"
            )
            await session.commit()
        assert removed == 2
        labels = await _labels()
        assert ("memory", str(doomed), "attributed") not in labels
        assert ("memory.v2", str(doomed), "attributed") not in labels
        assert ("memory.v2", str(kept), "attributed") in labels
        assert ("tier.v2", "semantic", "attributed") in labels
        assert ("pairedTier.v2", "semantic", "neutral") in labels

    async def test_a_project_delete_never_touches_another_owners_v2_labels(self, db_engine) -> None:
        doomed, _ = await self._seed_labelled_memories()
        async with get_memory_sessionmaker()() as session:
            await label_stat.record_labels(
                session,
                user_id=OTHER,
                seen_at=_ts(0),
                labels=[("memory.v2", str(doomed), "attributed")],
            )
            await session.commit()
            await label_stat.delete_memory_labels_for_project(
                session, user_id=USER, project="proj-a"
            )
            await session.commit()
        assert [
            r.userId
            for r in await _label_rows()
            if r.scopeKind == "memory.v2" and r.scopeKey == str(doomed)
        ] == [OTHER]

    async def test_a_session_removal_removes_those_memories_memory_v2_labels(
        self, db_engine
    ) -> None:
        doomed, kept = await self._seed_labelled_memories()
        async with get_memory_sessionmaker()() as session:
            counts = await session_erasure.remove(
                session, user_id=USER, project="proj-a", session_ids=["s-del"]
            )
            await session.commit()
        assert counts["memory_label_stat"] == 2
        labels = await _labels()
        assert not [k for (k, s, _l) in labels if k.startswith("memory") and s == str(doomed)]
        assert ("memory.v2", str(kept), "attributed") in labels

    async def test_a_session_removal_drops_the_events_and_their_v2_signal_columns(
        self, db_engine
    ) -> None:
        memory_id = await _seed_memory(project="proj-a", sessionId="s-del")
        event = _event(renderedIds=[memory_id], project="proj-a", sessionId="s-del")
        await _seed(event, _turn(5, _ATTRIBUTING, session="s-del"))
        await _score_batch()
        assert len(await _signals()) == 1
        async with get_memory_sessionmaker()() as session:
            counts = await session_erasure.remove(
                session, user_id=USER, project="proj-a", session_ids=["s-del"]
            )
            await session.commit()
        assert counts["memory_injection_event"] == 1 and counts["memory_injection_signal"] == 1
        assert await _events() == {} and await _signals() == []

    async def test_a_user_purge_removes_every_v2_scope_and_the_v2_event_columns(
        self, db_engine
    ) -> None:
        await self._seed_labelled_memories()
        event = _event(renderedIds=[1])
        await _seed(event)
        deleted = await purge.delete_by_user(get_memory_sessionmaker(), USER)
        assert deleted["memory_label_stat"] == 6 and deleted["memory_injection_event"] == 1
        assert await _labels() == {} and await _events() == {}


async def _label_rows() -> list[MemoryLabelStat]:
    async with get_memory_sessionmaker()() as session:
        return list((await session.scalars(select(MemoryLabelStat))).all())


# ─── writer gate ─────────────────────────────────────────────────────────────────────────


class TestWriterGate:
    def test_the_gate_defaults_off_and_an_empty_env_value_uses_the_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from memtrunk_memory.shared.settings import MemorySettings

        monkeypatch.delenv("MEMORY_OUTCOME_V2_ENABLED", raising=False)
        assert MemorySettings().memory_outcome_v2_enabled is False
        monkeypatch.setenv("MEMORY_OUTCOME_V2_ENABLED", "")
        assert MemorySettings().memory_outcome_v2_enabled is False
        monkeypatch.setenv("MEMORY_OUTCOME_V2_ENABLED", "true")
        assert MemorySettings().memory_outcome_v2_enabled is True

    def test_the_env_example_carries_an_empty_key(self) -> None:
        text = (Path(__file__).resolve().parents[1] / ".env.example").read_text(encoding="utf-8")
        assert "\nMEMORY_OUTCOME_V2_ENABLED=\n" in text

    async def test_record_stamps_v2_only_when_given_lengths(self, db_engine) -> None:
        async with get_memory_sessionmaker()() as session:
            for rendered_chars in (None, [3]):
                await injection_event.record(
                    session,
                    ts=_ts(0),
                    correlation_id="c",
                    user_id=USER,
                    session_id="s",
                    agent_id=None,
                    parent_agent_id=None,
                    project=None,
                    outcome="injected",
                    top_relevance=None,
                    row_count=1,
                    injected_chars=1,
                    candidate_ids=[1],
                    candidate_scores=[0.1],
                    candidate_dense_scores=[None],
                    rendered_ids=[1],
                    pool_ids=[1],
                    config_fingerprint=None,
                    rendered_chars=rendered_chars,
                )
            await session.commit()
        legacy, v2 = sorted((await _events()).values(), key=lambda e: e.id)
        assert (legacy.renderedChars, legacy.scorerVersion) == (None, None)
        assert (v2.renderedChars, v2.scorerVersion) == ([3], 2)

    @pytest.mark.parametrize(
        ("enabled", "rendered_ids", "expected"),
        [(False, [1], None), (True, [1], [4]), (True, [], None)],
        ids=["gate-off", "gate-on", "gate-on-nothing-rendered"],
    )
    async def test_the_injection_writer_records_lengths_only_when_gated_on(
        self,
        db_engine_concurrent,
        monkeypatch: pytest.MonkeyPatch,
        enabled: bool,
        rendered_ids: list[int],
        expected: list[int] | None,
    ) -> None:
        m = recall_injection
        scope = m._RecallScope(
            "/repo", "/repo", ProjectInjectScope(frozenset(), frozenset()), "u", False, None, {}
        )
        event = AsyncMock(return_value=1)
        monkeypatch.setattr(get_memory_settings(), "memory_outcome_v2_enabled", enabled)
        monkeypatch.setattr(m, "memory_injection_enabled", lambda: True)
        monkeypatch.setattr(m, "_memory_opt_in", lambda request: True)
        monkeypatch.setattr(m, "_project_memory_enabled", AsyncMock(return_value=True))
        monkeypatch.setattr(m, "_recall_scope", AsyncMock(return_value=scope))
        monkeypatch.setattr(m, "_ledger_context", lambda **kwargs: None)
        monkeypatch.setattr(m, "loop_reading_enabled", lambda: False)
        monkeypatch.setattr(m, "mechanism_note_armed", lambda: False)
        monkeypatch.setattr(
            m, "recall", AsyncMock(return_value=[{"id": 1, "tier": "episodic", "rerankScore": 3.0}])
        )
        monkeypatch.setattr(m, "server_settings", lambda: {"memoryAbstainEnabled": False})
        monkeypatch.setattr(m, "effective_recall_config_fingerprint", lambda: "test")
        monkeypatch.setattr(m, "effective_injection_max_chars", lambda: 1000)
        monkeypatch.setattr(
            m,
            "build_recalled_memory_block_with_ids",
            lambda rows, now, query=None, pack_order=False: SimpleNamespace(
                text="recalled",
                rendered_ids=rendered_ids,
                rendered_chars=[4] * len(rendered_ids),
            ),
        )
        monkeypatch.setattr(injection_event, "record", event)
        monkeypatch.setattr(recall_stat, "record_summary", AsyncMock())
        monkeypatch.setattr(session_memory, "record_access", AsyncMock())
        monkeypatch.setattr(m.low_confidence_alert, "maybe_alert_low_confidence", AsyncMock())
        try:
            await m._build_recalled_memory(
                Request({"type": "http"}),
                lambda: "remember work",
                "u",
                "/repo",
                session_id="s",
                attribution_session_id="s",
            )
            await m.drain_pending_writes()
        finally:
            m._reset_state()
        assert event.await_args.kwargs["rendered_chars"] == expected
