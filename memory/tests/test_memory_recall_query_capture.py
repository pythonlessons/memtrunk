"""Recall-query capture: the query an injection event recalled with is stored, gated and bounded.

Drives the real ``_build_recalled_memory`` persist path against the SQLite memory schema, with a
spied recall and a stubbed selector, so the stored row is compared with the exact query recall()
received. The gateway's consent hint is a claim memory does not trust: every condition below is a
separate test whose failure leaves the query table empty, and the event row is written anyway.
Nothing here asserts on a log line that could carry the query text.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select

from memtrunk_memory.api import MemoryActor, memory_admin_call
from memtrunk_memory.injection import recall_injection as ri
from memtrunk_memory.injection import recall_query_record as rqr
from memtrunk_memory.injection.recall_query_record import (
    RECALL_QUERY_MAX_CHARS,
    RECALL_QUERY_VERSION,
    build_record,
)
from memtrunk_memory.repositories import memory_injection_query, principals
from memtrunk_memory.retrieval.query_construction import build_recall_query
from memtrunk_memory.shared import extensions, gateway_policy, knob_store, runtime_config
from memtrunk_memory.shared.knob_defaults import MEMORY_KNOB_DEFAULTS
from memtrunk_memory.shared.memory_service_wire import RecallServiceRequest, WireModel
from memtrunk_memory.shared.models import MemoryInjectionEvent, MemoryInjectionQuery as Row
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.principal import PrincipalSnapshot, ProjectStateSnapshot
from memtrunk_memory.shared.request_context import bind_no_persist, reset_no_persist
from memtrunk_memory.shared.selection import Finalized, Selection

_NOW = "2026-10-01T00:00:00.000Z"
_USER = "owner"
_PROJECT = "/work/repo"
_SESSION = "attr-session-1"
_QUESTION = "how does the selector decide which rows to keep for the next turn"
_SELECTOR_EVENT = {"deliveredArm": "control", "reason": "assigned_control"}
_PREFIX_SECRET = "sk" + "-" + "Zk9QmW3xTt7YpLr2NbVc8HdFgJ5aSe1U"
_GHP = "ghp_" + "aB3dE5fG7hJ9kL1mN3pQ5rS7tU9vW1xY3zA5"


def _snapshot(user_id: str = _USER, **over: Any) -> PrincipalSnapshot:
    projects = over.pop("projects", ())
    return PrincipalSnapshot(
        **{
            "userId": user_id,
            "enabled": True,
            "approvedAt": _NOW,
            "role": "user",
            "orgId": None,
            "memoryEnabled": True,
            "memorySelfEnabled": True,
            "memoryAdminEnabled": True,
            "sessionContentOptIn": True,
            "captureUnattributedEnabled": True,
            "agentMemoryOptInAt": None,
            "usefulnessJudgeOptInAt": None,
            "usefulnessJudgeEnabledAt": None,
            "usefulnessCrosscheckOptInAt": None,
            "usefulnessJudgeEnabled": False,
            **over,
        },
        projects=projects,
    )


def _project(project: str, **over: Any) -> ProjectStateSnapshot:
    return ProjectStateSnapshot(
        **{
            "project": project,
            "enabled": True,
            "injectDisabled": False,
            "captureEnabled": True,
            "deepMemoryEnabled": False,
            "deepMemoryDisabled": False,
            **over,
        }
    )


def _rows() -> list[dict[str, Any]]:
    return [
        {
            "id": 1,
            "sessionId": "s1",
            "ts": "2026-07-10T09:00:00.000Z",
            "role": "user",
            "content": "deploy with the tunnel script",
            "tier": "episodic",
            "rerankScore": 10.0,
        }
    ]


class _Env(SimpleNamespace):
    async def configure(
        self,
        *,
        mode: str | None = None,
        cross_project: bool = False,
        snapshots: list[PrincipalSnapshot] | None = None,
        policy: bool = True,
    ) -> None:
        self.monkeypatch.setattr(gateway_policy, "_cache", gateway_policy.GatewayPolicy(policy))
        patch: dict[str, Any] = {"memoryCrossProject": cross_project}
        if mode is not None:
            patch["memoryRecallQueryCapture"] = mode
        await knob_store.set_knobs(patch)
        async with get_memory_sessionmaker()() as session, session.begin():
            for snapshot in snapshots if snapshots is not None else [_snapshot()]:
                await principals.upsert_principal(session, snapshot)

    async def run(
        self,
        text: str = _QUESTION,
        *,
        selector: bool = True,
        project: str | None = _PROJECT,
        hint: Any = True,
    ) -> tuple[Any, dict[str, Any]]:
        """One eager recall over *text*; returns (result, the kwargs recall() received)."""
        self.selector_event = dict(_SELECTOR_EVENT) if selector else None
        state = SimpleNamespace() if hint is None else SimpleNamespace(recall_query_consent=hint)
        calls: list[dict[str, Any]] = []

        async def recall(*_args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            calls.append(kwargs)
            return _rows()

        self.monkeypatch.setattr(ri, "recall", recall)
        result = await ri._build_recalled_memory(
            SimpleNamespace(state=state),
            lambda: text,
            _USER,
            project,
            attribution_session_id=_SESSION,
        )
        await ri.drain_pending_writes()
        return result, calls[0]

    @staticmethod
    async def events() -> list[MemoryInjectionEvent]:
        async with get_memory_sessionmaker()() as session:
            return list(await session.scalars(select(MemoryInjectionEvent)))

    @staticmethod
    async def stored() -> list[Row]:
        async with get_memory_sessionmaker()() as session:
            return list(await session.scalars(select(Row).order_by(Row.id)))


class _SelectionStub:
    """A selection provider that annotates every event with ``state.selector_event`` when set."""

    def __init__(self, state: SimpleNamespace) -> None:
        self.state = state

    async def plan(self, user_id: str, session_id: str) -> None:
        return None

    async def select(self, ctx: Any, plan: Any) -> Selection | None:
        if self.state.selector_event is None:
            return None
        return Selection(rows=ctx.rows, experiment=self.state.selector_event, snapshot={})

    def finalize(self, ctx: Any, selection: Selection, rendered: Any) -> Finalized:
        return Finalized()

    def snapshot(self, ctx: Any) -> dict[str, Any]:
        return {}

    async def score_control(self, experiment: Any, ctx: Any, plan: Any, snapshot: Any) -> None:
        return None


@pytest.fixture
def env(db_engine_concurrent, monkeypatch: pytest.MonkeyPatch) -> _Env:
    ri._reset_state()
    state = _Env(monkeypatch=monkeypatch, selector_event=None)
    monkeypatch.setattr(ri, "now_iso", lambda: _NOW)
    monkeypatch.setattr(ri, "memory_injection_enabled", lambda: True)
    monkeypatch.setattr(ri, "_memory_opt_in", lambda _request: True)
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    monkeypatch.setattr(
        extensions, "_registered", [extensions.MemoryExtension(selection=_SelectionStub(state))]
    )
    yield state
    ri._reset_state()


class TestStored:
    async def test_the_row_is_keyed_to_the_event_and_holds_the_query_recall_received(self, env):
        await env.configure()
        _, call = await env.run()
        (event,) = await env.events()
        (row,) = await env.stored()
        assert row.text == call["query"] == _QUESTION
        assert (row.eventId, row.userId, row.sessionId) == (event.id, _USER, _SESSION)
        assert row.project == event.project == _PROJECT
        assert row.correlationId == event.correlationId
        assert (row.chars, row.rawChars, row.truncated) == (len(_QUESTION),) * 2 + (False,)
        assert (row.path, row.version) == ("eager", RECALL_QUERY_VERSION)
        assert row.sha256 == hashlib.sha256(_QUESTION.encode()).hexdigest()
        assert row.createdAt

    async def test_the_stored_text_is_the_constructed_query_not_the_raw_turn(self, env):
        await env.configure()
        raw = f"<system-reminder>\nplumbing the harness injected\n</system-reminder>\n{_QUESTION}"
        constructed, _ = build_recall_query(raw)
        assert constructed == _QUESTION != raw
        _, call = await env.run(raw)
        (row,) = await env.stored()
        assert row.text == call["query"] == constructed
        assert (row.rawChars, row.chars) == (len(raw), len(constructed))

    async def test_the_row_is_keyed_by_the_request_project_when_recall_is_cross_project(self, env):
        await env.configure(cross_project=True)
        await env.run(project=_PROJECT)
        (event,) = await env.events()
        (row,) = await env.stored()
        assert event.project is None
        assert (row.project, row.sessionId, row.eventId) == (_PROJECT, _SESSION, event.id)

    async def test_capture_does_not_change_what_is_injected(self, env):
        await env.configure()
        captured, _ = await env.run()
        await knob_store.set_knobs({"memoryRecallQueryCapture": "off"})
        plain, _ = await env.run()
        assert captured.block and captured.block == plain.block

    async def test_the_event_is_durable_before_the_row_and_one_event_is_written(self, env):
        await env.configure()
        await env.run()
        (event,) = await env.events()
        (row,) = await env.stored()
        assert row.eventId == event.id


def _actor(user_id: str = _USER) -> MemoryActor:
    return MemoryActor(
        user_id=user_id,
        role="member",
        auth_enabled=True,
        can_read_all=False,
        is_master_admin=False,
        read_only=False,
        impersonating=False,
    )


def _neighbour(**over: Any) -> Row:
    return Row(
        **{
            "eventId": 9001,
            "userId": _USER,
            "sessionId": _SESSION,
            "project": _PROJECT,
            "createdAt": _NOW,
            "text": "neighbour query",
            "chars": 15,
            "rawChars": 15,
            "capChars": 100,
            "truncated": False,
            "sha256": "0" * 64,
            "version": RECALL_QUERY_VERSION,
            "path": "eager",
            "multiHop": False,
            "timeWindow": False,
            **over,
        }
    )


async def _recall_cross_project_with_neighbours(env: _Env) -> dict[str, int]:
    """Capture one query cross-project in _PROJECT, then seed one neighbour per differing key."""
    await env.configure(cross_project=True)
    await env.run(project=_PROJECT)
    (captured,) = await env.stored()
    neighbours = {
        "other_project": _neighbour(eventId=9001, project="/work/other"),
        "other_session": _neighbour(eventId=9002, sessionId="attr-session-2"),
        "other_user": _neighbour(eventId=9003, userId="someone-else"),
        "null_bucket": _neighbour(eventId=9004, project=None),
    }
    async with get_memory_sessionmaker()() as session:
        session.add_all(neighbours.values())
        await session.commit()
        ids = {name: row.id for name, row in neighbours.items()}
    return {"captured": captured.id, **ids}


async def _surviving() -> set[int]:
    async with get_memory_sessionmaker()() as session:
        return set(await session.scalars(select(Row.id)))


class TestErasure:
    async def test_a_cross_project_capture_leaves_with_the_project_the_user_typed_it_in(self, env):
        ids = await _recall_cross_project_with_neighbours(env)
        result = await memory_admin_call("projects.delete", _actor(), body={"project": _PROJECT})
        assert result.body["deletedRecallQueries"] == 2
        assert await _surviving() == {ids["other_project"], ids["other_user"], ids["null_bucket"]}

    async def test_a_cross_project_capture_leaves_with_its_session_removal(self, env):
        ids = await _recall_cross_project_with_neighbours(env)
        result = await memory_admin_call(
            "sessions.erase", _actor(), body={"project": _PROJECT, "sessionIds": [_SESSION]}
        )
        assert result.body["deleted"]["memory_injection_query"] == 1
        assert ids["captured"] not in await _surviving()
        assert await _surviving() == {
            ids["other_project"],
            ids["other_session"],
            ids["other_user"],
            ids["null_bucket"],
        }

    async def test_the_null_project_bucket_delete_does_not_reach_a_request_project_capture(
        self, env
    ):
        ids = await _recall_cross_project_with_neighbours(env)
        result = await memory_admin_call("projects.delete", _actor(), body={"project": "(none)"})
        assert result.body["deletedRecallQueries"] == 1
        assert await _surviving() == {
            ids["captured"],
            ids["other_project"],
            ids["other_session"],
            ids["other_user"],
        }

    async def test_a_null_bucket_session_removal_still_takes_it_through_its_event(self, env):
        ids = await _recall_cross_project_with_neighbours(env)
        await memory_admin_call(
            "sessions.erase", _actor(), body={"project": "(none)", "sessionIds": [_SESSION]}
        )
        assert await _surviving() == {
            ids["other_project"],
            ids["other_session"],
            ids["other_user"],
        }


class TestFailClosed:
    async def test_a_failing_query_write_keeps_the_event_and_the_block(
        self, env, monkeypatch, caplog
    ):
        await env.configure()
        reference, _ = await env.run()
        (first_event,) = await env.events()
        monkeypatch.setattr(
            memory_injection_query,
            "record",
            AsyncMock(side_effect=RuntimeError(f"boom {_QUESTION}")),
        )
        caplog.set_level(logging.DEBUG, logger="memtrunk_memory")
        result, _ = await env.run()
        assert result.block == reference.block
        assert len(await env.events()) == 2
        assert [row.eventId for row in await env.stored()] == [first_event.id]
        logged = "\n".join(r.getMessage() for r in caplog.records if r.name == "memtrunk_memory")
        assert "recall-query persist failed: RuntimeError" in logged
        assert _QUESTION not in logged and "boom" not in logged

    async def test_a_scrub_failure_stores_nothing_and_still_writes_the_event(
        self, env, monkeypatch
    ):
        await env.configure()

        def explode(_text: str) -> str:
            raise ValueError("x")

        monkeypatch.setattr(rqr, "scrub_for_storage", explode)
        result, _ = await env.run()
        assert result.block
        assert await env.stored() == []
        assert len(await env.events()) == 1

    async def test_no_persist_writes_neither_the_event_nor_the_row(self, env):
        await env.configure()
        binding = bind_no_persist(enabled=True)
        try:
            await env.run()
        finally:
            reset_no_persist(binding)
        assert await env.events() == [] and await env.stored() == []


_OFF_STATES = {
    "hint_false": dict(hint=False),
    "hint_absent": dict(hint=None),
    "hint_truthy_but_not_true": dict(hint="yes"),
    "hint_one": dict(hint=1),
}


class TestHint:
    @pytest.mark.parametrize("run_args", _OFF_STATES.values(), ids=_OFF_STATES)
    async def test_only_an_explicit_true_hint_stores(self, env, run_args):
        await env.configure()
        await env.run(**run_args)
        assert await env.stored() == []
        assert len(await env.events()) == 1


class TestMode:
    async def test_off_stores_nothing_even_for_a_selector_event(self, env):
        await env.configure(mode="off")
        await env.run(selector=True)
        assert await env.stored() == []

    async def test_selector_stores_only_selector_experiment_events(self, env):
        await env.configure(mode="selector")
        await env.run(selector=False)
        assert await env.stored() == []
        await env.run(selector=True)
        assert len(await env.stored()) == 1

    async def test_all_stores_for_an_event_without_a_selector_experiment(self, env):
        await env.configure(mode="all")
        await env.run(selector=False)
        assert len(await env.stored()) == 1

    async def test_an_unset_mode_defaults_to_selector(self, env):
        await env.configure()
        await env.run(selector=False)
        assert await env.stored() == []
        await env.run(selector=True)
        assert len(await env.stored()) == 1

    @pytest.mark.parametrize("value", ["ALL", "yes", 1, "selector "], ids=repr)
    async def test_an_unknown_stored_mode_reads_as_the_default(self, env, monkeypatch, value):
        await env.configure()
        monkeypatch.setattr(
            knob_store, "knob_snapshot", lambda: {"memoryRecallQueryCapture": value}
        )
        assert runtime_config.recall_query_capture_mode() == "selector"
        await env.run(selector=False)
        assert await env.stored() == []

    async def test_an_unreadable_mode_stores_nothing(self, env, monkeypatch):
        await env.configure(mode="all")

        def unreadable() -> str:
            raise OSError

        monkeypatch.setattr(rqr, "recall_query_capture_mode", unreadable)
        await env.run()
        assert await env.stored() == []
        assert len(await env.events()) == 1

    @pytest.mark.parametrize("mode", ["off", "selector", "all"])
    async def test_every_mode_round_trips_through_the_knob_store(self, env, mode):
        await env.configure(mode=mode)
        assert runtime_config.recall_query_capture_mode() == mode

    def test_the_resolver_default_is_the_registered_knob_default(self):
        assert runtime_config.DEFAULT_MEMORY_RECALL_QUERY_CAPTURE == "selector"
        assert MEMORY_KNOB_DEFAULTS["memoryRecallQueryCapture"] == "selector"


class TestMirrorConsent:
    async def test_a_cold_or_off_policy_master_switch_stores_nothing(self, env):
        await env.configure(policy=False)
        await env.run()
        assert await env.stored() == []
        gateway_policy.reset_for_testing()
        await env.run()
        assert await env.stored() == []

    async def test_an_unreadable_policy_stores_nothing(self, env, monkeypatch):
        await env.configure()

        def unreadable() -> Any:
            raise OSError

        monkeypatch.setattr(rqr, "current_policy", unreadable)
        await env.run()
        assert await env.stored() == []

    async def test_a_user_without_a_mirror_row_stores_nothing(self, env):
        await env.configure(snapshots=[_snapshot("someone-else")])
        await env.run()
        assert await env.stored() == []

    @pytest.mark.parametrize(
        "over", [{"enabled": False}, {"sessionContentOptIn": False}], ids=lambda o: next(iter(o))
    )
    async def test_a_disabled_or_non_opted_in_principal_stores_nothing(self, env, over):
        await env.configure(snapshots=[_snapshot(**over)])
        await env.run()
        assert await env.stored() == []
        assert len(await env.events()) == 1

    async def test_a_project_with_capture_disabled_stores_nothing(self, env):
        disabled = _project(_PROJECT, captureEnabled=False)
        await env.configure(snapshots=[_snapshot(projects=(disabled,))])
        await env.run()
        assert await env.stored() == []

    async def test_the_capture_disabled_check_is_on_the_request_project_under_cross_project_recall(
        self, env
    ):
        disabled = _project(_PROJECT, captureEnabled=False)
        await env.configure(cross_project=True, snapshots=[_snapshot(projects=(disabled,))])
        await env.run(project=_PROJECT)
        assert await env.stored() == []

    async def test_another_project_being_capture_disabled_does_not_block(self, env):
        disabled = _project("/other", captureEnabled=False)
        await env.configure(snapshots=[_snapshot(projects=(disabled,))])
        await env.run()
        assert len(await env.stored()) == 1

    async def test_the_unattributed_bucket_needs_the_unattributed_flag(self, env):
        await env.configure(snapshots=[_snapshot(captureUnattributedEnabled=False)])
        await env.run(project=None)
        assert await env.stored() == []
        await env.configure(snapshots=[_snapshot(captureUnattributedEnabled=True)])
        await env.run(project=None)
        (row,) = await env.stored()
        assert row.project is None

    @pytest.mark.parametrize("failing", ["get_principal_dict", "get_capture_disabled_projects"])
    async def test_an_unreadable_mirror_stores_nothing(self, env, monkeypatch, failing):
        await env.configure()
        monkeypatch.setattr(principals, failing, AsyncMock(side_effect=OSError("down")))
        await env.run()
        assert await env.stored() == []
        assert len(await env.events()) == 1


class TestBounds:
    async def test_a_long_query_stores_the_capped_tail_and_hashes_the_whole(self, env):
        await env.configure()
        await knob_store.set_knobs({"memoryQueryMaxChars": 20_000})
        text = "x" * 10_000
        _, call = await env.run(text)
        assert call["query"] == text
        (row,) = await env.stored()
        assert row.text == "x" * RECALL_QUERY_MAX_CHARS
        assert row.truncated is True
        assert (row.chars, row.rawChars, row.capChars) == (10_000, 10_000, 20_000)
        assert row.sha256 == hashlib.sha256(text.encode()).hexdigest()

    @pytest.mark.parametrize("secret", [_PREFIX_SECRET, _GHP], ids=["prefix", "shape"])
    async def test_a_planted_secret_never_reaches_the_row(self, env, secret):
        await env.configure()
        await env.run(f"deploy with {secret} then restart the service")
        (row,) = await env.stored()
        assert secret not in row.text
        assert "redacted" in row.text and "restart the service" in row.text


class TestBuildRecord:
    @staticmethod
    def build(query="hello world", raw="raw hello world", **overrides):
        kwargs = {
            "cap_chars": 2000,
            "question_type": None,
            "multi_hop": False,
            "time_window": False,
        } | overrides
        return build_record(query, raw, **kwargs)

    def test_the_short_record_carries_exactly_the_columns_the_repository_accepts(self):
        rec = self.build(question_type="temporal-reasoning", multi_hop=True)
        assert rec == {
            "text": "hello world",
            "chars": 11,
            "truncated": False,
            "sha256": hashlib.sha256(b"hello world").hexdigest(),
            "rawChars": 15,
            "capChars": 2000,
            "path": "eager",
            "questionType": "temporal-reasoning",
            "multiHop": True,
            "timeWindow": False,
            "version": 1,
        }
        assert set(rec) <= {column.name for column in Row.__table__.columns}

    def test_the_tail_is_kept_and_the_hash_covers_the_whole_scrubbed_text(self):
        text = "head " + "y" * 5000 + " tail"
        rec = self.build(text)
        assert rec["text"].endswith("tail") and "head" not in rec["text"]
        assert len(rec["text"]) <= RECALL_QUERY_MAX_CHARS
        assert (rec["chars"], rec["truncated"]) == (len(text), True)
        assert rec["sha256"] == hashlib.sha256(text.encode()).hexdigest()

    def test_a_nul_is_dropped_before_hashing_and_storing(self):
        rec = self.build("before\x00after")
        assert rec["text"] == "beforeafter"
        assert (rec["chars"], rec["sha256"]) == (11, hashlib.sha256(b"beforeafter").hexdigest())

    def test_the_boundary_length_is_not_truncated(self):
        rec = self.build("z" * RECALL_QUERY_MAX_CHARS)
        assert (rec["truncated"], len(rec["text"])) == (False, RECALL_QUERY_MAX_CHARS)

    def test_the_hash_is_of_the_scrubbed_text_not_the_secret(self):
        rec = self.build(f"key {_GHP} end")
        assert _GHP not in rec["text"]
        assert rec["sha256"] == hashlib.sha256(rec["text"].encode()).hexdigest()
        assert rec["sha256"] != hashlib.sha256(f"key {_GHP} end".encode()).hexdigest()

    def test_a_scrub_failure_returns_none(self, monkeypatch):
        def explode(_text: str) -> str:
            raise RuntimeError

        monkeypatch.setattr(rqr, "scrub_for_storage", explode)
        assert self.build() is None


class TestWire:
    def test_the_hint_defaults_closed_and_an_old_gateway_that_omits_it_is_accepted(self):
        assert RecallServiceRequest.from_wire_dict({"user_id": "u"}).recall_query_consent is False

    def test_the_hint_round_trips_and_must_be_a_bool(self):
        sent = RecallServiceRequest(user_id="u", recall_query_consent=True).to_wire_dict()
        assert RecallServiceRequest.from_wire_dict(sent).recall_query_consent is True
        with pytest.raises(Exception, match="recall_query_consent"):
            RecallServiceRequest.from_wire_dict({"user_id": "u", "recall_query_consent": "yes"})

    def test_a_memory_that_predates_the_field_ignores_it(self):
        @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
        class Previous(WireModel):
            user_id: str

        sent = RecallServiceRequest(user_id="u", recall_query_consent=True).to_wire_dict()
        assert Previous.from_wire_dict(sent) == Previous(user_id="u")

    @pytest.mark.parametrize("consent", [True, False])
    async def test_the_service_entry_point_hands_the_hint_to_the_recall_carrier(
        self, monkeypatch, consent
    ):
        seen: list[Any] = []

        async def deadlined(carrier: Any, *_args: Any, **_kwargs: Any) -> None:
            seen.append(carrier.state.recall_query_consent)

        monkeypatch.setattr(ri, "build_recalled_memory_deadlined", deadlined)
        await ri.execute_service_recall(
            RecallServiceRequest(user_id="u", recall_query_consent=consent)
        )
        assert seen == [consent]

    @pytest.mark.parametrize(("consent", "rows"), [(True, 1), (False, 0)])
    async def test_a_service_recall_stores_a_query_only_when_the_gateway_vouched(
        self, env, consent, rows
    ):
        await env.configure()
        env.selector_event = dict(_SELECTOR_EVENT)

        async def recall(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
            return _rows()

        env.monkeypatch.setattr(ri, "recall", recall)
        await ri.execute_service_recall(
            RecallServiceRequest(
                user_id=_USER,
                project=_PROJECT,
                query_text=_QUESTION,
                attribution_session_id=_SESSION,
                recall_query_consent=consent,
            )
        )
        await ri.drain_pending_writes()
        assert len(await env.stored()) == rows
        assert len(await env.events()) == 1
