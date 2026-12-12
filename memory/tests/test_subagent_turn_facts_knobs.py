"""The four subagent turn-facts knobs: defaults, readers, the settings view and the PUT boundary."""

from __future__ import annotations

from typing import Any

import pytest

from memtrunk_memory.admin.settings_view import MEMORY_SETTING_KEYS, memory_settings_view
from memtrunk_memory.api import MemoryActor, MemoryAdminError, memory_admin_call
from memtrunk_memory.shared import knob_store, runtime_config
from memtrunk_memory.shared.knob_defaults import MEMORY_KNOB_DEFAULTS

MODE = "memorySubagentTurnFactsMode"
IDS = "memorySubagentTurnFactsUserIds"
SPEND = "memorySubagentTurnFactsSpendSharePct"
ON = "memorySubagentTurnFactsOnSharePct"
KEYS = (MODE, IDS, SPEND, ON)


def _store(**values: Any) -> None:
    knob_store._cache = dict(values)
    knob_store._normalized_cache = None


def _admin() -> MemoryActor:
    return MemoryActor(
        user_id="admin-1",
        role="master_admin",
        auth_enabled=True,
        can_read_all=True,
        is_master_admin=True,
        read_only=False,
        impersonating=False,
    )


async def _put(**updates: Any) -> dict[str, Any]:
    result = await memory_admin_call(
        "settings.put", _admin(), body={"updates": updates, "resetKeys": []}
    )
    return result.body


def test_the_shipped_defaults_keep_the_stage_off_for_everyone() -> None:
    assert MEMORY_KNOB_DEFAULTS[MODE] == "off"
    assert MEMORY_KNOB_DEFAULTS[IDS] == []
    assert MEMORY_KNOB_DEFAULTS[SPEND] == 20
    assert MEMORY_KNOB_DEFAULTS[ON] == 100
    assert set(KEYS) <= set(MEMORY_SETTING_KEYS)
    assert runtime_config.subagent_turn_facts_mode() == "off"
    assert runtime_config.subagent_turn_facts_user_ids() == frozenset()
    assert not runtime_config.subagent_turn_facts_enabled_for("u1")


@pytest.mark.parametrize("mode", ["off", "shadow", "on"])
def test_a_stored_mode_wins(mode: str) -> None:
    _store(**{MODE: mode})
    assert runtime_config.subagent_turn_facts_mode() == mode


@pytest.mark.parametrize("bad", ["ON", "Shadow", "", "bogus", None, 1, True, ["on"]])
def test_a_bad_stored_mode_reads_as_off(bad: Any) -> None:
    _store(**{MODE: bad})
    assert runtime_config.subagent_turn_facts_mode() == "off"


def test_the_user_list_reads_the_string_entries_and_drops_the_rest() -> None:
    _store(**{IDS: ["u1", "u2", "u1", "", "  ", 7, None, True, "x" * 201]})
    assert runtime_config.subagent_turn_facts_user_ids() == {"u1", "u2"}


@pytest.mark.parametrize("bad", [None, "u1", {"u1": 1}, 5, True, ["u"] * 101, []])
def test_a_bad_or_empty_user_list_reads_as_nobody(bad: Any) -> None:
    _store(**{IDS: bad, MODE: "on"})
    assert runtime_config.subagent_turn_facts_user_ids() == frozenset()
    assert not runtime_config.subagent_turn_facts_enabled_for("u")


def test_a_user_needs_both_a_mode_and_a_list_entry() -> None:
    _store(**{MODE: "shadow", IDS: ["u1"]})
    assert runtime_config.subagent_turn_facts_enabled_for("u1")
    assert not runtime_config.subagent_turn_facts_enabled_for("u2")
    _store(**{MODE: "off", IDS: ["u1"]})
    assert not runtime_config.subagent_turn_facts_enabled_for("u1")


@pytest.mark.parametrize(
    ("key", "reader", "default", "ceiling"),
    [
        (SPEND, runtime_config.subagent_turn_facts_spend_share_pct, 20, 40),
        (ON, runtime_config.subagent_turn_facts_on_share_pct, 100, 100),
    ],
)
class TestPercentKnobs:
    def test_the_whole_range_is_readable_including_zero(self, key, reader, default, ceiling):
        for value in (0, 1, ceiling // 2, ceiling):
            _store(**{key: value})
            assert reader() == value

    @pytest.mark.parametrize("bad", [-1, 1.5, "20", None, True, False, [20]])
    def test_a_bad_value_reads_as_the_default(self, key, reader, default, ceiling, bad):
        _store(**{key: bad})
        assert reader() == default

    def test_a_value_over_the_ceiling_reads_as_the_default(self, key, reader, default, ceiling):
        _store(**{key: ceiling + 1})
        assert reader() == default

    def test_an_unset_knob_reads_as_the_default(self, key, reader, default, ceiling):
        _store()
        assert reader() == default


def test_the_view_reports_what_the_stage_uses() -> None:
    _store(**{MODE: "BOGUS", IDS: ["b", "a", "b", 3], SPEND: 99, ON: "x"})
    view = memory_settings_view(knob_store.knob_snapshot())
    assert (view[MODE], view[IDS], view[SPEND], view[ON]) == ("off", ["a", "b"], 20, 100)


async def test_a_put_round_trips_through_the_store_and_the_view(db_engine) -> None:
    body = await _put(**{MODE: "shadow", IDS: ["u2", "u1"], SPEND: 0, ON: 25})
    assert (body[MODE], body[IDS], body[SPEND], body[ON]) == ("shadow", ["u1", "u2"], 0, 25)
    assert knob_store.knob_snapshot()[IDS] == ["u2", "u1"]
    assert runtime_config.subagent_turn_facts_enabled_for("u1")
    cleared = await _put(**{IDS: []})
    assert cleared[IDS] == [] and not runtime_config.subagent_turn_facts_enabled_for("u1")


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        (MODE, "ON"),
        (MODE, True),
        (IDS, "u1"),
        (IDS, ["u1", "u1"]),
        (IDS, ["u1", ""]),
        (IDS, ["u1", " u2"]),
        (IDS, ["u1", 2]),
        (IDS, ["u"] * 101),
        (IDS, ["x" * 201]),
        (SPEND, 41),
        (SPEND, -1),
        (SPEND, True),
        (SPEND, 10.5),
        (ON, 101),
        (ON, "50"),
    ],
)
async def test_a_bad_value_is_a_422_and_stores_nothing(db_engine, key: str, bad: Any) -> None:
    with pytest.raises(MemoryAdminError) as raised:
        await _put(**{key: bad})
    assert raised.value.status_code == 422 and key in raised.value.detail
    assert (
        key not in knob_store.knob_snapshot()
        or knob_store.knob_snapshot()[key] == (MEMORY_KNOB_DEFAULTS[key])
    )


async def test_the_list_may_hold_the_largest_allowed_size(db_engine) -> None:
    ids = [f"user-{index}" for index in range(100)]
    assert (await _put(**{IDS: ids}))[IDS] == sorted(ids)
