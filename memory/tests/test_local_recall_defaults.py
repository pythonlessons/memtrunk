"""The recall depth defaults of the local engine.

The local engine is what ``memtrunk hook`` and ``memtrunk mcp`` run in process. Its rule raises
five defaults: the injection budget, the per-session cap, the default ``k`` of the recall tool, the
largest ``k`` that the tool accepts and the constant of the reciprocal rank fusion. The settings
class keeps the old values, so the HTTP service does not change. The keep floor of the local gate,
the row limit, the query excerpt and the exempt rows are opt-in settings. The rule leaves them off,
and the environment turns them on.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from memtrunk_memory import __main__ as cli
from memtrunk_memory import hooks_cli
from memtrunk_memory.shared.settings import MemorySettings, get_memory_settings
from tests.settings_support import reset_settings_caches

CLASS_DEFAULTS = {
    "memory_injection_max_chars": 8000,
    "memory_max_per_session": 3,
    "memory_mcp_default_k": 10,
    "memory_mcp_max_k": 50,
    "memory_fusion_rrf_k": 60,
    "memory_selection_keep_floor": 0,
    "memory_injection_max_row_chars": 0,
    "memory_injection_row_excerpt": False,
    "memory_injection_row_cap_exempt_rows": 0,
}
RULE_VALUES = {
    "memory_injection_max_chars": 24000,
    "memory_max_per_session": 0,
    "memory_mcp_default_k": 150,
    "memory_mcp_max_k": 150,
    "memory_fusion_rrf_k": 10,
}
OPT_IN_OFF = {
    "memory_selection_keep_floor": 0,
    "memory_injection_max_row_chars": 0,
    "memory_injection_row_excerpt": False,
    "memory_injection_row_cap_exempt_rows": 0,
}
LOCAL_DEFAULTS = RULE_VALUES | OPT_IN_OFF
ENV_NAMES = {
    "memory_injection_max_chars": "MEMORY_INJECTION_MAX_CHARS",
    "memory_max_per_session": "MEMORY_MAX_PER_SESSION",
    "memory_mcp_default_k": "MEMORY_MCP_DEFAULT_K",
    "memory_mcp_max_k": "MEMORY_MCP_MAX_K",
    "memory_fusion_rrf_k": "MEMORY_FUSION_RRF_K",
    "memory_selection_keep_floor": "MEMORY_SELECTION_KEEP_FLOOR",
    "memory_injection_max_row_chars": "MEMORY_INJECTION_MAX_ROW_CHARS",
    "memory_injection_row_excerpt": "MEMORY_INJECTION_ROW_EXCERPT",
    "memory_injection_row_cap_exempt_rows": "MEMORY_INJECTION_ROW_CAP_EXEMPT_ROWS",
}
PROJECT = "/work/quuxfrobnicator"
HEADER_ALLOWANCE = 1500
OLD_BLOCK_CEILING = 8000 + HEADER_ALLOWANCE


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_NAMES.values():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    reset_settings_caches()


def _values(settings: MemorySettings) -> dict[str, int | bool]:
    return {name: getattr(settings, name) for name in CLASS_DEFAULTS}


def test_the_settings_class_keeps_the_service_defaults() -> None:
    assert _values(MemorySettings(_env_file=None)) == CLASS_DEFAULTS


def test_the_qa_runner_default_k_is_the_local_engine_default_k() -> None:
    selection = pytest.importorskip("memtrunk_benchmarks._qa_selection")
    assert selection.QA_RECALL_K == LOCAL_DEFAULTS["memory_mcp_default_k"]


@pytest.mark.parametrize("name", ["memory_mcp_default_k", "memory_mcp_max_k"])
def test_the_recall_tool_k_settings_take_a_value_from_one_to_the_recall_k_limit(name: str) -> None:
    assert MemorySettings(_env_file=None, **{name: 1}) and MemorySettings(
        _env_file=None, **{name: 200}
    )
    for value in (0, 201):
        with pytest.raises(ValidationError):
            MemorySettings(_env_file=None, **{name: value})


def test_the_fusion_constant_keeps_the_service_value_and_stays_inside_its_bounds() -> None:
    assert MemorySettings(_env_file=None).memory_fusion_rrf_k == 60
    assert MemorySettings(_env_file=None, memory_fusion_rrf_k=1)
    assert MemorySettings(_env_file=None, memory_fusion_rrf_k=1000)
    for value in (0, 1001):
        with pytest.raises(ValidationError):
            MemorySettings(_env_file=None, memory_fusion_rrf_k=value)


def test_a_fusion_constant_of_sixty_leaves_the_changes_for_a_manifest_without_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_FUSION_RRF_K", "60")
    assert "memory_fusion_rrf_k" not in hooks_cli.local_engine_recall_changes()
    reset_settings_caches()
    hooks_cli.use_local_engine_recall_defaults()
    assert get_memory_settings().memory_fusion_rrf_k == 60


def test_the_rule_raises_the_five_defaults_and_marks_them_as_rule_values() -> None:
    hooks_cli.use_local_engine_recall_defaults()
    settings = get_memory_settings()
    assert _values(settings) == LOCAL_DEFAULTS
    assert not set(LOCAL_DEFAULTS) & settings.model_fields_set


def test_the_rule_lists_only_the_five_depth_settings() -> None:
    assert hooks_cli._LOCAL_ENGINE_RECALL_DEFAULTS == RULE_VALUES


def test_the_rule_leaves_the_settings_class_alone() -> None:
    hooks_cli.use_local_engine_recall_defaults()
    assert _values(MemorySettings(_env_file=None)) == CLASS_DEFAULTS


def test_the_rule_gives_the_same_result_when_it_runs_twice() -> None:
    hooks_cli.use_local_engine_recall_defaults()
    hooks_cli.use_local_engine_recall_defaults()
    settings = get_memory_settings()
    assert _values(settings) == LOCAL_DEFAULTS
    assert not set(LOCAL_DEFAULTS) & settings.model_fields_set


@pytest.mark.parametrize(("name", "explicit"), [(n, CLASS_DEFAULTS[n]) for n in RULE_VALUES])
def test_an_explicit_env_value_beats_the_rule(
    monkeypatch: pytest.MonkeyPatch, name: str, explicit: int
) -> None:
    monkeypatch.setenv(ENV_NAMES[name], str(explicit))
    reset_settings_caches()
    hooks_cli.use_local_engine_recall_defaults()
    settings = get_memory_settings()
    assert _values(settings) == LOCAL_DEFAULTS | {name: explicit}
    assert name in settings.model_fields_set


def test_an_explicit_value_set_in_code_beats_a_second_run_of_the_rule() -> None:
    hooks_cli.use_local_engine_recall_defaults()
    settings = get_memory_settings()
    settings.memory_max_per_session = 3
    hooks_cli.use_local_engine_recall_defaults()
    assert settings.memory_max_per_session == 3


def test_the_changes_for_a_manifest_read_a_fresh_settings_object_and_leave_the_cache_alone() -> (
    None
):
    assert hooks_cli.local_engine_recall_changes() == RULE_VALUES
    assert _values(get_memory_settings()) == CLASS_DEFAULTS


def test_the_changes_for_a_manifest_leave_out_a_value_that_equals_the_settings_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_INJECTION_MAX_CHARS", "8000")
    monkeypatch.setenv("MEMORY_MAX_PER_SESSION", "3")
    assert hooks_cli.local_engine_recall_changes() == {
        "memory_mcp_default_k": 150,
        "memory_mcp_max_k": 150,
        "memory_fusion_rrf_k": 10,
    }


def test_the_changes_for_a_manifest_keep_an_explicit_value_that_differs_from_the_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_INJECTION_MAX_CHARS", "12000")
    monkeypatch.setenv("MEMORY_MCP_DEFAULT_K", "10")
    monkeypatch.setenv("MEMORY_MCP_MAX_K", "50")
    assert hooks_cli.local_engine_recall_changes() == {
        "memory_injection_max_chars": 12000,
        "memory_max_per_session": 0,
        "memory_fusion_rrf_k": 10,
    }


@pytest.mark.parametrize("name", list(CLASS_DEFAULTS))
def test_a_blank_env_value_gets_the_rule_value_and_the_class_keeps_its_default(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv(ENV_NAMES[name], "")
    reset_settings_caches()
    assert _values(MemorySettings(_env_file=None)) == CLASS_DEFAULTS
    assert name not in MemorySettings(_env_file=None).model_fields_set
    assert hooks_cli.local_engine_recall_changes() == RULE_VALUES
    hooks_cli.use_local_engine_recall_defaults()
    settings = get_memory_settings()
    assert _values(settings) == LOCAL_DEFAULTS
    assert not set(LOCAL_DEFAULTS) & settings.model_fields_set


def _transport_args(**fields: Any) -> argparse.Namespace:
    return argparse.Namespace(**({"url": None, "key": None, "user_id": "u1"} | fields))


async def _open_transport(args: argparse.Namespace) -> dict[str, int]:
    async with hooks_cli._transport(args):
        return _values(get_memory_settings())


@pytest.fixture
def no_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    @asynccontextmanager
    async def local_memory(**_options: Any):  # noqa: ANN202
        yield

    monkeypatch.setattr(hooks_cli, "local_memory", local_memory)


async def test_the_local_transport_applies_the_rule(no_engine: None) -> None:
    assert await _open_transport(_transport_args()) == LOCAL_DEFAULTS


async def test_the_remote_transport_leaves_the_defaults_alone(no_engine: None) -> None:
    assert await _open_transport(_transport_args(url="http://memory.invalid")) == CLASS_DEFAULTS


@pytest.fixture
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    file = tmp_path / "memory.db"
    monkeypatch.setenv("MEMORY_DATABASE_URL", f"sqlite+aiosqlite:///{file}")
    reset_settings_caches()
    return file


def _fill(database: Path, monkeypatch: pytest.MonkeyPatch, sessions: int, padding: int) -> None:
    """Store *sessions* exchanges in the local store. Every row holds the word ``quuxfrobnicator``,
    so one query matches them all, and *padding* characters of filler make a row long."""
    filler = " ".join(f"detail{n}" for n in range(padding // 8))
    for number in range(sessions):
        event = {
            "session_id": f"s{number}",
            "cwd": PROJECT,
            "hook_event_name": "Stop",
            "prompt": f"quuxfrobnicator question {number}: {filler}",
            "last_assistant_message": f"quuxfrobnicator answer {number}: {filler}",
        }
        args = cli._parser().parse_args(["hook", "capture-turn"])
        asyncio.run(hooks_cli._run_hook_within_budget(args, event))


def _recall(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    """Run the recall hook of a prompt from a new session, with no ``k``, and return its result."""
    captured: dict[str, Any] = {}
    original = hooks_cli._call_tool

    async def spy(send: Any, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        assert "k" not in arguments
        captured["result"] = await original(send, name, arguments)
        return captured["result"]

    args = cli._parser().parse_args(["hook", "recall"])
    event = {
        "session_id": "recall-session",
        "cwd": PROJECT,
        "hook_event_name": "UserPromptSubmit",
        "prompt": "quuxfrobnicator question",
    }
    capsys.readouterr()
    monkeypatch.setattr(hooks_cli, "_call_tool", spy)
    asyncio.run(hooks_cli._run_hook_within_budget(args, event))
    capsys.readouterr()
    return captured["result"]["structuredContent"]


def test_the_recall_hook_delivers_up_to_one_hundred_fifty_rows_by_default(
    database: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _fill(database, monkeypatch, sessions=90, padding=40)
    assert len(_recall(monkeypatch, capsys)["items"]) == 150


def test_the_recall_hook_delivers_ten_rows_when_the_name_asks_for_ten(
    database: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _fill(database, monkeypatch, sessions=40, padding=40)
    monkeypatch.setenv("MEMORY_MCP_DEFAULT_K", "10")
    reset_settings_caches()
    assert len(_recall(monkeypatch, capsys)["items"]) == 10


def test_the_block_of_the_hook_reaches_beyond_the_old_budget_and_stops_at_the_new_one(
    database: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _fill(database, monkeypatch, sessions=40, padding=2400)
    size = len(_recall(monkeypatch, capsys)["formatted"])
    assert OLD_BLOCK_CEILING < size <= 24000 + HEADER_ALLOWANCE


def test_the_block_of_the_hook_keeps_the_old_ceiling_when_the_name_asks_for_the_old_budget(
    database: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _fill(database, monkeypatch, sessions=40, padding=2400)
    monkeypatch.setenv("MEMORY_INJECTION_MAX_CHARS", "8000")
    reset_settings_caches()
    assert len(_recall(monkeypatch, capsys)["formatted"]) <= OLD_BLOCK_CEILING


NEW_NAMES = list(OPT_IN_OFF)
SWITCHED_ON = {
    "memory_selection_keep_floor": "30",
    "memory_injection_max_row_chars": "500",
    "memory_injection_row_excerpt": "true",
    "memory_injection_row_cap_exempt_rows": "3",
}
ON_VALUES = {
    "memory_selection_keep_floor": 30,
    "memory_injection_max_row_chars": 500,
    "memory_injection_row_excerpt": True,
    "memory_injection_row_cap_exempt_rows": 3,
}
SWITCHED_OFF = {
    "memory_selection_keep_floor": "0",
    "memory_injection_max_row_chars": "0",
    "memory_injection_row_excerpt": "false",
    "memory_injection_row_cap_exempt_rows": "0",
}


def test_the_local_engine_default_has_no_floor_no_row_limit_no_excerpt_and_no_exempt_turns() -> (
    None
):
    hooks_cli.use_local_engine_recall_defaults()
    settings = get_memory_settings()
    assert settings.memory_selection_keep_floor == 0
    assert settings.memory_injection_max_row_chars == 0
    assert settings.memory_injection_row_excerpt is False
    assert settings.memory_injection_row_cap_exempt_rows == 0
    assert not set(NEW_NAMES) & settings.model_fields_set


@pytest.mark.parametrize("name", NEW_NAMES)
def test_each_opt_in_setting_reaches_the_local_engine_when_the_environment_sets_it(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv(ENV_NAMES[name], SWITCHED_ON[name])
    reset_settings_caches()
    hooks_cli.use_local_engine_recall_defaults()
    settings = get_memory_settings()
    assert getattr(settings, name) == ON_VALUES[name]
    assert name in settings.model_fields_set
    assert {other: getattr(settings, other) for other in NEW_NAMES if other != name} == {
        other: OPT_IN_OFF[other] for other in NEW_NAMES if other != name
    }
    assert _values(settings) | {name: OPT_IN_OFF[name]} == LOCAL_DEFAULTS


def test_all_four_set_through_the_environment_reach_the_local_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, value in SWITCHED_ON.items():
        monkeypatch.setenv(ENV_NAMES[name], value)
    reset_settings_caches()
    hooks_cli.use_local_engine_recall_defaults()
    settings = get_memory_settings()
    assert {name: getattr(settings, name) for name in NEW_NAMES} == ON_VALUES


def test_all_four_switched_off_through_the_environment_equal_the_local_engine_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hooks_cli.use_local_engine_recall_defaults()
    by_default = _values(get_memory_settings())
    for name, value in SWITCHED_OFF.items():
        monkeypatch.setenv(ENV_NAMES[name], value)
    reset_settings_caches()
    hooks_cli.use_local_engine_recall_defaults()
    assert _values(get_memory_settings()) == by_default == LOCAL_DEFAULTS


def test_only_the_local_engine_entry_points_apply_the_rule() -> None:
    package = Path(hooks_cli.__file__).parent
    users = sorted(
        path.relative_to(package).as_posix()
        for path in package.rglob("*.py")
        if "use_local_engine_recall_defaults()" in path.read_text(encoding="utf-8")
    )
    assert users == ["hooks_cli.py"]


def test_a_block_rendered_with_the_class_defaults_is_byte_equal_to_the_shipped_block() -> None:
    digests = pytest.importorskip("tests.test_injection_max_row_chars")
    assert _values(get_memory_settings()) == CLASS_DEFAULTS
    assert digests.fixture_digests() == digests.DEFAULT_DIGESTS


def test_a_block_rendered_with_the_local_defaults_is_byte_equal_to_the_shipped_block() -> None:
    digests = pytest.importorskip("tests.test_injection_max_row_chars")
    hooks_cli.use_local_engine_recall_defaults()
    assert {name: getattr(get_memory_settings(), name) for name in NEW_NAMES} == OPT_IN_OFF
    assert digests.fixture_digests() == digests.DEFAULT_DIGESTS


def test_a_block_rendered_with_the_local_defaults_is_byte_equal_to_one_with_all_four_set_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    digests = pytest.importorskip("tests.test_injection_max_row_chars")
    hooks_cli.use_local_engine_recall_defaults()
    by_default = digests.fixture_digests()
    for name, value in SWITCHED_OFF.items():
        monkeypatch.setenv(ENV_NAMES[name], value)
    reset_settings_caches()
    hooks_cli.use_local_engine_recall_defaults()
    assert digests.fixture_digests() == by_default == digests.DEFAULT_DIGESTS


def _long_rows() -> list[dict[str, Any]]:
    turn = {"tier": "episodic", "role": "user", "ts": "2026-01-01T00:00:00Z"}
    turns = [
        {**turn, "id": n, "content": " ".join(f"w{n}x{i}" for i in range(400))} for n in range(1, 6)
    ]
    digest = {**turn, "id": 9, "role": "summary", "content": " ".join(f"s{i}" for i in range(900))}
    return [*turns, digest]


def _block_lines(block: str) -> list[str]:
    return [line for line in block.splitlines() if line.startswith("[2026")]


def test_a_block_rendered_with_the_local_defaults_cuts_no_row() -> None:
    hooks_cli.use_local_engine_recall_defaults()
    lines = _block_lines(hooks_cli.render_injection_block(_long_rows(), now=None, max_chars=None))
    assert len(lines) == 6 and all(len(line) > 2000 for line in lines)
    assert not any(line.endswith("...") for line in lines)


def test_the_row_settings_set_through_the_environment_cut_a_long_turn_and_keep_a_long_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("memory_injection_max_row_chars", "memory_injection_row_cap_exempt_rows"):
        monkeypatch.setenv(ENV_NAMES[name], SWITCHED_ON[name])
    reset_settings_caches()
    hooks_cli.use_local_engine_recall_defaults()
    block = hooks_cli.render_injection_block(_long_rows(), now=None, max_chars=None)
    lines = _block_lines(block)
    short = [line for line in lines if len(line) < 600]
    assert len(short) == 2 and all(line.endswith("...") for line in short)
    assert len(lines) == 6 and sum(len(line) > 2000 for line in lines) == 4


@pytest.mark.parametrize(("excerpt", "shows_the_word"), [("true", True), ("false", False)])
def test_the_excerpt_set_through_the_environment_shows_the_text_around_the_query_words(
    monkeypatch: pytest.MonkeyPatch, excerpt: str, shows_the_word: bool
) -> None:
    monkeypatch.setenv(ENV_NAMES["memory_injection_max_row_chars"], "500")
    monkeypatch.setenv(ENV_NAMES["memory_injection_row_excerpt"], excerpt)
    reset_settings_caches()
    hooks_cli.use_local_engine_recall_defaults()
    content = (
        " ".join(f"w{i}" for i in range(300)) + " zorblax " + " ".join(f"v{i}" for i in range(300))
    )
    row = {
        "id": 1,
        "tier": "episodic",
        "role": "user",
        "ts": "2026-01-01T00:00:00Z",
        "content": content,
    }
    block = hooks_cli.render_injection_block([row], now=None, max_chars=None, query="zorblax")
    (line,) = _block_lines(block)
    assert len(line) < 600
    assert ("zorblax" in line) is shows_the_word
