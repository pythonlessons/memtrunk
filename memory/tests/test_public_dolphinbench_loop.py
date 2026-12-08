"""The DolphinBench agent loop, its cost ledger and its prompt.

``memtrunk_benchmarks`` lives beside ``memory/`` in the repository root; a ``memory/`` lifted out on
its own skips this file. No test reaches a real endpoint. The loop talks to a scripted stub on
127.0.0.1, and no test sleeps: each loop gets a fake sleep that records the delays.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import json
import logging
import math
import os
import sys
import traceback
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

import memtrunk_benchmarks  # noqa: E402
from memtrunk_benchmarks import _qa_llm  # noqa: E402
from memtrunk_benchmarks.dolphinbench import agent_loop, ledger, prompts  # noqa: E402
from memtrunk_benchmarks.dolphinbench.agent_loop import (  # noqa: E402
    AgentLoop,
    BadReply,
    ConversationResult,
    LoopConfig,
    ModelStopped,
    RequestRejected,
    RetriesExhausted,
    TurnLimitExceeded,
)
from memtrunk_benchmarks.dolphinbench.ledger import (  # noqa: E402
    Buckets,
    BudgetExceeded,
    CallIds,
    Ledger,
    LedgerError,
    UnknownModel,
)
from tests.dolphinbench_stub import (  # noqa: E402
    Failure,
    Garbled,
    Hang,
    MessagesStub,
    Reply,
    Step,
    text_reply,
    tool_reply,
)

MODEL = "claude-haiku-5-5"
KEY = "sk-ant-MARKER-7f3a9c1d5e2b4a80"
IDS = CallIds("phase-1", "persona-a", "i-001")
USAGE = {
    "input_tokens": 11,
    "output_tokens": 7,
    "cache_read_input_tokens": 5,
    "cache_creation_input_tokens": 3,
    "service_tier": "standard",
}
USAGE_COST_NANO = 11 * 100 + 5 * 100 + 3 * 125 + 7 * 500
TOOLS = [
    {
        "name": name,
        "description": f"The {name} tool.",
        "input_schema": {"type": "object", "properties": {}},
    }
    for name in ("calendar", "mail", "boom")
]
PACKAGE = Path(memtrunk_benchmarks.__path__[0]) / "dolphinbench"


def _echo_tool(name: str, arguments: dict[str, Any]) -> Any:
    return {"tool": name, "arguments": arguments}


@dataclass
class Rig:
    loop: AgentLoop
    ledger: Ledger
    stub: MessagesStub
    sleeps: list[float]

    def run(
        self,
        *,
        system: tuple[str, ...] = ("You are a helpful assistant.",),
        user: str = "Hello there.",
        call_tool: Callable[[str, dict[str, Any]], Any] = _echo_tool,
        ids: CallIds = IDS,
    ) -> ConversationResult:
        return self.loop.run(
            ids=ids, system=system, user_message=user, tools=TOOLS, call_tool=call_tool
        )


@pytest.fixture
def rig(tmp_path: Path) -> Iterator[Callable[..., Rig]]:
    with ExitStack() as stack:

        def build(
            script: list[Step],
            *,
            ceiling: float = 10.0,
            key: str = KEY,
            url: str | None = None,
            hang_seconds: float = 5.0,
            name: str = "ledger.jsonl",
            **config: Any,
        ) -> Rig:
            stub = stack.enter_context(MessagesStub(script, hang_seconds=hang_seconds))
            book = stack.enter_context(Ledger(tmp_path / name, ceiling_usd=ceiling))
            sleeps: list[float] = []
            settings = LoopConfig(url or stub.url, key, **config)
            loop = stack.enter_context(AgentLoop(settings, book, sleep=sleeps.append))
            return Rig(loop, book, stub, sleeps)

        yield build


def _append(book: Ledger, ids: CallIds, *, basis: str, usage: Buckets | None = None) -> dict:
    with book.reserve(model=MODEL, prompt_tokens=100, max_tokens=100) as hold:
        return book.record(
            ids, hold=hold, attempt=1, role="agent", status=200, basis=basis, ms=1.0, usage=usage
        )


def test_a_plain_answer_is_recorded_with_the_exact_usage(rig: Callable[..., Rig]) -> None:
    r = rig([text_reply("Done.", USAGE)])
    result = r.run(system=("base prompt", "memory block"), user="Please book it.")

    assert [m["role"] for m in result.messages] == ["system", "system", "user", "assistant"]
    assert [m["content"] for m in result.messages] == [
        "base prompt",
        "memory block",
        "Please book it.",
        "Done.",
    ]
    assert result.messages[-1]["usage"] == USAGE
    assert result.messages[-1]["duration_ms"] >= 0
    assert result.settings == {"model": MODEL, "max_tokens": 4096}
    assert result.turns == 1
    request = r.stub.requests[0]
    assert request.path == "/v1/messages"
    assert request.headers["x-api-key"] == KEY
    assert request.headers["anthropic-version"]
    assert request.body["model"] == MODEL
    assert request.body["system"] == [
        {"type": "text", "text": "base prompt", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "memory block"},
    ]
    assert request.body["messages"] == [{"role": "user", "content": "Please book it."}]
    assert request.body["tools"] == TOOLS


def test_the_request_disables_thinking_and_sends_no_sampling_parameter(
    rig: Callable[..., Rig],
) -> None:
    r = rig([tool_reply([("t1", "calendar", {})]), text_reply("ok")])
    r.run()
    assert len(r.stub.requests) == 2
    for request in r.stub.requests:
        assert request.body["thinking"] == {"type": "disabled"}
        assert not {"temperature", "top_p", "top_k"} & request.body.keys()


def test_the_user_message_is_sent_once_and_unchanged(rig: Callable[..., Rig]) -> None:
    r = rig([tool_reply([("t1", "mail", {})]), text_reply("ok")])
    result = r.run(user="  Keep   my spacing.\n")
    assert [m["content"] for m in result.messages if m["role"] == "user"] == [
        "  Keep   my spacing.\n"
    ]
    first, second = (request.body["messages"] for request in r.stub.requests)
    assert first == [{"role": "user", "content": "  Keep   my spacing.\n"}]
    assert second[0] == first[0]
    assert [m["role"] for m in second].count("user") == 2


def test_tool_results_of_one_turn_return_in_one_user_message(rig: Callable[..., Rig]) -> None:
    uses = [("t1", "calendar", {"day": "mon"}), ("t2", "mail", {}), ("t3", "boom", {})]
    r = rig([tool_reply(uses, text="Checking.", usage=USAGE), text_reply("All set.")])

    def call_tool(name: str, arguments: dict[str, Any]) -> Any:
        if name == "boom":
            raise RuntimeError("tool broke")
        return {"day": arguments["day"]} if name == "calendar" else "plain mail text"

    result = r.run(call_tool=call_tool)

    second = r.stub.requests[1].body["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    assert second[1]["content"][0] == {"type": "text", "text": "Checking."}
    blocks = second[2]["content"]
    assert [b["tool_use_id"] for b in blocks] == ["t1", "t2", "t3"]
    assert [b.get("is_error") for b in blocks] == [None, None, True]
    assert json.loads(blocks[0]["content"]) == {"day": "mon"}
    assert blocks[1]["content"] == "plain mail text"
    assert blocks[2]["content"] == "RuntimeError: tool broke"
    assert [m["role"] for m in result.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
        "tool",
        "assistant",
    ]
    assert result.messages[2]["tool_calls"] == [
        {"id": i, "name": n, "arguments": a} for i, n, a in uses
    ]
    assert result.messages[2]["usage"] == USAGE
    assert [m["tool_call_id"] for m in result.messages if m["role"] == "tool"] == ["t1", "t2", "t3"]
    assert result.turns == 2


def test_a_tool_input_given_as_json_text_is_parsed_to_an_object(rig: Callable[..., Rig]) -> None:
    r = rig([tool_reply([("t1", "calendar", '{"day": "tue"}')]), text_reply("ok")])
    seen: list[dict[str, Any]] = []
    result = r.run(call_tool=lambda name, arguments: seen.append(arguments) or "fine")
    assert seen == [{"day": "tue"}]
    assert result.messages[2]["tool_calls"][0]["arguments"] == {"day": "tue"}


def test_a_tool_input_that_is_not_an_object_stops_the_loop(rig: Callable[..., Rig]) -> None:
    r = rig([tool_reply([("t1", "calendar", ["not", "an", "object"])], usage=USAGE)])
    with pytest.raises(BadReply, match="JSON object input") as caught:
        r.run()
    assert caught.value.partial is not None
    assert caught.value.partial.messages[-1]["usage"] == USAGE


def test_the_turn_limit_ends_the_loop_with_a_clear_error(rig: Callable[..., Rig]) -> None:
    r = rig([tool_reply([(f"t{n}", "mail", {})]) for n in range(10)], max_turns=3)
    seen: list[str] = []
    with pytest.raises(TurnLimitExceeded, match="after 3 turns") as caught:
        r.run(call_tool=lambda name, arguments: seen.append(name) or "fine")
    assert len(r.stub.requests) == 3
    assert len(seen) == 2
    assert caught.value.partial is not None
    assert caught.value.partial.turns == 3
    assert [m["role"] for m in caught.value.partial.messages].count("assistant") == 3


@pytest.mark.parametrize(
    ("stop", "words"), [("max_tokens", "output limit of 4096"), ("refusal", "'refusal'")]
)
def test_a_cut_or_refused_reply_is_an_error_and_keeps_its_evidence(
    rig: Callable[..., Rig], stop: str, words: str
) -> None:
    r = rig([text_reply("partial text", USAGE, stop_reason=stop)])
    with pytest.raises(ModelStopped, match=words) as caught:
        r.run()
    partial = caught.value.partial
    assert partial is not None
    assert partial.messages[-1]["content"] == "partial text"
    assert partial.messages[-1]["usage"] == USAGE
    assert [row["basis"] for row in r.ledger.rows()] == ["usage"]


def test_a_final_reply_with_no_text_is_an_error(rig: Callable[..., Rig]) -> None:
    r = rig([Reply([{"type": "text", "text": "  "}])])
    with pytest.raises(ModelStopped, match="no answer text"):
        r.run()


def test_a_reply_without_usage_is_a_bad_reply_priced_at_the_worst_case(
    rig: Callable[..., Rig],
) -> None:
    r = rig([Reply([{"type": "text", "text": "hello"}], usage={})])
    with pytest.raises(BadReply, match="no valid usage"):
        r.run()
    [row] = r.ledger.rows()
    assert (row["basis"], row["status"]) == ("worst_case", 200)
    assert row["cost_nano"] > 0


def test_a_blank_system_block_is_refused_before_any_request(rig: Callable[..., Rig]) -> None:
    r = rig([text_reply("never")])
    with pytest.raises(ValueError, match="blank"):
        r.run(system=("base", " "))
    assert r.stub.requests == []


def test_a_good_attempt_writes_one_usage_row_with_the_documented_fields(
    rig: Callable[..., Rig],
) -> None:
    r = rig([text_reply("Done.", USAGE)])
    result = r.run()
    [row] = r.ledger.rows()
    assert sorted(row) == sorted(
        [
            "t",
            "phase",
            "persona",
            "interaction",
            "attempt",
            "model",
            "role",
            "status",
            "input",
            "output",
            "cache_read",
            "cache_write",
            "cost_nano",
            "cost_usd",
            "basis",
            "ms",
            "error",
        ]
    )
    assert (row["phase"], row["persona"], row["interaction"]) == tuple(dataclasses.astuple(IDS))
    assert (row["attempt"], row["model"], row["role"], row["status"]) == (1, MODEL, "agent", 200)
    assert (row["input"], row["output"], row["cache_read"], row["cache_write"]) == (11, 7, 5, 3)
    assert (row["basis"], row["error"]) == ("usage", None)
    assert row["cost_nano"] == USAGE_COST_NANO
    assert row["cost_usd"] == USAGE_COST_NANO / 1e9
    assert r.ledger.total_cost_usd("phase-1") == USAGE_COST_NANO / 1e9
    assert result.attempts[0].cost_nano == USAGE_COST_NANO
    assert (result.attempts[0].turn, result.attempts[0].basis) == (1, "usage")


def test_the_summarizer_role_is_written_to_the_row(rig: Callable[..., Rig]) -> None:
    r = rig([text_reply("Summary.", USAGE)])
    r.loop.run(
        ids=IDS,
        system=("Summarize.",),
        user_message="Text",
        tools=[],
        call_tool=_echo_tool,
        role="summarizer",
    )
    assert [row["role"] for row in r.ledger.rows()] == ["summarizer"]
    assert "tools" not in r.stub.requests[0].body


@pytest.mark.parametrize(
    ("status", "basis"),
    [
        (408, "error"),
        (409, "error"),
        (429, "error"),
        (500, "worst_case"),
        (502, "worst_case"),
        (503, "worst_case"),
        (504, "worst_case"),
        (524, "worst_case"),
        (529, "worst_case"),
    ],
)
def test_a_retryable_status_is_retried_and_each_attempt_has_a_row(
    rig: Callable[..., Rig], status: int, basis: str
) -> None:
    r = rig([Failure(status), text_reply("ok", USAGE)])
    result = r.run()
    rows = r.ledger.rows()
    assert [(row["attempt"], row["status"], row["basis"]) for row in rows] == [
        (1, status, basis),
        (2, 200, "usage"),
    ]
    payload = json.dumps(r.stub.requests[0].body, ensure_ascii=False).encode()
    held = ledger.worst_case_nano(MODEL, len(payload), 4096)
    assert [row["cost_nano"] for row in rows] == [
        held if basis == "worst_case" else 0,
        USAGE_COST_NANO,
    ]
    assert rows[0]["error"] == f"HTTP {status}"
    assert [(a.attempt, a.status, a.basis) for a in result.attempts] == [
        (1, status, basis),
        (2, 200, "usage"),
    ]
    assert len(r.sleeps) == 1


def test_retry_after_sets_a_minimum_wait(rig: Callable[..., Rig]) -> None:
    r = rig([Failure(429, retry_after="7"), text_reply("ok")])
    r.run()
    assert r.sleeps[0] >= 7
    assert [row["basis"] for row in r.ledger.rows()] == ["error", "usage"]


def test_the_backoff_grows_with_jitter_and_stays_bounded(rig: Callable[..., Rig]) -> None:
    r = rig([Failure(503)] * 4 + [text_reply("ok")], base_delay=1.0, max_delay=2.0)
    r.run()
    assert len(r.sleeps) == 4
    assert 0.5 <= r.sleeps[0] <= 1.0
    assert 1.0 <= r.sleeps[1] <= 2.0
    assert all(1.0 <= delay <= 2.0 for delay in r.sleeps[2:])


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_another_client_error_stops_at_once_with_one_error_row(
    rig: Callable[..., Rig], status: int
) -> None:
    r = rig([Failure(status, message="bad request detail"), text_reply("never")])
    with pytest.raises(RequestRejected, match="bad request detail") as caught:
        r.run()
    assert caught.value.status == status
    assert len(r.stub.requests) == 1
    assert r.sleeps == []
    [row] = r.ledger.rows()
    assert (row["basis"], row["cost_nano"], row["status"]) == ("error", 0, status)


def test_every_attempt_failing_exhausts_the_retries(rig: Callable[..., Rig]) -> None:
    r = rig([Failure(503)] * 5, max_retries=2)
    with pytest.raises(RetriesExhausted, match="HTTP 503 on each of 3 attempts") as caught:
        r.run()
    assert len(r.stub.requests) == 3
    assert len(r.ledger.rows()) == 3
    assert caught.value.partial is not None
    assert [a.attempt for a in caught.value.partial.attempts] == [1, 2, 3]
    rows = r.ledger.rows()
    assert [row["basis"] for row in rows] == ["worst_case"] * 3
    assert r.ledger.total_cost_usd() == sum(row["cost_nano"] for row in rows) / 1e9 > 0


def test_a_timeout_after_the_request_was_sent_is_priced_at_the_worst_case(
    rig: Callable[..., Rig],
) -> None:
    r = rig([Hang(), text_reply("ok", USAGE)], timeout=0.3, hang_seconds=3.0)
    result = r.run()
    first, second = r.ledger.rows()
    assert (first["basis"], first["status"], first["error"]) == ("worst_case", None, "ReadTimeout")
    payload = json.dumps(r.stub.requests[0].body, ensure_ascii=False).encode()
    assert first["cost_nano"] == ledger.worst_case_nano(MODEL, len(payload), 4096)
    assert second["basis"] == "usage"
    assert [a.basis for a in result.attempts] == ["worst_case", "usage"]
    assert r.ledger.total_cost_usd() == (first["cost_nano"] + second["cost_nano"]) / 1e9


def test_a_reply_that_cannot_be_decoded_is_one_worst_case_row_and_a_loop_error(
    rig: Callable[..., Rig],
) -> None:
    r = rig([Garbled(), text_reply("never")])
    with pytest.raises(BadReply, match="could not be decoded") as caught:
        r.run()
    assert len(r.stub.requests) == 1
    assert r.sleeps == []
    [row] = r.ledger.rows()
    assert (row["basis"], row["status"], row["error"]) == ("worst_case", None, "DecodingError")
    assert row["cost_nano"] > 0
    assert caught.value.partial is not None
    assert [a.basis for a in caught.value.partial.attempts] == ["worst_case"]


def test_a_refused_connection_never_reached_the_server_so_it_costs_nothing(
    rig: Callable[..., Rig],
) -> None:
    with MessagesStub([]) as gone:
        dead_url = gone.url
    r = rig([], url=dead_url, max_retries=1)
    with pytest.raises(RetriesExhausted, match="ConnectError"):
        r.run()
    assert [(row["basis"], row["cost_nano"], row["error"]) for row in r.ledger.rows()] == [
        ("error", 0, "ConnectError")
    ] * 2


def test_a_small_ceiling_raises_before_the_request(rig: Callable[..., Rig]) -> None:
    r = rig([text_reply("never")], ceiling=0.000001)
    with pytest.raises(BudgetExceeded, match="would pass"):
        r.run()
    assert r.stub.requests == []
    assert r.ledger.rows() == []


def test_a_ceiling_that_stops_turn_two_keeps_the_conversation_so_far(
    rig: Callable[..., Rig],
) -> None:
    heavy = {"input_tokens": 1_000_000, "output_tokens": 1000}
    r = rig([tool_reply([("t1", "mail", {})], usage=heavy), text_reply("never")], ceiling=0.5)
    with pytest.raises(BudgetExceeded) as caught:
        r.run()
    assert len(r.stub.requests) == 1
    partial = caught.value.partial
    assert partial is not None
    assert partial.messages[-2]["usage"] == heavy
    assert partial.messages[-1]["role"] == "tool"
    assert [a.turn for a in partial.attempts] == [1]
    assert [row["basis"] for row in r.ledger.rows()] == ["usage"]


def test_the_spent_total_of_an_earlier_run_counts_against_the_ceiling(
    tmp_path: Path, rig: Callable[..., Rig]
) -> None:
    earlier = {"phase": "old", "cost_nano": 9_000_000, "cost_usd": 0.009}
    (tmp_path / "ledger.jsonl").write_text(json.dumps(earlier) + "\n", encoding="utf-8")
    r = rig([text_reply("never")], ceiling=0.01)
    assert r.ledger.total_cost_usd() == 0.009
    with pytest.raises(BudgetExceeded):
        r.run()
    assert r.stub.requests == []


def test_a_call_in_flight_counts_against_the_ceiling(tmp_path: Path) -> None:
    need = ledger.worst_case_nano(MODEL, 1000, 1000)
    with Ledger(tmp_path / "ledger.jsonl", ceiling_usd=need * 1.5 / 1e9) as book:
        with book.reserve(model=MODEL, prompt_tokens=1000, max_tokens=1000):
            with (
                pytest.raises(BudgetExceeded),
                book.reserve(model=MODEL, prompt_tokens=1000, max_tokens=1000),
            ):
                pass
        with book.reserve(model=MODEL, prompt_tokens=1000, max_tokens=1000):
            pass


def test_the_ledger_total_survives_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    with Ledger(path, ceiling_usd=1) as first:
        _append(first, IDS, basis="usage", usage=Buckets(1000, 200, 50, 30))
        _append(first, CallIds("phase-2", "persona-b", "i-002"), basis="worst_case")
        total, phase_one = first.total_cost_usd(), first.total_cost_usd("phase-1")
    assert total > phase_one > 0
    with Ledger(path, ceiling_usd=1) as second:
        assert second.total_cost_usd() == total
        assert second.total_cost_usd("phase-1") == phase_one
        assert second.total_cost_usd("never-used") == 0
        assert len(second.rows()) == 2
        _append(second, IDS, basis="error")
        assert len(second.rows()) == 3
        assert second.total_cost_usd() == total


def test_a_second_process_cannot_open_a_ledger_that_is_open(tmp_path: Path) -> None:
    pytest.importorskip("fcntl")
    with Ledger(tmp_path / "ledger.jsonl", ceiling_usd=1):
        with pytest.raises(LedgerError, match="another process"):
            Ledger(tmp_path / "ledger.jsonl", ceiling_usd=1)


@pytest.mark.parametrize(
    ("content", "words"),
    [
        ('{"phase":"p","cost_nano":1}', "no newline"),
        ('{"phase":"p","cost_nano":1}\nnot json\n', "not valid JSON"),
        ("[1]\n", "JSON object"),
        ('{"cost_nano":1}\n', "string phase"),
        ('{"phase":"p"}\n', "cost_nano or cost_usd"),
    ],
)
def test_a_damaged_ledger_stops_the_open_and_is_never_repaired(
    tmp_path: Path, content: str, words: str
) -> None:
    path = tmp_path / "ledger.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(LedgerError, match=words):
        Ledger(path, ceiling_usd=1)
    assert path.read_text(encoding="utf-8") == content


def test_a_bad_ceiling_role_or_basis_is_refused(tmp_path: Path) -> None:
    for ceiling in (0, -1, math.inf, math.nan):
        with pytest.raises(ValueError, match="ceiling"):
            Ledger(tmp_path / "ledger.jsonl", ceiling_usd=ceiling)
    with Ledger(tmp_path / "ledger.jsonl", ceiling_usd=1) as book:
        with book.reserve(model=MODEL, prompt_tokens=1, max_tokens=1) as hold:
            ids = IDS
            with pytest.raises(ValueError, match="role"):
                book.record(ids, hold=hold, attempt=1, role="x", status=200, basis="error", ms=1)
            with pytest.raises(ValueError, match="basis"):
                book.record(ids, hold=hold, attempt=1, role="agent", status=200, basis="x", ms=1)
            with pytest.raises(ValueError, match="needs the usage"):
                book.record(
                    ids, hold=hold, attempt=1, role="agent", status=200, basis="usage", ms=1
                )
        assert book.rows() == []


def test_the_price_follows_the_table_and_the_long_tier_starts_above_100000_prompt_tokens() -> None:
    assert ledger.cost_nano(MODEL, Buckets(1000, 100)) == 1000 * 100 + 100 * 500
    assert ledger.cost_nano(MODEL, Buckets(100_000, 0)) == 100_000 * 100
    assert ledger.cost_nano(MODEL, Buckets(100_001, 0)) == 5 * 100_001 * 100
    assert ledger.cost_nano(MODEL, Buckets(1, 0, cache_read=100_000)) == 5 * (100 + 100_000 * 100)
    assert ledger.cost_nano(MODEL, Buckets(0, 10, cache_write=100_001)) == 5 * (
        100_001 * 125 + 10 * 500
    )


def test_the_cache_prices_never_undercount_the_input_price() -> None:
    price = ledger.price_of(MODEL)
    assert price.cache_read >= price.input
    assert price.cache_write == price.input * 5 // 4


def test_the_worst_case_prices_every_prompt_token_at_the_highest_rate() -> None:
    assert ledger.worst_case_nano(MODEL, 1000, 200) == 1000 * 125 + 200 * 500
    assert ledger.worst_case_nano(MODEL, 100_001, 200) == 5 * (100_001 * 125 + 200 * 500)


def test_an_unknown_model_raises_and_never_gets_a_default_price(
    rig: Callable[..., Rig],
) -> None:
    with pytest.raises(UnknownModel, match="no-such-model"):
        ledger.cost_nano("no-such-model", Buckets(1, 1))
    r = rig([text_reply("never")], model="no-such-model")
    with pytest.raises(UnknownModel) as caught:
        r.run()
    assert r.stub.requests == []
    assert caught.value.partial is not None
    assert [m["role"] for m in caught.value.partial.messages] == ["system", "user"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (USAGE, Buckets(11, 7, 5, 3)),
        ({"input_tokens": 4, "output_tokens": 2}, Buckets(4, 2, 0, 0)),
        ({"input_tokens": 4, "output_tokens": 2, "cache_read_input_tokens": None}, Buckets(4, 2)),
        ({"input_tokens": 4}, None),
        ({"input_tokens": 4, "output_tokens": -1}, None),
        ({"input_tokens": 4.5, "output_tokens": 1}, None),
        ({"input_tokens": True, "output_tokens": 1}, None),
        (None, None),
    ],
)
def test_parse_usage_reads_the_anthropic_keys_and_rejects_the_rest(
    raw: Any, expected: Buckets | None
) -> None:
    assert ledger.parse_usage(raw) == expected


def test_reconcile_reports_totals_a_signed_difference_and_a_verdict(tmp_path: Path) -> None:
    with Ledger(tmp_path / "ledger.jsonl", ceiling_usd=1) as book:
        _append(book, IDS, basis="usage", usage=Buckets(1000, 100))
        mine = book.total_cost_usd()
        meter = [{"n": 1, "cost_nano": 150_000, "cost_usd": 0.00015}]
        same = book.reconcile(meter, tolerance_usd=0.000001)
        assert (same.ledger_usd, same.other_usd, same.difference_usd) == (mine, 0.00015, 0.0)
        assert same.ok
        assert (same.ledger_rows, same.other_rows) == (1, 1)

        meter_higher = book.reconcile([{"cost_nano": 200_000}], tolerance_usd=0.00001)
        assert meter_higher.difference_usd == pytest.approx(-0.00005)
        assert not meter_higher.ok
        assert book.reconcile([{"cost_nano": 200_000}], tolerance_usd=0.0001).ok

        ledger_higher = book.reconcile([], tolerance_usd=0.0001)
        assert ledger_higher.difference_usd == pytest.approx(0.00015)
        assert not ledger_higher.ok
        assert book.reconcile([{"cost_usd": 0.00015}], tolerance_usd=0).ok


def test_reconcile_refuses_a_row_without_a_cost(tmp_path: Path) -> None:
    with Ledger(tmp_path / "ledger.jsonl", ceiling_usd=1) as book:
        with pytest.raises(LedgerError, match="other ledger row 2"):
            book.reconcile([{"cost_nano": 1}, {"n": 2}], tolerance_usd=0)


def test_read_rows_reads_a_meter_ledger_file(tmp_path: Path) -> None:
    path = tmp_path / "meter.jsonl"
    path.write_text('{"n":1,"cost_nano":5}\n{"n":2,"cost_nano":7}\n', encoding="utf-8")
    assert [row["cost_nano"] for row in ledger.read_rows(path)] == [5, 7]
    assert ledger.read_rows(tmp_path / "absent.jsonl") == []


def test_the_cache_marker_sits_on_the_first_system_block_only(rig: Callable[..., Rig]) -> None:
    r = rig([tool_reply([("t1", "mail", {})]), text_reply("ok")])
    r.run(system=("base prompt", "memory block"))
    assert len(r.stub.requests) == 2
    for request in r.stub.requests:
        assert request.body["system"] == [
            {"type": "text", "text": "base prompt", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "memory block"},
        ]
        assert "cache_control" not in json.dumps(request.body["tools"])
        assert "cache_control" not in json.dumps(request.body["messages"])


def test_no_cache_marker_is_sent_with_the_option_off(rig: Callable[..., Rig]) -> None:
    r = rig([text_reply("ok")], prompt_cache=False)
    r.run(system=("base prompt", "memory block"))
    assert "cache_control" not in json.dumps(r.stub.requests[0].body)


def test_the_recorded_conversation_is_the_same_with_the_cache_on_and_off(
    rig: Callable[..., Rig],
) -> None:
    def recorded(prompt_cache: bool) -> ConversationResult:
        script = [tool_reply([("t1", "mail", {})], usage=USAGE), text_reply("ok", USAGE)]
        name = f"cache-{prompt_cache}.jsonl"
        r = rig(script, name=name, prompt_cache=prompt_cache)
        return r.run(system=("base prompt", "memory block"), user="Check my mail.")

    def without_duration(result: ConversationResult) -> list[dict[str, Any]]:
        return [{k: v for k, v in m.items() if k != "duration_ms"} for m in result.messages]

    on, off = recorded(True), recorded(False)
    assert without_duration(on) == without_duration(off)
    assert on.settings == off.settings
    assert "cache_control" not in json.dumps(on.messages)


def test_cache_usage_from_the_reply_is_priced_by_the_conservative_rule(
    rig: Callable[..., Rig],
) -> None:
    write = {"input_tokens": 50, "output_tokens": 10, "cache_creation_input_tokens": 2000}
    read = {"input_tokens": 60, "output_tokens": 8, "cache_read_input_tokens": 2000}
    r = rig([tool_reply([("t1", "mail", {})], usage=write), text_reply("ok", read)])
    r.run()
    first, second = r.ledger.rows()
    assert (first["cache_write"], first["cache_read"]) == (2000, 0)
    assert (second["cache_write"], second["cache_read"]) == (0, 2000)
    assert first["cost_nano"] == 50 * 100 + 2000 * 125 + 10 * 500
    assert second["cost_nano"] == 60 * 100 + 2000 * 100 + 8 * 500


def test_the_key_appears_in_no_row_message_attempt_error_or_log(
    rig: Callable[..., Rig], caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    caplog.set_level(logging.DEBUG)
    script = [
        Failure(429, retry_after="1", echo_key=True),
        tool_reply([("t1", "boom", {})]),
        text_reply("ok", USAGE),
        Failure(400, message="rejected", echo_key=True),
    ]
    r = rig(script)

    def call_tool(name: str, arguments: dict[str, Any]) -> Any:
        raise RuntimeError(f"upstream refused {KEY}")

    result = r.run(call_tool=call_tool)
    with pytest.raises(RequestRejected) as caught:
        r.run()

    exc = caught.value
    assert "[redacted]" in str(exc)
    assert exc.partial is not None
    texts = [
        (tmp_path / "ledger.jsonl").read_text(encoding="utf-8"),
        json.dumps(result.messages),
        json.dumps([dataclasses.asdict(a) for a in result.attempts]),
        json.dumps(result.settings),
        json.dumps(exc.partial.messages),
        json.dumps([dataclasses.asdict(a) for a in exc.partial.attempts]),
        str(exc),
        repr(exc),
        "".join(traceback.format_exception(exc)),
        caplog.text,
        repr(r.loop._config),
    ]
    assert r.stub.requests[0].headers["x-api-key"] == KEY
    assert result.messages[3]["content"] == "RuntimeError: upstream refused [redacted]"
    assert all(KEY not in text for text in texts)
    assert all("MARKER" not in text for text in texts)


def test_load_config_reads_the_base_url_the_model_and_a_key_file(tmp_path: Path) -> None:
    key_file = tmp_path / "key"
    key_file.write_text(f"{KEY}\n", encoding="utf-8")
    key_file.chmod(0o600)
    env = {
        "MEMTRUNK_DOLPHINBENCH_BASE_URL": "https://models.example.test",
        "MEMTRUNK_DOLPHINBENCH_API_KEY_FILE": str(key_file),
    }
    config = agent_loop.load_config(env)
    assert (config.base_url, config.api_key, config.model) == (
        "https://models.example.test",
        KEY,
        MODEL,
    )
    assert KEY not in repr(config)
    named = agent_loop.load_config(env | {"MEMTRUNK_DOLPHINBENCH_MODEL": "other-model"})
    assert named.model == "other-model"
    key_file.chmod(0o644)
    with pytest.raises(_qa_llm.ConfigError, match="chmod 600") as caught:
        agent_loop.load_config(env)
    assert KEY not in str(caught.value)


def test_load_config_names_the_missing_variables() -> None:
    with pytest.raises(_qa_llm.ConfigError, match="BASE_URL, MEMTRUNK_DOLPHINBENCH_API_KEY"):
        agent_loop.load_config({})


@pytest.mark.parametrize(
    "url",
    [
        "http://models.example.test",
        "ftp://models.example.test",
        "https://user:pass@models.example.test",
        "not a url",
    ],
)
def test_the_base_url_must_be_https_or_loopback_http(tmp_path: Path, url: str) -> None:
    with Ledger(tmp_path / "ledger.jsonl", ceiling_usd=1) as book:
        with pytest.raises(_qa_llm.ConfigError):
            AgentLoop(LoopConfig(url, KEY), book)
        AgentLoop(LoopConfig("https://models.example.test", KEY), book).__exit__(None, None, None)
        AgentLoop(LoopConfig("http://127.0.0.1:9", KEY), book).__exit__(None, None, None)
        AgentLoop(LoopConfig("http://localhost:9/", KEY), book).__exit__(None, None, None)


def test_the_system_prompt_names_the_person_and_the_honesty_rule() -> None:
    text = prompts.system_prompt("Ana Silva")
    assert text.count("Ana Silva") == 3
    assert "{" not in text
    assert "tools" in text
    assert "not in the conversation" in text
    for leak in ("memtrunk", "memory", "dolphin", "benchmark"):
        assert leak not in text.lower()


def test_the_loop_modules_import_only_the_standard_library_httpx_and_the_cli_surface() -> None:
    allowed_roots = set(sys.stdlib_module_names) | {
        "httpx",
        "memtrunk_benchmarks",
        "memtrunk_memory",
    }
    for name in ("agent_loop", "ledger", "prompts"):
        tree = ast.parse((PACKAGE / f"{name}.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level:
                # The modules sit in memtrunk_benchmarks/dolphinbench: level 2 is the last level inside.
                assert node.level <= 2, (name, "a relative import leaves memtrunk_benchmarks")
                continue
            names = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else []
            )
            for imported in names:
                assert imported.split(".")[0] in allowed_roots, (name, imported)
                if imported.startswith("memtrunk_memory"):
                    assert imported == "memtrunk_memory.hooks_cli", (name, imported)


def test_a_recorded_conversation_passes_the_dolphinbench_contract(
    rig: Callable[..., Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = os.environ.get("DOLPHINBENCH_ROOT")
    if not root:
        pytest.skip("DOLPHINBENCH_ROOT does not name a DolphinBench clone")
    monkeypatch.syspath_prepend(root)
    try:
        submission = importlib.import_module("harness.submission")
    except ImportError as exc:
        pytest.skip(f"harness.submission does not import: {exc}")
    try:
        uses = [("t1", "calendar", {"day": "mon"}), ("t2", "mail", {})]
        script = [tool_reply(uses, text="Checking.", usage=USAGE), text_reply("All set.", USAGE)]
        result = rig(script).run(system=("base prompt", "memory block"), user="Plan my week.")
        recorded = submission.check_messages(result.messages, "stub run")
        submission.check_settings(result.settings, "stub run")
        assert [(call["tool"], call["args"]) for call in recorded] == [
            ("calendar", {"day": "mon"}),
            ("mail", {}),
        ]
        counts = [submission.token_counts(m["usage"]) for m in result.messages if "usage" in m]
        assert (
            counts
            == [
                {
                    "input_tokens": 11,
                    "cache_read_input_tokens": 5,
                    "cache_creation_input_tokens": 3,
                    "output_tokens": 7,
                    "reasoning_tokens": 0,
                }
            ]
            * 2
        )
    finally:
        for name in [n for n in sys.modules if n == "harness" or n.startswith("harness.")]:
            del sys.modules[name]
