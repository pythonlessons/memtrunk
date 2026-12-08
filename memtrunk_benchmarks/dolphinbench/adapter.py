"""The harness adapter of the DolphinBench runner: MemTrunk memory behind a direct Messages API loop.

The runner loads ``MemTrunkHarness`` as ``module:factory`` and calls it with the options and the
run output directory. The constructor only checks the options. It opens no file, reads no secret
and makes no network or database call. The first ``run_interaction`` reads the endpoint settings
and the spend ceiling from the environment, so a bad value stops the run before any request.

During ingestion each interaction recalls from the memory of the persona, adds the recall block to
the system prompt, runs one conversation and then writes the turn into memory. ``hooks`` mode
writes it in the shape of the installed hooks. ``raw`` mode stores the verbatim turn. During tests
each interaction runs on a private copy of the frozen memory with every write blocked. The model
may also call the read-only memory tools there.

The runner calls this class from a plain thread and MCP needs an event loop. The calling thread
runs the event loop and the MCP connection. One worker thread without an event loop runs the model
loop and every memory call. The worker routes an app tool call back to the event loop. The memory
facade needs one thread for its whole life, so ``freeze`` and ``verify_checkpoint`` use the worker
too.

The spend ceiling, the key and the base URL come from the environment and stay out of the options
and out of ``identity``, because both are part of the run fingerprint. The ledger sits in the run
output directory, so ``total_cost_usd`` works after a restart.
"""

from __future__ import annotations

import asyncio
import dataclasses
import importlib
import importlib.metadata
import math
import os
import queue
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from contextlib import AbstractAsyncContextManager, ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final, Protocol

from .. import _qa_llm
from . import agent_loop, ledger, prompts
from .agent_loop import AgentLoop, ConversationResult
from .ledger import CallIds, Ledger
from .memory import PROJECT, VIEW_TOOLS, MemoryHarness, MemoryHarnessError

ADAPTER_NAME: Final = "memtrunk-dolphinbench"
ADAPTER_VERSION: Final = 1
BUDGET_ENV: Final = f"{agent_loop.ENV}BUDGET_USD"
ARM: Final = "memtrunk"
MEMORY_MODES: Final = ("hooks", "raw")
PHASES: Final = ("ingestion", "tests")
OPTION_KEYS: Final = ("arm", "model", "memory_mode", "max_tokens", "max_turns")
STOP_POLL_SECONDS: Final = 0.25
_DEFAULTS: Final = agent_loop.LoopConfig(base_url="", api_key="")
# The local engine picks an unset embedding provider by a rule at run time, so the name "unset" is
# the honest value here. The checkpoint of each persona records the provider that the engine used.
UNSET: Final = "unset"
_MEMORY_DISTRIBUTIONS: Final = ("memtrunk-memory", "memtrunk")


class Host(Protocol):
    """What the adapter needs from the DolphinBench release, loaded when a run starts."""

    connect_apps: Callable[[Mapping[str, Any]], AbstractAsyncContextManager[Any]]
    InteractionRecord: Callable[..., Any]


class InteractionAborted(BaseException):
    """The thread that owns the event loop left the interaction. The model loop must stop."""


class AppToolError(Exception):
    """The app answered with a tool error. The message is the text that the app returned."""


class ToolNotOffered(Exception):
    """The model called a tool that this conversation did not offer."""


@dataclass(frozen=True, slots=True)
class Options:
    arm: str
    model: str
    memory_mode: str
    max_tokens: int
    max_turns: int


def _positive_int(options: Mapping[str, Any], key: str, default: int) -> int:
    value = options.get(key, default)
    if type(value) is not int or value < 1:
        raise _qa_llm.ConfigError(f"the option {key} must be a positive integer")
    return value


def checked_options(raw: Mapping[str, Any] | None) -> Options:
    """The options of a run. Raise ConfigError for an unknown key or a value that cannot work."""
    options = dict(raw or {})
    if unknown := sorted(map(str, set(options) - set(OPTION_KEYS))):
        raise _qa_llm.ConfigError(
            f"unknown options: {', '.join(unknown)}. Allowed options: {', '.join(OPTION_KEYS)}"
        )
    if (arm := options.get("arm", ARM)) != ARM:
        raise _qa_llm.ConfigError(
            f"the arm {arm!r} is not available: only {ARM!r} exists, "
            "and the control arm is not implemented yet"
        )
    model = options.get("model", agent_loop.DEFAULT_MODEL)
    if not isinstance(model, str) or not model.strip():
        raise _qa_llm.ConfigError("the option model must be a non-empty string")
    ledger.price_of(model)
    if (mode := options.get("memory_mode", MEMORY_MODES[0])) not in MEMORY_MODES:
        raise _qa_llm.ConfigError(
            f"the option memory_mode must be one of: {', '.join(MEMORY_MODES)}"
        )
    return Options(
        arm,
        model,
        mode,
        _positive_int(options, "max_tokens", _DEFAULTS.max_tokens),
        _positive_int(options, "max_turns", _DEFAULTS.max_turns),
    )


def budget_usd(env: Mapping[str, str]) -> float:
    """The spend ceiling in USD. A missing or invalid value raises ConfigError."""
    raw = env.get(BUDGET_ENV)
    try:
        value = float(raw) if raw else math.nan
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value <= 0:
        raise _qa_llm.ConfigError(
            f"set {BUDGET_ENV} to the spend ceiling in USD, a number above 0"
        )
    return value


def _memory_version() -> str:
    for name in _MEMORY_DISTRIBUTIONS:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    raise _qa_llm.ConfigError(
        f"none of these packages is installed: {', '.join(_MEMORY_DISTRIBUTIONS)}"
    )


def _load_host() -> Host:
    """Load the host modules of the DolphinBench release. They are not part of this package."""
    return SimpleNamespace(
        connect_apps=importlib.import_module("examples.mcp_connection").connect_apps,
        InteractionRecord=importlib.import_module("harness.adapter").InteractionRecord,
    )


def _loop_tool(
    name: str, description: str | None, schema: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "name": name,
        "description": description or "",
        "input_schema": dict(schema),
    }


def _app_text(result: Any) -> str:
    """The text of an app result. A block that is not text reads as a short placeholder."""
    text = "\n".join(
        block.text if block.type == "text" else f"[{block.type} content omitted]"
        for block in result.content
    )
    if result.isError:
        raise AppToolError(text or "the app tool failed without a message")
    return text or "[empty result]"


def _router(
    handlers: Mapping[str, Callable[[str, dict[str, Any]], str]],
) -> Callable[[str, dict[str, Any]], str]:
    def route(name: str, arguments: dict[str, Any]) -> str:
        if (handler := handlers.get(name)) is None:
            raise ToolNotOffered(
                f"{name} is not one of the tools offered in this conversation"
            )
        return handler(name, arguments)

    return route


def _require_no_running_loop() -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError("run_interaction cannot run inside a running event loop")


def _system_blocks(persona: str, recalled: str) -> list[str]:
    return [prompts.system_prompt(persona.title())] + (
        [recalled] if recalled.strip() else []
    )


def _with_tools(
    conversation: ConversationResult, tools: list[dict[str, Any]]
) -> ConversationResult:
    """Record the tool definitions that the model saw, as the driver contract asks."""
    settings = {**conversation.settings, "tools": [dict(tool) for tool in tools]}
    return dataclasses.replace(conversation, settings=settings)


def _row_nano(row: Mapping[str, Any]) -> int:
    if type(nano := row.get("cost_nano")) is not int or nano < 0:
        raise ledger.LedgerError("a ledger row has no valid cost_nano")
    return nano


class _Worker:
    """One daemon thread that runs its jobs in order. It starts on the first job."""

    def __init__(self) -> None:
        self._jobs: queue.SimpleQueue[
            tuple[Future[Any], Callable[..., Any], tuple[Any, ...]] | None
        ]
        self._jobs = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def submit(self, function: Callable[..., Any], *args: Any) -> Future[Any]:
        future: Future[Any] = Future()
        with self._lock:
            if self._thread is None:
                self._thread = threading.Thread(target=self._serve, daemon=True)
                self._thread.start()
            self._jobs.put((future, function, args))
        return future

    def call(self, function: Callable[..., Any], *args: Any) -> Any:
        return self.submit(function, *args).result()

    def stop(self) -> None:
        with self._lock:
            thread, self._thread = self._thread, None
        if thread is not None:
            self._jobs.put(None)
            thread.join()

    def _serve(self) -> None:
        while (job := self._jobs.get()) is not None:
            future, function, args = job
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(function(*args))
            except BaseException as exc:  # noqa: BLE001 - the caller gets the error from the future
                future.set_exception(exc)


class MemTrunkHarness:
    """The five DolphinBench methods on top of MemTrunk memory, the model loop and the ledger."""

    def __init__(
        self,
        options: Mapping[str, Any] | None,
        work_dir: Path,
        *,
        host: Host | None = None,
    ) -> None:
        self._options = checked_options(options)
        self._memory_root = Path(work_dir) / "memtrunk"
        self._ledger_path = Path(work_dir) / "ledger.jsonl"
        self._host = host
        self._lock = threading.Lock()
        self._worker = _Worker()
        self._stack = ExitStack()
        self._agent: AgentLoop | None = None
        self._memory: MemoryHarness | None = None
        self._registered = False

    def identity(self) -> dict[str, Any]:
        """JSON-safe data that pins the run. It holds no credential, path, URL or spend ceiling."""
        options = self._options
        return {
            "adapter": {"name": ADAPTER_NAME, "version": ADAPTER_VERSION},
            "reference": f"MemTrunk with {options.model}, direct Messages API harness",
            "arm": options.arm,
            "model": options.model,
            "memory_mode": options.memory_mode,
            "max_tokens": options.max_tokens,
            "max_turns": options.max_turns,
            "thinking": agent_loop.THINKING_OFF["type"],
            "system_prompt_version": prompts.SYSTEM_PROMPT_VERSION,
            "prompt_cache": _DEFAULTS.prompt_cache,
            "price_nano_usd_per_token": dataclasses.asdict(
                ledger.price_of(options.model)
            ),
            "test_memory_tools": list(VIEW_TOOLS),
            "memtrunk_memory_version": _memory_version(),
            "embedding_provider": os.environ.get("MEMORY_EMBEDDING_PROVIDER", UNSET),
            "embedding_model": os.environ.get("MEMORY_EMBEDDING_MODEL", UNSET),
            "reranker_provider": os.environ.get("MEMORY_RERANKER_PROVIDER", UNSET),
            "memory_processing_cost_usd": 0.0,
            "memory_processing_note": (
                "zero. The harness starts no consolidation worker. "
                "A consolidation call only queues the session. No summarizer is configured."
            ),
        }

    def run_interaction(self, request: Any) -> Any:
        """Run one fresh conversation for *request* and return its ``InteractionRecord``.

        A loop error, a ledger error and a memory error pass through unchanged. The adapter does
        not retry. The runner leaves its ``.inflight`` marker, so the interaction needs a manual
        reconcile.
        """
        if request.phase not in PHASES:
            raise ValueError(f"phase must be one of: {', '.join(PHASES)}")
        _require_no_running_loop()
        host = self._host_modules()
        agent = self._agent_loop()
        conversation = asyncio.run(self._interact(request, host, agent))
        return host.InteractionRecord(
            settings=conversation.settings,
            messages=conversation.messages,
            duration_ms=conversation.duration_ms,
            attempts=[dataclasses.asdict(attempt) for attempt in conversation.attempts],
        )

    def freeze(self, persona: str) -> dict[str, Any]:
        """Freeze the memory of *persona*. Refuse a persona with no recorded ingestion call."""
        rows = ledger.read_rows(self._ledger_path)
        if not any(
            r.get("phase") == "ingestion" and r.get("persona") == persona for r in rows
        ):
            raise MemoryHarnessError(
                f"{persona}: the ledger has no ingestion call, so the memory is empty"
            )
        memory = self._memory_harness()
        return self._worker.call(memory.freeze, persona)

    def verify_checkpoint(self, persona: str, checkpoint: Mapping[str, Any]) -> None:
        memory = self._memory_harness()
        self._worker.call(memory.verify, persona, checkpoint)

    def total_cost_usd(self, phase: str) -> float:
        """The cost of *phase* from the ledger file. It needs no endpoint, key or ceiling."""
        if phase not in PHASES:
            raise ValueError(f"phase must be one of: {', '.join(PHASES)}")
        rows = ledger.read_rows(self._ledger_path)
        return (
            sum(_row_nano(row) for row in rows if row.get("phase") == phase)
            / ledger.NANO
        )

    def close(self) -> None:
        """Close the memory, the model client and the ledger. A later run opens them again."""
        with self._lock:
            memory, self._memory, self._agent = self._memory, None, None
        try:
            if memory is not None:
                self._worker.call(memory.close)
        finally:
            self._worker.stop()
            self._stack.close()

    def _host_modules(self) -> Host:
        with self._lock:
            if self._host is None:
                self._host = _load_host()
            return self._host

    def _arm_exit(self) -> None:
        # An atexit callback runs after the interpreter has shut down the thread pools, so the
        # memory teardown fails with "cannot schedule new futures". A threading exit callback
        # runs before that shutdown. It has no unregister call, so close stays safe to repeat.
        # threading._register_atexit is a private stdlib hook. It exists on Python 3.12 to 3.14 and
        # has no fallback, so a missing name fails loudly before any model call.
        if not self._registered:
            threading._register_atexit(self.close)
            self._registered = True

    def _agent_loop(self) -> AgentLoop:
        """The model loop of the process. The first call reads the environment and opens the ledger."""
        with self._lock:
            if self._agent is None:
                ceiling = budget_usd(os.environ)
                config = dataclasses.replace(
                    agent_loop.load_config(os.environ),
                    model=self._options.model,
                    max_tokens=self._options.max_tokens,
                    max_turns=self._options.max_turns,
                )
                with ExitStack() as opened:
                    book = opened.enter_context(
                        Ledger(self._ledger_path, ceiling_usd=ceiling)
                    )
                    self._agent = opened.enter_context(AgentLoop(config, book))
                    self._stack.enter_context(opened.pop_all())
                self._arm_exit()
            return self._agent

    def _memory_harness(self) -> MemoryHarness:
        with self._lock:
            if self._memory is None:
                self._memory = MemoryHarness(self._memory_root)
                self._arm_exit()
            return self._memory

    async def _interact(
        self, request: Any, host: Host, agent: AgentLoop
    ) -> ConversationResult:
        stop = threading.Event()
        loop = asyncio.get_running_loop()
        async with host.connect_apps(request.apps) as session:
            tools = [
                _loop_tool(tool.name, tool.description, tool.inputSchema)
                for tool in (await session.list_tools()).tools
            ]

            def call_app(name: str, arguments: dict[str, Any]) -> str:
                if stop.is_set():
                    raise InteractionAborted
                call = asyncio.run_coroutine_threadsafe(
                    session.call_tool(name, arguments), loop
                )
                while True:
                    try:
                        return _app_text(call.result(timeout=STOP_POLL_SECONDS))
                    except TimeoutError:
                        if stop.is_set():
                            call.cancel()
                            raise InteractionAborted from None

            try:
                job = self._worker.submit(
                    self._converse, request, agent, tools, call_app, stop
                )
                return await asyncio.wrap_future(job)
            finally:
                stop.set()

    def _converse(
        self,
        request: Any,
        agent: AgentLoop,
        app_tools: list[dict[str, Any]],
        call_app: Callable[[str, dict[str, Any]], str],
        stop: threading.Event,
    ) -> ConversationResult:
        """Run on the worker thread: the memory calls and the model loop of one interaction.

        The duration covers the whole call, so memory latency counts too.
        """
        start = time.perf_counter()
        conversation = self._conversation(request, agent, app_tools, call_app, stop)
        elapsed = round((time.perf_counter() - start) * 1000, 1)
        return dataclasses.replace(conversation, duration_ms=elapsed)

    def _conversation(
        self,
        request: Any,
        agent: AgentLoop,
        app_tools: list[dict[str, Any]],
        call_app: Callable[[str, dict[str, Any]], str],
        stop: threading.Event,
    ) -> ConversationResult:
        memory = self._memory_harness()
        persona, message = request.persona, request.dated_message
        session_id = f"{request.phase}-{persona}-{request.interaction_id}"
        ids = CallIds(request.phase, persona, request.interaction_id)
        if request.phase == "tests":
            with memory.frozen_view(persona) as view:
                view_tools = [
                    _loop_tool(
                        spec["name"], spec.get("description"), spec["inputSchema"]
                    )
                    for spec in view.tool_specs
                ]

                def call_view(name: str, arguments: dict[str, Any]) -> str:
                    return view.call(name, arguments | {"project": PROJECT})

                route = _router(
                    {t["name"]: call_app for t in app_tools}
                    | {t["name"]: call_view for t in view_tools}
                )
                tools = app_tools + view_tools
                conversation = agent.run(
                    ids=ids,
                    system=_system_blocks(
                        persona, view.recall_block(message, session_id)
                    ),
                    user_message=message,
                    tools=tools,
                    call_tool=route,
                )
                return _with_tools(conversation, tools)
        recalled = memory.recall(persona, message, session_id)
        conversation = agent.run(
            ids=ids,
            system=_system_blocks(persona, recalled.formatted),
            user_message=message,
            tools=app_tools,
            call_tool=_router({t["name"]: call_app for t in app_tools}),
        )
        if stop.is_set():
            raise InteractionAborted
        answer = conversation.messages[-1]["content"]
        if self._options.memory_mode == "raw":
            memory.remember(
                persona, session_id, f"User: {message}\nAssistant: {answer}"
            )
        else:
            memory.capture_turn(
                persona,
                session_id,
                request.interaction_id,
                message,
                answer,
                ts=request.narrative_time,
            )
            memory.queue_consolidation(persona, session_id)
        return _with_tools(conversation, app_tools)
