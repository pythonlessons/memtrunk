"""Measure a DolphinBench release without a model call. Run it as a subprocess, never import it.

``python -m memtrunk_benchmarks.dolphinbench.host_probe CLONE`` loads the release files and starts
the local app server of each persona. It prints one JSON object with the counts and the real size
of the tool definitions in the shape that the adapter records. ``PYTHONPATH`` must hold the clone.
The current directory must be a directory outside the clone.

The host modules load with ``importlib.import_module``. This package never imports them statically.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from .adapter import _loop_tool

PERSONAS: Final = ("morgan", "alex", "riley")


def compact_bytes(value: Any) -> int:
    """The size of *value* as the submission writer encodes it."""
    return len(
        json.dumps(
            value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
    )


def _scope(spec: Mapping[str, Any]) -> set[str] | None:
    scope = spec.get("tools")
    if scope is None:
        return None
    return {tool if isinstance(tool, str) else tool["name"] for tool in scope}


def persona_counts(
    release: Mapping[str, Any], sizes: Mapping[str, int]
) -> dict[str, Any]:
    """Counts and character totals of one persona, and the tool bytes that each test would see."""
    tests = release["tests"]
    scopes = [_scope(spec) for spec in tests]
    return {
        "sessions": len(release["sessions"]),
        "tests": len(tests),
        "session_chars": sum(len(spec["messages"][0]) for spec in release["sessions"]),
        "test_chars": sum(len(spec["test"]) for spec in tests),
        "test_tool_bytes": [
            sum(size for name, size in sizes.items() if scope is None or name in scope)
            for scope in scopes
        ],
    }


async def _tool_sizes(runner: Any, connect_apps: Any, persona: str) -> dict[str, int]:
    apps = runner._apps("ingestion", persona, "size-check", {"mock_state": {}})
    async with connect_apps(apps) as session:
        tools = (await session.list_tools()).tools
    return {
        tool.name: compact_bytes(
            _loop_tool(tool.name, tool.description, tool.inputSchema)
        )
        for tool in tools
    }


async def probe(clone: Path) -> dict[str, Any]:
    submission = importlib.import_module("harness.submission")
    runner_module = importlib.import_module("harness.runner")
    connect_apps = importlib.import_module("examples.mcp_connection").connect_apps
    offline = importlib.import_module("examples.offline_adapter").OfflineAdapter
    release = submission.read_release(clone)
    personas: dict[str, Any] = {}
    for persona in PERSONAS:
        with tempfile.TemporaryDirectory(prefix="dolphinbench-probe-") as temporary:
            directory = Path(temporary)
            runner = runner_module.Runner(
                {},
                directory,
                offline({}, directory),
                identity={"probe": True},
                release_root=runner_module.ROOT,
            )
            sizes = await _tool_sizes(runner, connect_apps, persona)
        personas[persona] = {
            "tool_count": len(sizes),
            "tool_bytes": sum(sizes.values()),
            **persona_counts(release[persona], sizes),
        }
    return {"model_calls": 0, "personas": personas}


def main(argv: Sequence[str]) -> int:
    if len(argv) != 1:
        print(
            "usage: python -m memtrunk_benchmarks.dolphinbench.host_probe CLONE",
            file=sys.stderr,
        )
        return 2
    print(json.dumps(asyncio.run(probe(Path(argv[0])))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
