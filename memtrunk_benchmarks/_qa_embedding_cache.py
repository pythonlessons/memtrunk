"""The embedding cache of a benchmark run: the file that it uses and what the manifest records.

The cache holds the vector of each text that the local embedder embedded. A second run embeds only
the texts that are new. The cache belongs to the in-process local embedder, so the runner sets it
only for ``MEMORY_EMBEDDING_PROVIDER=local``.

The file for a run comes from the first of these that is set:

1. The flag ``--embedding-cache PATH``. The value ``off`` turns the cache off.
2. The exported variable ``MEMORY_EMBEDDING_CACHE_PATH``.
3. The file ``embeddings.sqlite3`` in the bench cache directory. That directory is
   ``$MEMTRUNK_BENCH_CACHE``, or ``~/.memtrunk/bench-cache`` when the variable is empty.

The manifest block records the setting and the counters, and never the path.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import logging
import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Final

from memtrunk_memory.hooks_cli import (
    embedding_cache_stats,
    reset_embedding_cache_stats,
)

from . import _qa_store

logger = logging.getLogger(__name__)

KEY: Final = "embedding_cache"
VARIABLE: Final = "MEMORY_EMBEDDING_CACHE_PATH"
DIRECTORY_VARIABLE: Final = "MEMTRUNK_BENCH_CACHE"
DEFAULT_DIRECTORY: Final = "~/.memtrunk/bench-cache"
FILE_NAME: Final = "embeddings.sqlite3"
OFF: Final = "off"
MODE: Final = "single-text"
COUNTERS: Final = ("hits", "misses", "errors", "stored")


def flag_value(text: str) -> str:
    """The argparse type of ``--embedding-cache``: ``off`` or a non-empty path."""
    if not text:
        raise argparse.ArgumentTypeError("give a file path or 'off'")
    return text


def cache_directory() -> Path:
    return Path(os.environ.get(DIRECTORY_VARIABLE) or DEFAULT_DIRECTORY).expanduser().absolute()


@functools.cache
def _warn_no_home() -> None:
    logger.warning(
        "the home directory is unknown, so the embedding cache is off for this run. "
        "Set %s or pass --embedding-cache PATH",
        DIRECTORY_VARIABLE,
    )


def configured_path(flag: str | None) -> str:
    """The cache file for this run, or an empty string when the cache is off.

    The cache is off when the flag says off, and when the default directory has no home."""
    if flag == OFF:
        return ""
    if flag:
        return str(Path(flag).expanduser().absolute())
    try:
        return os.environ.get(VARIABLE) or str(cache_directory() / FILE_NAME)
    except RuntimeError:
        _warn_no_home()
        return ""


def record(flag: str | None, provider: str) -> dict[str, Any]:
    """The manifest block of a launch that has counted nothing yet.

    ``pathSet`` says that a file was chosen. ``enabled`` says that the cache is on, which needs the
    local provider. A chosen file with another provider is ``pathSet`` and not ``enabled``."""
    path_set = bool(configured_path(flag))
    return {
        "enabled": path_set and provider == "local",
        "provider": provider,
        "pathSet": path_set,
        "mode": MODE,
        **dict.fromkeys(COUNTERS, 0),
    }


def _counters(block: Mapping[str, Any] | None) -> dict[str, int]:
    return {name: int((block or {}).get(name, 0)) for name in COUNTERS}


def since(before: Mapping[str, int]) -> dict[str, int]:
    """The counters that this process added since *before*."""
    now = embedding_cache_stats()
    return {name: now[name] - before[name] for name in COUNTERS}


@contextlib.contextmanager
def session(run: _qa_store.RunDir, manifest: dict[str, Any], flag: str | None) -> Iterator[None]:
    """Set the cache for the engine of this launch, and write its counters into the manifest.

    The engine reads the variable when it starts, so enter this before the engine starts. The
    counters of an earlier launch stay in the manifest, so a resumed run adds to them. The manifest
    is written when the block ends, also when the stage fails."""
    provider = os.environ.get("MEMORY_EMBEDDING_PROVIDER", "remote")
    current = record(flag, provider)
    stored = manifest.get(KEY) or {}
    before = _counters(stored)
    if current["enabled"]:
        os.environ[VARIABLE] = configured_path(flag)
    elif flag == OFF:
        os.environ.pop(VARIABLE, None)
    reset_embedding_cache_stats()
    try:
        yield
    finally:
        now = embedding_cache_stats()
        manifest[KEY] = {
            **current,
            "enabled": current["enabled"] or bool(stored.get("enabled")),
            "pathSet": current["pathSet"] or bool(stored.get("pathSet")),
            **{name: before[name] + now[name] for name in COUNTERS},
        }
        run.write_json("manifest.json", manifest)


def merged(blocks: list[Mapping[str, Any]]) -> dict[str, Any]:
    """The block of a joined run: the counters add up, and the flags are true when any shard has one."""
    return {
        "enabled": any(bool(block.get("enabled")) for block in blocks),
        "provider": blocks[0]["provider"],
        "pathSet": any(bool(block.get("pathSet")) for block in blocks),
        "mode": MODE,
        **{name: sum(_counters(block)[name] for block in blocks) for name in COUNTERS},
    }
