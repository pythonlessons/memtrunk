"""A hook never downloads the model. With an empty cache and a working network, each hook that can
embed prints one line, runs lexical and calls no download function. A consolidate hook with no
summarizer key does no work that needs the model, so it prints nothing."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from memtrunk_memory.clients import local_embedder
from memtrunk_memory.clients.local_embedder import LocalEmbedder, model_cached

LINE = (
    "memtrunk hook: the embedding model is not installed, recall runs lexical. "
    "Run: memtrunk model fetch"
)
EVENT = {
    "session_id": "s1",
    "cwd": "/work/zorblax",
    "prompt": "What is the zorblaxian flumph allocator limit?",
    "last_assistant_message": "The zorblaxian flumph allocator limit is 48 megabytes.",
}
LAUNCHER = """
import importlib.util
import os
import sys
import types

real_find_spec = importlib.util.find_spec
importlib.util.find_spec = lambda name, *a: object() if name == "fastembed" else real_find_spec(name, *a)

hub = types.ModuleType("huggingface_hub")


def snapshot_download(*args, **kwargs):
    with open(os.environ["DOWNLOAD_CALLS"], "a") as calls:
        calls.write("snapshot_download\\n")
    raise RuntimeError("a hook must not download")


hub.snapshot_download = snapshot_download
sys.modules["huggingface_hub"] = hub

class TextEmbedding:
    list_supported_models = staticmethod(lambda: [])
    add_custom_model = staticmethod(lambda **kwargs: None)

    def __init__(self, *args, **kwargs):
        raise RuntimeError("the model must not load")


fastembed = types.ModuleType("fastembed")
fastembed.TextEmbedding = TextEmbedding
description = types.ModuleType("fastembed.common.model_description")
description.ModelSource = lambda **kwargs: kwargs
description.PoolingType = {"MEAN": "MEAN"}
sys.modules |= {
    "fastembed": fastembed,
    "fastembed.common": types.ModuleType("fastembed.common"),
    "fastembed.common.model_description": description,
}

from memtrunk_memory.__main__ import main

main(sys.argv[1:])
"""


def _pin_files(cache_dir: Path, *, skip: str | None = None) -> None:
    snapshot = (
        cache_dir
        / local_embedder._REPO_DIR
        / "snapshots"
        / local_embedder.LOCAL_MODEL_SPEC["revision"]
    )
    for rel in local_embedder.LOCAL_MODEL_FILES:
        if rel != skip:
            (snapshot / rel).parent.mkdir(parents=True, exist_ok=True)
            (snapshot / rel).write_bytes(b"x")


def test_model_cached_needs_every_pinned_file(tmp_path: Path) -> None:
    cache_dir = tmp_path / "models"
    assert not model_cached(cache_dir)
    _pin_files(cache_dir, skip="tokenizer.json")
    assert not model_cached(cache_dir)
    assert not LocalEmbedder(cache_dir).cached
    _pin_files(cache_dir)
    assert model_cached(cache_dir)
    assert LocalEmbedder(cache_dir).cached


SUMMARIZER = {"MEMORY_SUMMARIZER_API_KEY": "sk-test-not-real"}


@pytest.mark.parametrize(
    ("argv", "extra_env", "lines"),
    [
        (["capture-turn"], {}, [LINE]),
        (["recall"], {}, [LINE]),
        (["consolidate"], SUMMARIZER, [LINE]),
        (["consolidate", "--wait"], SUMMARIZER, [LINE]),
        (["consolidate"], {}, []),
        (["consolidate", "--wait"], {}, []),
    ],
    ids=[
        "capture-turn",
        "recall",
        "consolidate-with-key",
        "consolidate-wait-with-key",
        "consolidate-no-key",
        "consolidate-wait-no-key",
    ],
)
def test_a_hook_with_an_empty_cache_downloads_nothing_and_says_so_only_when_it_embeds(
    tmp_path: Path, argv: list[str], extra_env: dict[str, str], lines: list[str]
) -> None:
    calls = tmp_path / "download-calls.txt"
    launcher = tmp_path / "launcher.py"
    launcher.write_text(LAUNCHER)
    event_file = tmp_path / f"event-{uuid.uuid4().hex}.json"
    event_file.write_text(json.dumps(EVENT))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MEMORY_", "MEMTRUNK_", "HF_"))}
    env |= {
        "PYTHONPATH": os.pathsep.join(sys.path),
        "HOME": str(tmp_path / "home"),
        "MEMORY_LOCAL_EMBEDDER_CACHE_DIR": str(tmp_path / "empty-cache"),
        "MEMORY_RERANKER_PROVIDER": "none",
        "DOWNLOAD_CALLS": str(calls),
        **extra_env,
    }
    command = [
        sys.executable,
        str(launcher),
        "hook",
        *argv,
        "--time-limit",
        "120",
        "--data-dir",
        str(tmp_path / "data"),
    ]
    with event_file.open() as stdin:
        done = subprocess.run(
            command, stdin=stdin, capture_output=True, text=True, env=env, timeout=120
        )
    assert done.returncode == 0, done.stderr
    assert done.stderr.splitlines() == lines
    assert not calls.exists()
    assert not (tmp_path / "empty-cache").exists()
