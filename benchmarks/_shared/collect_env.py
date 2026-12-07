#!/usr/bin/env python3
"""Print the environment of a benchmark run as JSON.

Usage: collect_env.py [--benchmark NAME] [--repo DIR] [--out FILE]

The report holds the versions of Python and of the packages, the operating system, the processor,
the git commit and a dirty flag, and 16-character hash prefixes of the files that decide a score:
the reader prompts, the judge prompt, the gate weights file and the embedding model files. It
holds no host name, no user name, no path and no secret.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bench_profile import PROFILES

PACKAGES = ("memtrunk", "memtrunk-memory", "httpx", "numpy", "fastembed", "onnxruntime")
PREFIX = 16
REPOSITORY = Path(__file__).resolve().parents[2]
DIRTY_EXCLUDES = tuple(
    f"benchmarks/{name}/{part}" for name in PROFILES for part in ("results", "runs", "data")
)


def prefix(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:PREFIX]


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def git(repo: Path, *arguments: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), *arguments],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def git_dirty(repo: Path) -> bool | None:
    """True when the work tree has changes. The committed results and the local files do not count."""
    excludes = [f":(top,exclude){path}" for path in DIRTY_EXCLUDES]
    status = git(repo, "status", "--porcelain", "--", ".", *excludes)
    return None if status is None else bool(status)


def git_state(repo: Path) -> dict[str, Any]:
    commit = git(repo, "rev-parse", "HEAD")
    return {
        "commit": commit[:PREFIX] if commit else None,
        "tree": (tree[:PREFIX] if (tree := git(repo, "rev-parse", "HEAD^{tree}")) else None),
        "dirty": git_dirty(repo),
    }


def prompt_hashes(benchmark: str = "locomo") -> dict[str, Any]:
    try:
        from memtrunk_benchmarks import (  # noqa: PLC0415 -- optional install
            _qa_judge,
            _qa_llm,
            _qa_render,
        )
    except ImportError:
        return {"error": "memtrunk_benchmarks is not importable"}
    reader = {
        f"reader_{name}": prefix(prompt.text.encode("utf-8"))
        for name, prompt in _qa_llm.READER_PROMPTS.items()
    }
    if benchmark == "longmemeval":
        judge = {
            f"judge_{name}": prefix(text.encode("utf-8"))
            for name, text in sorted(_qa_judge.LME_TEMPLATES.items())
        }
    else:
        judge = {"judge": prefix(_qa_judge.MEM0_ACCURACY_PROMPT.encode("utf-8"))}
    product = {"reader_product": prefix(_qa_render.PRODUCT_TEMPLATE.encode("utf-8"))}
    return reader | product | judge


def gate_weights() -> dict[str, str | None]:
    try:
        from memtrunk_memory.shared import selection_artifact  # noqa: PLC0415 -- optional install
    except ImportError:
        return {}
    directory = selection_artifact.bundled_directory()
    files = sorted(directory.glob("*.json")) if directory else []
    return {file.name[:PREFIX]: prefix(file.read_bytes()) for file in files}


def model_files() -> dict[str, Any]:
    try:
        from memtrunk_memory.clients import local_embedder  # noqa: PLC0415 -- optional install
    except ImportError:
        return {"error": "memtrunk_memory is not importable"}
    configured = os.environ.get("MEMORY_LOCAL_EMBEDDER_CACHE_DIR") or "~/.memtrunk/models"
    try:
        snapshot = local_embedder._snapshot_dir(local_embedder.resolve_cache_dir(configured))
    except local_embedder.LocalModelError:
        return {"model": local_embedder.LOCAL_MODEL_NAME, "files": None}
    return {
        "model": local_embedder.LOCAL_MODEL_NAME,
        "files": {
            relative: prefix(path.read_bytes()) if (path := snapshot / relative).is_file() else None
            for relative in local_embedder.LOCAL_MODEL_FILES
        },
    }


def collect(repo: Path = REPOSITORY, benchmark: str = "locomo") -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "packages": package_versions(),
        "system": {
            "os": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
        },
        "git": git_state(repo),
        "hashes": {
            "prompts": prompt_hashes(benchmark),
            "gate_weights": gate_weights(),
            "embedding_model": model_files(),
        },
    }


def main(argv: Sequence[str] | None = None, default_benchmark: str = "locomo") -> int:
    parser = argparse.ArgumentParser(description="Print the environment of a run as JSON.")
    parser.add_argument("--benchmark", choices=sorted(PROFILES), default=default_benchmark)
    parser.add_argument("--repo", type=Path, default=REPOSITORY)
    parser.add_argument("--out", type=Path, help="write the JSON to this file")
    args = parser.parse_args(argv)
    text = json.dumps(collect(args.repo, args.benchmark), indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
