"""Opt-in, real-model RSS growth smoke test for the embedder's ONNX sessions.

Not part of the pytest suite (deliberately outside `tests/`, and its filename
doesn't match `test_*`) — this is a manual diagnostic that needs the real
`fastembed` package plus a locally cached model snapshot, neither of which
the standard `--no-deps` backend test venv installs.

Manual procedure::

    cd embedder
    python scripts/rss_smoke.py                       # shipped default (arena disabled): expect an RSS plateau
    python scripts/rss_smoke.py --force-arena-on      # pre-fix baseline: expect RSS to climb across iterations
    python scripts/rss_smoke.py --max-length 256 --batch 24  # sweep one seq-width x batch combo
    python scripts/rss_smoke.py --batch 64 --onnx-batch-size 8  # decoupling: small internal batch

`--max-length` sets the tokenizer truncation clamp (`EMBEDDER_MAX_SEQ_LEN`), which
bounds the transient embed tensor WIDTH the run measures. `--onnx-batch-size` sets the
internal fastembed sub-batch (`EMBEDDER_ONNX_BATCH_SIZE`), which bounds the transient
embed tensor DEPTH (rows) — fastembed runs the forward pass over sequential sub-batches of this
size, so peak RSS tracks the internal batch, NOT `--batch` (the request size).
Vary the two independently to prove the decoupling: `--batch 64
--onnx-batch-size 8` should peak like `--batch 8`, not `--batch 64`. The batch is
drawn from a length-heterogeneous corpus that always carries at least one
>512-token document, so truncation to `--max-length` actually drives the padded
width (a uniform short corpus never would). The final `peak_rss_mib` line reports
the max RSS observed — the number a seq-width x internal-batch sweep tabulates.

Run with an interpreter that has `fastembed` installed and the configured
embedding model (`hotchpotch/bekko-embedding-v1-a25m-quint8` by default) already downloaded
to `FASTEMBED_CACHE_PATH` — e.g. the embedder's own image/venv, not the
`--no-deps` backend test venv this repo's pytest suite runs under. Compare the
two runs' printed `iteration  rss_mib` series: a plateau after the first few
iterations confirms the arena fix; a steady climb reproduces the bug it
addresses.

RSS is sampled from `/proc/self/statm` on Linux (the embedder's deploy
target); elsewhere it falls back to `psutil` if installed, and otherwise
prints a note and exits cleanly (no traceback) rather than failing.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

_EMBEDDER_ROOT = Path(__file__).resolve().parent.parent
if str(_EMBEDDER_ROOT) not in sys.path:
    sys.path.insert(0, str(_EMBEDDER_ROOT))

from embedder_service import models  # noqa: E402 (path shim above must run first)


def _read_rss_bytes() -> int | None:
    """Best-effort current-process RSS sample in bytes, or None if no sampling
    method is available on this platform."""
    if sys.platform == "linux":
        try:
            fields = Path("/proc/self/statm").read_text().split()
            return int(fields[1]) * os.sysconf("SC_PAGE_SIZE")
        except OSError:
            return None
    try:
        import psutil  # noqa: PLC0415 (optional, non-Linux fallback only)
    except ImportError:
        return None
    return psutil.Process().memory_info().rss


# A length-heterogeneous corpus so the sweep actually exercises the sequence-width
# lever: index 0 is a document past the largest clamp (>512 tokens), so truncation
# to N drives the BatchLongest-padded width to exactly N for every N in the sweep,
# while the medium/short entries keep each batch a genuine mixed-length batch — the
# shape the earlier ragged-array crash lived in. `_LONG_DOC`'s tokens past N are cheap:
# truncation drops them before the forward pass.
_LONG_DOC = (
    "The unified model proxy accepts an OpenAI-compatible chat completion request, "
    "validates it at the boundary, translates the payload into the upstream provider's "
    "native schema, forwards it over a shared async HTTP client, and streams the "
    "response back to the caller as original bytes without ever re-serializing them. "
) * 16  # comfortably past 512 tokens
_MEDIUM_DOC = (
    "Credential rotation and OAuth token refresh run on a background asyncio task "
    "scheduled in the application lifespan, writing back byte-compatible JSON state. "
) * 6  # ~150 tokens
_SHORT_DOC = "embedder health check ping ok"  # a handful of tokens
_CORPUS = [_LONG_DOC, _MEDIUM_DOC, _SHORT_DOC, _MEDIUM_DOC, _LONG_DOC, _SHORT_DOC]


def _realistic_batch(batch_size: int) -> list[str]:
    """A mixed-length batch drawn from `_CORPUS` — always includes at least one
    >512-token document (index 0) so the padded width is driven to the configured
    truncation clamp, alongside shorter documents so the batch stays ragged-shaped."""
    return [_CORPUS[i % len(_CORPUS)] for i in range(batch_size)]


def _build_embedder(*, force_arena_on: bool) -> models.FastEmbedEmbedder:
    if not force_arena_on:
        return models.FastEmbedEmbedder()

    # A/B baseline only: temporarily re-enable the arena for this one
    # construction so `--force-arena-on` reproduces the pre-fix growth curve,
    # then restore the shipped (disabled) default immediately after — mirrors
    # the module-attribute patching the test suite uses on this same seam.
    original_onnx_kwargs = models._onnx_kwargs

    def _with_arena_enabled() -> dict[str, Any]:
        return {**original_onnx_kwargs(), "enable_cpu_mem_arena": True}

    models._onnx_kwargs = _with_arena_enabled
    try:
        return models.FastEmbedEmbedder()
    finally:
        models._onnx_kwargs = original_onnx_kwargs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--iterations", type=int, default=200, help="embed_documents calls to run (default: 200)"
    )
    parser.add_argument(
        "--batch", type=int, default=16, help="documents per embed_documents call (default: 16)"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=256,
        help="tokenizer truncation clamp via EMBEDDER_MAX_SEQ_LEN; bounds the embed "
        "tensor width this run measures (default: 256)",
    )
    parser.add_argument(
        "--onnx-batch-size",
        type=int,
        default=8,
        help="internal fastembed sub-batch size via EMBEDDER_ONNX_BATCH_SIZE; bounds the "
        "peak embed tensor (internal_batch x seq) independent of --batch (default: 8)",
    )
    parser.add_argument(
        "--force-arena-on",
        action="store_true",
        help="construct with enable_cpu_mem_arena=True to reproduce the pre-fix growth baseline",
    )
    args = parser.parse_args()

    if _read_rss_bytes() is None:
        print(
            "RSS sampling unavailable on this platform (not Linux, and psutil is "
            "not installed) - run this on the Linux embedder image, or "
            "`pip install psutil` for a local approximation."
        )
        return

    # Wire --max-length through the same path the model construction reads
    # (`_normalize_tokenizer_padding` -> `get_settings().embedder_max_seq_len`);
    # clear the lru_cache so the next Settings() picks up the env we just set.
    os.environ["EMBEDDER_MAX_SEQ_LEN"] = str(args.max_length)
    models.get_settings.cache_clear()
    # --onnx-batch-size is injected at the read site rather than through
    # EMBEDDER_ONNX_BATCH_SIZE, because the service now rejects any value past the
    # ceiling set in config.py (`le=ONNX_BATCH_SIZE_MAX`) on both its env
    # and its /config path — while MEASURING above that ceiling is this harness's whole
    # purpose (12/16/24 blowing the budget is what proved 8 is the largest safe value).
    # Offline diagnostic only: nothing the running service exposes can do this.
    models.onnx_batch_size = lambda: args.onnx_batch_size

    print(
        f"building embedder (max_length={args.max_length}, request_batch={args.batch}, "
        f"onnx_batch_size={args.onnx_batch_size}, force_arena_on={args.force_arena_on}) ..."
    )
    embedder = _build_embedder(force_arena_on=args.force_arena_on)
    batch = _realistic_batch(args.batch)

    peak_mib = 0.0
    print("iteration\trss_mib")
    for i in range(1, args.iterations + 1):
        embedder.embed_documents(batch)
        rss_bytes = _read_rss_bytes()
        rss_mib = rss_bytes / (1024 * 1024) if rss_bytes is not None else float("nan")
        peak_mib = max(peak_mib, rss_mib)
        print(f"{i}\t{rss_mib:.1f}")
    print(f"peak_rss_mib\t{peak_mib:.1f}")


if __name__ == "__main__":
    main()
