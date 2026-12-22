"""`python -m embedder_service` — run the standalone embedder under uvicorn."""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence

import uvicorn

from .app import create_app
from .config import get_settings


def _parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="memtrunk-embedder",
        description=(
            "Serve the MemTrunk embedder over HTTP. The command takes no arguments, and the\n"
            "environment sets everything. The first start downloads the embedding model."
        ),
        epilog=(
            "environment:\n"
            "  HOST                   bind address (default 127.0.0.1)\n"
            "  EMBEDDER_SERVICE_PORT  port (default 8082)\n"
            "  EMBEDDER_WORKERS       threads that share one model (default 2)"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )


def main(argv: Sequence[str] | None = None) -> None:
    _parser().parse_args(argv)
    get_settings.cache_clear()
    uvicorn.run(
        create_app(),
        host=os.environ.get("HOST", "127.0.0.1"),
        port=get_settings().embedder_service_port,
        log_level="info",
        # Pin explicitly: uvicorn only reads $WEB_CONCURRENCY into config.workers
        # when workers=None, and the app above is passed as an object (not an
        # import string) — so any workers>1 here would hit uvicorn's "must pass
        # the application as an import string to enable workers" guard and
        # sys.exit(1), crash-looping the container the instant WEB_CONCURRENCY
        # leaks in via the shared env_file. This service's own concurrency knob
        # is EMBEDDER_WORKERS (an in-process thread pool sharing one ONNX model
        # — see workers.py), never uvicorn's process-level workers.
        workers=1,
    )


if __name__ == "__main__":
    main()
