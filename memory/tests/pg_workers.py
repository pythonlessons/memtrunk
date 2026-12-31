"""Use -p tests.pg_workers with one fresh clone of memory_ci per worker, named memory_ci_gwN."""

import os

import pytest
from sqlalchemy import make_url


def pytest_configure() -> None:
    """Set all three URLs before the test modules read them at import time."""
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if worker is None:
        return
    base = make_url(os.environ["MEMTRUNK_TEST_PG_DIRECT_URL"])
    if base.host != "127.0.0.1" or base.database != "memory_ci" or base.query:
        raise pytest.UsageError("The worker clones require the local memory_ci container URL.")
    url = base.set(database=f"memory_ci_{worker}").render_as_string(hide_password=False)
    os.environ.update(
        MEMORY_DATABASE_URL=url, MEMORY_DATABASE_DIRECT_URL=url, MEMTRUNK_TEST_PG_DIRECT_URL=url
    )
