import os
import subprocess
import sys
from pathlib import Path

import pytest
from sqlalchemy import URL, make_url

from tests import pg_workers


def test_migration_module_reads_worker_url_during_collection(tmp_path: Path) -> None:
    # A fresh pytest process can take more than five seconds to import the migration suite.
    base = URL.create("postgresql+asyncpg", host="127.0.0.1", port=50001, database="memory_ci")
    probe = tmp_path / "test_consumer.py"
    probe.write_text(
        """import os
from pathlib import Path
from tests.test_migration_revisions_pg import _DIRECT_URL

pooled = os.environ["MEMORY_DATABASE_URL"]
direct = os.environ["MEMORY_DATABASE_DIRECT_URL"]


def test_collected_urls():
    assert _DIRECT_URL == pooled == direct
    Path(__file__).with_suffix(".txt").write_text(_DIRECT_URL, encoding="utf-8")
""",
        encoding="utf-8",
    )
    env = dict(
        os.environ,
        PYTEST_ADDOPTS="",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTEST_PLUGINS="",
        PYTEST_XDIST_WORKER="gw1",
        MEMTRUNK_TEST_PG_DIRECT_URL=str(base),
        MEMORY_DATABASE_URL=str(base),
        MEMORY_DATABASE_DIRECT_URL=str(base),
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "tests.pg_workers",
            "--noconftest",
            "-q",
            str(probe),
        ],
        cwd=Path(__file__).parents[1],
        env=env,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    captured = probe.with_suffix(".txt").read_text(encoding="utf-8", errors="replace")
    assert make_url(captured) == base.set(database="memory_ci_gw1")


def test_each_worker_uses_its_own_clone_before_collection(monkeypatch: pytest.MonkeyPatch) -> None:
    base = URL.create("postgresql+asyncpg", host="127.0.0.1", port=50001, database="memory_ci")
    for key in ("MEMORY_DATABASE_URL", "MEMORY_DATABASE_DIRECT_URL", "MEMTRUNK_TEST_PG_DIRECT_URL"):
        monkeypatch.setenv(key, str(base))
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    pg_workers.pytest_configure()
    assert make_url(os.environ["MEMTRUNK_TEST_PG_DIRECT_URL"]) == base
    for worker in ("gw0", "gw1"):
        monkeypatch.setenv("MEMTRUNK_TEST_PG_DIRECT_URL", str(base))
        monkeypatch.setenv("PYTEST_XDIST_WORKER", worker)
        pg_workers.pytest_configure()
        expected = base.set(database=f"memory_ci_{worker}")
        assert make_url(os.environ["MEMTRUNK_TEST_PG_DIRECT_URL"]) == expected
        assert make_url(os.environ["MEMORY_DATABASE_URL"]) == expected
        assert make_url(os.environ["MEMORY_DATABASE_DIRECT_URL"]) == expected


@pytest.mark.parametrize(
    ("host", "database", "query"),
    [
        ("elsewhere.invalid", "memory_ci", {}),
        ("127.0.0.1", "other", {}),
        ("127.0.0.1", "memory_ci", {"host": "elsewhere.invalid"}),
    ],
)
def test_workers_refuse_other_targets(
    monkeypatch: pytest.MonkeyPatch, host: str, database: str, query: dict[str, str]
) -> None:
    base = URL.create("postgresql+asyncpg", host=host, database=database, query=query)
    monkeypatch.setenv("MEMTRUNK_TEST_PG_DIRECT_URL", str(base))
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
    with pytest.raises(pytest.UsageError, match="memory_ci"):
        pg_workers.pytest_configure()
