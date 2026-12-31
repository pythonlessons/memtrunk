"""A clean interpreter exposes startup imports that test collection already loaded."""

import os
import subprocess
import sys
from pathlib import Path

import memtrunk_memory


def test_local_service_loads_alembic_only_for_the_schema_history(tmp_path: Path) -> None:
    database = tmp_path / "probe.db"
    # A cold start can take more than five seconds on a shared runner.
    probe = """
import sys
import memtrunk_memory.local_service
from memtrunk_memory.shared.data_migration import memory_schema_head
from memtrunk_memory.shared.platform.migrations import run_memory_migrations_upgrade_head

print(memtrunk_memory.__file__, flush=True)
run_memory_migrations_upgrade_head()
assert 'alembic' not in sys.modules
assert memory_schema_head()
assert 'alembic' in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=90,
        env={**os.environ, "MEMORY_DATABASE_DIRECT_URL": f"sqlite+aiosqlite:///{database}"},
    )
    assert result.returncode == 0, result.stderr
    assert database.is_file()
    assert Path(result.stdout.strip()).samefile(memtrunk_memory.__file__)
