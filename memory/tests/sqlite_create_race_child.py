"""Child process of ``test_sqlite_create_lock``: create the local store the way a hook does.

Usage: ``sqlite_create_race_child.py <data dir> <delay seconds> <lock wait seconds>``. The child
prints ``ready``, waits for one line on stdin, creates the store, and prints one JSON line with
every failed attempt. The delay sits between the table check and the first CREATE TABLE of
``create_all``, so that unserialized processes overlap for certain. The lock wait replaces the
production bound of the creation lock, so that host load cannot end a wait and run a child unlocked.
"""

import asyncio
import json
import os
import sys
import time

data_dir, delay, lock_wait = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
os.environ["MEMTRUNK_CONFIG_DIR"] = data_dir
os.environ["MEMORY_EMBEDDING_PROVIDER"] = "fake"
for name in ("MEMORY_DATABASE_URL", "MEMORY_DATABASE_DIRECT_URL", "DATABASE_URL"):
    os.environ.pop(name, None)

from sqlalchemy import event  # noqa: E402

from memtrunk_memory import hooks_cli  # noqa: E402
from memtrunk_memory.shared.models import MemoryBase  # noqa: E402
from memtrunk_memory.shared.platform import migrations  # noqa: E402

attempts: list[str] = []
failures: list[str] = []
real_upgrade = hooks_cli.run_memory_migrations_upgrade_head


@event.listens_for(MemoryBase.metadata, "before_create")
def _widen_the_window(target, connection, **kwargs):
    if kwargs["tables"]:
        time.sleep(delay)


def _recorded_upgrade():
    attempts.append("attempt")
    try:
        real_upgrade()
    except Exception as exc:
        failures.append(f"{type(exc).__name__}: {getattr(exc, 'orig', exc)}")
        raise


hooks_cli.run_memory_migrations_upgrade_head = _recorded_upgrade
real_lock = migrations._sqlite_create_lock
migrations._sqlite_create_lock = lambda file: real_lock(file, wait_sec=lock_wait)

print("ready", flush=True)
sys.stdin.readline()
escaped = None
try:
    asyncio.run(hooks_cli._create_the_local_database())
except Exception as exc:
    escaped = type(exc).__name__
print(json.dumps({"attempts": len(attempts), "failures": failures, "escaped": escaped}), flush=True)
